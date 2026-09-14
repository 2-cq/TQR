"""Train CSSFE with ROE on COCO-LT.

This is a self-contained ResNet-101 ablation variant of CSSFE, derived from
the ICCV 2025 paper. Head-to-Medium-to-Tail mask is constructed directly from COCO-LT class
frequencies according to the paper. ROE is applied only to the final CSSFE classification logits.
"""

import argparse

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from torch.optim import lr_scheduler

from experiments.tqr_train_utils import (
    dataset_metadata,
    load_class_freq,
    set_seed,
)
from src.helper_functions.helper_functions import ModelEma
from src.loss_functions.tqr_loss import TQRObservationCorrectedAPLoss
from utils.LT_engine_tqr import MultiLabelTqrEngine


FEATURE_DIM = 2048
ATTENTION_HEADS = 8
HEAD_DIM = 512
MLP_DIM = 2048
SPATIAL_SIZE = 14


class TextEncoder(nn.Module):
    """CLIP text branch used to initialize CSSFE label embeddings."""

    def __init__(self, clip_model):
        super().__init__()
        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, text):
        x = self.token_embedding(text).to(self.dtype)
        x = x + self.positional_embedding.to(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).to(self.dtype)
        row_index = torch.arange(x.shape[0], device=x.device)
        return x[row_index, text.argmax(dim=-1)] @ self.text_projection


def build_progressive_mask(class_freq):
    """Return Mask[a, b], where category b may contribute to category a.

    Group levels are Head=0, Medium=1, and Tail=2. A source contributes only
    to the same or a less frequent receiver, yielding the paper's one-way
    Head -> Medium -> Tail flow while retaining within-group interactions.
    """

    class_freq = torch.as_tensor(class_freq).float().view(-1)
    levels = torch.full_like(class_freq, 2, dtype=torch.long)
    levels[class_freq >= 100] = 0
    levels[(class_freq < 100) & (class_freq >= 20)] = 1
    source_levels = levels.unsqueeze(0)
    receiver_levels = levels.unsqueeze(1)
    return source_levels <= receiver_levels


class ProgressiveAttentionEnhancement(nn.Module):
    """CSSFE semantic propagation and category-specific spatial gating."""

    def __init__(
        self,
        class_freq,
        feature_dim=FEATURE_DIM,
        spatial_size=SPATIAL_SIZE,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.spatial_size = spatial_size
        self.register_buffer(
            "progressive_mask",
            build_progressive_mask(class_freq),
            persistent=True,
        )
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.spatial_gate = nn.Sequential(
            nn.Linear(feature_dim, spatial_size * spatial_size),
            nn.Sigmoid(),
        )

    def forward(self, class_activation_maps, label_embeddings):
        batch_size, num_classes, height, width = class_activation_maps.shape
        expected_shape = (self.spatial_size, self.spatial_size)
        if (height, width) != expected_shape:
            raise ValueError(
                "CSSFE expects a 14x14 ResNet feature map for 448x448 input, "
                f"but received {height}x{width}."
            )
        if label_embeddings.shape[:2] != (batch_size, num_classes):
            raise ValueError(
                "Label embeddings and class activation maps must share batch "
                "and class dimensions."
            )
        if self.progressive_mask.shape != (num_classes, num_classes):
            raise ValueError(
                "Progressive mask size does not match the number of classes."
            )

        query = self.query(label_embeddings)
        key = self.key(label_embeddings)
        similarity = torch.einsum("bcd,bkd->bck", query, key)
        similarity = similarity / (self.feature_dim ** 0.5)

        allowed = self.progressive_mask.unsqueeze(0)
        similarity = similarity.masked_fill(~allowed, torch.finfo(similarity.dtype).min)
        semantic_weights = F.softmax(similarity, dim=-1)

        flat_maps = class_activation_maps.flatten(2)
        context = torch.einsum("bck,bkh->bch", semantic_weights, flat_maps)
        context = context.view(batch_size, num_classes, height, width)

        spatial_gate = self.spatial_gate(label_embeddings)
        spatial_gate = spatial_gate.view(batch_size, num_classes, height, width)
        return (class_activation_maps + context) * spatial_gate


class FeedForward(nn.Module):
    """Feed-forward sublayer used by the released CSSFE Transformer."""

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens):
        return self.net(tokens)


class SemanticSelfAttention(nn.Module):
    """Native-PyTorch form of the released visual-semantic attention."""

    def __init__(self, dim, heads, head_dim, dropout=0.0):
        super().__init__()
        inner_dim = heads * head_dim
        self.heads = heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens):
        batch_size, token_count, _ = tokens.shape
        query, key, value = self.to_qkv(tokens).chunk(3, dim=-1)

        def split_heads(tensor):
            return tensor.view(
                batch_size,
                token_count,
                self.heads,
                self.head_dim,
            ).transpose(1, 2)

        query, key, value = map(split_heads, (query, key, value))
        attention = torch.matmul(query, key.transpose(-1, -2)) * self.scale
        attention = attention.softmax(dim=-1)
        output = torch.matmul(attention, value)
        output = output.transpose(1, 2).contiguous().view(batch_size, token_count, -1)
        return self.to_out(output)


class VisualSemanticTransformer(nn.Module):
    """One-layer CSSFE Transformer, including its released no-residual order."""

    def __init__(
        self,
        dim=FEATURE_DIM,
        heads=ATTENTION_HEADS,
        head_dim=HEAD_DIM,
        mlp_dim=MLP_DIM,
        dropout=0.1,
    ):
        super().__init__()
        self.attention_norm = nn.LayerNorm(dim)
        self.attention = SemanticSelfAttention(
            dim=dim,
            heads=heads,
            head_dim=head_dim,
            dropout=dropout,
        )
        self.feed_forward_norm = nn.LayerNorm(dim)
        self.feed_forward = FeedForward(
            dim=dim,
            hidden_dim=mlp_dim,
            dropout=dropout,
        )

    def forward(self, tokens):
        tokens = self.attention(self.attention_norm(tokens))
        return self.feed_forward(self.feed_forward_norm(tokens))


class CSSFEModel(nn.Module):
    """Functional ResNet-101 variant of the released CSSFE model."""

    def __init__(
        self,
        classnames,
        class_freq,
        clip_model,
        dropout=0.1,
        train_text_encoder=False,
    ):
        super().__init__()
        backbone = tv_models.resnet101(
            weights=tv_models.ResNet101_Weights.IMAGENET1K_V2,
        )
        self.Backbone = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )

        prompts = [
            f"a photo of a {name.replace('_', ' ')}."
            for name in classnames
        ]
        tokenized_prompts = torch.cat([clip.tokenize(prompt) for prompt in prompts])
        self.register_buffer("prompts", tokenized_prompts, persistent=False)
        self.text_encoder = TextEncoder(clip_model)
        self.freeze_text_encoder = not train_text_encoder

        text_dim = int(clip_model.text_projection.shape[1])
        if text_dim != 1024:
            raise ValueError(
                "Released CSSFE expects CLIP-RN50 text features with dimension "
                f"1024, but received {text_dim}."
            )

        self.label_projection = nn.Sequential(
            nn.Linear(text_dim, FEATURE_DIM * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(FEATURE_DIM * 2, FEATURE_DIM),
            nn.Dropout(dropout),
        )
        self.cam_head = nn.Conv2d(FEATURE_DIM, len(classnames), kernel_size=1)
        self.progressive_enhancement = ProgressiveAttentionEnhancement(
            class_freq=class_freq,
            feature_dim=FEATURE_DIM,
            spatial_size=SPATIAL_SIZE,
        )
        self.visual_semantic_interaction = VisualSemanticTransformer(
            dim=FEATURE_DIM,
            heads=ATTENTION_HEADS,
            head_dim=HEAD_DIM,
            mlp_dim=MLP_DIM,
            dropout=dropout,
        )

        if self.freeze_text_encoder:
            for parameter in self.text_encoder.parameters():
                parameter.requires_grad = False
            self.text_encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_text_encoder:
            self.text_encoder.eval()
        return self

    @staticmethod
    def aggregate_class_features(feature_map, class_activation_maps):
        height, width = feature_map.shape[-2:]
        return torch.einsum(
            "bdhw,bchw->bcd",
            feature_map,
            class_activation_maps,
        ) / float(height * width)

    def forward(self, images):
        batch_size = images.shape[0]
        text_features = self.text_encoder(self.prompts).float()
        label_embeddings = self.label_projection(text_features)
        expanded_labels = label_embeddings.unsqueeze(0).expand(batch_size, -1, -1)

        feature_map = self.Backbone(images)
        class_activation_maps = self.cam_head(feature_map)
        enhanced_maps = self.progressive_enhancement(
            class_activation_maps,
            expanded_labels,
        )
        class_visual_features = self.aggregate_class_features(
            feature_map,
            enhanced_maps,
        )

        interaction_tokens = torch.cat(
            (class_visual_features, expanded_labels),
            dim=1,
        )
        refined_tokens = self.visual_semantic_interaction(interaction_tokens)
        class_features = refined_tokens[:, -expanded_labels.shape[1] :, :]
        logits = (class_features * label_embeddings.unsqueeze(0)).sum(dim=-1)
        return {
            "logits": logits,
            "prompt_vec": label_embeddings,
            "enhanced_maps": enhanced_maps,
        }


class CSSFERoeEngine(MultiLabelTqrEngine):
    """Use the shared trainer with CSSFE-specific result labels."""

    def print_map_summary(self, name, metrics):
        def format_value(value):
            return "nan" if value != value else f"{value:.3f}"

        print(
            f"CSSFE+ROE {name} mAP: "
            f"overall={format_value(metrics['overall'])} | "
            f"head={format_value(metrics['head'])} "
            f"(n={metrics['head_count']}) | "
            f"medium={format_value(metrics['medium'])} "
            f"(n={metrics['medium_count']}) | "
            f"tail={format_value(metrics['tail'])} "
            f"(n={metrics['tail_count']})"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the ResNet-101 CSSFE model with ROE on COCO-LT"
    )
    parser.add_argument("-j", "--workers", default=16, type=int)
    parser.add_argument("--seed", default=12, type=int)
    parser.add_argument(
        "--checkpoint-dir",
        default="data/checkpoints/CSSFE_roe/coco-lt/",
    )
    parser.set_defaults(
        dataset="coco-lt",
        clip_path="data/huggingface/openai/pretrained/RN50.pt",
        lr=1e-5,
        batch_size=16,
        epochs=100,
        drop=0.1,
        threshold=0.8,
        train_text_encoder=False,
    )
    return parser.parse_args()


def main():
    parsed = parse_args()
    from src.data_loader.datasets import build_dataset

    set_seed(parsed.seed)
    metadata = dataset_metadata(parsed.dataset)
    class_freq = load_class_freq(metadata["freq_file"])
    train_dataset = build_dataset(dataset=parsed.dataset, split="train")
    val_dataset = build_dataset(dataset=parsed.dataset, split="test")
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=parsed.batch_size,
        shuffle=True,
        num_workers=parsed.workers,
        pin_memory=False,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=parsed.batch_size,
        shuffle=False,
        num_workers=parsed.workers,
        pin_memory=False,
    )

    print("Loading CLIP-RN50 from", parsed.clip_path)
    clip_model, _ = clip.load(parsed.clip_path, device="cpu", jit=False)
    regular_model = CSSFEModel(
        classnames=metadata["classes"],
        class_freq=class_freq,
        clip_model=clip_model,
        dropout=parsed.drop,
        train_text_encoder=parsed.train_text_encoder,
    ).cuda()
    ema_model = ModelEma(regular_model, 0.998)

    criterion = TQRObservationCorrectedAPLoss(
        class_freq=class_freq,
        dataset_size=len(train_dataset),
        batch_size=parsed.batch_size,
    )
    optimizer = torch.optim.Adam(
        params=[
            parameter
            for parameter in regular_model.parameters()
            if parameter.requires_grad
        ],
        lr=parsed.lr,
        weight_decay=1e-4,
    )
    scheduler = lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=parsed.lr,
        steps_per_epoch=len(train_loader),
        epochs=parsed.epochs,
        pct_start=0.1,
    )

    engine_args = {
        "threshold": parsed.threshold,
        "max_epoch": parsed.epochs,
        "dataset": parsed.dataset,
        "class_freq": class_freq,
        "checkpoint_dir": parsed.checkpoint_dir,
        "model_name": "cssfe_roe",
    }
    print(
        "CSSFE setting: objective=ROE, backbone=ResNet-101 IMAGENET1K_V2, "
        f"batch={parsed.batch_size}, epochs={parsed.epochs}, "
        f"text_encoder={'trainable' if parsed.train_text_encoder else 'frozen'}"
    )
    engine = CSSFERoeEngine(engine_args)
    engine.learning(
        nn.ModuleList([regular_model, ema_model]),
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
    )


if __name__ == "__main__":
    main()
