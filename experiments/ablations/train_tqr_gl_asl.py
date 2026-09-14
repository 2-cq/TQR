"""Train the G/L + ASL ablation without quotient routing or ROE.

This experiment corresponds to the component-table setting:

    G/L = on, Route = off, ROE = off

The model retains the top-k class-conditioned local branch and the global
branch from TQR, then fuses their scores once. It does not construct routed
queries or perform the refine pass. The objective is ASL only.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler

import clip
from experiments.tqr_train_utils import (
    build_tqr_arg_parser,
    dataset_metadata,
    load_class_freq,
    set_seed,
)
from src.helper_functions.helper_functions import ModelEma, add_weight_decay
from src.models.tqr import MyModel
from utils.LT_engine_tqr import MultiLabelTqrEngine


class GlobalLocalASLModel(MyModel):
    """TQR acquisition backbone with G/L fusion and no quotient routing."""

    def forward(self, img):
        prompt_vec = self.encode_prompts()
        feature_maps = self.encode_backbone_tokens(img)

        local_ctx, _ = self.topk_pool(feature_maps, prompt_vec)
        global_feat = self.global_adapter(feature_maps.mean(dim=1))

        prompt_norm = F.normalize(prompt_vec, dim=-1)
        local_ctx = F.normalize(local_ctx, dim=-1)
        global_feat = F.normalize(global_feat, dim=-1)

        local_score = (local_ctx * prompt_norm.unsqueeze(0)).sum(dim=-1)
        global_score = torch.matmul(global_feat, prompt_norm.t())
        fused_score = (
            (1.0 - self.fusion_beta) * local_score
            + self.fusion_beta * global_score
        )
        logits = fused_score * self.logit_scale.exp() + self.class_bias[None, :]

        return {
            "logits": logits,
            "prompt_vec": prompt_vec,
        }


class ASLOnlyLoss(nn.Module):
    """The pointwise ASL term used by TQR, without ranking supervision."""

    def __init__(
        self,
        gamma_neg=4,
        gamma_pos=0,
        clip_value=0.05,
        eps=1e-8,
    ):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip_value
        self.eps = eps

    def forward(self, diagnostics, target):
        logits = diagnostics["logits"]
        if target.shape != logits.shape:
            raise ValueError(
                f"target shape {tuple(target.shape)} must match "
                f"logits shape {tuple(logits.shape)}"
            )

        logits_f = logits.float()
        target = target.to(device=logits.device, dtype=logits_f.dtype)

        xs_pos = torch.sigmoid(logits_f)
        xs_neg = torch.sigmoid(-logits_f)
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        loss = target * F.logsigmoid(logits_f)
        loss = loss + (1.0 - target) * torch.log(xs_neg.clamp(min=self.eps))

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt = xs_pos * target + xs_neg * (1.0 - target)
            gamma = self.gamma_pos * target + self.gamma_neg * (1.0 - target)
            loss = loss * torch.pow(1.0 - pt, gamma)

        loss_cls = -loss.mean()
        return loss_cls, {"loss_cls": loss_cls.detach()}


def parse_args():
    parser = build_tqr_arg_parser(
        description="TQR ablation: top-k global-local fusion with ASL only"
    )
    parser.set_defaults(checkpoint_dir=None)
    parsed = parser.parse_args()
    if parsed.checkpoint_dir is None:
        parsed.checkpoint_dir = (
            f"data/checkpoints/TQR_ablation_gl_asl/{parsed.dataset}/"
        )
    return parsed


def main():
    from src.data_loader.datasets import build_dataset

    parsed = parse_args()
    set_seed(parsed.seed)
    metadata = dataset_metadata(parsed.dataset)
    parsed.num_classes = metadata["num_classes"]
    parsed.lr = metadata["lr"] if parsed.lr is None else parsed.lr
    parsed.epochs = metadata["epochs"]

    clip_path = "data/huggingface/openai/pretrained/RN50.pt"
    if parsed.pretrain_clip == "ViT16":
        clip_path = "data/huggingface/openai/pretrained/ViT-B-16.pt"
    print(f"Loading CLIP (backbone: {parsed.pretrain_clip})")
    print("Ablation setting: G/L=on, Route=off, ROE=off")
    clip_model, _ = clip.load(clip_path, device="cpu", jit=False)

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
    class_freq = load_class_freq(metadata["freq_file"])

    args = {
        "num_classes": parsed.num_classes,
        "max_epoch": parsed.epochs,
        "threshold": parsed.threshold,
        "dataset": parsed.dataset,
        "lr": parsed.lr,
        "drop": parsed.drop,
        "train": True,
        "topk": parsed.topk,
        "pool_temp": parsed.pool_temp,
        "fusion_beta": parsed.fusion_beta,
        "class_freq": class_freq,
        "checkpoint_dir": parsed.checkpoint_dir,
        "model_name": "tqr_gl_asl",
    }

    print("len(val_dataset)): ", len(val_dataset))
    print("len(train_dataset)): ", len(train_dataset))
    regular_model = GlobalLocalASLModel(
        args,
        classnames=metadata["classes"],
        clip_model=clip_model,
    ).cuda()
    regular_model = torch.nn.DataParallel(regular_model)
    ema_model = ModelEma(regular_model.module, 0.998)

    criterion = ASLOnlyLoss()
    parameters = add_weight_decay(regular_model, 1e-4)
    optimizer = torch.optim.AdamW(
        params=parameters,
        lr=args["lr"],
        weight_decay=0,
    )
    scheduler = lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[group.get("lr", args["lr"]) for group in optimizer.param_groups],
        steps_per_epoch=len(train_loader),
        epochs=args["max_epoch"],
        pct_start=0.1,
    )
    engine = MultiLabelTqrEngine(args)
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
