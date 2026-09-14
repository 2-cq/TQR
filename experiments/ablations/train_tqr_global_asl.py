"""Train the global-only ASL baseline without G/L fusion, routing, or ROE.

This experiment corresponds to the component-table setting:

    G/L = off, Route = off, ROE = off

The model uses the global image representation only. It does not execute top-k
local aggregation, global-local score fusion, quotient routing, or the refine
pass. The objective is ASL only.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import lr_scheduler

import clip
from experiments.ablations.train_tqr_gl_asl import ASLOnlyLoss
from experiments.tqr_train_utils import (
    build_tqr_arg_parser,
    dataset_metadata,
    load_class_freq,
    set_seed,
)
from src.helper_functions.helper_functions import ModelEma, add_weight_decay
from src.models.tqr import MyModel
from utils.LT_engine_tqr import MultiLabelTqrEngine


class GlobalOnlyASLModel(MyModel):
    """TQR backbone and prototypes with global-only image classification."""

    def forward(self, img):
        prompt_vec = self.encode_prompts()
        feature_maps = self.encode_backbone_tokens(img)

        global_feat = self.global_adapter(feature_maps.mean(dim=1))
        prompt_norm = F.normalize(prompt_vec, dim=-1)
        global_feat = F.normalize(global_feat, dim=-1)

        global_score = torch.matmul(global_feat, prompt_norm.t())
        logits = global_score * self.logit_scale.exp() + self.class_bias[None, :]

        return {
            "logits": logits,
            "prompt_vec": prompt_vec,
        }


def parse_args():
    parser = build_tqr_arg_parser(
        description="TQR ablation: global-only acquisition with ASL"
    )
    parser.set_defaults(checkpoint_dir=None)
    parsed = parser.parse_args()
    if parsed.checkpoint_dir is None:
        parsed.checkpoint_dir = (
            f"data/checkpoints/TQR_ablation_global_asl/{parsed.dataset}/"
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
    print("Ablation setting: G/L=off, Route=off, ROE=off")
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
        "model_name": "tqr_global_asl",
    }

    print("len(val_dataset)): ", len(val_dataset))
    print("len(train_dataset)): ", len(train_dataset))
    regular_model = GlobalOnlyASLModel(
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
