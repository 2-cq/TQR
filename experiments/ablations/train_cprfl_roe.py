"""Train the repository CPRFL model with ROE on COCO-LT.

The CPRFL architecture is imported directly from
``src.models.build_model_TF.MyModel``. The adapter in this file changes only
the output container from ``(score, attr)`` to the diagnostic dictionary
required by ROE; it does not alter the CPRFL logits or feature computation.
"""

import argparse

import clip
import torch
import torch.nn as nn
from torch.optim import lr_scheduler

from experiments.tqr_train_utils import (
    dataset_metadata,
    load_class_freq,
    set_seed,
)
from src.helper_functions.helper_functions import ModelEma, add_weight_decay
from src.loss_functions.tqr_loss import TQRObservationCorrectedAPLoss
from utils.LT_engine_tqr import MultiLabelTqrEngine


class CPRFLRoeOutputAdapter(nn.Module):
    """Adapt the unchanged CPRFL output contract for the ROE trainer."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        logits, prompt_vec = self.model(images)
        if logits.ndim == 1:
            logits = logits.unsqueeze(0)
        return {
            "logits": logits,
            "prompt_vec": prompt_vec,
        }


class CPRFLRoeEngine(MultiLabelTqrEngine):
    """Use the shared trainer with CPRFL-specific result labels."""

    def print_map_summary(self, name, metrics):
        def format_value(value):
            return "nan" if value != value else f"{value:.3f}"

        print(
            f"CPRFL+ROE {name} mAP: "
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
        description="Train src.models.build_model_TF.MyModel with ROE"
    )
    parser.add_argument("-j", "--workers", default=2, type=int)
    parser.add_argument("--seed", default=12, type=int)
    parser.add_argument(
        "--checkpoint-dir",
        default="data/checkpoints/CPRFL_roe/coco-lt/",
    )
    parser.set_defaults(
        dataset="coco-lt",
        clip_path="data/huggingface/openai/pretrained/RN50.pt",
        lr=1e-5,
        batch_size=16,
        epochs=100,
        drop=0.1,
        threshold=0.8,
        freeze_text_encoder=False,
    )
    return parser.parse_args()


def main():
    parsed = parse_args()
    from src.data_loader.datasets import build_dataset
    from src.models.build_model_TF import MyModel as BuildModelTF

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
    model_args = {
        "backbone": "resnet101",
        "num_classes": metadata["num_classes"],
        "max_epoch": parsed.epochs,
        "threshold": parsed.threshold,
        "dataset": parsed.dataset,
        "lr": parsed.lr,
        "drop": parsed.drop,
        "train": True,
    }
    cprfl_model = BuildModelTF(
        model_args,
        classnames=metadata["classes"],
        clip_model=clip_model,
    )
    if parsed.freeze_text_encoder:
        for parameter in cprfl_model.text_encoder.parameters():
            parameter.requires_grad = False

    regular_model = CPRFLRoeOutputAdapter(cprfl_model).cuda()
    regular_model = torch.nn.DataParallel(regular_model)
    ema_model = ModelEma(regular_model.module, 0.998)

    criterion = TQRObservationCorrectedAPLoss(
        class_freq=class_freq,
        dataset_size=len(train_dataset),
        batch_size=parsed.batch_size,
    )
    parameters = add_weight_decay(regular_model, weight_decay=1e-4)
    optimizer = torch.optim.AdamW(
        params=parameters,
        lr=parsed.lr,
        weight_decay=0,
    )
    max_lrs = [group.get("lr", parsed.lr) for group in optimizer.param_groups]
    scheduler = lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lrs,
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
        "model_name": "cprfl_roe",
    }
    print(
        "CPRFL setting: model=src.models.build_model_TF.MyModel, "
        "objective=ROE, backbone=ResNet-101 IMAGENET1K_V2, "
        f"batch={parsed.batch_size}, epochs={parsed.epochs}, "
        f"text_encoder={'frozen' if parsed.freeze_text_encoder else 'trainable'}"
    )
    engine = CPRFLRoeEngine(engine_args)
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
