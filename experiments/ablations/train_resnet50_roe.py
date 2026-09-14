"""Train a vanilla ResNet-50 baseline with ASL or ASL+ROE on COCO-LT.

The paired runs differ only in the objective selected by ``--objective``.
The model is a standard ImageNet-pretrained ResNet-50 with global average
pooling and an independent linear classifier for all labels.
"""

import argparse

import torch
import torch.nn as nn
import torchvision.models as tv_models
from torch.optim import lr_scheduler

from experiments.ablations.train_tqr_gl_asl import ASLOnlyLoss
from experiments.tqr_train_utils import (
    dataset_metadata,
    load_class_freq,
    set_seed,
)
from src.helper_functions.helper_functions import ModelEma, add_weight_decay
from src.loss_functions.tqr_loss import TQRObservationCorrectedAPLoss
from utils.LT_engine_tqr import MultiLabelTqrEngine


class ResNet50MultiLabel(nn.Module):
    """ImageNet-pretrained ResNet-50 with a multi-label linear head."""

    def __init__(self, num_classes, use_pretrained=True):
        super().__init__()
        weights = (
            tv_models.ResNet50_Weights.IMAGENET1K_V2
            if use_pretrained
            else None
        )
        self.network = tv_models.resnet50(weights=weights)
        self.network.fc = nn.Linear(self.network.fc.in_features, num_classes)

    def forward(self, images):
        return {"logits": self.network(images)}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Vanilla ResNet-50 comparison: ASL versus ASL+ROE"
    )
    parser.add_argument("--objective", default="asl", choices=["asl", "roe"])
    parser.add_argument("-j", "--workers", default=2, type=int)
    parser.add_argument("--seed", default=12, type=int)
    parser.add_argument("--checkpoint-dir", default=None, type=str)
    parser.set_defaults(
        dataset="coco-lt",
        lr=None,
        batch_size=32,
        epochs=100,
        threshold=0.8,
    )
    parsed = parser.parse_args()
    if parsed.checkpoint_dir is None:
        parsed.checkpoint_dir = (
            f"data/checkpoints/ResNet50_{parsed.objective}/{parsed.dataset}/"
        )
    return parsed


def build_criterion(objective, class_freq, dataset_size, batch_size):
    if objective == "asl":
        return ASLOnlyLoss()
    return TQRObservationCorrectedAPLoss(
        class_freq=class_freq,
        dataset_size=dataset_size,
        batch_size=batch_size,
    )


def main():
    parsed = parse_args()
    from src.data_loader.datasets import build_dataset

    set_seed(parsed.seed)
    metadata = dataset_metadata(parsed.dataset)
    learning_rate = metadata["lr"] if parsed.lr is None else parsed.lr

    print(
        f"ResNet-50 setting: objective={parsed.objective.upper()}, "
        f"dataset={parsed.dataset}, pretrained=True"
    )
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
        "num_classes": metadata["num_classes"],
        "max_epoch": parsed.epochs,
        "threshold": parsed.threshold,
        "dataset": parsed.dataset,
        "lr": learning_rate,
        "class_freq": class_freq,
        "checkpoint_dir": parsed.checkpoint_dir,
        "model_name": f"resnet50_{parsed.objective}",
    }

    print("len(val_dataset)): ", len(val_dataset))
    print("len(train_dataset)): ", len(train_dataset))
    regular_model = ResNet50MultiLabel(
        num_classes=metadata["num_classes"],
        use_pretrained=True,
    ).cuda()
    regular_model = torch.nn.DataParallel(regular_model)
    ema_model = ModelEma(regular_model.module, 0.998)

    criterion = build_criterion(
        objective=parsed.objective,
        class_freq=class_freq,
        dataset_size=len(train_dataset),
        batch_size=parsed.batch_size,
    )
    parameters = add_weight_decay(regular_model, 1e-4)
    optimizer = torch.optim.AdamW(
        params=parameters,
        lr=learning_rate,
        weight_decay=0,
    )
    scheduler = lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[group.get("lr", learning_rate) for group in optimizer.param_groups],
        steps_per_epoch=len(train_loader),
        epochs=parsed.epochs,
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
