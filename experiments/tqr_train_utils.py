import argparse
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

TQR_BATCH_SIZE = 32
COCO_LT_EPOCHS = 100
VOC_LT_EPOCHS = 80
TQR_THRESHOLD = 0.8
TQR_DROPOUT = 0.1
TQR_CLIP_BACKBONE = "RN50"
TQR_TOPK = 32
TQR_POOL_TEMP = 0.5
TQR_FUSION_BETA = 0.2


def _read_classes(path):
    classes = []
    with open(ROOT / path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            classes.append(line.rsplit(maxsplit=1)[0])
    return classes


def build_tqr_arg_parser(description="TQR training"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", default="coco-lt", choices=["voc-lt", "coco-lt"])
    parser.add_argument("-j", "--workers", default=2, type=int)
    parser.add_argument("--seed", default=12, type=int)
    parser.add_argument(
        "--checkpoint-dir",
        default="data/checkpoints/TQR_checkpoint/",
        type=str,
    )
    parser.set_defaults(
        lr=None,
        batch_size=TQR_BATCH_SIZE,
        epochs=COCO_LT_EPOCHS,
        threshold=TQR_THRESHOLD,
        drop=TQR_DROPOUT,
        pretrain_clip=TQR_CLIP_BACKBONE,
        topk=TQR_TOPK,
        pool_temp=TQR_POOL_TEMP,
        fusion_beta=TQR_FUSION_BETA,
    )
    return parser


def parse_args():
    parser = build_tqr_arg_parser()
    return parser.parse_args()


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dataset_metadata(dataset):
    if dataset == "coco-lt":
        return {
            "classes": _read_classes("data/coco/coco_labels.txt"),
            "num_classes": 80,
            "freq_file": "./data/coco/class_freq.pkl",
            "lr": 1e-5,
            "epochs": COCO_LT_EPOCHS,
            "warmup_epochs": 10,
        }
    return {
        "classes": _read_classes("data/voc/voc_labels.txt"),
        "num_classes": 20,
        "freq_file": "./data/voc/class_freq.pkl",
        "lr": 5e-5,
        "epochs": VOC_LT_EPOCHS,
        "warmup_epochs": 5,
    }


def load_class_freq(freq_file):
    with open(ROOT / freq_file, "rb") as handle:
        data = pickle.load(handle)
    return torch.as_tensor(data["class_freq"]).float()
