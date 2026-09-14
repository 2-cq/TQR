"""Reproduce the routed-local/direct-global scoring experiment.

This standalone entry established the scoring design now used by
``train_tqr.py``: after quotient routing, the final local branch uses the
routed local score directly, while the final global branch keeps the direct
global score. It is retained with its original checkpoint namespace for
experiment reproducibility.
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
from src.loss_functions.tqr_loss import TQRObservationCorrectedAPLoss
from src.models.tqr import (
    MyModel,
    batched_topk_spatial_aggregation,
    quotient_space_prompts,
)
from utils.LT_engine_tqr import MultiLabelTqrEngine


class RoutedLocalOnlyTQRModel(MyModel):
    """TQR whose final local branch uses only the routed local score."""

    def forward(self, img):
        prompt_vec = self.encode_prompts()
        feature_maps = self.encode_backbone_tokens(img)

        local_ctx, _ = self.topk_pool(feature_maps, prompt_vec)
        global_feat = self.global_adapter(feature_maps.mean(dim=1))

        prompt_norm = F.normalize(prompt_vec, dim=-1)
        local_ctx = F.normalize(local_ctx, dim=-1)
        global_feat = F.normalize(global_feat, dim=-1)
        direct_local_score = (local_ctx * prompt_norm.unsqueeze(0)).sum(dim=-1)
        global_score = torch.matmul(global_feat, prompt_norm.t())

        # Keep the canonical global-local probe for source estimation.
        base_fused_score = (
            (1.0 - self.fusion_beta) * direct_local_score
            + self.fusion_beta * global_score
        )
        base_logits = (
            base_fused_score * self.logit_scale.exp()
            + self.class_bias[None, :]
        )
        routed_prompt, tqr_diag = quotient_space_prompts(
            prompt_vec=prompt_vec,
            guide_logits=base_logits,
            reliability=self.tqr_reliability,
            tail_deficit=self.tqr_tail_deficit,
        )

        quotient_ctx, _ = batched_topk_spatial_aggregation(
            token_feats=feature_maps,
            prompt_vec=routed_prompt,
            k=self.topk_pool.k,
            pool_temp=self.topk_pool.pool_temp,
        )
        quotient_ctx = F.normalize(quotient_ctx, dim=-1)
        routed_prompt_norm = F.normalize(routed_prompt, dim=-1)
        quotient_local_score = (quotient_ctx * routed_prompt_norm).sum(dim=-1)

        # Final scoring now matches the canonical TQR prediction path.
        fused_score = (
            (1.0 - self.fusion_beta) * quotient_local_score
            + self.fusion_beta * global_score
        )
        logits = fused_score * self.logit_scale.exp() + self.class_bias[None, :]

        return {
            "logits": logits,
            "prompt_vec": prompt_vec,
            "tqr_source_mass": tqr_diag["source_mass"],
        }


def parse_args():
    parser = build_tqr_arg_parser(
        description=(
            "TQR control: routed-local and direct-global scores with ROE"
        )
    )
    parser.set_defaults(checkpoint_dir=None)
    parsed = parser.parse_args()
    if parsed.checkpoint_dir is None:
        parsed.checkpoint_dir = (
            "data/checkpoints/TQR_ablation_routed_local_only/"
            f"{parsed.dataset}/"
        )
    return parsed


def main():
    parsed = parse_args()
    from src.data_loader.datasets import build_dataset

    set_seed(parsed.seed)
    metadata = dataset_metadata(parsed.dataset)
    parsed.num_classes = metadata["num_classes"]
    parsed.lr = metadata["lr"] if parsed.lr is None else parsed.lr
    parsed.epochs = metadata["epochs"]

    clip_path = "data/huggingface/openai/pretrained/RN50.pt"
    if parsed.pretrain_clip == "ViT16":
        clip_path = "data/huggingface/openai/pretrained/ViT-B-16.pt"
    print(f"Loading CLIP (backbone: {parsed.pretrain_clip})")
    print(
        "Control setting: Probe=G/L, Final local=routed-only, "
        "Final=G/L, Route=on, ROE=on"
    )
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
        "model_name": "tqr_routed_local_only",
    }

    print("len(val_dataset)): ", len(val_dataset))
    print("len(train_dataset)): ", len(train_dataset))
    regular_model = RoutedLocalOnlyTQRModel(
        args,
        classnames=metadata["classes"],
        clip_model=clip_model,
    ).cuda()
    regular_model = torch.nn.DataParallel(regular_model)
    ema_model = ModelEma(regular_model.module, 0.998)

    criterion = TQRObservationCorrectedAPLoss(
        class_freq=class_freq.cuda(),
        dataset_size=len(train_dataset),
        batch_size=parsed.batch_size,
    )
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
