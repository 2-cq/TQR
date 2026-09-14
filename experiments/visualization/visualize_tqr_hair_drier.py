"""Select and render the strongest model-derived TQR qualitative examples.

The script scans every positive image for a selected COCO-LT class, compares
the probe (Direct) and routed (TQR) class queries from the same trained
checkpoint, ranks the resulting spatial changes, and exports:

* a CSV/JSON record of every candidate and its routing diagnostics;
* a contact sheet sorted by the qualitative selection score;
* a four-panel diagnostic plate for every candidate; and
* a clean Original/Direct/TQR triptych for the highest-ranked case.

All heatmaps are the actual top-k pooling weights used by TQR.  The script
does not use Grad-CAM and does not synthesize or manually edit activations.
When COCO instance annotations are available, target-region retrieval gain is
included in ranking and the target boxes are drawn on the outputs.

This file performs inference only when explicitly executed.  It does not
modify or train the canonical model.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import sys
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
COCO_DIR = ROOT / "data" / "coco"
DEFAULT_OUTPUT_ROOT = ROOT / "docs" / "figures"


def portable_path(path: Path) -> str:
    """Return a package-relative path without exposing the host filesystem."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Rank positive COCO-LT test images for a selected class and "
            "render model-derived Direct/TQR top-k retrieval maps."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--clip-checkpoint",
        type=Path,
        default=ROOT / "data" / "huggingface" / "openai" / "pretrained" / "RN50.pt",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=COCO_DIR / "data",
        help="Directory containing val2017/ as referenced by coco_lt_test.txt.",
    )
    parser.add_argument(
        "--test-list", type=Path, default=COCO_DIR / "coco_lt_test.txt"
    )
    parser.add_argument(
        "--label-file", type=Path, default=COCO_DIR / "coco_labels.txt"
    )
    parser.add_argument(
        "--frequency-file", type=Path, default=COCO_DIR / "class_freq.pkl"
    )
    parser.add_argument(
        "--instances-json",
        type=Path,
        default=COCO_DIR / "annotations" / "instances_val2017.json",
        help=(
            "Optional COCO instances file. If present, target boxes and "
            "target-region retrieval gain are used."
        ),
    )
    parser.add_argument("--target-class", default="hair drier")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--pool-temp", type=float, default=0.5)
    parser.add_argument("--fusion-beta", type=float, default=0.2)
    parser.add_argument(
        "--allow-backbone-download",
        action="store_true",
        help=(
            "Allow torchvision to initialize ResNet-50 from ImageNet weights. "
            "By default the script initializes without a download because the "
            "trained checkpoint immediately replaces all model weights."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Output directory. Defaults to docs/figures/tqr_<target-class>."
        ),
    )
    parser.add_argument("--contact-limit", type=int, default=12)
    parser.add_argument(
        "--candidate-plate-limit",
        type=int,
        default=12,
        help="Maximum number of ranked four-panel candidate plates to render.",
    )
    parser.add_argument(
        "--selected-rank",
        type=int,
        default=1,
        help=(
            "First ranked candidate exported as a clean paper triptych. "
            "Use 2 to inspect the second-best visual case."
        ),
    )
    parser.add_argument("--paper-cases", type=int, default=1)
    parser.add_argument("--overlay-alpha", type=float, default=0.72)
    parser.add_argument("--paper-width", type=float, default=3.35)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--skip-candidate-plates",
        action="store_true",
        help="Only write the contact sheet and top-ranked paper figures.",
    )
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    required_files = (
        args.checkpoint,
        args.clip_checkpoint,
        args.test_list,
        args.label_file,
        args.frequency_file,
    )
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        parser.error("Missing required files: " + ", ".join(missing))
    if not args.image_root.is_dir():
        parser.error(f"Image root does not exist: {args.image_root}")
    if args.image_size <= 0 or args.topk <= 0 or args.pool_temp <= 0:
        parser.error("--image-size, --topk, and --pool-temp must be positive.")
    if not 0.0 <= args.fusion_beta <= 1.0:
        parser.error("--fusion-beta must be in [0, 1].")
    if not 0.0 < args.overlay_alpha <= 1.0:
        parser.error("--overlay-alpha must be in (0, 1].")
    if (
        args.contact_limit <= 0
        or args.candidate_plate_limit <= 0
        or args.paper_cases <= 0
        or args.selected_rank <= 0
    ):
        parser.error(
            "--contact-limit, --candidate-plate-limit, --paper-cases, and "
            "--selected-rank must be positive."
        )


def class_slug(class_name: str) -> str:
    slug = "_".join(class_name.strip().lower().replace("-", " ").split())
    slug = "".join(character for character in slug if character.isalnum() or character == "_")
    if not slug:
        raise ValueError(f"Cannot form an output name from class {class_name!r}.")
    return slug


def read_class_names(path: Path) -> list[str]:
    names: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                names.append(line.rsplit(maxsplit=1)[0])
    if not names:
        raise ValueError(f"No class names found in {path}.")
    return names


def load_class_frequency(path: Path, class_count: int) -> np.ndarray:
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict) or "class_freq" not in payload:
        raise ValueError(f"{path} does not contain class_freq.")
    values = np.asarray(payload["class_freq"], dtype=np.float32).reshape(-1)
    if values.size != class_count:
        raise ValueError(
            f"Expected {class_count} class frequencies, found {values.size}."
        )
    return values


def read_positive_candidates(
    split_path: Path,
    image_root: Path,
    target_index: int,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    with split_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            tokens = raw_line.strip().split()
            if not tokens:
                continue
            labels = [int(value) for value in tokens[1:]]
            if target_index not in labels:
                continue
            relative_path = Path(tokens[0])
            candidates.append(
                {
                    "split_index": line_number - 1,
                    "relative_path": relative_path.as_posix(),
                    "image_path": image_root / relative_path,
                    "image_id": relative_path.stem,
                    "labels": labels,
                }
            )
    if not candidates:
        raise ValueError(
            f"No positive samples for class index {target_index} in {split_path}."
        )
    missing = [str(case["image_path"]) for case in candidates if not case["image_path"].is_file()]
    if missing:
        preview = ", ".join(missing[:4])
        suffix = " ..." if len(missing) > 4 else ""
        raise FileNotFoundError(
            f"{len(missing)} positive images are missing under {image_root}: "
            f"{preview}{suffix}"
        )
    return candidates


def load_target_boxes(
    instances_path: Path,
    target_class: str,
) -> tuple[dict[str, list[list[float]]], dict[str, Any]]:
    if not instances_path.is_file():
        warnings.warn(
            f"COCO instances file not found at {instances_path}; ranking will "
            "use routing diagnostics without target-region localization."
        )
        return {}, {"available": False, "path": portable_path(instances_path)}

    with instances_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    category = next(
        (item for item in payload.get("categories", []) if item.get("name") == target_class),
        None,
    )
    if category is None:
        raise ValueError(f"Class {target_class!r} is absent from {instances_path}.")
    category_id = int(category["id"])
    boxes: dict[str, list[list[float]]] = {}
    for annotation in payload.get("annotations", []):
        if int(annotation.get("category_id", -1)) != category_id:
            continue
        image_id = f"{int(annotation['image_id']):012d}"
        bbox = [float(value) for value in annotation["bbox"]]
        boxes.setdefault(image_id, []).append(bbox)
    return boxes, {
        "available": True,
        "path": portable_path(instances_path),
        "category_id": category_id,
    }


def _instantiate_model_without_download(model_class, model_args, class_names, clip_model):
    import torchvision.models as tv_models

    original_resnet50 = tv_models.resnet50

    def local_resnet50(*args, **kwargs):
        kwargs["weights"] = None
        return original_resnet50(*args, **kwargs)

    tv_models.resnet50 = local_resnet50
    try:
        return model_class(model_args, classnames=class_names, clip_model=clip_model)
    finally:
        tv_models.resnet50 = original_resnet50


def build_model(
    args: argparse.Namespace,
    class_names: list[str],
    class_frequency: np.ndarray,
):
    import clip
    import torch

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from experiments.visualization.plot_coco_lt_routing_analysis import (
        load_checkpoint_into_model,
    )
    from src.models.tqr import MyModel

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    clip_model, _ = clip.load(str(args.clip_checkpoint), device="cpu", jit=False)
    model_args = {
        "num_classes": len(class_names),
        "drop": 0.0,
        "train": False,
        "topk": args.topk,
        "pool_temp": args.pool_temp,
        "fusion_beta": args.fusion_beta,
        "class_freq": class_frequency,
    }
    if args.allow_backbone_download:
        model = MyModel(model_args, classnames=class_names, clip_model=clip_model)
    else:
        model = _instantiate_model_without_download(
            MyModel, model_args, class_names, clip_model
        )
    checkpoint_metadata = load_checkpoint_into_model(model, args.checkpoint)
    model.to(device).eval()
    return model, device, checkpoint_metadata


def selected_topk_map(
    scores: np.ndarray,
    indices: np.ndarray,
    spatial_hw: tuple[int, int],
    temperature: float,
) -> np.ndarray:
    """Scatter selected top-k scores into the exact normalized pooling map."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    height, width = spatial_hw
    if scores.size != indices.size:
        raise ValueError("Top-k scores and indices must have equal length.")
    if np.any(indices < 0) or np.any(indices >= height * width):
        raise ValueError("Top-k index lies outside the spatial feature map.")
    shifted = scores / float(temperature)
    shifted -= np.max(shifted)
    weights = np.exp(shifted)
    weights /= np.sum(weights)
    flat = np.zeros(height * width, dtype=np.float32)
    flat[indices] = weights.astype(np.float32)
    return flat.reshape(height, width)


def box_coverage_map(
    boxes: list[list[float]],
    image_size: tuple[int, int],
    spatial_hw: tuple[int, int],
) -> np.ndarray | None:
    if not boxes:
        return None
    from PIL import Image, ImageDraw

    width, height = image_size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for x, y, box_width, box_height in boxes:
        draw.rectangle(
            (x, y, x + box_width, y + box_height),
            fill=255,
        )
    grid_height, grid_width = spatial_hw
    resampling = getattr(Image, "Resampling", Image).BOX
    coverage = mask.resize((grid_width, grid_height), resampling)
    return np.asarray(coverage, dtype=np.float32) / 255.0


def _map_metrics(
    direct_map: np.ndarray,
    routed_map: np.ndarray,
    direct_indices: np.ndarray,
    routed_indices: np.ndarray,
) -> dict[str, float]:
    direct_set = set(np.asarray(direct_indices, dtype=np.int64).tolist())
    routed_set = set(np.asarray(routed_indices, dtype=np.int64).tolist())
    intersection = len(direct_set & routed_set)
    union = len(direct_set | routed_set)
    overlap = intersection / max(len(direct_set), 1)
    difference = routed_map - direct_map
    return {
        "map_l1_delta": float(np.abs(difference).sum()),
        "positive_gain_mass": float(np.maximum(difference, 0.0).sum()),
        "topk_overlap": float(overlap),
        "topk_turnover": float(1.0 - overlap),
        "topk_jaccard": float(intersection / max(union, 1)),
    }


def forward_target_case(
    model,
    image_tensor,
    target_index: int,
    class_names: list[str],
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from experiments.visualization.plot_coco_lt_routing_analysis import (
        topk_aggregate_with_indices,
    )
    from src.models.tqr import quotient_space_prompts

    prompt_vec = model.encode_prompts()
    token_features = model.encode_backbone_tokens(image_tensor)
    token_count = int(token_features.shape[1])
    side = int(round(math.sqrt(token_count)))
    if side * side != token_count:
        raise ValueError(
            f"Expected a square feature map, found {token_count} spatial tokens."
        )
    spatial_hw = (side, side)

    direct_ctx, direct_scores, direct_indices = topk_aggregate_with_indices(
        token_features,
        prompt_vec,
        model.topk_pool.k,
        model.topk_pool.pool_temp,
    )
    global_feature = model.global_adapter(token_features.mean(dim=1))
    prompt_norm = F.normalize(prompt_vec, dim=-1)
    direct_ctx_norm = F.normalize(direct_ctx, dim=-1)
    global_norm = F.normalize(global_feature, dim=-1)
    direct_local_score = (direct_ctx_norm * prompt_norm.unsqueeze(0)).sum(dim=-1)
    global_score = torch.matmul(global_norm, prompt_norm.t())
    base_fused_score = (
        (1.0 - model.fusion_beta) * direct_local_score
        + model.fusion_beta * global_score
    )
    direct_logits = (
        base_fused_score * model.logit_scale.exp() + model.class_bias.unsqueeze(0)
    )

    routed_prompt, route_diagnostics = quotient_space_prompts(
        prompt_vec=prompt_vec,
        guide_logits=direct_logits,
        reliability=model.tqr_reliability,
        tail_deficit=model.tqr_tail_deficit,
    )
    routed_ctx, routed_scores, routed_indices = topk_aggregate_with_indices(
        token_features,
        routed_prompt,
        model.topk_pool.k,
        model.topk_pool.pool_temp,
    )
    routed_ctx_norm = F.normalize(routed_ctx, dim=-1)
    routed_prompt_norm = F.normalize(routed_prompt, dim=-1)
    routed_local_score = (routed_ctx_norm * routed_prompt_norm).sum(dim=-1)
    final_local_score = routed_local_score
    final_fused_score = (
        (1.0 - model.fusion_beta) * final_local_score
        + model.fusion_beta * global_score
    )
    routed_logits = (
        final_fused_score * model.logit_scale.exp() + model.class_bias.unsqueeze(0)
    )

    direct_selected_scores = direct_scores[0, :, target_index].float().cpu().numpy()
    routed_selected_scores = routed_scores[0, :, target_index].float().cpu().numpy()
    direct_selected_indices = direct_indices[0, :, target_index].cpu().numpy()
    routed_selected_indices = routed_indices[0, :, target_index].cpu().numpy()
    direct_map = selected_topk_map(
        direct_selected_scores,
        direct_selected_indices,
        spatial_hw,
        model.topk_pool.pool_temp,
    )
    routed_map = selected_topk_map(
        routed_selected_scores,
        routed_selected_indices,
        spatial_hw,
        model.topk_pool.pool_temp,
    )

    source_weights = (
        route_diagnostics["explain_weight"][0, target_index]
        .detach()
        .float()
        .cpu()
        .numpy()
    )
    source_order = np.argsort(source_weights)[::-1]
    top_sources = [
        {
            "class_index": int(index),
            "class_name": class_names[int(index)],
            "weight": float(source_weights[index]),
        }
        for index in source_order[:3]
    ]
    target_prompt = prompt_norm[target_index]
    target_routed_prompt = routed_prompt_norm[0, target_index]
    query_cosine = float((target_prompt * target_routed_prompt).sum().item())
    direct_probability = float(torch.sigmoid(direct_logits[0, target_index]).item())
    routed_probability = float(torch.sigmoid(routed_logits[0, target_index]).item())
    token_norm = F.normalize(token_features, dim=-1)
    direct_similarity_map = (
        torch.einsum("bnd,cd->bnc", token_norm, prompt_norm)[0, :, target_index]
        .detach()
        .float()
        .cpu()
        .numpy()
        .reshape(spatial_hw)
    )
    routed_similarity_map = (
        torch.einsum("bnd,bcd->bnc", token_norm, routed_prompt_norm)[
            0, :, target_index
        ]
        .detach()
        .float()
        .cpu()
        .numpy()
        .reshape(spatial_hw)
    )

    result: dict[str, Any] = {
        "spatial_hw": spatial_hw,
        "direct_map": direct_map,
        "routed_map": routed_map,
        "positive_gain_map": np.maximum(routed_map - direct_map, 0.0),
        "direct_similarity_map": direct_similarity_map,
        "routed_similarity_map": routed_similarity_map,
        "direct_logit": float(direct_logits[0, target_index].item()),
        "routed_logit": float(routed_logits[0, target_index].item()),
        "direct_probability": direct_probability,
        "routed_probability": routed_probability,
        "probability_gain": routed_probability - direct_probability,
        "direct_local_score": float(direct_local_score[0, target_index].item()),
        "routed_local_score": float(routed_local_score[0, target_index].item()),
        "final_local_score": float(final_local_score[0, target_index].item()),
        "source_mass": float(
            route_diagnostics["source_mass"][0, target_index].item()
        ),
        "query_cosine": query_cosine,
        "query_shift": 1.0 - query_cosine,
        "top_sources": top_sources,
    }
    result.update(
        _map_metrics(
            direct_map,
            routed_map,
            direct_selected_indices,
            routed_selected_indices,
        )
    )
    return result


def _scaled_rank(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    scores = np.zeros_like(array)
    if not np.any(finite):
        return scores
    finite_values = array[finite]
    if finite_values.size == 1 or np.allclose(finite_values, finite_values[0]):
        scores[finite] = 0.5
        return scores
    order = np.argsort(finite_values, kind="stable")
    ranks = np.empty(finite_values.size, dtype=np.float64)
    ranks[order] = np.arange(finite_values.size, dtype=np.float64)
    ranks /= finite_values.size - 1
    scores[finite] = ranks
    return scores


def rank_cases(cases: list[dict[str, Any]], use_target_region: bool) -> None:
    metrics = {
        "positive_gain_mass": _scaled_rank(
            [float(case["positive_gain_mass"]) for case in cases]
        ),
        "topk_turnover": _scaled_rank(
            [float(case["topk_turnover"]) for case in cases]
        ),
        "probability_gain": _scaled_rank(
            [float(case["probability_gain"]) for case in cases]
        ),
        "source_mass": _scaled_rank(
            [float(case["source_mass"]) for case in cases]
        ),
    }
    if use_target_region:
        metrics["target_region_mass_gain"] = _scaled_rank(
            [float(case["target_region_mass_gain"]) for case in cases]
        )
        weights = {
            "target_region_mass_gain": 0.35,
            "positive_gain_mass": 0.30,
            "topk_turnover": 0.20,
            "probability_gain": 0.10,
            "source_mass": 0.05,
        }
    else:
        weights = {
            "positive_gain_mass": 0.40,
            "topk_turnover": 0.30,
            "probability_gain": 0.20,
            "source_mass": 0.10,
        }

    for index, case in enumerate(cases):
        score = sum(weight * metrics[name][index] for name, weight in weights.items())
        probability_success = float(case["probability_gain"]) > 0.0
        region_success = (
            not use_target_region or float(case["target_region_mass_gain"]) > 0.0
        )
        case["selection_score"] = float(score)
        case["successful_shift"] = bool(probability_success and region_success)

    cases.sort(
        key=lambda case: (
            bool(case["successful_shift"]),
            float(case["selection_score"]),
        ),
        reverse=True,
    )
    for rank, case in enumerate(cases, start=1):
        case["rank"] = rank


def _draw_boxes(axis, boxes: list[list[float]]) -> None:
    if not boxes:
        return
    from matplotlib.patches import Rectangle

    for x, y, width, height in boxes:
        axis.add_patch(
            Rectangle(
                (x, y),
                width,
                height,
                fill=False,
                edgecolor="#00E5FF",
                linewidth=1.1,
            )
        )


def _draw_image(axis, image, boxes: list[list[float]]) -> None:
    axis.imshow(image)
    _draw_boxes(axis, boxes)
    axis.set_axis_off()


def _draw_overlay(
    axis,
    image,
    heatmap: np.ndarray,
    shared_max: float,
    boxes: list[list[float]],
    alpha: float,
) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image

    axis.imshow(image)
    normalized = np.clip(heatmap / max(shared_max, 1e-12), 0.0, 1.0)
    rgba = plt.get_cmap("inferno")(normalized)
    rgba[..., 3] = alpha * np.power(normalized, 0.55)
    overlay = Image.fromarray(np.uint8(np.clip(rgba, 0.0, 1.0) * 255), "RGBA")
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    overlay = overlay.resize(image.size, resampling)
    axis.imshow(overlay)
    _draw_boxes(axis, boxes)
    axis.set_axis_off()


def _configure_matplotlib() -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "axes.titleweight": "regular",
            "axes.titlesize": 8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def render_case_plate(
    case: dict[str, Any],
    target_class: str,
    output_path: Path,
    alpha: float,
    dpi: int,
) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image

    image = Image.open(case["image_path"]).convert("RGB")
    shared_max = max(float(case["direct_map"].max()), float(case["routed_map"].max()))
    gain_max = max(float(case["positive_gain_map"].max()), 1e-12)
    figure, axes = plt.subplots(1, 4, figsize=(7.2, 2.15))
    _draw_image(axes[0], image, case["boxes"])
    _draw_overlay(
        axes[1], image, case["direct_map"], shared_max, case["boxes"], alpha
    )
    _draw_overlay(
        axes[2], image, case["routed_map"], shared_max, case["boxes"], alpha
    )
    _draw_overlay(
        axes[3], image, case["positive_gain_map"], gain_max, case["boxes"], alpha
    )
    for axis, title in zip(
        axes,
        ("Original", "Direct", "TQR", "Positive gain"),
    ):
        axis.set_title(title, pad=3)
    source = case["top_sources"][0]
    region_text = ""
    if np.isfinite(case["target_region_mass_gain"]):
        region_text = f" | target mass {case['target_region_mass_gain']:+.3f}"
    figure.suptitle(
        f"#{case['rank']}  {case['image_id']}  |  {target_class}  |  "
        f"source: {source['class_name']} ({source['weight']:.2f})  |  "
        f"prob. {case['direct_probability']:.3f}->{case['routed_probability']:.3f}  |  "
        f"turnover {100.0 * case['topk_turnover']:.1f}%{region_text}",
        fontsize=8,
        y=0.995,
    )
    figure.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.88, wspace=0.025)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


def render_clean_triptych(
    case: dict[str, Any],
    output_stem: Path,
    alpha: float,
    dpi: int,
    figure_width: float,
) -> list[Path]:
    import matplotlib.pyplot as plt
    from PIL import Image

    image = Image.open(case["image_path"]).convert("RGB")
    aspect = image.height / max(image.width, 1)
    figure_height = max(1.05, figure_width * aspect / 3.0 + 0.22)
    figure, axes = plt.subplots(1, 3, figsize=(figure_width, figure_height))
    shared_max = max(float(case["direct_map"].max()), float(case["routed_map"].max()))
    _draw_image(axes[0], image, case["boxes"])
    _draw_overlay(
        axes[1], image, case["direct_map"], shared_max, case["boxes"], alpha
    )
    _draw_overlay(
        axes[2], image, case["routed_map"], shared_max, case["boxes"], alpha
    )
    for axis, title in zip(axes, ("Original", "Direct", "TQR")):
        axis.set_title(title, pad=2, fontsize=7)
    figure.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.90, wspace=0.025)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for suffix in (".png", ".pdf"):
        output_path = output_stem.with_suffix(suffix)
        figure.savefig(
            output_path,
            dpi=dpi if suffix == ".png" else 300,
            bbox_inches="tight",
            pad_inches=0.01,
        )
        outputs.append(output_path)
    plt.close(figure)
    return outputs


def render_contact_sheet(
    cases: list[dict[str, Any]],
    target_class: str,
    output_path: Path,
    alpha: float,
    dpi: int,
) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image

    rows = len(cases)
    figure, axes = plt.subplots(rows, 4, figsize=(8.1, max(2.0, rows * 1.75)))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)
    column_titles = ("Original", "Direct", "TQR", "Positive gain")
    for row_index, case in enumerate(cases):
        image = Image.open(case["image_path"]).convert("RGB")
        shared_max = max(
            float(case["direct_map"].max()), float(case["routed_map"].max())
        )
        gain_max = max(float(case["positive_gain_map"].max()), 1e-12)
        _draw_image(axes[row_index, 0], image, case["boxes"])
        _draw_overlay(
            axes[row_index, 1],
            image,
            case["direct_map"],
            shared_max,
            case["boxes"],
            alpha,
        )
        _draw_overlay(
            axes[row_index, 2],
            image,
            case["routed_map"],
            shared_max,
            case["boxes"],
            alpha,
        )
        _draw_overlay(
            axes[row_index, 3],
            image,
            case["positive_gain_map"],
            gain_max,
            case["boxes"],
            alpha,
        )
        source = case["top_sources"][0]
        axes[row_index, 0].text(
            0.02,
            0.03,
            f"#{case['rank']} {case['image_id']}\n"
            f"source={source['class_name']} ({source['weight']:.2f})  "
            f"rank={case['selection_score']:.2f}",
            transform=axes[row_index, 0].transAxes,
            fontsize=6.5,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.58, "pad": 1.2, "edgecolor": "none"},
        )
        axes[row_index, 1].text(
            0.02,
            0.03,
            f"conf.={case['direct_probability']:.3f}",
            transform=axes[row_index, 1].transAxes,
            fontsize=6,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.58, "pad": 1.2, "edgecolor": "none"},
        )
        axes[row_index, 2].text(
            0.02,
            0.03,
            f"conf.={case['routed_probability']:.3f}",
            transform=axes[row_index, 2].transAxes,
            fontsize=6,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.58, "pad": 1.2, "edgecolor": "none"},
        )
        axes[row_index, 3].text(
            0.02,
            0.03,
            f"turnover={100.0 * case['topk_turnover']:.1f}%",
            transform=axes[row_index, 3].transAxes,
            fontsize=6,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.58, "pad": 1.2, "edgecolor": "none"},
        )
    for column_index, title in enumerate(column_titles):
        axes[0, column_index].set_title(title, pad=4, fontsize=8)
    figure.suptitle(
        f"Ranked {target_class} routing cases",
        fontsize=10,
        y=0.998,
    )
    figure.subplots_adjust(
        left=0.005,
        right=0.995,
        bottom=0.005,
        top=0.97,
        hspace=0.035,
        wspace=0.025,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)


def _serializable_case(case: dict[str, Any]) -> dict[str, Any]:
    result = {
        key: value
        for key, value in case.items()
        if key not in {"direct_map", "routed_map", "positive_gain_map", "image_path"}
    }
    result["image_path"] = portable_path(Path(case["image_path"]))
    result["spatial_hw"] = list(case["spatial_hw"])
    return result


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    try:
        import torch

        if torch.is_tensor(value):
            return value.detach().cpu().tolist()
    except ImportError:
        pass
    if isinstance(value, Path):
        return portable_path(value)
    return value


def write_statistics(
    cases: list[dict[str, Any]],
    output_dir: Path,
    target_class: str,
    target_index: int,
    args: argparse.Namespace,
    checkpoint_metadata: dict[str, Any],
    annotation_metadata: dict[str, Any],
    figure_outputs: list[Path],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_slug = class_slug(target_class)
    csv_path = output_dir / f"{artifact_slug}_ranked_cases.csv"
    fieldnames = (
        "rank",
        "selection_score",
        "successful_shift",
        "image_id",
        "relative_path",
        "direct_probability",
        "routed_probability",
        "probability_gain",
        "direct_logit",
        "routed_logit",
        "direct_local_score",
        "routed_local_score",
        "final_local_score",
        "map_l1_delta",
        "positive_gain_mass",
        "topk_overlap",
        "topk_turnover",
        "topk_jaccard",
        "query_cosine",
        "query_shift",
        "source_mass",
        "top_source_class",
        "top_source_weight",
        "target_region_mass_direct",
        "target_region_mass_routed",
        "target_region_mass_gain",
        "target_box_area_fraction",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for case in cases:
            source = case["top_sources"][0]
            row = {key: case.get(key) for key in fieldnames}
            row["top_source_class"] = source["class_name"]
            row["top_source_weight"] = source["weight"]
            writer.writerow(row)

    npz_path = output_dir / f"{artifact_slug}_heatmaps.npz"
    np.savez_compressed(
        npz_path,
        image_ids=np.asarray([case["image_id"] for case in cases]),
        direct_maps=np.stack([case["direct_map"] for case in cases]),
        routed_maps=np.stack([case["routed_map"] for case in cases]),
        positive_gain_maps=np.stack([case["positive_gain_map"] for case in cases]),
        selection_scores=np.asarray(
            [case["selection_score"] for case in cases], dtype=np.float32
        ),
    )

    metadata = {
        "dataset": "COCO-LT test",
        "target_class": target_class,
        "target_class_index": target_index,
        "candidate_count": len(cases),
        "checkpoint": portable_path(args.checkpoint),
        "checkpoint_metadata": checkpoint_metadata,
        "clip_checkpoint": portable_path(args.clip_checkpoint),
        "image_root": portable_path(args.image_root),
        "topk": args.topk,
        "pool_temperature": args.pool_temp,
        "fusion_beta": args.fusion_beta,
        "selected_rank": args.selected_rank,
        "paper_cases": args.paper_cases,
        "heatmap_definition": (
            "Top-k class-query similarity weights normalized by the model's "
            "pooling softmax and scattered back to the backbone spatial grid."
        ),
        "direct_definition": (
            "Probe query before quotient routing, evaluated inside the same "
            "trained full-TQR checkpoint."
        ),
        "ranking": (
            "With boxes: 0.35 target-region gain + 0.30 positive map gain + "
            "0.20 top-k turnover + 0.10 probability gain + 0.05 source mass, "
            "using within-class scaled ranks. Without boxes, weights are "
            "0.40/0.30/0.20/0.10 for the latter four terms."
        ),
        "annotations": annotation_metadata,
        "outputs": [portable_path(path) for path in figure_outputs]
        + [portable_path(csv_path), portable_path(npz_path)],
        "cases": [_serializable_case(case) for case in cases],
    }
    json_path = output_dir / f"{artifact_slug}_ranked_cases.json"
    metadata["outputs"].append(portable_path(json_path))
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(metadata), handle, indent=2, ensure_ascii=True)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    artifact_slug = class_slug(args.target_class)
    if args.output_dir is None:
        args.output_dir = DEFAULT_OUTPUT_ROOT / f"tqr_{artifact_slug}"
    validate_args(parser, args)
    _configure_matplotlib()

    import torch
    from PIL import Image
    from torchvision import transforms

    class_names = read_class_names(args.label_file)
    try:
        target_index = class_names.index(args.target_class)
    except ValueError as error:
        raise ValueError(
            f"Target class {args.target_class!r} is absent from {args.label_file}."
        ) from error
    class_frequency = load_class_frequency(args.frequency_file, len(class_names))
    candidates = read_positive_candidates(
        args.test_list,
        args.image_root,
        target_index,
    )
    if args.target_class == "hair drier" and len(candidates) != 9:
        warnings.warn(
            f"Expected 9 COCO-LT hair-drier test positives, found {len(candidates)}."
        )

    boxes_by_image, annotation_metadata = load_target_boxes(
        args.instances_json,
        args.target_class,
    )
    model, device, checkpoint_metadata = build_model(
        args,
        class_names,
        class_frequency,
    )
    interpolation = getattr(transforms, "InterpolationMode", None)
    bicubic = interpolation.BICUBIC if interpolation is not None else Image.BICUBIC
    preprocess = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size), interpolation=bicubic),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )

    cases: list[dict[str, Any]] = []
    with torch.inference_mode():
        for candidate in candidates:
            image = Image.open(candidate["image_path"]).convert("RGB")
            image_tensor = preprocess(image).unsqueeze(0).to(device)
            amp_context = (
                torch.autocast(device_type="cuda")
                if device.type == "cuda"
                else nullcontext()
            )
            with amp_context:
                diagnostics = forward_target_case(
                    model,
                    image_tensor,
                    target_index,
                    class_names,
                )
            boxes = boxes_by_image.get(candidate["image_id"], [])
            coverage = box_coverage_map(
                boxes,
                image.size,
                diagnostics["spatial_hw"],
            )
            if coverage is None:
                direct_region_mass = float("nan")
                routed_region_mass = float("nan")
                region_mass_gain = float("nan")
                area_fraction = float("nan")
            else:
                direct_region_mass = float((diagnostics["direct_map"] * coverage).sum())
                routed_region_mass = float((diagnostics["routed_map"] * coverage).sum())
                region_mass_gain = routed_region_mass - direct_region_mass
                area_fraction = float(
                    sum(width * height for _, _, width, height in boxes)
                    / max(image.width * image.height, 1)
                )
            case = {
                **candidate,
                **diagnostics,
                "boxes": boxes,
                "target_region_mass_direct": direct_region_mass,
                "target_region_mass_routed": routed_region_mass,
                "target_region_mass_gain": region_mass_gain,
                "target_box_area_fraction": area_fraction,
            }
            cases.append(case)

    use_target_region = any(
        np.isfinite(case["target_region_mass_gain"]) for case in cases
    )
    rank_cases(cases, use_target_region=use_target_region)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_outputs: list[Path] = []

    contact_cases = cases[: min(args.contact_limit, len(cases))]
    contact_path = args.output_dir / f"{artifact_slug}_ranked_contact_sheet.png"
    render_contact_sheet(
        contact_cases,
        args.target_class,
        contact_path,
        args.overlay_alpha,
        min(args.dpi, 300),
    )
    figure_outputs.append(contact_path)

    if not args.skip_candidate_plates:
        candidate_dir = args.output_dir / "candidates"
        for case in cases[: min(args.candidate_plate_limit, len(cases))]:
            plate_path = candidate_dir / (
                f"rank_{case['rank']:02d}_{case['image_id']}_diagnostic.png"
            )
            render_case_plate(
                case,
                args.target_class,
                plate_path,
                args.overlay_alpha,
                min(args.dpi, 300),
            )
            figure_outputs.append(plate_path)

    selected_start = args.selected_rank - 1
    if selected_start >= len(cases):
        raise ValueError(
            f"--selected-rank {args.selected_rank} exceeds the {len(cases)} "
            "available positive cases."
        )
    selected_cases = cases[
        selected_start : min(selected_start + args.paper_cases, len(cases))
    ]
    for case in selected_cases:
        output_stem = args.output_dir / (
            f"{artifact_slug}_rank_{case['rank']:02d}_"
            f"{case['image_id']}_triptych"
        )
        figure_outputs.extend(
            render_clean_triptych(
                case,
                output_stem,
                args.overlay_alpha,
                args.dpi,
                args.paper_width,
            )
        )

    write_statistics(
        cases,
        args.output_dir,
        args.target_class,
        target_index,
        args,
        checkpoint_metadata,
        annotation_metadata,
        figure_outputs,
    )
    selected = selected_cases[0]
    source = selected["top_sources"][0]
    print(f"Found {len(cases)} positive {args.target_class!r} test images.")
    print(
        f"Selected case: rank={selected['rank']} image={selected['image_id']} "
        f"score={selected['selection_score']:.3f} "
        f"probability_gain={selected['probability_gain']:+.4f} "
        f"turnover={100.0 * selected['topk_turnover']:.1f}% "
        f"source={source['class_name']}"
    )
    print(f"Wrote outputs to {portable_path(args.output_dir)}")


if __name__ == "__main__":
    main()
