"""Render the selected frisbee and teddy-bear TQR heatmap grid.

Default COCO-LT test cases:

* frisbee: 000000052891;
* teddy bear: 000000319696.

The heatmaps visualize the dense class-query cosine similarities before and
after TQR routing. Direct and TQR share one scale within each row. The script
performs inference only when explicitly executed and never trains the model.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
COCO_DIR = ROOT / "data" / "coco"
DEFAULT_OUTPUT_DIR = ROOT / "docs" / "figures" / "tqr_selected_cases"
SELECTED_CASES = (
    ("frisbee", "000000052891"),
    ("teddy bear", "000000319696"),
)
ROW_COLORS = ("#D65F5F", "#D39A22")
CAM_BACKGROUND_COLOR = (0.035, 0.10, 0.34)
CAM_BACKGROUND_ALPHA = 0.55
CAM_COLORS = (
    "#173B88",
    "#1764B0",
    "#18BFD0",
    "#F0E629",
    "#F39B21",
    "#D62728",
)
OVERLAY_VISIBILITY_FLOOR = 0.10
COLUMN_TITLE_PAD_PT = 5.0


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
            "Render the selected frisbee and teddy-bear Direct/TQR heatmaps "
            "as a clean two-row paper figure."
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
    parser.add_argument("--frisbee-image-id", default="000000052891")
    parser.add_argument("--teddy-bear-image-id", default="000000319696")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--topk", type=int, default=32)
    parser.add_argument("--pool-temp", type=float, default=0.5)
    parser.add_argument("--fusion-beta", type=float, default=0.2)
    parser.add_argument(
        "--allow-backbone-download",
        action="store_true",
        help="Allow torchvision ImageNet initialization before checkpoint loading.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--overlay-alpha",
        type=float,
        default=0.76,
        help="Peak blend strength of the response heatmap over the blue CAM base.",
    )
    parser.add_argument("--figure-width", type=float, default=3.35)
    parser.add_argument("--dpi", type=int, default=600)
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    required = (
        args.checkpoint,
        args.clip_checkpoint,
        args.test_list,
        args.label_file,
        args.frequency_file,
    )
    missing = [str(path) for path in required if not path.is_file()]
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
    if args.figure_width <= 0 or args.dpi <= 0:
        parser.error("--figure-width and --dpi must be positive.")


def normalize_image_id(value: str) -> str:
    stem = Path(str(value)).stem
    if not stem.isdigit():
        raise ValueError(f"Image ID must be numeric, got {value!r}.")
    return f"{int(stem):012d}"


def find_split_case(
    split_path: Path,
    image_root: Path,
    image_id: str,
    target_index: int,
) -> dict[str, Any]:
    image_id = normalize_image_id(image_id)
    with split_path.open("r", encoding="utf-8") as handle:
        for split_index, raw_line in enumerate(handle):
            tokens = raw_line.strip().split()
            if not tokens or Path(tokens[0]).stem != image_id:
                continue
            labels = [int(value) for value in tokens[1:]]
            if target_index not in labels:
                raise ValueError(
                    f"Image {image_id} does not contain target class index "
                    f"{target_index} according to {split_path}."
                )
            image_path = image_root / tokens[0]
            if not image_path.is_file():
                raise FileNotFoundError(f"Selected image does not exist: {image_path}")
            return {
                "split_index": split_index,
                "relative_path": tokens[0],
                "image_path": image_path,
                "image_id": image_id,
                "labels": labels,
            }
    raise ValueError(f"Image {image_id} is absent from {split_path}.")


def run_selected_inference(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    from PIL import Image
    from torchvision import transforms

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from experiments.visualization.visualize_tqr_hair_drier import (
        build_model,
        forward_target_case,
        load_class_frequency,
        read_class_names,
    )

    selected = (
        ("frisbee", normalize_image_id(args.frisbee_image_id)),
        ("teddy bear", normalize_image_id(args.teddy_bear_image_id)),
    )
    class_names = read_class_names(args.label_file)
    class_frequency = load_class_frequency(args.frequency_file, len(class_names))
    specs: list[dict[str, Any]] = []
    for class_name, image_id in selected:
        if class_name not in class_names:
            raise ValueError(f"Class {class_name!r} is absent from {args.label_file}.")
        target_index = class_names.index(class_name)
        specs.append(
            {
                "class_name": class_name,
                "target_index": target_index,
                **find_split_case(
                    args.test_list,
                    args.image_root,
                    image_id,
                    target_index,
                ),
            }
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
        for spec in specs:
            image = Image.open(spec["image_path"]).convert("RGB")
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
                    spec["target_index"],
                    class_names,
                )
            cases.append({**spec, **diagnostics})
    return cases, {
        "checkpoint": portable_path(args.checkpoint),
        "checkpoint_metadata": checkpoint_metadata,
    }


def smooth_map(values: np.ndarray, passes: int = 2) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    kernel = np.asarray(
        ((1.0, 2.0, 1.0), (2.0, 4.0, 2.0), (1.0, 2.0, 1.0)),
        dtype=np.float32,
    )
    kernel /= kernel.sum()
    result = values.copy()
    for _ in range(passes):
        padded = np.pad(result, 1, mode="edge")
        result = sum(
            kernel[row, column]
            * padded[row : row + values.shape[0], column : column + values.shape[1]]
            for row in range(3)
            for column in range(3)
        )
    return np.asarray(result, dtype=np.float32)


def normalize_similarity_pair(
    direct: np.ndarray,
    routed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    direct = smooth_map(direct)
    routed = smooth_map(routed)
    joined = np.concatenate((direct.reshape(-1), routed.reshape(-1)))
    value_low = float(np.percentile(joined, 5.0))
    value_high = float(np.percentile(joined, 99.0))
    if value_high <= value_low + 1e-8:
        value_low = float(np.min(joined))
        value_high = float(np.max(joined))
    scale = max(value_high - value_low, 1e-8)

    def normalize(values: np.ndarray) -> np.ndarray:
        normalized = np.clip((values - value_low) / scale, 0.0, 1.0)
        return np.power(normalized, 1.18).astype(np.float32)

    return normalize(direct), normalize(routed), {
        "shared_low": value_low,
        "shared_high": value_high,
    }


def configure_plotting() -> None:
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 7,
            "axes.titlesize": 7,
            "axes.titleweight": "regular",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def colorize_heatmap(image, normalized_map: np.ndarray, alpha: float):
    from matplotlib.colors import LinearSegmentedColormap
    from PIL import Image

    resampling = getattr(Image, "Resampling", Image).BICUBIC
    upsampled = Image.fromarray(
        normalized_map.astype(np.float32),
        mode="F",
    ).resize(image.size, resampling)
    values = np.clip(np.asarray(upsampled, dtype=np.float32), 0.0, 1.0)
    color_map = LinearSegmentedColormap.from_list("tqr_cam", CAM_COLORS, N=256)
    colors = color_map(values)[..., :3]
    source = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0

    # Establish a stable low-response plane, then reveal only stronger responses.
    background_color = np.asarray(CAM_BACKGROUND_COLOR, dtype=np.float32)
    background = (
        (1.0 - CAM_BACKGROUND_ALPHA) * source
        + CAM_BACKGROUND_ALPHA * background_color
    )
    visibility = np.clip(
        (values - OVERLAY_VISIBILITY_FLOOR) / (1.0 - OVERLAY_VISIBILITY_FLOOR),
        0.0,
        1.0,
    )
    visibility = visibility * visibility * (3.0 - 2.0 * visibility)
    local_alpha = alpha * np.power(visibility, 1.05)
    result = (
        (1.0 - local_alpha[..., None]) * background
        + local_alpha[..., None] * colors
    )
    return Image.fromarray(np.uint8(np.clip(result, 0.0, 1.0) * 255), mode="RGB")


def render_grid(
    cases: list[dict[str, Any]],
    output_stem: Path,
    width: float,
    alpha: float,
    dpi: int,
) -> tuple[list[Path], list[dict[str, float]]]:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Rectangle
    from PIL import Image

    image_ratios = []
    for case in cases:
        with Image.open(case["image_path"]) as source:
            image_ratios.append(source.height / source.width)

    horizontal_span = 0.90
    axis_width = width * horizontal_span / (3.0 + 2.0 * 0.025)
    content_height = axis_width * sum(image_ratios)
    figure_height = content_height + 0.16
    subplot_bottom = 0.015
    subplot_top = 0.91
    row_border_pad_y = 0.006
    row_border_gap = 2.0 / 72.0
    available_height = figure_height * (subplot_top - subplot_bottom)
    axes_gap = row_border_gap + 2.0 * row_border_pad_y * figure_height
    grid_hspace = 2.0 * axes_gap / (available_height - axes_gap)
    figure = plt.figure(figsize=(width, figure_height))
    grid = GridSpec(
        2,
        3,
        figure=figure,
        height_ratios=image_ratios,
        hspace=grid_hspace,
        wspace=0.025,
    )
    titles = ("Original", "Direct", "TQR")
    row_axes = []
    normalization_records: list[dict[str, float]] = []

    for row_index, case in enumerate(cases):
        image = Image.open(case["image_path"]).convert("RGB")
        direct, routed, normalization = normalize_similarity_pair(
            case["direct_similarity_map"],
            case["routed_similarity_map"],
        )
        normalization_records.append(normalization)
        panels = (
            image,
            colorize_heatmap(image, direct, alpha),
            colorize_heatmap(image, routed, alpha),
        )
        axes = []
        for column_index, panel in enumerate(panels):
            axis = figure.add_subplot(grid[row_index, column_index])
            axis.imshow(panel)
            axis.set_axis_off()
            if row_index == 0:
                axis.set_title(
                    titles[column_index],
                    pad=COLUMN_TITLE_PAD_PT,
                    fontsize=7,
                    rasterized=True,
                )
            axes.append(axis)
        row_axes.append(axes)

    figure.subplots_adjust(
        left=0.095,
        right=0.995,
        bottom=subplot_bottom,
        top=subplot_top,
    )
    figure.canvas.draw()
    row_labels = []
    for row_index, axes in enumerate(row_axes):
        boxes = [axis.get_position() for axis in axes]
        left = min(box.x0 for box in boxes) - 0.004
        right = max(box.x1 for box in boxes) + 0.004
        bottom = min(box.y0 for box in boxes) - row_border_pad_y
        top = max(box.y1 for box in boxes) + row_border_pad_y
        figure.add_artist(
            Rectangle(
                (left, bottom),
                right - left,
                top - bottom,
                transform=figure.transFigure,
                fill=False,
                edgecolor=ROW_COLORS[row_index],
                linewidth=0.8,
            )
        )
        label = figure.text(
            left - 0.01,
            0.5 * (bottom + top),
            cases[row_index]["class_name"],
            rotation=90,
            ha="center",
            va="center",
            fontsize=7,
            color=ROW_COLORS[row_index],
            rasterized=True,
        )
        row_labels.append((label, left))

    # Keep the rendered label edge a fixed print-space distance from its row.
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    label_gap = (2.0 / 72.0) / width
    for label, row_left in row_labels:
        label_box = label.get_window_extent(renderer=renderer).transformed(
            figure.transFigure.inverted()
        )
        x, y = label.get_position()
        label.set_position((x + row_left - label_gap - label_box.x1, y))

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for suffix in (".png", ".pdf"):
        output = output_stem.with_suffix(suffix)
        figure.savefig(
            output,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.01,
        )
        outputs.append(output)
    plt.close(figure)
    return outputs, normalization_records


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return portable_path(value)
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
    return value


def write_outputs(
    cases: list[dict[str, Any]],
    normalization: list[dict[str, float]],
    run_metadata: dict[str, Any],
    args: argparse.Namespace,
    figure_outputs: list[Path],
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.output_dir / "selected_case_similarity_maps.npz"
    np.savez_compressed(
        npz_path,
        image_ids=np.asarray([case["image_id"] for case in cases]),
        class_names=np.asarray([case["class_name"] for case in cases]),
        direct_similarity_maps=np.stack(
            [case["direct_similarity_map"] for case in cases]
        ),
        routed_similarity_maps=np.stack(
            [case["routed_similarity_map"] for case in cases]
        ),
        direct_topk_maps=np.stack([case["direct_map"] for case in cases]),
        routed_topk_maps=np.stack([case["routed_map"] for case in cases]),
    )
    excluded = {
        "direct_map",
        "routed_map",
        "positive_gain_map",
        "direct_similarity_map",
        "routed_similarity_map",
        "image_path",
    }
    metadata = {
        "dataset": "COCO-LT test",
        "visualization": (
            "Dense class-query cosine similarity, smoothed on the backbone "
            "grid and rendered with a blue-cyan-yellow-red CAM palette. "
            "Heatmap panels use a fixed navy low-response background. Direct "
            "and TQR use "
            "shared 5th/99th-percentile normalization within each row. "
            "Response-gated opacity leaves values below 0.10 on the navy base and "
            "smoothly increases visibility for stronger responses."
        ),
        "cases": [
            {
                **{
                    key: value
                    for key, value in case.items()
                    if key not in excluded
                },
                "image_path": portable_path(case["image_path"]),
            }
            for case in cases
        ],
        "normalization": normalization,
        "run": run_metadata,
        "outputs": [portable_path(path) for path in figure_outputs]
        + [portable_path(npz_path)],
    }
    metadata_path = args.output_dir / "selected_case_metadata.json"
    metadata["outputs"].append(portable_path(metadata_path))
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(metadata), handle, indent=2, ensure_ascii=True)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    configure_plotting()
    cases, run_metadata = run_selected_inference(args)
    figure_outputs, normalization = render_grid(
        cases,
        args.output_dir / "figure_tqr_frisbee_teddy_bear",
        args.figure_width,
        args.overlay_alpha,
        args.dpi,
    )
    write_outputs(cases, normalization, run_metadata, args, figure_outputs)

    print("Selected qualitative cases:")
    for case in cases:
        print(
            f"  {case['class_name']}: image={case['image_id']} "
            f"confidence={case['direct_probability']:.3f}->"
            f"{case['routed_probability']:.3f} "
            f"turnover={100.0 * case['topk_turnover']:.1f}%"
        )
    print(f"Wrote outputs to {portable_path(args.output_dir)}")


if __name__ == "__main__":
    main()
