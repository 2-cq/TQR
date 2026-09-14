# TQR

Official implementation of **Tail-class Quotient Routing (TQR)** for the paper:

> *Beyond Frequency Imbalance: Correcting Co-occurrence Bias for Long-Tailed Multi-Label Recognition*

TQR addresses co-occurrence imbalance at two coupled levels:

- **Feature level:** parameter-free, two-pass quotient routing recovers tail-class visual cues from the residual feature space.
- **Supervision level:** observation-corrected AP loss compensates for class-dependent observation probabilities.

The canonical prediction fuses routed-local and direct-global scores with a fixed `fusion_beta`. Direct global-local fused logits guide the probe only.

## Repository contents

- `train_tqr.py`: canonical TQR training entry point.
- `src/models/tqr.py`: TQR model and quotient-routing implementation.
- `src/loss_functions/tqr_loss.py`: observation-corrected AP loss.
- `experiments/tqr_train_utils.py`: shared dataset and training configuration.
- `utils/LT_engine_tqr.py`: training and evaluation engine.
- `experiments/ablations/`: component and transfer experiments used in the paper.
- `experiments/visualization/`: routing-analysis and qualitative-visualization scripts.
- `data/`: COCO-LT/VOC-LT split files, labels, captions, and class-frequency statistics.
- `clip/`: the OpenAI CLIP code required by the cached text-feature initialization.

Large image datasets, pretrained weights, checkpoints, generated figures, logs, and private project documents are intentionally excluded.

## Environment

The reference environment uses Python 3.10, PyTorch 1.12.1, and torchvision 0.13.1.

```bash
pip install -r requirements.txt
```

## Data and pretrained weights

Run the following commands from the repository root. They assume `wget`, `unzip`, and `tar` are available.

### COCO-LT

The included COCO-LT lists reference the official COCO 2017 train and validation images.

```bash
mkdir -p data/coco/data

wget -c http://images.cocodataset.org/zips/train2017.zip \
  -O data/coco/data/train2017.zip
wget -c http://images.cocodataset.org/zips/val2017.zip \
  -O data/coco/data/val2017.zip

unzip -q data/coco/data/train2017.zip -d data/coco/data
unzip -q data/coco/data/val2017.zip -d data/coco/data
```

### VOC-LT

The included VOC-LT training list uses VOC2012 train/validation images; the test list uses VOC2007 test images.

```bash
mkdir -p data/voc

wget -c \
  http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar \
  -O data/voc/VOCtrainval_11-May-2012.tar
wget -c \
  http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar \
  -O data/voc/VOCtest_06-Nov-2007.tar

tar -xf data/voc/VOCtrainval_11-May-2012.tar -C data/voc
tar -xf data/voc/VOCtest_06-Nov-2007.tar -C data/voc
```

### Pretrained models

The default configuration uses CLIP RN50 for frozen, cached text initialization and TorchVision ResNet-50 `IMAGENET1K_V2` weights for the visual backbone.

```bash
mkdir -p data/huggingface/openai/pretrained

wget -c \
  https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt \
  -O data/huggingface/openai/pretrained/RN50.pt
```

TorchVision downloads its ResNet-50 weights automatically on first use if they are not already cached.

## Main experiments

COCO-LT uses 100 epochs and VOC-LT uses 80 epochs by default.

```bash
# COCO-LT
python train_tqr.py --dataset coco-lt

# VOC-LT
python train_tqr.py --dataset voc-lt
```

## Ablations

Component settings for the COCO-LT ablation table:

```bash
# Global only + ASL
python -m experiments.ablations.train_tqr_global_asl --dataset coco-lt

# Global/local fusion + ASL
python -m experiments.ablations.train_tqr_gl_asl --dataset coco-lt

# Global/local fusion + quotient routing + ASL
python -m experiments.ablations.train_tqr_gl_route_asl --dataset coco-lt

# Global/local fusion + observation-corrected AP, without routing
python -m experiments.ablations.train_tqr_gl_roe --dataset coco-lt

# Full TQR
python train_tqr.py --dataset coco-lt
```

Transfer experiments for the observation-corrected objective:

```bash
python -m experiments.ablations.train_resnet50_roe --objective asl
python -m experiments.ablations.train_resnet50_roe --objective roe
python -m experiments.ablations.train_cprfl_roe
python -m experiments.ablations.train_cssfe_roe
```

Additional probe and score-fusion controls are available under `experiments/ablations/`.

## Notes

- Training requires CUDA; the reference code uses `torch.nn.DataParallel`.
- CLIP participates only in cached text-feature initialization, not in training forward passes.
- Downloaded data and weights are covered by their respective upstream terms.

## Third-party code

The `clip/` directory is derived from [OpenAI CLIP](https://github.com/openai/CLIP) at commit `d50d76d`.
