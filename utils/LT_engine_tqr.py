import math
import os

import torch
from tqdm import tqdm

try:
    from torch.amp import GradScaler, autocast

    _USE_TORCH_AMP = True
except ImportError:
    from torch.cuda.amp import GradScaler, autocast

    _USE_TORCH_AMP = False

from utils.util import AveragePrecisionMeter


def autocast_cuda():
    if _USE_TORCH_AMP:
        return autocast("cuda")
    return autocast()


def make_grad_scaler():
    if _USE_TORCH_AMP:
        return GradScaler("cuda")
    return GradScaler()


def extract_tqr_logits(output, return_prompt=False):
    if isinstance(output, dict):
        logits = output["logits"]
        prompt = output.get("prompt_vec")
    else:
        logits, prompt = output
    if return_prompt:
        return logits, prompt
    return logits



def _to_cpu_float_tensor(values):
    if values is None:
        return None
    if not torch.is_tensor(values):
        values = torch.as_tensor(values)
    return values.detach().float().cpu().view(-1)


def _mean_ap(ap, mask):
    if not mask.any():
        return float("nan")
    return float(ap[mask].mean().item())


def summarize_ap_by_frequency(ap, class_freq):
    ap = _to_cpu_float_tensor(ap)
    class_freq = _to_cpu_float_tensor(class_freq)
    if ap is None:
        return {
            "overall": float("nan"),
            "head": float("nan"),
            "medium": float("nan"),
            "tail": float("nan"),
            "head_count": 0,
            "medium_count": 0,
            "tail_count": 0,
        }

    metrics = {"overall": float(ap.mean().item())}
    if class_freq is None or class_freq.numel() != ap.numel():
        metrics.update(
            {
                "head": float("nan"),
                "medium": float("nan"),
                "tail": float("nan"),
                "head_count": 0,
                "medium_count": 0,
                "tail_count": 0,
            }
        )
        return metrics

    head_mask = class_freq >= 100
    medium_mask = (class_freq < 100) & (class_freq >= 20)
    tail_mask = class_freq < 20
    metrics.update(
        {
            "head": _mean_ap(ap, head_mask),
            "medium": _mean_ap(ap, medium_mask),
            "tail": _mean_ap(ap, tail_mask),
            "head_count": int(head_mask.sum().item()),
            "medium_count": int(medium_mask.sum().item()),
            "tail_count": int(tail_mask.sum().item()),
        }
    )
    return metrics


def _format_metric(value):
    if math.isnan(value):
        return "nan"
    return f"{value:.3f}"


class AverageValueMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.total = 0.0
        self.count = 0

    def add(self, value):
        self.total += float(value)
        self.count += 1

    def value(self):
        if self.count == 0:
            return 0.0
        return self.total / self.count


class MultiLabelTqrEngine(object):
    def __init__(self, args):
        self.threshold = args["threshold"]
        self.max_epoch = args["max_epoch"]
        self.dataset = args["dataset"]
        self.checkpoint_dir = args.get("checkpoint_dir", "data/checkpoints/TQR_checkpoint/")
        self.name = args.get("model_name", "tqr")
        self.class_freq = _to_cpu_float_tensor(args.get("class_freq"))
        self.regular_ap_meter = AveragePrecisionMeter(
            threshold=self.threshold,
            difficult_examples=False,
        )
        self.ema_ap_meter = AveragePrecisionMeter(
            threshold=self.threshold,
            difficult_examples=False,
        )
        self.regular_loss_meter = AverageValueMeter()
        self.ema_loss_meter = AverageValueMeter()

    @staticmethod
    def _prepare_target(target):
        target = target.cuda()
        if target.dim() == 3 and target.size(1) == 1:
            target = target.squeeze(1)
        return target.float()

    @staticmethod
    def _unwrap(model):
        return model.module if hasattr(model, "module") else model

    def meter_reset(self):
        self.regular_ap_meter.reset()
        self.ema_ap_meter.reset()
        self.regular_loss_meter.reset()
        self.ema_loss_meter.reset()

    def learning(self, models, train_loader, val_loader, criterion, optimizer, scheduler):
        scaler = make_grad_scaler()
        for epoch in range(1, self.max_epoch + 1):
            models[0].train()
            self.meter_reset()
            self.train(models, train_loader, criterion, optimizer, scheduler, scaler, epoch)
            if epoch == self.max_epoch:
                models[0].eval()
                self.meter_reset()
                self.validate(models, val_loader, criterion, epoch)
                regular_ap = 100 * self.regular_ap_meter.value()
                ema_ap = 100 * self.ema_ap_meter.value()
                regular_metrics = summarize_ap_by_frequency(regular_ap, self.class_freq)
                ema_metrics = summarize_ap_by_frequency(ema_ap, self.class_freq)
                self.print_map_summary("regular", regular_metrics)
                self.print_map_summary("EMA", ema_metrics)
                self.save_final_checkpoints(models, regular_metrics, ema_metrics, epoch)

    def print_map_summary(self, name, metrics):
        print(
            f"TQR {name} mAP: "
            f"overall={_format_metric(metrics['overall'])} | "
            f"head={_format_metric(metrics['head'])} "
            f"(n={metrics['head_count']}) | "
            f"medium={_format_metric(metrics['medium'])} "
            f"(n={metrics['medium_count']}) | "
            f"tail={_format_metric(metrics['tail'])} "
            f"(n={metrics['tail_count']})"
        )

    def train(self, models, train_loader, criterion, optimizer, scheduler, scaler, epoch):
        regular_model, ema_model = models[0], models[1]
        train_loader = tqdm(train_loader, desc=f"Train Epoch {epoch}")
        for input_data, target in train_loader:
            input_data = input_data.cuda()
            target = self._prepare_target(target)
            with autocast_cuda():
                output = regular_model(input_data)
                loss, stats = criterion(output, target)

            optimizer.zero_grad(set_to_none=True)
            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            ema_model.update(self._unwrap(regular_model))

            logits = extract_tqr_logits(output).detach().float().cpu()
            self.regular_ap_meter.add(logits, target.detach().cpu())
            self.regular_loss_meter.add(loss.item())
            train_loader.set_postfix(loss=loss.item())

    def validate(self, models, val_loader, criterion, epoch):
        regular_model, ema_model = models[0], models[1]
        ema_model.module.eval()
        val_loader = tqdm(val_loader, desc="Test")
        for input_data, target in val_loader:
            input_data = input_data.cuda()
            target = self._prepare_target(target)
            with torch.inference_mode():
                with autocast_cuda():
                    output = regular_model(input_data)
                    ema_output = ema_model.module(input_data)
                    loss, _ = criterion(output, target)
                    ema_loss, _ = criterion(ema_output, target)

            self.regular_ap_meter.add(
                extract_tqr_logits(output).detach().float().cpu(),
                target.detach().cpu(),
            )
            self.ema_ap_meter.add(
                extract_tqr_logits(ema_output).detach().float().cpu(),
                target.detach().cpu(),
            )
            self.regular_loss_meter.add(loss.item())
            self.ema_loss_meter.add(ema_loss.item())

    def save_final_checkpoints(self, models, regular_metrics, ema_metrics, epoch):
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        checkpoints = (
            (
                "regular",
                regular_metrics,
                models[0].state_dict(),
                "final_regular.ckpt",
            ),
            (
                "ema",
                ema_metrics,
                models[1].module.state_dict(),
                "final_ema.ckpt",
            ),
        )
        for model_name, metrics, state_dict, filename in checkpoints:
            torch.save(
                {
                    "epoch": epoch,
                    "score": metrics["overall"],
                    "metrics": metrics,
                    "model": model_name,
                    "state_dict": state_dict,
                },
                os.path.join(self.checkpoint_dir, filename),
            )
            print(
                f"TQR final {model_name} checkpoint at fixed epoch {epoch}: "
                f"mAP={_format_metric(metrics['overall'])} -> {filename}"
            )
