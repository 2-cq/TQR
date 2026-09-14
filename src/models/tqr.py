import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

import clip
from config import feature_d, label_emb_drop


def _get_arg(args, key, default=None):
    if isinstance(args, dict):
        return args.get(key, default)
    return getattr(args, key, default)


def _freeze_module(module):
    module.eval()
    for param in module.parameters():
        param.requires_grad = False
    return module


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.transformer = clip_model.transformer
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, text):
        x = self.token_embedding(text).to(self.dtype)
        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).to(self.dtype)
        x = x[torch.arange(x.shape[0], device=x.device), text.argmax(dim=-1)] @ self.text_projection
        return x


class ResidualAdapter(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=None, dropout=0.0):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = max(in_dim, out_dim * 2)

        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.drop2 = nn.Dropout(dropout)
        self.skip = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x):
        residual = self.skip(x)
        out = self.norm(x)
        out = self.fc1(out)
        out = self.act(out)
        out = self.drop1(out)
        out = self.fc2(out)
        out = self.drop2(out)
        return out + residual


class TopKSpatialAggregation(nn.Module):
    """Class-conditioned top-k spatial aggregation.

    For each class prototype, selects the k most similar visual tokens
    and aggregates them via temperature-weighted softmax pooling.
    """
    def __init__(self, k=6, pool_temp=0.5):
        super().__init__()
        self.k = int(k)
        self.pool_temp = float(pool_temp)

    def forward(self, token_feats, prompt_vec):
        batch_size, num_tokens, _ = token_feats.shape
        num_classes = prompt_vec.shape[0]
        k = min(self.k, num_tokens)

        token_norm = F.normalize(token_feats, dim=-1)
        prompt_norm = F.normalize(prompt_vec, dim=-1)
        sim = torch.einsum("bnd,cd->bnc", token_norm, prompt_norm)
        topk_scores, topk_idx = torch.topk(sim, k=k, dim=1)

        batch_idx = torch.arange(batch_size, device=token_feats.device).view(batch_size, 1, 1)
        batch_idx = batch_idx.expand(batch_size, k, num_classes)
        topk_tokens = token_feats[batch_idx, topk_idx]
        token_weights = F.softmax(topk_scores / self.pool_temp, dim=1)
        aggregated = (topk_tokens * token_weights.unsqueeze(-1)).sum(dim=1)
        return aggregated, topk_scores


def quotient_space_prompts(prompt_vec, guide_logits, reliability, tail_deficit, eps=1e-6):
    if prompt_vec.ndim != 2:
        raise ValueError(f"prompt_vec must have shape (C, D), got {tuple(prompt_vec.shape)}")
    if guide_logits.ndim != 2:
        raise ValueError(
            f"guide_logits must have shape (B, C), got {tuple(guide_logits.shape)}"
        )
    if guide_logits.shape[1] != prompt_vec.shape[0]:
        raise ValueError(
            "guide_logits and prompt_vec disagree on class count: "
            f"{guide_logits.shape[1]} vs {prompt_vec.shape[0]}"
        )

    device = prompt_vec.device
    dtype = prompt_vec.dtype
    batch_size, num_classes = guide_logits.shape
    prompt_norm = F.normalize(prompt_vec.float(), dim=-1).to(device=device, dtype=dtype)
    reliability = reliability.to(device=device, dtype=dtype).view(1, 1, num_classes)
    tail_deficit = tail_deficit.to(device=device, dtype=dtype).view(1, num_classes, 1)

    with torch.no_grad():
        prompt_for_routing = prompt_norm.detach().float()
        semantic_sim = torch.matmul(prompt_for_routing, prompt_for_routing.t()).clamp_min(0.0)
        semantic_sim.fill_diagonal_(0.0)

        source_conf = torch.sigmoid(guide_logits.detach().float()).view(batch_size, 1, num_classes)
        source_score = source_conf * reliability.float() * semantic_sim.view(1, num_classes, num_classes)
        source_mass = source_score.sum(dim=-1, keepdim=True)
        valid_source = source_mass > eps
        explain_weight = torch.where(
            valid_source,
            source_score / source_mass.clamp_min(eps),
            torch.zeros_like(source_score),
        )

    explained = torch.einsum(
        "bcs,sd->bcd",
        explain_weight.to(device=device, dtype=dtype),
        prompt_norm,
    )
    explained_norm = F.normalize(explained, dim=-1, eps=eps)
    projection = (prompt_norm.view(1, num_classes, -1) * explained_norm).sum(
        dim=-1,
        keepdim=True,
    ) * explained_norm

    original = prompt_norm.view(1, num_classes, -1).expand(batch_size, -1, -1)
    routed = original - tail_deficit * projection
    routed_norm = routed.norm(dim=-1, keepdim=True)
    routed = torch.where(
        routed_norm > eps,
        routed / routed_norm.clamp_min(eps),
        original,
    )

    return routed.to(dtype=dtype), {
        "explain_weight": explain_weight.to(device=device, dtype=dtype),
        "source_mass": source_mass.squeeze(-1).to(device=device, dtype=dtype),
    }


def batched_topk_spatial_aggregation(token_feats, prompt_vec, k, pool_temp):
    """Batched class-conditioned top-k spatial aggregation.

    Like ``TopKSpatialAggregation`` but accepts per-image (batched) prompts
    produced by quotient-space projection, shape (B, C, D).
    """
    batch_size, num_tokens, _ = token_feats.shape
    num_classes = prompt_vec.shape[1]
    k = min(int(k), num_tokens)

    token_norm = F.normalize(token_feats, dim=-1)
    prompt_norm = F.normalize(prompt_vec, dim=-1)
    sim = torch.einsum("bnd,bcd->bnc", token_norm, prompt_norm)
    topk_scores, topk_idx = torch.topk(sim, k=k, dim=1)

    batch_idx = torch.arange(batch_size, device=token_feats.device).view(batch_size, 1, 1)
    batch_idx = batch_idx.expand(batch_size, k, num_classes)
    topk_tokens = token_feats[batch_idx, topk_idx]
    token_weights = F.softmax(topk_scores / float(pool_temp), dim=1)
    aggregated = (topk_tokens * token_weights.unsqueeze(-1)).sum(dim=1)
    return aggregated, topk_scores


class MyModel(nn.Module):
    """TQR model with image-conditioned quotient routing.

    Constructs class prototypes from cached CLIP text features, performs
    class-conditioned spatial aggregation via top-k token selection, and
    applies a parameter-free probe-and-refine quotient routing step to
    recover residual visual cues for tail classes.
    """

    templates = (
        "a photo of a {}.",
        "a photo containing a {}.",
        "a photo containing {} and other objects.",
        "a cropped photo of a {}.",
    )

    def train(self, mode: bool = True):
        super().train(mode)
        self.text_encoder.eval()
        return self

    def __init__(self, args, classnames, clip_model):
        super().__init__()
        self.num_classes = int(_get_arg(args, "num_classes", len(classnames)))

        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

        self.Backbone = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        visual_dim = 2048

        drop = float(_get_arg(args, "drop", 0.0))
        train_mode = bool(_get_arg(args, "train", True))
        self.text_encoder = TextEncoder(clip_model)
        _freeze_module(self.text_encoder)
        text_dim = int(clip_model.text_projection.shape[1])
        self.register_buffer("prompts", self.get_tokenized_prompts(classnames), persistent=False)
        self.register_buffer(
            "cached_text_features",
            self._build_cached_text_features(),
            persistent=False,
        )
        class_freq = _get_arg(args, "class_freq", torch.ones(self.num_classes))
        self.register_buffer("class_freq", torch.as_tensor(class_freq).float(), persistent=False)

        self.text_adapter = ResidualAdapter(
            in_dim=text_dim,
            out_dim=feature_d,
            hidden_dim=feature_d * 2,
            dropout=drop if label_emb_drop else 0.0,
        )
        if feature_d != visual_dim:
            raise ValueError(
                f"feature_d must equal visual_dim ({visual_dim}) when visual_adapter is disabled, got {feature_d}"
            )
        self.global_adapter = ResidualAdapter(
            in_dim=feature_d,
            out_dim=feature_d,
            hidden_dim=feature_d * 2,
            dropout=drop if train_mode else 0.0,
        )
        self.prototype_norm = nn.LayerNorm(feature_d)
        self.topk_pool = TopKSpatialAggregation(
            k=int(_get_arg(args, "topk", 32)),
            pool_temp=float(_get_arg(args, "pool_temp", 0.5)),
        )
        self.head_threshold = float(_get_arg(args, "head_threshold", 100.0))
        self.fusion_beta = float(_get_arg(args, "fusion_beta", 0.2))
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6593)
        self.class_bias = nn.Parameter(torch.zeros(self.num_classes))

        tail_deficit = (
            (self.head_threshold - self.class_freq) / max(self.head_threshold, 1e-6)
        ).clamp(0.0, 1.0)
        reliability = 1.0 - tail_deficit
        self.register_buffer("tqr_tail_deficit", tail_deficit, persistent=False)
        self.register_buffer("tqr_reliability", reliability, persistent=False)

    def get_tokenized_prompts(self, classnames):
        rows = []
        for classname in classnames:
            clean = classname.replace("_", " ")
            rows.extend(clip.tokenize(template.format(clean)) for template in self.templates)
        return torch.cat(rows, dim=0).view(len(classnames), len(self.templates), -1)

    def _build_cached_text_features(self):
        prompts = self.prompts
        flat_prompts = prompts.view(-1, prompts.size(-1))
        with torch.no_grad():
            text_features = self.text_encoder(flat_prompts).float()
        text_features = text_features.view(prompts.size(0), prompts.size(1), -1)
        return text_features.mean(dim=1)

    def encode_text_features(self):
        return self.cached_text_features.to(next(self.parameters()).device)

    def encode_backbone_tokens(self, img):
        x = self.Backbone(img)
        return x.flatten(2).transpose(1, 2)

    def encode_prompts(self):
        text_features = self.encode_text_features()
        prompt_vec = self.text_adapter(text_features)
        prompt_vec = self.prototype_norm(prompt_vec)
        return prompt_vec

    def forward(self, img):
        prompt_vec = self.encode_prompts()
        feature_maps = self.encode_backbone_tokens(img)

        local_ctx, _ = self.topk_pool(feature_maps, prompt_vec)
        global_feat = self.global_adapter(feature_maps.mean(dim=1))

        prompt_norm = F.normalize(prompt_vec, dim=-1)
        local_ctx = F.normalize(local_ctx, dim=-1)
        global_feat = F.normalize(global_feat, dim=-1)
        direct_local_score = (local_ctx * prompt_norm.unsqueeze(0)).sum(dim=-1)
        direct_global_score = torch.matmul(global_feat, prompt_norm.t())
        base_fused_score = (
            (1.0 - self.fusion_beta) * direct_local_score
            + self.fusion_beta * direct_global_score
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
        routed_local_score = (quotient_ctx * routed_prompt_norm).sum(dim=-1)

        # Canonical prediction: routed local acquisition with a stable direct
        # global branch. Tail deficit acts only inside prototype routing.
        fused_score = (
            (1.0 - self.fusion_beta) * routed_local_score
            + self.fusion_beta * direct_global_score
        )
        logits = fused_score * self.logit_scale.exp() + self.class_bias[None, :]

        return {
            "logits": logits,
            "prompt_vec": prompt_vec,
            "tqr_source_mass": tqr_diag["source_mass"],
        }

    def forward_logits(self, img):
        output = self.forward(img)
        return output["logits"], output["prompt_vec"]
