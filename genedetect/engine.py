"""Five-channel coverage loss, paired-context training and portable checkpoints."""

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import CHANNELS, GROUPS, TASKS
from .data import BalancedSampler, CoverageSampler, Sampler, event_tag
from .model import build_model, encode
from .parallel import rank_events, sum_gradients, world


def settings(path):
    cfg = json.loads(Path(path).read_text())
    validate(cfg)
    return cfg


def validate(cfg):
    if cfg.get("sampler", "legacy") not in ("legacy", "balanced", "coverage"):
        raise ValueError("Invalid sampler")
    if cfg.get("sampler") == "coverage":
        if cfg["steps"] != cfg["epochs"] * cfg["validate_every"] or cfg["epochs"] < 1:
            raise ValueError("Require one complete validation per epoch")
        if cfg["accumulate"] != 4 or tuple(cfg["tasks"]) != TASKS:
            raise ValueError("Coverage sampling requires four events and all tasks")
    elif cfg.get("sampler") == "balanced":
        if cfg["accumulate"] != 4 or tuple(cfg["tasks"]) != TASKS:
            raise ValueError("Balanced sampling requires all tasks and four events")
    elif cfg.get("exclude_groups"):
        raise ValueError("Holdout groups require the balanced sampler")
    w = cfg.get("trna_positive_weight", 1)
    if not math.isfinite(w) or w < 1:
        raise ValueError("Invalid tRNA weight")
    if not 0 <= cfg["alpha"] <= 1 or not 0.5 <= cfg["confidence"] <= 1 or cfg["edge"] < 0:
        raise ValueError("Invalid consistency configuration")
    if (
        not cfg["tasks"]
        or not set(cfg["tasks"]) <= set(TASKS)
        or len(cfg["tasks"]) != len(set(cfg["tasks"]))
    ):
        raise ValueError("Specify one or more unique coverage tasks")
    if (
        min(cfg["steps"], cfg["accumulate"], cfg["validate_every"]) < 1
        or not 0 <= cfg["warmup"] <= cfg["steps"]
    ):
        raise ValueError("Invalid number of updates")
    if not 0 <= cfg["overlap"] < cfg["long_bp"] or cfg["long_bp"] > 8192:
        raise ValueError("Invalid overlap or window size")
    if not all(0 <= v <= 1 for v in cfg["thresholds"]) or len(cfg["thresholds"]) != len(CHANNELS):
        raise ValueError("Expected one threshold per channel")


def init(cfg, device):
    validate(cfg)
    torch.manual_seed(cfg["seed"])
    model = build_model(cfg["base"], cfg["unfreeze"])
    return model.to(device)


def make_sampler(corpus, cfg):
    if cfg.get("sampler") == "coverage":
        sampler = CoverageSampler(
            corpus,
            cfg["seed"],
            cfg["long_bp"],
            cfg["short_bp"],
            cfg["overlap"],
            cfg["exclude_groups"],
            cfg["paired_fraction"],
        )
        if sampler.events != cfg["validate_every"] * cfg["accumulate"]:
            raise ValueError("Coverage schedule does not match training corpus")
        return sampler
    if cfg.get("sampler") == "balanced":
        return BalancedSampler(
            corpus, cfg["seed"], cfg["long_bp"], cfg["short_bp"], cfg["mix"], cfg["exclude_groups"]
        )
    return Sampler(
        corpus,
        cfg["seed"],
        cfg["long_bp"],
        cfg["short_bp"],
        cfg["mix"],
        cfg["focus_fraction"],
        [TASKS.index(k) for k in cfg["tasks"]],
    )


def mixed_targets(y, known, teacher, alpha, confidence, edge):
    """Only transfer confident, agreeing probabilities in the overlap interior."""
    teacher = teacher.detach().float().sigmoid()
    use = known & torch.where(y.bool(), teacher >= confidence, teacher <= 1 - confidence)
    if edge:
        use[:edge] = False
        use[-edge:] = False
    return torch.where(use, torch.lerp(y, teacher, alpha), y), use


def masked_loss(logits, target, known, active, trna_weight=1, hard=None):
    """Each available task gets one vote regardless of channels or interval count."""
    mask = known.bool()
    err = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    err = err.masked_fill(~mask, 0)
    nums = torch.stack([err[:, cols].sum() for cols in GROUPS])
    dens = torch.stack([mask[:, cols].sum() for cols in GROUPS])
    mass = dens
    if trna_weight != 1:
        # Weight by hard labels even for mixed targets. Keep the total vote per task.
        y = target if hard is None else hard
        extra = (trna_weight - 1) * y[:, 2:4].float() * mask[:, 2:4]
        nums = torch.stack((nums[0], nums[1] + (err[:, 2:4] * extra).sum(), nums[2]))
        mass = torch.stack((dens[0], dens[1] + extra.sum(), dens[2]))
    enabled = (dens > 0) & torch.as_tensor([k in active for k in TASKS], device=logits.device)
    return ((nums / mass.clamp_min(1)) * enabled).sum() / enabled.sum().clamp_min(1), dens


def forward(model, view, device, frozen=None):
    if frozen is None:
        ids = torch.tensor(encode(view.sequence), device=device, dtype=torch.long)[None, :]
        logits = model(ids, torch.ones_like(ids))[0].float()
    else:
        logits = model.from_frozen(frozen)[0].float()
    return (
        logits,
        torch.as_tensor(view.labels, device=device, dtype=torch.float32),
        torch.as_tensor(view.known, device=device),
    )


def event_loss(model, corpus, event, cfg, device, cache=None):
    cache = {} if cache is None else cache
    weight = cfg.get("trna_positive_weight", 1)
    main = corpus.view(event.main)
    logits, labels, known = forward(model, main, device, cache.get(event.main))
    loss, counts = masked_loss(logits, labels, known, cfg["tasks"], weight)
    transferred = counts.new_zeros(())
    if event.short:
        short = corpus.view(event.short)
        lo, hi = event.offset, event.offset + event.short.length
        if main.sequence[lo:hi] != short.sequence:
            raise RuntimeError("Paired views have different coordinates")
        s_logits, hard, mask = forward(model, short, device, cache.get(event.short))
        y, eligible = mixed_targets(
            hard, mask & known[lo:hi], logits[lo:hi], cfg["alpha"], cfg["confidence"], cfg["edge"]
        )
        short_loss, s_counts = masked_loss(s_logits, y, mask, cfg["tasks"], weight, hard)
        counts = counts + s_counts
        loss = (loss + short_loss) / 2
        transferred = eligible.sum() if cfg["alpha"] else transferred
    return loss, counts, transferred


def optimizer(model, cfg):
    groups = [{"params": list(model.head.parameters()), "lr": cfg["head_lr"], "base_lr": cfg["head_lr"]}]
    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    if trainable:
        groups.append({"params": trainable, "lr": cfg["encoder_lr"], "base_lr": cfg["encoder_lr"]})
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"], foreach=False)


def autocast(device, cfg):
    enabled = torch.device(device).type == "cuda" and cfg["bf16"] and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=enabled)


def update(model, opt, corpus, sampler, cfg, device, step, cache=None):
    """Step is one-based. Accumulate whole events so a pair has unit total weight."""
    model.train()
    warm = cfg["warmup"]
    scale = (
        step / max(1, warm)
        if step <= warm
        else (0.55 + 0.45 * math.cos(math.pi * (step - warm) / max(1, cfg["steps"] - warm)))
    )
    for group in opt.param_groups:
        group["lr"] = group["base_lr"] * scale
    opt.zero_grad(set_to_none=True)
    total, counts, transferred, paired = 0, 0, 0, 0
    rank, size = world()
    trace = cfg.get("sampler") == "coverage"
    tag = 0
    for event in rank_events(sampler, cfg, step, rank, size):
        if trace:
            tag += event_tag(event)
        paired += int(event.short is not None)
        with autocast(device, cfg):
            loss, mask_counts, soft = event_loss(model, corpus, event, cfg, device, cache)
            loss = loss / cfg["accumulate"]
        loss.backward()
        total += loss.detach()
        counts += mask_counts
        transferred += soft
    if size > 1:
        sum_gradients(model)
        dist.all_reduce(total)
        counters = torch.cat((counts, transferred.view(1), counts.new_tensor([paired, tag])))
        dist.all_reduce(counters)
        counts, transferred = counters[:-3], counters[-3]
        paired, tag = counters[-2:].tolist()
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite training loss")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_norm"], error_if_nonfinite=True)
    opt.step()
    return dict(
        step=step,
        loss=total.item(),
        grad_norm=norm.item(),
        lr=opt.param_groups[0]["lr"],
        known=dict(zip(TASKS, counts.tolist())),
        paired=paired,
        softened=int(transferred.item()),
        **({"event_tag": tag} if trace else {}),
    )


def base_digest(cfg):
    if cfg["base"] == "tiny":
        return "tiny-v1"
    with (Path(cfg["base"]) / "model.safetensors").open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, model, cfg, corpus_digest, base_hash, step, opt=None, best=None):
    path = Path(path)
    temp = path.with_suffix(".part")
    # The frozen trunk is identified by SHA256, never duplicated per checkpoint.
    state = {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad}
    payload = dict(
        version=1,
        cfg=cfg,
        channels=CHANNELS,
        corpus=corpus_digest,
        base_hash=base_hash,
        step=step,
        state=state,
        best=best,
    )
    if opt is not None:
        payload["optimizer"] = opt.state_dict()
    torch.save(payload, temp)
    temp.replace(path)


def read_checkpoint(path, device, *, corpus=None, base=None):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["version"] != 1 or tuple(record["channels"]) != CHANNELS:
        raise ValueError("Checkpoint schema mismatch")
    if corpus is not None and record["corpus"] != corpus.digest:
        raise ValueError("Checkpoint and dataset differ")
    cfg = record["cfg"]
    if base is not None:
        cfg["base"] = str(base)
    if base_digest(cfg) != record["base_hash"]:
        raise ValueError("Frozen checkpoint mismatch")
    model = init(cfg, device)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if params.keys() != record["state"].keys():
        raise ValueError("Inconsistent trainable weights")
    with torch.no_grad():
        for k, p in params.items():
            tensor = record["state"][k]
            if p.shape != tensor.shape:
                raise ValueError(f"Shape mismatch for {k}")
            p.copy_(tensor)
    return model, record
