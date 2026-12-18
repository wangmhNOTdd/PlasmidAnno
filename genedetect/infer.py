"""Predict independent coverage tracks and decode their visible intervals."""

import numpy as np

from . import CHANNELS


def _windows(n, window, overlap, circular):
    for start in range(0, n, window - overlap):
        yield np.arange(start, min(start + window, n))
        if start + window >= n:
            break
    # Give both sides of the file origin a shared context. Even a short
    # circular input appears at most once per window.
    width = min(window, n)
    if circular and width > 1:
        yield (np.arange(width) - width // 2) % n


def predict(model, sequence, device, window=8192, overlap=512, circular=False):
    """Average probabilities before decoding. Return float32 [length, channels]."""
    import torch

    from .model import encode

    if not 0 <= overlap < window:
        raise ValueError("Expected 0 <= overlap < window")
    n = len(sequence)
    if not n:
        raise ValueError("Empty sequence")
    tokens = np.asarray(encode(sequence), dtype=np.int64)
    if tokens.shape != (n,):
        raise ValueError("Each input character must map to exactly one token")
    total = np.zeros((n, len(CHANNELS)), dtype=np.float32)
    counts = np.zeros(n, dtype=np.int32)
    training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for indices in _windows(n, window, overlap, circular):
                ids = torch.as_tensor(tokens[indices], device=device).unsqueeze(0)
                logits = model(ids, torch.ones_like(ids))
                if logits.shape != (1, indices.size, len(CHANNELS)):
                    raise ValueError("Unexpected shape of model output")
                total[indices] += logits[0].float().sigmoid().cpu().numpy()
                counts[indices] += 1
    finally:
        model.train(training)
    if not counts.all() or not np.isfinite(total).all():
        raise ValueError("Missing or non-finite predictions")
    total /= counts[:, None]
    return total


def _values(value, name, upper=None):
    x = np.broadcast_to(np.asarray(value, dtype=float), (len(CHANNELS),))
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative")
    if upper is not None:
        if (x > upper).any():
            raise ValueError(f"{name} must not exceed {upper}")
    elif (x != np.floor(x)).any():
        raise ValueError(f"{name} must be integer-valued")
    return x


def threshold_mask(probs, thresholds):
    """Class zero wins a tie, as with argmax on a binary softmax."""
    probs = np.asarray(probs)
    if probs.ndim != 2 or probs.shape[1] != len(CHANNELS):
        raise ValueError(f"Expected probabilities with shape [L, {len(CHANNELS)}]")
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError("Probabilities must lie in [0, 1]")
    cut = _values(thresholds, "thresholds", upper=1)
    if np.issubdtype(probs.dtype, np.floating):
        cut = cut.astype(probs.dtype, copy=False)
    return probs > cut


def _join_runs(mask, circular, min_gap):
    """Merge adjacent positive runs across gaps strictly shorter than min_gap."""
    n = len(mask)
    changes = np.diff(mask.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    if not starts.size:
        return starts, ends
    if min_gap > 1:
        keep = starts[1:] - ends[:-1] >= min_gap
        starts, ends = starts[np.r_[True, keep]], ends[np.r_[keep, True]]
    # The origin is internal on a circle. A crossing span ends beyond n.
    if circular and n - ends[-1] + starts[0] < max(1, min_gap):
        if len(starts) == 1:
            return np.array([0]), np.array([n])
        ends[-1] = n + ends[0]
        starts, ends = starts[1:], ends[1:]
    return starts, ends


def _refine_edges(mask, probabilities, radius, circular):
    """Expand each positive run toward the steepest outward probability drop.

    Work within the original negative gaps, so a stronger edge across a
    neighboring positive run cannot attract the current one. Compare the drop
    at displacement zero too. The first maximum breaks ties toward the run.
    """
    if not mask.any() or mask.all():
        return mask
    n = len(mask)
    out = mask.copy()
    probs = probabilities.astype(np.float64, copy=False)
    offsets = np.arange(min(n, int(radius) + 1))
    for start, end in zip(*_join_runs(~mask, circular, 1)):
        # Positions on each side start immediately outside a thresholded run.
        steps = offsets[: end - start]
        if circular or start > 0:
            pos = (start + steps) % n
            drops = probs[pos - 1] - probs[pos]
            out[pos[: drops.argmax()]] = True
        if circular or end < n:
            pos = (end - 1 - steps) % n
            drops = probs[(pos + 1) % n] - probs[pos]
            out[pos[: drops.argmax()]] = True
    return out


def postprocess(probs, thresholds=0.5, circular=False, min_len=4, min_gap=4, *, refine=0):
    """Decode channel-wise runs, with optional gap filling and short-run removal.

    Thresholds and lengths may be scalars or per-channel values. For CDS only,
    refine is the maximum outward shift in bases before gap and length cleanup.
    It uses adjacent probability drops, including across a circular origin.
    No inward shift, crossing another run, or extrapolation past linear ends.
    Use refine=0 and min_len=min_gap=1 to obtain raw runs.
    Coordinates are 0-based and half-open. The score averages
    original probabilities over the whole decoded span, including filled gaps.
    Edge flags mark contact with the input ends, without asserting truncation.
    """
    probs = np.asarray(probs)
    mask = threshold_mask(probs, thresholds)
    min_len = _values(min_len, "min_len")
    min_gap = _values(min_gap, "min_gap")
    if isinstance(refine, bool) or not isinstance(refine, (int, np.integer)) or refine < 0:
        raise ValueError("refine must be a nonnegative integer")
    n = len(probs)
    calls = []
    for c in range(len(CHANNELS)):
        track = mask[:, c]
        if refine and c in (0, 1):
            track = _refine_edges(track, probs[:, c], refine, circular)
        starts, ends = _join_runs(track, circular, min_gap[c])
        keep = ends - starts >= min_len[c]
        for start, end in zip(starts[keep].tolist(), ends[keep].tolist()):
            score = probs[start:end, c].sum(dtype=np.float64)
            if end > n:
                score += probs[: end - n, c].sum(dtype=np.float64)
            calls.append(
                dict(
                    channel=c,
                    start=start,
                    end=end,
                    score=float(score / (end - start)),
                    edge_left=not circular and start == 0,
                    edge_right=not circular and end == n,
                )
            )
    return sorted(calls, key=lambda call: (call["start"], call["end"], call["channel"]))
