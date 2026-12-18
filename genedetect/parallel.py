"""Keep whole paired events on one rank. Cache only the fixed, unpadded prefix."""

import time
from collections import defaultdict

import torch
import torch.distributed as dist

from .model import encode


def world():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def rank_events(sampler, cfg, step, rank, size):
    n = cfg["accumulate"]
    if n % size:
        raise ValueError("accumulate must be divisible by world size")
    events = [sampler.sample((step - 1) * n + i) for i in range(n)]
    if size == 1:
        return events
    # Pair the most expensive event with the cheapest on two GPUs.
    events.sort(key=lambda e: e.main.length + (e.short.length if e.short else 0))
    # Rotate whole groups so one rank doesn't always cache the middle two
    # events (often both 8192 bp). Both the planner and training use global step.
    rank = (rank + step - 1) % size
    return [events[i + (rank if i // size % 2 == 0 else size - 1 - rank)] for i in range(0, n, size)]


def sum_gradients(model):
    # Every event loss already includes 1 / global_events. Reduce before clipping.
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    flat = torch.cat([g.flatten() for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    for g, values in zip(grads, flat.split([g.numel() for g in grads]), strict=True):
        g.copy_(values.view_as(g))


@torch.no_grad()
def fill(model, corpus, windows, device, bf16, batch_tokens):
    """Group only equal lengths. No padding, rounding or compression of hidden states."""
    buckets = defaultdict(list)
    for w in windows:
        buckets[w.length].append(w)
    cache = {}
    # A single contiguous tensor avoids interleaving activations and persistent allocations.
    weight = model.encoder.embed_tokens.weight
    storage = weight.new_empty((sum(w.length for w in windows), weight.size(1)))
    cursor = 0
    for length in sorted(buckets, reverse=True):
        group = buckets[length]
        batch = max(1, min(128, batch_tokens // length))
        for start in range(0, len(group), batch):
            part = group[start : start + batch]
            tokens = [encode(corpus.view(w).sequence) for w in part]
            ids = torch.tensor(tokens, device=device, dtype=torch.long)
            with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16, enabled=bf16):
                h = model.frozen(ids)
            if h.dtype != storage.dtype:
                raise RuntimeError("Cache dtype would change the frozen activations")
            end = cursor + h.size(0) * length
            block = storage[cursor:end].view_as(h)
            block.copy_(h)
            for i, w in enumerate(part):
                cache[w] = block[i : i + 1]
            cursor = end
            del h
    return cache


class FrozenCache:
    def __init__(self, model, sampler, cfg, device, stop):
        self.rank, self.size = world()
        self.model, self.sampler, self.cfg = model, sampler, cfg
        self.device, self.stop = device, stop
        self.until = 0
        self.data = {}
        self.limit = None
        self.batch_tokens = 131072

    def get(self, step):
        if step <= self.until:
            return self.data
        self.data.clear()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        # Leave workspace for attention, the MLP, optimizer state, NCCL and validation.
        available = max(0, free - max(12 << 30, int(0.15 * total)))
        if self.limit is None:
            self.limit = available
        self.limit = min(available, self.limit)
        windows = self._plan(step)
        tokens = sum(w.length for w in windows)
        print(f"rank={self.rank} prefetch steps {step}-{self.until} tokens={tokens}", flush=True)
        bf16 = self.cfg["bf16"] and torch.cuda.is_bf16_supported()
        t0 = time.monotonic()
        while windows:
            try:
                self.data = fill(
                    self.model, self.sampler.corpus, windows, self.device, bf16, self.batch_tokens
                )
                break
            except torch.cuda.OutOfMemoryError:
                self.limit = int(self.limit * 0.8)
                self.batch_tokens = max(8192, self.batch_tokens // 2)
                # Keep the agreed step boundary. Uncached windows use the full model.
                windows = windows[: len(windows) * 3 // 4]
                self.data.clear()
            torch.cuda.empty_cache()
            print(f"rank={self.rank} reducing cache to {len(windows)} windows", flush=True)
        torch.cuda.synchronize()
        print(
            f"rank={self.rank} prefetch_seconds={time.monotonic() - t0:.2f} "
            f"allocated_MiB={torch.cuda.memory_allocated() >> 20} "
            f"peak_MiB={torch.cuda.max_memory_allocated() >> 20}",
            flush=True,
        )
        return self.data

    def _plan(self, step):
        emb = self.model.encoder.embed_tokens.weight
        capacity = self.limit // (emb.element_size() * emb.size(1))
        windows = {}
        tokens = 0
        cuts = [0]
        for j in range(step, self.stop + 1):
            events = rank_events(self.sampler, self.cfg, j, self.rank, self.size)
            new = dict.fromkeys(w for e in events for w in (e.main, e.short) if w and w not in windows)
            additional = sum(w.length for w in new)
            if tokens + additional > capacity:
                break
            tokens += additional
            windows.update(new)
            cuts.append(len(windows))
        # All ranks precompute concurrently rather than blocking one another in the next reduction.
        count = torch.tensor(len(cuts) - 1, device=self.device)
        if self.size > 1:
            dist.all_reduce(count, op=dist.ReduceOp.MIN)
        n = count.item()
        self.until = step + n - 1 if n else self.stop
        return list(windows)[: cuts[n]]
