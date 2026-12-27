"""Opt-in CUDA graphs for the frozen V622 game blocks of a single inference thread."""

from contextlib import contextmanager
from time import perf_counter

import torch
from torch import nn


def _constant_key(tensor):
    # A pointer alone cannot distinguish two views into the same storage.
    return tensor.data_ptr(), tensor.dtype, tensor.shape, tensor.stride()


class _Replay:
    def __init__(self, run, x, mask, cos, sin):
        # CUDA stores addresses, not Python references. Pin both RoPE views for
        # the graph lifetime, including if the model later replaces its buffers.
        self.constants = cos, sin
        # Independent pool and static buffers per model, stream and shape.
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(stream):
            self.x = x.clone()
            self.mask = None if mask is None else mask.clone()
            for _ in range(3):
                run(self.x, self.mask)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = run(self.x, self.mask)

    def __call__(self, x, mask):
        self.x.copy_(x)
        if mask is not None:
            self.mask.copy_(mask)
        self.graph.replay()
        # A later replay must never overwrite an earlier prediction.
        return self.output.clone()


class _GameStack(nn.Module):
    def __init__(self, blocks, norm, shapes, stats, limit):
        super().__init__()
        self.blocks, self.norm = blocks, norm
        self.shapes, self.stats, self.limit = shapes, stats, limit
        self.cache = {}

    def forward(self, x, cos, sin, mask):
        def run(hidden, valid):
            for block in self.blocks:
                hidden = block(hidden, cos, sin, valid)
            return self.norm(hidden)

        shape = tuple(x.shape[:2])
        if (shape not in self.shapes or not x.is_cuda or self.training
                or not torch.is_inference_mode_enabled() or torch.is_autocast_enabled()
                or not x.is_contiguous() or (mask is not None and (
                    mask.dtype != torch.bool or mask.device != x.device or not mask.is_contiguous()
                    or mask.shape != (x.size(0), 1, 1, x.size(1))))):
            self.stats["fallback"] += 1
            return run(x, mask)

        with torch.cuda.device(x.device):
            key = (x.device, x.dtype, x.shape, mask is not None,
                   _constant_key(cos), _constant_key(sin), torch.cuda.current_stream().cuda_stream)
            if key not in self.cache:
                if self.stats["captures"] >= self.limit:
                    self.stats["fallback"] += 1
                    return run(x, mask)
                t0 = perf_counter()
                replay = _Replay(run, x, mask, cos, sin)
                actual = replay(x, mask)
                if not torch.equal(actual, run(x, mask)) or not torch.isfinite(actual).all():
                    raise RuntimeError("CUDA graph differs from eager game stack")
                self.cache[key] = replay
                self.stats["captures"] += 1
                self.stats["capture_ms"] += (perf_counter() - t0) * 1000
                return actual
            self.stats["hits"] += 1
            return self.cache[key](x, mask)


@contextmanager
def game_graphs(models, shapes, limit=12):
    """Temporarily group the unmodified blocks and RMSNorm. No changes outside this scope.

    Use only on an idle, frozen MixedWorker. Keep its weights and attention backend fixed.
    An empty allowlist leaves even the module tree untouched. Capture errors fail the audit.
    """
    stats = dict(fallback=0, captures=0, hits=0, capture_ms=0.0)
    originals = {}
    try:
        if shapes:
            for model in models:
                if model.training or model in originals:
                    raise ValueError("Pass unique frozen eval models")
                blocks, norm = originals[model] = model.game_blocks, model.norm
                stack = _GameStack(blocks, norm, frozenset(shapes), stats, limit)
                model.game_blocks = nn.ModuleList([stack]).eval()
                model.norm = nn.Identity().eval()
        yield stats
    finally:
        for model, (blocks, norm) in originals.items():
            model.game_blocks, model.norm = blocks, norm
