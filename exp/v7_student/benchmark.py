"""Paired FP32 game-stack timings on real V7 base inputs from a local teacher export."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from exp.v62.gpu_server import load_v62
from exp.v62.v7_manifest import V7_BASELINE, resolve_v7_path, sha256_file
from .graphs import game_graphs
from .teacher import TOKENIZER_SHA256


def select_inputs(data):
    """Find two distinct batches with the same capture key and a third cold shape."""
    if data["version"] != 1 or data["tokenizer_sha256"] != TOKENIZER_SHA256:
        raise ValueError("Expected V7 teacher data")
    batches = [b["inputs"] for b in data["train"]["batches"] if b["route"] == "policy"]
    seen = {}
    for x in batches:
        shape = tuple(x["token_ids"].shape)
        key = shape, "mask" in x
        if key in seen and not torch.equal(seen[key]["dense"], x["dense"]):
            other = next((v for v in batches if v["token_ids"].shape != shape), None)
            if other is not None:
                return seen[key], x, other
        seen[key] = x
    raise ValueError("Need two distinct equal-shape policy batches and one different shape")


def summary(elapsed, rows):
    # Each four-batch sequence has three allowlisted shapes and one cold shape.
    timings = np.asarray(elapsed).reshape(-1, 4)
    return dict(batches=len(elapsed), mean_ms=float(np.mean(elapsed)), p50_ms=float(np.median(elapsed)),
                matched_ms=float(timings[:, [0, 1, 3]].mean()), other_ms=float(timings[:, 2].mean()),
                p95_ms=float(np.percentile(elapsed, 95)), us_per_row=1000 * sum(elapsed) / rows)


@torch.inference_mode()
def compare(model, inputs, rounds):
    """Time the same A/B/C/A workload. Include input copies, output ownership and fallback."""
    cuda = inputs[0]["token_ids"].is_cuda
    hidden = []
    hook = model.game_blocks[0].register_forward_pre_hook(lambda _, args: hidden.append(args))
    try:
        reference = [model(x) for x in inputs]
    finally:
        hook.remove()
    if torch.equal(hidden[0][0], hidden[1][0]):
        raise ValueError("Expected different game activations")
    for x, (scores, values) in zip(inputs, reference, strict=True):
        valid = x["action_pos"] >= 0
        if (not torch.isfinite(scores[valid]).all() or not torch.isneginf(scores[~valid]).all()
                or not torch.isfinite(values).all()):
            raise ValueError("Invalid eager output")

    blocks, norm = model.game_blocks, model.norm
    sequence = (0, 1, 2, 0)
    rows = sum(hidden[i][0].shape[0] for i in sequence)

    def eager(x, cos, sin, mask):
        for block in blocks:
            x = block(x, cos, sin, mask)
        return norm(x)

    def measure(run):
        elapsed, outputs = [], []
        if cuda:
            torch.cuda.synchronize()
        for i in sequence:
            start = perf_counter()
            outputs.append(run(*hidden[i]))
            if cuda:
                torch.cuda.synchronize()
            elapsed.append((perf_counter() - start) * 1000)
        return elapsed, outputs

    shape = hidden[0][0].shape[:2]
    with game_graphs([model], [shape], limit=1) as stats:
        runs = dict(eager=eager, wrapped=model.game_blocks[0])
        cold, warm = {}, {k: [] for k in runs}
        for name, run in runs.items():
            times, output = measure(run)
            cold[name] = dict(first_ms=times[0], **summary(times, rows))
            if name == "eager":
                expected = output
            else:
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
        first = stats.copy()
        if cuda and (first["captures"], first["hits"], first["fallback"]) != (1, 2, 1):
            raise RuntimeError(f"Unexpected capture/replay counts: {first}")
        for run in runs.values():
            measure(run)
        for turn in range(rounds):
            for name in (reversed(runs) if turn % 2 else runs):
                times, output = measure(runs[name])
                warm[name].extend(times)
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
        # Also verify downstream policy and value heads on each actual request.
        torch.testing.assert_close([model(x) for x in inputs], reference, rtol=0, atol=0)
    return dict(shapes=[list(hidden[i][0].shape) for i in sequence], rows_per_round=rows,
                cold=cold, first_counts=first, rounds=rounds, total_counts=stats,
                warm={name: summary(t, rows * rounds) for name, t in warm.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rounds", type=int, default=5, choices=range(1, 31))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.125)
        torch.cuda.reset_peak_memory_stats()
    inputs = select_inputs(torch.load(args.data, map_location="cpu", weights_only=True))
    entry = V7_BASELINE["checkpoints"]["base"]
    path = resolve_v7_path(entry["path"])
    tokenizer = resolve_v7_path("checkpoints/v7/tokenizer.json")
    if sha256_file(path) != entry["sha256"] or sha256_file(tokenizer) != TOKENIZER_SHA256:
        raise ValueError("Expected frozen V7 base checkpoint and tokenizer")
    model, _ = load_v62(path, tokenizer)
    model.requires_grad_(False).to(args.device)
    batches = [{k: v.to(args.device) for k, v in x.items()} for x in inputs]
    result = compare(model, batches, args.rounds)
    if args.device == "cuda":
        result.update(allocated_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                      reserved_peak_mib=torch.cuda.max_memory_reserved() / 2**20)
    print(json.dumps(dict(device=args.device, precision="fp32", **result), allow_nan=False))


if __name__ == "__main__":
    main()
