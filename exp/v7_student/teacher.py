"""Label independent public rollouts with the frozen V7 mixed worker."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch

from exp.v62 import gpu_server as server
from exp.v62.v7_manifest import V7_BASELINE, frozen_v7_slot, resolve_v7_path, sha256_file
from .graphs import game_graphs
from .records import encode_inputs, read_rollout


TOKENIZER_SHA256 = "6f628d00a75fcb97e5c6c3c4d7c9f245f544886cd8e669324eae62c660001111"


@contextmanager
def frozen_teacher(device, batch_size):
    anchor, opts = frozen_v7_slot()
    tok = resolve_v7_path("checkpoints/v7/tokenizer.json")
    if sha256_file(tok) != TOKENIZER_SHA256:
        raise ValueError("Expected the released V7 tokenizer")
    args = argparse.Namespace(device=device, max_batch=batch_size, bf16=device == "cuda",
                              v62_cache=False, v62_eot_only_value=V7_BASELINE["eot_only_value"],
                              tokenizer=tok, raw_heads=None, **opts)
    worker = server.MixedWorker(args)
    try:
        worker.add_v62(0, anchor, args)
        for model in worker.encoders:
            model.requires_grad_(False)
        yield worker
    finally:
        worker.close()


def predict(worker, route, rows):
    model, vocab, cfg, _ = worker.slots[0]
    policy = route == "policy"
    preds = worker.predict(model, len(vocab), cfg, 3 if policy else 2, rows)
    if len(preds) != len(rows):
        raise ValueError("Teacher row count mismatch")
    values = torch.tensor([p[0] if policy else p for p in preds], dtype=torch.float32)
    width = max(len(r.get("act_ids", ())) for r in rows)
    logits = torch.full((len(rows), width), -torch.inf)
    if policy:
        for i, ((_, scores), row) in enumerate(zip(preds, rows, strict=True)):
            n = len(row["act_ids"])
            if scores.shape != (n,) or not n:
                raise ValueError("Teacher action count mismatch")
            logits[i, :n] = torch.from_numpy(scores)
    return logits, values


def audit_pass(worker, requests, shapes=()):
    """Also check pre-fusion outputs, including invalid positions trimmed by the server."""
    trace, results, handles = [], [], []

    def record(model, args, output):
        scores, values = output
        valid = args[0]["action_pos"] >= 0
        if scores is not None:
            if not torch.isfinite(scores[valid]).all() or not torch.isneginf(scores[~valid]).all():
                raise ValueError("Invalid member action logits")
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite member value")
        trace.append((id(model), valid.cpu(), values.cpu(), scores.cpu() if scores is not None else None))

    try:
        handles = [m.register_forward_hook(record) for m in worker.encoders]
        with game_graphs(worker.encoders, shapes) as stats:
            t0 = perf_counter()
            for _, route, rows in requests:
                results.append(predict(worker, route, rows))
            stats["seconds_with_checks"] = perf_counter() - t0
            stats["member_batches"] = len(trace)
    finally:
        for handle in handles:
            handle.remove()
    return results, trace, stats


def export(worker, train, validation, per_game, batch_size, shapes):
    model, vocab, _, _ = worker.slots[0]
    data = dict(version=1, anchor=asdict(model.config), tokenizer_sha256=TOKENIZER_SHA256,
                teacher_dtype=str(worker.dtype))
    requests = []
    for split, path in (("train", train), ("validation", validation)):
        seeds, routes = read_rollout(path, vocab, per_game)
        data[split] = dict(seeds=seeds, source_sha256=sha256_file(path), batches=[])
        for route, rows in routes.items():
            for i in range(0, len(rows), batch_size):
                requests.append((split, route, rows[i:i + batch_size]))
    if set(data["train"]["seeds"]) & set(data["validation"]["seeds"]):
        raise ValueError("Overlapping training and validation seeds")
    eager, trace, stats = audit_pass(worker, requests)
    print("Eager", json.dumps(stats), flush=True)
    if shapes:
        replay, trace2, stats = audit_pass(worker, requests, shapes)
        torch.testing.assert_close(trace2, trace, rtol=0, atol=0)
        torch.testing.assert_close(replay, eager, rtol=0, atol=0)
        print("Exact parity", json.dumps(stats), flush=True)
    for (split, route, rows), (logits, values) in zip(requests, eager, strict=True):
        inputs = encode_inputs(rows, route, worker.encoders[model])
        valid = inputs["action_pos"] >= 0
        if not torch.equal(valid, torch.isfinite(logits)) or not torch.isfinite(values).all():
            raise ValueError("Teacher target alignment failed")
        data[split]["batches"].append(dict(inputs=inputs, route=route, logits=logits, values=values))
        print(split, route, tuple(inputs["token_ids"].shape), "legal", int(valid.sum()), flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-game", type=int, default=8, help="Prefix length per game and route")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--graph-shape", nargs=2, type=int, action="append", metavar=("B", "T"),
                        help="Also audit graph replay for this exact game stack shape (repeatable)")
    args = parser.parse_args()
    if min(args.per_game, args.batch_size) < 1 or args.out.exists():
        parser.error("Expected positive limits and a new output path")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("Loading frozen S8 on", args.device, flush=True)
    start = perf_counter()
    with frozen_teacher(args.device, args.batch_size) as worker:
        print("Loaded", len(worker.encoders), "V622 instances in", perf_counter() - start, "s", flush=True)
        data = export(worker, args.train, args.validation, args.per_game, args.batch_size,
                      [tuple(shape) for shape in args.graph_shape or ()])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        torch.save(data, stream)


if __name__ == "__main__":
    main()
