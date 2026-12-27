"""Small CPU distillation run on public, pre-encoded S8 targets."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
import torch.nn.functional as F

from exp.v62.model_v2 import V622Config, V622Model, gather
from exp.v62.train_selfsearch_offline import kl_rows
from .records import ROUTES
from .teacher import TOKENIZER_SHA256


class Student(V622Model):
    def __init__(self, cfg):
        super().__init__(cfg)
        # Keep the policy head and the same shared V622 features for all requests.
        del self.value_head
        d = cfg.d_model
        self.values = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1)) for name in ROUTES
        })

    def _compute_value(self, h, batch):
        state = gather(h, batch["value_pos"][:, None])
        return self.values[batch["route"]](state).flatten()

    def forward(self, inputs, route):
        if route not in ROUTES or (route == "policy") != bool(inputs["action_pos"].size(1)):
            raise ValueError("Inconsistent request route and action width")
        return super().forward(dict(inputs, route=route), value_only=route != "policy")


def make_student(anchor):
    # The teacher already applied member scales and policy blending.
    cfg = replace(V622Config(**anchor), d_model=192, n_heads=3, ffn_dim=512, n_game_layers=4,
                  dueling_advantage=False, q_head=False, macro_skip_hidden=0, card_id_vocab=0,
                  permute_pointers=False, value_dropout=0.)
    return Student(cfg)


def load_student(path, validation_seeds=()):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["version"] != 1 or saved["tokenizer_sha256"] != TOKENIZER_SHA256:
        raise ValueError("Unexpected student version or tokenizer")
    if set(validation_seeds) & set(saved["training_seeds"]):
        raise ValueError("The student was trained on validation seeds")
    model = Student(V622Config(**saved["config"]))
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()


def losses(batch, scores, values):
    target = batch["values"]
    if target.shape != values.shape or not torch.isfinite(target).all():
        raise ValueError("Invalid value targets")
    loss = F.mse_loss(values, target, reduction="none")
    loss += F.binary_cross_entropy_with_logits(values, target.sigmoid(), reduction="none")
    if batch["route"] != "policy":
        return loss, None
    valid = batch["inputs"]["action_pos"] >= 0
    for logits in (batch["logits"], scores):
        if (logits.shape != valid.shape or not valid.any(1).all() or not torch.isfinite(logits[valid]).all()
                or not torch.isneginf(logits[~valid]).all()):
            raise ValueError("Expected finite logits on exactly the legal actions")
    return loss, kl_rows(batch["logits"], scores, valid)


@torch.no_grad()
def measure(model, batches):
    model.eval()
    outputs, kl, correct = [], [], []
    errors = {name: [] for name in ROUTES}
    for batch in batches:
        route = batch["route"]
        scores, values = model(batch["inputs"], route)
        outputs.append((scores, values))
        _, policy_kl = losses(batch, scores, values)
        errors[route].append((values.sigmoid() - batch["values"].sigmoid()).abs())
        if policy_kl is not None:
            kl.append(policy_kl)
            correct.append(scores.argmax(-1) == batch["logits"].argmax(-1))
    metrics = dict(policy_kl=torch.cat(kl).mean().item(), top1=torch.cat(correct).float().mean().item(),
                   probability_abs_error_p99={k: torch.cat(v).quantile(.99).item() for k, v in errors.items()})
    return metrics, outputs


def update(model, optimizer, batches):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    counts = {r: sum(len(b["values"]) for b in batches if b["route"] == r) for r in ROUTES}
    total = 0.
    for batch in batches:
        route = batch["route"]
        values, kl = losses(batch, *model(batch["inputs"], route))
        # Each value role and the all-legal policy KL get equal weight, independent of batch size.
        loss = (values.sum() + (kl.sum() if kl is not None else 0)) / counts[route]
        loss.backward()
        total += loss.item()
    modules = {"trunk": model.game_blocks, "actions": model.policy_head, **model.values}
    norms = {k: sum(p.grad.square().sum() for p in m.parameters() if p.grad is not None)
             for k, m in modules.items()}
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if not all(norms.values()):
        raise ValueError("Missing gradient in the trunk or a head")
    probes = {k: max(m.parameters(), key=lambda p: p.grad.abs().max().item()) for k, m in modules.items()}
    initial = {k: p.detach().clone() for k, p in probes.items()}
    optimizer.step()
    if any(torch.equal(p, initial[k]) for k, p in probes.items()):
        raise ValueError("Missing parameter update")
    return dict(loss=total, grad_norm={k: v.sqrt().item() for k, v in norms.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--evaluate", type=Path, help="Evaluate a saved student without fitting")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.lr < math.inf or (args.out and args.out.exists()):
        parser.error("Expected positive steps, finite positive learning rate and a new output path")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    data = torch.load(args.data, weights_only=True, map_location="cpu")
    if (data["version"] != 1 or data["tokenizer_sha256"] != TOKENIZER_SHA256
            or set(data["train"]["seeds"]) & set(data["validation"]["seeds"])):
        raise ValueError("Unexpected data version, tokenizer or overlapping splits")
    train, validation = (data[k]["batches"] for k in ("train", "validation"))
    if args.evaluate:
        model = load_student(args.evaluate, data["validation"]["seeds"])
        print("Validation", json.dumps(measure(model, validation)[0], allow_nan=False))
        return
    model = make_student(data["anchor"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.)
    print("Parameters", sum(p.numel() for p in model.parameters()))
    print("Validation before", json.dumps(measure(model, validation)[0], allow_nan=False))
    elapsed = 0.
    for step in range(1, args.steps + 1):
        start = perf_counter()
        result = update(model, optimizer, train)
        elapsed += perf_counter() - start
        print("Step", step, json.dumps(result, allow_nan=False))
    rows = sum(len(b["values"]) for b in train)
    throughput = dict(seconds=elapsed, rows_per_step=rows, rows_per_second=rows * args.steps / elapsed,
                      updates_per_second=args.steps / elapsed)
    print("Training throughput", json.dumps(throughput, allow_nan=False))
    metrics, reference = measure(model, validation)
    print("Validation after", json.dumps(metrics, allow_nan=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        torch.save(dict(version=1, tokenizer_sha256=TOKENIZER_SHA256, config=asdict(model.config),
                        model=model.state_dict(), steps=args.steps, training_seeds=data["train"]["seeds"]), stream)
    restored = load_student(args.out, data["validation"]["seeds"])
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(measure(restored, validation)[1], reference, rtol=0, atol=0)
    print("Exact reload parity")


if __name__ == "__main__":
    main()
