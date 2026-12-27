"""Compare two real action-q-ft updates with and without a process restart."""

import argparse
import json
import math
import multiprocessing
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import torch

from inputs import checked_inputs
from rollouts import SEEDS, require, trainer


PARAMETERS = {"policy": "pol_head2.weight", "value": "value_head.5.weight",
              "trunk": "state_blocks.0.attn.qkv.weight"}


def exact(a, b, key="checkpoint"):
    """Include non-tensor fields, optimizer parameter groups and model buffers."""
    require(type(a) is type(b), f"Type mismatch at {key}")
    if torch.is_tensor(a):
        require(a.dtype == b.dtype and torch.equal(a, b) and torch.isfinite(a).all(),
                f"Invalid or unequal tensor at {key}")
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), f"Different fields at {key}")
        for k in a:
            exact(a[k], b[k], f"{key}.{k}")
    elif isinstance(a, (list, tuple)):
        require(len(a) == len(b), f"Length mismatch at {key}")
        for i, (x, y) in enumerate(zip(a, b)):
            exact(x, y, f"{key}[{i}]")
    else:
        require(a == b, f"Value mismatch at {key}")


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.no_grad()
def predict(model, batch):
    mode = model.training
    try:
        result = model.eval()(batch)
        mask = batch["act_mask"]
        return dict(inputs=batch, legal_logits=result["policy_logits"][mask],
                    values=result["value_logit"])
    finally:
        model.train(mode)


def check_reload(path, vocab, config, probe, expected):
    model, loaded_vocab = trainer.load_checkpoint(path, "cpu")
    require(loaded_vocab == vocab and model.config == config, "Changed vocabulary or model config")
    state = load(path)
    exact(state["state_dict"], model.state_dict())
    exact(expected, predict(model, probe), "probe")
    return state


def check_adam(model, optimizer, step):
    group, = optimizer["param_groups"]
    require(group["weight_decay"] == 0, "Weight decay must stay off")
    trained = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    for (name, param), index in zip(trained, group["params"], strict=True):
        if param.grad is None:
            continue
        state = optimizer["state"][index]
        require(state["step"].item() == step, f"AdamW step mismatch for {name}")
        for key in ("exp_avg", "exp_avg_sq"):
            moment = state[key]
            require(moment.shape == param.shape, f"Wrong {key} shape for {name}")
            if name in PARAMETERS.values():
                require(moment.count_nonzero().item() > 0, f"Empty {key} for {name}")


class StopAfterSave(Exception):
    """Raised only after the trainer has atomically replaced last.pt."""


def train_phase(phase, init, data, out, manifest):
    torch.set_num_threads(2)  # Same as the action-q-ft CLI, including probe evaluation.
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    vocab, config, counts, probe = checked_inputs(init, data, manifest)
    argv = ["train_autostone.py", "action-q-ft", "--init", str(init),
            "--data", str(data / "train.jsonl"), "--out", str(out), "--device", "cpu",
            "--seed", "17", "--batch-games", "1", "--max-steps", "2", "--eval-every", "1",
            "--prefetch-workers", "0", "--wd", "0"]
    previous = None
    if phase == "resume":
        last = out / "last.pt"
        previous = check_reload(last, vocab, config, probe, load(out / "probe-1.pt"))
        argv.extend(["--resume", str(last)])

    objective = trainer.action_q_objective
    clip = torch.nn.utils.clip_grad_norm_
    save = trainer.save_checkpoint
    params, before, evidence = {}, {}, {}

    def observe_batch(model, anchor, games, vocab, args, **kwargs):
        nonlocal previous
        if previous is not None:
            exact(previous["state_dict"], model.state_dict())
            exact(previous["rng"], torch.get_rng_state(), "restored RNG")
            previous = None
        game, = games
        require(game["Seed"] == SEEDS["train"], "Probe data in training")
        evidence.clear()
        evidence.update(seed=game["Seed"], seat=game["Seat"], group=game["GroupId"])
        for key, name in PARAMETERS.items():
            params[key] = model.get_parameter(name)
            before[key] = params[key].detach().clone()
        loss, terms = objective(model, anchor, games, vocab, args, **kwargs)
        require(all(terms[k] == v for k, v in counts[game["Seat"]].items()), "Unexpected supervision")
        return loss, terms

    def observe_clip(parameters, *args, **kwargs):
        parameters = list(parameters)
        grads = [p.grad for p in parameters if p.grad is not None]
        require(all(p.grad is not None for p in params.values()), "Missing gradient")
        require(all(torch.isfinite(g).all() for g in grads), "Nonfinite gradient")
        norms = {k: p.grad.norm().item() for k, p in params.items()}
        require(all(math.isfinite(x) and x > 0 for x in norms.values()), "Missing gradient signal")
        evidence.update(gradient_tensors=len(grads), preclip_norm=norms)
        return clip(parameters, *args, **kwargs)

    def observe_save(path, model, vocab, **extra):
        if path.name != "last.pt":
            return save(path, model, vocab, **extra)
        step = extra["step"]
        require(step == extra["seen"] and extra["max_steps"] == 2, "Wrong budget or skipped batch")
        check_adam(model, extra["optimizer"], step)
        changes = {k: (p.detach() - before[k]).abs().max().item() for k, p in params.items()}
        require(all(math.isfinite(x) and x > 0 for x in changes.values()), "Missing parameter update")
        evidence.update(step=step, max_delta=changes)
        prediction = predict(model, probe)
        exact(extra["rng"], torch.get_rng_state(), "probe RNG")
        torch.save(prediction, out / f"probe-{step}.pt")
        (out / f"update-{step}.json").write_text(json.dumps(evidence, allow_nan=False), encoding="utf-8")
        save(path, model, vocab, **extra)
        if phase == "interrupt":
            require(step == 1, "Missed interruption")
            raise StopAfterSave
        exact(model.state_dict(), load(path)["state_dict"], "serialized model")
        if step == 1:
            shutil.copyfile(path, out / "first.pt")

    print(f"Running {phase} (CPU FP32, total budget 2)", flush=True)
    with (patch.object(sys, "argv", argv), patch.object(trainer, "action_q_objective", observe_batch),
          patch.object(torch.nn.utils, "clip_grad_norm_", observe_clip),
          patch.object(trainer, "save_checkpoint", observe_save)):
        try:
            trainer.main()
        except StopAfterSave:
            return
    require(phase != "interrupt" and previous is None, "Expected an interruption or reload")


def compare_step(a, b, step):
    name = "first.pt" if step == 1 else "last.pt"
    left, right = load(a / name), load(b / "last.pt")
    exact(left, right)
    require(right["step"] == right["seen"] == right["scheduler"]["last_epoch"] == step
            and right["max_steps"] == right["scheduler"]["T_max"] == right["records"] == 2
            and right["mode"] == "action-q-ft" and right["cuda_rng"] is None
            and right["scaler"] == {} and right["rng"].numel() > 0, "Incomplete training state")
    updates = [json.loads((path / f"update-{step}.json").read_text(encoding="utf-8")) for path in (a, b)]
    exact(*updates, key="update")
    moments = right["optimizer"]["state"]
    require(len(moments) == updates[0]["gradient_tensors"] > 0, "Incomplete AdamW state")
    probes = [load(path / f"probe-{step}.pt") for path in (a, b)]
    exact(*probes, key="probe")
    return updates[0]


def verify(init, data, out):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=False)
    a, b = out / "continuous", out / "interrupted"
    context = multiprocessing.get_context("spawn")
    updates = []
    for phase, directory in (("continuous", a), ("interrupt", b), ("resume", b)):
        process = context.Process(target=train_phase, args=(phase, init, data, directory, manifest))
        process.start()
        process.join()
        require(process.exitcode == 0, f"{phase} failed")
        if phase == "interrupt":
            require(not (b / "final.pt").exists(), "Interrupted run reached completion")
            updates.append(compare_step(a, b, 1))
            shutil.copyfile(b / "last.pt", b / "first.pt")
    updates.append(compare_step(a, b, 2))
    require({item["seat"] for item in updates} == {1, 2}, "Repeated or skipped game")
    logs = [(path / "action-q-log.jsonl").read_bytes() for path in (a, b)]
    require(logs[0] == logs[1] and len(logs[0].splitlines()) == 2, "Training logs differ")
    metrics = [json.loads(line) for line in logs[0].splitlines()]
    for step, row in enumerate(metrics, 1):
        require(row["step"] == step and all(math.isfinite(x) for x in row.values())
                and row["grad_norm"] > 0 and row["lr"] > 0, "Invalid training metric")
    vocab, config, _, probe = checked_inputs(init, data, manifest)
    state = check_reload(b / "last.pt", vocab, config, probe, load(b / "probe-2.pt"))
    exact(state["state_dict"], load(b / "final.pt")["state_dict"])
    report = dict(torch=str(torch.__version__), vocab=len(vocab), inputs=manifest["files"],
                  engine=manifest["engine"], metrics=metrics, updates=updates,
                  probe_logits=int(probe["act_mask"].sum()), probe_values=len(probe["act_mask"]))
    (out / "verified.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("PASS: identical updates, logs, full checkpoints and fixed-input predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Directory from rollouts.py")
    parser.add_argument("--out", type=Path, required=True, help="New directory")
    args = parser.parse_args()
    verify(args.init, args.data, args.out)
