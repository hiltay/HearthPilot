"""Collect two development seed pairs with the released AutoStone policy on CPU."""

import argparse
from contextlib import redirect_stderr
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_autostone as trainer
from v62.protected_seeds import FORBID, seed_ranges


POLICY_SHA256 = "7958099034bb1d93624b673c1dad091e840daa309cfc8077dd4f28c0e52dcd6c"
SEEDS = {"train": 6_900_101, "probe": 6_900_100}
OPTIONS = dict(opp_model="self", seeds=1, group_k=1, workers=1, record=1,
               include_privileged=0, forbid_v5=1, search_mode="gumbel",
               rollout_k=4, gumbel_m=4, lethal_k=4, deterministic_search=1, report_full_opp_cfg=1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_seed(seed):
    trainer.validate_dev_seed_range(seed, 1)
    require(not any(lo <= seed <= hi for lo, hi in seed_ranges(FORBID)), "Protected seed")


def read_pair(path, seed):
    games = [json.loads(line) for line in path.read_bytes().splitlines()]
    require(len(games) == 2, "Expected exactly two games")
    for game in games:
        check_seed(game["Seed"])
        require(game["Seed"] == seed and type(game["GroupId"]) is int and game["GroupId"] == 0,
                "Unexpected seed or group")
        require(type(game["Seat"]) is int and game["Seat"] in (1, 2), "Invalid seat")
        require(type(game["Winner"]) is int and game["Winner"] in (0, 1, 2)
                and game["Steps"] and game["EotSamples"], "Incomplete game")
    require(games[0]["Seat"] != games[1]["Seat"], "Duplicate seat")
    return games


def check_summary(summary, games):
    require(summary["games"] == 2 and summary["errors"] == 0 and summary["record"] is True
            and summary["steps"] == sum(len(game["Steps"]) for game in games),
            "Incomplete rollout or missing records")
    # The synchronous JSONL path without fastpath omits null v5_hits. With
    # opp_model=self, ResolveOpponentSearch returns the learner's search object.
    require(summary.get("v5_hits", 0) == 0, "Unexpected v5 calls")
    if "include_privileged" in summary or "group_k" in summary:
        require(summary.get("include_privileged") is False
                and type(summary.get("group_k")) is int and summary["group_k"] == 1
                and "learner_cfg" in summary, "Invalid rollout configuration receipt")
    expected = dict(SearchMode="gumbel", RolloutK=4, GumbelM=4, LethalK=4, DeterministicSearch=True)
    require(all(summary["opp_cfg"].get(k) == v for k, v in expected.items()), "Unexpected opp_cfg")
    if "learner_cfg" in summary:
        require(summary["learner_cfg"] == summary["opp_cfg"], "Unexpected learner_cfg")


def collect(args):
    require(sha256(args.init) == POLICY_SHA256, "Expected V7 aux_policy_bc/best.pt")
    for seed in SEEDS.values():
        check_seed(seed)
    args.out.mkdir(parents=True, exist_ok=False)
    decks = trainer.EXP / "standard-decks-legend18.json"
    engine = {name: sha256(args.worker.with_name(name))
              for name in (args.worker.name, "HsSim.dll", "SabberStoneCore.dll")}
    manifest = dict(policy=POLICY_SHA256, engine=engine, decks=sha256(decks),
                    seeds=SEEDS, options=OPTIONS, summaries={}, files={})
    server = SimpleNamespace(port=0, device="cpu", bf16=False, compile=False)
    os.environ.update(AUTOSTONE_NATIVE_SERVER="0", DOTNET_PROCESSOR_COUNT="1",
                      DOTNET_CLI_TELEMETRY_OPTOUT="1", PYTHONDONTWRITEBYTECODE="1")
    with trainer.gpu_server(server, args.init) as port:
        for split, seed in SEEDS.items():
            path = args.out / f"{split}.jsonl"
            command = trainer.worker_command(args, "autostone-rollout", model=f"gpu:127.0.0.1:{port}/0",
                                             first=seed, decks=decks, out=path.resolve(), **OPTIONS)
            with (args.out / f"{split}.log").open("w", encoding="utf-8") as log, redirect_stderr(log):
                summary = trainer.run_worker(command, timeout=300)
            check_summary(summary, read_pair(path, seed))
            manifest["summaries"][split] = summary
            manifest["files"][split] = sha256(path)
            print(f"{split}: games={summary['games']} steps={summary['steps']} errors=0", flush=True)
    require(all(sha256(args.worker.with_name(name)) == digest for name, digest in engine.items())
            and sha256(decks) == manifest["decks"] and sha256(args.init) == POLICY_SHA256,
            "Rollout inputs changed during collection")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True, help="Prebuilt Experiment.dll")
    parser.add_argument("--dotnet", type=Path, default=trainer.DEFAULT_DOTNET)
    parser.add_argument("--out", type=Path, required=True)
    collect(parser.parse_args())
