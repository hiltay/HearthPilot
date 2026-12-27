"""Offline CLI. Run from the repository root with python -m exp.meta_sampling."""

import argparse
import hashlib
import json
from pathlib import Path

from .decks import requests
from .sampling import plan, score


def unique(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("duplicate JSON key")
    return obj


def load(path):
    # Accept UTF-8 and the UTF-16 BOM produced by legacy shell redirection.
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def main():
    parser = argparse.ArgumentParser(description="离线核验标准牌池、分层调度与双席结果")
    commands = parser.add_subparsers(dest="command", required=True)
    for command, names in [
        ("prepare", ["pool"]),
        ("plan", ["pool", "validation", "snapshot", "config"]),
        ("score", ["plan", "games"]),
    ]:
        sub = commands.add_parser(command)
        for name in names:
            sub.add_argument(name, type=Path)
        if command == "score":
            sub.add_argument("--split", choices=["train", "tune", "final"], default="final")
        sub.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            result = requests(load(args.pool))
        elif args.command == "plan":
            sources = dict(pool=args.pool, validation=args.validation,
                           snapshot=args.snapshot, config=args.config)
            raw = {key: path.read_bytes() for key, path in sources.items()}
            inputs = {key: json.loads(data, object_pairs_hook=unique) for key, data in raw.items()}
            result = plan(**inputs)
            result["sha256"] = {k: hashlib.sha256(data).hexdigest() for k, data in raw.items()}
            result["target"] = inputs["config"]["target"]
            result["pool"] = inputs["config"]["pool"]
            fields = ("source", "format", "rank", "patch", "build", "window", "captured")
            result["snapshot"] = {k: inputs["snapshot"][k] for k in fields}
        else:
            manifest = load(args.plan)
            if manifest["candidate_reasons"]:
                raise ValueError("候选清单不能用于计分")
            item = manifest["splits"][args.split]
            with args.games.open(encoding="utf-8-sig") as games:
                result = score(item, (json.loads(line, object_pairs_hook=unique) for line in games))
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2, ensure_ascii=False, allow_nan=False)
            out.write("\n")
    except (KeyError, ValueError, TypeError, OSError, ZeroDivisionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
