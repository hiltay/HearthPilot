"""Offline opponent stratification. No policy or inference inputs are produced."""

import math
import re
import runpy
from collections import defaultdict
from datetime import datetime
from fractions import Fraction
from pathlib import Path

from .decks import checked_pool


def shares(snapshot):
    if snapshot["source"] != "HSGuru" or snapshot["format"] != "standard":
        raise ValueError("expected one standard HSGuru snapshot")
    weights = {}
    for row in snapshot["rows"]:
        if set(row) != {"id", "share"}:
            raise ValueError("expected one scoped table of id/share rows")
        name = row["id"]
        if (not isinstance(name, str) or not name.strip() or name in weights
                or name.startswith("local:")):
            raise ValueError("missing or duplicate archetype")
        weight = Fraction(str(row["share"]))
        if not 0 <= weight <= 1:
            raise ValueError("expected a share in [0,1]")
        weights[name] = weight
    if not 0 < sum(weights.values()) <= 1:
        raise ValueError("invalid share total")
    return weights


def candidate_reasons(config, snapshot):
    pool, target = config["pool"], config["target"]
    if pool["format"] != "standard" or target["format"] != "standard":
        raise ValueError("cannot mix formats")
    if any(not isinstance(v, str) or v.strip().lower() in ("", "unknown")
           for v in (pool["source"], pool["rank"], target["rank"])):
        raise ValueError("missing source or rank")
    local = (pool["source"], pool["rank"]) == ("local", "local")
    if not local and pool["rank"] != target["rank"]:
        raise ValueError("different pool rank")
    if snapshot["rank"] != target["rank"]:
        raise ValueError("different snapshot rank")

    reasons = []
    for key, scope in (("pool", pool), ("snapshot", snapshot)):
        for field in ("patch", "build"):
            if scope[field] != target[field]:
                reasons.append(f"{key}.{field} mismatch")
        if not re.fullmatch(r"\d+\.\d+\.\d+", str(scope["patch"])):
            reasons.append(f"{key}.patch incomplete")
        if type(scope["build"]) is not int or scope["build"] <= 0:
            reasons.append(f"{key}.build unknown")
        if not isinstance(scope["window"], str) or scope["window"].strip().lower() in ("", "unknown"):
            reasons.append(f"{key}.window unknown")
        if not scope["captured"] or not datetime.fromisoformat(scope["captured"]).tzinfo:
            reasons.append(f"{key}.captured unknown")
    if snapshot["window"] != target["window"]:
        reasons.append("snapshot.window mismatch")
    if not local and pool["window"] != target["window"]:
        reasons.append("pool.window mismatch")
    for flag in ("rules_verified", "mapping_verified"):
        if config.get(flag) is not True:
            reasons.append(flag + " required")
    return reasons


def quotas(weights, count, exploration):
    """Largest remainder with exact arithmetic and stable ties."""
    exploration = Fraction(str(exploration))
    weights = {name: Fraction(str(w)) for name, w in weights.items()}
    if not 0 <= exploration <= 1 or any(w < 0 for w in weights.values()):
        raise ValueError("invalid allocation weights")
    if type(count) is not int or count <= 0 or not weights:
        raise ValueError("nonempty opponent list and positive budget required")
    total = sum(weights.values())
    if total == 0 and exploration != 1:
        raise ValueError("no positive share for weighted sampling")
    if exploration and count < len(weights):
        raise ValueError("budget too small to preserve exploration")
    uniform = exploration / len(weights)
    target = {name: count * (uniform + (1 - exploration) * w / (total or 1))
              for name, w in weights.items()}
    result = {name: math.floor(q) for name, q in target.items()}
    order = sorted(result, key=lambda name: (result[name] - target[name], name))
    for name in order[:count - sum(result.values())]:
        result[name] += 1
    if exploration:
        # At very small budgets, preserve at least one sample of every stratum.
        for name in sorted(result):
            if not result[name]:
                donor = min((n for n in result if result[n] > 1),
                            key=lambda n: (target[n] - result[n], n))
                result[donor] -= 1
                result[name] = 1
    return result


def balanced_opponent(seed, size, primary):
    """V7PpoWorker.BalancedDeckPair for a singleton primary_deck (row always 0)."""
    cols = size - 1
    block = seed // cols % 20
    shift = block // (10 // math.gcd(cols, 10))
    if block >= 10 and cols % 4 == 2:
        shift += 1
    group = math.gcd(cols, 20)
    col = seed % cols - seed % group + (seed + shift) % group
    for salt in (1, 3, 5):
        x = (0x9E3779B9 * (salt + 1)) & 0xFFFFFFFF
        x = ((x ^ (x >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        x = ((x ^ (x >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
        col = (col + (x ^ (x >> 16))) % cols
    return col if col < primary else col + 1


def schedule(pool, spec, counts, groups, blocked):
    # Stable OrderByDescending(label == "防战") in V7ReadDecks.
    order = sorted(pool, key=lambda label: label != "防战")
    own = order.index(spec["primary"])
    left = {}
    for name, labels in groups.items():
        q, r = divmod(counts[name], len(labels))
        for i, label in enumerate(sorted(labels)):
            left[label] = q + (i < r)
    rows = []
    for seed in range(spec["first"], spec["stop"]):
        if any(lo <= seed <= hi for lo, hi in blocked):
            continue
        label = order[balanced_opponent(seed, len(order), own)]
        if left.get(label, 0):
            rows.append(dict(seed=seed, opponent=label))
            left[label] -= 1
            if len(rows) == spec["count"]:
                return rows
    raise ValueError("insufficient eligible seeds in split interval")


def partition(keys, families, mapping, splits):
    """Check all selected roles before allocating a single seed."""
    aliases = {}
    for label, name in mapping.items():
        if label not in keys or not isinstance(name, str) or not name.strip():
            raise ValueError("invalid mapping")
        if aliases.setdefault(keys[label], name) != name:
            raise ValueError("conflicting mappings for one deck")

    if not splits or not set(splits) <= {"train", "tune", "final"}:
        raise ValueError("invalid split names")

    assigned, intervals, training = {}, [], set()
    prepared = {}
    for split in ("train", "tune", "final"):
        if split not in splits:
            continue
        spec = splits[split]
        first, stop = spec["first"], spec["stop"]
        if type(first) is not int or type(stop) is not int or not 0 <= first < stop <= 7_000_000:
            raise ValueError("invalid development range")
        if any(max(first, a) < min(stop, b) for a, b in intervals):
            raise ValueError("overlapping seed intervals")
        intervals.append((first, stop))
        own = spec["primary"]
        if (not isinstance(own, str) or own != own.strip() or own.startswith(("@", "["))
                or any(c in own for c in ",\r\n")):
            raise ValueError("label incompatible with primary_deck")
        if not isinstance(spec["opponents"], list) or not spec["opponents"]:
            raise ValueError("expected nonempty opponent list")
        if type(spec["count"]) is not int or spec["count"] <= 0:
            raise ValueError("expected positive budget")
        groups = defaultdict(list)
        seen = set()
        for label in [own, *spec["opponents"]]:
            if label not in mapping:
                raise ValueError(f"missing explicit mapping: {label}")
            for kind, value in (("deck", keys[label]), ("family", families[label]),
                                ("pair", tuple(sorted((mapping[own], mapping[label]))))):
                if kind == "pair" and label == own:
                    continue
                if assigned.setdefault((kind, value), split) != split:
                    raise ValueError(f"cross-split {kind}: {label}")
            if keys[label] in seen:
                if keys[label] == keys[own]:
                    raise ValueError("primary reused as opponent")
                continue
            seen.add(keys[label])
            if label != own:
                groups[mapping[label]].append(label)
        if split == "train":
            training.update([mapping[own], *groups])
        prepared[split] = groups
    return prepared, training


def plan(pool, validation, snapshot, config):
    weights = shares(snapshot)
    reasons = candidate_reasons(config, snapshot)
    keys, families = checked_pool(pool, validation, config.get("near", 3))
    splits = config["splits"]
    prepared, training = partition(keys, families, config["mapping"], splits)
    if not {"train", "final"} <= splits.keys():
        reasons.append("train and final required")
    exploration = Fraction(str(config.get("exploration", "0.2")))
    if not 0 < exploration <= 1:
        raise ValueError("training exploration must be in (0,1]")
    # Import just the upstream seed constants and parser without v62's ML imports.
    protected = runpy.run_path(str(Path(__file__).parents[1] / "v62" / "protected_seeds.py"))
    blocked = protected["seed_ranges"](protected["FORBID"])
    blocked += protected["seed_ranges"](config.get("exclude", ""))

    result = {}
    for split, groups in prepared.items():
        spec = splits[split]
        if any(k not in weights and not k.startswith("local:") for k in groups):
            raise ValueError("unmatched opponent ID: use local: for explicit exploration")
        p = {name: weights.get(name, Fraction(0)) for name in groups}
        uniform = exploration if split == "train" else 0
        if not sum(p.values()) and uniform != 1:
            reasons.append(f"{split}: no positive share")
            counts = dict.fromkeys(p, 0)
        else:
            counts = quotas(p, spec["count"], uniform)
        covered = sum(w for name, w in p.items() if counts[name])
        item = dict(primary=spec["primary"], quotas=counts, covered=float(covered),
                    uncovered=float(1 - covered), unlisted=float(1 - sum(weights.values())),
                    missing={k: float(v) for k, v in weights.items() if not counts.get(k)},
                    strata={k: dict(share=float(v), labels=groups[k], seen=k in training)
                            for k, v in p.items()})
        result[split] = item
    if not reasons:
        for split, item in result.items():
            spec = splits[split]
            rows = schedule(pool, spec, item["quotas"], prepared[split], blocked)
            item["pairs"] = rows
            item["options"] = dict(primary_deck=spec["primary"], deck_schedule="balanced",
                                   group_k=1, swap_decks=0, include_privileged=0, workers=1,
                                   seed_list=",".join(str(r["seed"]) for r in rows))
    return dict(candidate_reasons=reasons, unique=len(set(keys.values())),
                families=len(set(families.values())), splits=result)


def score(item, games):
    """Score complete two-seat rollout groups only. Missing groups are reported."""
    expected = {r["seed"]: r["opponent"] for r in item["pairs"]}
    if len(expected) != len(item["pairs"]):
        raise ValueError("repeated seed in plan")
    results = {}
    for game in games:
        seed, seat, winner = game["Seed"], game["Seat"], game["Winner"]
        if (type(seed) is not int or seed not in expected or type(seat) is not int or seat not in (1, 2)
                or type(winner) is not int or winner not in (0, 1, 2)
                or type(game["GroupId"]) is not int or game["GroupId"] != 0
                or game["Primary"] != item["primary"] or game["Opponent"] != expected[seed]
                or game.get("Error") or (seed, seat) in results):
            raise ValueError("invalid, duplicate or unexpected rollout result")
        results[seed, seat] = 0.5 if winner == 0 else float(winner == seat)

    by_label = {label: name for name, group in item["strata"].items() for label in group["labels"]}
    values = defaultdict(list)
    missing = {}
    for seed, label in expected.items():
        absent = [s for s in (1, 2) if (seed, s) not in results]
        if absent:
            missing[seed] = absent
        else:
            values[by_label[label]].append((results[seed, 1] + results[seed, 2]) / 2)
    strata = {}
    for name, group in item["strata"].items():
        rows = values[name]
        strata[name] = dict(complete=len(rows), planned=item["quotas"][name], seen=group["seen"],
                            mean=sum(rows) / len(rows) if rows else None)
    means = {k: v["mean"] for k, v in strata.items() if v["mean"] is not None}
    p = {k: item["strata"][k]["share"] for k in means}
    covered = sum(p.values())
    return dict(strata=strata, missing_seats=missing, covered=covered, uncovered=1 - covered,
                equal=sum(means.values()) / len(means) if means else None,
                conditional=sum(p[k] * means[k] for k in means) / covered if covered else None)
