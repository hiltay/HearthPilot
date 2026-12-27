"""Read paired, public AutoStone rollouts as V7 inference requests."""

from collections import defaultdict
import json

import numpy as np
import torch

from exp.v62 import gpu_server as server
from exp.v62.encoder_v2 import encode_wire_batch_v2
from exp.v62.protected_seeds import FORBID, seed_ranges
from exp.train_autostone import encode_events, encode_state


ROUTES = ("policy", "turn0", "value")
PROTECTED = seed_ranges(FORBID)


def wire_row(game, sample, route, vocab):
    """Mirror the full (non-slim) wire. Never read search targets or outcomes."""
    seat = sample["Seat"]
    if seat not in (1, 2) or {"OppHandIds", "OppDeckCounts"} & sample.keys():
        raise ValueError("Expected a public observation for one seat")
    state = sample["State"]
    if len(state["Dense128"]) != 128 or any(len(t["Attrs"]) != 44 for t in state["Tokens"]):
        raise ValueError("Expected v3 state widths")
    events = game[f"EventsSeat{seat}"]
    end = 0 if route == "turn0" else sample["EventCursor"]
    if type(end) is not int or not 0 <= end <= len(events):
        raise ValueError("Invalid event cursor")
    policy = route == "policy"
    if policy:
        if not 0 <= sample["ChosenIdx"] < len(sample["Actions"]):
            raise ValueError("Invalid action index")
    elif sample.get("Actions"):
        raise ValueError("Value-only requests cannot carry actions")
    cfg = server.AutoConfig(comp_role_vocab=9)
    row = encode_state(sample, vocab, actions=policy, privileged=False, config=cfg)
    row.update(encode_events(events[max(0, end - 256):end], vocab))
    # FrameReader dtypes matter, including for empty event histories.
    widths = dict(ev_meta=5, ev_delta=6, tok_comp_roles=6, tok_comp_ids=6,
                  tok_attrs=44, act_info=5, act_flags=4, act_ids=2)
    for name, values in row.items():
        if name in ("tok_zone", "tok_slot", "tok_comp_roles", "ev_meta"):
            dtype = np.uint8
        elif name == "act_info":
            dtype = np.int16
        elif name in ("dense", "deck_counts", "played_counts", "tok_attrs", "ev_delta", "act_flags"):
            dtype = np.float32
        else:
            dtype = np.int32
        array = np.asarray(values, dtype=dtype)
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite {name}")
        row[name] = array.reshape(len(values), widths[name]) if name in widths else array
    server.wire._validate([row], cfg, len(vocab) - 1, policy)
    if not policy and server.is_turn0(row) != (route == "turn0"):
        raise ValueError("Unexpected Turn0 routing")
    return row


def read_rollout(path, vocab, per_game):
    """Take a deterministic prefix of each route per game, with both seats per seed."""
    rows = {name: [] for name in ROUTES}
    seen = defaultdict(set)
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            game = json.loads(line)
            seed, seat = game["Seed"], game["Seat"]
            if (type(seed) is not int or not 0 <= seed < 7_000_000
                    or any(lo <= seed <= hi for lo, hi in PROTECTED)):
                raise ValueError("Expected unprotected development seeds")
            if seat not in (1, 2) or seat in seen[seed] or game["GroupId"] != 0:
                raise ValueError("Expected one game per seed and seat")
            seen[seed].add(seat)
            if any({"OppHandIds", "OppDeckCounts"} & s.keys() for s in game["Steps"]):
                raise ValueError("Privileged rollout")
            if sorted(s["Seat"] for s in game["Turn0Samples"]) != [1, 2]:
                raise ValueError("Missing opening observation")
            for route, field in zip(ROUTES, ("Steps", "Turn0Samples", "EotSamples"), strict=True):
                if not game[field]:
                    raise ValueError(f"Missing {field}")
                for sample in game[field][:per_game]:
                    rows[route].append(wire_row(game, sample, route, vocab))
    if not seen or any(seats != {1, 2} for seats in seen.values()):
        raise ValueError("Incomplete seed pair")
    return sorted(seen), rows


def encode_inputs(rows, route, encoder_info):
    """Use the anchor's V622 observation mask and trainable, batch-local card reader."""
    encoder, _, _, global_ids, strip_ids, _, lookup = encoder_info
    if route != "policy":
        rows = [dict(server.mask_v62_eot_wire_row(row, global_ids, strip_ids, mode="legacy"),
                     act_ids=[], act_info=[], act_flags=[]) for row in rows]
    batch = encode_wire_batch_v2(rows, encoder, *lookup, use_cache=False)
    pos = batch["action_pos"]
    for i, row in enumerate(rows):
        n = len(row["act_ids"])
        end = int(batch["value_pos"][i])
        if not torch.equal(pos[i, :n], torch.arange(end - n, end)) or not (pos[i, n:] == -1).all():
            raise ValueError("Action order or padding mismatch")
    return batch
