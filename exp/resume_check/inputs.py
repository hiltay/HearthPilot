"""Validate the recorded development pairs against the action-Q batch layout."""

import math

import torch

from rollouts import OPTIONS, POLICY_SHA256, SEEDS, check_summary, read_pair, require, sha256, trainer


def check_search(step):
    actions, chosen = step["Actions"], step["ChosenIdx"]
    n = len(actions)
    require(type(chosen) is int and 0 <= chosen < n, "Invalid ChosenIdx")
    for action in actions:
        for key in ("SourceTokenIdx", "TargetTokenIdx"):
            pos = action[key]
            require(type(pos) is int and (pos == -1 or 1 <= pos <= len(step["State"]["Tokens"])),
                    f"Invalid {key}")
    if "SearchQ" not in step and "SearchVisits" not in step:
        # The engine can choose a lethal before Gumbel search. Preserve the
        # observed action but never manufacture Q labels for that decision.
        value = step.get("OldValueProb")
        if n == 1 or ("RootValueLogit" not in step and step.get("OldLogProb") == 0
                      and type(value) in (int, float) and 0 <= value <= 1):
            return False
    q, visits = step.get("SearchQ"), step.get("SearchVisits")
    require(isinstance(q, list) and isinstance(visits, list) and len(q) == len(visits) == n,
            "Misaligned or absent search labels")
    require(all(type(x) in (int, float) and math.isfinite(x) for x in q), "Invalid SearchQ")
    require(all(type(x) is int and x >= 0 for x in visits), "Invalid SearchVisits")
    return sum(x > 0 for x in visits) >= 2


def check_game(game, vocab, config):
    decisions, histories = [], []
    for key in ("Steps", "EotSamples"):
        for sample in game[key]:
            require(not {"OppHandIds", "OppDeckCounts"}.intersection(sample), "Privileged rollout")
            seat, cursor = sample["Seat"], sample["EventCursor"]
            require(type(seat) is int and seat in (1, 2), "Invalid sample seat")
            events = game[f"EventsSeat{seat}"]
            require(type(cursor) is int and 0 <= cursor <= len(events), "Invalid EventCursor")
            if key == "Steps":
                if not check_search(sample):
                    continue
                decisions.append(sample)
            histories.append(trainer.encode_events(events[max(0, cursor - 256):cursor], vocab))

    require(decisions and game["EotSamples"], "Missing supervised decisions or EOT samples")
    batch, rows, q, visited, eot, targets = trainer.pack_action_q([game], vocab, "cpu", config)
    require(not trainer.PRIVATE_FIELDS.keys() & batch.keys(), "Privileged batch")
    require(rows == list(range(len(decisions))) and eot == list(range(len(rows), len(histories))),
            "Unexpected action-Q row order")
    for field, expected in trainer.pack_history(histories, "cpu").items():
        require(torch.equal(batch[field], expected), f"History mismatch in {field}")
    require(targets.tolist() == [trainer.outcome(game, s["Seat"]) for s in game["EotSamples"]],
            "Incorrect EOT perspective")
    require(not batch["act_mask"][eot].any(), "Actions on EOT rows")
    global_ids, _ = trainer.eot_mask_tag_ids(vocab, config)
    pairs = 0
    for i, step in enumerate(decisions):
        n = len(step["Actions"])
        row = trainer.encode_state(step, vocab, config=config)
        # The v3 global feature mask can remap 1-based token pointers.
        row = trainer.strip_global_dead_tags_row(row, global_ids, version=config.eot_mask_version)
        for field in ("act_info", "act_ids", "act_flags"):
            require(batch[field][i, :n].tolist() == row[field], f"Wrong action order in {field}")
        require(torch.equal(batch["act_mask"][i], torch.arange(q.size(1)) < n), "Wrong legal mask")
        require(q[i, :n].tolist() == step["SearchQ"] and not visited[i, n:].any()
                and visited[i, :n].tolist() == [v > 0 for v in step["SearchVisits"]],
                "Search label or mask mismatch")
        values = q[i, visited[i]].tolist()
        pairs += sum(a > b for a in values for b in values)
    require(pairs > 0, "No strict comparisons between visited actions")
    return batch, dict(decisions=len(rows), pairs=pairs, eot=len(eot))


def checked_inputs(init, data, manifest):
    require(sha256(init) == manifest["policy"] == POLICY_SHA256, "Wrong initial checkpoint")
    require(manifest["options"] == OPTIONS and manifest["seeds"] == SEEDS, "Wrong rollout setup")
    model, vocab = trainer.load_checkpoint(init, "cpu")
    config = model.config
    require(config.history_mode == "full" and config.max_events == 256
            and config.eot_mask_version == 3 and not config.use_omniscient_critic,
            "Unexpected AutoStone configuration")
    counts, probe = {}, None
    for split, seed in SEEDS.items():
        path = data / f"{split}.jsonl"
        require(sha256(path) == manifest["files"][split], f"Changed {split} data")
        games = read_pair(path, seed)
        check_summary(manifest["summaries"][split], games)
        for game in games:
            batch, stats = check_game(game, vocab, config)
            if split == "train":
                counts[game["Seat"]] = stats
            elif game["Seat"] == 1:
                probe = batch
    return vocab, config, counts, probe
