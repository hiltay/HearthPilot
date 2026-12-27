"""Snapshot-free contract tests plus integration checks on local engine observations."""

import json
import math
import os
from pathlib import Path
import unittest

import torch

from exp.v62 import gpu_server as server
from exp.v62.encoder_v2 import V622Encoder, build_wire_lookup, collate_steps_v2
from exp.v62.v7_manifest import resolve_v7_path
from exp.v7_student.graphs import _constant_key, game_graphs
from exp.v7_student.records import ROUTES, encode_inputs, read_rollout, wire_row
from exp.v7_student.student import load_student, losses, update


class ContractTest(unittest.TestCase):
    """Tensor arithmetic and error paths only. These are not game samples."""

    def test_masked_kl_and_value_loss(self):
        # KL([.75, .25] || [.5, .5]) with a padded column in the middle.
        valid = torch.tensor([[0, -1, 1]])
        target = torch.tensor([[math.log(3.), -torch.inf, 0.]])
        scores = torch.tensor([[0., -torch.inf, 0.]], requires_grad=True)
        batch = dict(route="policy", inputs=dict(action_pos=valid), logits=target, values=torch.zeros(1))
        value, kl = losses(batch, scores, torch.zeros(1))
        self.assertAlmostEqual(value.item(), math.log(2.), places=6)
        self.assertAlmostEqual(kl.item(), .75 * math.log(1.5) + .25 * math.log(.5), places=6)
        kl.sum().backward()
        torch.testing.assert_close(scores.grad, torch.tensor([[-.25, 0., .25]]))
        with self.assertRaises(ValueError):
            losses(batch, torch.zeros_like(scores), torch.zeros(1))
        with self.assertRaises(ValueError):
            losses(dict(batch, logits=target[:, :1]), scores, torch.zeros(1))

    def test_value_routes_are_independent_of_policy(self):
        for name in ("turn0", "value"):
            batch = dict(route=name, values=torch.tensor([1.]))
            value, kl = losses(batch, None, torch.zeros(1))
            self.assertIsNone(kl)
            self.assertAlmostEqual(value.item(), 1. + math.log(2.), places=6)
            with self.assertRaises(ValueError):
                losses(batch, None, torch.zeros(2))

    def test_constant_views_and_scope(self):
        matrix = torch.arange(16).view(4, 4)
        self.assertEqual(_constant_key(matrix), _constant_key(matrix[:]))
        for other in (matrix.T, matrix[:2], matrix.view(torch.float64), matrix.clone()):
            self.assertNotEqual(_constant_key(matrix), _constant_key(other))
        model = torch.nn.Module()
        model.game_blocks = blocks = torch.nn.ModuleList()
        model.norm = norm = torch.nn.Identity()
        model.eval()
        with game_graphs([model], []):
            self.assertIs(model.game_blocks, blocks)
        with game_graphs([model], [(1, 4)]) as stats:
            stack = model.game_blocks[0]
            for x in (matrix.unsqueeze(0), matrix[:2].unsqueeze(0)):
                torch.testing.assert_close(stack(x, matrix, matrix, None), x, rtol=0, atol=0)
            self.assertEqual((stats["captures"], stats["hits"], stats["fallback"]), (0, 0, 2))
        with self.assertRaises(ValueError):
            with game_graphs([model, model], [(1, 1)]):
                self.fail("Duplicate model should have failed")
        self.assertIs(model.game_blocks, blocks)
        self.assertIs(model.norm, norm)


@unittest.skipUnless(os.getenv("V7_ROLLOUT"), "set V7_ROLLOUT to a paired public rollout")
class ObservationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        tok = server.V62Tokenizer.load(resolve_v7_path("checkpoints/v7/tokenizer.json"))
        cards = list(dict.fromkeys(["", *sorted(tok.card_tokens), "UNKNOWN", "UNK", "HIDDEN", "?"]))
        cls.vocab = {c: i for i, c in enumerate(cards)}
        cls.encoder = V622Encoder(tok, max_events=128, categorical=True)
        cfg = server.AutoConfig(mask_eot_dead_features=True, eot_mask_version=3)
        masks = server.wire.eot_mask_tag_ids(cls.vocab, cfg)
        cls.info = cls.encoder, cards, False, *masks, 30., build_wire_lookup(cls.encoder, cards)
        cls.path = Path(os.environ["V7_ROLLOUT"])

    def test_independent_jsonl_encoder(self):
        _, routes = read_rollout(self.path, self.vocab, 8)
        for route, field in zip(ROUTES, ("Steps", "Turn0Samples", "EotSamples"), strict=True):
            steps = []
            with self.path.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    game = json.loads(line)
                    for sample in game[field][:8]:
                        if route == "turn0":
                            sample = dict(sample, EventCursor=0)
                        g, obs = ((game, sample) if route == "policy"
                                  else server.mask_v62_eot_jsonl(game, sample))
                        steps.append(self.encoder.encode_jsonl_step(g, obs))
            expected = collate_steps_v2(steps, self.encoder.tokenizer)
            actual = encode_inputs(routes[route], route, self.info)
            # With one token per card the model uses GIDs, never glossary pointers.
            for k in actual.keys() - {"ref_id", "src_ref_id", "tgt_ref_id"}:
                self.assertTrue(torch.equal(actual[k], expected[k]), (route, k))

    def test_visible_prefix_only(self):
        with self.path.open(encoding="utf-8-sig") as stream:
            game = json.loads(next(stream))
        step = next(s for s in game["Steps"] if s["EventCursor"] > 0 and len(s["Actions"]) > 1)
        key = f"EventsSeat{step['Seat']}"
        public = {k: step[k] for k in ("Seat", "State", "EventCursor", "Actions", "ChosenIdx")}
        before = wire_row(game, step, "policy", self.vocab)
        after = wire_row({key: game[key][:step["EventCursor"]]}, public, "policy", self.vocab)
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            wire_row(game, dict(step, OppHandIds=[]), "policy", self.vocab)
        with self.assertRaises(ValueError):
            wire_row(game, dict(step, EventCursor=len(game[key]) + 1), "policy", self.vocab)

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("V7_STUDENT"),
                         "requires CUDA and a real student snapshot")
    @torch.inference_mode()
    def test_cuda_replay(self):
        model = load_student(os.environ["V7_STUDENT"]).cuda()
        _, routes = read_rollout(self.path, self.vocab, 8)
        rows = routes["policy"]

        def encode(samples):
            batch = encode_inputs(samples, "policy", self.info)
            return {k: v.cuda() for k, v in batch.items()}

        a, b, other = encode(rows), encode(rows[::-1]), encode(rows[:1])

        def run():
            return [model(x, "policy") for x in (a, b, other, a)]

        expected = run()
        with game_graphs([model], [a["token_ids"].shape]) as stats:
            torch.testing.assert_close(run(), expected, rtol=0, atol=0)
            self.assertEqual((stats["captures"], stats["hits"], stats["fallback"]), (1, 2, 1))
            # A replaced RoPE buffer must neither match the old graph nor leave it dangling.
            pointer = model.cos.data_ptr()
            model.cos = model.cos.clone()
            torch.testing.assert_close(model(b, "policy"), expected[1], rtol=0, atol=0)
            self.assertEqual(stats["captures"], 2)
            first = next(iter(model.game_blocks[0].cache.values()))
            self.assertEqual(first.constants[0].data_ptr(), pointer)
            torch.testing.assert_close(first.constants[0], model.cos[:a["token_ids"].size(1)])


@unittest.skipUnless(os.getenv("V7_TARGETS") and os.getenv("V7_STUDENT"),
                     "set V7_TARGETS and V7_STUDENT to local teacher and student snapshots")
class StudentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = torch.load(os.environ["V7_TARGETS"], weights_only=True, map_location="cpu")

    def setUp(self):
        self.model = load_student(os.environ["V7_STUDENT"])
        self.batches = self.data["train"]["batches"]

    def test_kl_on_legal_actions(self):
        self.assertFalse(set(self.data["train"]["seeds"]) & set(self.data["validation"]["seeds"]))
        for b in self.batches:
            scores, values = self.model(b["inputs"], b["route"])
            _, kl = losses(b, scores, values)
            if b["route"] != "policy":
                self.assertIsNone(scores)
                self.assertIsNone(kl)
                continue
            for i, valid in enumerate(b["inputs"]["action_pos"] >= 0):
                ref = b["logits"][i, valid].log_softmax(0)
                pred = scores[i, valid].log_softmax(0)
                torch.testing.assert_close(kl[i], (ref.exp() * (ref - pred)).sum())
            with self.assertRaises(ValueError):
                losses(dict(b, logits=b["logits"][:, :-1]), scores, values)

    def test_heads_and_update(self):
        with self.assertRaises(ValueError):
            load_student(os.environ["V7_STUDENT"], self.data["train"]["seeds"])
        for b in self.batches:
            self.model.zero_grad(set_to_none=True)
            self.model(b["inputs"], b["route"])[1].sum().backward()
            for name, head in self.model.values.items():
                self.assertEqual(head[-1].bias.grad is not None, name == b["route"])
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-5, weight_decay=0.)
        report = update(self.model, optimizer, self.batches)
        self.assertTrue(all(v > 0 for v in report["grad_norm"].values()))

    @torch.inference_mode()
    def test_cpu_fallback(self):
        original = self.model.game_blocks

        def run():
            return [self.model(b["inputs"], b["route"]) for b in self.batches]

        expected = run()
        with game_graphs([self.model], [self.batches[0]["inputs"]["token_ids"].shape]) as stats:
            torch.testing.assert_close(run(), expected, rtol=0, atol=0)
        self.assertIs(original, self.model.game_blocks)
        self.assertEqual((stats["captures"], stats["hits"], stats["fallback"]), (0, 0, len(expected)))
