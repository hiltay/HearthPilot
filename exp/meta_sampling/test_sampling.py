"""Synthetic inputs only. No network, bundled decks or simulator required."""

import base64
import unittest
from collections import Counter
from fractions import Fraction

from exp.meta_sampling.__main__ import unique
from exp.meta_sampling.decks import Deck, checked_pool, decode, encode, requests
from exp.meta_sampling.sampling import balanced_opponent, plan, quotas, score, shares


def fixture():
    pool = {}
    for i, label in enumerate("abcdefgh"):
        main = tuple((1000 + i * 10 + j, 1) for j in range(5))
        pool[label] = encode(Deck(2, 100 + i, main, ()))
    rows = requests(pool)
    for row in rows:
        row.update(ok=True, heroClass="H", cards=[str(c) for c, _ in decode(row["code"]).main])
    target = dict(format="standard", rank="tier", patch="1.2.3", build=99, window="w")
    snapshot = dict(target, source="HSGuru", captured="2020-01-01T01:00:00Z",
                    rows=[dict(id="B", share="0.30"), dict(id="C", share="0.20"),
                          dict(id="F", share="0.10")])
    config = dict(target=target, pool=dict(target, source="fixture", captured=snapshot["captured"]),
                  rules_verified=True, mapping_verified=True, near=1, exclude="1-2,5",
                  mapping=dict(zip(pool, ["A", "B", "C", "local:X", "E", "B", "F", "G"])),
                  splits=dict(train=dict(primary="a", opponents=["b", "c", "d"],
                                         count=30, first=0, stop=500),
                              final=dict(primary="e", opponents=["f", "g"],
                                         count=20, first=500, stop=1000)))
    return pool, rows, snapshot, config


class DeckTests(unittest.TestCase):
    def test_wire_layout_and_optional_block(self):
        # Many-copy main records are (card, count), sides (count, card, owner).
        raw = bytes([0, 1, 2, 1, 8, 1, 9, 1, 10, 1, 11, 3, 1,
                     1, 12, 9, 1, 13, 10, 1, 4, 14, 11])
        deck = Deck(2, 8, ((9, 1), (10, 2), (11, 3)), ((12, 1, 9), (13, 2, 10), (14, 4, 11)))
        self.assertEqual(base64.b64decode(encode(deck)), raw)
        self.assertEqual(decode(encode(deck)), deck)
        self.assertEqual(decode(base64.b64encode(raw[:12]).decode()).sides, ())
        for broken in (raw[:-1], raw + b"\0", raw[:12] + b"\2", raw[:-1] + b"\6"):
            with self.assertRaises(ValueError):
                decode(base64.b64encode(broken).decode())

    def test_exact_normalization_and_ownership(self):
        main = ((201, 1), (203, 1))
        pool = {"a": encode(Deck(2, 1, main, ((401, 1, 201),))),
                "b": encode(Deck(2, 2, main[::-1], ((401, 1, 201),))),
                "c": encode(Deck(2, 1, main, ((401, 1, 203),))),
                "d": encode(Deck(2, 1, main, ((401, 2, 201),))),
                "e": encode(Deck(2, 3, main, ((401, 1, 201),)))}
        rows = requests(pool)
        for row in rows:
            row.update(ok=True, heroClass="Q" if row["arch"] == "e" else "H", cards=["x", "y"])
        keys, families = checked_pool(pool, rows, 0)
        self.assertEqual(keys["a"], keys["b"])
        self.assertEqual(len(set(keys.values())), 4)
        self.assertEqual(len(set(families.values())), 2)

    def test_rejected_import_and_stale_receipt(self):
        pool, rows, *_ = fixture()
        for bad in (rows[:-1], rows[::-1], [dict(rows[0], ok=False, error="missing side"), *rows[1:]],
                    [dict(rows[0], cards=[]), *rows[1:]]):
            with self.assertRaises(ValueError):
                checked_pool(pool, bad, 1)
        for invalid in ("@other", "bad", encode(Deck(1, 8, ((201, 1),), ()))):
            with self.assertRaises(ValueError):
                requests(dict(pool, a=invalid))
        with self.assertRaises(ValueError):
            unique([("x", 1), ("x", 2)])


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.inputs = fixture()
        self.pool, self.rows, self.snapshot, self.config = self.inputs
        self.splits = self.config["splits"]

    def test_determinism_coverage_and_exploration(self):
        p = plan(*self.inputs)
        self.assertEqual(p, plan(*self.inputs))
        self.assertEqual(p["candidate_reasons"], [])
        train, final = p["splits"]["train"], p["splits"]["final"]
        self.assertEqual(train["quotas"], {"B": 16, "C": 12, "local:X": 2})
        self.assertEqual(final["quotas"], {"B": 15, "F": 5})
        self.assertEqual(final["uncovered"], .6)
        self.assertEqual(final["missing"], {"C": .2})
        self.assertEqual(final["unlisted"], .4)
        self.assertTrue(final["strata"]["B"]["seen"])
        self.assertFalse(final["strata"]["F"]["seen"])
        for item in (train, final):
            opt = item["options"]
            self.assertEqual(opt["include_privileged"], 0)
            self.assertEqual(opt["group_k"], 1)
            self.assertEqual(opt["swap_decks"], 0)
            self.assertNotIn("seeds", opt)
            seeds = [r["seed"] for r in item["pairs"]]
            self.assertEqual(seeds, list(map(int, opt["seed_list"].split(","))))
            self.assertTrue({1, 2, 5}.isdisjoint(seeds))
            self.assertEqual(len(set(seeds)), sum(item["quotas"].values()))
            actual = Counter(self.config["mapping"][r["opponent"]] for r in item["pairs"])
            self.assertEqual(actual, item["quotas"])

    def test_protected_and_exhausted(self):
        self.splits["final"].update(first=5_400_000, stop=5_401_400)
        item = plan(*self.inputs)["splits"]["final"]
        self.assertGreaterEqual(item["pairs"][0]["seed"], 5_401_000)
        for first, stop in [(5_400_000, 5_401_000), (400, 800), (6_999_970, 7_000_001)]:
            self.splits["final"].update(first=first, stop=stop)
            with self.assertRaises(ValueError):
                plan(*self.inputs)

    def test_tune_and_reversed_pair(self):
        self.splits["tune"] = dict(primary="h", opponents=["b"], count=5, first=1000, stop=1200)
        with self.assertRaisesRegex(ValueError, "cross-split deck"):
            plan(*self.inputs)
        del self.splits["tune"]
        self.config["mapping"].update(e="B", f="A")
        with self.assertRaisesRegex(ValueError, "cross-split pair"):
            plan(*self.inputs)

    def test_transitive_variants_even_via_unused_deck(self):
        a = self.rows[0]["cards"]
        self.rows[7]["cards"] = a[:4] + ["extra"]
        self.rows[5]["cards"] = a[:3] + ["extra", "other"]
        with self.assertRaisesRegex(ValueError, "cross-split family"):
            plan(*self.inputs)

    def test_aliases_and_conflicts(self):
        self.rows[7]["cards"] = self.rows[1]["cards"]
        with self.assertRaisesRegex(ValueError, "conflicting"):
            plan(*self.inputs)
        self.config["mapping"]["h"] = "B"
        self.splits["train"]["opponents"].append("h")
        item = plan(*self.inputs)["splits"]["train"]
        self.assertEqual(item["strata"]["B"]["labels"], ["b"])

    def test_candidates_never_emit_seeds(self):
        for changed in [dict(patch="1.2"), dict(build=None), dict(window=None),
                        dict(captured=None), dict(patch="1.2.4")]:
            p = plan(self.pool, self.rows, dict(self.snapshot, **changed), self.config)
            self.assertTrue(p["candidate_reasons"])
            for item in p["splits"].values():
                self.assertNotIn("options", item)
                self.assertNotIn("pairs", item)
        self.config["mapping_verified"] = False
        self.assertTrue(plan(*self.inputs)["candidate_reasons"])

    def test_wrong_scope_bad_shares(self):
        for changed in [dict(source="other"), dict(rank="other"), dict(format="wild"),
                        dict(rows=self.snapshot["rows"] * 2), dict(rows=[dict(id="X", share=2)]),
                        dict(rows=[dict(id="X", share=.2, rank="other")])]:
            with self.assertRaises(ValueError):
                plan(self.pool, self.rows, dict(self.snapshot, **changed), self.config)
        with self.assertRaises(ValueError):
            shares(dict(self.snapshot, rows=[dict(id="X", share=".6"), dict(id="Y", share=".5")]))

    def test_no_coverage(self):
        self.config["mapping"].update(f="x", g="y")
        with self.assertRaises(ValueError):
            plan(*self.inputs)
        self.config["mapping"].update(f="local:x", g="local:y")
        p = plan(*self.inputs)
        self.assertEqual(p["splits"]["final"]["uncovered"], 1)
        self.assertNotIn("options", p["splits"]["train"])

    def test_quota_ties_and_minimum(self):
        self.assertEqual(quotas({"b": 1, "a": 1}, 3, 0), {"a": 2, "b": 1})
        self.assertEqual(quotas({"a": 1, "b": 0}, 2, Fraction(1, 5)), {"a": 1, "b": 1})
        with self.assertRaises(ValueError):
            quotas({"a": 1, "b": 0}, 1, .2)

    def test_rotation(self):
        seeds = [0, 1, 2, 7, 11, 53, 68, 120, 200]
        self.assertEqual([balanced_opponent(s, 7, 2) for s in seeds], [6, 0, 1, 0, 5, 4, 3, 6, 3])
        for size in (2, 5, 7, 11, 13, 21):
            for i in range(20):
                block = range(i * (size - 1), (i + 1) * (size - 1))
                self.assertEqual(sorted(balanced_opponent(s, size, 0) for s in block),
                                 list(range(1, size)))

    def test_only_complete_two_seat_groups_count(self):
        item = plan(*self.inputs)["splits"]["final"]
        games = [dict(Seed=r["seed"], Seat=seat, Winner=seat if r["opponent"] == "f" else 0,
                      GroupId=0, Primary="e", Opponent=r["opponent"])
                 for r in item["pairs"] for seat in (1, 2)]
        result = score(item, games)
        self.assertEqual(result["equal"], .75)
        self.assertAlmostEqual(result["conditional"], .875)
        self.assertEqual(score(item, games[:1])["covered"], 0)
        self.assertIsNone(score(item, [])["conditional"])
        self.assertEqual(len(score(item, games[:-1])["missing_seats"]), 1)
        for bad in (games * 2, [dict(games[0], Winner=3)], [dict(games[0], Opponent="other")]):
            with self.assertRaises(ValueError):
                score(item, bad)


if __name__ == "__main__":
    unittest.main()
