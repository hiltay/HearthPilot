"""Small rejection tests. The end-to-end training test is verify.py."""

import unittest

import torch

from inputs import check_game, check_search
from rollouts import FORBID, SEEDS, check_seed, check_summary, seed_ranges
from verify import exact


class InputChecks(unittest.TestCase):
    def test_development_seeds(self):
        self.assertNotEqual(SEEDS["train"], SEEDS["probe"])
        for seed in SEEDS.values():
            check_seed(seed)
        for seed in [-1, True, 7_000_000, *(lo for lo, _ in seed_ranges(FORBID))]:
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                check_seed(seed)

    def test_self_play_summary(self):
        search = dict(SearchMode="gumbel", RolloutK=4, GumbelM=4, LethalK=4, DeterministicSearch=True)
        summary = dict(games=2, errors=0, steps=2, record=True, opp_cfg=search)
        games = [{"Steps": [{}]}, {"Steps": [{}]}]
        check_summary(summary, games)
        check_summary(dict(summary, learner_cfg=search, v5_hits=0), games)
        for changes in (dict(record=False), dict(errors=1), dict(games=1), dict(steps=3),
                        dict(v5_hits=1), dict(learner_cfg={}), dict(opp_cfg=dict(search, RolloutK=2))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_summary(summary | changes, games)

    def test_full_configuration_receipt(self):
        search = dict(SearchMode="gumbel", RolloutK=4, GumbelM=4, LethalK=4, DeterministicSearch=True)
        summary = dict(games=2, errors=0, steps=2, record=True, opp_cfg=search,
                       learner_cfg=search, include_privileged=False, group_k=1)
        games = [{"Steps": [{}]}, {"Steps": [{}]}]
        check_summary(summary, games)
        for field in ("include_privileged", "group_k", "learner_cfg"):
            partial = summary.copy()
            del partial[field]
            with self.subTest(missing=field), self.assertRaises(ValueError):
                check_summary(partial, games)
        for changes in (dict(group_k=2), dict(group_k=True), dict(include_privileged=True),
                        dict(learner_cfg=dict(search, GumbelM=2))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_summary(summary | changes, games)

    def test_search_alignment(self):
        action = dict(SourceTokenIdx=1, TargetTokenIdx=-1)
        step = dict(Actions=[action, action], State=dict(Tokens=[{}]), ChosenIdx=0,
                    SearchQ=[1., 0.], SearchVisits=[1, 2])
        self.assertTrue(check_search(step))
        direct = {k: v for k, v in step.items() if k not in ("SearchQ", "SearchVisits")}
        direct.update(OldLogProb=0, OldValueProb=.9)
        self.assertFalse(check_search(direct))
        for invalid in (dict(SearchQ=[1., 0.]), dict(SearchVisits=[1, 2]), dict(RootValueLogit=.2)):
            with self.assertRaises(ValueError):
                check_search(direct | invalid)
        self.assertFalse(check_search(dict(step, SearchVisits=[0, 2])))
        for changes in (dict(ChosenIdx=2), dict(ChosenIdx=-1), dict(SearchQ=[1., float("nan")]),
                        dict(SearchQ=[0.]), dict(SearchVisits=None), dict(SearchVisits=[1]),
                        dict(SearchVisits=[1, -1]), dict(SearchVisits=[1, True]),
                        dict(Actions=[action, dict(action, TargetTokenIdx=2)])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_search(step | changes)

    def test_private_or_future_information(self):
        for field in ("OppHandIds", "OppDeckCounts"):
            with self.assertRaisesRegex(ValueError, "Privileged"):
                check_game(dict(Steps=[{field: []}]), {}, None)
        with self.assertRaisesRegex(ValueError, "EventCursor"):
            check_game(dict(Steps=[dict(Seat=1, EventCursor=1)], EventsSeat1=[]), {}, None)


class EqualityChecks(unittest.TestCase):
    def test_detects_single_value_drift_and_invalid_tensors(self):
        moment = torch.ones(2)
        expected = {"state": {0: {"exp_avg": moment}}}
        exact(expected, {"state": {0: {"exp_avg": moment.clone()}}})
        for value in (moment.double(), moment + torch.finfo(moment.dtype).eps, moment[:1]):
            with self.assertRaisesRegex(ValueError, "exp_avg"):
                exact(expected, {"state": {0: {"exp_avg": value}}})
        with self.assertRaises(ValueError):
            exact(expected, {"state": {}})
        with self.assertRaises(ValueError):
            exact(torch.tensor(float("inf")), torch.tensor(float("inf")))


if __name__ == "__main__":
    unittest.main()
