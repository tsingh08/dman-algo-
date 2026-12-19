"""Tests for tools/research_desk.py -- the weekly research desk's grader.

The desk is only worth anything if it cannot be talked into a pass: a rule
that reads the future must not register, the holdout must be invisible while
tuning, a frozen verdict must stay frozen, and the agent cannot rewrite the
registry it is judged from. Synthetic bars, no network.
"""
import datetime as dt
import json
import os
import pickle
import shutil
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
import research_desk as rd  # noqa: E402


def _frames(seed=7):
    """2022-01-03..2026-06-30 business days; WIN climbs, SPY and the rest wander."""
    rng = np.random.default_rng(seed)
    idx = [d.date() for d in pd.bdate_range("2022-01-03", "2026-06-30")]
    syms = ["SPY", "WIN", "LOSE"] + [f"S{i:02d}" for i in range(12)]
    n = len(idx)
    rets = pd.DataFrame(rng.normal(0, 0.01, (n, len(syms))), index=idx, columns=syms)
    rets["WIN"] = 0.004 + rng.normal(0, 0.004, n)
    rets["LOSE"] = -0.004 + rng.normal(0, 0.004, n)
    close = (1 + rets).cumprod() * 50
    open_ = close.shift(1).fillna(close.iloc[0])
    dv = close * 1e6
    return tuple(x.astype("float32") for x in (open_, close, dv))


RULE_WIN = '''
HOLD = 5
def rule(open_, close, dv):
    e = close < 0
    e["WIN"] = True
    return e
'''
RULE_LOSE = RULE_WIN.replace('"WIN"', '"LOSE"')
RULE_PEEK = '''
HOLD = 5
def rule(open_, close, dv):
    return close.shift(-1) > close
'''
RULE_NO_HOLDOUT_PEEK = '''
import datetime as dt
HOLD = 5
def rule(open_, close, dv):
    assert max(close.index) < dt.date(2025, 1, 1), "holdout visible"
    return close < 0
'''


class DeskCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = _frames()
        cls.tmp = tempfile.mkdtemp()
        cls.cache = os.path.join(cls.tmp, "bars.pkl")
        with open(cls.cache, "wb") as f:
            pickle.dump(cls.frames, f)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.dir = tempfile.mkdtemp(dir=self.tmp)
        rules = os.path.join(self.dir, "rules")
        os.makedirs(rules)
        self.patches = [patch.object(rd, "CACHE", self.cache),
                        patch.object(rd, "RULES_DIR", rules),
                        patch.object(rd, "REGISTRY", os.path.join(self.dir, "registry.json")),
                        patch.object(rd, "RESULTS", os.path.join(self.dir, "results.json")),
                        patch.object(rd, "TRAIN_LOG", os.path.join(self.dir, "train_log.json"))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def write_rule(self, rid, src):
        with open(rd._rule_path(rid), "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(src))


class TestLookaheadAndHoldoutIsolation(DeskCase):
    def test_rule_reading_tomorrow_is_caught(self):
        self.write_rule("peek", RULE_PEEK)
        out = rd.run_rule(rd._rule_path("peek"), "train")
        full = rd._as_entries(out["full"], rd._train_frames(self.frames)[0])
        self.assertTrue(rd.lookahead_problems(full, out["cuts"]))

    def test_honest_rule_passes_the_lookahead_check(self):
        self.write_rule("winner", RULE_WIN)
        out = rd.run_rule(rd._rule_path("winner"), "train")
        full = rd._as_entries(out["full"], rd._train_frames(self.frames)[0])
        self.assertEqual(rd.lookahead_problems(full, out["cuts"]), [])

    def test_peeking_rule_cannot_register(self):
        self.write_rule("peek", RULE_PEEK)
        self.assertEqual(rd.cmd_train("peek"), 0)
        self.assertEqual(rd.cmd_register("peek", "t", "h"), 2)
        self.assertEqual(rd._load_json(rd.REGISTRY, []), [])

    def test_train_mode_never_shows_the_holdout(self):
        self.write_rule("blind", RULE_NO_HOLDOUT_PEEK)
        rd.run_rule(rd._rule_path("blind"), "train")          # does not raise
        with self.assertRaises(RuntimeError):
            rd.run_rule(rd._rule_path("blind"), "full")        # holdout IS there


class TestRegistration(DeskCase):
    def test_register_requires_a_train_run_and_freezes_the_hash(self):
        self.write_rule("winner", RULE_WIN)
        self.assertEqual(rd.cmd_register("winner", "t", "h"), 2)
        rd.cmd_train("winner")
        self.assertEqual(rd.cmd_register("winner", "Win", "climbs"), 0)
        e = rd._load_json(rd.REGISTRY, [])[0]
        self.assertEqual(e["sha256"], rd._sha(rd._rule_path("winner")))
        self.assertEqual(e["train_runs"], 1)
        self.assertEqual(rd.cmd_train("winner"), 2)           # frozen

    def test_one_registration_a_week(self):
        for rid in ("winner", "loser"):
            self.write_rule(rid, RULE_WIN if rid == "winner" else RULE_LOSE)
            rd.cmd_train(rid)
        self.assertEqual(rd.cmd_register("winner", "t", "h"), 0)
        self.assertEqual(rd.cmd_register("loser", "t", "h"), 2)

    def test_train_runs_are_capped(self):
        self.write_rule("winner", RULE_WIN)
        rd._save_json(rd.TRAIN_LOG, {"winner": rd.MAX_TRAIN_RUNS})
        self.assertEqual(rd.cmd_train("winner"), 2)


class TestGate(DeskCase):
    def test_existing_entries_are_restored_and_new_ones_vetted(self):
        self.write_rule("newone", RULE_WIN)
        self.write_rule("second", RULE_LOSE)
        today = dt.date(2026, 12, 19)
        base = [{"id": "old", "registered": "2026-12-12", "sha256": "x", "hold": 5}]
        sha = rd._sha(rd._rule_path("newone"))
        cur = [{"id": "old", "registered": "2026-12-12", "sha256": "EDITED", "hold": 5},
               {"id": "newone", "registered": "2026-12-19", "sha256": sha, "hold": 5},
               {"id": "second", "registered": "2026-12-19",
                "sha256": rd._sha(rd._rule_path("second")), "hold": 5},
               {"id": "backdated", "registered": "2025-01-02", "sha256": "y", "hold": 5}]
        keep, notes = rd.gate(base, cur, today)
        self.assertEqual([e["id"] for e in keep], ["old", "newone"])
        self.assertEqual(keep[0]["sha256"], "x")
        self.assertTrue(any("old" in n for n in notes))
        self.assertTrue(any("second" in n and "cap" in n for n in notes))

    def test_deleted_entry_comes_back(self):
        base = [{"id": "old", "registered": "2026-12-12", "sha256": "x", "hold": 5}]
        keep, _ = rd.gate(base, [], dt.date(2026, 12, 19))
        self.assertEqual(keep, base)


def _fake_run(entries_for):
    return lambda path, mode: {"hold": 5, "full": entries_for, "cuts": []}


class TestJudge(DeskCase):
    def entry(self, rid, src, registered="2026-01-02"):
        self.write_rule(rid, src)
        return {"id": rid, "title": rid, "hold": 5, "registered": registered,
                "sha256": rd._sha(rd._rule_path(rid))}

    def picks(self, sym):
        e = self.frames[1] < 0
        e[sym] = True
        return e

    def test_holdout_fail_retires(self):
        e = self.entry("loser", RULE_LOSE)
        r = rd.judge_entry(e, None, self.frames, run=_fake_run(self.picks("LOSE")))
        self.assertEqual(r["status"], "RETIRED (holdout)")
        self.assertNotIn("forward", r)

    def test_holdout_pass_then_forward_judged_once(self):
        e = self.entry("winner", RULE_WIN, registered="2026-01-02")
        r = rd.judge_entry(e, None, self.frames, run=_fake_run(self.picks("WIN")))
        self.assertTrue(r["holdout"]["verdict"].startswith("PASS"), r["holdout"])
        self.assertEqual(r["status"], "CANDIDATE")         # ~120 forward sessions of WIN
        # a later week cannot un-judge it, even if the data turned
        again = rd.judge_entry(e, r, self.frames, run=_fake_run(self.picks("LOSE")))
        self.assertEqual(again["status"], "CANDIDATE")

    def test_too_few_forward_trades_is_shadow(self):
        e = self.entry("winner", RULE_WIN, registered="2026-06-10")
        r = rd.judge_entry(e, None, self.frames, run=_fake_run(self.picks("WIN")))
        self.assertTrue(r["status"].startswith("SHADOW ("), r["status"])

    def test_frozen_holdout_is_not_recomputed(self):
        e = self.entry("winner", RULE_WIN, registered="2026-06-10")
        prev = {"holdout": {"stats": {"n": 1}, "verdict": "PASS", "judged": "2026-06-10"},
                "status": "SHADOW (0/30 trades)"}
        r = rd.judge_entry(e, prev, self.frames, run=_fake_run(self.picks("LOSE")))
        self.assertEqual(r["holdout"], prev["holdout"])

    def test_edited_module_is_tampered(self):
        e = self.entry("winner", RULE_WIN)
        self.write_rule("winner", RULE_WIN + "\n# tweak\n")
        r = rd.judge_entry(e, None, self.frames, run=_fake_run(self.picks("WIN")))
        self.assertEqual(r["status"], "TAMPERED")

    def test_judge_rewrites_results_from_registry(self):
        e = self.entry("loser", RULE_LOSE)
        rd._save_json(rd.REGISTRY, [e])
        rd._save_json(rd.RESULTS, {"loser": {"status": "CANDIDATE-forged"}})
        with patch.object(rd, "load_bars", return_value=self.frames), \
             patch.object(rd, "run_rule", _fake_run(self.picks("LOSE"))):
            rd.cmd_judge()
        # a forged status that is not a frozen one is judged afresh
        self.assertEqual(json.load(open(rd.RESULTS))["loser"]["status"], "RETIRED (holdout)")


class TestHoldoutVerdict(unittest.TestCase):
    BASE = {"n": 300, "days": 260, "mean": 0.5, "median": 0.3, "beat_spy": 0.6,
            "t_clustered": 3.0, "half1": 0.4, "half2": 0.6}

    def test_stub_year_cannot_veto(self):
        s = dict(self.BASE, years={"2025": 0.6, "2026": -1.8}, year_days={"2025": 250, "2026": 3})
        self.assertTrue(rd.holdout_verdict(s)[0])

    def test_full_losing_year_still_fails(self):
        s = dict(self.BASE, years={"2025": 0.6, "2026": -0.2}, year_days={"2025": 250, "2026": 120})
        ok, why = rd.holdout_verdict(s)
        self.assertFalse(ok)
        self.assertIn("2026", why)


class TestExecutableUniverse(unittest.TestCase):
    def test_penny_and_illiquid_names_are_never_entries(self):
        idx = [d.date() for d in pd.bdate_range("2024-01-01", periods=40)]
        close = pd.DataFrame({"OK": 20.0, "PENNY": 2.0, "THIN": 20.0}, index=idx)
        dv = pd.DataFrame({"OK": 50e6, "PENNY": 50e6, "THIN": 1e6}, index=idx)
        m = rd.executable(close, close, dv).iloc[-1]
        self.assertEqual(m.to_dict(), {"OK": True, "PENNY": False, "THIN": False})


if __name__ == "__main__":
    unittest.main()
