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


RULE_X = '''
import datetime as dt
HOLD = 5
def rule(open_, close, dv, x):
    sr = x["short_ratio"]
    assert max(sr.index) < dt.date(2025, 1, 1), "holdout visible in x"
    return sr.reindex_like(close) < 0.2
'''
RULE_X_PEEK = '''
HOLD = 5
def rule(open_, close, dv, x):
    return x["short_ratio"].shift(-1).reindex_like(close) < 0.2
'''
RULE_FWD_WITH_HISTORY = RULE_WIN + "\nFORWARD_ONLY = True\n"
RULE_FWD_NO_HISTORY = '''
HOLD = 5
FORWARD_ONLY = True
def rule(open_, close, dv, x):
    return close < 0          # nothing yet: its data starts after the bars end
'''


class DeskCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = _frames()
        cls.tmp = tempfile.mkdtemp()
        cls.cache = os.path.join(cls.tmp, "bars.pkl")
        with open(cls.cache, "wb") as f:
            pickle.dump(cls.frames, f)
        # FINRA-style short ratio: WIN is barely shorted, everything else ~0.5
        cls.extra = os.path.join(cls.tmp, "extra")
        os.makedirs(cls.extra)
        sr = pd.DataFrame(0.5, index=cls.frames[1].index, columns=cls.frames[1].columns)
        sr["WIN"] = 0.1
        with open(os.path.join(cls.extra, "shortvol.pkl"), "wb") as f:
            pickle.dump({"short_ratio": sr.astype("float32"), "missing": []}, f)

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
                        patch.object(rd, "TRAIN_LOG", os.path.join(self.dir, "train_log.json")),
                        patch.object(rd, "EXTRA_DIR", self.extra),
                        patch.dict(os.environ, {"RESEARCH_OPTFLOW_CSV":
                                                os.path.join(self.dir, "no_optflow.csv")})]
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


class TestNonPriceData(DeskCase):
    """2026-12-22: rules may read FINRA short volume, SEC Form 4 and options
    flow through a fourth argument. It must be held to the same isolation as
    the bars, or the new data is a back door to the holdout."""

    def test_x_reaches_the_rule_and_hides_the_holdout(self):
        self.write_rule("lowshort", RULE_X)
        out = rd.run_rule(rd._rule_path("lowshort"), "train")       # assert inside passes
        full = rd._as_entries(out["full"], rd._train_frames(self.frames)[0])
        self.assertTrue(full["WIN"].all())
        self.assertFalse(full["LOSE"].any())
        self.assertEqual(rd.lookahead_problems(full, out["cuts"]), [])

    def test_reading_tomorrows_x_is_caught(self):
        sr = pickle.load(open(os.path.join(self.extra, "shortvol.pkl"), "rb"))
        flip = sr["short_ratio"].copy()
        flip.iloc[::7] = 0.1                       # data that changes day to day
        try:
            with open(os.path.join(self.extra, "shortvol.pkl"), "wb") as f:
                pickle.dump({"short_ratio": flip, "missing": []}, f)
            self.write_rule("peekx", RULE_X_PEEK)
            out = rd.run_rule(rd._rule_path("peekx"), "train")
            full = rd._as_entries(out["full"], rd._train_frames(self.frames)[0])
            self.assertTrue(rd.lookahead_problems(full, out["cuts"]))
        finally:
            with open(os.path.join(self.extra, "shortvol.pkl"), "wb") as f:
                pickle.dump(sr, f)

    def test_forward_only_is_refused_for_a_rule_with_history(self):
        self.write_rule("sneaky", RULE_FWD_WITH_HISTORY)
        rd.cmd_train("sneaky")
        self.assertEqual(rd.cmd_register("sneaky", "t", "h"), 2)
        self.assertEqual(rd._load_json(rd.REGISTRY, []), [])

    def test_forward_only_without_history_registers_and_skips_the_holdout(self):
        self.write_rule("optflow_new", RULE_FWD_NO_HISTORY)
        rd.cmd_train("optflow_new")
        self.assertEqual(rd.cmd_register("optflow_new", "t", "h"), 0)
        e = rd._load_json(rd.REGISTRY, [])[0]
        self.assertTrue(e["forward_only"])
        r = rd.judge_entry(e, None, self.frames, run=_fake_run(self.frames[1] < 0))
        self.assertTrue(r["holdout"]["verdict"].startswith("SKIPPED"))
        self.assertEqual(r["status"], f"SHADOW (0/{rd.FORWARD_ONLY_MIN_TRADES} trades)")

    def test_forward_only_needs_the_doubled_trade_count(self):
        self.write_rule("fwd", RULE_FWD_NO_HISTORY)
        e = {"id": "fwd", "title": "fwd", "hold": 5, "registered": "2026-05-01",
             "forward_only": True, "sha256": rd._sha(rd._rule_path("fwd"))}
        win = self.frames[1] < 0
        win["WIN"] = True                         # ~40 forward sessions: < 60
        r = rd.judge_entry(e, None, self.frames, run=_fake_run(win))
        self.assertEqual(r["status"], f"SHADOW ({r['forward']['stats']['n']}/60 trades)")
        self.assertGreaterEqual(r["forward"]["stats"]["n"], rd.FORWARD_MIN_TRADES)

    def test_weekend_filings_land_on_the_next_session(self):
        idx = [dt.date(2026, 12, 18), dt.date(2026, 12, 21)]          # Fri, Mon
        ev = pd.DataFrame({"AAA": [1.0, 2.0, 3.0]},
                          index=[dt.date(2026, 12, 18), dt.date(2026, 12, 19), dt.date(2026, 12, 21)])
        out = rd._roll_events(ev, idx)
        self.assertEqual(out["AAA"].to_dict(), {dt.date(2026, 12, 18): 1.0, dt.date(2026, 12, 21): 5.0})


def mock_resp(status, content=b""):
    class _R:
        pass
    r = _R()
    r.status_code, r.content = status, content
    return r


class TestResearchData(unittest.TestCase):
    def setUp(self):
        import research_data
        self.d = research_data

    def test_finra_file_parses_to_short_ratios(self):
        txt = ("Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
               "20220103|AAA|40|0|100|B,Q,N\n20220103|BRK.B|5|0|10|B\n"
               "20220103|ZZZ|0|0|0|Q\n")
        s = self.d.parse_finra(txt)
        self.assertEqual(s.to_dict(), {"AAA": np.float32(0.4)})

    def test_insider_rows_count_dollars_once_and_people_by_cik(self):
        sub = pd.DataFrame({"ACCESSION_NUMBER": ["a1", "a2", "a3"],
                            "FILING_DATE": ["15-MAR-2024", "15-MAR-2024", "15-MAR-2024"],
                            "DOCUMENT_TYPE": ["4", "4", "4/A"],
                            "ISSUERTRADINGSYMBOL": ["aaa", "AAA", "AAA"]})
        trans = pd.DataFrame({"ACCESSION_NUMBER": ["a1", "a2", "a2", "a3"],
                              "TRANS_CODE": ["P", "S", "A", "P"],
                              "TRANS_SHARES": ["100", "10", "999", "5"],
                              "TRANS_PRICEPERSHARE": ["10", "20", "1", "1"]})
        owners = pd.DataFrame({"ACCESSION_NUMBER": ["a1", "a1", "a2", "a3"],
                               "RPTOWNERCIK": ["c1", "c2", "c3", "c9"],
                               "RPTOWNER_RELATIONSHIP": ["Director", "TenPercentOwner", "Officer", "Officer"]})
        r = self.d.insider_rows(sub, trans, owners).set_index(["date", "symbol"]).iloc[0]
        self.assertEqual(r["ins_buy_usd"], 1000.0)          # joint filing: once, not twice
        self.assertEqual(r["ins_buyers"], 2)
        self.assertEqual(r["ins_officer_buyers"], 1)        # the director, not the 10% holder
        self.assertEqual(r["ins_sell_usd"], 200.0)          # grant (A) and the 4/A left out
        self.assertEqual(r["ins_sellers"], 1)

    def _insider_build(self, responder, today=dt.date(2022, 12, 1)):
        """Run cmd_insider against a fake SEC; returns (exit code, saved state)."""
        import tempfile
        from unittest import mock
        tmp = tempfile.mkdtemp()
        saved = {}
        sess = mock.MagicMock()
        sess.headers = {}
        sess.get.side_effect = responder
        with mock.patch.dict(os.environ, {"SEC_EDGAR_USER_AGENT": "Test test@example.com"}), \
             mock.patch.object(self.d, "EXTRA_DIR", tmp), \
             mock.patch.object(self.d.requests, "Session", return_value=sess), \
             mock.patch.object(self.d.time, "sleep"), \
             mock.patch.object(self.d, "_save", side_effect=lambda n, s: saved.update(s)), \
             mock.patch("builtins.print"):
            code = self.d.cmd_insider(today)
        return code, saved, [c.args[0] for c in sess.get.call_args_list]

    def test_insider_uses_the_insider_transactions_path(self):
        code, _, urls = self._insider_build(lambda url, timeout: mock_resp(404))
        self.assertTrue(urls and all("/insider-transactions-data-sets/" in u for u in urls), urls)
        self.assertEqual(code, 1)          # every quarter 404 = failed, not an empty success

    def test_insider_one_bad_quarter_never_loses_the_rest(self):
        import io, zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("SUBMISSION.tsv", "ACCESSION_NUMBER\tFILING_DATE\tDOCUMENT_TYPE\tISSUERTRADINGSYMBOL\n"
                                         "a1\t15-MAR-2022\t4\tAAA\n")
            z.writestr("NONDERIV_TRANS.tsv", "ACCESSION_NUMBER\tTRANS_CODE\tTRANS_SHARES\tTRANS_PRICEPERSHARE\n"
                                             "a1\tP\t10\t5\n")
            z.writestr("REPORTINGOWNER.tsv", "ACCESSION_NUMBER\tRPTOWNERCIK\tRPTOWNER_RELATIONSHIP\n"
                                             "a1\tc1\tOfficer\n")
        good = buf.getvalue()

        def responder(url, timeout):
            if "2022q1" in url:
                return mock_resp(200, good)
            if "2022q2" in url:
                raise self.d.requests.ConnectionError("dns")
            if "2022q3" in url:
                return mock_resp(200, b"not a zip")
            return mock_resp(404)
        code, saved, _ = self._insider_build(responder)
        self.assertEqual(code, 0)
        self.assertEqual(sorted(saved["by_quarter"]), ["2022q1"])
        self.assertEqual(saved["by_quarter"]["2022q1"]["ins_buy_usd"].tolist(), [50.0])

    def test_chain_summary_counts_only_this_sessions_volume(self):
        day = dt.date(2026, 12, 21)
        bar = {"t": "2026-12-21T05:00:00Z", "v": 10, "vw": 2.0}
        old = {"t": "2026-12-18T05:00:00Z", "v": 999, "vw": 2.0}
        snaps = {"XYZ270115C00100000": {"dailyBar": bar, "impliedVolatility": 0.30},
                 "XYZ270115P00100000": {"dailyBar": bar, "impliedVolatility": 0.34},
                 "XYZ270115C00110000": {"dailyBar": bar},
                 "XYZ270115P00080000": {"dailyBar": old}}
        r = self.d.summarize_chain(snaps, 100.0, day, {"XYZ270115C00100000": 7})
        self.assertEqual((r["call_vol"], r["put_vol"]), (20.0, 10.0))
        self.assertEqual(r["otm_call_vol"], 10.0)
        self.assertEqual(r["call_prem"], 4000.0)
        self.assertAlmostEqual(r["atm_iv"], 0.32)
        self.assertEqual(r["call_oi"], 7.0)
        self.assertEqual(r["n_contracts"], 4)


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
