"""Weekly research desk: a rule is tuned on old data, frozen, then judged once
on data it never saw, then paper-traded forward before anyone risks money.

Run by .github/workflows/dman_research.yml every Saturday. The Claude session
in that workflow writes ONE rule a week into research/rules/<id>.py; this file
is the only thing that grades it, and grades it the same way every week:

  train     2022-01 .. 2024-12   the agent tunes here and sees only this
  holdout   2025-01 .. register  judged ONCE, the day the rule is frozen
  forward   after register       paper trades as the market prints them;
                                 judged ONCE at FORWARD_MIN_TRADES trades

A rule that passes both is a CANDIDATE. Nothing here places an order or knows
a broker key: a candidate reaches real money only when the operator says so.

Engine and verdict are tools/pit_harness.py's (every US listing incl.
delisted, split-adjusted SIP daily bars, entry at t+1's open, exit at
t+hold's close, every trade measured against SPY over the same days). On top
of it every entry must be executable: close >= $5 and >= $10M/day traded over
the PRIOR 20 sessions -- the small-cap junk this repo already measured at
-5%/week is never admitted.

Integrity, by construction rather than instruction:
  * a rule runs in a child process (`_entries`), so it cannot patch the
    verdict it is judged by; in train mode the child is handed frames that END
    before the holdout, so the holdout is not visible to tune on
  * a lookahead check recomputes the rule on frames cut short and requires
    the same entries; a rule that reads the future cannot register
  * registering stores the module's sha256; a changed module is TAMPERED
  * holdout and forward verdicts are written once and never recomputed

Non-price data (added 2026-12-22, tools/research_data.py): a rule declared
rule(open_, close, dv, x) also gets x = {name: date x symbol frame} --
short_ratio (FINRA), ins_* (SEC Form 4, by filing date), opt_* (options flow,
logged from 2026-12-22). x is cut exactly like the bars (train mode, lookahead
cuts). A rule that sets FORWARD_ONLY = True skips the holdout -- allowed only
when it has no entries before registration -- and needs
FORWARD_ONLY_MIN_TRADES forward trades instead.

Usage:
  python tools/research_desk.py fetch                # bars -> research_bars.pkl
  python tools/research_desk.py train <id>            # train-window stats only
  python tools/research_desk.py register <id> "<title>" "<hypothesis>"
  python tools/research_desk.py gate <base_registry.json>
  python tools/research_desk.py judge                 # holdout + forward, writes results
  python tools/research_desk.py status
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import pickle
import re
import subprocess
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import pit_harness as ph  # noqa: E402

RESEARCH = os.path.join(ROOT, "research")
RULES_DIR = os.path.join(RESEARCH, "rules")
REGISTRY = os.path.join(RESEARCH, "registry.json")
RESULTS = os.path.join(RESEARCH, "results.json")
TRAIN_LOG = os.path.join(RESEARCH, "train_log.json")
CACHE = os.environ.get("RESEARCH_BARS_CACHE") or os.path.join(ROOT, "research_bars.pkl")

DATA_START = dt.datetime(2022, 1, 3)
HOLDOUT_START = dt.date(2025, 1, 1)
COST = 0.0015                    # round trip; liquid names only
MIN_PRICE = 5.0
MIN_ADV = 10e6                   # prior-20-session mean dollar volume
MIN_HOLD, MAX_HOLD = 1, 60
MAX_TRAIN_RUNS = 12              # per rule id; more is curve fitting
MAX_REGISTRATIONS_PER_WEEK = 1
FORWARD_MIN_TRADES = 30
FORWARD_MIN_DAYS = 15
FORWARD_MIN_T = 2.0
# A rule whose data has no history before registration (options flow, logged
# from 2026-12-22) cannot be judged on a holdout. It skips straight to forward
# paper trading and must clear a doubled trade count there instead.
FORWARD_ONLY_MIN_TRADES = 60
EXTRA_DIR = os.environ.get("RESEARCH_EXTRA_DIR") or os.path.join(ROOT, "research_extra")
CHILD_TIMEOUT_S = 900
ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")


# --------------------------------------------------------------------------- io
def _load_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
    os.replace(tmp, path)


def _today_et() -> dt.date:
    from zoneinfo import ZoneInfo
    return dt.datetime.now(ZoneInfo("America/New_York")).date()


def _rule_path(rid: str) -> str:
    return os.path.join(RULES_DIR, f"{rid}.py")


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_bars():
    ph.START, ph.CACHE = DATA_START, CACHE
    return ph.load_bars()


def _roll_events(df: pd.DataFrame, index) -> pd.DataFrame:
    """Event counts dated on any calendar day -> the first session on or after
    it (a Saturday filing is known by Monday's close), summed per session."""
    sess = sorted(index)
    pos = pd.Index(sess).searchsorted(list(df.index), side="left")
    keep = pos < len(sess)
    out = df[keep].copy()
    out.index = [sess[p] for p in pos[keep]]
    return out.groupby(level=0).sum(min_count=1)


def load_extra(like: pd.DataFrame) -> dict:
    """Non-price frames (tools/research_data.py) on `like`'s session index,
    columns = the symbols they cover (a subset: align with reindex_like).
    Missing sources are simply absent. NaN means no data, never zero."""
    sys.path.insert(0, HERE)
    import research_data as rdata
    out = {}

    def load(name):
        try:
            with open(os.path.join(EXTRA_DIR, name), "rb") as f:
                return pickle.load(f)
        except (OSError, EOFError, pickle.UnpicklingError):
            return None

    sv = load("shortvol.pkl")
    if sv is not None and len(sv.get("short_ratio", [])):
        out["short_ratio"] = sv["short_ratio"]
    ins = load("insider.pkl")
    for k, v in rdata.insider_frames(ins).items():
        out[k] = _roll_events(v, like.index)
    out.update(rdata.optflow_frames())
    cols = set(like.columns)
    return {k: v.reindex(index=like.index, columns=[c for c in v.columns if c in cols])
             .astype("float32") for k, v in out.items()}


def _cut_extra(x: dict, keep_dates) -> dict:
    keep = set(keep_dates)
    return {k: v.loc[[d in keep for d in v.index]] for k, v in x.items()}


# ------------------------------------------------------------- child process
def _load_rule(path: str):
    import importlib.util
    import inspect
    spec = importlib.util.spec_from_file_location("research_rule", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    hold = int(getattr(mod, "HOLD"))
    fn = getattr(mod, "rule")
    wants_x = len(inspect.signature(fn).parameters) >= 4
    return fn, hold, wants_x, bool(getattr(mod, "FORWARD_ONLY", False))


def _call(fn, wants_x, o, c, dv, x):
    return fn(o, c, dv, x) if wants_x else fn(o, c, dv)


def _train_frames(frames):
    o, c, dv = frames
    keep = [d < HOLDOUT_START for d in o.index]
    return o[keep], c[keep], dv[keep]


def _cut_dates(index) -> list:
    """Two cut points inside the frames for the lookahead check."""
    n = len(index)
    return [index[int(n * 0.6)], index[max(0, n - 70)]]


def _child_entries(path: str, mode: str, out: str) -> None:
    """Runs IN THE CHILD. Writes entries (+ cut-short recomputes) to `out`."""
    frames = load_bars()
    if mode == "train":
        frames = _train_frames(frames)
    fn, hold, wants_x, fwd_only = _load_rule(path)
    o, c, dv = frames
    x = load_extra(o) if wants_x else {}
    x = _cut_extra(x, o.index)          # train mode: the holdout rows go too
    full = _call(fn, wants_x, o, c, dv, x)
    cuts = []
    for d in _cut_dates(o.index):
        k = [i <= d for i in o.index]
        cuts.append((d, _call(fn, wants_x, o[k], c[k], dv[k], _cut_extra(x, o.index[k]))))
    with open(out, "wb") as f:
        pickle.dump({"hold": hold, "full": full, "cuts": cuts, "forward_only": fwd_only}, f)


def run_rule(path: str, mode: str) -> dict:
    """Run a rule module in a child process with a bare environment."""
    fd, out = tempfile.mkstemp(suffix=".pkl")
    os.close(fd)
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "HOME", "TMP", "TEMP")
           if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    env["RESEARCH_BARS_CACHE"] = CACHE
    env["RESEARCH_EXTRA_DIR"] = EXTRA_DIR
    if os.environ.get("RESEARCH_OPTFLOW_CSV"):
        env["RESEARCH_OPTFLOW_CSV"] = os.environ["RESEARCH_OPTFLOW_CSV"]
    try:
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "_entries", path, mode, out],
                           env=env, cwd=ROOT, capture_output=True, text=True,
                           timeout=CHILD_TIMEOUT_S)
        if r.returncode != 0:
            raise RuntimeError("rule failed:\n" + (r.stderr or r.stdout)[-1500:])
        with open(out, "rb") as f:
            return pickle.load(f)
    finally:
        try:
            os.remove(out)
        except OSError:
            pass


# ------------------------------------------------------------------ checks
def _as_entries(x, like: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(x, pd.DataFrame):
        raise ValueError("rule() must return a pandas DataFrame of booleans")
    return x.reindex(index=like.index, columns=like.columns).fillna(False).astype(bool)


def executable(open_, close, dv) -> pd.DataFrame:
    """Entries the account could actually take: $5+ and $10M+/day (prior bars)."""
    return (close >= MIN_PRICE) & (ph._adv(dv) >= MIN_ADV)


def lookahead_problems(full: pd.DataFrame, cuts: list) -> list[str]:
    """A rule decided at t's close may only read data up to t. Recomputed on
    frames that end at a cut date, its entries up to that date must match."""
    bad = []
    for d, part in cuts:
        if not isinstance(part, pd.DataFrame):
            bad.append(f"cut {d}: rule did not return a DataFrame")
            continue
        ref = full.loc[[x <= d for x in full.index]]
        part = _as_entries(part, ref)
        diff = int((ref != part).to_numpy().sum())
        if diff:
            bad.append(f"cut {d}: {diff} entries change when later data is removed")
    return bad


def forward_verdict(s: dict) -> tuple[bool, str]:
    if not s.get("n"):
        return False, "no trades"
    fails = []
    if s["mean"] <= 0:
        fails.append(f"mean {s['mean']:+.2f}% <= 0")
    if not s["t_clustered"] >= FORWARD_MIN_T:
        fails.append(f"clustered t {s['t_clustered']:.2f} < {FORWARD_MIN_T}")
    if s["half1"] <= 0 or s["half2"] <= 0:
        fails.append(f"halves {s['half1']:+.2f}/{s['half2']:+.2f}")
    return (not fails), ("PASS" if not fails else "FAIL: " + "; ".join(fails))


MIN_YEAR_DAYS = 20   # a stub calendar year (holdout registered in early Jan)
                     # is too short to veto on its own; it still counts in the mean


def holdout_verdict(s: dict) -> tuple[bool, str]:
    """pit_harness.verdict, with calendar years under MIN_YEAR_DAYS entry days
    left out of its every-year test."""
    if not s.get("n"):
        return ph.verdict(s)
    yd = s.get("year_days", {})
    t = dict(s, years={y: v for y, v in s["years"].items() if yd.get(y, 0) >= MIN_YEAR_DAYS})
    return ph.verdict(t)


def _window(entries: pd.DataFrame, lo=None, hi=None) -> pd.DataFrame:
    keep = [((lo is None or d >= lo) and (hi is None or d <= hi)) for d in entries.index]
    return entries.mul(pd.Series(keep, index=entries.index), axis=0).astype(bool)


def score(entries, frames, hold, lo=None, hi=None) -> dict:
    o, c, dv = frames
    e = _window(_as_entries(entries, o) & executable(o, c, dv), lo, hi)
    s = ph.evaluate(e, o, c, hold, cost=COST)
    if s.get("n"):
        days = sorted({d for d in e.index[e.any(axis=1).to_numpy()]})
        yd = {}
        for d in days:
            yd[str(d)[:4]] = yd.get(str(d)[:4], 0) + 1
        s["year_days"] = yd
        for k in ("mean", "median", "half1", "half2", "t_clustered", "beat_spy"):
            s[k] = round(float(s[k]), 3) if isinstance(s[k], float) and math.isfinite(s[k]) else s[k]
    return s


def fmt(s: dict) -> str:
    if not s.get("n"):
        return "n=0"
    return (f"n={s['n']} days={s['days']} mean {s['mean']:+.2f}% vs SPY, median {s['median']:+.2f}%, "
            f"beats SPY {s['beat_spy']:.0%}, t {s['t_clustered']:.2f}, "
            f"halves {s['half1']:+.2f}/{s['half2']:+.2f}, years {s['years']}")


# ---------------------------------------------------------------- commands
def cmd_train(rid: str) -> int:
    if not ID_RE.match(rid):
        print(f"bad id {rid!r}: lowercase letters, digits, underscores, 3-41 chars")
        return 2
    path = _rule_path(rid)
    if not os.path.exists(path):
        print(f"no rule file {path}")
        return 2
    if any(e["id"] == rid for e in _load_json(REGISTRY, [])):
        print(f"{rid} is registered (frozen); register a new id instead")
        return 2
    log = _load_json(TRAIN_LOG, {})
    runs = int(log.get(rid, 0))
    if runs >= MAX_TRAIN_RUNS:
        print(f"{rid}: {runs} train runs used (cap {MAX_TRAIN_RUNS}). Register it or drop it.")
        return 2
    log[rid] = runs + 1
    _save_json(TRAIN_LOG, log)
    out = run_rule(path, "train")
    hold = out["hold"]
    if not MIN_HOLD <= hold <= MAX_HOLD:
        print(f"HOLD={hold} outside {MIN_HOLD}..{MAX_HOLD}")
        return 2
    frames = _train_frames(load_bars())
    full = _as_entries(out["full"], frames[0])
    la = lookahead_problems(full, out["cuts"])
    s = score(full, frames, hold)
    ok, why = ph.verdict(s)
    print(f"TRAIN {rid} (run {runs + 1}/{MAX_TRAIN_RUNS}, hold {hold}, "
          f"{frames[0].index.min()}..{frames[0].index.max()}): {fmt(s)}")
    print(f"train verdict (information only; the holdout decides): {why}")
    if la:
        print("LOOKAHEAD -- cannot register until fixed: " + " | ".join(la))
    return 0


def cmd_register(rid: str, title: str, hypothesis: str) -> int:
    path = _rule_path(rid)
    reg = _load_json(REGISTRY, [])
    if any(e["id"] == rid for e in reg):
        print(f"{rid} already registered")
        return 2
    if not os.path.exists(path):
        print(f"no rule file {path}")
        return 2
    runs = int(_load_json(TRAIN_LOG, {}).get(rid, 0))
    if runs < 1:
        print("train it at least once first")
        return 2
    today = _today_et()
    wk = today.isocalendar()[:2]
    same_week = [e["id"] for e in reg
                 if dt.date.fromisoformat(e["registered"]).isocalendar()[:2] == wk]
    if len(same_week) >= MAX_REGISTRATIONS_PER_WEEK:
        print(f"already registered this week: {same_week}. One idea a week.")
        return 2
    out = run_rule(path, "train")
    frames = _train_frames(load_bars())
    full = _as_entries(out["full"], frames[0])
    la = lookahead_problems(full, out["cuts"])
    if la:
        print("LOOKAHEAD -- not registered: " + " | ".join(la))
        return 2
    if out.get("forward_only"):
        # FORWARD_ONLY skips the holdout, so it is only for data that has no
        # past. A rule that would have traded before today has history and
        # must face the holdout like everything else.
        allf = load_bars()
        past = _as_entries(run_rule(path, "full")["full"], allf[0]) & executable(*allf)
        n_past = int(_window(past, hi=today - dt.timedelta(days=1)).to_numpy().sum())
        if n_past:
            print(f"FORWARD_ONLY refused: {n_past} entries before {today}. This rule has "
                  "history -- drop FORWARD_ONLY and let the holdout judge it.")
            return 2
    s = score(full, frames, out["hold"])
    entry = {"id": rid, "title": title[:120], "hypothesis": hypothesis[:600],
             "hold": out["hold"], "registered": today.isoformat(),
             "sha256": _sha(path), "train_runs": runs, "train": s}
    if out.get("forward_only"):
        entry["forward_only"] = True
    reg.append(entry)
    _save_json(REGISTRY, reg)
    print(f"REGISTERED {rid} on {today} -- frozen. Holdout is judged after this session ends.")
    return 0


def gate(base: list, current: list, today: dt.date | None = None) -> tuple[list, list[str]]:
    """Registry the desk will keep: base entries exactly as they were, plus at
    most MAX_REGISTRATIONS_PER_WEEK well-formed new entries dated today."""
    today = today or _today_et()
    notes, keep = [], [dict(e) for e in base]
    base_ids = {e["id"] for e in base}
    cur = {e.get("id"): e for e in current if isinstance(e, dict)}
    for e in base:
        if cur.get(e["id"]) != e:
            notes.append(f"restored registry entry {e['id']} (edited or removed)")
    added = 0
    for e in current:
        if not isinstance(e, dict) or e.get("id") in base_ids:
            continue
        rid = str(e.get("id", ""))
        path = _rule_path(rid)
        why = None
        if not ID_RE.match(rid):
            why = "bad id"
        elif e.get("registered") != today.isoformat():
            why = f"registered date {e.get('registered')} is not today"
        elif not os.path.exists(path) or e.get("sha256") != _sha(path):
            why = "module missing or hash mismatch"
        elif added >= MAX_REGISTRATIONS_PER_WEEK:
            why = "over the one-a-week cap"
        if why:
            notes.append(f"dropped new entry {rid}: {why}")
            continue
        keep.append(e)
        added += 1
    return keep, notes


def cmd_gate(base_path: str) -> int:
    base = _load_json(base_path, [])
    keep, notes = gate(base, _load_json(REGISTRY, []))
    _save_json(REGISTRY, keep)
    for n in notes:
        print("GATE: " + n)
    print(f"GATE: registry {len(keep)} entries ({len(keep) - len(base)} new)")
    return 0


def judge_entry(e: dict, prev: dict, frames, run=run_rule) -> dict:
    """One registry entry -> its result. Frozen fields are carried forward."""
    rid = e["id"]
    res = dict(prev or {})
    res["title"] = e.get("title", "")
    path = _rule_path(rid)
    if not os.path.exists(path) or _sha(path) != e.get("sha256"):
        res["status"] = "TAMPERED"
        res["note"] = "module changed or missing after registration; result void"
        return res
    if res.get("status", "").startswith("RETIRED") or res.get("status") == "CANDIDATE":
        return res
    reg = dt.date.fromisoformat(e["registered"])
    fwd_only = bool(e.get("forward_only"))
    need_holdout = "holdout" not in res
    out = run(path, "full")
    o = frames[0]
    full = _as_entries(out["full"], o)
    if need_holdout and fwd_only:
        res["holdout"] = {"stats": {"n": 0}, "judged": _today_et().isoformat(),
                          "verdict": f"SKIPPED: forward-only data; forward bar is "
                                     f"{FORWARD_ONLY_MIN_TRADES} trades"}
    elif need_holdout:
        s = score(full, frames, e["hold"], lo=HOLDOUT_START, hi=reg)
        ok, why = holdout_verdict(s)
        res["holdout"] = {"stats": s, "verdict": why, "judged": _today_et().isoformat()}
        if not ok:
            res["status"] = "RETIRED (holdout)"
            return res
    s = score(full, frames, e["hold"], lo=reg + dt.timedelta(days=1))
    res["forward"] = {"stats": s, "as_of": str(o.index.max())}
    need = FORWARD_ONLY_MIN_TRADES if fwd_only else FORWARD_MIN_TRADES
    if s.get("n", 0) >= need and s.get("days", 0) >= FORWARD_MIN_DAYS:
        ok, why = forward_verdict(s)
        res["forward"]["verdict"] = why
        res["forward"]["judged"] = _today_et().isoformat()
        res["status"] = "CANDIDATE" if ok else "RETIRED (forward)"
        res["changed"] = True
    else:
        res["status"] = f"SHADOW ({s.get('n', 0)}/{need} trades)"
    return res


def cmd_judge() -> int:
    reg = _load_json(REGISTRY, [])
    prev = _load_json(RESULTS, {})
    frames = load_bars() if reg else None
    results, lines = {}, []
    for e in reg:
        before = (prev.get(e["id"]) or {}).get("status")
        try:
            r = judge_entry(e, prev.get(e["id"]), frames)
        except Exception as exc:     # one broken rule must not hide the rest
            r = dict(prev.get(e["id"]) or {})
            r["status"] = r.get("status") or "ERROR"
            r["error"] = f"{type(exc).__name__}: {str(exc)[-300:]}"
        r.pop("changed", None)
        results[e["id"]] = r
        flag = "NEW " if r.get("status") != before else ""
        lines.append(f"{flag}{e['id']}: {r.get('status')}")
        if r.get("status") == "CANDIDATE" and before != "CANDIDATE":
            lines.append(f"NEW CANDIDATE {e['id']}: {e.get('title', '')}")
    _save_json(RESULTS, results)
    _save_json(REGISTRY, reg)        # a rule's child process cannot rewrite it
    print("\n".join(lines) if lines else "registry empty")
    return 0


def cmd_status() -> int:
    reg = _load_json(REGISTRY, [])
    res = _load_json(RESULTS, {})
    if not reg:
        print("registry empty")
    for e in reg:
        r = res.get(e["id"], {})
        print(f"{e['id']} [{e['registered']}] {r.get('status', 'NOT JUDGED')}: {e.get('title', '')}")
        for k in ("holdout", "forward"):
            if k in r:
                print(f"   {k}: {fmt(r[k]['stats'])} {r[k].get('verdict', '')}")
    log = _load_json(TRAIN_LOG, {})
    open_ids = [k for k in log if not any(e["id"] == k for e in reg)]
    if open_ids:
        print("trained, not registered: " + ", ".join(f"{k} ({log[k]})" for k in open_ids))
    return 0


def cmd_fetch() -> int:
    if os.path.exists(CACHE):
        os.remove(CACHE)
    o, c, dv = load_bars()
    print(f"bars: {o.shape[1]} symbols, {o.index.min()}..{o.index.max()} ({len(o)} sessions)")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 4 and argv[0] == "_entries":
        _child_entries(argv[1], argv[2], argv[3])
        return 0
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "fetch":
        return cmd_fetch()
    if cmd == "train" and len(rest) == 1:
        return cmd_train(rest[0])
    if cmd == "register" and len(rest) == 3:
        return cmd_register(*rest)
    if cmd == "gate" and len(rest) == 1:
        return cmd_gate(rest[0])
    if cmd == "judge":
        return cmd_judge()
    if cmd == "status":
        return cmd_status()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
