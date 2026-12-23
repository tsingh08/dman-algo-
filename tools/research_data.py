"""Non-price data for the research desk (tools/research_desk.py).

Every rule the desk had graded through 2026-12 saw only daily open, close and
dollar volume, and every idea built on those failed (research/README.md). The
operator asked 2026-12-22 for data that might see demand EARLIER than price:
options flow, insider buying, short selling. This file builds it, point in
time, into RESEARCH_EXTRA_DIR (default research_extra/, never committed):

  shortvol.pkl  FINRA Reg SHO daily short-sale volume, 2022-01 -> today.
                {"short_ratio": date x symbol}: ShortVolume / TotalVolume of
                the FINRA-reported (off-exchange) volume. Published by FINRA
                the same evening, so it is known at the day's close.
  insider.pkl   SEC Form 3/4/5 structured data sets (quarterly), Form 4 only,
                keyed by FILING date (when the market could know), not by the
                trade date. {"ins_buyers", "ins_buy_usd", "ins_officer_buyers",
                "ins_sellers", "ins_sell_usd": date x symbol} -- open-market
                purchases (code P) and sales (code S) only; grants, option
                exercises and gifts are left out. The quarterly sets lag up to
                a quarter, so forward rows fill in as SEC publishes them.
                SEC refuses requests without a contact in the User-Agent: set
                SEC_EDGAR_USER_AGENT ("Name contact@example.com"). Without it
                this source is skipped, never guessed.
  optflow       research/data/optflow.csv (committed, appended daily by
                .github/workflows/dman_optflow.yml). One row per underlying
                per session from Alpaca's option chain snapshot after the
                close: call/put volume and premium, OTM volume, open interest,
                ATM and wing implied vol. There is no usable history before
                2026-12-22 (Alpaca option bars start mid-2024 and are sparse;
                the Massive plan has no historical option aggregates), so
                rules that read it are FORWARD_ONLY in the desk.

Usage:
  python tools/research_data.py shortvol      # build/update shortvol.pkl
  python tools/research_data.py insider       # build/update insider.pkl
  python tools/research_data.py optflow       # append today's snapshot row set
  python tools/research_data.py all           # shortvol + insider
"""
from __future__ import annotations

import datetime as dt
import io
import os
import pickle
import sys
import time
import zipfile
from zoneinfo import ZoneInfo

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ET = ZoneInfo("America/New_York")
START = dt.date(2022, 1, 3)
EXTRA_DIR = os.environ.get("RESEARCH_EXTRA_DIR") or os.path.join(ROOT, "research_extra")
OPTFLOW_CSV = (os.environ.get("RESEARCH_OPTFLOW_CSV")
               or os.path.join(ROOT, "research", "data", "optflow.csv"))
OPTFLOW_UNIVERSE = os.path.join(ROOT, "research", "data", "optflow_universe.txt")
FINRA_URL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{:%Y%m%d}.txt"
# SEC moved these from .../form-345-data-sets/ to .../insider-transactions-
# data-sets/: the old path 404'd for every quarter on the first real build
# (2026-12-23, run 51300941853). The new path served 2022q1..2026q1 on the
# next run (51302015395).
SEC_URL = ("https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/"
           "{y}q{q}_form345.zip")
OPTFLOW_COLS = ["date", "symbol", "spot", "call_vol", "put_vol", "call_prem", "put_prem",
                "otm_call_vol", "otm_put_vol", "call_oi", "put_oi", "atm_iv",
                "iv_put95", "iv_call105", "n_contracts"]


def _path(name: str) -> str:
    return os.path.join(EXTRA_DIR, name)


def _load(name: str, default):
    try:
        with open(_path(name), "rb") as f:
            return pickle.load(f)
    except (OSError, EOFError, pickle.UnpicklingError):
        return default


def _save(name: str, obj) -> None:
    os.makedirs(EXTRA_DIR, exist_ok=True)
    tmp = _path(name) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, _path(name))


def _sessions(lo: dt.date, hi: dt.date) -> list:
    return [d.date() for d in pd.bdate_range(lo, hi)]


# ------------------------------------------------------------------ shortvol
def parse_finra(text: str) -> pd.Series:
    """One FINRA daily file -> symbol -> short ratio (alpha symbols only)."""
    df = pd.read_csv(io.StringIO(text), sep="|", dtype={"Symbol": str})
    df = df[pd.to_numeric(df.get("TotalVolume"), errors="coerce") > 0]
    df = df[df["Symbol"].astype(str).str.isalpha()]
    ratio = df["ShortVolume"].astype(float) / df["TotalVolume"].astype(float)
    return pd.Series(ratio.to_numpy(), index=df["Symbol"].to_numpy()).astype("float32")


def cmd_shortvol(today: dt.date | None = None) -> int:
    today = today or dt.datetime.now(ET).date()
    state = _load("shortvol.pkl", {"short_ratio": pd.DataFrame(), "missing": []})
    have = set(state["short_ratio"].index) | set(state.get("missing", []))
    want = [d for d in _sessions(START, today) if d not in have]
    # Today's file exists only after ~18:00 ET; before that a 403/404 is "not yet".
    rows, missing, s = {}, list(state.get("missing", [])), requests.Session()
    for i, d in enumerate(want):
        try:
            r = s.get(FINRA_URL.format(d), timeout=30)
        except requests.RequestException as exc:
            print(f"  {d}: {type(exc).__name__} -- retry next run")
            continue
        if r.status_code == 200 and len(r.content) > 1000:
            rows[d] = parse_finra(r.text)
        elif r.status_code in (403, 404) and d < today:
            missing.append(d)          # holiday or never published
        if i and i % 100 == 0:
            print(f"  shortvol {i}/{len(want)}", flush=True)
    if rows:
        new = pd.DataFrame(rows).T.astype("float32")
        old = state["short_ratio"]
        state["short_ratio"] = (pd.concat([old, new]) if len(old) else new).sort_index()
    state["missing"] = sorted(set(missing))
    _save("shortvol.pkl", state)
    sr = state["short_ratio"]
    print(f"shortvol: {len(sr)} sessions x {sr.shape[1]} symbols "
          f"({sr.index.min() if len(sr) else '-'}..{sr.index.max() if len(sr) else '-'}), "
          f"+{len(rows)} new")
    return 0


# ------------------------------------------------------------------- insider
def _read_tsv(z: zipfile.ZipFile, name: str) -> pd.DataFrame:
    member = next((m for m in z.namelist() if m.upper().endswith(name)), None)
    if member is None:
        return pd.DataFrame()
    with z.open(member) as f:
        df = pd.read_csv(f, sep="\t", dtype=str, quoting=3, on_bad_lines="skip")
    df.columns = [c.strip().upper() for c in df.columns]
    return df


def _filing_date(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    rest = d.isna()
    if rest.any():
        d[rest] = pd.to_datetime(s[rest], errors="coerce")
    return d.dt.date


def insider_rows(sub: pd.DataFrame, trans: pd.DataFrame, owners: pd.DataFrame) -> pd.DataFrame:
    """Three Form 345 tables -> one row per (filing date, symbol) of open-market
    buying and selling. Joint filings list one transaction once per accession
    but several owners; dollars are counted once per accession, people by CIK."""
    if sub.empty or trans.empty:
        return pd.DataFrame()
    sub = sub[sub["DOCUMENT_TYPE"].astype(str).str.strip() == "4"].copy()
    sub["date"] = _filing_date(sub["FILING_DATE"])
    sub["symbol"] = sub["ISSUERTRADINGSYMBOL"].astype(str).str.strip().str.upper()
    sub = sub[sub["symbol"].str.isalpha() & sub["date"].notna()]
    t = trans[trans["TRANS_CODE"].astype(str).str.strip().isin(["P", "S"])].copy()
    t["usd"] = (pd.to_numeric(t["TRANS_SHARES"], errors="coerce")
                * pd.to_numeric(t["TRANS_PRICEPERSHARE"], errors="coerce")).fillna(0.0)
    t["code"] = t["TRANS_CODE"].astype(str).str.strip()
    per = t.groupby(["ACCESSION_NUMBER", "code"])["usd"].sum().reset_index()
    per = per.merge(sub[["ACCESSION_NUMBER", "date", "symbol"]], on="ACCESSION_NUMBER")
    if per.empty:
        return pd.DataFrame()
    own = owners[["ACCESSION_NUMBER", "RPTOWNERCIK"]].copy()
    rel = owners.get("RPTOWNER_RELATIONSHIP", pd.Series("", index=owners.index)).astype(str)
    own["insider"] = rel.str.contains("Officer|Director", case=False, regex=True)
    people = per[["ACCESSION_NUMBER", "code", "date", "symbol"]].merge(own, on="ACCESSION_NUMBER")
    out = {}
    for code, usd_col, n_col in (("P", "ins_buy_usd", "ins_buyers"), ("S", "ins_sell_usd", "ins_sellers")):
        p = per[per["code"] == code]
        out[usd_col] = p.groupby(["date", "symbol"])["usd"].sum()
        q = people[people["code"] == code]
        out[n_col] = q.groupby(["date", "symbol"])["RPTOWNERCIK"].nunique()
        if code == "P":
            out["ins_officer_buyers"] = (q[q["insider"]].groupby(["date", "symbol"])
                                         ["RPTOWNERCIK"].nunique())
    return pd.DataFrame(out).fillna(0.0).reset_index()


def _quarters(today: dt.date) -> list:
    out, y, q = [], START.year, 1
    while (y, q) <= (today.year, (today.month - 1) // 3 + 1):
        out.append((y, q))
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)
    return out


def cmd_insider(today: dt.date | None = None) -> int:
    ua = os.environ.get("SEC_EDGAR_USER_AGENT", "").strip()
    if "@" not in ua:
        print("insider: SKIPPED -- SEC requires a contact in the User-Agent; set "
              "SEC_EDGAR_USER_AGENT (e.g. a GitHub secret) to build it")
        return 0
    today = today or dt.datetime.now(ET).date()
    state = _load("insider.pkl", {"by_quarter": {}})
    byq = state.get("by_quarter", {})
    qs = _quarters(today)
    s = requests.Session()
    s.headers["User-Agent"] = ua
    tried = got = 0
    for y, q in qs:
        key = f"{y}q{q}"
        # Closed quarters are final once fetched; the last two are re-read
        # because SEC publishes a quarter only after it ends and can revise.
        if key in byq and (y, q) not in qs[-2:]:
            continue
        tried += 1
        try:
            r = s.get(SEC_URL.format(y=y, q=q), timeout=120)
        except requests.RequestException as exc:   # one quarter never loses the rest
            print(f"  {key}: {type(exc).__name__} {str(exc)[:80]}")
            continue
        finally:
            time.sleep(0.2)                   # SEC asks for <= 10 requests/s
        if r.status_code != 200:
            # SEC posts a quarter some weeks after it ends: a 404 on the newest
            # ones is normal. Every quarter failing is not (exit 1 below).
            print(f"  {key}: HTTP {r.status_code} (not published yet, or the URL moved)")
            continue
        try:
            z = zipfile.ZipFile(io.BytesIO(r.content))
            byq[key] = insider_rows(_read_tsv(z, "SUBMISSION.TSV"), _read_tsv(z, "NONDERIV_TRANS.TSV"),
                                    _read_tsv(z, "REPORTINGOWNER.TSV"))
        except (zipfile.BadZipFile, KeyError, ValueError) as exc:
            print(f"  {key}: unreadable data set -- {type(exc).__name__} {str(exc)[:80]}")
            continue
        got += 1
        print(f"  {key}: {len(byq[key])} (date, symbol) rows", flush=True)
    _save("insider.pkl", {"by_quarter": byq})
    print(f"insider: {sum(len(v) for v in byq.values())} (date, symbol) rows, "
          f"quarters {sorted(byq)}")
    if tried > 2 and got == 0:
        # Not "nothing new": every closed quarter failed. Exit non-zero so the
        # step shows as failed instead of reading as an empty success.
        print("insider: FAILED -- no quarter could be downloaded")
        return 1
    return 0


INSIDER_COLS = ("ins_buyers", "ins_buy_usd", "ins_officer_buyers", "ins_sellers", "ins_sell_usd")


def insider_frames(state) -> dict:
    """insider.pkl state -> {column: date x symbol}. A quarter's set can carry
    a filing dated in the next quarter's first days: duplicates are summed."""
    parts = [v for v in (state or {}).get("by_quarter", {}).values() if len(v)]
    if not parts:
        return {}
    rows = pd.concat(parts)
    out = {}
    for col in INSIDER_COLS:
        if col not in rows:
            continue
        out[col] = rows.pivot_table(index="date", columns="symbol", values=col,
                                    aggfunc="sum").astype("float32")
    return out


# ------------------------------------------------------------------- optflow
def _alpaca_headers() -> dict:
    return {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"],
            "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}


def summarize_chain(snaps: dict, spot: float, session: dt.date, oi: dict) -> dict:
    """Alpaca chain snapshots for one underlying -> one optflow row."""
    row = {k: 0.0 for k in OPTFLOW_COLS[3:]}
    atm, p95, c105 = [], [], []
    for occ, v in snaps.items():
        try:
            kind = occ[-9]
            strike = int(occ[-8:]) / 1000.0
            exp = dt.datetime.strptime(occ[-15:-9], "%y%m%d").date()
        except (ValueError, IndexError):
            continue
        row["n_contracts"] += 1
        bar = v.get("dailyBar") or {}
        if bar and str(bar.get("t", ""))[:10] == session.isoformat():
            vol = float(bar.get("v") or 0)
            prem = vol * float(bar.get("vw") or bar.get("c") or 0) * 100
            side = "call" if kind == "C" else "put"
            row[f"{side}_vol"] += vol
            row[f"{side}_prem"] += prem
            if (kind == "C" and strike > spot * 1.05) or (kind == "P" and strike < spot * 0.95):
                row[f"otm_{side}_vol"] += vol
        row["call_oi" if kind == "C" else "put_oi"] += float(oi.get(occ, 0) or 0)
        iv = v.get("impliedVolatility")
        dte = (exp - session).days
        if iv and 20 <= dte <= 45:
            m = strike / spot
            if abs(m - 1) <= 0.03:
                atm.append(float(iv))
            if kind == "P" and abs(m - 0.95) <= 0.02:
                p95.append(float(iv))
            if kind == "C" and abs(m - 1.05) <= 0.02:
                c105.append(float(iv))
    med = lambda xs: float(pd.Series(xs).median()) if xs else float("nan")  # noqa: E731
    row["atm_iv"], row["iv_put95"], row["iv_call105"] = med(atm), med(p95), med(c105)
    row.update(date=session.isoformat(), spot=round(spot, 4))
    return row


def _paged(s, url, params, key):
    out, tok = ({} if key == "snapshots" else []), None
    for _ in range(60):
        p = dict(params, **({"page_token": tok} if tok else {}))
        r = s.get(url, params=p, timeout=60)
        r.raise_for_status()
        j = r.json()
        part = j.get(key) or ({} if key == "snapshots" else [])
        out.update(part) if key == "snapshots" else out.extend(part)
        tok = j.get("next_page_token")
        if not tok:
            break
    return out


def cmd_optflow() -> int:
    syms = [x.strip().upper() for x in open(OPTFLOW_UNIVERSE, encoding="utf-8")
            if x.strip() and not x.startswith("#")]
    s = requests.Session()
    s.headers.update(_alpaca_headers())
    st = s.get("https://data.alpaca.markets/v2/stocks/snapshots",
               params={"symbols": ",".join(syms), "feed": "sip"}, timeout=60).json()
    spy_bar = (st.get("SPY") or {}).get("dailyBar") or {}
    session = dt.date.fromisoformat(str(spy_bar.get("t", ""))[:10])
    now = dt.datetime.now(ET)
    if session == now.date() and now.time() < dt.time(16, 15):
        print(f"optflow: {session} session still open -- run after 16:15 ET")
        return 0
    # Contracts that expired at the session's close (0DTE, the busiest ones)
    # leave the snapshot around 04:00 ET the next day: measured 2026-12-22,
    # AAPL 12-21 call volume read 724k at 03:55 and 307k at 04:15. A row set
    # taken that late would be a different, smaller measurement -- skip it.
    if session < now.date() and now.time() >= dt.time(3, 30):
        print(f"optflow: {session} is too old to snapshot now (expired contracts gone) -- skipped")
        return 0
    done = set()
    if os.path.exists(OPTFLOW_CSV):
        prev = pd.read_csv(OPTFLOW_CSV, usecols=["date", "symbol"])
        done = set(prev.loc[prev["date"] == session.isoformat(), "symbol"])
    rows = []
    for u in syms:
        if u in done:
            continue
        try:
            spot = float(((st.get(u) or {}).get("dailyBar") or {}).get("c") or 0)
            if spot <= 0:
                continue
            snaps = _paged(s, f"https://data.alpaca.markets/v1beta1/options/snapshots/{u}",
                           {"feed": "opra", "limit": 1000}, "snapshots")
            cons = _paged(s, "https://api.alpaca.markets/v2/options/contracts",
                          # Without an expiry bound Alpaca returns only contracts
                          # expiring by the coming weekend (240 of AAPL's ~3,500).
                          {"underlying_symbols": u, "status": "active", "limit": 10000,
                           "expiration_date_lte": (session + dt.timedelta(days=1100)).isoformat()},
                          "option_contracts")
            oi = {c["symbol"]: c.get("open_interest") for c in cons}
            if snaps:
                rows.append(dict(summarize_chain(snaps, spot, session, oi), symbol=u))
        except Exception as exc:          # one bad chain never loses the rest
            print(f"  {u}: {type(exc).__name__} {str(exc)[:80]}")
    if rows:
        df = pd.DataFrame(rows)[OPTFLOW_COLS]
        os.makedirs(os.path.dirname(OPTFLOW_CSV), exist_ok=True)
        df.to_csv(OPTFLOW_CSV, mode="a", index=False, header=not os.path.exists(OPTFLOW_CSV),
                  float_format="%.6g")
    print(f"optflow: {session} +{len(rows)} rows ({len(done)} already there, {len(syms)} in universe)")
    return 0


def optflow_frames(path: str | None = None) -> dict:
    path = path or OPTFLOW_CSV
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    if not len(df):
        return {}
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df.drop_duplicates(["date", "symbol"], keep="last")
    return {f"opt_{c}": df.pivot(index="date", columns="symbol", values=c).astype("float32")
            for c in OPTFLOW_COLS[2:]}


def main(argv: list) -> int:
    cmd = argv[0] if argv else ""
    if cmd == "shortvol":
        return cmd_shortvol()
    if cmd == "insider":
        return cmd_insider()
    if cmd == "optflow":
        return cmd_optflow()
    if cmd == "all":
        return max(cmd_shortvol(), cmd_insider())
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
