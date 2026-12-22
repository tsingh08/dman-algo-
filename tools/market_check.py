"""One-shot market check -> Telegram.

Built 2026-12-22 for "recheck NVDA after 9:45": the operator's PC is off in
market hours, so a later look has to run in the cloud. A cloud routine
dispatches .github/workflows/dman_market_check.yml at the time asked; this
script reads Alpaca (read-only) and sends one plain-text message:

  * each symbol: last vs prior close and vs today's open, today's range
  * the account's option spreads at live quote mids vs what was paid
    (Alpaca's own marks on thin legs are often far off -- see the EOD note)

Read-only: no orders, no state files. Exit 0 even when a quote is missing.
Usage: python tools/market_check.py [SYM,SYM,...] [--dry]
"""
import os
import sys
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

ET = ZoneInfo("America/New_York")
DATA = "https://data.alpaca.markets"
TRADE = "https://api.alpaca.markets/v2"
DEFAULT = "NVDA,AMD,SMH,AVGO,TSM,MU,QQQ,SPY"


def _h():
    return {"APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"],
            "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"]}


def stock_lines(symbols):
    r = requests.get(f"{DATA}/v2/stocks/snapshots", headers=_h(),
                     params={"symbols": ",".join(symbols), "feed": "sip"}, timeout=20)
    snaps = r.json() if r.ok else {}
    out = []
    today = datetime.now(ET).date().isoformat()
    for s in symbols:
        v = snaps.get(s) or {}
        try:
            day = v["dailyBar"]
            last = float(v["latestTrade"]["p"])
            if str(day.get("t", ""))[:10] != today:
                # Before today's first regular-session bar, dailyBar is the LAST
                # session: compare to its close and skip open/range.
                out.append(f"{s:<5} {last:>9.2f}  {(last / float(day['c']) - 1) * 100:+5.1f}%"
                           f" vs last close (pre-open)")
                continue
            prev = float(v["prevDailyBar"]["c"])
            out.append(f"{s:<5} {last:>9.2f}  {(last / prev - 1) * 100:+5.1f}% vs close"
                       f"  {(last / float(day['o']) - 1) * 100:+5.1f}% vs open"
                       f"  range {float(day['l']):.2f}-{float(day['h']):.2f}")
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            out.append(f"{s:<5} no quote")
    return out


def _is_option(sym):
    return len(sym) >= 15 and sym[-9] in "CP" and sym[-8:].isdigit()


def spread_lines():
    pos = requests.get(f"{TRADE}/positions", headers=_h(), timeout=20).json()
    legs = [p for p in pos if _is_option(str(p.get("symbol", "")))]
    if not legs:
        return []
    r = requests.get(f"{DATA}/v1beta1/options/snapshots", headers=_h(),
                     params={"symbols": ",".join(p["symbol"] for p in legs), "feed": "opra"},
                     timeout=20)
    snaps = (r.json() or {}).get("snapshots", {}) if r.ok else {}
    groups = defaultdict(list)
    for p in legs:
        groups[p["symbol"][:-15]].append(p)       # root + expiry
    out = []
    for key, ps in sorted(groups.items()):
        paid = mid = 0.0
        ok = True
        for p in ps:
            q = (snaps.get(p["symbol"]) or {}).get("latestQuote") or {}
            bid, ask = float(q.get("bp") or 0), float(q.get("ap") or 0)
            if bid <= 0 or ask <= 0:
                ok = False
            qty = float(p["qty"])
            paid += qty * float(p["avg_entry_price"]) * 100
            mid += qty * (bid + ask) / 2 * 100
        name = ps[0]["symbol"][:-15]
        strikes = "/".join(str(int(p["symbol"][-8:]) / 1000).rstrip("0").rstrip(".")
                           for p in sorted(ps, key=lambda p: p["symbol"]))
        if ok:
            out.append(f"{name} {strikes}: paid ${paid:,.0f} -> mid ${mid:,.0f} ({mid - paid:+,.0f})")
        else:
            out.append(f"{name} {strikes}: paid ${paid:,.0f} -> no two-sided quote yet")
    return out


def main(argv):
    dry = "--dry" in argv
    args = [a for a in argv if not a.startswith("--")]
    symbols = [s.strip().upper() for s in (args[0] if args else DEFAULT).split(",") if s.strip()]
    now = datetime.now(ET)
    lines = [f"Market check {now:%a %b %d %H:%M} ET", ""] + stock_lines(symbols)
    try:
        sp = spread_lines()
    except Exception as exc:          # positions are a bonus, never block the prices
        sp = [f"(spreads unavailable: {str(exc)[:60]})"]
    if sp:
        lines += ["", "Your option spreads at quote mids:"] + sp
    text = "\n".join(lines)
    print(text)
    if dry:
        return 0
    tok, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if tok and chat:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": text[:4000]}, timeout=20)
        print("telegram", r.status_code)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
