#!/usr/bin/env python3
"""Kronos forecast filter for trader-kronos.

Asks Kronos (github.com/shiyu-coder/Kronos, MIT), an open-source foundation
model trained on candlesticks from 45+ exchanges, where the next bars are
likely to go, and turns its answer into one word per ticker: up, down or
neutral. trader-risk can then block any entry the forecast does not agree
with ("kronos_gate": true in trader/config.json).

    python3 kronos_filter.py forecast GLD                      # 5-min bars, next 12 bars, 20 forecast paths
    python3 kronos_filter.py forecast GLD --write              # also save trader/state/kronos.json
    python3 kronos_filter.py forecast GLD --interval 1h --horizon 8
    python3 kronos_filter.py forecast XAUUSD --csv XAUUSD_H1.csv   # bars exported from MetaTrader 5
    python3 kronos_filter.py backtest GLD --points 60          # does the filter help? walk-forward test
    python3 kronos_filter.py show                              # the saved forecasts

How a forecast works:
  1. Bars: Yahoo's chart API (5m/15m: last 60 days, 1h: last 730 days,
     1d: 10 years), or any CSV with date/time, open, high, low, close
     (MetaTrader 5's File > Export format works as is). Only finished bars.
  2. The last --lookback bars (default 400; Kronos-small/base see 512 at most)
     go to Kronos, which draws --samples separate forecast paths of the next
     --horizon bars (default 20 paths of 12 bars, temperature 1.0, top_p 0.9).
  3. up_share = the share of paths whose last close is above today's last
     close. 60 % or more -> "up", 40 % or less -> "down", else "neutral"
     (change with --up / --down). The median path's move is also given in
     ATR(14) units, so a tiny drift is not mistaken for a strong call.
  4. --write saves the result per ticker in trader/state/kronos.json with its
     time. trader-risk reads it: a buy needs "up", a sell that opens a short
     needs "down", and a forecast older than kronos_max_age_minutes (default
     30) counts as missing. Exits are never blocked.

How the backtest works: it walks back through the bars and, at --points
evenly spaced moments, forecasts as if it were that moment (only the bars
before it), then checks what really happened --horizon bars later. It reports
how often an "up" or "down" call was right, against the plain base rate of up
moves in the same stretch. A filter is only worth using if its calls beat
that base rate by a clear margin over many points.

Setup (once, on your own computer; the model does not run in the cloud):
    git clone https://github.com/shiyu-coder/Kronos ~/Kronos
    pip install -r ~/Kronos/requirements.txt          # numpy, pandas, torch...
The first forecast downloads the model from Hugging Face (Kronos-small is
about 100 MB). Point --kronos-dir or the KRONOS_DIR environment variable at
the clone if it is not in ~/Kronos.

A forecast is a model's guess, not a promise. Not financial advice.
"""

import argparse
import datetime
import gzip
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

UA = "Mozilla/5.0 (compatible; day-trader-skill/2.0; trader-kronos)"
PAUSE = 0.5
BACKOFF = 5.0
HOSTS = ("query2", "query1")
INTERVALS = {          # Yahoo range for each bar size, and the bar length in seconds
    "5m": ("60d", 300),
    "15m": ("60d", 900),
    "1h": ("730d", 3600),
    "1d": ("10y", 86400),
}
MODELS = {             # model, tokenizer, max context
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}
UP_SHARE = 0.60
DOWN_SHARE = 0.40
MIN_BARS = 60
STATE = "trader/state/kronos.json"
EPOCH = datetime.datetime(1970, 1, 1)


class KError(Exception):
    pass


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0, tzinfo=None)


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(text):
    try:
        return datetime.datetime.strptime(str(text), "%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- bars

def chart_url(sym, interval, host="query2"):
    rng = INTERVALS[interval][0]
    s = sym.upper()
    if "=" not in s:                 # BRK.B -> BRK-B; futures like GC=F keep their form
        s = s.replace(".", "-")
    return "https://%s.finance.yahoo.com/v8/finance/chart/%s?range=%s&interval=%s" % (
        host, urllib.parse.quote(s), rng, interval)


def _get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def fetch_yahoo(sym, interval):
    """One request; query2 first, one retry after a 429, then query1."""
    last = None
    for n, host in enumerate(HOSTS):
        if n:
            time.sleep(PAUSE)
        for attempt in (0, 1):
            try:
                return _get(chart_url(sym, interval, host))
            except urllib.error.HTTPError as e:
                last = e.code
                if e.code == 429 and attempt == 0:
                    time.sleep(BACKOFF)
                    continue
                if e.code == 429 or e.code >= 500:
                    break
                if e.code == 404:
                    raise KError("Yahoo has no chart for %s (HTTP 404): check the ticker" % sym.upper())
                raise KError("Yahoo answered HTTP %d for %s" % (e.code, sym.upper()))
            except (urllib.error.URLError, OSError) as e:
                raise KError("could not reach Yahoo: %s" % getattr(e, "reason", e))
    raise KError("Yahoo answered HTTP %s for %s. Wait a minute and try again." % (last, sym.upper()))


def parse_yahoo(text, sym, interval, now_utc):
    """Yahoo chart JSON -> finished bars, oldest first: [{t, o, h, l, c, v}] with t in epoch seconds (UTC)."""
    try:
        data = json.loads(text)
        res = data["chart"]["result"][0]
    except (ValueError, KeyError, IndexError, TypeError):
        raise KError("Yahoo returned no usable chart for %s" % sym.upper())
    step = INTERVALS[interval][1]
    meta = res.get("meta") or {}
    as_of = now_utc
    rmt = meta.get("regularMarketTime")
    if isinstance(rmt, (int, float)):
        as_of = min(as_of, EPOCH + datetime.timedelta(seconds=int(rmt)))
    stamps = res.get("timestamp") or []
    q = ((res.get("indicators") or {}).get("quote") or [{}])[0] or {}
    cols = [q.get(k) or [] for k in ("open", "high", "low", "close", "volume")]
    bars = {}
    for i, ts in enumerate(stamps):
        o, h, l, c, v = [col[i] if i < len(col) else None for col in cols]
        if ts is None or None in (o, h, l, c):
            continue
        ts = int(ts)
        if step < 86400:
            if ts % step:
                continue                       # the live tick, off the bar grid
            if EPOCH + datetime.timedelta(seconds=ts + step) > as_of:
                continue                       # not finished yet
        bars[ts] = {"t": ts, "o": float(o), "h": float(h), "l": float(l), "c": float(c), "v": float(v or 0)}
    if step >= 86400 and bars:
        last = max(bars)
        if EPOCH + datetime.timedelta(seconds=last) >= as_of - datetime.timedelta(hours=1):
            bars.pop(last)                     # today's daily bar is still forming
    return [bars[t] for t in sorted(bars)]


def read_offline(path):
    opener = gzip.open if path.endswith(".gz") else open
    try:
        with opener(path, "rt", encoding="utf-8-sig") as fh:
            return fh.read()
    except OSError as e:
        raise KError("could not read %s: %s" % (path, e))


DATE_FORMATS = ("%Y.%m.%d %H:%M:%S", "%Y.%m.%d %H:%M", "%Y.%m.%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
                "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d", "%m/%d/%Y %H:%M", "%m/%d/%Y")


def _parse_when(text):
    text = text.strip()
    for f in DATE_FORMATS:
        try:
            return datetime.datetime.strptime(text, f)
        except ValueError:
            pass
    raise KError("could not read the date %r (try YYYY-MM-DD HH:MM)" % text)


def parse_csv(text):
    """CSV or MT5 export -> bars, oldest first. Needs date (+ optional time), open, high, low, close;
    volume, tick_volume or tickvol is used when present. Times are kept as written (no time zone shift)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise KError("the CSV has no rows")
    head = lines[0]
    delim = "\t" if "\t" in head else (";" if head.count(";") > head.count(",") else ",")
    names = [h.strip().strip("<>").strip().lower() for h in head.split(delim)]

    def col(*opts):
        for o in opts:
            if o in names:
                return names.index(o)
        return None
    di = col("datetime", "timestamp", "timestamps", "date", "time")
    ti = col("time") if di is not None and names[di] == "date" else None
    oi, hi, li, ci = col("open"), col("high"), col("low"), col("close")
    vi = col("volume", "tick_volume", "tickvol", "vol")
    if None in (di, oi, hi, li, ci):
        raise KError("the CSV needs columns for date, open, high, low and close; found %s" % ", ".join(names))
    bars = {}
    for ln in lines[1:]:
        p = [x.strip() for x in ln.split(delim)]
        if len(p) <= max(di, oi, hi, li, ci):
            continue
        when = p[di] + ((" " + p[ti]) if ti is not None and ti < len(p) and ti != di else "")
        try:
            t = int((_parse_when(when) - EPOCH).total_seconds())
            o, h, l, c = float(p[oi]), float(p[hi]), float(p[li]), float(p[ci])
            v = float(p[vi]) if vi is not None and vi < len(p) and p[vi] else 0.0
        except ValueError:
            continue
        bars[t] = {"t": t, "o": o, "h": h, "l": l, "c": c, "v": v}
    if not bars:
        raise KError("no readable rows in the CSV")
    return [bars[t] for t in sorted(bars)]


def bar_step(bars):
    """The most common gap between bars, in seconds."""
    gaps = [b["t"] - a["t"] for a, b in zip(bars, bars[1:]) if b["t"] > a["t"]]
    if not gaps:
        return 300
    return statistics.mode(gaps)


def atr(bars, n=14):
    if len(bars) < n + 1:
        return None
    trs = [max(b["h"] - b["l"], abs(b["h"] - a["c"]), abs(b["l"] - a["c"])) for a, b in zip(bars, bars[1:])]
    a = sum(trs[:n]) / n
    for tr in trs[n:]:
        a = (a * (n - 1) + tr) / n
    return a


# ---------------------------------------------------------------- the verdict (pure)

def verdict_of(up_share, up=UP_SHARE, down=DOWN_SHARE):
    if up_share >= up:
        return "up"
    if up_share <= down:
        return "down"
    return "neutral"


def pct(a, q):
    s = sorted(a)
    return s[min(len(s) - 1, int(q * len(s)))]


def summarize(last_close, finals, atr_val, up=UP_SHARE, down=DOWN_SHARE):
    """finals: the last close of every forecast path."""
    if not finals:
        raise KError("the model returned no forecast paths")
    ups = sum(1 for f in finals if f > last_close)
    share = ups / float(len(finals))
    med = statistics.median(finals)
    move = med - last_close
    return {
        "last_close": round(last_close, 4),
        "paths": len(finals),
        "up_share": round(share, 3),
        "median_close": round(med, 4),
        "p10_close": round(pct(finals, 0.10), 4),
        "p90_close": round(pct(finals, 0.90), 4),
        "median_move": round(move, 4),
        "median_move_pct": round(100.0 * move / last_close, 3) if last_close else None,
        "atr14": round(atr_val, 4) if atr_val else None,
        "median_move_atr": round(move / atr_val, 2) if atr_val else None,
        "verdict": verdict_of(share, up, down),
    }


# ---------------------------------------------------------------- the model

class KronosRunner:
    """Loads Kronos once and draws forecast paths. Needs the Kronos repo, pandas and torch."""

    def __init__(self, kronos_dir=None, model="small", device=None, T=1.0, top_p=0.9):
        if model not in MODELS:
            raise KError("--model is one of %s" % ", ".join(MODELS))
        kdir = os.path.expanduser(kronos_dir or os.environ.get("KRONOS_DIR") or "~/Kronos")
        if not os.path.isdir(os.path.join(kdir, "model")):
            raise KError("no Kronos code in %s. Run: git clone https://github.com/shiyu-coder/Kronos %s "
                         "&& pip install -r %s/requirements.txt (or pass --kronos-dir)" % (kdir, kdir, kdir))
        if kdir not in sys.path:
            sys.path.insert(0, kdir)
        try:
            import pandas as pd                                    # noqa: F401
            from model import Kronos, KronosTokenizer, KronosPredictor
        except ImportError as e:
            raise KError("Kronos needs its Python packages: pip install -r %s/requirements.txt (%s)" % (kdir, e))
        name, tok, ctx = MODELS[model]
        try:
            tokenizer = KronosTokenizer.from_pretrained(tok)
            net = Kronos.from_pretrained(name)
        except Exception as e:                                     # network, disk, Hugging Face
            raise KError("could not load %s from Hugging Face: %s" % (name, e))
        self.pd = pd
        self.model_name = name
        self.max_context = ctx
        self.T, self.top_p = T, top_p
        self.predictor = KronosPredictor(net, tokenizer, device=device, max_context=ctx)

    def final_closes(self, bars, horizon, samples, step):
        """Draws `samples` separate paths in one batch; returns the last close of each."""
        pd = self.pd
        df = pd.DataFrame({"open": [b["o"] for b in bars], "high": [b["h"] for b in bars],
                           "low": [b["l"] for b in bars], "close": [b["c"] for b in bars],
                           "volume": [b["v"] for b in bars]})
        df["amount"] = df["volume"] * df[["open", "high", "low", "close"]].mean(axis=1)
        x_ts = pd.Series(pd.to_datetime([b["t"] for b in bars], unit="s"))
        last = bars[-1]["t"]
        y_ts = pd.Series(pd.to_datetime([last + step * (k + 1) for k in range(horizon)], unit="s"))
        preds = self.predictor.predict_batch(
            df_list=[df] * samples, x_timestamp_list=[x_ts] * samples, y_timestamp_list=[y_ts] * samples,
            pred_len=horizon, T=self.T, top_p=self.top_p, sample_count=1, verbose=False)
        return [float(p["close"].iloc[-1]) for p in preds]


# ---------------------------------------------------------------- forecast and backtest

def forecast(bars, runner, horizon=12, samples=20, lookback=400, up=UP_SHARE, down=DOWN_SHARE):
    if len(bars) < MIN_BARS:
        raise KError("only %d bars; Kronos needs at least %d" % (len(bars), MIN_BARS))
    lookback = min(lookback, getattr(runner, "max_context", lookback), len(bars))
    hist = bars[-lookback:]
    step = bar_step(bars)
    finals = runner.final_closes(hist, horizon, samples, step)
    out = summarize(hist[-1]["c"], finals, atr(hist), up, down)
    out.update({"bars_used": len(hist), "horizon_bars": horizon, "bar_seconds": step,
                "last_bar": iso(EPOCH + datetime.timedelta(seconds=hist[-1]["t"]))})
    return out


def backtest(bars, runner, horizon=12, samples=20, lookback=400, points=60, up=UP_SHARE, down=DOWN_SHARE,
             progress=None):
    """Walk-forward: at each test moment, only the bars before it are used."""
    lookback = min(lookback, getattr(runner, "max_context", lookback))
    first = max(lookback, MIN_BARS) - 1
    last = len(bars) - 1 - horizon
    if last < first:
        raise KError("not enough bars for a backtest: %d bars, need lookback %d + horizon %d"
                     % (len(bars), lookback, horizon))
    span = last - first
    n = max(1, min(points, span + 1))
    moments = sorted({first + int(round(span * k / float(max(n - 1, 1)))) for k in range(n)})
    step = bar_step(bars)
    rows = []
    for k, e in enumerate(moments, 1):
        hist = bars[e - lookback + 1:e + 1] if e - lookback + 1 >= 0 else bars[:e + 1]
        finals = runner.final_closes(hist, horizon, samples, step)
        s = summarize(hist[-1]["c"], finals, atr(hist), up, down)
        later = bars[e + horizon]["c"]
        went = "up" if later > hist[-1]["c"] else "down"
        rows.append({"t": iso(EPOCH + datetime.timedelta(seconds=bars[e]["t"])), "close": hist[-1]["c"],
                     "later": later, "went": went, "verdict": s["verdict"], "up_share": s["up_share"],
                     "right": None if s["verdict"] == "neutral" else s["verdict"] == went})
        if progress:
            progress(k, len(moments))
    return score(rows, horizon, step)


def score(rows, horizon, step):
    calls = [r for r in rows if r["right"] is not None]
    right = sum(1 for r in calls if r["right"])
    base_up = sum(1 for r in rows if r["went"] == "up") / float(len(rows)) if rows else 0.0
    ups = [r for r in calls if r["verdict"] == "up"]
    downs = [r for r in calls if r["verdict"] == "down"]
    up_right = sum(1 for r in ups if r["right"])
    down_right = sum(1 for r in downs if r["right"])
    hit = right / float(len(calls)) if calls else None
    # what blind guessing gets on the same calls: P(up) for up calls, P(down) for down calls
    blind = ((len(ups) * base_up + len(downs) * (1 - base_up)) / float(len(calls))) if calls else None
    edge = (hit - blind) if calls else None
    if not calls:
        words = "No calls: every forecast was neutral. The filter would block every trade in this stretch."
    elif len(calls) < 30:
        words = "Too few calls (%d) to judge. Test more points or a longer stretch." % len(calls)
    elif edge >= 0.05:
        words = "The calls beat blind guessing by %.0f points. Worth paper-trading with the gate on." % (edge * 100)
    elif edge > -0.05:
        words = "About the same as blind guessing (%+.0f points). The filter adds little here." % (edge * 100)
    else:
        words = "Worse than blind guessing (%+.0f points). Do not use the filter on this market." % (edge * 100)
    return {"points": len(rows), "calls": len(calls), "neutral": len(rows) - len(calls),
            "hit_rate": round(hit, 3) if hit is not None else None,
            "up_calls": len(ups), "up_right": up_right, "down_calls": len(downs), "down_right": down_right,
            "base_rate_up": round(base_up, 3), "blind_hit_rate": round(blind, 3) if blind is not None else None,
            "edge_points": round(edge * 100, 1) if edge is not None else None,
            "horizon_bars": horizon, "bar_seconds": step, "verdict": words, "rows": rows}


# ---------------------------------------------------------------- state

def load_state(path):
    if not os.path.exists(path):
        return {"forecasts": {}}
    try:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return {"forecasts": {}}
    if not isinstance(doc, dict) or not isinstance(doc.get("forecasts"), dict):
        return {"forecasts": {}}
    return doc


def save_forecast(path, sym, rec):
    doc = load_state(path)
    doc["forecasts"][sym.upper()] = rec
    doc["updated"] = rec.get("as_of")
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)


def gate(rec, side, now_utc, max_age_minutes=30):
    """trader-risk's question: may this entry go ahead? -> (ok, reason)."""
    if not rec:
        return False, "no Kronos forecast"
    t = parse_iso(rec.get("as_of"))
    if t is None:
        return False, "the Kronos forecast has no time"
    age = (now_utc - t).total_seconds() / 60.0
    if age > max_age_minutes:
        return False, "the Kronos forecast is %d minutes old (limit %d)" % (int(age), max_age_minutes)
    need = "up" if side == "buy" else "down"
    v = rec.get("verdict")
    if v != need:
        return False, "Kronos says %s (%.0f%% of paths up), a %s needs %s" % (
            v, 100.0 * float(rec.get("up_share") or 0), side, need)
    return True, "Kronos agrees: %s, %.0f%% of paths up" % (v, 100.0 * float(rec.get("up_share") or 0))


# ---------------------------------------------------------------- report

def money4(x):
    return ("%.2f" % x) if abs(x) >= 1 else ("%.4f" % x)


def report_forecast(sym, r):
    mins = r["bar_seconds"] // 60
    span = ("%d minutes" % (mins * r["horizon_bars"])) if mins < 60 else ("%.0f hours" % (mins * r["horizon_bars"] / 60.0))
    lines = [
        "%s: Kronos says %s" % (sym.upper(), r["verdict"].upper()),
        "  %d of %d forecast paths end above the last close %s (%.0f%%) after %d bars (%s)"
        % (round(r["up_share"] * r["paths"]), r["paths"], money4(r["last_close"]), 100 * r["up_share"],
           r["horizon_bars"], span),
        "  median close %s (%+.3f%%), 10th to 90th percentile %s to %s"
        % (money4(r["median_close"]), r["median_move_pct"] or 0, money4(r["p10_close"]), money4(r["p90_close"])),
    ]
    if r.get("median_move_atr") is not None:
        lines.append("  median move %+.2f ATR(14)%s" % (r["median_move_atr"],
                                                       ": small, treat as weak" if abs(r["median_move_atr"]) < 0.5 else ""))
    lines.append("  model %s, %d bars of history, last bar %s UTC" % (r.get("model", "?"), r["bars_used"], r["last_bar"]))
    lines.append("A forecast is a model's guess, not a promise. Not financial advice.")
    return "\n".join(lines)


def report_backtest(sym, s):
    lines = ["%s: Kronos walk-forward test, %d points, %d bars ahead" % (sym.upper(), s["points"], s["horizon_bars"]),
             "  calls %d (up %d, down %d), neutral %d" % (s["calls"], s["up_calls"], s["down_calls"], s["neutral"])]
    if s["calls"]:
        lines.append("  right %.0f%% of calls (up %d/%d, down %d/%d)"
                     % (100 * s["hit_rate"], s["up_right"], s["up_calls"], s["down_right"], s["down_calls"]))
        lines.append("  blind guessing on the same calls: %.0f%% (price went up %.0f%% of the time)"
                     % (100 * s["blind_hit_rate"], 100 * s["base_rate_up"]))
    lines.append("  " + s["verdict"])
    lines.append("Past calls do not promise future ones. Not financial advice.")
    return "\n".join(lines)


# ---------------------------------------------------------------- cli

def get_bars(a, now_utc):
    if a.csv:
        return parse_csv(read_offline(a.csv)), "csv:" + os.path.basename(a.csv)
    if a.offline:
        return parse_yahoo(read_offline(a.offline), a.symbol, a.interval, now_utc), "offline"
    return parse_yahoo(fetch_yahoo(a.symbol, a.interval), a.symbol, a.interval, now_utc), "yahoo"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Kronos forecast filter (trader-kronos).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("symbol")
        p.add_argument("--interval", default="5m", choices=sorted(INTERVALS))
        p.add_argument("--csv", help="read bars from a CSV (MetaTrader 5 export works) instead of Yahoo")
        p.add_argument("--offline", help="a saved Yahoo chart JSON (.json or .json.gz)")
        p.add_argument("--horizon", type=int, default=12, help="bars ahead (default 12)")
        p.add_argument("--samples", type=int, default=20, help="forecast paths (default 20)")
        p.add_argument("--lookback", type=int, default=400, help="bars of history (default 400)")
        p.add_argument("--model", default="small", choices=sorted(MODELS))
        p.add_argument("--kronos-dir", help="the Kronos clone (default $KRONOS_DIR or ~/Kronos)")
        p.add_argument("--device", help="cpu, cuda:0 or mps (default: automatic)")
        p.add_argument("--up", type=float, default=UP_SHARE, help="up_share for an 'up' call (default 0.60)")
        p.add_argument("--down", type=float, default=DOWN_SHARE, help="up_share for a 'down' call (default 0.40)")
        p.add_argument("--json", action="store_true")
    f = sub.add_parser("forecast", help="forecast the next bars and say up, down or neutral")
    common(f)
    f.add_argument("--write", action="store_true", help="save to trader/state/kronos.json")
    f.add_argument("--state", default=STATE)
    b = sub.add_parser("backtest", help="walk-forward test: were past calls right?")
    common(b)
    b.add_argument("--points", type=int, default=60, help="test moments (default 60)")
    s = sub.add_parser("show", help="print the saved forecasts")
    s.add_argument("--state", default=STATE)
    a = ap.parse_args(argv)

    try:
        if a.cmd == "show":
            doc = load_state(a.state)
            if not doc["forecasts"]:
                print("No saved forecasts in %s. Run: kronos_filter.py forecast TICKER --write" % a.state)
                return 0
            now = utc_now()
            for sym, r in sorted(doc["forecasts"].items()):
                t = parse_iso(r.get("as_of"))
                age = ("%d min ago" % ((now - t).total_seconds() // 60)) if t else "time unknown"
                print("%-8s %-7s %3.0f%% of paths up  %s bars ahead on %s bars  (%s)"
                      % (sym, r.get("verdict"), 100 * float(r.get("up_share") or 0), r.get("horizon_bars"),
                         r.get("interval"), age))
            return 0

        for k in ("horizon", "samples", "lookback"):
            if getattr(a, k) < 1:
                raise KError("--%s must be at least 1" % k)
        if not 0 < a.down < a.up < 1:
            raise KError("--down must be below --up, both between 0 and 1")
        now = utc_now()
        bars, source = get_bars(a, now)
        runner = KronosRunner(a.kronos_dir, a.model, a.device)
        if a.cmd == "forecast":
            r = forecast(bars, runner, a.horizon, a.samples, a.lookback, a.up, a.down)
            r.update({"symbol": a.symbol.upper(), "interval": a.interval if not a.csv else "csv",
                      "source": source, "model": runner.model_name, "as_of": iso(now)})
            if a.write:
                save_forecast(a.state, a.symbol, r)
            print(json.dumps(r, indent=2) if a.json else report_forecast(a.symbol, r))
            if a.write and not a.json:
                print("Saved to %s." % a.state)
        else:
            def prog(k, n):
                print("  forecast %d of %d" % (k, n), file=sys.stderr)
            s = backtest(bars, runner, a.horizon, a.samples, a.lookback, a.points, a.up, a.down, prog)
            s.update({"symbol": a.symbol.upper(), "source": source, "model": runner.model_name})
            print(json.dumps(s, indent=2) if a.json else report_backtest(a.symbol, s))
    except KError as e:
        print("kronos_filter.py: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
