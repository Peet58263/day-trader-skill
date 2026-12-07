import datetime
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from _load import load, ROOT, FIX

kf = load("trader-kronos", "kronos_filter")
check = load("trader-risk", "check")

TSLA_CHART = os.path.join(FIX, "trader-timemachine", "TSLA-60d5m.json.gz")
GOLD_CFG = os.path.join(ROOT, "trader-kronos", "gold-etf.config.example.json")
NOW = datetime.datetime(2026, 10, 19, 14, 15)          # 10:15 New York


class FakeRunner:
    """Stands in for Kronos: every path ends at last close + drift, spread evenly around it."""
    max_context = 512
    model_name = "fake"

    def __init__(self, drift=0.0, spread=1.0):
        self.drift, self.spread, self.calls = drift, spread, 0

    def final_closes(self, bars, horizon, samples, step):
        self.calls += 1
        last = bars[-1]["c"]
        mid = (samples - 1) / 2.0
        return [last + self.drift + self.spread * (k - mid) / max(mid, 1) for k in range(samples)]


class Oracle:
    """Peeks at the future so a backtest has a known answer (right on every call)."""
    max_context = 512

    def __init__(self, bars, horizon, lie=False):
        self.by_t = {b["t"]: i for i, b in enumerate(bars)}
        self.bars, self.horizon, self.lie = bars, horizon, lie

    def final_closes(self, hist, horizon, samples, step):
        i = self.by_t[hist[-1]["t"]]
        future = self.bars[i + horizon]["c"]
        if self.lie:
            future = 2 * hist[-1]["c"] - future
        return [future] * samples


def bars_from(closes, step=300, start=1760000000):
    return [{"t": start + k * step, "o": c, "h": c + 0.5, "l": c - 0.5, "c": c, "v": 100.0}
            for k, c in enumerate(closes)]


def zigzag(n):
    out, p = [], 100.0
    for k in range(n):
        p += 1.0 if (k // 7) % 2 == 0 else -1.0
        out.append(p)
    return out


class Bars(unittest.TestCase):
    def test_yahoo_fixture_parses_to_finished_5m_bars(self):
        bars = kf.parse_yahoo(kf.read_offline(TSLA_CHART), "TSLA", "5m", NOW)
        self.assertGreater(len(bars), 2000)
        self.assertEqual(kf.bar_step(bars), 300)
        self.assertTrue(all(b["t"] % 300 == 0 for b in bars))
        self.assertTrue(all(a["t"] < b["t"] for a, b in zip(bars, bars[1:])))
        last_end = kf.EPOCH + datetime.timedelta(seconds=bars[-1]["t"] + 300)
        self.assertLessEqual(last_end, NOW)

    def test_mt5_export_csv(self):
        text = ("<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
                "2026.12.03\t14:00:00\t4100.10\t4108.55\t4098.20\t4105.00\t5120\t0\t25\n"
                "2026.12.03\t15:00:00\t4105.00\t4111.00\t4101.40\t4109.30\t6011\t0\t24\n")
        bars = kf.parse_csv(text)
        self.assertEqual(len(bars), 2)
        self.assertEqual(bars[1]["c"], 4109.30)
        self.assertEqual(bars[0]["v"], 5120.0)
        self.assertEqual(bars[1]["t"] - bars[0]["t"], 3600)

    def test_plain_csv_with_one_datetime_column(self):
        text = "datetime,symbol,open,high,low,close,volume\n" \
               "2025-07-17 16:15:00,OANDA:XAUUSD,3316.83,3319.665,3314.175,3317.735,8102.0\n" \
               "2025-07-17 16:30:00,OANDA:XAUUSD,3317.7,3320.75,3313.73,3315.64,14734.0\n"
        bars = kf.parse_csv(text)
        self.assertEqual([b["c"] for b in bars], [3317.735, 3315.64])
        self.assertEqual(kf.bar_step(bars), 900)

    def test_csv_without_prices_is_refused(self):
        with self.assertRaises(kf.KError):
            kf.parse_csv("date,price\n2026-01-01,5\n")


class Verdict(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(kf.verdict_of(0.60), "up")
        self.assertEqual(kf.verdict_of(0.59), "neutral")
        self.assertEqual(kf.verdict_of(0.40), "down")
        self.assertEqual(kf.verdict_of(0.5, up=0.7, down=0.3), "neutral")

    def test_summary(self):
        s = kf.summarize(100.0, [99, 101, 102, 103, 104], atr_val=2.0)
        self.assertEqual(s["up_share"], 0.8)
        self.assertEqual(s["verdict"], "up")
        self.assertEqual(s["median_close"], 102)
        self.assertEqual(s["median_move_atr"], 1.0)

    def test_forecast_uses_the_last_bars_only(self):
        bars = bars_from([100 + k * 0.1 for k in range(700)])
        r = kf.forecast(bars, FakeRunner(drift=2.0, spread=1.0), horizon=12, samples=20, lookback=400)
        self.assertEqual(r["bars_used"], 400)
        self.assertEqual(r["verdict"], "up")
        self.assertEqual(r["up_share"], 1.0)
        r = kf.forecast(bars, FakeRunner(drift=0.0, spread=1.0), samples=20)
        self.assertEqual(r["verdict"], "neutral")
        r = kf.forecast(bars, FakeRunner(drift=-2.0), samples=20)
        self.assertEqual(r["verdict"], "down")

    def test_too_few_bars(self):
        with self.assertRaises(kf.KError):
            kf.forecast(bars_from([100] * 30), FakeRunner())


class Backtest(unittest.TestCase):
    def test_a_perfect_model_beats_blind_guessing(self):
        bars = bars_from(zigzag(600))
        s = kf.backtest(bars, Oracle(bars, 6), horizon=6, samples=4, lookback=100, points=60)
        self.assertEqual(s["points"], 60)
        self.assertEqual(s["hit_rate"], 1.0)
        self.assertGreater(s["edge_points"], 20)
        self.assertIn("beat blind guessing", s["verdict"])

    def test_a_wrong_model_is_called_out(self):
        bars = bars_from(zigzag(600))
        s = kf.backtest(bars, Oracle(bars, 6, lie=True), horizon=6, samples=4, lookback=100, points=60)
        self.assertLess(s["hit_rate"], 0.3)          # wrong on every move; flat stretches count as down
        self.assertIn("Worse than blind guessing", s["verdict"])

    def test_never_looks_ahead(self):
        bars = bars_from(zigzag(400))
        seen = []

        class Spy(FakeRunner):
            def final_closes(self, hist, horizon, samples, step):
                seen.append(hist[-1]["t"])
                return super().final_closes(hist, horizon, samples, step)
        kf.backtest(bars, Spy(), horizon=10, samples=4, lookback=100, points=20)
        self.assertTrue(all(t <= bars[-1 - 10]["t"] for t in seen))

    def test_all_neutral(self):
        bars = bars_from(zigzag(300))
        s = kf.backtest(bars, FakeRunner(drift=0.0), horizon=5, samples=10, lookback=100, points=10)
        self.assertEqual(s["calls"], 0)
        self.assertIn("No calls", s["verdict"])


class Gate(unittest.TestCase):
    def rec(self, verdict, minutes_ago=5, share=0.7):
        t = NOW - datetime.timedelta(minutes=minutes_ago)
        return {"verdict": verdict, "up_share": share, "as_of": kf.iso(t)}

    def test_gate_rules(self):
        self.assertTrue(kf.gate(self.rec("up"), "buy", NOW)[0])
        self.assertFalse(kf.gate(self.rec("neutral", share=0.5), "buy", NOW)[0])
        self.assertTrue(kf.gate(self.rec("down", share=0.2), "sell", NOW)[0])
        self.assertFalse(kf.gate(self.rec("up", minutes_ago=45), "buy", NOW)[0])
        self.assertFalse(kf.gate(None, "buy", NOW)[0])

    def test_state_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "trader", "state", "kronos.json")
            kf.save_forecast(path, "gld", self.rec("up"))
            kf.save_forecast(path, "IAU", self.rec("down", share=0.3))
            doc = kf.load_state(path)
            self.assertEqual(sorted(doc["forecasts"]), ["GLD", "IAU"])
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(kf.main(["show", "--state", path]), 0)
            self.assertIn("GLD", out.getvalue())

    def test_risk_check_applies_the_gate_to_entries_only(self):
        with open(GOLD_CFG) as fh:
            cfg = json.load(fh)
        order = {"symbol": "IAU", "side": "buy", "qty": "12", "type": "market", "time_in_force": "day",
                 "order_class": "bracket", "take_profit_limit_price": "79.80", "stop_loss_stop_price": "78.40",
                 "plan": {"entry": 79.10, "stop": 78.40, "target": 79.80}}
        prices = {"IAU": 79.10}
        up = {"IAU": self.rec("up")}
        down = {"IAU": self.rec("down", share=0.25)}
        res = check.check([order], cfg, None, prices, None, None, NOW, None, up)
        self.assertEqual(res["results"][0]["verdict"], "PASS", res["results"][0]["reasons"])
        self.assertTrue(any("Kronos agrees" in x for x in res["results"][0]["info"]))
        res = check.check([order], cfg, None, prices, None, None, NOW, None, down)
        r = res["results"][0]
        self.assertEqual(r["verdict"], "BLOCK")
        self.assertTrue(any(x.startswith("kronos:") for x in r["reasons"]), r["reasons"])
        res = check.check([order], cfg, None, prices, None, None, NOW, None, None)
        self.assertEqual(res["results"][0]["verdict"], "BLOCK")
        # an exit is never blocked by the forecast
        sell = {"symbol": "IAU", "side": "sell", "qty": "12", "type": "market", "time_in_force": "day"}
        pf = {"cash": 50.0, "positions": [{"symbol": "IAU", "shares": 12}]}
        res = check.check([sell], cfg, pf, prices, None, None, NOW, None, down)
        self.assertEqual(res["results"][0]["kind"], "exit")
        self.assertEqual(res["results"][0]["verdict"], "PASS", res["results"][0]["reasons"])

    def test_gate_off_by_default(self):
        order = {"symbol": "IAU", "side": "buy", "qty": "5", "type": "market", "time_in_force": "day",
                 "order_class": "bracket", "take_profit_limit_price": "80.50", "stop_loss_stop_price": "78.40",
                 "plan": {"entry": 79.10, "stop": 78.40, "target": 80.50}}
        res = check.check([order], {"budget": 1000}, None, {"IAU": 79.10}, None, None, NOW, None, None)
        self.assertFalse(any("kronos" in x for x in res["results"][0]["reasons"]))


class GoldConfig(unittest.TestCase):
    def test_plan_rules(self):
        with open(GOLD_CFG) as fh:
            cfg = json.load(fh)
        self.assertEqual(cfg["max_loss_per_trade_usd"], cfg["budget"] * 0.01)
        self.assertEqual(cfg["max_daily_loss_usd"], cfg["budget"] * 0.01)
        self.assertEqual(cfg["max_trades_per_day"], 1)
        self.assertIs(cfg["paper"], True)
        self.assertIs(cfg["require_stop"], True)
        self.assertIs(cfg["kronos_gate"], True)
        for k in ("allow_short", "allow_margin", "allow_options"):
            self.assertIs(cfg[k], False, k)


if __name__ == "__main__":
    unittest.main()
