---
name: trader-kronos
description: >-
  Kronos Forecast Filter. Asks Kronos, the open-source candlestick foundation
  model (github.com/shiyu-coder/Kronos, MIT), where the next bars are likely
  to go, and turns its answer into up, down or neutral for each ticker. Draws
  20 separate forecast paths of the next 12 bars from the last 400 bars
  (Yahoo 5m/15m/1h/1d, or a CSV such as a MetaTrader 5 export), reports the
  share of paths that end higher, the median move in ATR units and the
  10th to 90th percentile, and saves it to trader/state/kronos.json so
  trader-risk can block entries the forecast disagrees with
  ("kronos_gate": true). Also runs a walk-forward backtest that shows whether
  past calls beat blind guessing. Built for gold ETFs (GLD, IAU) but works
  on any stock or ETF. Use when the user says "ask Kronos", "Kronos
  forecast", "what does the model say", "forecast GLD", "forecast gold",
  "does Kronos agree", "backtest Kronos", "AI filter", or before
  /trader-budget when the Kronos gate is on.
argument-hint: "[TICKER] [--interval 5m|15m|1h|1d]"
---

# trader-kronos

The Kronos filter is a second opinion, not a setup. The setup still comes
from trader-scanner and trader-entry, the stop and target from trader-exit,
and the odds from trader-timemachine. Kronos only answers one question
before the order is sized: does an AI model trained on candlesticks from
45+ exchanges expect price to move the way this trade needs? If the gate is
on and the answer is no, trader-risk blocks the entry. Exits are never
blocked.

A forecast is a model's guess, not a promise, and this is not financial
advice. Most people who day trade lose money. Only use the gate after the
backtest shows the calls beat blind guessing on the market you trade, and
even then paper-trade first. No order goes anywhere without the user's yes
(trader-broker).

`${CLAUDE_SKILL_DIR}` below is this skill's folder (where this SKILL.md lives).

```bash
python3 "${CLAUDE_SKILL_DIR}/kronos_filter.py" forecast GLD                    # 5-min bars, next 12, 20 paths
python3 "${CLAUDE_SKILL_DIR}/kronos_filter.py" forecast GLD --write            # save for trader-risk
python3 "${CLAUDE_SKILL_DIR}/kronos_filter.py" forecast GLD --interval 1h --horizon 8
python3 "${CLAUDE_SKILL_DIR}/kronos_filter.py" forecast XAUUSD --csv XAUUSD_H1.csv
python3 "${CLAUDE_SKILL_DIR}/kronos_filter.py" backtest GLD --points 60        # were past calls right?
python3 "${CLAUDE_SKILL_DIR}/kronos_filter.py" show                            # saved forecasts and their age
```

Other flags: `--samples N` (paths, default 20), `--lookback N` (bars of
history, default 400; Kronos-small and -base see 512 at most), `--model
mini|small|base` (default small), `--up 0.60` and `--down 0.40` (the share
of paths that makes an up or down call), `--device cpu|cuda:0|mps`,
`--kronos-dir PATH`, `--offline FILE` (a saved Yahoo chart JSON), `--json`.

## Setup (once, on the user's own computer)

Kronos is a PyTorch model. It runs locally, not in Claude's cloud, and its
weights come from Hugging Face on the first run.

1. Python 3.10 or newer for Kronos itself (the rest of the pack runs on 3.8).
2. `git clone https://github.com/shiyu-coder/Kronos ~/Kronos`
3. `pip install -r ~/Kronos/requirements.txt` (numpy, pandas, torch, huggingface_hub and a few more).
4. If the clone is somewhere else, set `KRONOS_DIR` or pass `--kronos-dir`.
5. First forecast: `kronos_filter.py forecast GLD`. It downloads Kronos-small
   (about 100 MB) and its tokenizer. A CPU is fine: 20 paths of 12 bars take
   seconds to a minute, depending on the machine.

## What it reads and writes

| file | what |
| --- | --- |
| Yahoo chart API | `range=60d` for 5m and 15m bars, `730d` for 1h, `10y` for 1d; finished bars only |
| `--csv FILE` | any CSV with date (and time), open, high, low, close; MetaTrader 5's File > Export (tab-separated, `<DATE> <TIME> <OPEN>...`) works as is |
| `trader/state/kronos.json` | with `--write`: `{"forecasts": {TICKER: {verdict, up_share, median_close, p10_close, p90_close, median_move_atr, horizon_bars, interval, model, as_of}}}` |
| `trader/config.json` | `"kronos_gate": true` turns the gate on in trader-risk; `"kronos_max_age_minutes"` (default 30) |

## How it works

1. **History.** The last 400 finished bars (or fewer if that is all there is;
   60 at least).
2. **Paths.** Kronos draws 20 separate paths of the next 12 bars in one batch
   (temperature 1.0, top_p 0.9, one sample per path, so the paths are not
   averaged together).
3. **The call.** `up_share` = paths whose last close is above the last real
   close. 60 % or more is **up**, 40 % or less is **down**, anything between
   is **neutral**. The median path's move is also shown in ATR(14) units:
   under 0.5 ATR is flagged as weak even when the share is lopsided.
4. **The gate.** trader-risk, with `"kronos_gate": true`, blocks a buy unless
   the saved verdict is up, blocks a sell that opens a short unless it is
   down, and treats a forecast older than `kronos_max_age_minutes` as missing.
   Selling what you hold is an exit and is never blocked.

## Gold Trading Plan settings

`gold-etf.config.example.json` in this folder holds the user's Gold Trading
Plan rules for a $1,000 account. Copy it to `trader/config.json` (change
`budget` and the two dollar limits if the account is a different size: both
are 1 % of it).

| plan rule | config key | value |
| --- | --- | --- |
| Risk 1 % per trade | `max_loss_per_trade_usd` | 10 |
| Daily stop 1 % | `max_daily_loss_usd` | 10 |
| One trade at a time | `max_trades_per_day` | 1 |
| Stop on every trade | `require_stop` | true |
| No shorting, margin or options | `allow_short`, `allow_margin`, `allow_options` | false |
| Demo first | `paper` | true |
| Kronos must agree | `kronos_gate` | true |

The plan's weekly (3 %) and monthly (6 %) stops are not checked by the tools:
the user keeps them in the journal and stops trading when one is hit.

**Which gold ETF.** GLD and IAU both track the gold price and trade like a
stock from 9:30 to 4:00 New York time (8:30 to 3:00 Central). Brackets are
whole shares only, and IAU costs roughly a fifth of GLD a share, so on a
small account IAU lets trader-budget size much closer to the $10 risk. Check
both prices before choosing.

## Steps

1. After trader-exit has a plan (or whenever the user asks), run
   `forecast <TICKER> --write` on the same bar size the setup uses
   (5m for an opening-range breakout).
2. Show the report: the call, the share of paths up, the median move and the
   range. Say plainly when it is neutral or weak.
3. If the gate is on and Kronos disagrees, say the trade will be blocked and
   why. Do not re-run the forecast hoping for a different answer: each run
   draws new random paths, and fishing for a yes defeats the filter.
4. Hand off to `/trader-budget`, then `/trader-risk`, which applies the gate.

## Is it worth using? The backtest

`backtest <TICKER> --points 60` walks back through the history. At 60 evenly
spaced moments it forecasts using only the bars before that moment, then
checks where price really was `--horizon` bars later. It reports:

- how often an up or down call was right,
- what blind guessing scores on the same calls (the plain share of up moves),
- the difference in percentage points, and one verdict line.

Read it honestly: fewer than 30 calls is too few to judge; under 5 points
better than blind guessing adds little; worse than blind guessing means do
not use the gate on that market. Run it on more than one bar size and
stretch of time before trusting it. 60 points times 20 paths is 1,200 model
runs: a few minutes on a CPU.

## Example: gold through an ETF

```
$ python3 kronos_filter.py forecast GLD --write
GLD: Kronos says UP
  14 of 20 forecast paths end above the last close 386.20 (70%) after 12 bars (60 minutes)
  median close 386.95 (+0.194%), 10th to 90th percentile 385.10 to 388.40
  median move +0.62 ATR(14)
  model NeoQuasar/Kronos-small, 400 bars of history, last bar 2026-12-07T15:10:00Z UTC
A forecast is a model's guess, not a promise. Not financial advice.
Saved to trader/state/kronos.json.
```

(Illustrative numbers. The real run prints today's.)

trader-risk then shows `Kronos agrees: up, 70% of paths up` under a buy of
GLD, or blocks it with the reason when the call is down or neutral.

## Safety

- Not financial advice. A forecast is a model's guess and can be wrong for
  long stretches; the backtest is the only evidence it helps on your market.
- The gate can only block entries. It never places, changes or cancels an
  order, and it never blocks getting out.
- Orders still need trader-risk's PASS and the user's explicit yes in
  trader-broker, then Claude's own Allow once card. Paper trading is the default.
- The model runs on the user's computer; no price data or positions are sent
  anywhere except the one Yahoo chart request (and Hugging Face for the
  first model download).
