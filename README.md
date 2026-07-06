# Stress-Testing a Trading Strategy Against 19 Years of Market Data

I took a trading rule that had been tested by hand over five years and built a
program that re-checks it automatically against **19 years of market history —
about 1.8 million data points**. The goal was simple: *does this rule actually
make money, or does it just look that way?*

> **Note:** This repository contains the analysis program only. The market data
> behind it is licensed and isn't shared here. The program can run on built-in
> sample data so anyone can try it (`--demo`, see "How to run it").

---

## In plain English — what this project is

Imagine someone has a rule for buying and selling: *"if the market does X in the
morning, place this order, and exit when Y happens."* They've checked it by hand on
a few years of charts and it seems to work. But a human can only eyeball so much
history, and it's easy to fool yourself.

So I wrote a program that does what no human can do by hand: it **replays nearly two
decades of the market, one five-minute snapshot at a time**, applies the rule exactly
the same way every single time, and records the result of every trade. Then it adds
up the outcomes by year and by day of the week, and — most importantly — checks
whether the strategy still makes money **after** you subtract the fees a real broker
charges.

The headline result is the interesting part, and it's an honest one:

> On paper the strategy made money in **every one of the 19 years**. But once I
> factored in **real-world trading costs (broker fees and the small price slippage on
> every order), almost all of that profit disappeared.** That kind of finding only
> shows up if you deliberately go looking for it — and it completely changed the
> conclusion.

The point of the project was not to find a guaranteed winner, but to build an
analysis rigorous enough to give an honest answer — even when that answer was
unwelcome.

---

## What made this challenging

This is harder than it may look from the outside, for a few reasons:

- **The data is huge and messy.** ~1.8 million rows of timestamped price data have to
  be cleaned, sorted, and lined up correctly by trading day and time zone before any
  analysis can begin.
- **A vague human rule has to become a precise recipe.** Real traders use judgement.
  A computer can't. Every "it depends" had to be pinned down into an exact,
  unambiguous instruction — including the rare, awkward situations that only happen a
  handful of times in 19 years but can quietly wreck the results if handled wrong.
- **Order of events matters.** Within a single five-minute window, did the trade hit
  its profit target or its stop-loss first? Getting that ordering wrong would make a
  losing strategy look like a winner. The program resolves these cases carefully.
- **I tested it from many angles.** Not just "did it work overall," but year by year,
  weekday by weekday, and under different settings — to make sure the result wasn't a
  fluke or an accident of one good period.

---

## What skills this shows

The program is written in **Python**, the most widely used language for data work.
Here's what each piece demonstrates, in everyday terms:

| What I used | What it means in plain language |
|---|---|
| **Python** | The core programming language for data analysis. |
| **pandas** | The standard tool for working with large tables of data — loading, cleaning, and summarising the 1.8M rows. |
| **NumPy** | Fast number-crunching, used for the trade-by-trade simulation. |
| **Date / time & time-zone handling** | Correctly aligning years of market data to actual trading sessions. |
| **Clean, organised code** | The program is one tidy file with clearly separated parts, written so another person can read and trust it. |
| **A command-line interface** | You can run it with simple switches (e.g. "include fees", "skip Tuesdays") without touching the code. |
| **A cost model** | I built in realistic broker fees and slippage — the step that revealed the real result. |
| **Charts** | It can produce a graph of profit over time. |
| **Clear documentation** | This file, plus a fully written-out specification of the rules. |

In short: I can take raw, real-world data and a fuzzy question, turn it into a
reliable analysis, and — just as important — communicate what I found honestly.

---

## How to run it

You don't need the market data to try it; the program can generate its own sample
data. In a terminal:

```bash
# Try it on built-in sample data (the results are meaningless, but the program is real)
python v03_backtest.py --demo

# Add realistic trading costs to the sample run
python v03_backtest.py --demo --costs
```

For a real analysis you point it at a data file instead:

```bash
python v03_backtest.py --data es_5m_rth.csv --skip-tuesday --costs
```

| Switch | What it does |
|---|---|
| `--demo` | Runs on built-in sample data (no real data needed). |
| `--data FILE` | Runs on a real market-data file. |
| `--costs` | Subtracts realistic broker fees and slippage. |
| `--skip-tuesday` | Leaves out Tuesdays (historically the weakest day). |
| `--out` / `--plot` | Saves a detailed results file / a profit chart. |

---

<details>
<summary><strong>Technical details (for developers / reviewers)</strong></summary>

### Data
- Instrument: ES (E-mini S&P 500) futures, 5-minute OHLC bars, Regular Trading Hours
- Coverage: 2007–2026 (~19 years, ~1.8M bars)
- Input: CSV with `timestamp, open, high, low, close` in exchange/NY local time

### Strategy ("V03") — exact rules
1. **Opening range**: 09:30–10:25 NY (first twelve 5-min candles).
2. **IDR levels**: `IDR High` = highest *close* of the range, `IDR Low` = lowest
   *close*; `IDR Range = IDR High − IDR Low`.
3. **Confirmation**: first post-range candle that *closes* beyond an IDR level sets
   direction. One trade/day; later signals ignored.
4. **Entry**: limit order at the IDR level, active the candle after confirmation;
   fills on a pullback to the level. If the confirmation candle closes exactly on the
   level, enter at market. Cancel the limit at 12:00 NY if unfilled.
5. **Stop / target**: stop `= 0.30 × IDR Range`, target `= 1.00 × IDR Range`
   (a win pays +3.33R, a loss is −1.0R).
6. **Exit**: first of {target, stop, 15:55 close}, evaluated from the candle *after*
   the fill. Same-candle stop+target collisions resolved by an open-proximity heuristic.
7. **Optional filter**: skip Tuesdays.

### Implementation
Hybrid design: **pandas** for the vectorised data layer (load, sessionise, group,
report) and a tight **NumPy** event loop in `simulate_day` for the per-bar trade
logic, where event ordering matters. All parameters live in a frozen `@dataclass`, so
a parameter sweep is a new `Config(...)`. Single file, type-hinted, with an
`argparse` CLI and a seeded synthetic-data generator (`--demo`) for reproducible
testing.

### Methodology
Stop/target multiplier sweeps, breakeven- and trailing-stop variants, time-of-entry
analysis (origin of the 12:00 cutoff), per-year robustness across 19 years,
day-of-week and monthly seasonality on 5/10/19-year windows, and a commission +
slippage cost model.

### Results (from the private dataset)
- Gross: profitable every year 2007–2026; ~ **+0.21R / trade** over 19 years,
  ~ **+0.30R** on the recent 5-year no-Tuesday window; ~29% win rate at +3.33R payoff.
- After realistic retail costs (~$5 round-turn + ~0.5 tick slippage): 19-year
  expectancy falls to ~ **+0.01R net** — the decisive finding.
- *(Rerun on current data to refresh these figures.)*

</details>

---

*Personal research project. Not trading or financial advice. No proprietary market
data is included in this repository.*
