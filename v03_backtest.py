#!/usr/bin/env python3
"""
V03 IDR Strategy — Event-Driven Backtest
========================================

A single-file, dependency-light backtester for the "V03" Initial Defining
Range (IDR) strategy on 5-minute ES (E-mini S&P 500) futures, Regular Trading
Hours. It reproduces the final tuned ruleset developed over an extended
research process and produces per-year and per-weekday performance breakdowns,
an R-multiple equity curve, and an optional commission/slippage cost model.

--------------------------------------------------------------------------
STRATEGY RULES (V03)
--------------------------------------------------------------------------
1. Opening range          : 09:30–10:25 NY (the first twelve 5-min candles).
2. IDR levels             : IDR High = highest CLOSE of the range,
                            IDR Low  = lowest CLOSE of the range,
                            IDR Range = IDR High − IDR Low.
3. Confirmation           : the first candle AFTER the range whose CLOSE is
                            beyond an IDR level sets the direction
                            (close > IDR High → long, close < IDR Low → short).
                            One trade per day; later signals are ignored.
4. Entry
   4a. Normal case        : place a LIMIT order at the IDR level. It becomes
                            active on the candle AFTER confirmation and fills
                            if price trades back to the level.
   4b. Exact-close case   : if the confirmation candle closes EXACTLY on the
                            level, enter at market at that close.
   4c. Fill cutoff        : if the limit has not filled by 12:00 NY, cancel —
                            no trade today. The fill candle is entry-only.
5. Stop / target          : stop  = entry ∓ (0.30 × IDR Range),
                            target = entry ± (1.00 × IDR Range).
                            A winning trade pays +3.33R; a loss is −1.0R.
6. Exit                   : evaluated from the candle AFTER the fill; the first
                            of {target, stop, 15:55 session-close} wins. A
                            same-candle stop+target collision is resolved by the
                            open-proximity heuristic (closer-to-open level first).
7. Optional filter        : skip Tuesdays (historically the weakest weekday).

--------------------------------------------------------------------------
DATA
--------------------------------------------------------------------------
The underlying ES price data is licensed and is NOT distributed with this
project. Supply your own CSV with columns:

    timestamp, open, high, low, close

`timestamp` is parsed as exchange/New-York local time (tz-aware timestamps are
converted automatically). Run with `--demo` to generate synthetic bars so the
pipeline can be exercised end to end without the real dataset.

    python v03_backtest.py --data es_5m_rth.csv
    python v03_backtest.py --demo --skip-tuesday --costs

This is a personal research project, not trading or financial advice.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import time
from typing import Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Configuration                                                               #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Config:
    """All tunable strategy and execution parameters in one place."""
    range_start: time = time(9, 30)
    range_end: time = time(10, 25)
    conf_start: time = time(10, 30)
    fill_cutoff: time = time(12, 0)
    session_exit: time = time(15, 55)

    stop_mult: float = 0.30          # stop  = 0.30 × IDR range
    target_mult: float = 1.00        # target = 1.00 × IDR range
    min_idr_points: float = 0.0      # skip days with IDR range below this (0 = off)
    skip_tuesday: bool = False

    # Execution / contract spec (used only by the optional cost model)
    tick_size: float = 0.25
    point_value: float = 50.0        # USD per ES point
    commission_rt: float = 5.0       # USD round-turn per contract
    slippage_ticks: float = 0.5      # ticks per side

    @property
    def win_R(self) -> float:
        """R-multiple paid by a winning trade (target / stop)."""
        return self.target_mult / self.stop_mult


# --------------------------------------------------------------------------- #
# Data loading                                                                #
# --------------------------------------------------------------------------- #
def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Sort and derive the date / time / weekday helper columns used downstream."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["date"] = df["timestamp"].dt.date
    df["t"] = df["timestamp"].dt.time
    df["weekday"] = df["timestamp"].dt.day_name()
    return df


def load_bars(path: str) -> pd.DataFrame:
    """Load a 5-minute OHLC CSV and derive date / time / weekday helpers."""
    df = pd.read_csv(path)
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    ts = pd.to_datetime(df["timestamp"])
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("America/New_York").dt.tz_localize(None)
    df["timestamp"] = ts
    return _enrich(df)


# --------------------------------------------------------------------------- #
# Core simulation — one trading day                                           #
# --------------------------------------------------------------------------- #
def simulate_day(day: pd.DataFrame, cfg: Config) -> Optional[dict]:
    """Run the V03 ruleset on a single day. Return a trade dict, or None."""
    if cfg.skip_tuesday and day["weekday"].iloc[0] == "Tuesday":
        return None

    # 1–2: opening range → IDR levels
    rng = day[(day["t"] >= cfg.range_start) & (day["t"] <= cfg.range_end)]
    if rng.empty:
        return None
    idr_high = float(rng["close"].max())
    idr_low = float(rng["close"].min())
    idr_range = idr_high - idr_low
    if idr_range <= 0 or (cfg.min_idr_points and idr_range < cfg.min_idr_points):
        return None

    # Restrict to bars after the range, as plain numpy for a clean event loop
    post = day[day["t"] >= cfg.conf_start].reset_index(drop=True)
    if post.empty:
        return None
    o = post["open"].to_numpy()
    h = post["high"].to_numpy()
    l = post["low"].to_numpy()
    c = post["close"].to_numpy()
    t = post["t"].to_numpy()

    # 3: confirmation (first close beyond an IDR level, before the fill cutoff)
    direction = None
    conf_i = None
    for i in range(len(post)):
        if t[i] > cfg.fill_cutoff:
            break
        if c[i] > idr_high:
            direction, conf_i = "LONG", i
            break
        if c[i] < idr_low:
            direction, conf_i = "SHORT", i
            break
    if direction is None:
        return None

    level = idr_high if direction == "LONG" else idr_low

    # 4: entry
    if c[conf_i] == level:                       # 4b exact-close → market entry
        entry, fill_i = level, conf_i
    else:                                        # 4a limit, active next candle
        entry, fill_i = None, None
        for j in range(conf_i + 1, len(post)):
            if t[j] > cfg.fill_cutoff:           # 4c cancel
                break
            if l[j] <= level <= h[j]:            # price traded back to the level
                entry, fill_i = level, j
                break
        if entry is None:
            return None

    # 5: stop / target
    if direction == "LONG":
        stop = entry - cfg.stop_mult * idr_range
        target = entry + cfg.target_mult * idr_range
    else:
        stop = entry + cfg.stop_mult * idr_range
        target = entry - cfg.target_mult * idr_range
    risk = abs(entry - stop)

    # 6: management, starting on the candle AFTER the fill
    r_mult, reason, exit_price = None, None, None
    for k in range(fill_i + 1, len(post)):
        if t[k] > cfg.session_exit:
            break
        if direction == "LONG":
            hit_stop, hit_tgt = l[k] <= stop, h[k] >= target
        else:
            hit_stop, hit_tgt = h[k] >= stop, l[k] <= target

        if hit_stop and hit_tgt:                 # same-candle collision
            if abs(o[k] - stop) <= abs(o[k] - target):
                r_mult, reason, exit_price = -1.0, "STOP_SAME_BAR", stop
            else:
                r_mult, reason, exit_price = cfg.win_R, "TARGET_SAME_BAR", target
            break
        if hit_stop:
            r_mult, reason, exit_price = -1.0, "STOP", stop
            break
        if hit_tgt:
            r_mult, reason, exit_price = cfg.win_R, "TARGET", target
            break

    if r_mult is None:                           # time exit at session close
        sess = post[(post["t"] <= cfg.session_exit)]
        exit_price = float(sess["close"].iloc[-1])
        signed = (exit_price - entry) if direction == "LONG" else (entry - exit_price)
        r_mult, reason = signed / risk, "TIME"

    return {
        "date": day["date"].iloc[0],
        "weekday": day["weekday"].iloc[0],
        "year": pd.Timestamp(day["date"].iloc[0]).year,
        "direction": direction,
        "idr_range": round(idr_range, 2),
        "entry": round(entry, 2),
        "stop": round(stop, 2),
        "target": round(target, 2),
        "risk_pts": round(risk, 2),
        "exit": round(exit_price, 2),
        "exit_reason": reason,
        "R": round(float(r_mult), 4),
    }


# --------------------------------------------------------------------------- #
# Backtest driver + reporting                                                 #
# --------------------------------------------------------------------------- #
def run_backtest(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Iterate day by day and collect one trade row per traded session."""
    trades = [
        trade
        for _, day in df.groupby("date", sort=True)
        if (trade := simulate_day(day, cfg)) is not None
    ]
    out = pd.DataFrame(trades)
    if not out.empty:
        out["equity_R"] = out["R"].cumsum()
    return out


def apply_costs(trades: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Add a per-trade cost (in R) from commission + slippage. R varies by risk."""
    cost_pts = (cfg.commission_rt / cfg.point_value) + (2 * cfg.slippage_ticks * cfg.tick_size)
    trades = trades.copy()
    trades["cost_R"] = cost_pts / trades["risk_pts"]
    trades["R_net"] = trades["R"] - trades["cost_R"]
    trades["equity_R_net"] = trades["R_net"].cumsum()
    return trades


def summarize(trades: pd.DataFrame, col: str = "R") -> dict:
    """Headline metrics for an R column."""
    r = trades[col]
    wins = (r > 0).sum()
    return {
        "trades": int(len(r)),
        "win_rate": round(100 * wins / len(r), 1),
        "expectancy_R": round(r.mean(), 4),
        "total_R": round(r.sum(), 1),
        "std_R": round(r.std(), 3),
        "best_R": round(r.max(), 2),
        "worst_R": round(r.min(), 2),
    }


def print_report(trades: pd.DataFrame, cfg: Config, with_costs: bool) -> None:
    if trades.empty:
        print("No trades generated for this configuration.")
        return

    line = "=" * 64
    print(line)
    print("V03 IDR STRATEGY — BACKTEST REPORT")
    print(f"  stop {cfg.stop_mult:.2f}x | target {cfg.target_mult:.2f}x | "
          f"win = +{cfg.win_R:.2f}R | skip_tuesday={cfg.skip_tuesday}")
    print(line)

    span = f"{trades['date'].min()} → {trades['date'].max()}"
    print(f"\nPeriod: {span}")
    print("\nGross performance")
    for k, v in summarize(trades, "R").items():
        print(f"  {k:<14}: {v}")

    if with_costs:
        trades = apply_costs(trades, cfg)
        print("\nNet of costs (commission + slippage)")
        for k, v in summarize(trades, "R_net").items():
            print(f"  {k:<14}: {v}")

    print("\nPer-year expectancy (R / trade)")
    by_year = trades.groupby("year")["R"].agg(["count", "mean", "sum"])
    for yr, row in by_year.iterrows():
        print(f"  {yr}: n={int(row['count']):>4}  "
              f"exp={row['mean']:+.3f}R  total={row['sum']:+.1f}R")

    print("\nPer-weekday expectancy (R / trade)")
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    by_wd = trades.groupby("weekday")["R"].agg(["count", "mean"])
    for wd in order:
        if wd in by_wd.index:
            row = by_wd.loc[wd]
            print(f"  {wd:<10}: n={int(row['count']):>4}  exp={row['mean']:+.3f}R")
    print(line)


def save_plot(trades: pd.DataFrame, path: str) -> None:
    """Optional cumulative-R equity curve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(pd.to_datetime(trades["date"]), trades["equity_R"], lw=1.4)
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_title("V03 IDR Strategy — Cumulative R")
    ax.set_ylabel("Cumulative R")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"Saved equity curve → {path}")


# --------------------------------------------------------------------------- #
# Synthetic data (demo only — never the real licensed dataset)                #
# --------------------------------------------------------------------------- #
def make_demo_data(days: int = 500, seed: int = 7) -> pd.DataFrame:
    """Generate plausible 5-min RTH bars via a random walk, for pipeline testing."""
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2018-01-02", periods=days)
    grid = pd.date_range("09:30", "15:55", freq="5min").time
    rows = []
    price = 2700.0
    for d in sessions:
        for tm in grid:
            drift = rng.normal(0, 1.4)
            o = price
            c = o + drift
            hi = max(o, c) + abs(rng.normal(0, 0.9))
            lo = min(o, c) - abs(rng.normal(0, 0.9))
            rows.append((pd.Timestamp.combine(d, tm), o, hi, lo, c))
            price = c
        price += rng.normal(0, 6)
    return _enrich(pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close"]))


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="V03 IDR strategy backtest")
    p.add_argument("--data", help="Path to 5-min OHLC CSV (timestamp,open,high,low,close)")
    p.add_argument("--demo", action="store_true", help="Use synthetic data instead of --data")
    p.add_argument("--stop", type=float, default=0.30, help="Stop multiple of IDR range")
    p.add_argument("--target", type=float, default=1.00, help="Target multiple of IDR range")
    p.add_argument("--skip-tuesday", action="store_true", help="Apply the no-Tuesday filter")
    p.add_argument("--costs", action="store_true", help="Show net-of-cost results")
    p.add_argument("--min-idr", type=float, default=0.0, help="Minimum IDR range in points")
    p.add_argument("--out", help="Write the full trade log to this CSV path")
    p.add_argument("--plot", help="Write an equity-curve PNG to this path")
    args = p.parse_args()

    if not args.data and not args.demo:
        p.error("provide --data PATH or --demo")

    cfg = Config(
        stop_mult=args.stop,
        target_mult=args.target,
        skip_tuesday=args.skip_tuesday,
        min_idr_points=args.min_idr,
    )

    df = make_demo_data() if args.demo else load_bars(args.data)
    if args.demo:
        print("** Running on SYNTHETIC demo data — results are meaningless. **\n")

    trades = run_backtest(df, cfg)
    print_report(trades, cfg, with_costs=args.costs)

    if args.out and not trades.empty:
        (apply_costs(trades, cfg) if args.costs else trades).to_csv(args.out, index=False)
        print(f"\nSaved trade log → {args.out}")
    if args.plot and not trades.empty:
        save_plot(trades, args.plot)


if __name__ == "__main__":
    main()
