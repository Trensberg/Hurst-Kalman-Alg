"""
V3: Hurst + Kalman Mean-Reversion System
=========================================

Two components. No ML. No signal combination. No meta-labeling.

  Hurst Exponent  → WHEN to trade (only in mean-reverting regimes)
  Kalman Filter   → WHAT direction (price far above fundamental → short, far below → long)

The logic:
  1. Compute rolling Hurst. If H < threshold, the market is mean-reverting.
  2. Run adaptive Kalman filter to estimate fundamental value.
  3. When H says "mean-reverting" AND Kalman SNR says "price is far from fundamental":
     → Enter in the direction of expected reversion.
  4. Exit via fixed barriers: profit target, stop loss, or time expiry.

In-sample period:  fit Hurst threshold and Kalman parameters
Out-of-sample:     locked parameters, pure forward test

Usage:
  python v3_hurst_kalman.py                          # Synthetic data test
  python v3_hurst_kalman.py --live                   # Real data via yfinance
  python v3_hurst_kalman.py --live --tickers SPY QQQ XLE XLF GLD
"""
import sys
import os
# Ensure UTF-8 output on Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import numpy as np
import pandas as pd
import requests
import argparse
import warnings
import subprocess
from datetime import datetime
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

# ── Auto-install quantstats if missing ──
try:
    import quantstats as qs
except ImportError:
    print("  quantstats not found — installing...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "quantstats"])
    import quantstats as qs


# ════════════════════════════════════════════════════════════════
# CONFIGURATION
# ════════════════════════════════════════════════════════════════

@dataclass
class Config:
    # Universe
    tickers: List[str] = None
    start_date: str = "2025-01-01"
    end_date: str = "2026-03-31"

    # Alpaca API credentials
    alpaca_key: str = "PKVQPDBEABQBEOUHJP7QHIGG77"
    alpaca_secret: str = "5VVaZVXuahgbtwKEBfnGkckSsUVcXbhihQcdocgSGCPL"

    # In-sample / Out-of-sample split
    # Option 1: explicit dates (takes priority when set)
    is_start: str = "2025-06-01"   # IS start date
    is_end: str = "2025-12-31"     # IS end date
    oos_start: str = "2026-01-01"  # OOS start date
    oos_end: str = "2026-03-25"    # OOS end date
    use_date_split: bool = True    # True = use dates, False = use is_fraction
    # Option 2: percentage-based (fallback)
    is_fraction: float = 0.80

    # Hurst parameters
    hurst_window: int = 252       # Rolling window for Hurst calculation
    hurst_min_scale: int = 20     # Min segment length in R/S analysis
    hurst_max_scale: int = 200    # Max segment length
    hurst_num_scales: int = 15    # Number of scales to regress over
    hurst_threshold: float = 0.45 # H below this = mean-reverting regime

    # Kalman parameters
    kalman_Q: float = 0.01        # Process noise (fundamental drift rate)
    kalman_R: float = 1.0         # Observation noise (initial; adapts)
    kalman_adapt_window: int = 50 # Window for adaptive R estimation
    kalman_snr_entry: float = 2.0 # SNR above this triggers entry
    kalman_snr_exit: float = 0.5  # SNR below this triggers exit (returned to fundamental)

    # Trade management
    profit_take_vol_mult: float = 2.0  # Profit target = entry ± X * bar_vol
    stop_loss_vol_mult: float = 1.5    # Stop loss = entry ∓ X * bar_vol
    max_holding_bars: int = 15         # Time-based exit
    vol_lookback: int = 20             # Window for volatility

    # Risk
    initial_capital: float = 1_000_000
    risk_per_trade: float = 0.02       # 2% of equity risked per trade
    max_position_pct: float = 0.15     # Max 15% of equity per position
    max_positions: int = 6
    commission_per_share: float = 0.0  # Alpaca = commission-free
    slippage_bps: float = 2.0         # Liquid NASDAQ names

    def __post_init__(self):
        if self.tickers is None:
            self.tickers = [
                "AAPL", "AMZN", "AMD", "AVGO", "CSCO",
                "GOOG", "INTC", "META", "MSFT", "MU",
                "NFLX", "NVDA", "PYPL", "QCOM", "SBUX",
                "TSLA", "TXN", "CMCSA", "PEP", "COST",
            ]
            
# ── Interval scaling ──────────────────────────────────────────────
# Every parameter expressed in "bars" needs rescaling when the bar
# size changes from daily to intraday.  One trading day = 6.5 hours.
#
# bars_per_year:  how many bars fit in one trading year
# hold_factor:    scale max_holding_bars  (1 bar = X daily bars)
# vol_factor:     scale vol_lookback window

INTERVAL_SETTINGS = {
    #  interval  : (bars_per_year, hurst_win, hold_bars, vol_win, kalman_adapt, yf_period, max_lookback_days)
    "1d"   : (252,     252,  15,   20,   50,  "max",   None),
    "1h"   : (1638,    200,  40,   65,   65,  "730d",  730),   # 6.5 bars/day
    "30m"  : (3276,    180,  52,   78,   78,  "60d",   60),
    "15m"  : (6552,    160,  65,   78,   78,  "60d",   60),
    "5m"   : (19656,   150,  78,   78,   78,  "60d",   60),    # ~1 trading day
    "1m"   : (98280,   150,  130,  130,  100, "7d",    7),
}

def apply_interval_defaults(cfg: "Config", interval: str) -> None:
    """Rescale all bar-count parameters in cfg to match the chosen interval."""
    if interval not in INTERVAL_SETTINGS:
        raise ValueError(f"Unknown interval '{interval}'. Choose from: {list(INTERVAL_SETTINGS)}")
    bars_yr, h_win, hold, vol_win, k_adapt, _, _ = INTERVAL_SETTINGS[interval]
    cfg.bars_per_year        = bars_yr
    cfg.hurst_window         = h_win
    cfg.max_holding_bars     = hold
    cfg.vol_lookback         = vol_win
    cfg.kalman_adapt_window  = k_adapt
    print(f"  Interval: {interval} | bars/year={bars_yr} | "
          f"hurst_win={cfg.hurst_window} | hold_bars={cfg.max_holding_bars} | "
          f"vol_win={cfg.vol_lookback}")


# ════════════════════════════════════════════════════════════════
# HURST EXPONENT
# ════════════════════════════════════════════════════════════════

def hurst_exponent(series: np.ndarray, min_w=20, max_w=200, n_scales=15) -> float:
    """
    Rescaled Range (R/S) Hurst exponent.

    H < 0.5: anti-persistent (mean-reverting) — our edge
    H = 0.5: random walk — no edge, don't trade
    H > 0.5: persistent (trending) — different strategy needed
    """
    n = len(series)
    if n < min_w * 2:
        return 0.5

    max_w = min(max_w, n // 2)
    if max_w <= min_w:
        return 0.5

    scales = np.unique(np.logspace(
        np.log10(min_w), np.log10(max_w), n_scales
    ).astype(int))

    log_n, log_rs = [], []
    for s in scales:
        if s < 2 or s > n:
            continue
        rs_vals = []
        for seg in range(n // s):
            chunk = series[seg * s:(seg + 1) * s]
            mean = chunk.mean()
            cumdev = np.cumsum(chunk - mean)
            R = cumdev.max() - cumdev.min()
            S = chunk.std(ddof=1)
            if S > 1e-10:
                rs_vals.append(R / S)
        if rs_vals:
            log_n.append(np.log(s))
            log_rs.append(np.log(np.mean(rs_vals)))

    if len(log_n) < 3:
        return 0.5

    H = np.polyfit(log_n, log_rs, 1)[0]
    return np.clip(H, 0.01, 0.99)


def rolling_hurst(returns: np.ndarray, window: int, **kwargs) -> np.ndarray:
    """Compute rolling Hurst exponent."""
    n = len(returns)
    result = np.full(n, np.nan)
    for i in range(window, n):
        result[i] = hurst_exponent(returns[i - window:i], **kwargs)
    return result


# ════════════════════════════════════════════════════════════════
# KALMAN FILTER
# ════════════════════════════════════════════════════════════════

def adaptive_kalman(prices: np.ndarray, Q=0.01, R=1.0, adapt_window=50):
    """
    Adaptive Kalman filter for fundamental value estimation.

    State model:  fundamental_t = fundamental_{t-1} + noise(Q)
    Observation:  price_t = fundamental_t + noise(R)

    Returns: (fundamental, deviation, snr)
      - fundamental: estimated "fair value"
      - deviation: price - fundamental (positive = overvalued)
      - snr: |deviation| / sqrt(R) — statistical significance of the gap
    """
    n = len(prices)
    fundamental = np.zeros(n)
    deviation = np.zeros(n)
    snr = np.zeros(n)

    x = prices[0]  # Initial state = first price
    P = 1.0         # Initial uncertainty
    innovations = []

    for i in range(n):
        # Predict
        x_pred = x
        P_pred = P + Q

        # Innovation (surprise)
        innov = prices[i] - x_pred
        innovations.append(innov)

        # Adapt observation noise from recent innovations
        if len(innovations) >= adapt_window:
            R = max(0.001, np.var(innovations[-adapt_window:]) - Q)

        # Update
        S = P_pred + R
        K = P_pred / S  # Kalman gain
        x = x_pred + K * innov
        P = (1 - K) * P_pred

        fundamental[i] = x
        deviation[i] = prices[i] - x
        snr[i] = abs(deviation[i]) / max(np.sqrt(R), 1e-10)

    return fundamental, deviation, snr


# ════════════════════════════════════════════════════════════════
# STRATEGY
# ════════════════════════════════════════════════════════════════

@dataclass
class Trade:
    ticker: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    direction: int       # +1 long, -1 short
    entry_price: float
    exit_price: float
    shares: float
    pnl_dollars: float
    pnl_pct: float
    barrier: str         # 'profit_take', 'stop_loss', 'time', 'snr_exit'
    entry_hurst: float
    entry_snr: float
    holding_bars: int


@dataclass
class OpenPosition:
    ticker: str
    entry_date: pd.Timestamp
    direction: int
    entry_price: float
    shares: float
    profit_target: float
    stop_loss: float
    entry_hurst: float
    entry_snr: float
    bars_held: int = 0


def run_strategy(
    prices_dict: Dict[str, pd.DataFrame],
    features_dict: Dict[str, pd.DataFrame],
    cfg: Config,
    start_idx: int,
    end_idx: int,
    label: str = "TEST",
    bars_per_year: int = 252,
) -> Dict:
    """
    Run the Hurst+Kalman strategy over a date range.

    This is a pure rules-based system:
      IF hurst < threshold AND snr > entry_threshold:
        Enter in direction of reversion (deviation > 0 → short, < 0 → long)
      EXIT when:
        - Price hits profit target
        - Price hits stop loss
        - SNR drops below exit threshold (returned to fundamental)
        - Time limit reached
    """
    # Get common dates
    all_dates = None
    for t, feat in features_dict.items():
        idx = feat.index
        all_dates = idx if all_dates is None else all_dates.intersection(idx)
    dates = sorted(all_dates)

    # Slice to requested range
    dates = dates[start_idx:end_idx]
    if len(dates) < 10:
        return {"trades": [], "equity_curve": pd.Series(dtype=float), "metrics": {}}

    cash = cfg.initial_capital
    positions: Dict[str, OpenPosition] = {}
    shares_held: Dict[str, float] = {}
    trades: List[Trade] = []
    equity_curve = []
    equity_dates = []
    total_costs = 0.0

    for i, date in enumerate(dates):
        # ── Mark to market ──
        portfolio = cash
        for t, sh in shares_held.items():
            if t in prices_dict and date in prices_dict[t].index:
                portfolio += sh * float(prices_dict[t].loc[date, "Close"])

        equity_curve.append(portfolio)
        equity_dates.append(date)

        # ── Manage open positions ──
        for ticker in list(positions.keys()):
            if ticker not in prices_dict or date not in prices_dict[ticker].index:
                continue

            pos = positions[ticker]
            price = float(prices_dict[ticker].loc[date, "Close"])
            feat = features_dict[ticker]
            current_snr = float(feat.loc[date, "snr"]) if date in feat.index else 0

            pos.bars_held += 1
            barrier = None

            # Check exit conditions
            if pos.direction > 0:  # Long
                if price >= pos.profit_target:
                    barrier = "profit_take"
                elif price <= pos.stop_loss:
                    barrier = "stop_loss"
            else:  # Short
                if price <= pos.profit_target:
                    barrier = "profit_take"
                elif price >= pos.stop_loss:
                    barrier = "stop_loss"

            # SNR exit: price returned to fundamental
            if current_snr < cfg.kalman_snr_exit:
                barrier = "snr_exit"

            # Time exit
            if pos.bars_held >= cfg.max_holding_bars:
                barrier = "time"

            if barrier is None:
                continue

            # Close position
            sh = shares_held.pop(ticker, 0.0)
            pnl_dollars = sh * (price - pos.entry_price)
            pnl_pct = (price - pos.entry_price) / pos.entry_price * pos.direction
            cash += sh * price

            cost = (abs(sh * price) * cfg.slippage_bps / 10000 +
                    abs(sh) * cfg.commission_per_share)
            cash -= cost
            total_costs += cost

            trades.append(Trade(
                ticker=ticker, entry_date=pos.entry_date, exit_date=date,
                direction=pos.direction, entry_price=pos.entry_price,
                exit_price=price, shares=sh, pnl_dollars=pnl_dollars,
                pnl_pct=pnl_pct, barrier=barrier,
                entry_hurst=pos.entry_hurst, entry_snr=pos.entry_snr,
                holding_bars=pos.bars_held,
            ))
            del positions[ticker]

        # ── Evaluate new entries ──
        if len(positions) >= cfg.max_positions:
            continue

        for ticker, feat in features_dict.items():
            if ticker in positions:
                continue
            if len(positions) >= cfg.max_positions:
                break
            if date not in feat.index:
                continue

            row = feat.loc[date]
            h = row["hurst"]
            snr = row["snr"]
            dev = row["deviation"]
            vol = row["volatility"]
            price = row["close"]

            if pd.isna(h) or pd.isna(snr) or pd.isna(vol):
                continue

            # ── THE ENTIRE STRATEGY ──
            # Rule 1: Hurst says mean-reverting
            if h >= cfg.hurst_threshold:
                continue

            # Rule 2: Kalman SNR says price is significantly far from fundamental
            if snr < cfg.kalman_snr_entry:
                continue

            # Rule 3: Direction from Kalman deviation
            # deviation > 0 → price ABOVE fundamental → expect reversion DOWN → short
            # deviation < 0 → price BELOW fundamental → expect reversion UP → long
            direction = -1 if dev > 0 else 1

            # ── Size the position ──
            if vol < 1e-8:
                vol = 0.02
            risk_dollars = portfolio * cfg.risk_per_trade
            size_dollars = min(risk_dollars / vol, portfolio * cfg.max_position_pct)
            n_shares = (size_dollars / price) * direction

            # ── Set barriers ──
            dvd = price * vol  # daily vol in dollar terms
            if direction > 0:
                profit_target = price + cfg.profit_take_vol_mult * dvd
                stop_loss = price - cfg.stop_loss_vol_mult * dvd
            else:
                profit_target = price - cfg.profit_take_vol_mult * dvd
                stop_loss = price + cfg.stop_loss_vol_mult * dvd

            # ── Enter ──
            cost = (abs(n_shares * price) * cfg.slippage_bps / 10000 +
                    abs(n_shares) * cfg.commission_per_share)
            cash -= n_shares * price + cost
            total_costs += cost

            shares_held[ticker] = n_shares
            positions[ticker] = OpenPosition(
                ticker=ticker, entry_date=date, direction=direction,
                entry_price=price, shares=n_shares,
                profit_target=profit_target, stop_loss=stop_loss,
                entry_hurst=h, entry_snr=snr,
            )

    # Close any remaining positions at last price
    last_date = dates[-1]
    for ticker in list(positions.keys()):
        if ticker in prices_dict and last_date in prices_dict[ticker].index:
            price = float(prices_dict[ticker].loc[last_date, "Close"])
            pos = positions[ticker]
            sh = shares_held.pop(ticker, 0.0)
            pnl_dollars = sh * (price - pos.entry_price)
            pnl_pct = (price - pos.entry_price) / pos.entry_price * pos.direction
            cash += sh * price
            trades.append(Trade(
                ticker=ticker, entry_date=pos.entry_date, exit_date=last_date,
                direction=pos.direction, entry_price=pos.entry_price,
                exit_price=price, shares=sh, pnl_dollars=pnl_dollars,
                pnl_pct=pnl_pct, barrier="end",
                entry_hurst=pos.entry_hurst, entry_snr=pos.entry_snr,
                holding_bars=pos.bars_held,
            ))

    eq = pd.Series(equity_curve, index=equity_dates)
    metrics = compute_metrics(eq, trades, total_costs, label, bars_per_year=bars_per_year)
    return {"trades": trades, "equity_curve": eq, "metrics": metrics}


# ════════════════════════════════════════════════════════════════
# METRICS
# ════════════════════════════════════════════════════════════════

def compute_metrics(eq: pd.Series, trades: List[Trade], costs: float, label: str,
                    bars_per_year: int = 252) -> Dict:
    if len(eq) < 2:
        return {}
    rets = eq.pct_change().dropna().replace([np.inf, -np.inf], 0)
    tr = (eq.iloc[-1] - eq.iloc[0]) / eq.iloc[0]
    n = len(rets)
    af = bars_per_year / max(n, 1)
    ar = (1 + tr) ** af - 1 if tr > -1 else -1
    av = rets.std() * np.sqrt(bars_per_year) if rets.std() > 0 else 0
    sh = ar / av if av > 0 else 0
    ds = rets[rets < 0]
    dv = ds.std() * np.sqrt(bars_per_year) if len(ds) > 0 and ds.std() > 0 else 0
    so = ar / dv if dv > 0 else 0
    dd = ((eq - eq.cummax()) / eq.cummax()).min()
    wins = [t for t in trades if t.pnl_pct > 0]
    losses = [t for t in trades if t.pnl_pct <= 0]
    wr = len(wins) / len(trades) if trades else 0
    aw = np.mean([t.pnl_pct for t in wins]) if wins else 0
    al = abs(np.mean([t.pnl_pct for t in losses])) if losses else 0
    gp = sum(t.pnl_pct for t in wins)
    gl = abs(sum(t.pnl_pct for t in losses))
    pf = gp / gl if gl > 0 else float("inf")
    avg_hold = np.mean([t.holding_bars for t in trades]) if trades else 0

    barriers = {}
    for t in trades:
        barriers[t.barrier] = barriers.get(t.barrier, 0) + 1

    return {
        "label": label, "total_return": tr, "ann_return": ar,
        "ann_vol": av, "sharpe": sh, "sortino": so,
        "max_dd": dd, "win_rate": wr, "avg_win": aw, "avg_loss": al,
        "profit_factor": pf, "n_trades": len(trades),
        "avg_hold_bars": avg_hold, "costs": costs, "barriers": barriers,
        "n_long": sum(1 for t in trades if t.direction > 0),
        "n_short": sum(1 for t in trades if t.direction < 0),
    }


def print_metrics(m: Dict):
    if not m:
        print("  No results")
        return
    print(f"  {'─'*50}")
    print(f"  {m.get('label', 'RESULTS')}")
    print(f"  {'─'*50}")
    print(f"  Total Return:       {m['total_return']*100:>8.2f}%")
    print(f"  Annualized Return:  {m['ann_return']*100:>8.2f}%")
    print(f"  Annualized Vol:     {m['ann_vol']*100:>8.2f}%")
    print(f"  Sharpe Ratio:       {m['sharpe']:>8.3f}")
    print(f"  Sortino Ratio:      {m['sortino']:>8.3f}")
    print(f"  Max Drawdown:       {m['max_dd']*100:>8.2f}%")
    print(f"  Win Rate:           {m['win_rate']*100:>8.1f}%")
    print(f"  Avg Win:            {m['avg_win']*100:>8.3f}%")
    print(f"  Avg Loss:           {m['avg_loss']*100:>8.3f}%")
    print(f"  Profit Factor:      {m['profit_factor']:>8.3f}")
    print(f"  Total Trades:       {m['n_trades']:>8d}  (L:{m['n_long']} S:{m['n_short']})")
    print(f"  Avg Holding:        {m['avg_hold_bars']:>8.1f} bars")
    print(f"  Execution Costs:    ${m['costs']:>10,.2f}")
    b = m.get("barriers", {})
    total_b = max(sum(b.values()), 1)
    parts = [f"{k}:{v}({v/total_b*100:.0f}%)" for k, v in sorted(b.items())]
    print(f"  Exits:              {', '.join(parts)}")


# ════════════════════════════════════════════════════════════════
# DATA
# ════════════════════════════════════════════════════════════════

def generate_synthetic(tickers, n_days=1500, seed=42):
    """Generate synthetic data with embedded mean-reverting regimes."""
    np.random.seed(seed)
    data = {}
    for ti, t in enumerate(tickers):
        np.random.seed(seed + ti)
        dates = pd.bdate_range("2018-01-02", periods=n_days, freq="B")
        p0 = 50 + ti * 25
        dv = (0.12 + ti * 0.02) / np.sqrt(252)
        closes = [p0]
        fund = p0
        rl = n_days // 5
        regimes = []
        for r in range(5):
            regimes.extend([["mean_revert", "random", "trending", "mean_revert", "random"][r]] * rl)
        regimes = regimes[:n_days]
        for i in range(1, n_days):
            noise = np.random.normal(0, dv)
            if regimes[i] == "mean_revert":
                ret = -0.04 * (closes[-1] - fund) / fund + noise * 0.6
            elif regimes[i] == "trending":
                drift = 0.0004 if (i // rl) % 2 == 0 else -0.0003
                ret = drift + noise * 0.9
            else:
                ret = noise
            fund *= (1 + np.random.normal(0.0001, 0.0005))
            closes.append(max(closes[-1] * (1 + ret), 1.0))
        closes = np.array(closes)
        iv = dv * 0.5
        h = closes * (1 + np.abs(np.random.normal(0, iv, n_days)))
        l = closes * (1 - np.abs(np.random.normal(0, iv, n_days)))
        o = closes * (1 + np.random.normal(0, iv * 0.3, n_days))
        h = np.maximum(h, np.maximum(o, closes))
        l = np.minimum(l, np.minimum(o, closes))
        vol = np.random.lognormal(np.log(800000 + ti * 200000), 0.4, n_days).astype(int)
        data[t] = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": closes, "Volume": vol}, index=dates[:n_days])
    return data


def load_live(cfg, interval: str = "1d"):
    import yfinance as yf
    settings = INTERVAL_SETTINGS.get(interval, INTERVAL_SETTINGS["1d"])
    _, _, _, _, _, period, max_days = settings

    # For intraday, yfinance requires 'period' instead of start/end
    use_period = interval != "1d"
    min_bars = 100 if use_period else 300

    data = {}
    for t in cfg.tickers:
        try:
            if use_period:
                df = yf.download(t, period=period, interval=interval,
                                 progress=False, auto_adjust=True)
            else:
                df = yf.download(t, start=cfg.start_date, end=cfg.end_date,
                                 interval=interval, progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            # Drop timezone info from index so everything is comparable
            if hasattr(df.index, 'tz') and df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            if len(df) > min_bars:
                data[t] = df
                date_range = f"{df.index[0].date()} -> {df.index[-1].date()}"
                print(f"    {t}: {len(df)} bars ({date_range})")
            else:
                print(f"    {t}: only {len(df)} bars, skipping")
        except Exception as e:
            print(f"    {t}: ERROR {e}")
    return data


def load_alpaca(cfg, interval: str = "1d"):
    """
    Load historical bars from Alpaca Markets API.
    Supports all intervals with full date range (no yfinance limits).
    """
    import time as _time

    # Map our interval names to Alpaca timeframe format
    tf_map = {
        "1d":  "1Day",
        "1h":  "1Hour",
        "30m": "30Min",
        "15m": "15Min",
        "5m":  "5Min",
        "1m":  "1Min",
    }
    timeframe = tf_map.get(interval, "1Day")

    # Use env vars if available, otherwise fall back to Config
    api_key = os.environ.get("ALPACA_KEY_ID", cfg.alpaca_key)
    api_secret = os.environ.get("ALPACA_SECRET_KEY", cfg.alpaca_secret)

    headers = {
        "APCA-API-KEY-ID": api_key,
        "APCA-API-SECRET-KEY": api_secret,
    }
    base_url = "https://data.alpaca.markets/v2/stocks/bars"
    min_bars = 50
    n_tickers = len(cfg.tickers)

    data = {}
    for ti, t in enumerate(cfg.tickers, 1):
        print(f"    [{ti}/{n_tickers}] {t}...", end=" ", flush=True)
        try:
            all_bars = []
            page_token = None
            pages = 0
            while True:
                params = {
                    "symbols": t,
                    "timeframe": timeframe,
                    "start": cfg.start_date,
                    "end": cfg.end_date,
                    "limit": 10000,
                    "adjustment": "split",
                    "feed": "iex",
                    "sort": "asc",
                }
                if page_token:
                    params["page_token"] = page_token

                resp = requests.get(base_url, headers=headers, params=params, timeout=30)
                if resp.status_code == 429:
                    # Rate limited — wait and retry
                    print("rate-limited, waiting 5s...", end=" ", flush=True)
                    _time.sleep(5)
                    continue
                if resp.status_code != 200:
                    print(f"HTTP {resp.status_code} — {resp.text[:200]}")
                    break

                body = resp.json()
                bars = body.get("bars", {}).get(t, [])
                all_bars.extend(bars)
                pages += 1

                page_token = body.get("next_page_token")
                if not page_token:
                    break

                # Small delay to avoid hitting rate limits
                _time.sleep(0.15)

            if not all_bars:
                print("no data returned")
                continue

            # Build DataFrame
            rows = []
            for b in all_bars:
                rows.append({
                    "Open":   b["o"],
                    "High":   b["h"],
                    "Low":    b["l"],
                    "Close":  b["c"],
                    "Volume": b["v"],
                    "_ts":    b["t"],
                })
            df = pd.DataFrame(rows)
            df.index = pd.to_datetime(df["_ts"])
            df.drop(columns=["_ts"], inplace=True)
            # Drop timezone info so everything is comparable
            if hasattr(df.index, 'tz') and df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df = df[~df.index.duplicated(keep="first")]
            df.sort_index(inplace=True)

            if len(df) >= min_bars:
                data[t] = df
                date_range = f"{df.index[0].date()} -> {df.index[-1].date()}"
                print(f"{len(df)} bars ({date_range}) [{pages} pages]")
            else:
                print(f"only {len(df)} bars, skipping")
        except Exception as e:
            print(f"ERROR {e}")
    return data


# ════════════════════════════════════════════════════════════════
# FEATURE COMPUTATION
# ════════════════════════════════════════════════════════════════

def compute_features(prices_dict: Dict, cfg: Config) -> Dict[str, pd.DataFrame]:
    """Compute Hurst + Kalman features for each ticker."""
    features = {}
    for ticker, df in prices_dict.items():
        closes = df["Close"].values.astype(float)
        returns = np.diff(closes) / closes[:-1]
        returns = np.concatenate([[0], returns])
        n = len(closes)

        # Rolling Hurst
        h_arr = rolling_hurst(
            returns, cfg.hurst_window,
            min_w=cfg.hurst_min_scale, max_w=cfg.hurst_max_scale,
            n_scales=cfg.hurst_num_scales
        )

        # Adaptive Kalman
        fund, dev, snr = adaptive_kalman(
            closes, cfg.kalman_Q, cfg.kalman_R, cfg.kalman_adapt_window
        )

        # Volatility
        vol = pd.Series(returns).rolling(cfg.vol_lookback).std().values

        feat = pd.DataFrame({
            "close": closes,
            "returns": returns,
            "hurst": h_arr,
            "fundamental": fund,
            "deviation": dev,
            "snr": snr,
            "volatility": vol,
        }, index=df.index)

        features[ticker] = feat
    return features


# ════════════════════════════════════════════════════════════════
# FILE OUTPUT HELPERS
# ════════════════════════════════════════════════════════════════

def generate_file_suffix(cfg: Config, timestamp: datetime) -> str:
    """Build a dynamic suffix from key hyperparameters and a timestamp."""
    ts = timestamp.strftime("%Y%m%d_%H%M%S")
    lb = cfg.hurst_window
    th = cfg.hurst_threshold
    snr = cfg.kalman_snr_entry
    return f"_LB{lb}_TH{th}_SNR{snr}_{ts}"


def write_csv_with_metadata(
    df: pd.DataFrame,
    filepath: str,
    cfg: Config,
    label: str,
    run_timestamp: datetime,
    index: bool = True,
) -> None:
    """
    Write a CSV file with AI-ready commented metadata header.

    The header uses '#' comment lines so that standard CSV parsers
    (e.g., pd.read_csv(filepath, comment='#')) skip them automatically.
    """
    header_lines = [
        f"# ===========================================================",
        f"# Test Version:       V3_HurstKalman",
        f"# Logic ID:           V3_MeanReversion_HurstKalman",
        f"# Label:              {label}",
        f"# Execution Time:     {run_timestamp.strftime('%Y-%m-%d %H:%M:%S')}",
        f"# -----------------------------------------------------------",
        f"# Hurst Window:       {cfg.hurst_window}",
        f"# Hurst Threshold:    {cfg.hurst_threshold}",
        f"# Hurst Min Scale:    {cfg.hurst_min_scale}",
        f"# Hurst Max Scale:    {cfg.hurst_max_scale}",
        f"# Hurst Num Scales:   {cfg.hurst_num_scales}",
        f"# Kalman Q:           {cfg.kalman_Q}",
        f"# Kalman R:           {cfg.kalman_R}",
        f"# Kalman Adapt Win:   {cfg.kalman_adapt_window}",
        f"# Kalman SNR Entry:   {cfg.kalman_snr_entry}",
        f"# Kalman SNR Exit:    {cfg.kalman_snr_exit}",
        f"# Profit Take Mult:   {cfg.profit_take_vol_mult}",
        f"# Stop Loss Mult:     {cfg.stop_loss_vol_mult}",
        f"# Max Holding Bars:   {cfg.max_holding_bars}",
        f"# Vol Lookback:       {cfg.vol_lookback}",
        f"# Initial Capital:    {cfg.initial_capital}",
        f"# Risk Per Trade:     {cfg.risk_per_trade}",
        f"# Max Position Pct:   {cfg.max_position_pct}",
        f"# Max Positions:      {cfg.max_positions}",
        f"# Commission/Share:   {cfg.commission_per_share}",
        f"# Slippage BPS:       {cfg.slippage_bps}",
        f"# IS Fraction:        {cfg.is_fraction}",
        f"# Tickers:            {','.join(cfg.tickers)}",
        f"# Date Range:         {cfg.start_date} to {cfg.end_date}",
        f"# ===========================================================",
    ]
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        for line in header_lines:
            f.write(line + "\n")
        df.to_csv(f, index=index)
    print(f"    -> {filepath}")


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="V3: Hurst + Kalman Mean-Reversion")
    parser.add_argument("--tickers", nargs="+", default=None)
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--capital", type=float, default=100_000)
    parser.add_argument("--live", action="store_true", help="Use yfinance for data")
    parser.add_argument("--alpaca", action="store_true", help="Use Alpaca API for data (supports longer intraday history)")
    parser.add_argument("--interval", default="30m",
                        choices=["1d", "1h", "30m", "15m", "5m", "1m"],
                        help="Bar interval")
    parser.add_argument("--hurst-threshold", type=float, default=0.56,
                        help="Override Hurst threshold (default: scan in-sample)")
    parser.add_argument("--snr-entry", type=float, default=2.5,
                        help="Override Kalman SNR entry (default: scan in-sample)")
    parser.add_argument("--is-start", default=None, help="In-sample start date (YYYY-MM-DD)")
    parser.add_argument("--is-end", default=None, help="In-sample end date (YYYY-MM-DD)")
    parser.add_argument("--oos-start", default=None, help="Out-of-sample start date (YYYY-MM-DD)")
    parser.add_argument("--oos-end", default=None, help="Out-of-sample end date (YYYY-MM-DD)")
    parser.add_argument("--pct-split", action="store_true",
                        help="Use percentage-based split instead of date-based")
    args = parser.parse_args()

    cfg = Config()
    if args.tickers:
        cfg.tickers = args.tickers
    cfg.start_date = args.start
    cfg.end_date = args.end
    cfg.initial_capital = args.capital
    cfg.bars_per_year = 252  # default; overridden by apply_interval_defaults

    # Apply IS/OOS date overrides from CLI
    if args.is_start:  cfg.is_start = args.is_start
    if args.is_end:    cfg.is_end = args.is_end
    if args.oos_start: cfg.oos_start = args.oos_start
    if args.oos_end:   cfg.oos_end = args.oos_end
    if args.pct_split: cfg.use_date_split = False

    # When using date-based split, sync the download range to IS/OOS dates
    if cfg.use_date_split:
        # Pad start date by 1 year (365 days) to ensure we have enough history 
        # to compute the initial rolling Hurst window (up to 252 daily bars)
        padded_start = pd.to_datetime(cfg.is_start) - pd.Timedelta(days=365)
        cfg.start_date = padded_start.strftime("%Y-%m-%d")
        cfg.end_date = cfg.oos_end

    # Apply interval-specific bar scaling
    if args.interval != "1d" or True:   # always run to set bars_per_year
        apply_interval_defaults(cfg, args.interval)

    if args.interval != "1d" and not args.live:
        print("  WARNING: --interval requires --live to download real intraday data.")
        print("  Falling back to synthetic daily data for structure testing only.")

    print("=" * 60)
    print("  V3: HURST + KALMAN MEAN-REVERSION")
    print("  Two rules. No ML. In-sample fit → Out-of-sample test.")
    print("=" * 60)

    # ── Load data ──
    if args.alpaca:
        print(f"\n  Loading data via Alpaca API ({args.interval} bars)...")
        data = load_alpaca(cfg, interval=args.interval)
    elif args.live:
        print(f"\n  Loading live data via yfinance ({args.interval} bars)...")
        data = load_live(cfg, interval=args.interval)
    else:
        print(f"\n  Using synthetic data (add --live or --alpaca for real data)")
        data = generate_synthetic(cfg.tickers, n_days=1500)

    if not data:
        print("  No data loaded")
        return

    for t, df in data.items():
        print(f"  {t}: {len(df)} bars | ${df['Close'].iloc[0]:.2f} → ${df['Close'].iloc[-1]:.2f}")

    # ── Compute features ──
    print(f"\n  Computing Hurst + Kalman features...")
    features = compute_features(data, cfg)

    for t, feat in features.items():
        h = feat["hurst"].dropna()
        s = feat["snr"].dropna()
        mr_pct = (h < cfg.hurst_threshold).mean() * 100 if len(h) > 0 else 0
        print(f"  {t:>4}: H={h.iloc[-1]:.3f} (MR regime: {mr_pct:.0f}% of bars) | "
              f"SNR range: {s.min():.1f}–{s.max():.1f}")

    # ── Determine IS/OOS split ──
    common_idx = None
    for feat in features.values():
        idx = feat.dropna(subset=["hurst"]).index
        common_idx = idx if common_idx is None else common_idx.intersection(idx)
    common_dates = sorted(common_idx)
    n_total = len(common_dates)

    if cfg.use_date_split:
        # Date-based split
        is_start_dt = pd.Timestamp(cfg.is_start)
        is_end_dt   = pd.Timestamp(cfg.is_end)
        oos_start_dt = pd.Timestamp(cfg.oos_start)
        oos_end_dt   = pd.Timestamp(cfg.oos_end)
        is_dates  = [d for d in common_dates if is_start_dt <= d <= is_end_dt]
        oos_dates = [d for d in common_dates if oos_start_dt <= d <= oos_end_dt]
        # Find index positions within common_dates
        n_is = len(is_dates)
        # IS runs from index 0..n_is, OOS from n_is..n_is+n_oos
        # Rebuild common_dates to only include IS + OOS dates in order
        common_dates = is_dates + oos_dates
        n_total = len(common_dates)
        n_oos = n_total - n_is
        # Re-index features to only include these dates
        for ticker in features:
            features[ticker] = features[ticker].loc[features[ticker].index.isin(set(common_dates))]
        for ticker in data:
            data[ticker] = data[ticker].loc[data[ticker].index.isin(set(common_dates))]
        print(f"\n  Split mode:       DATE-BASED")
        print(f"  IS period:        {cfg.is_start} → {cfg.is_end}")
        print(f"  OOS period:       {cfg.oos_start} → {cfg.oos_end}")
    else:
        # Percentage-based split (fallback)
        n_is = int(n_total * cfg.is_fraction)
        n_oos = n_total - n_is
        print(f"\n  Split mode:       PERCENTAGE ({cfg.is_fraction*100:.0f}% IS)")

    print(f"  Total bars:       {n_total}")
    print(f"  In-sample:        {n_is} ({common_dates[0].date()} → {common_dates[n_is-1].date()})")
    print(f"  Out-of-sample:    {n_oos} ({common_dates[n_is].date()} → {common_dates[-1].date()})")

    # ════════════════════════════════════════════════════════════
    # IN-SAMPLE: Parameter scan (if not overridden)
    # ════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"  IN-SAMPLE PARAMETER SCAN")
    print(f"{'='*60}")

    if args.hurst_threshold and args.snr_entry:
        # User supplied parameters, skip scan
        best_h_thresh = args.hurst_threshold
        best_snr = args.snr_entry
        print(f"  Using supplied params: H<{best_h_thresh}, SNR>{best_snr}")
    else:
        # Scan over Hurst threshold and SNR entry
        hurst_values = [0.45, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58]
        snr_values = [0.8, 1.0, 1.5, 2.0, 2.5]

        best_sharpe = -999
        best_h_thresh = 0.52
        best_snr = 1.5
        scan_results = []

        print(f"  Scanning: {len(hurst_values)} × {len(snr_values)} = {len(hurst_values)*len(snr_values)} combinations\n")
        print(f"  {'H_thresh':>8} {'SNR':>5} │ {'Trades':>6} {'WR':>6} {'PF':>6} {'Sharpe':>7} {'Return':>8} {'MaxDD':>8}")
        print(f"  {'─'*8} {'─'*5} │ {'─'*6} {'─'*6} {'─'*6} {'─'*7} {'─'*8} {'─'*8}")

        for h_thresh in hurst_values:
            for snr_entry in snr_values:
                test_cfg = Config()
                test_cfg.__dict__.update(cfg.__dict__)
                test_cfg.hurst_threshold = h_thresh
                test_cfg.kalman_snr_entry = snr_entry

                result = run_strategy(
                    data, features, test_cfg,
                    start_idx=0, end_idx=n_is,
                    label=f"IS H<{h_thresh} SNR>{snr_entry}",
                    bars_per_year=cfg.bars_per_year,
                )
                m = result["metrics"]
                if not m or m["n_trades"] < 5:
                    print(f"  {h_thresh:>8.2f} {snr_entry:>5.1f} │ {'<5 trades':>6}")
                    continue

                print(f"  {h_thresh:>8.2f} {snr_entry:>5.1f} │ "
                      f"{m['n_trades']:>6d} {m['win_rate']*100:>5.1f}% "
                      f"{m['profit_factor']:>6.2f} {m['sharpe']:>7.3f} "
                      f"{m['total_return']*100:>7.2f}% {m['max_dd']*100:>7.2f}%")

                scan_results.append((h_thresh, snr_entry, m))

                if m["sharpe"] > best_sharpe and m["n_trades"] >= 10:
                    best_sharpe = m["sharpe"]
                    best_h_thresh = h_thresh
                    best_snr = snr_entry

    if 'best_sharpe' in locals():
        print(f"\n  ★ Best in-sample: H < {best_h_thresh}, SNR > {best_snr} (Sharpe: {best_sharpe:.3f})")
    else:
        print(f"\n  ★ Running with locked parameters: H < {best_h_thresh}, SNR > {best_snr}")

    # ════════════════════════════════════════════════════════════
    # IN-SAMPLE: Run with best parameters
    # ════════════════════════════════════════════════════════════
    cfg.hurst_threshold = best_h_thresh
    cfg.kalman_snr_entry = best_snr

    print(f"\n{'='*60}")
    print(f"  IN-SAMPLE RESULTS (H < {best_h_thresh}, SNR > {best_snr})")
    print(f"{'='*60}")

    is_result = run_strategy(data, features, cfg, 0, n_is, "IN-SAMPLE",
                             bars_per_year=cfg.bars_per_year)
    print_metrics(is_result["metrics"])

    # ════════════════════════════════════════════════════════════
    # SELECT TOP 10 TICKERS FOR OOS (by lowest avg Hurst in IS)
    # ════════════════════════════════════════════════════════════
    oos_n_assets = 10
    is_dates_set = set(common_dates[:n_is])
    ticker_avg_hurst = {}
    for ticker, feat in features.items():
        is_hurst = feat.loc[feat.index.isin(is_dates_set), "hurst"].dropna()
        if len(is_hurst) > 0:
            ticker_avg_hurst[ticker] = is_hurst.mean()
    ranked = sorted(ticker_avg_hurst.items(), key=lambda x: x[1])
    top_tickers = [t for t, _ in ranked[:oos_n_assets]]

    print(f"\n  Top {oos_n_assets} tickers for OOS (lowest avg Hurst in IS):")
    for t, h in ranked[:oos_n_assets]:
        print(f"    {t:>5}: avg H = {h:.4f}")

    oos_features = {t: features[t] for t in top_tickers if t in features}
    oos_data = {t: data[t] for t in top_tickers if t in data}

    # ════════════════════════════════════════════════════════════
    # OUT-OF-SAMPLE: Locked parameters
    # ════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"  OUT-OF-SAMPLE RESULTS (parameters locked, top {oos_n_assets} assets)")
    print(f"{'='*60}")

    oos_result = run_strategy(oos_data, oos_features, cfg, n_is, n_total, "OUT-OF-SAMPLE",
                              bars_per_year=cfg.bars_per_year)
    print_metrics(oos_result["metrics"])

    # ════════════════════════════════════════════════════════════
    # COMPARISON
    # ════════════════════════════════════════════════════════════
    is_m = is_result["metrics"]
    oos_m = oos_result["metrics"]

    if is_m and oos_m:
        print(f"\n{'='*60}")
        print(f"  IS vs OOS COMPARISON")
        print(f"{'='*60}")
        print(f"  {'Metric':<20} {'In-Sample':>12} {'Out-of-Sample':>14} {'Decay':>8}")
        print(f"  {'─'*56}")
        for key, fmt, mult in [
            ("sharpe", "{:.3f}", 1), ("win_rate", "{:.1f}%", 100),
            ("profit_factor", "{:.3f}", 1), ("total_return", "{:.2f}%", 100),
            ("max_dd", "{:.2f}%", 100), ("n_trades", "{:.0f}", 1),
            ("avg_hold_bars", "{:.1f}", 1),
        ]:
            iv = is_m.get(key, 0) * mult
            ov = oos_m.get(key, 0) * mult
            if iv != 0:
                decay = f"{(1 - ov/iv)*100:+.0f}%" if iv != 0 else "N/A"
            else:
                decay = "N/A"
            print(f"  {key:<20} {fmt.format(iv):>12} {fmt.format(ov):>14} {decay:>8}")

        # Quality assessment
        print(f"\n  VERDICT: ", end="")
        oos_sharpe = oos_m.get("sharpe", 0)
        oos_pf = oos_m.get("profit_factor", 0)
        if oos_sharpe > 0.3 and oos_pf > 1.1:
            print("✓ OOS performance holds — strategy has real edge")
        elif oos_sharpe > 0 and oos_pf > 1.0:
            print("~ OOS is positive but weak — edge exists, needs refinement")
        else:
            print("✗ OOS degradation — in-sample parameters may be overfit")

    # ════════════════════════════════════════════════════════════
    # SAVE RESULTS (dynamic naming + metadata headers)
    # ════════════════════════════════════════════════════════════
    run_ts = datetime.now()
    suffix = generate_file_suffix(cfg, run_ts)

    is_file = f"IS_Results{suffix}.csv"
    oos_file = f"OOS_Results{suffix}.csv"
    trades_file = f"OOS_Trades{suffix}.csv"
    tearsheet_file = f"Tearsheet{suffix}.html"

    print(f"\n  Saving results...")

    # In-sample equity
    write_csv_with_metadata(
        is_result["equity_curve"].to_frame(name="equity"),
        is_file, cfg, "IN-SAMPLE", run_ts,
    )

    # Out-of-sample equity
    write_csv_with_metadata(
        oos_result["equity_curve"].to_frame(name="equity"),
        oos_file, cfg, "OUT-OF-SAMPLE", run_ts,
    )

    # Trade log
    if oos_result["trades"]:
        tl = pd.DataFrame([{
            "ticker": t.ticker, "entry": t.entry_date, "exit": t.exit_date,
            "dir": t.direction, "entry_price": t.entry_price,
            "exit_price": t.exit_price, "pnl_pct": t.pnl_pct,
            "barrier": t.barrier, "hurst": t.entry_hurst,
            "snr": t.entry_snr, "bars": t.holding_bars,
        } for t in oos_result["trades"]])
        write_csv_with_metadata(
            tl, trades_file, cfg, "OOS-TRADE-LOG", run_ts, index=False,
        )

    # ── QuantStats Tearsheet ──
    print(f"\n  Generating QuantStats tearsheet...")
    try:
        qs.extend_pandas()

        # Strategy returns (resampled to daily for accurate QuantStats metrics)
        oos_eq = oos_result["equity_curve"]
        daily_eq = oos_eq.resample('D').last().dropna()
        strat_returns = daily_eq.pct_change().dropna().replace([np.inf, -np.inf], 0)
        strat_returns.index = pd.to_datetime(strat_returns.index)
        strat_returns = strat_returns[~strat_returns.index.duplicated(keep="first")]

        # Benchmark: equally-weighted buy-and-hold of the same tickers
        bench_prices = []
        for ticker, pdf in oos_data.items():
            if len(pdf) > 0:
                pdf_daily = pdf["Close"].resample('D').last().dropna()
                bench_prices.append(pdf_daily / pdf_daily.iloc[0])  # normalize to 1
        
        if bench_prices:
            bench_eq = pd.concat(bench_prices, axis=1).mean(axis=1)
            # Filter benchmark to match strategy dates
            bench_eq = bench_eq[bench_eq.index.isin(daily_eq.index)]
            bench_returns = bench_eq.pct_change().dropna().replace([np.inf, -np.inf], 0)
            bench_returns.index = pd.to_datetime(bench_returns.index)
            bench_returns = bench_returns[~bench_returns.index.duplicated(keep="first")]
        else:
            bench_returns = None

        qs.reports.html(
            strat_returns,
            benchmark=bench_returns,
            output=tearsheet_file,
            title=f"V3 Hurst+Kalman OOS  |  H<{cfg.hurst_threshold}  SNR>{cfg.kalman_snr_entry}",
        )
        print(f"    → {tearsheet_file}")
    except Exception as e:
        print(f"  ⚠ Tearsheet generation failed: {e}")

    print(f"\n{'='*60}")
    print(f"  DONE — Files saved:")
    print(f"    {is_file}")
    print(f"    {oos_file}")
    print(f"    {trades_file}")
    print(f"    {tearsheet_file}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
