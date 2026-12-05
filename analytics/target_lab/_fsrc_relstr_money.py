"""
Ветка FeatureSources: money/DA-тест выжившего сигнала rel_str (cross-sectional reversal).

Сигнал (из скрина коротких признаков): rel_str_w = (ret_pair_w − ret_basket_w)/(ATR·√w) — negative IC =
mean-reversion. Правило: на экстремуме |rel_str|>THR входим ПРОТИВ (fade): dir=−sign(rel_str), держим H.
Проверяем: DA (win rate) и ДЕНЬГИ нетто костов — переживает ли IC~0.04 транзакционные издержки.

Кандидаты (лучший H из скрина): rel_str_3 @ H=2, rel_str_2 @ H=3. Пары: ETH+DOT/BCH/SOL/SUI/XRP,
пулинг (cross-sectional сигнал → портфельно). Косты round-trip: 0 / 6 / 12 б.п. (taker+слиппедж).
Вход/выход по close бара (rel_str известен на close t, без lookahead). IS 2025 / OOS 2026H1.

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_relstr_money
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.cli import _mix_positioning, _mix_cross_market

U = "/home/dev/trade/user-data-ai"
EXT = f"{U}/data/binance/external"
MI = f"{EXT}/market_indices.feather"
PAIRS = ["ETH", "DOT", "BCH", "SOL", "SUI", "XRP"]
THR = 1.0                       # порог экстремума |rel_str| (÷ATR·√w единицы)
COSTS = [0.0, 6.0, 12.0]        # round-trip б.п.
IS = ("2025-01-01", "2026-01-01")
OOS = ("2026-01-01", "2026-05-28")
EPS = 1e-9
# кандидаты: (имя, окно w, горизонт удержания H)
CANDS = [("rel_str_3", 3, 2), ("rel_str_2", 2, 3)]


def _atr_pct(df, period=14):
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period // 2).mean() / (c + EPS)


def _rel(df, w):
    col = f"xm_basket_ret_{w}"
    if col not in df.columns:
        return None
    atrp = _atr_pct(df)
    return ((df["close"].pct_change(w) - df[col]) / (atrp * np.sqrt(w) + EPS)).clip(-6, 6)


def _load(base):
    pair = f"{base}/USDT:USDT"
    df = load_feather(U, "binance", pair, "1h", "futures", "20240101-20260630")
    cfg = {"pair": pair, "userdata_dir": U, "exchange": "binance"}
    _mix_positioning(df, EXT, cfg)
    _mix_cross_market(df, MI, cfg)
    return df


def _trades(df, w, H):
    """Возвращает DataFrame сделок: date, ret_bps (dir-adjusted gross, б.п.)."""
    rel = _rel(df, w)
    if rel is None:
        return pd.DataFrame()
    close = df["close"]
    fwd = close.shift(-H) / close - 1.0            # forward return за H
    sig = rel.abs() >= THR
    d = pd.DataFrame({"rel": rel, "fwd": fwd}, index=df.index)[sig & fwd.notna()].copy()
    d["dir"] = -np.sign(d["rel"])                  # fade
    d["ret_bps"] = d["dir"] * d["fwd"] * 1e4
    return d


def _stats(trades: pd.DataFrame, cost: float) -> dict:
    if len(trades) == 0:
        return {"n": 0}
    net = trades["ret_bps"] - cost
    return {"n": len(trades), "wr": float((trades["ret_bps"] > 0).mean()),
            "gross": float(trades["ret_bps"].mean()), "net": float(net.mean()),
            "net_sum": float(net.sum()), "net_med": float(net.median())}


def main():
    data = {b: _load(b) for b in PAIRS}
    for name, w, H in CANDS:
        print(f"\n{'='*82}\n{name}  (окно w={w}, удержание H={H}h, порог |rel|≥{THR}, fade)\n{'='*82}")
        for pname, (a, b) in [("IS 2025", IS), ("OOS 2026H1", OOS)]:
            pooled = []
            per_pair = []
            for base in PAIRS:
                df = data[base]
                idx = df.index
                pm = (idx >= pd.Timestamp(a, tz="UTC")) & (idx < pd.Timestamp(b, tz="UTC"))
                t = _trades(df, w, H)
                t = t[t.index.isin(idx[pm])]
                if len(t):
                    pooled.append(t)
                    s = _stats(t, 12.0)
                    per_pair.append((base, s["n"], s["wr"], s["gross"], s["net"]))
            if not pooled:
                print(f"  {pname}: нет сделок"); continue
            allt = pd.concat(pooled)
            print(f"\n  --- {pname} (пулинг {len(PAIRS)} пар) ---")
            print(f"  {'cost_bps':>8} {'N':>5} {'WR%':>6} {'gross_bps':>10} {'net_bps/trade':>14} {'net_total_bps':>14}")
            for c in COSTS:
                s = _stats(allt, c)
                print(f"  {c:>8.0f} {s['n']:>5} {100*s['wr']:>6.1f} {s['gross']:>10.2f} "
                      f"{s['net']:>14.2f} {s['net_sum']:>14.0f}")
            print(f"  per-pair (cost=12бп): " +
                  " | ".join(f"{p}:n{n},wr{100*wr:.0f},net{net:+.1f}"
                             for p, n, wr, g, net in per_pair))


if __name__ == "__main__":
    main()
