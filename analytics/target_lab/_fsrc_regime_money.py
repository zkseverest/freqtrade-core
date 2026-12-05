"""
Ветка FeatureSources: money/DA-тест РЕЖИМ-УСЛОВНОЙ positioning-стратегии.

Выжившие ANCHOR внутрирежимные сигналы (из _fsrc_regime_anchor): в DOWN шорт при высоком LSR/OI
(толпа в лонге/тяжёлые позиции → капитуляция вниз), в UP лонг при высоком накопленном funding
(carry-продолжение). Проверяем: даёт ли этот условный эдж ДЕНЬГИ нетто костов (naive-IC убил rel_str).

Правило на сигнал-баре: режим==R И |z(feat)|≥THR → pos = ic_sign·sign(z); держим H, PnL = pos·fwd.
Трейлинг-z(168) фичи (lookahead-safe). Косты round-trip 0/6/12 б.п. Пулинг 6 пар, IS 2025 / OOS 2026H1.

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_regime_money
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.cli import _mix_positioning, _mix_cross_market
from feature_lab.features.positioning import build as pos_build

U = "/home/dev/trade/user-data-ai"
EXT = f"{U}/data/binance/external"
MI = f"{EXT}/market_indices.feather"
PAIRS = ["ETH", "DOT", "BCH", "SOL", "SUI", "XRP"]
H, THR, ER_W, ER_THR = 6, 1.0, 48, 0.30
COSTS = [0.0, 6.0, 12.0]
IS = ("2025-01-01", "2026-01-01")
OOS = ("2026-01-01", "2026-05-28")
EPS = 1e-9
# (фича из pos_build, режим, знак IC)
CANDS = [
    ("lsr_global", "DOWN", -1), ("oi_z_100", "DOWN", -1), ("oi_chg_24", "DOWN", -1),
    ("fund_x_oi", "DOWN", -1), ("fund_cum_72", "UP", +1), ("oi_price_div_6", "UP", +1),
]


def _regime(close):
    net = (close - close.shift(ER_W)).abs()
    path = close.diff().abs().rolling(ER_W).sum()
    er = net / (path + EPS)
    d = np.sign(close - close.shift(ER_W))
    reg = np.where(er < ER_THR, "SIDE", np.where(d > 0, "UP", "DOWN"))
    reg = pd.Series(reg, index=close.index, dtype=object)
    reg[er.isna() | d.isna()] = None
    return reg


def _tz(s, w=168):
    return (s - s.rolling(w, min_periods=w // 2).mean()) / (s.rolling(w, min_periods=w // 2).std() + EPS)


def _load(base):
    pair = f"{base}/USDT:USDT"
    df = load_feather(U, "binance", pair, "1h", "futures", "20240101-20260630")
    cfg = {"pair": pair, "userdata_dir": U, "exchange": "binance"}
    _mix_positioning(df, EXT, cfg)
    _mix_cross_market(df, MI, cfg)
    F = pos_build(df)
    F["_reg"] = _regime(df["close"]).values
    F["_fwd"] = (df["close"].shift(-H) / df["close"] - 1.0).values
    idx = df.index
    F["_per"] = np.where((idx >= pd.Timestamp(IS[0], tz="UTC")) & (idx < pd.Timestamp(IS[1], tz="UTC")), "IS",
                         np.where((idx >= pd.Timestamp(OOS[0], tz="UTC")) & (idx < pd.Timestamp(OOS[1], tz="UTC")),
                                  "OOS", None))
    return F


def _trades(F, feat, reg, sgn):
    z = _tz(F[feat])
    sig = (F["_reg"] == reg) & (z.abs() >= THR) & F["_fwd"].notna()
    d = pd.DataFrame({"z": z, "fwd": F["_fwd"], "per": F["_per"]})[sig].copy()
    d["ret_bps"] = (sgn * np.sign(d["z"])) * d["fwd"] * 1e4
    return d


def _stat(t, c):
    if len(t) == 0:
        return None
    net = t["ret_bps"] - c
    return len(t), float((t["ret_bps"] > 0).mean()) * 100, float(t["ret_bps"].mean()), float(net.mean()), float(net.sum())


def main():
    data = {b: _load(b) for b in PAIRS}
    print(f"\n{'='*84}\nMoney-тест режим-условной positioning-стратегии (H={H}, |z|≥{THR}, пул 6 пар)\n{'='*84}")
    combined = {"IS": [], "OOS": []}
    for feat, reg, sgn in CANDS:
        allt = pd.concat([_trades(data[b], feat, reg, sgn) for b in PAIRS])
        print(f"\n--- {feat} @ {reg} (dir={'+' if sgn>0 else '−'}sign·z) ---")
        print(f"   {'период':>10} {'N':>5} {'WR%':>6} {'gross':>8} {'net@6':>8} {'net@12':>8}")
        for per in ("IS", "OOS"):
            sub = allt[allt["per"] == per]
            combined[per].append(sub)
            s0 = _stat(sub, 0); s6 = _stat(sub, 6); s12 = _stat(sub, 12)
            if s0:
                print(f"   {per:>10} {s0[0]:>5} {s0[1]:>6.1f} {s0[2]:>8.2f} {s6[3]:>8.2f} {s12[3]:>8.2f}")
    print(f"\n{'='*84}\nКОМБИНИРОВАННО (все правила вместе, пул):")
    print(f"   {'период':>10} {'N':>5} {'WR%':>6} {'gross':>8} {'net@6':>8} {'net@12':>8} {'net_total@12':>13}")
    for per in ("IS", "OOS"):
        allc = pd.concat(combined[per])
        s0 = _stat(allc, 0); s6 = _stat(allc, 6); s12 = _stat(allc, 12)
        print(f"   {per:>10} {s0[0]:>5} {s0[1]:>6.1f} {s0[2]:>8.2f} {s6[3]:>8.2f} {s12[3]:>8.2f} {s12[4]:>13.0f}")


if __name__ == "__main__":
    main()
