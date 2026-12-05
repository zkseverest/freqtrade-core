"""
Ветка FeatureSources: ФИНАЛЬНЫЙ тест — направленный эдж признаков ВНУТРИ фаз рынка.

Гипотеза: внешние фичи (positioning+cross_market) могут нести направление УСЛОВНО на режим —
работать в тренде вверх / вниз / боковике по-разному. Разбиваем историю на короткие фазы
(efficiency-ratio 48h + знак 2-дневного движения; фазы = серии одного лейбла, обычно ≤неделя),
меряем IC(feat, fwd_ret_H) ВНУТРИ каждого режима, пулингом 6 пар, IS 2025 + OOS 2026H1.
Если НИ в одном режиме нет фичи со стабильным (знак IS==OOS, |IC|≥THR) эджем → ветка закрывается.

Режим (lookahead-safe, все past-only):
  ER48 = |close−close[48]| / Σ|Δclose|(48)  — efficiency ratio [0,1]: высокий=тренд, низкий=чоп.
  SIDE если ER<0.30; иначе UP/DOWN по знаку (close−close[48]).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_regime_conditional
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.cli import _mix_positioning, _mix_cross_market
from feature_lab.features.positioning import build as pos_build
from feature_lab.features.cross_market import build as xm_build

U = "/home/dev/trade/user-data-ai"
EXT = f"{U}/data/binance/external"
MI = f"{EXT}/market_indices.feather"
PAIRS = ["ETH", "DOT", "BCH", "SOL", "SUI", "XRP"]
H = 6
THR = 0.03
ER_W, ER_THR = 48, 0.30
IS = ("2025-01-01", "2026-01-01")
OOS = ("2026-01-01", "2026-05-28")
EPS = 1e-9


def _atr_pct(df, period=14):
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period // 2).mean() / (c + EPS)


def _regime(close: pd.Series) -> pd.Series:
    net = (close - close.shift(ER_W)).abs()
    path = close.diff().abs().rolling(ER_W).sum()
    er = net / (path + EPS)
    direction = np.sign(close - close.shift(ER_W))
    reg = np.where(er < ER_THR, "SIDE", np.where(direction > 0, "UP", "DOWN"))
    reg = pd.Series(reg, index=close.index, dtype=object)
    reg[er.isna() | direction.isna()] = None
    return reg


def _phase_len(reg: pd.Series) -> float:
    r = reg.dropna()
    if r.empty:
        return 0.0
    grp = (r != r.shift()).cumsum()
    return float(r.groupby(grp).size().mean())


def main():
    frames = []
    plens = []
    for base in PAIRS:
        pair = f"{base}/USDT:USDT"
        df = load_feather(U, "binance", pair, "1h", "futures", "20240101-20260630")
        cfg = {"pair": pair, "userdata_dir": U, "exchange": "binance"}
        _mix_positioning(df, EXT, cfg)
        _mix_cross_market(df, MI, cfg)
        F = pd.concat([pos_build(df).add_prefix("pos__"),
                       xm_build(df).add_prefix("xm__")], axis=1).replace([np.inf, -np.inf], np.nan)
        close = df["close"]
        reg = _regime(close)
        plens.append(_phase_len(reg))
        fwd = np.log(close.shift(-H) / close)
        idx = df.index
        per = pd.Series(np.where(
            (idx >= pd.Timestamp(IS[0], tz="UTC")) & (idx < pd.Timestamp(IS[1], tz="UTC")), "IS",
            np.where((idx >= pd.Timestamp(OOS[0], tz="UTC")) & (idx < pd.Timestamp(OOS[1], tz="UTC")),
                     "OOS", None)), index=idx, dtype=object)
        blk = F.copy()
        blk["_reg"], blk["_fwd"], blk["_per"] = reg.values, fwd.values, per.values
        frames.append(blk)

    P = pd.concat(frames, ignore_index=True)
    feats = [c for c in P.columns if not c.startswith("_")]
    print(f"\n{'='*90}\nФазовый тест (H={H}, ER{ER_W}≥{ER_THR}). Ср. длина фазы: "
          f"{np.mean(plens):.1f}h (≤неделя={'да' if np.mean(plens)<=168 else 'НЕТ'})\n{'='*90}")

    # распределение режимов + санити базового fwd по режиму
    for reg in ("UP", "DOWN", "SIDE"):
        sub = P[(P["_reg"] == reg) & (P["_per"] == "OOS")]
        print(f"  {reg:5}: OOS баров={len(sub):6d}, базовый mean fwd_{H}={sub['_fwd'].mean()*1e4:+.1f}бп")

    def ic(sub, c):
        d = sub[[c, "_fwd"]].dropna()
        return float(d[c].rank().corr(d["_fwd"].rank())) if len(d) >= 100 else np.nan

    any_edge = []
    for reg in ("UP", "DOWN", "SIDE"):
        s_is = P[(P["_reg"] == reg) & (P["_per"] == "IS")]
        s_oos = P[(P["_reg"] == reg) & (P["_per"] == "OOS")]
        rows = []
        for c in feats:
            i_is, i_oos = ic(s_is, c), ic(s_oos, c)
            stable = (not np.isnan(i_is) and not np.isnan(i_oos)
                      and np.sign(i_is) == np.sign(i_oos)
                      and abs(i_is) >= THR and abs(i_oos) >= THR)
            rows.append((c, i_is, i_oos, stable))
        R = pd.DataFrame(rows, columns=["feat", "IS", "OOS", "stable"]).sort_values(
            "OOS", key=lambda s: s.abs(), ascending=False)
        st = R[R["stable"]]
        print(f"\n=== Режим {reg} === (стабильных фич: {len(st)}/{len(feats)})")
        print("  топ-6 по |OOS IC|:")
        print(R.head(6).to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
        if len(st):
            any_edge.append((reg, st))

    print(f"\n{'='*90}")
    if not any_edge:
        print("ИТОГ: НИ в одном режиме нет фичи со стабильным (IS↔OOS) направленным эджем.")
    else:
        print("ИТОГ: стабильные кандидаты по режимам (проверить перенос/money отдельно):")
        for reg, st in any_edge:
            print(f"  {reg}: " + ", ".join(f"{r.feat}({r.OOS:+.3f})" for r in st.itertuples()))


if __name__ == "__main__":
    main()
