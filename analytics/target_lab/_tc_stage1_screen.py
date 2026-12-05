"""
TC Этап 1 — полный скрининг таргетов (5 пар портфеля, 1h, 2025).

Части:
  A. Предсказуемость regime_persistence (наивная автокорреляция reference→target)
     при ТРЁХ определениях режима × горизонтах h12/h24/h48 (вопросы Q4 + Q1):
       - binary   : sign(EMA20 − EMA50)
       - aligned  : +1 если close>EMA20>EMA50 и обе EMA растут; −1 зеркально; иначе 0
       - adx_gated: sign(EMA20−EMA50), но только где ADX(14)>25, иначе 0 (нет тренда)
     IC считается на барах, где режим ОПРЕДЕЛ�ён (≠0).
  B. Предсказуемость других таргетов (reference→target IC), h24:
       signed_abs_return (направленный T1-кандидат), sign_flip_rate (альт-T2 «чоп»).
  C. Ортогональность (Spearman между самими таргетами, h24, все бары):
       regime_persistence(binary) ↔ atr_ratio / forward_sharpe / signed_abs_return / sign_flip_rate.
     Главное: regime_persistence ↔ atr_ratio должна быть НИЗКОЙ (иначе дублирует DT-A).

Запуск: PYTHONPATH=analytics .venv/bin/python -m target_lab._tc_stage1_screen
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import pandas_ta as pta

from target_lab.core.data import load_feather
from target_lab.core.tests import information_coefficient
from target_lab.targets import atr_ratio, forward_sharpe, sign_flip_rate, signed_abs_return

USERDATA = "/home/dev/trade/user-data-ai"
PAIRS = ["XMR/USDT:USDT", "AAVE/USDT:USDT", "XRP/USDT:USDT", "ETH/USDT:USDT", "SUI/USDT:USDT"]
SHORT = {p: p.split("/")[0] for p in PAIRS}
HORIZONS = [12, 24, 48]
TIMERANGE = "20250101-20260101"


# ── определения режима ────────────────────────────────────────────────────────
def regime_binary(df: pd.DataFrame) -> np.ndarray:
    ef = df["close"].ewm(span=20, adjust=False).mean()
    es = df["close"].ewm(span=50, adjust=False).mean()
    return np.sign((ef - es).values)


def regime_aligned(df: pd.DataFrame) -> np.ndarray:
    c = df["close"]
    ef = c.ewm(span=20, adjust=False).mean()
    es = c.ewm(span=50, adjust=False).mean()
    ef_up = (ef - ef.shift(3)) > 0
    es_up = (es - es.shift(3)) > 0
    bull = (c > ef) & (ef > es) & ef_up & es_up
    bear = (c < ef) & (ef < es) & (~ef_up) & (~es_up)
    r = np.zeros(len(c))
    r[bull.values] = 1.0
    r[bear.values] = -1.0
    return r


def regime_adx_gated(df: pd.DataFrame) -> np.ndarray:
    ef = df["close"].ewm(span=20, adjust=False).mean()
    es = df["close"].ewm(span=50, adjust=False).mean()
    base = np.sign((ef - es).values)
    adx_df = pta.adx(df["high"], df["low"], df["close"], length=14)
    adx = adx_df.iloc[:, 0].values
    base[~(adx > 25)] = 0.0  # нет тренда → нет режима
    return base


REGIME_DEFS = {"binary": regime_binary, "aligned": regime_aligned, "adx_gated": regime_adx_gated}


def persist_future(regime: np.ndarray, H: int) -> np.ndarray:
    n = len(regime)
    out = np.full(n, np.nan)
    for t in range(n - H):
        cur = regime[t]
        if np.isnan(cur):
            continue
        fut = regime[t + 1 : t + 1 + H]
        if np.isnan(fut).any():
            continue
        out[t] = np.mean(fut == cur)
    return out


def persist_past(regime: np.ndarray, H: int) -> np.ndarray:
    n = len(regime)
    out = np.full(n, np.nan)
    for t in range(H, n):
        cur = regime[t]
        if np.isnan(cur):
            continue
        past = regime[t - H : t]
        if np.isnan(past).any():
            continue
        out[t] = np.mean(past == cur)
    return out


def _print_table(title: str, rows: dict, cols: list[str]) -> None:
    print(f"\n### {title}")
    print(f"{'pair':<8}" + "".join(f"{c:>11}" for c in cols))
    print("-" * (8 + 11 * len(cols)))
    for p in PAIRS:
        print(f"{SHORT[p]:<8}" + "".join(f"{rows[p][c]:>11.4f}" for c in cols))
    print("-" * (8 + 11 * len(cols)))
    print(f"{'MEDIAN':<8}" + "".join(f"{np.median([rows[p][c] for p in PAIRS]):>11.4f}" for c in cols))


def main() -> None:
    data = {p: load_feather(USERDATA, "binance", p, "1h", "futures", TIMERANGE) for p in PAIRS}

    # ── A. persistence × определение режима × горизонт ─────────────────────────
    print("\n" + "=" * 70)
    print("A. ПРЕДСКАЗУЕМОСТЬ regime_persistence (IC reference→future, режим≠0)")
    print("=" * 70)
    for defname, deffn in REGIME_DEFS.items():
        rows = {}
        for p in PAIRS:
            r = deffn(data[p])
            rec = {}
            for H in HORIZONS:
                tgt = persist_future(r, H)
                ref = persist_past(r, H)
                defined = pd.Series(r, index=data[p].index) != 0  # только бары с режимом
                t_s = pd.Series(tgt, index=data[p].index).where(defined.values)
                r_s = pd.Series(ref, index=data[p].index).where(defined.values)
                rec[f"h{H}"] = information_coefficient(r_s, t_s)
            rows[p] = rec
        _print_table(f"режим = {defname}", rows, [f"h{H}" for H in HORIZONS])

    # ── B. другие таргеты (reference→target IC), h24 ───────────────────────────
    print("\n" + "=" * 70)
    print("B. ПРЕДСКАЗУЕМОСТЬ других таргетов (IC reference→target, h24)")
    print("=" * 70)
    rowsB = {}
    for p in PAIRS:
        df = data[p]
        rec = {}
        sar_t = signed_abs_return.compute(df, horizon=24)
        sar_f = signed_abs_return.reference_feature(df)
        rec["signed_abs"] = information_coefficient(sar_f, sar_t)
        sfr_t = sign_flip_rate.compute(df, horizon=24)
        sfr_f = sign_flip_rate.reference_feature(df, horizon=24)
        rec["sign_flip"] = information_coefficient(sfr_f, sfr_t)
        rowsB[p] = rec
    _print_table("прочие таргеты", rowsB, ["signed_abs", "sign_flip"])

    # ── C. ортогональность таргетов (Spearman между таргетами, h24, все бары) ──
    print("\n" + "=" * 70)
    print("C. ОРТОГОНАЛЬНОСТЬ (Spearman между таргетами, h24) — низкая = диверсифицирует")
    print("=" * 70)
    rowsC = {}
    for p in PAIRS:
        df = data[p]
        rp = pd.Series(persist_future(regime_binary(df), 24), index=df.index)
        ar = atr_ratio.compute(df, atr_period=14, horizon=24)
        fs = forward_sharpe.compute(df, horizon=24)
        sar = signed_abs_return.compute(df, horizon=24)
        sfr = sign_flip_rate.compute(df, horizon=24)
        rowsC[p] = {
            "rp~atr": information_coefficient(rp, ar),
            "rp~fsharpe": information_coefficient(rp, fs),
            "rp~sgnabs": information_coefficient(rp, sar),
            "rp~flip": information_coefficient(rp, sfr),
        }
    _print_table("regime_persistence(binary) vs прочие", rowsC, ["rp~atr", "rp~fsharpe", "rp~sgnabs", "rp~flip"])


if __name__ == "__main__":
    main()
