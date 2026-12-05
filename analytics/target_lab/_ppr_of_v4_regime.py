"""
PPR × Orderflow — Ф4: режим-условная подпись (H3), спецификация §5.2 журнала
PPR_Orderflow_MetaLabeling_Research_2026-07.md.

Переиспользует события v2 (24 фичи, runs/ppr_of_v2_events_*.csv). Режим на C2 — конвенция проекта
(_fsrc_regime_conditional.py): ER48 = |close−close[48]|/Σ|Δclose|(48); SIDE если ER<0.30,
иначе UP/DOWN по знаку хода. Решение на close[C2] → close[t] известен, lookahead-safe.

Тесты:
  1) основной (H3): AUC внутри TREND (UP+DOWN) и внутри SIDE, гейт §2 (|dev|>=0.05, знак 4/4 ячейки);
  2) вторичный (эксплоративный): WITH-trend vs COUNTER-trend относительно стороны сделки (SIDE исключён).

Запуск: python3 analytics/target_lab/_ppr_of_v4_regime.py
Выход: runs/ppr_of_v4_auc.csv + stdout-сводка.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path("/home/dev/trade")
RUNS = ROOT / "analytics" / "target_lab" / "runs"
OHLCV_DIR = ROOT / "user_data" / "data" / "binance" / "futures"

ER_W, ER_THR = 48, 0.30
EPS = 1e-12
IS_LO, IS_HI, OOS_HI = "2025-01-01", "2026-01-01", "2026-07-01"
META_COLS = ("date", "label", "abs_ret_c2_atr", "atr_pct", "regime", "period", "cond")


def regime_series(pair: str) -> pd.Series:
    """Режим UP/DOWN/SIDE на каждом 1h-баре (индекс — date бара)."""
    df = pd.read_feather(OHLCV_DIR / f"{pair}_USDT_USDT-1h-futures.feather").sort_values("date")
    close = df["close"].reset_index(drop=True)
    net = (close - close.shift(ER_W)).abs()
    path = close.diff().abs().rolling(ER_W).sum()
    er = net / (path + EPS)
    direction = np.sign(close - close.shift(ER_W))
    reg = np.where(er < ER_THR, "SIDE", np.where(direction > 0, "UP", "DOWN"))
    out = pd.Series(reg, index=pd.to_datetime(df["date"].values), dtype=object)
    out[(er.isna() | direction.isna()).values] = None
    return out


def auc_mw(x: np.ndarray, y: np.ndarray) -> tuple[float, int, int]:
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 < 10 or n0 < 10:
        return np.nan, n1, n0
    u = mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided").statistic
    return float(u / (n1 * n0)), n1, n0


def main() -> None:
    events: dict[tuple[str, str], pd.DataFrame] = {}
    for pair in ["ETH", "SOL"]:
        reg = regime_series(pair)
        for side in ["long", "short"]:
            ev = pd.read_csv(RUNS / f"ppr_of_v2_events_{pair}_{side}.csv", parse_dates=["date"])
            ev = ev[ev["label"] >= 0].copy()
            ev["regime"] = reg.reindex(pd.to_datetime(ev["date"].values)).values
            ev["period"] = np.where(ev["date"] < IS_HI, "IS", "OOS")
            ev = ev[(ev["date"] >= IS_LO) & (ev["date"] < OOS_HI) & ev["regime"].notna()]
            events[(pair, side)] = ev

    feat_cols = [c for c in next(iter(events.values())).columns if c not in META_COLS]

    # схемы кондиционирования: основной H3 (TREND/SIDE) + вторичный (WITH/COUNTER, SIDE исключён)
    def cond_h3(ev: pd.DataFrame, side: str) -> pd.Series:
        return pd.Series(np.where(ev["regime"] == "SIDE", "SIDE", "TREND"), index=ev.index)

    def cond_wc(ev: pd.DataFrame, side: str) -> pd.Series:
        with_dir = "UP" if side == "long" else "DOWN"
        out = pd.Series(np.where(ev["regime"] == with_dir, "WITH", "COUNTER"), index=ev.index)
        out[ev["regime"] == "SIDE"] = None
        return out

    results = []
    for scheme, cond_fn in [("H3", cond_h3), ("WC", cond_wc)]:
        for (pair, side), ev in events.items():
            ev = ev.copy()
            ev["cond"] = cond_fn(ev, side)
            ev = ev[ev["cond"].notna()]
            for cond_val, sub_c in ev.groupby("cond"):
                for period, sub in sub_c.groupby("period"):
                    y = sub["label"].values
                    for fc in feat_cols:
                        a, n1, n0 = auc_mw(sub[fc].values.astype(float), y)
                        results.append({"scheme": scheme, "cond": cond_val, "side": side,
                                        "pair": pair, "period": period, "feature": fc,
                                        "auc": a, "n_succ": n1, "n_fail": n0})

    res = pd.DataFrame(results)
    res.to_csv(RUNS / "ppr_of_v4_auc.csv", index=False)

    # сводка: гейт §2 внутри режима (знак 4/4 ячейки пара×период + |dev|>=0.05)
    for scheme in ["H3", "WC"]:
        for cond_val in sorted(res.loc[res["scheme"] == scheme, "cond"].unique()):
            r = res[(res["scheme"] == scheme) & (res["cond"] == cond_val)]
            ns = r.groupby(["side", "pair", "period"])[["n_succ", "n_fail"]].first()
            print(f"\n===== {scheme} / {cond_val} — размеры групп =====")
            print(ns.to_string())
            for side in ["long", "short"]:
                piv = r[r["side"] == side].pivot_table(
                    index="feature", columns=["pair", "period"], values="auc")
                piv.columns = [f"{p}_{q}" for p, q in piv.columns]
                dev = piv - 0.5
                piv["min_abs_dev"] = dev.abs().min(axis=1)
                piv["sign_agree"] = (np.sign(dev).nunique(axis=1) == 1) & dev.notna().all(axis=1)
                piv["PASS"] = piv["sign_agree"] & (piv["min_abs_dev"] >= 0.05)
                top = piv.sort_values(["PASS", "min_abs_dev"], ascending=False).head(8)
                print(f"\n--- {scheme}/{cond_val}/{side.upper()} (топ-8 по гейту) ---")
                print(top.round(3).to_string())
                n_pass = int(piv["PASS"].sum())
                print(f"PASS: {n_pass} из {len(piv)}")


if __name__ == "__main__":
    main()
