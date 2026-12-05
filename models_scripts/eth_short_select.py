"""Отбор признаков КАСКАДНОЙ ветки short-only (ETH 1h) — обе стадии, с нуля.

Почему отдельный скрипт, а не переиспользование long-набора: у long-ветки набор Ур.2 достался
от Этапа 19 (плоская long-ветка), у short-ветки готового набора НЕТ. По замыслу раздельных
веток обе стадии обязаны отбираться нативно под свою сторону — иначе это не разделение.

Что считает (всё — только на short-гейт барах Ишимоку):
  A) `s2_features` — под МЕТА-метку (триплбарьер short: TP при low ≤ entry − tp·ATR,
     SL при high ≥ entry + sl·ATR, барьеры лидера sl 1.5 / tp 3.75, окно 24ч);
  B) `s1_features` — под таргет режим-головы `&-regime` (доля следующих 72 баров с тем же
     знаком EMA50−EMA200; формула 1:1 с движком).

Критерий в обоих случаях один и тот же (канон журнала): IC Спирмена раздельно 2024 и 2025,
знак обязан совпасть, `min|IC| ≥ shuffle-пол` (3 сида), 2026H1 НЕ участвует (holdout),
исключение загрязнённых признаков (DIRTY), мультиколлинеарность `|corr| > 0.9`.
Бюджеты: Ур.2 — 16 (как у long, для сопоставимости), Ур.1 — 15.

Запуск (в контейнере VPS-2): python3 /freqtrade/user_data/models/eth_short_select.py
Выход: `_long_s1/s2_features_short.json`, `_long_s1/s1_features_short.json` + CSV таблиц IC.
"""
from __future__ import annotations

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eth_long_s1_regime_select import (  # noqa: E402
    BUDGET, CORR_MAX, DATA, OUT_DIR, build_features, ic, ichimoku_gate_short, is_dirty,
    regime_label, shuffle_floor,
)

S2_BUDGET = 16
S1_BUDGET = BUDGET  # 15
META_H, SL_MULT, TP_MULT = 24, 1.5, 3.75


def atr_wilder(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def meta_outcome_short(df: pd.DataFrame, gate: pd.Series) -> np.ndarray:
    """Мета-метка SHORT в R — порт `_meta_outcome_label` движка (ветка gs[t])."""
    n = len(df)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    atr = atr_wilder(df).to_numpy(float)
    gs = gate.fillna(False).to_numpy(bool)
    rr = TP_MULT / SL_MULT
    lab = np.full(n, np.nan)
    for t in range(n - META_H):
        if not gs[t]:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        entry, risk = close[t], SL_MULT * a
        hi = high[t + 1: t + META_H + 1]
        lo = low[t + 1: t + META_H + 1]
        tp_hits = lo <= entry - TP_MULT * a          # шорт: цена ВНИЗ = профит
        sl_hits = hi >= entry + risk                 # шорт: цена ВВЕРХ = стоп
        tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else META_H + 1
        sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else META_H + 1
        if tp_i < sl_i:
            lab[t] = rr
        elif sl_i <= tp_i and sl_i <= META_H:
            lab[t] = -1.0
        else:
            lab[t] = float(np.clip((entry - close[t + META_H]) / risk, -1.0, rr))
    return lab


def select(X: pd.DataFrame, y: pd.Series, gate: pd.Series, budget: int, tag: str) -> list:
    """Единая процедура отбора: IC по годам → знак → пол → DIRTY → мультиколлинеарность."""
    per = {}
    for yr, a, b in (("2024", "2024-01-01", "2025-01-01"),
                     ("2025", "2025-01-01", "2026-01-01")):
        m = gate & (X.index >= a) & (X.index < b) & y.notna()
        per[yr] = (X[m], y[m])
        print(f"  [{tag}] {yr}: баров = {int(m.sum())}")

    rows = []
    for col in X.columns:
        r = {"feature": col}
        for yr in ("2024", "2025"):
            Xy, yy = per[yr]
            r[f"ic_{yr}"] = ic(Xy[col], yy)
        rows.append(r)
    res = pd.DataFrame(rows).dropna(subset=["ic_2024", "ic_2025"])
    res["sign_stable"] = np.sign(res["ic_2024"]) == np.sign(res["ic_2025"])
    res["min_abs"] = res[["ic_2024", "ic_2025"]].abs().min(axis=1)
    res = res.sort_values("min_abs", ascending=False)
    res.to_csv(f"{OUT_DIR}/{tag}_ic_all.csv", index=False)

    floors = {yr: shuffle_floor(per[yr][0].sample(n=min(60, per[yr][0].shape[1]), axis=1,
                                                 random_state=7), per[yr][1])
              for yr in ("2024", "2025")}
    floor = max(floors.values())
    print(f"  [{tag}] shuffle-пол: 2024={floors['2024']:.4f} 2025={floors['2025']:.4f} "
          f"→ порог {floor:.4f}")

    cand = res[res["sign_stable"] & (res["min_abs"] >= floor)]
    cand = cand[~cand["feature"].map(is_dirty)]
    cand.to_csv(f"{OUT_DIR}/{tag}_ic_candidates.csv", index=False)
    print(f"  [{tag}] прошли знак+пол+DIRTY: {len(cand)}")

    Xall = pd.concat([per["2024"][0], per["2025"][0]])
    keep: list = []
    for f in cand["feature"]:
        if len(keep) >= budget:
            break
        if any(abs(Xall[f].corr(Xall[k], method="spearman") or 0) > CORR_MAX for k in keep):
            continue
        keep.append(f)
    print(f"\n  [{tag}] ОТОБРАНО {len(keep)}:")
    for f in keep:
        row = cand[cand["feature"] == f].iloc[0]
        print(f"    {f:52s} IC24={row['ic_2024']:+.3f} IC25={row['ic_2025']:+.3f}")
    return keep


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_feather(DATA)
    df.index = pd.DatetimeIndex(df["date"])
    print(f"данные: {df.index[0]} … {df.index[-1]}  n={len(df)}")

    print("сборка групп фич:")
    X = build_features(df[["date", "open", "high", "low", "close", "volume"]].copy())
    gate = ichimoku_gate_short(df).fillna(False)
    print(f"фич всего: {X.shape[1]}; short-гейт баров: {int(gate.sum())}")

    print("\n=== A) Ур.2 — мета-метка SHORT ===")
    y_meta = pd.Series(meta_outcome_short(df, gate), index=df.index)
    s2 = select(X, y_meta, gate, S2_BUDGET, "s2_short")

    print("\n=== B) Ур.1 — режим-голова ===")
    y_reg = regime_label(df)
    s1 = select(X, y_reg, gate, S1_BUDGET, "s1_short")

    json.dump(s2, open(f"{OUT_DIR}/s2_features_short.json", "w"), indent=1, ensure_ascii=False)
    json.dump(s1, open(f"{OUT_DIR}/s1_features_short.json", "w"), indent=1, ensure_ascii=False)
    print(f"\nпересечение S1∩S2: {sorted(set(s1) & set(s2))}")


if __name__ == "__main__":
    main()
