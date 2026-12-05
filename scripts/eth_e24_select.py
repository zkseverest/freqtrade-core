"""Этап 24, шаг 2: отбор признаков под ЛЮБУЮ комбинацию (маска паттерна × таргет головы).

Зачем отдельный скрипт. Этап 24 меняет ДВЕ вещи разом, и каждая ломает прежний отбор:
  • A3 — расширение паттерна (`pattern_relax`) меняет ПОПУЛЯЦИЮ баров, на которых голова
    работает → отбор обязан считаться на новой маске;
  • B1 — голова Ур.1 меняется с `&-regime` на `&-mfe` → отбор Ур.1 обязан считаться под
    НОВЫЙ таргет (правило линии: признаки отбираются под ту величину, которую голова
    предсказывает, а не «вообще»).
Голова Ур.2 (мета) не меняется как ТАРГЕТ, но её признаки тоже переотбираются — популяция
у неё та же, что у Ур.1, и при расширении паттерна она другая.

Протокол — 1:1 с методикой журнала (`eth_long_s1_regime_select.py`):
  окно отбора 2024+2025, 2026H1 не участвует НИКОГДА; Spearman IC по годам РАЗДЕЛЬНО; знак
  обязан совпасть; min(|IC|) ≥ shuffle-пол (p95 |IC| при перемешанном таргете); DIRTY-фильтр
  (признаки, отобранные с участием SOL-сделок или 2026H1); мультиколлинеарность |corr|>0.9.

Параметры через окружение:
  E24_MASK   = base | chikou | tk | cloud   маска паттерна (какое условие снято с гейта)
  E24_TARGET = regime | mfe | meta          таргет головы, под который идёт отбор
  E24_BUDGET = 15 (Ур.1) | 30 (Ур.2)        бюджет признаков
  E24_MFE_H  = 24                           горизонт MFE-метки (предзарегистрирован: окно
                                            метки меты — именно в нём тейк должен быть взят)

⭐ Принудительное включение: при E24_MASK != base отпущенное условие в непрерывной форме
(`ichimoku__*`) включается в набор Ур.2 ВСЕГДА, даже если не прошло по IC. Иначе информация,
которая раньше была жёстким гейтом, теряется совсем — а замысел A3 в том, чтобы отдать её
модели, а не выбросить.

Запуск: E24_MASK=cloud E24_TARGET=mfe E24_BUDGET=15 python3 eth_e24_select.py
Выход:  <S1_OUT>/e24_{mask}_{target}_ic.csv, <S1_OUT>/e24_{mask}_{target}.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eth_long_s1_regime_select import (  # noqa: E402
    CORR_MAX, DATA, OUT_DIR, build_features, ic, is_dirty, regime_label, shuffle_floor,
)
from eth_clong_tree import atr_wilder, meta_outcome_label  # noqa: E402
from eth_relax_screen import RELEASED, gate_variants  # noqa: E402

MASK = os.environ.get("E24_MASK", "base").lower()
TARGET = os.environ.get("E24_TARGET", "regime").lower()
BUDGET = int(os.environ.get("E24_BUDGET", "15"))
MFE_H = int(os.environ.get("E24_MFE_H", "24"))
# Потолок MFE-метки в R = RR тейка + запас (пусто → без потолка). RR тейка = 3.75/1.5 = 2.5.
_mm = os.environ.get("E24_MFE_MARGIN", "")
MFE_MARGIN = float(_mm) if _mm != "" else None
SL_MULT = 1.5
TP_MULT = 3.75
PER = (("2024", "2024-01-01", "2025-01-01"), ("2025", "2025-01-01", "2026-01-01"))

if MASK not in ("base", "chikou", "tk", "cloud", "both"):
    raise SystemExit(f"E24_MASK='{MASK}' недопустим")
if TARGET not in ("regime", "mfe", "meta", "meta_bin"):
    raise SystemExit(f"E24_TARGET='{TARGET}' недопустим")
META_H = 24


def meta_binary_label(df: pd.DataFrame, gate: pd.Series, side: str = "long") -> pd.Series:
    """Порт `_meta_binary_label` движка: 1 = тейк-первым в сторону гейта за META_H баров,
    0 = стоп-первым/таймаут. Вне гейта — NaN (для отбора оцениваем только бары головы)."""
    n = len(df)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    atr = atr_wilder(df).to_numpy(float)
    gl = gate.fillna(False).to_numpy(bool)
    is_long = side == "long"
    lab = np.full(n, np.nan)
    for t in range(n - META_H):
        if not gl[t]:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        entry, risk = close[t], SL_MULT * a
        hi = high[t + 1: t + META_H + 1]
        lo = low[t + 1: t + META_H + 1]
        if is_long:
            tp_hits, sl_hits = hi >= entry + TP_MULT * a, lo <= entry - risk
        else:
            tp_hits, sl_hits = lo <= entry - TP_MULT * a, hi >= entry + risk
        tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else META_H + 1
        sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else META_H + 1
        lab[t] = 1.0 if tp_i < sl_i else 0.0
    return pd.Series(lab, index=df.index)


def both_gates(df: pd.DataFrame) -> tuple:
    """Порт `_ichimoku_gates` (обе стороны): long = c>облако & Tenkan>Kijun & c>c[-26];
    short зеркально. Для маски 'both' (двусторонняя линия) — гейт = long∨short."""
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    senkou_a = (tenkan + kijun) / 2.0
    senkou_b = (h.rolling(52).max() + l.rolling(52).min()) / 2.0
    cloud_top = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).max(axis=1)
    cloud_bot = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).min(axis=1)
    gl = (c > cloud_top) & (tenkan > kijun) & (c > c.shift(26))
    gs = (c < cloud_bot) & (tenkan < kijun) & (c < c.shift(26))
    return gl.fillna(False), gs.fillna(False)


def mfe_label_both(df: pd.DataFrame, gl: pd.Series, gs: pd.Series, horizon: int = MFE_H,
                   margin: float = MFE_MARGIN) -> pd.Series:
    """Двусторонний порт `_mfe_label`: на long-баре fav = max(high)−entry, на short-баре
    fav = entry−min(low); величина в R (risk = 1.5×ATR14), потолок cap_R = TP/SL + margin.
    Метка сторона-НОРМИРОВАНА (ход в сторону активного гейта), поэтому обе стороны в одной
    популяции. Вне гейта — NaN."""
    n = len(df)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    atr = atr_wilder(df).to_numpy(float)
    glv, gsv = gl.to_numpy(bool), gs.to_numpy(bool)
    cap = (TP_MULT / SL_MULT + margin) if margin is not None else None
    lab = np.full(n, np.nan)
    for t in range(n - horizon):
        if not (glv[t] or gsv[t]):
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        entry, risk = close[t], SL_MULT * a
        if glv[t]:
            fav = high[t + 1: t + horizon + 1].max() - entry
        else:
            fav = entry - low[t + 1: t + horizon + 1].min()
        fav_r = max(0.0, fav) / risk
        lab[t] = fav_r if cap is None else min(fav_r, cap)
    return pd.Series(lab, index=df.index)


def meta_outcome_both(df: pd.DataFrame, gl: pd.Series, gs: pd.Series,
                      horizon: int = META_H) -> pd.Series:
    """Двусторонний порт `_meta_outcome_label`: исход сетапа в R (сторона активного гейта).
    +RR при тейк-первым, −1 при стоп-первым, клип[−1,RR] при таймауте. Значение сторона-
    нормировано (положительно = сетап сработал), потому обе стороны в одной популяции."""
    n = len(df)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    atr = atr_wilder(df).to_numpy(float)
    glv, gsv = gl.to_numpy(bool), gs.to_numpy(bool)
    rr = TP_MULT / SL_MULT
    lab = np.full(n, np.nan)
    for t in range(n - horizon):
        if not (glv[t] or gsv[t]):
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        entry, risk = close[t], SL_MULT * a
        hi = high[t + 1: t + horizon + 1]
        lo = low[t + 1: t + horizon + 1]
        if glv[t]:
            tp_hits, sl_hits = hi >= entry + TP_MULT * a, lo <= entry - risk
            end_r = (close[t + horizon] - entry) / risk
        else:
            tp_hits, sl_hits = lo <= entry - TP_MULT * a, hi >= entry + risk
            end_r = (entry - close[t + horizon]) / risk
        tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else horizon + 1
        sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else horizon + 1
        if tp_i < sl_i:
            lab[t] = rr
        elif sl_i <= tp_i and sl_i <= horizon:
            lab[t] = -1.0
        else:
            lab[t] = float(np.clip(end_r, -1.0, rr))
    return pd.Series(lab, index=df.index)


def meta_binary_both(df: pd.DataFrame, gl: pd.Series, gs: pd.Series,
                     horizon: int = META_H) -> pd.Series:
    """Двусторонний порт `_meta_binary_label`: 1 = тейк-первым в сторону активного гейта."""
    n = len(df)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    atr = atr_wilder(df).to_numpy(float)
    glv, gsv = gl.to_numpy(bool), gs.to_numpy(bool)
    lab = np.full(n, np.nan)
    for t in range(n - horizon):
        if not (glv[t] or gsv[t]):
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        entry, risk = close[t], SL_MULT * a
        hi = high[t + 1: t + horizon + 1]
        lo = low[t + 1: t + horizon + 1]
        if glv[t]:
            tp_hits, sl_hits = hi >= entry + TP_MULT * a, lo <= entry - risk
        else:
            tp_hits, sl_hits = lo <= entry - TP_MULT * a, hi >= entry + risk
        tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else horizon + 1
        sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else horizon + 1
        lab[t] = 1.0 if tp_i < sl_i else 0.0
    return pd.Series(lab, index=df.index)


def mfe_label(df: pd.DataFrame, gate: pd.Series, horizon: int = MFE_H,
              margin: float = MFE_MARGIN) -> pd.Series:
    """Порт `_mfe_label` движка для long-стороны: max ход В НАШУ сторону за horizon баров, в R.

    margin задан → метка обрезается сверху потолком cap_R = TP/SL + margin (тейк + запас);
    значение остаётся от входа (от 0), не превышение. Вне гейта — NaN (в движке метка есть
    везде, но обучение усилено весами на паттерн-барах; для ОТБОРА оцениваем только бары головы).
    """
    n = len(df)
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    atr = atr_wilder(df).to_numpy(float)
    gl = gate.fillna(False).to_numpy(bool)
    cap = (TP_MULT / SL_MULT + margin) if margin is not None else None
    lab = np.full(n, np.nan)
    for t in range(n - horizon):
        if not gl[t]:
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            continue
        fav_r = max(0.0, high[t + 1: t + horizon + 1].max() - close[t]) / (SL_MULT * a)
        lab[t] = fav_r if cap is None else min(fav_r, cap)
    return pd.Series(lab, index=df.index)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_feather(DATA)
    df.index = pd.DatetimeIndex(df["date"])
    # both = двусторонняя линия (long∨short); base/chikou/tk/cloud = long-варианты паттерна
    if MASK == "both":
        gl, gs = both_gates(df)
        gate = (gl | gs)
    else:
        gl = gs = None
        gate = gate_variants(df)[MASK]
    print(f"данные: {df.index[0]} … {df.index[-1]}  n={len(df)}")
    if MASK == "both":
        print(f"маска 'both': long-баров {int(gl.sum())} short-баров {int(gs.sum())} "
              f"всего {int(gate.sum())}; таргет '{TARGET}'; бюджет {BUDGET}")
    else:
        print(f"маска '{MASK}': гейт-баров {int(gate.sum())}; таргет '{TARGET}'; бюджет {BUDGET}")

    print("сборка групп фич:")
    X = build_features(df[["date", "open", "high", "low", "close", "volume"]].copy())
    # Суффикс имени: у mfe с потолком свой файл, чтобы отборы не перетирали друг друга
    suffix = TARGET
    both = MASK == "both"
    if TARGET == "regime":
        y = regime_label(df)                                    # направление-агностичен
    elif TARGET == "mfe":
        y = mfe_label_both(df, gl, gs) if both else mfe_label(df, gate)
        if MFE_MARGIN is not None:
            suffix = f"mfe_m{int(round(MFE_MARGIN * 10)):02d}"   # 0.5 → mfe_m05, 1.0 → mfe_m10
            cap = TP_MULT / SL_MULT + MFE_MARGIN
            print(f"MFE с потолком: cap = {cap:.2f}R (тейк {TP_MULT/SL_MULT:.1f} + запас {MFE_MARGIN})")
    elif TARGET == "meta_bin":
        y = meta_binary_both(df, gl, gs) if both else meta_binary_label(df, gate, side="long")
        vv = y.dropna()
        print(f"бинарная мета: доля класса TP=1 = {vv.mean()*100:.1f}% (n={len(vv)})")
    else:
        y = (meta_outcome_both(df, gl, gs) if both
             else pd.Series(meta_outcome_label(df, gate, side="long"), index=df.index))
    print(f"фич всего: {X.shape[1]}; баров с меткой на гейте: {int((gate & y.notna()).sum())}")

    per = {}
    for tag, a, b in PER:
        m = gate & (X.index >= a) & (X.index < b) & y.notna()
        per[tag] = (X[m], y[m])
        print(f"  {tag}: баров с меткой = {int(m.sum())}")
    if min(len(per[t][1]) for t, _, _ in PER) < 100:
        raise SystemExit("на одном из годов отбора меньше 100 баров — данных не хватает")

    rows = []
    for col in X.columns:
        r = {"feature": col}
        for tag, _, _ in PER:
            r[f"ic_{tag}"] = ic(per[tag][0][col], per[tag][1])
        rows.append(r)
    res = pd.DataFrame(rows)
    res["sign_stable"] = np.sign(res["ic_2024"]) == np.sign(res["ic_2025"])
    res["min_abs"] = res[["ic_2024", "ic_2025"]].abs().min(axis=1)
    res = res.dropna(subset=["ic_2024", "ic_2025"]).sort_values("min_abs", ascending=False)
    res.to_csv(f"{OUT_DIR}/e24_{MASK}_{suffix}_ic.csv", index=False)

    floors = {t: shuffle_floor(per[t][0].sample(n=min(60, per[t][0].shape[1]), axis=1,
                                                random_state=7), per[t][1])
              for t, _, _ in PER}
    floor = max(floors.values())
    print(f"shuffle-пол: " + " ".join(f"{t}={v:.4f}" for t, v in floors.items())
          + f" → порог {floor:.4f}")

    cand = res[res["sign_stable"] & (res["min_abs"] >= floor)]
    cand = cand[~cand["feature"].map(is_dirty)]
    print(f"кандидатов после знака+пола+DIRTY: {len(cand)}")

    Xall = pd.concat([per[t][0] for t, _, _ in PER])
    keep: list = []
    # Принудительное включение отпущенного условия — только в набор Ур.2 (мета)
    forced = []
    if MASK in RELEASED and TARGET == "meta":
        col = RELEASED[MASK]
        if col in Xall.columns:
            forced = [col]
            keep.append(col)
            r = res[res["feature"] == col]
            ic24 = float(r["ic_2024"].iloc[0]) if len(r) else np.nan
            ic25 = float(r["ic_2025"].iloc[0]) if len(r) else np.nan
            print(f"ПРИНУДИТЕЛЬНО включён отпущенный признак {col} "
                  f"(IC24={ic24:+.4f} IC25={ic25:+.4f})")
    for f in cand["feature"]:
        if len(keep) >= BUDGET:
            break
        if f in keep:
            continue
        if any(abs(Xall[f].corr(Xall[k], method="spearman") or 0) > CORR_MAX for k in keep):
            continue
        keep.append(f)

    out = f"{OUT_DIR}/e24_{MASK}_{suffix}.json"
    with open(out, "w") as fh:
        json.dump({"mask": MASK, "target": TARGET, "budget": BUDGET, "floor": floor,
                   "forced": forced, "features": keep}, fh, indent=1, ensure_ascii=False)
    print(f"\nОТОБРАНО {len(keep)} → {out}")
    for f in keep:
        r = res[res["feature"] == f]
        if len(r):
            print(f"  {f:52s} IC24={r['ic_2024'].iloc[0]:+.3f} IC25={r['ic_2025'].iloc[0]:+.3f}"
                  + ("  [принудительно]" if f in forced else ""))


if __name__ == "__main__":
    main()
