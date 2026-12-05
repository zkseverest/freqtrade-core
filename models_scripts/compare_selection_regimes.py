"""Почему наборы признаков двусторонней и односторонних веток разошлись — измерение, не догадка.

Вопрос: отборы шли по одному семейству критериев (IC по годам 2024/2025, знак обязан совпасть,
prune 0.9, бюджет), но дали почти непересекающиеся наборы. Скрипт изолирует вклад КАЖДОГО
отличия, меняя по одному фактору за раз.

Фактор 1 — МАСКА. Двусторонний отбор считал IC на `ichimoku_any` (long ∨ short),
односторонние — на своём гейте. Для режим-головы Ур.1 это ЧИСТЫЙ эксперимент: таргет
`&-regime` направленно-агностичен и одинаков во всех трёх случаях, различаются ТОЛЬКО бары
оценки. Всё расхождение s1-наборов обязано объясняться маской.

Фактор 2 — МЕТКА. Для Ур.2 меняется и маска, и таргет: двусторонняя мета-метка на long-барах
хранит исход ЛОНГА, на short-барах — исход ШОРТА, то есть одна колонка склеивает два разных
условных распределения. Считаем IC каждого признака отдельно под long-метку и под short-метку
и раскладываем признаки на СИММЕТРИЧНЫЕ (знак IC совпал на обеих сторонах) и АНТИСИММЕТРИЧНЫЕ
(знаки противоположны). Гипотеза проверяемая: на объединённой маске антисимметричные признаки
взаимно гасятся → двусторонний отбор их не видит, а односторонние видят.

Выход: доли симметричных/антисимметричных в каждом наборе + ранговая корреляция полных
IC-упорядочений 504 признаков между тремя режимами оценки.

Запуск (в контейнере VPS-2): python3 /freqtrade/user_data/models/compare_selection_regimes.py
"""
from __future__ import annotations

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eth_long_s1_regime_select import (  # noqa: E402
    DATA, OUT_DIR, build_features, ic, ichimoku_gate_long, ichimoku_gate_short, regime_label,
)
from eth_short_select import meta_outcome_short  # noqa: E402
import eth_clong_tree as T  # noqa: E402

# ── наборы, которые сравниваем (все — из артефактов, не по памяти) ──
LEADER_CFG = "/freqtrade/user_data/configs/ichimoku_hyp/ichimoku1h_rr25am70_solo.json"
ART = OUT_DIR
YEARS = (("2024", "2024-01-01", "2025-01-01"), ("2025", "2025-01-01", "2026-01-01"))


def load_sets() -> dict:
    cfg = json.load(open(LEADER_CFG))
    cp = cfg["freqai"]["cascade_params"]
    sets = {
        "leader_s1": cp["s1_features"],
        "leader_s2": cp["s2_features"],
        "long_s1": json.load(open(f"{ART}/s1_features_long.json")),
        "short_s1": json.load(open(f"{ART}/s1_features_short.json")),
        "short_s2": json.load(open(f"{ART}/s2_features_short.json")),
    }
    # long_s2 = 16 чистых признаков Этапа 19, зафиксированы в конфиге ветки
    lcfg = json.load(open("/freqtrade/user_data/configs/ichimoku_hyp/ichi_clong_c1_solo.json"))
    sets["long_s2"] = lcfg["freqai"]["cascade_params"]["s2_features"]
    return sets


def ic_table(X: pd.DataFrame, y: pd.Series, mask: pd.Series, tag: str) -> pd.DataFrame:
    """IC каждого признака по годам на заданной маске."""
    rows = []
    for col in X.columns:
        r = {"feature": col}
        for yr, a, b in YEARS:
            m = mask & (X.index >= a) & (X.index < b) & y.notna()
            r[f"{tag}_ic_{yr}"] = ic(X.loc[m, col], y[m])
        rows.append(r)
    df = pd.DataFrame(rows)
    df[f"{tag}_sign_ok"] = np.sign(df[f"{tag}_ic_2024"]) == np.sign(df[f"{tag}_ic_2025"])
    df[f"{tag}_min_abs"] = df[[f"{tag}_ic_2024", f"{tag}_ic_2025"]].abs().min(axis=1)
    return df


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_feather(DATA)
    df.index = pd.DatetimeIndex(df["date"])
    X = build_features(df[["date", "open", "high", "low", "close", "volume"]].copy())

    gl = ichimoku_gate_long(df).fillna(False)
    gs = ichimoku_gate_short(df).fillna(False)
    ga = gl | gs
    print(f"баров: long {int(gl.sum())}, short {int(gs.sum())}, any {int(ga.sum())}, "
          f"пересечение long∩short {int((gl & gs).sum())}")
    for yr, a, b in YEARS:
        w = (X.index >= a) & (X.index < b)
        print(f"  {yr}: long {int((gl & w).sum())}, short {int((gs & w).sum())}, "
              f"any {int((ga & w).sum())}")

    # ── ЭКСПЕРИМЕНТ 1: режим-таргет, ОДИН И ТОТ ЖЕ, три маски ──
    y_reg = regime_label(df)
    t_any = ic_table(X, y_reg, ga, "any")
    t_lng = ic_table(X, y_reg, gl, "lng")
    t_sht = ic_table(X, y_reg, gs, "sht")
    reg = t_any.merge(t_lng, on="feature").merge(t_sht, on="feature")
    reg.to_csv(f"{OUT_DIR}/cmp_regime_ic_by_mask.csv", index=False)

    print("\n" + "=" * 78)
    print("ЭКСПЕРИМЕНТ 1 — режим-таргет `&-regime` ОДИНАКОВ, различается ТОЛЬКО маска")
    print("=" * 78)
    v = reg.dropna(subset=["any_ic_2024", "lng_ic_2024", "sht_ic_2024"])
    for a, b in (("any", "lng"), ("any", "sht"), ("lng", "sht")):
        rho24 = spearmanr(v[f"{a}_ic_2024"], v[f"{b}_ic_2024"]).correlation
        rho25 = spearmanr(v[f"{a}_ic_2025"], v[f"{b}_ic_2025"]).correlation
        print(f"  ранговая корреляция IC-упорядочений {a} vs {b}: "
              f"2024 {rho24:+.3f} | 2025 {rho25:+.3f}  (n={len(v)} признаков)")

    # ── ЭКСПЕРИМЕНТ 2: мета-метка, симметрия/антисимметрия по сторонам ──
    y_long = pd.Series(T.meta_outcome_label(df, gl, side="long"), index=df.index)
    y_short = pd.Series(meta_outcome_short(df, gs), index=df.index)
    m_lng = ic_table(X, y_long, gl, "mlng")
    m_sht = ic_table(X, y_short, gs, "msht")
    meta = m_lng.merge(m_sht, on="feature")
    meta = meta.dropna(subset=["mlng_ic_2024", "mlng_ic_2025", "msht_ic_2024", "msht_ic_2025"])
    meta["mlng_mean"] = meta[["mlng_ic_2024", "mlng_ic_2025"]].mean(axis=1)
    meta["msht_mean"] = meta[["msht_ic_2024", "msht_ic_2025"]].mean(axis=1)
    meta["symmetric"] = np.sign(meta["mlng_mean"]) == np.sign(meta["msht_mean"])
    # что «увидит» объединённая маска: усреднение по числу баров каждой стороны
    w_l, w_s = int(gl.sum()), int(gs.sum())
    meta["blend"] = (meta["mlng_mean"] * w_l + meta["msht_mean"] * w_s) / (w_l + w_s)
    meta["cancel"] = (meta[["mlng_mean", "msht_mean"]].abs().mean(axis=1)
                      - meta["blend"].abs())
    meta.to_csv(f"{OUT_DIR}/cmp_meta_ic_sides.csv", index=False)

    print("\n" + "=" * 78)
    print("ЭКСПЕРИМЕНТ 2 — мета-метка: симметричные и антисимметричные признаки")
    print("=" * 78)
    print(f"  ранговая корреляция IC(long-мета) vs IC(short-мета): "
          f"{spearmanr(meta['mlng_mean'], meta['msht_mean']).correlation:+.3f} "
          f"(n={len(meta)})")
    sym = int(meta["symmetric"].sum())
    print(f"  знак IC совпадает на обеих сторонах: {sym} из {len(meta)} "
          f"({sym / len(meta) * 100:.0f}%)")
    strong = meta[meta[["mlng_mean", "msht_mean"]].abs().min(axis=1) > 0.05]
    if len(strong):
        s2 = int(strong["symmetric"].sum())
        print(f"  среди признаков с |IC| > 0.05 на ОБЕИХ сторонах ({len(strong)}): "
              f"симметричных {s2}, антисимметричных {len(strong) - s2}")
    print(f"  средняя ПОТЕРЯ |IC| при склейке сторон: {meta['cancel'].mean():+.4f}; "
          f"у антисимметричных: {meta.loc[~meta['symmetric'], 'cancel'].mean():+.4f}; "
          f"у симметричных: {meta.loc[meta['symmetric'], 'cancel'].mean():+.4f}")

    # ── ЭКСПЕРИМЕНТ 3: как выглядят реальные наборы в чужой системе координат ──
    sets = load_sets()
    print("\n" + "=" * 78)
    print("ЭКСПЕРИМЕНТ 3 — состав наборов: пересечения и симметрия")
    print("=" * 78)
    for a in ("leader_s1", "long_s1", "short_s1"):
        for b in ("leader_s1", "long_s1", "short_s1"):
            if a < b:
                inter = sorted(set(sets[a]) & set(sets[b]))
                print(f"  {a} ∩ {b}: {len(inter)} → {inter}")
    for a in ("leader_s2", "long_s2", "short_s2"):
        for b in ("leader_s2", "long_s2", "short_s2"):
            if a < b:
                inter = sorted(set(sets[a]) & set(sets[b]))
                print(f"  {a} ∩ {b}: {len(inter)} → {inter}")

    print("\n  Доля антисимметричных признаков внутри каждого s2-набора:")
    mi = meta.set_index("feature")
    for name in ("leader_s2", "long_s2", "short_s2"):
        f = [x for x in sets[name] if x in mi.index]
        if not f:
            continue
        anti = int((~mi.loc[f, "symmetric"]).sum())
        print(f"    {name:11s} {anti}/{len(f)} антисимметричных "
              f"({anti / len(f) * 100:.0f}%)")

    print("\n  Признаки наборов в системе координат ДРУГОЙ стороны "
          "(mean IC 2024-2025 под long-метой / под short-метой):")
    for name in ("leader_s2", "long_s2", "short_s2"):
        f = [x for x in sets[name] if x in mi.index]
        print(f"\n    ── {name} ──")
        for x in f:
            r = mi.loc[x]
            flag = "СИММ" if r["symmetric"] else "АНТИ"
            print(f"      {x:52s} long {r['mlng_mean']:+.3f} | short {r['msht_mean']:+.3f} "
                  f"| склейка {r['blend']:+.3f}  {flag}")


if __name__ == "__main__":
    main()
