"""Учится ли односторонняя модель ХУЖЕ двусторонней — прямое измерение на уровне головы.

Вопрос. Контроль 2×2 (Этап 22) показал, что переход «двусторонняя → односторонняя» дорого
стоит. Но этот переход меняет ТРИ вещи сразу: информативная выборка сокращается почти вдвое,
исчезает индикатор стороны (обе mark-колонки), веса ×3 усиливают только одну сторону. Какой
из механизмов работает — контроль не разделял.

Первый шаг разделения: посмотреть не на деньги, а на КАЧЕСТВО ПРЕДСКАЗАНИЯ. Ячейки b0 и d1
отличаются ТОЛЬКО архитектурой (набор Ур.2, набор Ур.1, барьеры, гиперпараметры, сид —
идентичны). Значит IC их мета-голов, посчитанный на ОДНИХ И ТЕХ ЖЕ лонговых барах, изолирует
эффект архитектуры на уровне модели:
  • IC(d1) < IC(b0) → односторонняя действительно обучилась хуже;
  • IC(d1) ≈ IC(b0) → модель не хуже, и потеря денег идёт не от качества предсказания.

То же для пары b1 ↔ d2 (сторонние признаки).

Дополнительно считается IC режим-головы Ур.1 — она в обеих ячейках учится на одном и том же
таргете и наборе, но в односторонней видит вдвое меньше информативных баров.

Запуск (в контейнере VPS-2): python3 /freqtrade/user_data/models/ctl_head_quality.py
"""
from __future__ import annotations

import glob
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eth_long_s1_regime_select import (  # noqa: E402
    DATA, ic, ichimoku_gate_long, ichimoku_gate_short, regime_label,
)
import eth_clong_tree as T  # noqa: E402

MODELS = os.environ.get("CLONG_MODELS", "/freqtrade/user_data/models")
PAIRS = (("b0", "d1", "признаки ЛИДЕРА"), ("b1", "d2", "признаки СТОРОН"))
PER = (("2024", "2024-01-01", "2025-01-01"),
       ("2025", "2025-01-01", "2026-01-01"),
       ("2026H1", "2026-01-01", "2026-07-01"))


def load_cell(cell: str) -> pd.DataFrame:
    frames = []
    for tag in ("2024", "solo", "oos26"):
        files = sorted(glob.glob(f"{MODELS}/ichi_ctl_{cell}_{tag}/backtesting_predictions/*.feather"))
        if files:
            frames.append(pd.concat([pd.read_feather(f) for f in files], ignore_index=True))
    if not frames:
        raise SystemExit(f"нет предсказаний ячейки {cell}")
    p = pd.concat(frames, ignore_index=True).drop_duplicates(subset="date", keep="last")
    p["date"] = pd.to_datetime(p["date"], utc=True)
    return p.set_index("date").sort_index()


def main() -> None:
    df = pd.read_feather(DATA)
    df.index = pd.DatetimeIndex(df["date"])
    gl = ichimoku_gate_long(df).fillna(False)
    gs = ichimoku_gate_short(df).fillna(False)
    y_long = pd.Series(T.meta_outcome_label(df, gl, side="long"), index=df.index)
    y_reg = regime_label(df)

    print(f"информативные бары: long {int(gl.sum())}, short {int(gs.sum())}, "
          f"объединение {int((gl | gs).sum())} → односторонняя лонговая видит "
          f"{gl.sum() / (gl | gs).sum() * 100:.0f}% от двусторонней\n")

    for a, b, label in PAIRS:
        try:
            pa, pb = load_cell(a), load_cell(b)
        except SystemExit as exc:
            print(exc)
            continue
        print("=" * 84)
        print(f"ПАРА {a} (двусторонняя) ↔ {b} (long-only), {label}; "
              f"оценка на ОДНИХ И ТЕХ ЖЕ long-барах")
        print("=" * 84)
        j = df[["close"]].join(pa[["&-trend_slope", "&-regime"]].rename(
            columns={"&-trend_slope": "meta_a", "&-regime": "reg_a"}))
        j = j.join(pb[["&-trend_slope", "&-regime"]].rename(
            columns={"&-trend_slope": "meta_b", "&-regime": "reg_b"}))

        print(f"{'период':8s} {'IC мета ' + a:>12s} {'IC мета ' + b:>12s} {'Δ':>8s}"
              f" {'IC режим ' + a:>13s} {'IC режим ' + b:>13s} {'Δ':>8s} {'n':>6s}")
        for tag, s, e in PER:
            m = gl & (j.index >= s) & (j.index < e) & y_long.notna() & j["meta_a"].notna() \
                & j["meta_b"].notna()
            ia = ic(j.loc[m, "meta_a"], y_long[m])
            ib = ic(j.loc[m, "meta_b"], y_long[m])
            ra = ic(j.loc[m, "reg_a"], y_reg[m])
            rb = ic(j.loc[m, "reg_b"], y_reg[m])
            print(f"{tag:8s} {ia:+12.4f} {ib:+12.4f} {ib - ia:+8.4f}"
                  f" {ra:+13.4f} {rb:+13.4f} {rb - ra:+8.4f} {int(m.sum()):6d}")

        # согласованность предсказаний двух моделей между собой
        m = gl & j["meta_a"].notna() & j["meta_b"].notna()
        print(f"\n  корреляция предсказаний меты {a} и {b} на long-барах: "
              f"Спирмен {j.loc[m, 'meta_a'].corr(j.loc[m, 'meta_b'], method='spearman'):+.3f}")
        print(f"  разброс предсказаний: {a} std {j.loc[m, 'meta_a'].std():.3f}, "
              f"{b} std {j.loc[m, 'meta_b'].std():.3f}")
        print(f"  медиана предсказаний: {a} {j.loc[m, 'meta_a'].median():+.3f}, "
              f"{b} {j.loc[m, 'meta_b'].median():+.3f}\n")


if __name__ == "__main__":
    main()
