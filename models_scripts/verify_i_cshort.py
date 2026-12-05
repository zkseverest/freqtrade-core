"""Сверка: 6 признаков `i_cshort_*` из `fl_interactions.py` воспроизводят офлайн-кандидатов.

Порт сделан через РОДНЫЕ fl-модули (как `_build_i2`), но проверять всё равно обязательно —
при порте лонговой интеракции локальная формула молча разошлась на 0.03–0.09 IC (ошибка #30).

Ожидание — таблица `_long_s1/cshort_interactions_ic.csv` (шаг 4 Этапа 21).
Запуск (в контейнере VPS-2): python3 /freqtrade/user_data/models/verify_i_cshort.py
"""
from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eth_clong_tree as T  # noqa: E402
from eth_long_s1_regime_select import ic, ichimoku_gate_short  # noqa: E402

sys.path.insert(0, os.environ.get("S1_STRAT_DIR", "/home/dev/trade/user-data-ai/strategies"))
import fl_interactions  # noqa: E402

# Ожидаемые IC (2024, 2025, 2026H1) из офлайн-таблицы кандидатов
EXPECT = {
    "i_cshort_bear_invobv": (+0.1713, +0.1108, +0.0936),
    "i_cshort_dom_invobv": (+0.0938, +0.1370, +0.0218),
    "i_cshort_inv1dtr_bull": (-0.0763, -0.0701, -0.0398),
    "i_cshort_bear_obv": (-0.0646, -0.0612, -0.0042),
    "i_cshort_vov_dom": (+0.0574, +0.0834, +0.0434),
    "i_cshort_invbear_vov": (-0.0787, -0.0570, -0.0636),
}
PERIODS = (("2024", "2024-01-01", "2025-01-01"),
           ("2025", "2025-01-01", "2026-01-01"),
           ("2026H1", "2026-01-01", "2026-07-01"))


def main() -> None:
    df = pd.read_feather(T.DATA)
    df.index = pd.DatetimeIndex(df["date"])
    feats = fl_interactions.build(df[["date", "open", "high", "low", "close", "volume"]].copy())

    gate = ichimoku_gate_short(df).fillna(False)
    y = pd.Series(T.meta_outcome_label(df, gate, side="short"), index=df.index)

    bad = 0
    for col, exp in EXPECT.items():
        if col not in feats.columns:
            print(f"{col}: НЕТ В МОДУЛЕ")
            bad += 1
            continue
        line = []
        for (tag, a, b), e in zip(PERIODS, exp):
            m = gate & y.notna() & (df.index >= a) & (df.index < b)
            got = ic(feats.loc[m, col], y[m])
            d = got - e
            if abs(d) >= 0.02:
                bad += 1
            line.append(f"{tag} {got:+.4f}(ожид {e:+.4f}, Δ{d:+.4f})")
        print(f"{col:26s} " + " | ".join(line))
    print("\nРАСХОЖДЕНИЙ:" if bad else "\nВСЕ СОВПАЛИ (Δ < 0.02)", bad if bad else "")


if __name__ == "__main__":
    main()
