"""Сверка: признак `i_clong_atr1d_dom` из `fl_interactions.py` воспроизводит офлайн-кандидата.

Порт компонентов в fl-модуль сделан явными формулами (ресэмпл 1d + ATR Уайлдера, dom_sin),
а офлайн-кандидат строился из fl_multi_timeframe/fl_time_features. Расхождение формул —
известный класс ошибок (#30), поэтому IC по годам сверяется числом, а не на глаз.

Ожидание (офлайн-кандидат): IC 2024 +0.0681 / 2025 +0.0576 / 2026H1 −0.0775.
"""
from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eth_clong_tree as T  # noqa: E402
from eth_long_s1_regime_select import ic, ichimoku_gate_long  # noqa: E402

sys.path.insert(0, os.environ.get("S1_STRAT_DIR", "/home/dev/trade/user-data-ai/strategies"))
import fl_interactions  # noqa: E402


def main() -> None:
    df = pd.read_feather(T.DATA)
    df.index = pd.DatetimeIndex(df["date"])
    src = df[["date", "open", "high", "low", "close", "volume"]].copy()

    feats = fl_interactions.build(src.copy())
    col = "i_clong_atr1d_dom"
    if col not in feats.columns:
        raise SystemExit(f"признак {col} не эмитится модулем")
    x = feats[col]

    gate = ichimoku_gate_long(df).fillna(False)
    y = pd.Series(T.meta_outcome_label(df, gate), index=df.index)

    print(f"{col}: непустых {x.notna().sum()} из {len(x)}")
    exp = {"2024": +0.0681, "2025": +0.0576, "2026H1": -0.0775}
    for tag, a, b in (("2024", "2024-01-01", "2025-01-01"),
                      ("2025", "2025-01-01", "2026-01-01"),
                      ("2026H1", "2026-01-01", "2026-07-01")):
        m = gate & y.notna() & (df.index >= a) & (df.index < b)
        got = ic(x[m], y[m])
        d = got - exp[tag]
        flag = "OK" if abs(d) < 0.02 else "РАСХОЖДЕНИЕ"
        print(f"  {tag}: IC={got:+.4f}  офлайн={exp[tag]:+.4f}  Δ={d:+.4f}  {flag}")


if __name__ == "__main__":
    main()
