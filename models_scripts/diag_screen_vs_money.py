"""Диагностика разрыва «офлайн-скрин → money-прогон» на одной ячейке.

Повод (Этап 21): у short-ячейки thr 0.30 / MAE 1.00 на 2024 скрин дал PF 1.60, движок — 1.02
при СОВПАДАЮЩЕМ числе сделок (41 против 41). Совпадение n означает, что входы те же, а
расходятся исходы — значит причина не в отборе, а в исполнении. Кандидаты:
  • комиссии и проскальзывание (скрин их не считает вовсе);
  • вход по СЛЕДУЮЩЕЙ свече у движка против входа по close текущей у скрина;
  • выход: у движка `custom_stoploss`/`custom_exit`/тайм-экзит, у скрина — идеальные барьеры.

Скрипт сопоставляет сделки движка (из архива бэктеста) со сделками скрина по времени входа
и раскладывает разницу: сколько сделок совпало по знаку исхода, где разошлись, каков средний
сдвиг цены входа и вклад комиссий.

Запуск (в контейнере VPS-2):
  CELL_ZIP=<путь к backtest-result-*.zip> CLONG_SIDE=short python3 diag_screen_vs_money.py
"""
from __future__ import annotations

import json
import os
import sys
import warnings
import zipfile

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eth_clong_tree as T  # noqa: E402
import eth_clong_sweep as S  # noqa: E402

ZIP = os.environ["CELL_ZIP"]


def load_engine_trades(path: str) -> pd.DataFrame:
    """Сделки движка из архива бэктеста (единственная стратегия внутри)."""
    zf = zipfile.ZipFile(path)
    res = [n for n in zf.namelist()
           if n.endswith(".json") and "config" not in n and "market_change" not in n]
    d = json.loads(zf.read(res[0]))
    key = list(d["strategy"].keys())[0]
    tr = pd.DataFrame(d["strategy"][key]["trades"])
    tr["open_date"] = pd.to_datetime(tr["open_date"], utc=True)
    tr["close_date"] = pd.to_datetime(tr["close_date"], utc=True)
    return tr


def main() -> None:
    tr = load_engine_trades(ZIP)
    print(f"сделок движка: {len(tr)}  ({tr['open_date'].min()} … {tr['open_date'].max()})")

    df = pd.read_feather(T.DATA)
    df.index = pd.DatetimeIndex(df["date"])
    atr = T.atr_wilder(df)

    # Вклад комиссий: суммарные fees против суммарной прибыли
    fee_abs = tr["fee_open_cost"].sum() + tr["fee_close_cost"].sum() \
        if "fee_open_cost" in tr.columns else np.nan
    gross = tr["profit_abs"].sum()
    print(f"суммарный profit_abs: {gross:+.2f}; комиссии: {fee_abs:+.2f}"
          if np.isfinite(fee_abs) else f"суммарный profit_abs: {gross:+.2f}")

    # Сдвиг входа: цена движка против close сигнального бара
    sig_close = df["close"].reindex(tr["open_date"]).to_numpy(float)
    slip = (tr["open_rate"].to_numpy(float) - sig_close) / sig_close * 100.0
    print(f"сдвиг цены входа против close сигнального бара: медиана {np.nanmedian(slip):+.3f}%, "
          f"средн {np.nanmean(slip):+.3f}%")

    # Исход в R по факту движка против идеального барьера скрина
    a = atr.reindex(tr["open_date"]).to_numpy(float)
    risk = S.SL_MULT * a
    sign = np.where(tr["is_short"].to_numpy(bool), -1.0, 1.0) if "is_short" in tr.columns else 1.0
    realized_r = sign * (tr["close_rate"].to_numpy(float) - tr["open_rate"].to_numpy(float)) / risk
    rr = S.TP_MULT / S.SL_MULT
    print(f"\nисход движка в R: медиана {np.nanmedian(realized_r):+.3f}, "
          f"средн {np.nanmean(realized_r):+.3f}")
    print(f"  достигли полного TP (R ≥ {rr - 0.05:.2f}): "
          f"{int((realized_r >= rr - 0.05).sum())} из {len(tr)}")
    print(f"  полный SL (R ≤ −0.95): {int((realized_r <= -0.95).sum())}")
    print(f"  вышли между барьерами: "
          f"{int(((realized_r > -0.95) & (realized_r < rr - 0.05)).sum())}")

    # Длительность: где сработал тайм-экзит
    dur_h = (tr["close_date"] - tr["open_date"]).dt.total_seconds() / 3600.0
    print(f"\nдлительность, ч: медиана {dur_h.median():.1f}, макс {dur_h.max():.1f}; "
          f"на тайм-экзите (≥{S.MAX_HOURS}ч): {int((dur_h >= S.MAX_HOURS - 0.5).sum())}")
    if "exit_reason" in tr.columns:
        print("причины выхода:", tr["exit_reason"].value_counts().to_dict())


if __name__ == "__main__":
    main()
