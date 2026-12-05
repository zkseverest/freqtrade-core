"""
Перцентильный гейт для PPR_CLS_Money: вместо абсолютного порога P(mwin)>thr — торгуем
бары, где P(mwin) выше СВОЕГО каузального перцентиля (rolling 30d, только прошлое).

Зачем: t365 сжимает распределение вероятностей (окна учатся на годе → P плавает между
окнами) — абсолютный порог то душит N в ноль, то пропускает всё. Перцентиль автокалибруется.
Методология проекта: пороги ТОЛЬКО перцентильные (запрет абсолютных).

Механика сделки идентична _cls_meta_thr_sim (вход open[t+1], SL 1×ATR по вику приоритетно,
TP 2×ATR по вику, тайм 20h, fee 0.1% RT, 1 позиция на пару).

Запуск: python3 -m target_lab._cls_meta_pct_sim <identifier> [sl_mult tp_mult]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from target_lab._cls_meta_thr_sim import (
    DATA, PAIRS, load_preds, wilder_atr, ppr_gates, pf,
)
import target_lab._cls_meta_thr_sim as base

_IDENT = sys.argv[1] if len(sys.argv) > 1 else "cls_meta_6p_v1"
base.MODELS = f"/home/dev/trade/user-data-ai/models/{_IDENT}/backtesting_predictions"
if len(sys.argv) > 3:
    base.SL_MULT, base.TP_MULT = float(sys.argv[2]), float(sys.argv[3])

QUANTILES = [0.50, 0.60, 0.70, 0.80, 0.90]
ROLL = 720  # окно каузального перцентиля: 30 дней


def main() -> None:
    print(f"\n### CLS-meta: ПЕРЦЕНТИЛЬНЫЙ гейт · {_IDENT} · P(mwin) > rolling-q(30d) · "
          f"SL {base.SL_MULT}/TP {base.TP_MULT}×ATR · тайм 20h")
    hdr = f"{'пара':<6}{'напр':<7}" + "".join(f"{'q'+str(int(q*100)):>16}" for q in QUANTILES)
    print(f"{'':13}" + "".join(f"{'N/WR%/PF':>16}" for _ in QUANTILES))
    print(hdr); print("-" * len(hdr))
    totals = {(q, d): [] for q in QUANTILES for d in ("long", "short")}
    for pair in PAIRS:
        preds = load_preds(pair)
        ohlc = pd.read_feather(f"{DATA}/{pair}_USDT_USDT-1h-futures.feather").set_index("date").sort_index()
        df = ohlc.join(preds[["mwin", "do_predict"]], how="inner")
        df["atr"] = wilder_atr(df)
        lg, sh = ppr_gates(df)
        for d, gate in (("long", lg), ("short", sh)):
            row = f"{pair:<6}{d:<7}"
            for q in QUANTILES:
                thr = df["mwin"].rolling(ROLL, min_periods=168).quantile(q).shift(1)
                sig = gate & (df["do_predict"] == 1) & (df["mwin"] > thr)
                rets = base.simulate(df, sig, is_short=(d == "short"))
                totals[(q, d)] += rets
                wr = 100 * np.mean([r > 0 for r in rets]) if rets else 0
                row += f"{len(rets):>5}/{wr:>4.0f}/{pf(rets):>5.2f}"
            print(row)
    print("-" * len(hdr))
    for d in ("long", "short"):
        row = f"{'ИТОГО':<6}{d:<7}"
        for q in QUANTILES:
            rets = totals[(q, d)]
            wr = 100 * np.mean([r > 0 for r in rets]) if rets else 0
            row += f"{len(rets):>5}/{wr:>4.0f}/{pf(rets):>5.2f}"
        print(row)


if __name__ == "__main__":
    main()
