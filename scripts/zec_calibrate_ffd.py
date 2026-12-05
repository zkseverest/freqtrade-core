"""Трек B (FFD): квантили предсказаний для калибровки порогов плеч A/B1/B2/C.

Отличие от `zec_calibrate_thresholds.py`: сетка квантилей включает q40 и q45 — рабочая
точка линии ZEC (Z-7) стоит именно там (`meta_min_r` = q45, `mae_veto_max` = q40).
Смена фичсета сдвигает распределение предсказаний, поэтому пороги каждого плеча берутся
в ОДИНАКОВЫХ перцентилях, а не в одинаковых абсолютных значениях (§3 п.2 журнала LdP).

Запуск на VPS-2 (модели лежат там):
  docker run --rm -v /root/freqtrade-ai/models:/mnt/models \
    -v /root/freqtrade-ai/scripts:/scripts --entrypoint python3 \
    freqtrade-ai-freqtrade-freqai /scripts/zec_calibrate_ffd.py zec_ffd_B1_cal [...]
"""
from __future__ import annotations

import glob
import sys

import pandas as pd

QS = [0.25, 0.35, 0.40, 0.45, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90]
HEADS = {"мета": "&-trend_slope", "MAE": "&-mae", "vol": "&-vol_ratio"}


def report(ident: str) -> None:
    files = sorted(glob.glob(f"/mnt/models/{ident}/backtesting_predictions/*.feather"))
    if not files:
        print(f"[{ident}] нет файлов предсказаний")
        return
    df = pd.concat([pd.read_feather(f) for f in files], ignore_index=True)
    print(f"\n=== {ident} | окон {len(files)} | строк {len(df)} ===")
    hdr = "голова     " + "".join(f"{f'q{int(q*100)}':>9s}" for q in QS)
    print(hdr)
    for label, col in HEADS.items():
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        print(f"{label:10s} " + "".join(f"{s.quantile(q):9.4f}" for q in QS))
    if "&-trend_slope" in df.columns:
        s = pd.to_numeric(df["&-trend_slope"], errors="coerce").dropna()
        print(f"  мета: mean {s.mean():+.4f}, std {s.std():.4f}, n {len(s)}")


def main() -> None:
    idents = sys.argv[1:] or ["zec_ffd_B1_cal", "zec_ffd_B2_cal", "zec_ffd_C_cal"]
    for ident in idents:
        report(ident)
    print("\nПороги плеча = q45 (мета) и q40 (MAE) — те же перцентили, что у рабочей точки Z-7.")


if __name__ == "__main__":
    main()
