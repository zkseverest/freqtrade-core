"""Z-5: калибровка порогов гейтов по РАСПРЕДЕЛЕНИЮ предсказаний ZEC.

Правило линии (§C-2 п.5): абсолютные пороги других пар не переносятся. На SOL перенесённое
от ETH MAE-вето 0.9 оказалось мис-калибровано (медиана предсказания MAE на SOL = 1.17, вето
почти не срабатывало). Здесь пороги задаются ПЕРЦЕНТИЛЯМИ фактических предсказаний ZEC:
  meta_min_r   ≈ q60–q70 предсказаний меты (&-trend_slope)
  mae_veto_max ≈ q70–q80 предсказаний MAE  (&-mae)

Источник — `models/<identifier>/backtesting_predictions/*.feather` (по окну walk-forward).
Запускается на VPS-2 внутри контейнера (там лежат модели).

Запуск: docker run --rm -v /root/freqtrade-ai/models:/mnt/models \
          -v /root/freqtrade-ai/scripts:/scripts --entrypoint python3 \
          freqtrade-ai-freqtrade-freqai /scripts/zec_calibrate_thresholds.py <identifier>
"""
from __future__ import annotations

import glob
import sys

import pandas as pd

IDENT = sys.argv[1] if len(sys.argv) > 1 else "zec_ml0_cal"
QS = [0.1, 0.25, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 0.95]


def main() -> None:
    files = sorted(glob.glob(f"/mnt/models/{IDENT}/backtesting_predictions/*.feather"))
    if not files:
        print(f"нет файлов предсказаний для {IDENT}")
        return
    df = pd.concat([pd.read_feather(f) for f in files], ignore_index=True)
    print(f"# identifier={IDENT}: окон {len(files)}, строк {len(df)}")
    if "do_predict" in df:
        ok = df["do_predict"] == 1
        print(f"# do_predict==1: {int(ok.sum())} ({100*ok.mean():.1f}%) — "
              f"остальные отсечены DI-фильтром")
        df = df[ok]

    for col, label in [("&-trend_slope", "МЕТА (исход сетапа, R)"),
                       ("&-mae", "MAE (ход против, R)"),
                       ("&-vol_ratio", "VOL (percentile)")]:
        if col not in df:
            continue
        s = df[col].dropna()
        print(f"\n=== {label} — {col} ===")
        print(f"n={len(s)}  среднее={s.mean():+.4f}  std={s.std():.4f}  "
              f"мин={s.min():+.4f}  макс={s.max():+.4f}")
        qs = s.quantile(QS)
        print("  " + "  ".join(f"q{int(q*100)}={qs[q]:+.3f}" for q in QS))

    meta, mae = df.get("&-trend_slope"), df.get("&-mae")
    if meta is not None:
        print("\n" + "=" * 72)
        print("РЕКОМЕНДУЕМЫЕ СТАРТОВЫЕ ПОРОГИ (дефолт Z-5)")
        print("=" * 72)
        for q in (0.6, 0.65, 0.7):
            v = meta.quantile(q)
            keep = 100 * (meta > v).mean()
            print(f"  meta_min_r = {v:+.3f}  (q{int(q*100)}) → пропускает {keep:.0f}% баров-сетапов")
    if mae is not None:
        for q in (0.7, 0.75, 0.8):
            v = mae.quantile(q)
            keep = 100 * (mae < v).mean()
            print(f"  mae_veto_max = {v:.3f}  (q{int(q*100)}) → пропускает {keep:.0f}% баров-сетапов")


if __name__ == "__main__":
    main()
