"""
Batch runner: T18 volume_regime_shift (p48_h24) — 35 пар (36-парный список минус BTC).

Контекст: на BTC IC=0.291, Oracle Sharpe=-10.6 — ОБА показателя превышают
анти-lookahead пороги (IC>0.20, |Sharpe|>8, см. чеклист в 05-target-analyst.md).
Investigation на BTC показал:
  - формула shift(-N) корректна (raw corr(vol_past24, vol_future24)=0.43 —
    ДАЖЕ ВЫШЕ ratio-IC, т.е. нормализация на vol_now48 не инфлирует, а
    сглаживает сырую автокорреляцию объёма)
  - похоже на genuine volume-clustering, НО |Sharpe|=10.6 необычно велик —
    может быть BTC-2025-специфичной связью "объём↑ → цена↓" (паника на росте
    объёма), а не универсальным законом.

Цель батча: проверить СОГЛАСОВАННОСТЬ знака и порядка величины IC/Sharpe
по 35 парам. Согласованный знак на большинстве пар → реальный эффект
volume-clustering + asymmetric volume-direction. Разнонаправленные знаки →
шум/артефакт одного актива/периода (по методологии T16/T17).
"""
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent))

from target_lab.core.data import load_feather
from target_lab.core.tests import information_coefficient, stability_by_quarter
from target_lab.core.oracle import oracle_regression
from target_lab.targets.volume_regime_shift import compute as vrs_compute, reference_feature as vrs_feature

USERDATA_DIR     = "/home/dev/trade/user-data-ai"
EXCHANGE         = "binance"
TIMEFRAME        = "1h"
CANDLE_TYPE      = "futures"
TIMERANGE        = "20250101-20260101"
FEE              = 0.0005
PERIODS_PER_YEAR = 24 * 365

# 36-парный список (T05 extrema) минус BTC — 35 пар
PAIRS = [
    "1000SHIB/USDT:USDT", "1INCH/USDT:USDT", "AAVE/USDT:USDT",
    "ADA/USDT:USDT",      "ARPA/USDT:USDT",  "ATOM/USDT:USDT",
    "AVAX/USDT:USDT",     "BAND/USDT:USDT",  "BCH/USDT:USDT",
    "BNB/USDT:USDT",                         "DASH/USDT:USDT",
    "DOGE/USDT:USDT",     "DOT/USDT:USDT",   "EGLD/USDT:USDT",
    "ENJ/USDT:USDT",      "ETH/USDT:USDT",   "FIL/USDT:USDT",
    "HBAR/USDT:USDT",     "IOTA/USDT:USDT",  "LINK/USDT:USDT",
    "LTC/USDT:USDT",      "NEAR/USDT:USDT",  "OP/USDT:USDT",
    "POL/USDT:USDT",      "QTUM/USDT:USDT",  "SOL/USDT:USDT",
    "SUI/USDT:USDT",      "SUSHI/USDT:USDT", "TAO/USDT:USDT",
    "TON/USDT:USDT",      "TRX/USDT:USDT",   "XLM/USDT:USDT",
    "XMR/USDT:USDT",      "XRP/USDT:USDT",   "ZEC/USDT:USDT",
]

PARAMS = {"vol_period": 48, "horizon": 24}

IC_HI = 0.04
IC_LO = 0.02


def ic_verdict(ic: float) -> str:
    if ic != ic:
        return "ERROR"
    if abs(ic) > IC_HI:
        return "REWORK+"
    if abs(ic) > IC_LO:
        return "REWORK"
    return "ARCHIVE"


def main():
    stamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT.parent / "runs" / "target_lab" / "T18_volume_regime_shift" / f"{stamp}_35p_1h"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    t0_global = time.time()

    for i, pair in enumerate(PAIRS, 1):
        tag = pair.split("/")[0]
        t0  = time.time()

        try:
            df = load_feather(USERDATA_DIR, EXCHANGE, pair, TIMEFRAME, CANDLE_TYPE, TIMERANGE)
        except FileNotFoundError:
            print(f"[{i:02d}/{len(PAIRS)}] {tag:<8} — файл не найден, пропуск")
            rows.append({"pair": tag, "ic": np.nan, "sharpe": np.nan,
                          "winrate": np.nan, "sigma": np.nan, "decision": "NO_DATA"})
            continue

        try:
            target  = vrs_compute(df, **PARAMS)
            feature = vrs_feature(df, **PARAMS)
            ic      = information_coefficient(feature, target)
            oracle  = oracle_regression(df, target, horizon=PARAMS["horizon"],
                                         fee=FEE, periods_per_year=PERIODS_PER_YEAR)
            stab    = stability_by_quarter(oracle["pnl"], PERIODS_PER_YEAR)
            dec     = ic_verdict(ic)
        except Exception as e:
            print(f"[{i:02d}/{len(PAIRS)}] {tag:<8} — ошибка: {e}")
            rows.append({"pair": tag, "ic": np.nan, "sharpe": np.nan,
                          "winrate": np.nan, "sigma": np.nan, "decision": "ERROR"})
            continue

        rows.append({
            "pair": tag, "ic": ic,
            "sharpe": oracle.get("sharpe", np.nan),
            "winrate": oracle.get("winrate", np.nan),
            "sigma": stab.get("std_sharpe", np.nan),
            "decision": dec,
        })

        elapsed = time.time() - t0
        print(f"[{i:02d}/{len(PAIRS)}] {tag:<8}  IC={ic:+.4f}  Sharpe={oracle.get('sharpe', np.nan):+7.2f}  "
              f"WR={oracle.get('winrate', np.nan):.3f}  {dec:<8}  {elapsed:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "summary.csv", index=False, float_format="%.4f")

    total = time.time() - t0_global
    n_pos = (df_out["ic"] > 0.02).sum()
    n_neg = (df_out["ic"] < -0.02).sum()
    n_interesting = (df_out["decision"].isin(["REWORK", "REWORK+"])).sum()

    lines = [
        f"# T18 volume_regime_shift (p48_h24) — Батч {len(PAIRS)} пар\n\n",
        f"**Период:** {TIMERANGE} | **ТФ:** {TIMEFRAME} | **Дата:** {datetime.now():%Y-%m-%d}\n",
        f"**BTC (отдельный прогон):** IC=+0.291, Sharpe=-10.60, WR=0.422, σ=10.65 → REWORK "
        f"(но IC/Sharpe превышают anti-lookahead пороги — investigation в коде)\n\n",
        f"**Итог:** REWORK/REWORK+ = {n_interesting}/{len(PAIRS)} | "
        f"IC>0.02: {n_pos} | IC<-0.02: {n_neg} | IC медиана: {df_out['ic'].median():+.4f}\n\n",
        "| Пара | IC | Oracle Sharpe | WR | σ | Решение |\n",
        "|------|-----|--------------|-----|-----|---------|\n",
    ]
    df_sorted = df_out.sort_values("ic", ascending=False)
    for _, row in df_sorted.iterrows():
        ic_s = f"{row['ic']:+.4f}" if row['ic'] == row['ic'] else "—"
        sh_s = f"{row['sharpe']:+.2f}" if row['sharpe'] == row['sharpe'] else "—"
        wr_s = f"{row['winrate']:.3f}" if row['winrate'] == row['winrate'] else "—"
        sg_s = f"{row['sigma']:.2f}" if row['sigma'] == row['sigma'] else "—"
        lines.append(f"| {row['pair']} | {ic_s} | {sh_s} | {wr_s} | {sg_s} | {row['decision']} |\n")

    lines += [
        f"\n---\n*Выполнено за {total:.0f}с*\n",
    ]

    (out_dir / "report.md").write_text("".join(lines))

    print(f"\n{'─'*60}")
    print(f"REWORK/REWORK+ = {n_interesting}/{len(PAIRS)}, IC>0: {n_pos}, IC<0: {n_neg}, медиана={df_out['ic'].median():+.4f}")
    print(f"Результаты: {out_dir}")


if __name__ == "__main__":
    main()
