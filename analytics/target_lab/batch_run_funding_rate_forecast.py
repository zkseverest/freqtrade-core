"""
Batch runner: T19 funding_rate_forecast (h24) — 35 пар (36-парный список минус BTC).

Контекст: на BTC IC=-0.588 — В 3 РАЗА превышает anti-lookahead порог (|IC|>0.20).
Investigation: funding_rate обновляется раз в 8h (шаг-функция на 1h сетке),
horizon=24=3×8h — ТОЧНОЕ кратное цикла funding. target=future_avg-funding_now
и reference=funding_now используют funding_now как ОБЩИЙ ЧЛЕН с разными
знаками → классический construction artifact (как atr_ratio/signed_abs_return
ранее), усиленный 8h-ступенчатой структурой данных (большинство 1h-баров
имеют funding[t+1]==funding[t], что само по себе календарно предсказуемо).

ARCHIVE на BTC уже предрешён (3/5 метрик провалены: Sharpe=-1.17,
Stability σ=3.64, Tradability=0.07%, WR=0.501) — IC здесь НЕ "скрытый эдж",
а артефакт. Батч на 35 парах — для проверки согласованности
(если |IC| везде ~0.5-0.6 одного знака → подтверждает "структурный артефакт
шага funding", не идиосинкразия BTC).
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
from target_lab.targets.funding_rate_forecast import compute as fr_compute, reference_feature as fr_feature

USERDATA_DIR     = "/home/dev/trade/user-data-ai"
EXCHANGE         = "binance"
TIMEFRAME        = "1h"
CANDLE_TYPE      = "futures"
TIMERANGE        = "20250101-20260101"
FEE              = 0.0005
PERIODS_PER_YEAR = 24 * 365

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

HORIZON = 24


def main():
    stamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT.parent / "runs" / "target_lab" / "T19_funding_rate_forecast" / f"{stamp}_35p_1h"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    t0_global = time.time()

    for i, pair in enumerate(PAIRS, 1):
        tag = pair.split("/")[0]
        t0  = time.time()

        try:
            df = load_feather(USERDATA_DIR, EXCHANGE, pair, TIMEFRAME, CANDLE_TYPE, TIMERANGE)
        except FileNotFoundError:
            print(f"[{i:02d}/{len(PAIRS)}] {tag:<8} — файл OHLCV не найден, пропуск")
            rows.append({"pair": tag, "ic": np.nan, "sharpe": np.nan,
                          "winrate": np.nan, "sigma": np.nan, "nan_pct": np.nan})
            continue

        params = {"horizon": HORIZON, "userdata_dir": USERDATA_DIR, "pair": pair,
                  "exchange": EXCHANGE, "timeframe": TIMEFRAME}
        try:
            target  = fr_compute(df, **params)
            feature = fr_feature(df, **params)
            ic      = information_coefficient(feature, target)
            oracle  = oracle_regression(df, target, horizon=HORIZON,
                                         fee=FEE, periods_per_year=PERIODS_PER_YEAR)
            stab    = stability_by_quarter(oracle["pnl"], PERIODS_PER_YEAR)
            nan_pct = target.isna().mean() * 100
        except FileNotFoundError:
            print(f"[{i:02d}/{len(PAIRS)}] {tag:<8} — файл funding_rate не найден, пропуск")
            rows.append({"pair": tag, "ic": np.nan, "sharpe": np.nan,
                          "winrate": np.nan, "sigma": np.nan, "nan_pct": np.nan})
            continue
        except Exception as e:
            print(f"[{i:02d}/{len(PAIRS)}] {tag:<8} — ошибка: {e}")
            rows.append({"pair": tag, "ic": np.nan, "sharpe": np.nan,
                          "winrate": np.nan, "sigma": np.nan, "nan_pct": np.nan})
            continue

        rows.append({"pair": tag, "ic": ic, "sharpe": oracle.get("sharpe", np.nan),
                      "winrate": oracle.get("winrate", np.nan),
                      "sigma": stab.get("std_sharpe", np.nan), "nan_pct": nan_pct})

        elapsed = time.time() - t0
        print(f"[{i:02d}/{len(PAIRS)}] {tag:<8}  IC={ic:+.4f}  Sharpe={oracle.get('sharpe', np.nan):+7.2f}  "
              f"WR={oracle.get('winrate', np.nan):.3f}  NaN%={nan_pct:5.1f}  {elapsed:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "summary.csv", index=False, float_format="%.4f")

    total = time.time() - t0_global

    lines = [
        f"# T19 funding_rate_forecast (h24) — Батч {len(PAIRS)} пар\n\n",
        f"**Период:** {TIMERANGE} | **ТФ:** {TIMEFRAME} | **Дата:** {datetime.now():%Y-%m-%d}\n",
        f"**BTC (отдельный прогон):** IC=-0.588, Sharpe=-1.17, WR=0.501, σ=3.64 → ARCHIVE "
        f"(|IC| превышает anti-lookahead порог 0.20 — diagnosed as 8h-step construction artifact)\n\n",
        f"**IC медиана:** {df_out['ic'].median():+.4f} | "
        f"**|IC|>0.20:** {(df_out['ic'].abs() > 0.20).sum()}/{len(PAIRS)} | "
        f"**NaN% медиана:** {df_out['nan_pct'].median():.2f}%\n\n",
        "| Пара | IC | Oracle Sharpe | WR | σ | NaN% |\n",
        "|------|-----|--------------|-----|-----|------|\n",
    ]
    df_sorted = df_out.sort_values("ic", ascending=False)
    for _, row in df_sorted.iterrows():
        ic_s = f"{row['ic']:+.4f}" if row['ic'] == row['ic'] else "—"
        sh_s = f"{row['sharpe']:+.2f}" if row['sharpe'] == row['sharpe'] else "—"
        wr_s = f"{row['winrate']:.3f}" if row['winrate'] == row['winrate'] else "—"
        sg_s = f"{row['sigma']:.2f}" if row['sigma'] == row['sigma'] else "—"
        nn_s = f"{row['nan_pct']:.1f}%" if row['nan_pct'] == row['nan_pct'] else "—"
        lines.append(f"| {row['pair']} | {ic_s} | {sh_s} | {wr_s} | {sg_s} | {nn_s} |\n")

    lines += [f"\n---\n*Выполнено за {total:.0f}с*\n"]
    (out_dir / "report.md").write_text("".join(lines))

    print(f"\n{'─'*60}")
    print(f"IC медиана: {df_out['ic'].median():+.4f}, |IC|>0.20: {(df_out['ic'].abs() > 0.20).sum()}/{len(PAIRS)}")
    print(f"Результаты: {out_dir}")


if __name__ == "__main__":
    main()
