"""
Batch runner: PPR-Native Structural Target — 36 пар.

Гипотеза: C1-структурные барьеры (prev_high/prev_low) предсказуемее ATR-барьеров.
SL = prev_low/prev_high, TP = close ± tp_mult × C1_range.

Варианты:
  h12_k2   — horizon=12, tp_mult=2.0  (основной, как PPR custom_exit)
  h24_k2   — horizon=24, tp_mult=2.0  (длинный горизонт)
  h12_k1_5 — horizon=12, tp_mult=1.5  (консервативный TP)
  h24_k3   — horizon=24, tp_mult=3.0  (агрессивный TP, крупные движения)

Пороги MODEL_LAB:
  IC > 0.04  |  σ < 1.0  |  WR > 0.55
  MODEL_LAB = IC ✅ AND σ ✅ AND WR ✅
"""
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from target_lab.core.data import load_feather
from target_lab.core.tests import information_coefficient, stability_by_quarter
from target_lab.core.oracle import oracle_regression
from target_lab.targets.ppr_native_structural import (
    compute as ppr_compute,
    reference_feature as ppr_feature,
)

USERDATA_DIR     = "/home/dev/trade/user-data-ai"
EXCHANGE         = "binance"
TIMEFRAME        = "1h"
CANDLE_TYPE      = "futures"
TIMERANGE        = "20250101-20260101"
FEE              = 0.0005
PERIODS_PER_YEAR = 24 * 365

IC_THR    = 0.04
SIGMA_THR = 1.0
WR_THR    = 0.55

PAIRS = [
    "1000SHIB/USDT:USDT", "1INCH/USDT:USDT", "AAVE/USDT:USDT",
    "ADA/USDT:USDT",      "ARPA/USDT:USDT",  "ATOM/USDT:USDT",
    "AVAX/USDT:USDT",     "BAND/USDT:USDT",  "BCH/USDT:USDT",
    "BNB/USDT:USDT",      "BTC/USDT:USDT",   "DASH/USDT:USDT",
    "DOGE/USDT:USDT",     "DOT/USDT:USDT",   "EGLD/USDT:USDT",
    "ENJ/USDT:USDT",      "ETH/USDT:USDT",   "FIL/USDT:USDT",
    "HBAR/USDT:USDT",     "IOTA/USDT:USDT",  "LINK/USDT:USDT",
    "LTC/USDT:USDT",      "NEAR/USDT:USDT",  "OP/USDT:USDT",
    "POL/USDT:USDT",      "QTUM/USDT:USDT",  "SOL/USDT:USDT",
    "SUI/USDT:USDT",      "SUSHI/USDT:USDT", "TAO/USDT:USDT",
    "TON/USDT:USDT",      "TRX/USDT:USDT",   "XLM/USDT:USDT",
    "XMR/USDT:USDT",      "XRP/USDT:USDT",   "ZEC/USDT:USDT",
]

VARIANTS = [
    {"name": "h12_k2",   "params": {"horizon": 12, "tp_mult": 2.0}},
    {"name": "h24_k2",   "params": {"horizon": 24, "tp_mult": 2.0}},
    {"name": "h12_k1_5", "params": {"horizon": 12, "tp_mult": 1.5}},
    {"name": "h24_k3",   "params": {"horizon": 24, "tp_mult": 3.0}},
]


def verdict(ic: float, sigma: float, wr: float) -> str:
    def ok(v, thr, higher=True):
        return (v > thr) if higher else (v < thr)
    ic_ok    = ok(abs(ic), IC_THR)
    sigma_ok = ok(sigma,   SIGMA_THR, higher=False)
    wr_ok    = ok(wr,      WR_THR)
    if ic_ok and sigma_ok and wr_ok:
        return "MODEL_LAB"
    elif sum([ic_ok, sigma_ok, wr_ok]) >= 2:
        return "REWORK"
    return "ARCHIVE"


def main():
    stamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = ROOT / "runs" / "target_lab" / f"batch_{stamp}_ppr_native_structural_1h"
    batch_dir.mkdir(parents=True, exist_ok=True)

    rows      = []
    t0_global = time.time()

    for i, pair in enumerate(PAIRS, 1):
        tag = pair.replace("/USDT:USDT", "").replace("/", "")
        t0  = time.time()
        try:
            df = load_feather(USERDATA_DIR, EXCHANGE, pair, TIMEFRAME, CANDLE_TYPE, TIMERANGE)
        except FileNotFoundError:
            print(f"[{i:02d}/{len(PAIRS)}] {tag:<12} — файл не найден")
            continue

        for v in VARIANTS:
            vname, params = v["name"], v["params"]
            try:
                target  = ppr_compute(df, **params)
                feature = ppr_feature(df, **params)
                oracle  = oracle_regression(
                    df, target, horizon=params["horizon"],
                    fee=FEE, periods_per_year=PERIODS_PER_YEAR,
                )
                ic   = information_coefficient(feature, target)
                stab = stability_by_quarter(oracle["pnl"], PERIODS_PER_YEAR)
                dec  = verdict(ic, stab["std_sharpe"], oracle["winrate"])
            except Exception as e:
                dec  = "ERROR"
                ic, oracle, stab = np.nan, {}, {}
                print(f"    ⚠️  {tag} {vname}: {e}")

            rows.append({
                "pair":       tag,
                "variant":    vname,
                "decision":   dec,
                "ic":         ic,
                "sharpe":     oracle.get("sharpe",   np.nan),
                "winrate":    oracle.get("winrate",  np.nan),
                "n_trades":   oracle.get("n_trades", 0),
                "sigma":      stab.get("std_sharpe", np.nan),
                "mean_sharpe": stab.get("mean_sharpe", np.nan),
            })

        elapsed = time.time() - t0
        n_ml = sum(1 for r in rows[-len(VARIANTS):] if r["decision"] == "MODEL_LAB")
        print(f"[{i:02d}/{len(PAIRS)}] {tag:<14} {elapsed:.1f}s  MODEL_LAB={n_ml}/{len(VARIANTS)}")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(batch_dir / "summary.csv", index=False, float_format="%.4f")

    # ─── Отчёт ───────────────────────────────────────────────────────────────
    lines = [
        "# PPR-Native Structural Target — 36 пар\n\n",
        f"**Таргет:** first-hit по prev_high/prev_low × tp_mult\n",
        f"**Период:** {TIMERANGE} | **ТФ:** {TIMEFRAME} | **Дата:** {datetime.now().strftime('%Y-%m-%d')}\n\n",
        "**MODEL_LAB:** IC > 0.04 AND σ < 1.0 AND WR > 0.55\n\n",
    ]

    for vd in VARIANTS:
        vname = vd["name"]
        sub   = df_out[df_out["variant"] == vname].copy()
        srt   = sub.sort_values("sigma")
        n_ml  = (sub.decision == "MODEL_LAB").sum()
        n_rw  = (sub.decision == "REWORK").sum()
        n_lt1 = (sub.sigma < 1.0).sum()
        n_lt2 = (sub.sigma < 2.0).sum()
        lines += [
            f"## {vname}\n\n",
            f"MODEL_LAB: **{n_ml}/36** | REWORK: {n_rw}/36 | σ<1.0: {n_lt1}/36 | σ<2.0: {n_lt2}/36\n",
            f"Медианы: IC={sub.ic.median():.3f} | WR={sub.winrate.median():.3f} | σ={sub.sigma.median():.3f}\n\n",
            "| Пара | IC | WR | σ | Sharpe | Вердикт |\n",
            "|------|----|----|----|--------|--------|\n",
        ]
        for _, row in srt.iterrows():
            flag = "🟢" if row["sigma"] < 1.0 else ("🟡" if row["sigma"] < 2.0 else "🟠")
            lines.append(
                f"| {row['pair']:<12} | {row['ic']:+.3f} | {row['winrate']:.3f} | "
                f"{flag}{row['sigma']:.3f} | {row['sharpe']:.1f} | {row['decision']} |\n"
            )
        lines.append("\n")

    # Топ-20 по σ (все варианты, лучший для каждой пары)
    best = df_out.loc[df_out.groupby("pair")["sigma"].idxmin()].sort_values("sigma")
    lines += [
        "## Топ-20 пар по σ (лучший вариант для каждой пары)\n\n",
        "| # | Пара | Вариант | IC | WR | σ | Sharpe | Вердикт |\n",
        "|---|------|---------|----|----|---|--------|--------|\n",
    ]
    for rank, (_, row) in enumerate(best.head(20).iterrows(), 1):
        flag = "🟢" if row["sigma"] < 1.0 else ("🟡" if row["sigma"] < 2.0 else "🟠")
        lines.append(
            f"| {rank} | **{row['pair']}** | {row['variant']} | {row['ic']:+.3f} | "
            f"{row['winrate']:.3f} | {flag}{row['sigma']:.3f} | {row['sharpe']:.1f} | {row['decision']} |\n"
        )

    total = time.time() - t0_global
    lines.append(f"\n---\n*Выполнено за {total:.0f}с*\n")
    report_path = batch_dir / "report.md"
    report_path.write_text("".join(lines))

    print(f"\n{'─'*60}")
    print(f"Готово: {len(PAIRS)} пар × {len(VARIANTS)} вариантов за {total:.0f}с")
    print(f"MODEL_LAB: {(df_out.decision=='MODEL_LAB').sum()}  "
          f"σ<1.0: {(df_out.sigma<1.0).sum()}  "
          f"σ<2.0: {(df_out.sigma<2.0).sum()}")
    print(f"Результаты: {batch_dir}")


if __name__ == "__main__":
    main()
