"""
Batch runner: PPR-Native Structural — REWORK 1 (длинные горизонты).

Гипотеза: σ(h) убывает с ростом горизонта (h12→20, h24→3.4).
Тест h36_k3 и h48_k3 на 8 лучших парах по σ из предыдущего прогона.

Ожидание: σ < 1.0 для HBAR, XLM, AVAX, XMR, XRP, TON при h36–h48.
DASH уже MODEL_LAB (h24_k3: σ=0.502) — используется как контрольная точка.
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

# 8 лучших пар по σ из прогона batch_20260518_083944 + DASH контроль
PAIRS = [
    "DASH/USDT:USDT",
    "HBAR/USDT:USDT",
    "XLM/USDT:USDT",
    "1000SHIB/USDT:USDT",
    "AVAX/USDT:USDT",
    "XMR/USDT:USDT",
    "XRP/USDT:USDT",
    "TON/USDT:USDT",
]

VARIANTS = [
    {"name": "h24_k3",  "params": {"horizon": 24, "tp_mult": 3.0}},  # baseline из прогона
    {"name": "h36_k3",  "params": {"horizon": 36, "tp_mult": 3.0}},
    {"name": "h48_k3",  "params": {"horizon": 48, "tp_mult": 3.0}},
    {"name": "h36_k4",  "params": {"horizon": 36, "tp_mult": 4.0}},  # шире TP при длинном горизонте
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
    batch_dir = ROOT / "runs" / "target_lab" / f"batch_{stamp}_ppr_native_rework1_8pairs"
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
                "pair":        tag,
                "variant":     vname,
                "decision":    dec,
                "ic":          ic,
                "sharpe":      oracle.get("sharpe",   np.nan),
                "winrate":     oracle.get("winrate",  np.nan),
                "n_trades":    oracle.get("n_trades", 0),
                "sigma":       stab.get("std_sharpe", np.nan),
                "mean_sharpe": stab.get("mean_sharpe", np.nan),
            })

        elapsed = time.time() - t0
        best_sigma = min(r["sigma"] for r in rows[-len(VARIANTS):] if not np.isnan(r["sigma"]))
        n_ml = sum(1 for r in rows[-len(VARIANTS):] if r["decision"] == "MODEL_LAB")
        print(f"[{i:02d}/{len(PAIRS)}] {tag:<12} {elapsed:.1f}s  MODEL_LAB={n_ml}/{len(VARIANTS)}  best_σ={best_sigma:.3f}")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(batch_dir / "summary.csv", index=False, float_format="%.4f")

    # ─── Отчёт ───────────────────────────────────────────────────────────────
    lines = [
        "# PPR-Native Structural — REWORK 1 (длинные горизонты, 8 пар)\n\n",
        f"**Таргет:** first-hit по prev_high/prev_low × tp_mult\n",
        f"**Период:** {TIMERANGE} | **ТФ:** {TIMEFRAME} | **Дата:** {datetime.now().strftime('%Y-%m-%d')}\n\n",
        "**Baseline:** h24_k3 (из прогона 2026-05-18) | **Новые варианты:** h36_k3, h48_k3, h36_k4\n\n",
        "**MODEL_LAB:** IC > 0.04 AND σ < 1.0 AND WR > 0.55\n\n",
    ]

    for vd in VARIANTS:
        vname = vd["name"]
        sub   = df_out[df_out["variant"] == vname].copy().sort_values("sigma")
        n_ml  = (sub.decision == "MODEL_LAB").sum()
        n_rw  = (sub.decision == "REWORK").sum()
        n_lt1 = (sub.sigma < 1.0).sum()
        n_lt2 = (sub.sigma < 2.0).sum()
        lines += [
            f"## {vname}\n\n",
            f"MODEL_LAB: **{n_ml}/{len(PAIRS)}** | REWORK: {n_rw}/{len(PAIRS)} | σ<1.0: {n_lt1}/{len(PAIRS)} | σ<2.0: {n_lt2}/{len(PAIRS)}\n",
            f"Медианы: IC={sub.ic.median():.3f} | WR={sub.winrate.median():.3f} | σ={sub.sigma.median():.3f}\n\n",
            "| Пара | IC | WR | σ | mean Sharpe | Вердикт |\n",
            "|------|----|----|----|-------------|--------|\n",
        ]
        for _, row in sub.iterrows():
            flag = "🟢" if row["sigma"] < 1.0 else ("🟡" if row["sigma"] < 2.0 else "🟠")
            lines.append(
                f"| {row['pair']:<12} | {row['ic']:+.3f} | {row['winrate']:.3f} | "
                f"{flag}{row['sigma']:.3f} | {row['mean_sharpe']:.1f} | {row['decision']} |\n"
            )
        lines.append("\n")

    # Сводная таблица σ по парам × вариантам
    lines += [
        "## Динамика σ по горизонтам (каждая пара)\n\n",
        "| Пара | h24_k3 (baseline) | h36_k3 | h48_k3 | h36_k4 | Лучший |\n",
        "|------|:---:|:---:|:---:|:---:|:---:|\n",
    ]
    for pair in [p.replace("/USDT:USDT", "") for p in PAIRS]:
        row_vals = []
        for vname in ["h24_k3", "h36_k3", "h48_k3", "h36_k4"]:
            r = df_out[(df_out.pair == pair) & (df_out.variant == vname)]
            if r.empty:
                row_vals.append("—")
            else:
                s = r.iloc[0]["sigma"]
                flag = "🟢" if s < 1.0 else ("🟡" if s < 2.0 else "🟠")
                row_vals.append(f"{flag}{s:.3f}")
        best_r = df_out[df_out.pair == pair].loc[df_out[df_out.pair == pair]["sigma"].idxmin()]
        lines.append(f"| **{pair}** | {' | '.join(row_vals)} | {best_r['variant']} |\n")

    total = time.time() - t0_global
    lines.append(f"\n---\n*Выполнено за {total:.0f}с*\n")
    (batch_dir / "report.md").write_text("".join(lines))

    n_ml_total = (df_out.decision == "MODEL_LAB").sum()
    print(f"\n{'─'*60}")
    print(f"Готово: {len(PAIRS)} пар × {len(VARIANTS)} вариантов за {total:.0f}с")
    print(f"MODEL_LAB: {n_ml_total}  σ<1.0: {(df_out.sigma<1.0).sum()}  σ<2.0: {(df_out.sigma<2.0).sum()}")
    print(f"Результаты: {batch_dir}")


if __name__ == "__main__":
    main()
