"""
Batch runner: Triple Barrier (Lopez de Prado) — 36 пар.

Варианты (по итогам BTC-анализа 16.05.2026):
  N12_K2   — горизонт 12h, TP_K=2.0 (лучший IC для BTC: 0.040)
  N24_K1_5 — горизонт 24h, TP_K=1.5 (лучший σ для BTC: 2.3)
  N24_K2   — горизонт 24h, TP_K=2.0 (средний вариант)

Таргет: +1 (лонг TP сработал первым), -1 (шорт TP первым), 0 (тайм-аут).
Oracle: standard regression oracle, threshold = 0.5 × std({-1,0,+1}) ≈ 0.4
→ торгует только на ±1 лейблах, пропускает боковик (0).

Пороги MODEL_LAB (стандартные, без Tradability — неприменима для {-1,0,+1}):
  IC       > 0.04   (Spearman)
  σ Sharpe < 1.0
  WR       > 0.55
  Oracle Sharpe > 2.5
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
from target_lab.core.tests import basic_stats, information_coefficient, stability_by_quarter
from target_lab.core.oracle import oracle_regression
from target_lab.targets.triple_barrier import compute as tb_compute, reference_feature as tb_feature

# ─── Конфигурация ────────────────────────────────────────────────────────────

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
    {"name": "N12_K2",   "params": {"horizon": 12, "TP_K": 2.0, "atr_period": 14}},
    {"name": "N24_K1_5", "params": {"horizon": 24, "TP_K": 1.5, "atr_period": 14}},
    {"name": "N24_K2",   "params": {"horizon": 24, "TP_K": 2.0, "atr_period": 14}},
]

IC_THR     = 0.04
SIGMA_THR  = 1.0
WR_THR     = 0.55
SHARPE_THR = 2.5

# ─── Вердикт ─────────────────────────────────────────────────────────────────

def tb_verdict(ic, sigma, wr, sharpe) -> str:
    def ok(v, thr, higher=True):
        return (not np.isnan(v)) and (v > thr if higher else v < thr)
    ic_ok     = ok(abs(ic),   IC_THR)
    sigma_ok  = ok(sigma,     SIGMA_THR,  higher=False)
    wr_ok     = ok(wr,        WR_THR)
    sharpe_ok = ok(sharpe,    SHARPE_THR)
    if ic_ok and sigma_ok and wr_ok:
        return "MODEL_LAB"
    elif sum([ic_ok, sigma_ok, wr_ok, sharpe_ok]) >= 2:
        return "REWORK"
    return "ARCHIVE"

# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    stamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = ROOT / "runs" / "target_lab" / f"batch_{stamp}_triple_barrier_1h"
    batch_dir.mkdir(parents=True, exist_ok=True)

    rows      = []
    t0_global = time.time()

    for i, pair in enumerate(PAIRS, 1):
        tag = pair.replace("/USDT:USDT", "").replace("/", "")
        t0  = time.time()

        try:
            df = load_feather(USERDATA_DIR, EXCHANGE, pair, TIMEFRAME, CANDLE_TYPE, TIMERANGE)
        except FileNotFoundError:
            print(f"[{i:02d}/{len(PAIRS)}] {tag:<12} — файл не найден, пропуск")
            continue

        for v in VARIANTS:
            vname  = v["name"]
            params = v["params"]
            try:
                target  = tb_compute(df, **params)
                feature = tb_feature(df, **params)
                oracle  = oracle_regression(df, target, horizon=params["horizon"],
                                            fee=FEE, periods_per_year=PERIODS_PER_YEAR)
                ic      = information_coefficient(feature, target)
                stab    = stability_by_quarter(oracle["pnl"], PERIODS_PER_YEAR)
                decision = tb_verdict(
                    ic, stab["std_sharpe"], oracle["winrate"], oracle["sharpe"]
                )
            except Exception as e:
                decision = f"ERROR"
                ic, oracle, stab = np.nan, {}, {}

            rows.append({
                "pair":     tag,
                "variant":  vname,
                "decision": decision,
                "ic":       ic,
                "sharpe":   oracle.get("sharpe",  np.nan),
                "winrate":  oracle.get("winrate", np.nan),
                "n_trades": oracle.get("n_trades", 0),
                "sigma":    stab.get("std_sharpe", np.nan),
                "mean_sharpe": stab.get("mean_sharpe", np.nan),
            })

        elapsed = time.time() - t0
        n_ml = sum(1 for r in rows[-len(VARIANTS):] if r["decision"] == "MODEL_LAB")
        print(f"[{i:02d}/{len(PAIRS)}] {tag:<12} ✅  {elapsed:.1f}s  MODEL_LAB={n_ml}/{len(VARIANTS)}")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(batch_dir / "summary.csv", index=False, float_format="%.4f")

    # ─── Быстрый отчёт ───────────────────────────────────────────────────────
    report_lines = [
        "# Batch: Triple Barrier — 36 пар\n",
        f"**Период:** {TIMERANGE} | **ТФ:** {TIMEFRAME} | **Дата:** {datetime.now().strftime('%Y-%m-%d')}\n",
        f"**Варианты:** {[v['name'] for v in VARIANTS]}\n",
        "**MODEL_LAB:** IC > 0.04 AND σ < 1.0 AND WR > 0.55\n\n",
    ]

    for vname in [v["name"] for v in VARIANTS]:
        sub = df_out[df_out["variant"] == vname].copy()
        sub_sorted = sub.sort_values("sigma")
        n_ml   = (sub["decision"] == "MODEL_LAB").sum()
        n_rw   = (sub["decision"] == "REWORK").sum()
        n_lt1  = (sub["sigma"] < 1.0).sum()
        n_lt2  = (sub["sigma"] < 2.0).sum()
        ic_med  = sub["ic"].median()
        wr_med  = sub["winrate"].median()
        sig_med = sub["sigma"].median()

        report_lines += [
            f"## Вариант: {vname}\n\n",
            f"MODEL_LAB: **{n_ml}/36** | REWORK: {n_rw}/36 | σ<1.0: {n_lt1}/36 | σ<2.0: {n_lt2}/36\n",
            f"Медианы: IC={ic_med:.3f} | WR={wr_med:.3f} | σ={sig_med:.3f}\n\n",
            "| # | Пара | IC | WR | σ | Sharpe | n_trades | Вердикт |\n",
            "|---|------|----|----|----|--------|----------|---------|\n",
        ]
        for _, row in sub_sorted.iterrows():
            report_lines.append(
                f"| | {row['pair']:<12} | {row['ic']:+.3f} | {row['winrate']:.3f} | "
                f"{row['sigma']:.3f} | {row['sharpe']:.1f} | {int(row['n_trades'])} | {row['decision']} |\n"
            )
        report_lines.append("\n")

    # Лучшие пары по σ (все варианты, берём min σ по паре)
    best = df_out.loc[df_out.groupby("pair")["sigma"].idxmin()].sort_values("sigma")
    report_lines += [
        "## Топ пар по стабильности (лучший вариант)\n\n",
        "| # | Пара | Вариант | IC | WR | σ | Вердикт |\n",
        "|---|------|---------|----|----|---|--------|\n",
    ]
    for rank, (_, row) in enumerate(best.head(20).iterrows(), 1):
        flag = "🟢" if row["sigma"] < 1.0 else ("🟡" if row["sigma"] < 2.0 else "🟠")
        report_lines.append(
            f"| {rank} | **{row['pair']}** | {row['variant']} | {row['ic']:+.3f} | "
            f"{row['winrate']:.3f} | {flag} {row['sigma']:.3f} | {row['decision']} |\n"
        )

    total = time.time() - t0_global
    report_lines.append(f"\n---\n*Выполнено за {total:.0f}с*\n")

    (batch_dir / "report.md").write_text("".join(report_lines))
    print(f"\n{'─'*60}")
    print(f"Готово: {len(PAIRS)} пар × {len(VARIANTS)} вариантов за {total:.0f}с")
    print(f"MODEL_LAB всего: {(df_out['decision']=='MODEL_LAB').sum()}")
    print(f"Результаты: {batch_dir}")


if __name__ == "__main__":
    main()
