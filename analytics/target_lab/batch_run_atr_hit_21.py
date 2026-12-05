"""
Batch runner: T12 atr_hit_21 — 17 пар (v9_filt production whitelist).

Таргет: TP=2×ATR, SL=1×ATR, N=12h (действующий gate_level=2 в v11b).
  +1  →  high[t+1..t+12] >= entry + 2×ATR(14) раньше чем low <= entry - 1×ATR
  -1  →  low[t+1..t+12]  <= entry - 2×ATR(14) раньше чем high >= entry + 1×ATR
   0  →  тайм-аут (ни один TP не сработал)

Цель батча: проверить IC и stability по всем 17 парам до начала обучения.
Бенчмарк: v9_filt (PF 1.835, Calmar 137, DD 6.7%, WR 48.2%).

MODEL_LAB (адаптированные для barrier-таргета, без Tradability):
  IC       > 0.02   (Spearman)
  σ Sharpe < 2.0    (ослаблено vs стандартных 1.0 — barrier структурно нестабилен)
  WR       > 0.55
  Oracle Sharpe > 2.5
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
from target_lab.core.tests import basic_stats, information_coefficient, stability_by_quarter
from target_lab.core.oracle import oracle_regression
from target_lab.targets.atr_hit_21 import compute as hit_compute, reference_feature as hit_feature

# ─── Конфигурация ─────────────────────────────────────────────────────────────

USERDATA_DIR     = "/home/dev/trade/user-data-ai"
EXCHANGE         = "binance"
TIMEFRAME        = "1h"
CANDLE_TYPE      = "futures"
TIMERANGE        = "20250101-20260101"
FEE              = 0.0005
PERIODS_PER_YEAR = 24 * 365

# v9_filt production whitelist (17 пар)
PAIRS = [
    "ETH/USDT:USDT",
    "BNB/USDT:USDT",
    "DOGE/USDT:USDT",
    "AAVE/USDT:USDT",
    "ADA/USDT:USDT",
    "IOTA/USDT:USDT",
    "ZEC/USDT:USDT",
    "FIL/USDT:USDT",
    "TON/USDT:USDT",
    "QTUM/USDT:USDT",
    "1INCH/USDT:USDT",
    "EGLD/USDT:USDT",
    "BAND/USDT:USDT",
    "ATOM/USDT:USDT",
    "BCH/USDT:USDT",
    "TAO/USDT:USDT",
    "OP/USDT:USDT",
]

# Только основной вариант (gate_level=2 в v9_filt/v11b)
VARIANT = {"name": "N12_TP2_SL1", "params": {"horizon": 12, "TP_K": 2.0, "SL_K": 1.0, "atr_period": 14}}

# Пороги (barrier-адаптированные)
IC_THR     = 0.02
SIGMA_THR  = 2.0   # ослаблено: barrier σ структурно выше 1.0
WR_THR     = 0.55
SHARPE_THR = 2.5

# ─── Вердикт ──────────────────────────────────────────────────────────────────

def verdict(ic, sigma, wr, sharpe) -> str:
    def ok(v, thr, higher=True):
        return (not np.isnan(v)) and (v > thr if higher else v < thr)
    ic_ok     = ok(abs(ic),   IC_THR)
    sigma_ok  = ok(sigma,     SIGMA_THR, higher=False)
    wr_ok     = ok(wr,        WR_THR)
    sharpe_ok = ok(sharpe,    SHARPE_THR)
    n_ok = sum([ic_ok, sigma_ok, wr_ok, sharpe_ok])
    if ic_ok and sigma_ok and wr_ok:
        return "MODEL_LAB"
    elif n_ok >= 2:
        return "REWORK"
    return "ARCHIVE"

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    stamp    = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir  = ROOT.parent / "runs" / "target_lab" / "T12_atr_hit_21" / f"{stamp}_17p_1h"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows     = []
    t0_global = time.time()
    params   = VARIANT["params"]

    for i, pair in enumerate(PAIRS, 1):
        tag = pair.split("/")[0]
        t0  = time.time()

        try:
            df = load_feather(USERDATA_DIR, EXCHANGE, pair, TIMEFRAME, CANDLE_TYPE, TIMERANGE)
        except FileNotFoundError:
            print(f"[{i:02d}/{len(PAIRS)}] {tag:<8} — файл не найден, пропуск")
            rows.append({"pair": tag, "decision": "NO_DATA",
                         "ic": np.nan, "sharpe": np.nan, "winrate": np.nan,
                         "n_trades": 0, "sigma": np.nan, "mean_sharpe": np.nan,
                         "pct_labeled": np.nan})
            continue

        try:
            target  = hit_compute(df, **params)
            feature = hit_feature(df, **params)
            oracle  = oracle_regression(df, target, horizon=params["horizon"],
                                        fee=FEE, periods_per_year=PERIODS_PER_YEAR)
            ic      = information_coefficient(feature, target)
            stab    = stability_by_quarter(oracle["pnl"], PERIODS_PER_YEAR)

            # доля размеченных баров (не 0 и не NaN)
            n_valid  = target.dropna()
            pct_labeled = (n_valid != 0).mean() * 100

            dec = verdict(ic, stab["std_sharpe"], oracle["winrate"], oracle["sharpe"])
        except Exception as e:
            dec = "ERROR"
            ic, oracle, stab, pct_labeled = np.nan, {}, {}, np.nan
            print(f"  ошибка: {e}")

        rows.append({
            "pair":        tag,
            "decision":    dec,
            "ic":          ic,
            "sharpe":      oracle.get("sharpe",   np.nan),
            "winrate":     oracle.get("winrate",  np.nan),
            "n_trades":    oracle.get("n_trades", 0),
            "sigma":       stab.get("std_sharpe", np.nan),
            "mean_sharpe": stab.get("mean_sharpe", np.nan),
            "pct_labeled": pct_labeled,
        })

        elapsed = time.time() - t0
        print(f"[{i:02d}/{len(PAIRS)}] {tag:<8}  {dec:<10}  "
              f"IC={ic:+.3f}  WR={oracle.get('winrate', float('nan')):.3f}  "
              f"σ={stab.get('std_sharpe', float('nan')):.2f}  "
              f"Sharpe={oracle.get('sharpe', float('nan')):.1f}  "
              f"labeled={pct_labeled:.1f}%  {elapsed:.1f}s")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "summary.csv", index=False, float_format="%.4f")

    # ─── Отчёт ────────────────────────────────────────────────────────────────
    total = time.time() - t0_global
    n_ml   = (df_out["decision"] == "MODEL_LAB").sum()
    n_rw   = (df_out["decision"] == "REWORK").sum()
    n_ar   = (df_out["decision"] == "ARCHIVE").sum()

    lines = [
        f"# T12 atr_hit_21 — Батч 17 пар (v9_filt whitelist)\n",
        f"**Период:** {TIMERANGE} | **ТФ:** {TIMEFRAME} | **Дата:** {datetime.now():%Y-%m-%d}\n",
        f"**Таргет:** TP=2×ATR, SL=1×ATR, N=12h (RR=2:1)\n",
        f"**Бенчмарк:** v9_filt — PF 1.835, Calmar 137, DD 6.7%, WR 48.2%\n",
        f"**Пороги:** IC>0.02 AND σ<2.0 AND WR>0.55\n\n",
        f"**Итог:** MODEL_LAB={n_ml}/17 | REWORK={n_rw}/17 | ARCHIVE={n_ar}/17\n\n",
    ]

    # Таблица по убыванию IC
    df_sorted = df_out.sort_values("ic", ascending=False)
    lines += [
        "| # | Пара | IC | WR | σ | Sharpe | Labeled% | Решение |\n",
        "|---|------|----|----|----|--------|----------|---------|\n",
    ]
    for rank, (_, row) in enumerate(df_sorted.iterrows(), 1):
        ic_str  = f"{row['ic']:+.3f}" if row['ic'] == row['ic'] else "—"
        wr_str  = f"{row['winrate']:.3f}" if row['winrate'] == row['winrate'] else "—"
        sig_str = f"{row['sigma']:.2f}" if row['sigma'] == row['sigma'] else "—"
        sh_str  = f"{row['sharpe']:.1f}" if row['sharpe'] == row['sharpe'] else "—"
        lb_str  = f"{row['pct_labeled']:.1f}%" if row['pct_labeled'] == row['pct_labeled'] else "—"
        flag    = "🟢" if row['decision'] == "MODEL_LAB" else ("🟡" if row['decision'] == "REWORK" else "🔴")
        lines.append(
            f"| {rank} | **{row['pair']}** | {ic_str} | {wr_str} | {sig_str} | "
            f"{sh_str} | {lb_str} | {flag} {row['decision']} |\n"
        )

    lines += [
        f"\n---\n",
        f"**IC медиана:** {df_out['ic'].median():.3f}  ",
        f"**WR медиана:** {df_out['winrate'].median():.3f}  ",
        f"**σ медиана:** {df_out['sigma'].median():.2f}\n",
        f"*Выполнено за {total:.0f}с*\n",
    ]

    (out_dir / "report.md").write_text("".join(lines))

    print(f"\n{'─'*60}")
    print(f"MODEL_LAB: {n_ml}/17 | REWORK: {n_rw}/17 | ARCHIVE: {n_ar}/17")
    print(f"IC медиана: {df_out['ic'].median():.3f}")
    print(f"Результаты: {out_dir}")


if __name__ == "__main__":
    main()
