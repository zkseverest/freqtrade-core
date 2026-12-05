"""
Batch runner: сравнение 4 правил комбинирования двух триггеров.

Триггер A: atr_hit_21 (TP/SL first-hit ATR, h=24, TP2/SL1) — {-1, 0, +1}
Триггер B: forward_sharpe (Шарп следующих 24 баров) — непрерывный

Правила комбинирования сигнала (oracle):
  A_only   — классический: сигнал только от A (базлайн)
  B_only   — только B (направление по знаку sharpe)
  AND      — торговать только там, где A и B согласны по направлению ⭐ рекомендуется
  PRODUCT  — A × normalize(B), порог по σ (проверяет идею "перемножить")

Дополнительно: IC каждой strategy_metrics фичи против таргета A и B.

Запуск:
  cd /home/dev/trade/analytics
  python3 batch_run_combo_trigger.py [--btc-only]
"""
import sys
import time
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from target_lab.core.data import load_feather
from target_lab.core.tests import (
    information_coefficient, stability_by_quarter,
)
from target_lab.core.oracle import oracle_regression
from target_lab.targets.atr_hit_21 import compute as compute_A, reference_feature as ref_A
from target_lab.targets.forward_sharpe import compute as compute_B, reference_feature as ref_B
from feature_lab.features.strategy_metrics import build as build_strategy_metrics
from signals import resolve_mask

USERDATA_DIR     = "/home/dev/trade/user-data-ai"
EXCHANGE         = "binance"
TIMEFRAME        = "1h"
CANDLE_TYPE      = "futures"
TIMERANGE        = "20240101-20260101"
FEE              = 0.0005
PERIODS_PER_YEAR = 24 * 365

HORIZON = 24
TP_K    = 2.0
SL_K    = 1.0
MASK    = "ppr_any"   # проверяем только на PPR-барах (как в стратегии)

# Пороги MODEL_LAB для вердикта
IC_THR    = 0.04
SIGMA_THR = 1.0
WR_THR    = 0.55

PAIRS_ALL = [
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
PAIRS_BTC = ["BTC/USDT:USDT"]


# ─── Правила комбинирования ───────────────────────────────────────────────────

def _oracle_for_signal(
    df: pd.DataFrame,
    signal: pd.Series,
    tag: str,
) -> dict:
    """Oracle из готового сигнала {-1, 0, +1}."""
    future_ret = df["close"].pct_change(HORIZON).shift(-HORIZON)
    pnl = signal * future_ret - FEE * signal.abs()
    pnl_clean = pnl.dropna()
    if pnl_clean.empty or pnl_clean.std() == 0:
        return {"tag": tag, "sharpe": np.nan, "winrate": np.nan,
                "n_trades": 0, "total_return": np.nan, "sigma": np.nan}
    trades_mask = signal != 0
    trades_pnl = pnl_clean[trades_mask.reindex(pnl_clean.index, fill_value=False)]
    sharpe   = pnl_clean.mean() / pnl_clean.std() * np.sqrt(PERIODS_PER_YEAR)
    winrate  = (trades_pnl > 0).mean() if len(trades_pnl) > 0 else np.nan
    stab     = stability_by_quarter(pnl_clean, PERIODS_PER_YEAR)
    return {
        "tag":          tag,
        "sharpe":       float(sharpe),
        "winrate":      float(winrate) if not np.isnan(winrate) else np.nan,
        "n_trades":     int((signal != 0).sum()),
        "total_return": float(pnl_clean.sum()),
        "sigma":        stab.get("std_sharpe", np.nan),
    }


def build_signals(
    df: pd.DataFrame,
    target_a: pd.Series,
    target_b: pd.Series,
) -> dict[str, pd.Series]:
    """
    Строит 4 сигнала из двух таргетов.

    target_a: {-1, 0, +1} — atr_hit
    target_b: непрерывный — forward_sharpe
    """
    # --- A_only: стандартный oracle для atr_hit ---
    std_a = target_a.std()
    thr_a = std_a * 0.5 if std_a > 0 else 0.1
    sig_a = pd.Series(
        np.where(target_a > thr_a, 1, np.where(target_a < -thr_a, -1, 0)),
        index=df.index,
    )

    # --- B_only: направление по знаку sharpe, если |sharpe| > 0.5 ---
    std_b = target_b.std()
    thr_b = std_b * 0.5 if std_b > 0 else 0.3
    sig_b = pd.Series(
        np.where(target_b > thr_b, 1, np.where(target_b < -thr_b, -1, 0)),
        index=df.index,
    )

    # --- AND: торгуем только там, где оба сигнала согласны по знаку ---
    # Если sig_a=+1 и sig_b=+1 → +1 (согласны long)
    # Если sig_a=-1 и sig_b=-1 → -1 (согласны short)
    # Иначе → 0 (разногласие или один из 0)
    sig_and = pd.Series(
        np.where(
            (sig_a == 1)  & (sig_b == 1),  1,
            np.where(
                (sig_a == -1) & (sig_b == -1), -1, 0
            ),
        ),
        index=df.index,
    )

    # --- PRODUCT: A × normalize(B), порог по общему σ ---
    # Нормируем B в [-1, +1] через tanh(B / std_b) — мягкое насыщение без разлёта
    b_norm = np.tanh(target_b / (std_b if std_b > 0 else 1.0))
    product = target_a * b_norm
    std_p = product.std()
    thr_p = std_p * 0.5 if std_p > 0 else 0.05
    sig_prod = pd.Series(
        np.where(product > thr_p, 1, np.where(product < -thr_p, -1, 0)),
        index=df.index,
    )

    return {
        "A_only":  sig_a,
        "B_only":  sig_b,
        "AND":     sig_and,
        "PRODUCT": sig_prod,
    }


# ─── Метрики strategy_metrics фич против таргетов ────────────────────────────

def ic_strategy_metrics(df: pd.DataFrame, target_a: pd.Series, target_b: pd.Series) -> dict:
    """IC каждой фичи из strategy_metrics против таргетов A и B."""
    feats = build_strategy_metrics(df)
    ic_a, ic_b = {}, {}
    for col in feats.columns:
        ic_a[col] = information_coefficient(feats[col], target_a)
        ic_b[col] = information_coefficient(feats[col], target_b)
    return {"vs_A": ic_a, "vs_B": ic_b, "n_features": len(feats.columns)}


# ─── Вердикт ──────────────────────────────────────────────────────────────────

def verdict(sharpe: float, sigma: float, wr: float) -> str:
    sh_ok = sharpe > 2.5
    si_ok = sigma < 1.0
    wr_ok = wr > WR_THR
    if sh_ok and si_ok and wr_ok:
        return "MODEL_LAB"
    if sum([sh_ok, si_ok, wr_ok]) >= 2:
        return "REWORK"
    return "ARCHIVE"


# ─── Основная логика ──────────────────────────────────────────────────────────

def process_pair(pair: str) -> list[dict]:
    tag = pair.replace("/USDT:USDT", "").replace("/", "")
    rows = []

    try:
        df = load_feather(USERDATA_DIR, EXCHANGE, pair, TIMEFRAME, CANDLE_TYPE, TIMERANGE)
    except FileNotFoundError:
        return [{"pair": tag, "rule": "ERROR", "error": "file not found"}]

    # Применяем маску PPR: метрики считаем только на PPR-барах
    mask = resolve_mask(MASK, df)
    mask_count = int(mask.sum())
    mask_pct   = 100.0 * mask_count / len(mask)

    # Предупреждение если паттерн редкий
    if mask_pct < 3.0:
        print(f"  ⚠️  {tag}: mask {mask_pct:.1f}% < 3% — статистика ненадёжна")

    # Вычисляем таргеты
    params_a = {"horizon": HORIZON, "TP_K": TP_K, "SL_K": SL_K, "atr_period": 14}
    params_b = {"horizon": HORIZON}

    target_a = compute_A(df, **params_a).where(mask)
    target_b = compute_B(df, **params_b).where(mask)

    # IC базовых фич против таргетов (sanity check на lookahead)
    feat_a = ref_A(df, **params_a).where(mask)
    feat_b = ref_B(df, **params_b).where(mask)
    ic_a_ref = information_coefficient(feat_a, target_a)
    ic_b_ref = information_coefficient(feat_b, target_b)

    # Строим сигналы и считаем oracle для каждого правила
    signals = build_signals(df, target_a, target_b)
    for rule_name, sig in signals.items():
        # Сигнал применяем тоже только на mask-барах
        sig_masked = sig.where(mask, other=0)
        res = _oracle_for_signal(df, sig_masked, rule_name)
        verd = verdict(res["sharpe"], res["sigma"], res["winrate"])
        rows.append({
            "pair":         tag,
            "rule":         rule_name,
            "sharpe":       res["sharpe"],
            "winrate":      res["winrate"],
            "n_trades":     res["n_trades"],
            "total_return": res["total_return"],
            "sigma":        res["sigma"],
            "verdict":      verd,
            "ic_a_ref":     ic_a_ref,
            "ic_b_ref":     ic_b_ref,
            "mask_pct":     mask_pct,
        })

    return rows


def run_ic_metrics_btc() -> pd.DataFrame:
    """Отдельно считает IC strategy_metrics фич на BTC (подробный анализ)."""
    df = load_feather(USERDATA_DIR, EXCHANGE, "BTC/USDT:USDT", TIMEFRAME, CANDLE_TYPE, TIMERANGE)
    mask = resolve_mask(MASK, df)
    params_a = {"horizon": HORIZON, "TP_K": TP_K, "SL_K": SL_K, "atr_period": 14}
    params_b = {"horizon": HORIZON}
    target_a = compute_A(df, **params_a).where(mask)
    target_b = compute_B(df, **params_b).where(mask)

    ic_res = ic_strategy_metrics(df, target_a, target_b)
    rows = []
    for col in ic_res["vs_A"]:
        rows.append({
            "feature": col,
            "ic_vs_A": ic_res["vs_A"][col],
            "ic_vs_B": ic_res["vs_B"][col],
            "abs_max": max(abs(ic_res["vs_A"][col] or 0), abs(ic_res["vs_B"][col] or 0)),
        })
    df_ic = pd.DataFrame(rows).sort_values("abs_max", ascending=False)
    return df_ic


# ─── Формирование отчёта ──────────────────────────────────────────────────────

def build_report(df_all: pd.DataFrame, df_ic_btc: pd.DataFrame, out_dir: Path) -> str:
    rules = ["A_only", "B_only", "AND", "PRODUCT"]
    lines = [
        "# Combo Trigger Experiment — сравнение правил комбинирования\n\n",
        f"**Таргет A:** atr_hit_21 (h={HORIZON}, TP={TP_K}×ATR, SL={SL_K}×ATR)\n",
        f"**Таргет B:** forward_sharpe (h={HORIZON})\n",
        f"**Mask:** {MASK} | **Период:** {TIMERANGE} | **ТФ:** {TIMEFRAME}\n",
        f"**Дата:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n",
        "---\n\n",
        "## 1. Сравнение правил — медианы по всем парам\n\n",
        "| Правило | Описание | Sharpe (med) | WR (med) | σ (med) | MODEL_LAB | REWORK |\n",
        "|---------|----------|:------------:|:--------:|:-------:|:---------:|:------:|\n",
    ]
    rule_desc = {
        "A_only":  "только atr_hit (базлайн)",
        "B_only":  "только forward_sharpe",
        "AND":     "оба согласны ⭐ рекоменд.",
        "PRODUCT": "A × tanh(B/σ_B)",
    }
    for rule in rules:
        sub = df_all[df_all["rule"] == rule]
        n_ml  = (sub["verdict"] == "MODEL_LAB").sum()
        n_rw  = (sub["verdict"] == "REWORK").sum()
        lines.append(
            f"| **{rule}** | {rule_desc[rule]} | "
            f"{sub['sharpe'].median():.2f} | {sub['winrate'].median():.3f} | "
            f"{sub['sigma'].median():.2f} | {n_ml}/{len(sub)} | {n_rw}/{len(sub)} |\n"
        )

    lines.append("\n---\n\n## 2. Детальная таблица по парам\n\n")
    for rule in rules:
        sub = df_all[df_all["rule"] == rule].sort_values("sigma")
        n_ml = (sub["verdict"] == "MODEL_LAB").sum()
        lines += [
            f"### {rule} — MODEL_LAB: {n_ml}/{len(sub)}\n\n",
            "| Пара | Sharpe | WR | σ | n_trades | Вердикт |\n",
            "|------|:------:|:--:|:-:|:--------:|--------|\n",
        ]
        for _, row in sub.iterrows():
            flag = "🟢" if row["sigma"] < 1.0 else ("🟡" if row["sigma"] < 2.0 else "🟠")
            lines.append(
                f"| {row['pair']:<12} | {row['sharpe']:+.2f} | {row['winrate']:.3f} | "
                f"{flag}{row['sigma']:.2f} | {int(row['n_trades'])} | {row['verdict']} |\n"
            )
        lines.append("\n")

    # Топ strategy_metrics фич
    lines += [
        "---\n\n## 3. IC strategy_metrics фич против таргетов (BTC, топ-20)\n\n",
        "| Фича | IC vs A (atr_hit) | IC vs B (fwd_sharpe) | abs_max |\n",
        "|------|:-----------------:|:--------------------:|:-------:|\n",
    ]
    for _, row in df_ic_btc.head(20).iterrows():
        flag_a = "✅" if abs(row["ic_vs_A"]) > IC_THR else ("⚠️" if abs(row["ic_vs_A"]) > 0.02 else "❌")
        flag_b = "✅" if abs(row["ic_vs_B"]) > IC_THR else ("⚠️" if abs(row["ic_vs_B"]) > 0.02 else "❌")
        lines.append(
            f"| `{row['feature']}` | {flag_a} {row['ic_vs_A']:+.4f} | "
            f"{flag_b} {row['ic_vs_B']:+.4f} | {row['abs_max']:.4f} |\n"
        )

    lines += [
        "\n---\n\n## 4. Lookahead sanity check\n\n",
        "IC базовых reference_feature (past-only) против каждого таргета:\n",
        "- IC > 0.20 → СТОП, проверить формулу на lookahead\n",
        "- IC < 0.20 → норма\n\n",
        "| Пара | IC ref_A vs A | IC ref_B vs B |\n",
        "|------|:-------------:|:-------------:|\n",
    ]
    for _, row in df_all[df_all["rule"] == "A_only"].iterrows():
        flag_a = "✅" if abs(row["ic_a_ref"]) < 0.20 else "⚠️ LOOKAHEAD?"
        flag_b = "✅" if abs(row["ic_b_ref"]) < 0.20 else "⚠️ LOOKAHEAD?"
        lines.append(
            f"| {row['pair']:<12} | {flag_a} {row['ic_a_ref']:+.4f} | "
            f"{flag_b} {row['ic_b_ref']:+.4f} |\n"
        )

    report_path = out_dir / "report.md"
    report_path.write_text("".join(lines))
    return str(report_path)


# ─── Entrypoint ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--btc-only", action="store_true",
                        help="Запустить только BTC (разведка)")
    args = parser.parse_args()

    pairs = PAIRS_BTC if args.btc_only else PAIRS_ALL
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    scope = "btc" if args.btc_only else f"{len(pairs)}p"
    out_dir = ROOT / "runs" / "target_lab" / "T12_atr_hit" / f"{stamp}_combo_{scope}_1h"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'─'*60}")
    print(f"Combo Trigger Experiment | mask={MASK} | h={HORIZON}")
    print(f"Правила: A_only | B_only | AND | PRODUCT")
    print(f"Пар: {len(pairs)} | Результаты: {out_dir}")
    print(f"{'─'*60}")

    all_rows = []
    t0_global = time.time()

    for i, pair in enumerate(pairs, 1):
        tag = pair.replace("/USDT:USDT", "").replace("/", "")
        t0 = time.time()
        rows = process_pair(pair)
        if rows and "error" in rows[0]:
            print(f"[{i:02d}/{len(pairs)}] {tag:<14} — {rows[0]['error']}")
            continue
        all_rows.extend(rows)
        # Показываем сравнение правил для пары
        ml_count = sum(1 for r in rows if r.get("verdict") == "MODEL_LAB")
        sharpes  = {r["rule"]: r["sharpe"] for r in rows}
        elapsed  = time.time() - t0
        print(
            f"[{i:02d}/{len(pairs)}] {tag:<14} {elapsed:.1f}s  "
            f"A={sharpes.get('A_only', 0):+.1f}  B={sharpes.get('B_only', 0):+.1f}  "
            f"AND={sharpes.get('AND', 0):+.1f}  PROD={sharpes.get('PRODUCT', 0):+.1f}  "
            f"MODEL_LAB={ml_count}/4"
        )

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(out_dir / "summary.csv", index=False, float_format="%.4f")

    # IC strategy_metrics на BTC
    print("\nСчитаю IC strategy_metrics фич на BTC...")
    df_ic_btc = run_ic_metrics_btc()
    df_ic_btc.to_csv(out_dir / "ic_strategy_metrics_btc.csv", index=False, float_format="%.4f")

    report_path = build_report(df_all, df_ic_btc, out_dir)
    total = time.time() - t0_global

    print(f"\n{'─'*60}")
    print(f"Готово за {total:.0f}с")
    for rule in ["A_only", "B_only", "AND", "PRODUCT"]:
        sub = df_all[df_all["rule"] == rule]
        n_ml = (sub["verdict"] == "MODEL_LAB").sum()
        print(f"  {rule:<10} — MODEL_LAB: {n_ml}/{len(sub)}  "
              f"Sharpe_med={sub['sharpe'].median():.2f}  σ_med={sub['sigma'].median():.2f}")
    print(f"Отчёт: {report_path}")


if __name__ == "__main__":
    main()
