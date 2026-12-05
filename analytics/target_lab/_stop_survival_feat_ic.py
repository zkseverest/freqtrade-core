"""
Per-FEATURE univariate IC для stop_survival СТРОГО по паре × направлению (без кросс-парных сводок).

Для каждой (пара, направление) — Spearman IC каждой фичи с таргетом выживаемости на test 2025 и
test 2026-H1. Ранг по устойчивости min(|IC25|,|IC26|) — держит IC на ОБОИХ OOS-периодах.
Знак сохраняется (влияние = знак+величина). Пол: shuffle таргета → |IC| ВСЕХ фич → p95/p99
(мультитест-осознанный: планка для «повышенного» при переборе ~540 фич).

Пишет markdown-таблицы в PPR_StopSurvival_FeatureInfluence.md (пара×направление) + copy-paste
списки наборов (фичи выше p95) для сборки FEATURE_SETS под обучение.

⚠️ univariate IC — диагностика влияния, НЕ гейт (гейт = screen_v2 модель-IC vs якорь).
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._stop_survival_feat_ic
"""
from __future__ import annotations

import pkgutil
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import feature_lab.features as FLF
from feature_lab.core.pipeline import build_all_groups
from target_lab.core.data import load_feather
from target_lab.screen_v2 import P1_TEST, P2_TEST, _slice
from target_lab.targets import stop_survival as mod

USERDATA = "/home/dev/trade/user-data-ai"
OUT = "/home/dev/trade/user-data-ai/strategies/PPR_StopSurvival_FeatureInfluence.md"
TR = "20240101-20260701"
PAIRS = ["ETH/USDT:USDT", "AAVE/USDT:USDT", "XMR/USDT:USDT",
         "XRP/USDT:USDT", "SUI/USDT:USDT", "BCH/USDT:USDT"]
CPARAMS = {"offset_k": 0.1, "horizon": 48}
DIRECTIONS = ["long", "short"]
TOPN = 15
ALL_GROUPS = sorted(m.name for m in pkgutil.iter_modules(FLF.__path__)
                    if not m.name.startswith("_"))


def _ic(col: pd.Series, y: pd.Series, mask: pd.Series) -> float:
    d = pd.concat([col.where(mask), y.where(mask)], axis=1).dropna()
    if len(d) < 100:
        return float("nan")
    r = spearmanr(d.iloc[:, 0], d.iloc[:, 1]).correlation
    return float(r) if r == r else float("nan")


def _build_X(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for g in ALL_GROUPS:
        try:
            raw, _ = build_all_groups(df, [g])
            if raw.shape[1]:
                parts.append(raw.replace([np.inf, -np.inf], np.nan))
        except Exception:
            pass
    return pd.concat(parts, axis=1)


def _rank(X: pd.DataFrame, y: pd.Series, p1_te, p2_te) -> tuple[list, float, float]:
    rows = []
    for c in X.columns:
        ic25 = _ic(X[c], y, p1_te)
        ic26 = _ic(X[c], y, p2_te)
        if ic25 == ic25 and ic26 == ic26:
            rows.append((c, ic25, ic26, min(abs(ic25), abs(ic26))))
    ysh = y.copy()
    v = ysh.dropna().values.copy()
    np.random.default_rng(7).shuffle(v)
    ysh.loc[ysh.notna()] = v
    sh = [abs(_ic(X[c], ysh, p2_te)) for c in X.columns]
    sh = [s for s in sh if s == s]
    f95 = float(np.percentile(sh, 95)) if sh else float("nan")
    f99 = float(np.percentile(sh, 99)) if sh else float("nan")
    rows.sort(key=lambda r: r[3], reverse=True)
    return rows, f95, f99


def main() -> None:
    md = ["# PPR Stop-Survival — влияние признаков (per пара × направление)\n",
          f"> Генератор `target_lab/_stop_survival_feat_ic.py`. Univariate Spearman IC каждой фичи "
          f"с таргетом margin (окно до 2R/таймаута cap48, off0.1). {TR}. "
          f"IC25=test2025, IC26=test26H1, ранг=min(|IC25|,|IC26|). Пол=shuffle p95/p99 по всем фичам. "
          f"`*`=>p99, `.`=>p95. ⚠️ univariate = влияние, НЕ гейт.\n"]

    for pair in PAIRS:
        plabel = pair.split("/")[0]
        df = load_feather(USERDATA, "binance", pair, "1h", "futures", TR)
        idx = df.index
        p1_te, p2_te = _slice(idx, *P1_TEST), _slice(idx, *P2_TEST)
        X = _build_X(df)
        for d in DIRECTIONS:
            y = mod.compute(df, direction=d, mode="margin", **CPARAMS)
            rows, f95, f99 = _rank(X, y, p1_te, p2_te)
            md.append(f"\n## {plabel} — {d}  (фич={X.shape[1]}, пол p95={f95:.3f} p99={f99:.3f})\n")
            md.append("| признак | IC25 | IC26 | min\\|IC\\| | |")
            md.append("|---|---:|---:|---:|:--|")
            picks = []
            for c, ic25, ic26, rob in rows[:TOPN]:
                flag = "*" if rob > f99 else ("." if rob > f95 else "")
                md.append(f"| {c} | {ic25:+.3f} | {ic26:+.3f} | {rob:.3f} | {flag} |")
                if rob > f95:
                    picks.append(c)
            md.append(f"\n**набор {plabel}/{d} (>p95, n={len(picks)}):** `{picks}`")
            print(f"{plabel:<6}{d:<6} фич>p95: {len(picks):>2}  топ: "
                  + ", ".join(c.split('__')[-1] for c, *_ in rows[:3]))

    with open(OUT, "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"\nМаркдаун записан: {OUT}")
    print("SCREEN_COMPLETE")


if __name__ == "__main__":
    main()
