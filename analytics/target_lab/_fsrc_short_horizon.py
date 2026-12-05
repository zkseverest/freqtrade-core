"""
Ветка FeatureSources: тест признаков positioning+cross_market на КОРОТКИХ горизонтах H=1..6h.
Гипотеза: фичи могут иметь краткосрочный направленный эффект, размываемый на H=24.
Плюс: короткий H = меньше overlap → чище статистика.

Часть A — ETH-скрин: per-feature IC(feat, fwd_ret_H) для всех фич × H∈{1..6}, IS 2025 + OOS 2026;
  флаг «стабильно» = знак IS==OOS И |OOS IC|≥THR на данном H.
Часть B — кросс-парная устойчивость (урок Ф5): топ стабильных ETH-фич → IC на лучшем H по 6 парам
  (ETH+DOT/BCH/SOL/SUI/XRP). Требование реального эффекта: согласовано ≥4/6 пар (а не только ETH).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_short_horizon
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.cli import _mix_positioning, _mix_cross_market
from feature_lab.features.positioning import build as pos_build
from feature_lab.features.cross_market import build as xm_build

U = "/home/dev/trade/user-data-ai"
EXT = f"{U}/data/binance/external"
MI = f"{EXT}/market_indices.feather"
HS = [1, 2, 3, 4, 5, 6]
THR = 0.03
IS = ("2025-01-01", "2026-01-01")
OOS = ("2026-01-01", "2026-05-28")
PAIRS = ["ETH", "DOT", "BCH", "SOL", "SUI", "XRP"]


def _feats(base: str, with_xm: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    pair = f"{base}/USDT:USDT"
    df = load_feather(U, "binance", pair, "1h", "futures", "20240101-20260630")
    cfg = {"pair": pair, "userdata_dir": U, "exchange": "binance"}
    _mix_positioning(df, EXT, cfg)
    P = pos_build(df).add_prefix("pos__")
    if with_xm:
        _mix_cross_market(df, MI, cfg)
        X = xm_build(df).add_prefix("xm__")
        F = pd.concat([P, X], axis=1)
    else:
        F = P
    return df, F.replace([np.inf, -np.inf], np.nan)


def _ic(feat: pd.Series, fwd: pd.Series, mask: pd.Series) -> float:
    d = pd.concat([feat, fwd], axis=1)[mask].dropna()
    if len(d) < 100:
        return float("nan")
    return float(d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank()))


def _masks(idx):
    def m(a, b):
        return (idx >= pd.Timestamp(a, tz="UTC")) & (idx < pd.Timestamp(b, tz="UTC"))
    return m(*IS), m(*OOS)


def main() -> None:
    # ── Часть A: ETH-скрин по всем фичам × H ────────────────────────────────
    df, F = _feats("ETH", with_xm=True)
    close = df["close"]
    is_m, oos_m = _masks(df.index)
    fwds = {H: np.log(close.shift(-H) / close) for H in HS}

    rows = []
    for c in F.columns:
        rec = {"feature": c}
        best = 0.0
        stable_hs = []
        for H in HS:
            i_is = _ic(F[c], fwds[H], is_m)
            i_oos = _ic(F[c], fwds[H], oos_m)
            rec[f"H{H}"] = i_oos
            if (not np.isnan(i_is) and not np.isnan(i_oos)
                    and np.sign(i_is) == np.sign(i_oos)
                    and abs(i_is) >= THR and abs(i_oos) >= THR):
                stable_hs.append(H)
                best = max(best, abs(i_oos))
        rec["stableH"] = ",".join(map(str, stable_hs)) if stable_hs else "—"
        rec["best"] = best
        rows.append(rec)
    R = pd.DataFrame(rows).sort_values("best", ascending=False)

    print(f"\n{'='*94}\nЧАСТЬ A — ETH: OOS IC(feat, fwd_H) на H=1..6 (стабильно=знак IS==OOS и |IC|≥{THR})\n{'='*94}")
    cols = ["feature"] + [f"H{H}" for H in HS] + ["stableH"]
    top = R.head(14)
    print(top[cols].to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    stable_feats = R[R["stableH"] != "—"]["feature"].tolist()
    print(f"\nФич со стабильным (IS↔OOS) эффектом хотя бы на одном коротком H: {len(stable_feats)} / {len(R)}")
    print("  →", ", ".join(stable_feats) if stable_feats else "нет")

    # ── Часть B: кросс-парная устойчивость топ-кандидатов ───────────────────
    cand = R.head(5)["feature"].tolist()   # топ-5 по |IC| независимо от стабильности
    print(f"\n{'='*94}\nЧАСТЬ B — кросс-парная проверка топ-5 (OOS IC по 6 парам; урок Ф5: нужно ≥4/6)\n{'='*94}")
    # предпосчёт фич по парам
    perpair = {}
    for base in PAIRS:
        _df, _F = _feats(base, with_xm=True)
        _is, _oos = _masks(_df.index)
        _fwds = {H: np.log(_df["close"].shift(-H) / _df["close"]) for H in HS}
        perpair[base] = (_F, _oos, _fwds)

    for feat in cand:
        # выбрать H с макс |ETH OOS IC|
        ethrow = R[R["feature"] == feat].iloc[0]
        H = max(HS, key=lambda h: abs(ethrow[f"H{h}"]) if not np.isnan(ethrow[f"H{h}"]) else 0)
        eth_ic = ethrow[f"H{H}"]
        sign = np.sign(eth_ic)
        cells, agree = [], 0
        navail = 0
        for base in PAIRS:
            _F, _oos, _fwds = perpair[base]
            v = _ic(_F[feat], _fwds[H], _oos) if feat in _F.columns else float("nan")
            cells.append(f"{base}={v:+.3f}" if not np.isnan(v) else f"{base}=n/a")
            if not np.isnan(v):
                navail += 1
                if np.sign(v) == sign and abs(v) >= THR:
                    agree += 1
        verdict = "✅ переносится" if agree >= 4 else "✗ нет"
        print(f"\n{feat}  (лучший H={H}, ETH IC={eth_ic:+.3f}):")
        print("   " + "  ".join(cells))
        print(f"   согласовано (знак ETH, |IC|≥{THR}): {agree}/{navail} → {verdict}")


if __name__ == "__main__":
    main()
