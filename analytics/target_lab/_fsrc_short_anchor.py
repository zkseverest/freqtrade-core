"""
Ветка FeatureSources: ANCHOR-контроль переносимых КОРОТКО-горизонтных сигналов.

Часть B `_fsrc_short_horizon` нашла переносимые (≥4/6 пар) короткие сигналы: ethbtc_trend_24,
btc_ret_24, rel_strength_{24,72} — ВСЕ отрицательные = краткосрочный mean-reversion. Вопрос §1:
это НОВАЯ информация внешних источников ИЛИ переупаковка ценового реверсала (уже в OHLCV)?

Тест: RAW vs PARTIAL IC (фича ⊥ собственные past-return пары ret_{6,24,72}) при H=6, по 6 парам.
Если partial выживает (знак сохранён, |IC|≥THR на ≥4/6) → собственная информация. Если коллапсирует
→ реверсал-прокси (эдж есть, но он ЦЕНОВОЙ, не внешний → гипотеза §1 не подтверждается этим сигналом).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_short_anchor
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
H = 6
THR = 0.03
OOS = ("2026-01-01", "2026-05-28")
PAIRS = ["ETH", "DOT", "BCH", "SOL", "SUI", "XRP"]
FEATS = ["xm__ethbtc_trend_24", "xm__btc_ret_24", "xm__rel_strength_24", "xm__rel_strength_72"]


def _feats(base: str):
    pair = f"{base}/USDT:USDT"
    df = load_feather(U, "binance", pair, "1h", "futures", "20240101-20260630")
    cfg = {"pair": pair, "userdata_dir": U, "exchange": "binance"}
    _mix_positioning(df, EXT, cfg)
    _mix_cross_market(df, MI, cfg)
    F = pd.concat([pos_build(df).add_prefix("pos__"),
                   xm_build(df).add_prefix("xm__")], axis=1).replace([np.inf, -np.inf], np.nan)
    return df, F


def _raw(feat, fwd, m):
    d = pd.concat([feat, fwd], axis=1)[m].dropna()
    return float(d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank())) if len(d) >= 100 else np.nan


def _partial(feat, anchors, fwd, m):
    d = pd.concat([feat, anchors, fwd], axis=1)[m].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 100:
        return np.nan
    fr = d.iloc[:, 0].rank().values
    Ar = d.iloc[:, 1:1 + anchors.shape[1]].rank().values
    tr = d.iloc[:, -1].rank().values
    Xm = np.column_stack([np.ones(len(d)), Ar])
    beta, *_ = np.linalg.lstsq(Xm, fr, rcond=None)
    return float(np.corrcoef(fr - Xm @ beta, tr)[0, 1])


def main() -> None:
    print(f"\n{'='*88}\nANCHOR-контроль коротких сигналов (H={H}, OOS, ⊥ ret_6/24/72 пары). "
          f"RAW→PARTIAL по 6 парам\n{'='*88}")
    data = {}
    for base in PAIRS:
        df, F = _feats(base)
        close = df["close"]
        fwd = np.log(close.shift(-H) / close)
        anch = pd.DataFrame({"r6": close.pct_change(6), "r24": close.pct_change(24),
                             "r72": close.pct_change(72)}, index=df.index)
        oos = (df.index >= pd.Timestamp(OOS[0], tz="UTC")) & (df.index < pd.Timestamp(OOS[1], tz="UTC"))
        data[base] = (F, anch, fwd, oos)

    for feat in FEATS:
        print(f"\n{feat}:")
        raw_ok = part_ok = navail = 0
        for base in PAIRS:
            F, anch, fwd, oos = data[base]
            if feat not in F.columns:
                print(f"   {base:4} n/a")
                continue
            r = _raw(F[feat], fwd, oos)
            p = _partial(F[feat], anch, fwd, oos)
            navail += 1
            rflag = "R" if (not np.isnan(r) and abs(r) >= THR) else " "
            pflag = "P" if (not np.isnan(p) and abs(p) >= THR and np.sign(p) == np.sign(r)) else " "
            if not np.isnan(r) and abs(r) >= THR:
                raw_ok += 1
            if pflag == "P":
                part_ok += 1
            print(f"   {base:4} raw={r:+.3f}[{rflag}]  partial={p:+.3f}[{pflag}]")
        print(f"   → RAW ≥{THR}: {raw_ok}/{navail} пар | PARTIAL (⊥реверсал) сохранён: {part_ok}/{navail} пар")
        verdict = ("СОБСТВЕННАЯ инфо (partial выжил ≥4/6)" if part_ok >= 4
                   else "РЕВЕРСАЛ-ПРОКСИ (partial коллапс)" if part_ok <= 1
                   else "частично (2-3/6)")
        print(f"   ВЕРДИКТ: {verdict}")


if __name__ == "__main__":
    main()
