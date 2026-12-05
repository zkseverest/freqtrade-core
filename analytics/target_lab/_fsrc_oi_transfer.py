"""
Ф5 перенос (ветка FeatureSources): out-of-selection тест кандидата oi_z_100 на парах портфеля.

oi_z_100 (z-score OI, инвертированный mean-reversion) — единственная выжившая после валидации
per-feature фича (ETH: raw OOS −0.168, partial ⊥якоря −0.154). Проверяем ПЕРЕНОСИМОСТЬ на 5 парах,
чьи данные НЕ участвовали в отборе на ETH (§3.7: DOT/BCH/SOL/SUI/XRP). ETH — референс отбора.

Метрика: Spearman IC(oi_z_100, fwd_ret_24). RAW + PARTIAL (⊥ реверсал-якоря ret_{24,72,168},
чтобы отделить собственную информацию OI от переупаковки ценового реверсала). IS 2025 + OOS 2026.
Критерий переноса (§5): знак/уровень IC согласован ≥3/5 пар (отрицательный, |IC|≥порога).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_oi_transfer
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.cli import _mix_positioning
from feature_lab.features.positioning import build as pos_build

U = "/home/dev/trade/user-data-ai"
EXT = f"{U}/data/binance/external"
H = 24
THR = 0.03
PAIRS = ["DOT", "BCH", "SOL", "SUI", "XRP"]     # перенос (out-of-selection)
REF = "ETH"                                       # референс отбора
IS = ("2025-01-01", "2026-01-01")
OOS = ("2026-01-01", "2026-05-28")


def _partial_ic(feat: pd.Series, anchors: pd.DataFrame, tgt: pd.Series,
                mask: pd.Series) -> float:
    """IC feat ⊥ anchors vs tgt (rank-OLS резидуализация)."""
    d = pd.concat([feat, anchors, tgt], axis=1)[mask].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 100:
        return float("nan")
    fr = d.iloc[:, 0].rank().values
    Ar = d.iloc[:, 1:1 + anchors.shape[1]].rank().values
    tr = d.iloc[:, -1].rank().values
    Xm = np.column_stack([np.ones(len(d)), Ar])
    beta, *_ = np.linalg.lstsq(Xm, fr, rcond=None)
    resid = fr - Xm @ beta
    return float(np.corrcoef(resid, tr)[0, 1])


def _raw_ic(feat: pd.Series, tgt: pd.Series, mask: pd.Series) -> tuple[float, int]:
    d = pd.concat([feat, tgt], axis=1)[mask].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 100:
        return float("nan"), len(d)
    return float(d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank())), len(d)


def _one(base: str) -> dict:
    pair = f"{base}/USDT:USDT"
    df = load_feather(U, "binance", pair, "1h", "futures", "20240101-20260630")
    cfg = {"pair": pair, "userdata_dir": U, "exchange": "binance"}
    _mix_positioning(df, EXT, cfg)
    F = pos_build(df)
    if "oi_z_100" not in F.columns:
        return {"base": base, "err": "нет oi_z_100 (metrics не подмешан)"}
    close = df["close"]
    fwd = np.log(close.shift(-H) / close)
    anchors = pd.DataFrame({"r24": close.pct_change(24), "r72": close.pct_change(72),
                            "r168": close.pct_change(168)}, index=df.index)
    idx = df.index

    def m(a, b):
        return (idx >= pd.Timestamp(a, tz="UTC")) & (idx < pd.Timestamp(b, tz="UTC"))

    is_m, oos_m = m(*IS), m(*OOS)
    ric_is, n_is = _raw_ic(F["oi_z_100"], fwd, is_m)
    ric_oos, n_oos = _raw_ic(F["oi_z_100"], fwd, oos_m)
    pic_is = _partial_ic(F["oi_z_100"], anchors, fwd, is_m)
    pic_oos = _partial_ic(F["oi_z_100"], anchors, fwd, oos_m)
    return {"base": base, "raw_IS": ric_is, "raw_OOS": ric_oos,
            "part_IS": pic_is, "part_OOS": pic_oos, "n_IS": n_is, "n_OOS": n_oos}


def main() -> None:
    print(f"\n{'='*78}\nФ5 перенос oi_z_100 (Spearman IC, H={H}). Знак ETH-эталона = ОТРИЦАТ.\n{'='*78}")
    print(f"{'pair':5} {'raw_IS':>8} {'raw_OOS':>8} {'part_IS':>8} {'part_OOS':>8}  {'n_OOS':>6}  перенос")
    rows = []
    for base in [REF] + PAIRS:
        r = _one(base)
        if "err" in r:
            print(f"{base:5}  {r['err']}")
            continue
        # перенос по фиче = отрицательный И |raw_OOS|≥THR И partial сохраняет знак
        ok = (r["raw_OOS"] < -THR) and (r["part_OOS"] < 0) and (r["raw_IS"] < 0)
        tag = "эталон" if base == REF else ("✅ да" if ok else "✗ нет")
        print(f"{base:5} {r['raw_IS']:>+8.3f} {r['raw_OOS']:>+8.3f} "
              f"{r['part_IS']:>+8.3f} {r['part_OOS']:>+8.3f}  {r['n_OOS']:>6}  {tag}")
        if base != REF:
            rows.append(ok)
    n_ok = sum(rows)
    print(f"\nСогласовано (отрицат., |raw_OOS|≥{THR}, partial<0, raw_IS<0): {n_ok}/5 пар")
    print(f"Критерий §5 (≥3/5): {'✅ ПЕРЕНОСИТСЯ' if n_ok >= 3 else '✗ НЕ переносится'}")


if __name__ == "__main__":
    main()
