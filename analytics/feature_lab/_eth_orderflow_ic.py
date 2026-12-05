"""
Per-feature IC-скрин группы orderflow (+ orderflow_intrabar) на ETH-perp.

Цель (запрос пользователя, вариант B): посмотреть на ОТДЕЛЬНЫЕ признаки ордерфлоу —
временной профиль 4×15м, дисперсии, количество сделок — дают ли они эдж на каком-либо
таргете, ПРЕЖДЕ чем вкладываться в тяжёлую интеграцию данных на VPS-2.

Данные (локально, aggTrades 2024-07→2026-06):
  user-data-ai/data/binance/orderflow/ETHUSDT-um-orderflow_aggtrades-1h.feather   (перп)
  user-data-ai/data/binance/orderflow/ETHUSDT-spot-orderflow_aggtrades-1h.feather (спот)
  user-data-ai/data/binance/orderflow/ETHUSDT-um-intrabar15m-1h.feather           (4×15м квартили)
Признаки строятся ТЕМИ ЖЕ модулями, что и prod (features/orderflow.py, orderflow_intrabar.py) → паритет.

IC = Spearman(feature, target), раздельно IN (<2026-01-01) и OOS (>=2026-01-01) + full.
Флаг ✅ = |IC|>=0.05 на обоих периодах И знак совпадает (эдж, переносимый на OOS).

Запуск: cd /home/dev/trade/analytics && python3 -m feature_lab._eth_orderflow_ic
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from feature_lab.features import orderflow, orderflow_intrabar

OF_DIR = "../user-data-ai/data/binance/orderflow"
OHLCV = "../user-data-ai/data/binance/futures/ETH_USDT_USDT-1h-futures.feather"
OOS_START = pd.Timestamp("2026-01-01", tz="UTC")
_OF_MAP = {
    "taker_buy_vol": "of_taker_buy", "taker_sell_vol": "of_taker_sell",
    "delta": "of_delta", "total_vol": "of_total_vol",
    "n_trades": "of_ntrades", "vwap": "of_vwap",
}


def _load(path: str) -> pd.DataFrame:
    d = pd.read_feather(path)
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.set_index("date").sort_index()


def build_frame() -> pd.DataFrame:
    """OHLCV + подмешанные of_*/of_*_spot + intrabar-квартили."""
    ohlcv = _load(OHLCV)[["open", "high", "low", "close", "volume"]]
    perp = _load(f"{OF_DIR}/ETHUSDT-um-orderflow_aggtrades-1h.feather")
    spot = _load(f"{OF_DIR}/ETHUSDT-spot-orderflow_aggtrades-1h.feather")
    intr = _load(f"{OF_DIR}/ETHUSDT-um-intrabar15m-1h.feather")

    src = ohlcv.copy()
    for col, dst in _OF_MAP.items():
        src[dst] = perp[col].reindex(src.index)
        src[f"{dst}_spot"] = spot[col].reindex(src.index)
    for q in intr.columns:
        src[q] = intr[q].reindex(src.index)
    return src


def build_features(src: pd.DataFrame) -> pd.DataFrame:
    """Признаки orderflow + orderflow_intrabar через prod-модули (паритет)."""
    f1 = orderflow.build(src)
    f2 = orderflow_intrabar.build(src)
    return pd.concat([f1, f2], axis=1)


def _atr_pct(df: pd.DataFrame, p: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return (tr.rolling(p).mean() / c).clip(lower=1e-9)


def build_targets(src: pd.DataFrame) -> pd.DataFrame:
    """Таргеты для проверки эджа: направление + волатильность + величина хода."""
    c, h, l = src["close"], src["high"], src["low"]
    atrp = _atr_pct(src)
    t = pd.DataFrame(index=src.index)

    # НАПРАВЛЕНИЕ: forward log-return / atr_pct на 24h (знаковый)
    t["dir24"] = (np.log(c.shift(-24) / c) / atrp)

    # НАПРАВЛЕНИЕ: traj_slope [24,36,48] (движок _named_target)
    TP = [24, 36, 48]
    clip = 0.15 * 4 * 100  # dt_abs_clip_atr*4 в единицах atr — большой clip
    rets = {p: ((c.shift(-p) / c - 1.0) / atrp).clip(-clip, clip) for p in TP}
    hh = np.array(TP, float); hc = hh - hh.mean()
    t["traj_slope"] = sum(hc[i] * rets[TP[i]] for i in range(len(TP))) / float((hc ** 2).sum())

    # ВОЛАТИЛЬНОСТЬ: atr_ratio (future range mean / current − 1), N=24
    hl = (h - l) / c
    cur = hl.rolling(14).mean().where(lambda x: x > 1e-9, np.nan)
    fut = hl.shift(-24).rolling(24).mean()
    t["atr_ratio24"] = fut / cur - 1.0

    # ВЕЛИЧИНА хода (безнаковая vol-proxy): |ret24|/atr_pct
    t["absret24"] = np.log(c.shift(-24) / c).abs() / atrp
    return t


def ic(a: pd.Series, b: pd.Series) -> float:
    m = a.notna() & b.notna()
    if m.sum() < 200:
        return np.nan
    return spearmanr(a[m], b[m]).correlation


def main() -> None:
    src = build_frame()
    feats = build_features(src)
    tgts = build_targets(src)
    # только период с ордерфлоу-данными (of_delta не NaN)
    valid = src["of_delta"].notna()
    feats, tgts = feats[valid], tgts[valid]
    is_in = feats.index < OOS_START
    is_oos = ~is_in
    n_in, n_oos = is_in.sum(), is_oos.sum()
    print(f"Признаков: {feats.shape[1]} | баров IN={n_in} OOS={n_oos} "
          f"(IN <{OOS_START.date()}, OOS >=)\n")

    for tname in tgts.columns:
        rows = []
        for fcol in feats.columns:
            ic_in = ic(feats[fcol][is_in], tgts[tname][is_in])
            ic_oos = ic(feats[fcol][is_oos], tgts[tname][is_oos])
            ic_full = ic(feats[fcol], tgts[tname])
            stable = (not np.isnan(ic_in) and not np.isnan(ic_oos)
                      and abs(ic_in) >= 0.05 and abs(ic_oos) >= 0.05
                      and np.sign(ic_in) == np.sign(ic_oos))
            rows.append((fcol, ic_in, ic_oos, ic_full, stable))
        rows.sort(key=lambda r: -abs(r[3] if not np.isnan(r[3]) else 0))
        print(f"══ target={tname} ── топ-12 по |IC_full| "
              f"(✅=|IC|>=0.05 оба периода + знак стабилен) ──")
        print(f"  {'feature':<26} {'IC_IN':>7} {'IC_OOS':>7} {'IC_full':>7}  flag")
        for fcol, i_in, i_oos, i_f, st in rows[:12]:
            fl = "✅" if st else ("~" if not np.isnan(i_in) and abs(i_f) >= 0.05 else "")
            print(f"  {fcol:<26} {i_in:>7.3f} {i_oos:>7.3f} {i_f:>7.3f}  {fl}")
        print()


if __name__ == "__main__":
    main()
