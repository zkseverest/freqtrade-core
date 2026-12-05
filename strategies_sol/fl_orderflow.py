"""
fl_orderflow — группа Feature Lab «orderflow» для стратегий (паритет с
analytics/feature_lab/features/orderflow.py) + обработка норм/clip/fillna
(Ошибка #30: потеря clip/нормализации убивала FL-стратегии).

Источник — настоящий taker buy/sell из aggTrades (не proxy по направлению свечи).
Ожидает в df подмешанные колонки (перп; спот — суффикс _spot):
    of_taker_buy, of_taker_sell, of_delta, of_total_vol, of_ntrades, of_vwap
Колонки грузит миксин OrderflowMixin (per-pair feather) ДО вызова build().
Если of_delta нет — группа отдаёт пустой df (тихо пропускается, как fl_* без данных).

Покрывает L0-каталог из ETH_Orderflow_Microstructure_Research.md (семейства A/B/C +
кросс-рынок), сырые и производные, независимо от IC. Имя группы = "orderflow",
эмит как %-orderflow__{col} (совпадает с FL-трассировкой).

ОБРАБОТКА (паритет с инкумбентами): каждая фича нормирована (z-score/ratio/доля),
затем clip к безопасному диапазону + fillna(0) — см. _postprocess().
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUP = "orderflow"

WINS = [6, 24, 48]
ZWINS = [50, 100]
EPS = 1e-9
_Z_CLIP = 8.0          # z-score-подобные → [-8, 8]
_R_CLIP = 5.0          # лог-отношения → [-5, 5]


def _zscore(s: pd.Series, w: int) -> pd.Series:
    return (s - s.rolling(w).mean()) / (s.rolling(w).std() + EPS)


def _roll_slope_norm(s: pd.Series, w: int) -> pd.Series:
    """Нормированный наклон за окно (для дивергенции CVD vs цена)."""
    return (s - s.shift(w)) / (s.rolling(w).std() + EPS)


def _flow_features(df: pd.DataFrame, suf: str = "") -> pd.DataFrame:
    """Все ордерфлоу-признаки одного рынка. suf='' перп, '_spot' спот."""
    out = pd.DataFrame(index=df.index)
    buy = df[f"of_taker_buy{suf}"]
    sell = df[f"of_taker_sell{suf}"]
    delta = df[f"of_delta{suf}"]
    total = df[f"of_total_vol{suf}"]
    ntr = df[f"of_ntrades{suf}"]
    vwap = df[f"of_vwap{suf}"]
    h, l, c = df["high"], df["low"], df["close"]
    rng = (h - l).replace(0, np.nan)
    p = suf

    # Family A — направленный поток
    out[f"ofi{p}"] = delta / (total + EPS)
    out[f"bsr_log{p}"] = np.log((buy + 1) / (sell + 1))
    for w in ZWINS:
        out[f"delta_z{p}_{w}"] = _zscore(delta, w)
    for w in WINS:
        out[f"cvd{p}_{w}"] = delta.rolling(w).sum() / (total.rolling(w).sum() + EPS)
    out[f"vwap_dist{p}"] = (c - vwap) / (vwap + EPS)

    # Family B — энергия/волатильность
    for w in ZWINS:
        out[f"ntr_z{p}_{w}"] = _zscore(ntr, w)
        out[f"vol_z{p}_{w}"] = _zscore(total, w)
    avgtr = total / (ntr + EPS)
    out[f"avgtr{p}"] = avgtr
    out[f"avgtr_z{p}"] = _zscore(avgtr, 100)
    disp = rng / c
    out[f"disp_z{p}"] = _zscore(disp, 100)

    # Family C — накопление → разгрузка
    out[f"effort_result{p}"] = _zscore(total / rng, 100)
    cvd_cum = delta.cumsum()
    for w in [6, 24]:
        out[f"divergence{p}_{w}"] = _roll_slope_norm(cvd_cum, w) - _roll_slope_norm(c, w)
    sgn = np.sign(delta)
    for w in [6, 24]:
        out[f"delta_persist{p}_{w}"] = sgn.rolling(w).mean()
    persist6 = sgn.rolling(6).mean()
    dabs = delta.abs()
    out[f"exhaust{p}"] = persist6 * (-(dabs - dabs.shift(3)))
    out[f"climax{p}"] = _zscore(ntr, 100) * _zscore(disp, 100)
    return out


def _cross_market(df: pd.DataFrame) -> pd.DataFrame:
    """Различия потока перп vs спот (lead-lag отвергнут, но дивергенции оставлены)."""
    out = pd.DataFrame(index=df.index)
    ofi_p = df["of_delta"] / (df["of_total_vol"] + EPS)
    ofi_s = df["of_delta_spot"] / (df["of_total_vol_spot"] + EPS)
    out["xm_ofi_diff"] = ofi_p - ofi_s
    out["xm_ntr_ratio"] = np.log((df["of_ntrades"] + 1) / (df["of_ntrades_spot"] + 1))
    out["xm_vol_ratio"] = np.log((df["of_total_vol"] + EPS) / (df["of_total_vol_spot"] + EPS))
    cvd_p = df["of_delta"].rolling(24).sum() / (df["of_total_vol"].rolling(24).sum() + EPS)
    cvd_s = df["of_delta_spot"].rolling(24).sum() / (df["of_total_vol_spot"].rolling(24).sum() + EPS)
    out["xm_cvd24_diff"] = cvd_p - cvd_s
    return out


def _postprocess(out: pd.DataFrame) -> pd.DataFrame:
    """Обработка как у инкумбентов: inf→nan, clip по типу фичи, fillna(0)."""
    out = out.replace([np.inf, -np.inf], np.nan)
    for col in out.columns:
        # лог-отношения (bsr_log, xm_*_ratio) → узкий clip; остальное → z-clip
        lim = _R_CLIP if ("bsr_log" in col or "_ratio" in col) else _Z_CLIP
        out[col] = out[col].clip(-lim, lim)
    return out.fillna(0.0)


def build(df: pd.DataFrame) -> pd.DataFrame:
    if "of_delta" not in df.columns:
        return pd.DataFrame(index=df.index)
    out = _flow_features(df, suf="")
    if "of_delta_spot" in df.columns:
        out = pd.concat([out, _flow_features(df, suf="_spot"), _cross_market(df)], axis=1)
    return _postprocess(out)


# ── Разбивка по семействам для абляции (батчи теста robustness) ──
# Имена БЕЗ префикса %-orderflow__ (миксин добавит). Используется OrderflowMixin
# для выбора батча через freqai.orderflow_family.
def family_columns(family: str, with_spot: bool = True) -> list[str]:
    """Колонки одного семейства. family: A|B|C|X|ALL."""
    mk = lambda base: ([f"{c}" for c in base]
                       + ([f"{c}_spot" for c in base] if with_spot else []))
    A = mk(["ofi", "bsr_log", "delta_z_50", "delta_z_100",
            "cvd_6", "cvd_24", "cvd_48", "vwap_dist"])
    B = mk(["ntr_z_50", "ntr_z_100", "vol_z_50", "vol_z_100",
            "avgtr", "avgtr_z", "disp_z"])
    C = mk(["effort_result", "divergence_6", "divergence_24",
            "delta_persist_6", "delta_persist_24", "exhaust", "climax"])
    X = ["xm_ofi_diff", "xm_ntr_ratio", "xm_vol_ratio", "xm_cvd24_diff"]
    fam = {"A": A, "B": B, "C": C, "X": X}
    if family == "ALL":
        return A + B + C + X
    return fam[family]
