"""
MR-Range, ступень M (ML) — единая точка истины для носителей, масок сетапа и меток голов.

Бриф: `agent/factory/briefs/MR_Range_ML_2026-10.md` §2. Журнал: `user-data-ai/strategies/MR_Range_ML_Research.md`.
Один и тот же код импортируют ТРИ потребителя (паритет лаборатория ↔ движок = 0, ошибки #43 / #47):
  * Target Lab / Feature Lab — модули `target_lab/targets/mr_outcome.py`, `mr_mae_fwd.py`, `mr_ext.py`
    и маски `signals/mr_setup_<носитель>.py`, `signals/mr_setup_any2h.py`;
  * движок freqtrade — `user-data-ai/strategies_mr/MRRangeFreqAI.py` (`set_freqai_targets`, маркер сетапа);
  * офлайн-стенд — колонки `ref_*` (правило вместо модели) из дампа предсказаний.

Индикаторы, входы, состояния и фильтр волатильности — ТОЛЬКО `analytics.signals.mr_core` (та же формула, что у стенда
`mr_stand.chain_node` и движка `MRRangeBaseline`). Метки используют будущее (это их суть), признаки — нет.

Головы (лонг; шорт — зеркально, сторона задаётся аргументом `side`):
  r_<носитель> — исход сделки носителя в R с его барьерами: вход open[t+1], стоп entry − sl·ATR14[t] по low баров ТФ
                 (гэп — по open), выход на «средней» каркаса по close бара (xf > 0 — по EMA(xf) закрытий, тот же уровень),
                 тайм-стоп (ts = 1: на баре hb/2 закрытие ≤ входа → выход по close), барьер hb — по close бара t + hb/ТФ;
                 при стопе и средней в одном баре — стоп первым; минус издержки COST_FRAC·entry / (sl·ATR).
                 Вне сетапа носителя 0.0; хвост без полного горизонта — NaN.
  mae_H        — −(open[t+1] − min low[t+1 .. t+H]) / ATR14[t], клип [−8, 0]; рыночная (все бары); выше = лучше.
  ext_O        — сглаженный экстремум (как `target_lab.targets.extrema_smoothed`): −1 у локальных минимумов low, +1 у
                 максимумов high (порядок O), гауссово сглаживание σ = max(1, O/4). Нормировка — на пик одиночного
                 импульса (аналитическая константа) с клипом [−1, 1] вместо деления на максимум всего ряда: ранг тот же,
                 но значение бара не зависит от длины кадра (паритет лаборатория ↔ движок). Первые / последние 2·O
                 баров — NaN. Для лонга «лучше» = НИЖЕ (#48: знак явно в гейте).
  pa_H         — (MFE_H − MAE_H) / ATR14[t] от open[t+1] (опциональный аналог экстремума); выше = лучше.
Колонки «правило вместо модели» (бриф §2, контроль б): ref_mae = ATR14 / close; ref_ext = позиция close в окне
[t−O, t] в шкале [−1, 1] (`extrema_smoothed.reference_feature`); ref_r = глубина сетапа (средняя − close) / ATR14 (лонг).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelextrema

from analytics.signals import mr_core as mc

COST_FRAC: float = 0.0016          # комиссия 0.06 % × 2 + проскальзывание 0.02 % × 2 (как стенд, MR_SLIP по умолчанию)
MAE_CLIP: float = 8.0

# Носители ступени M (бриф §1): узлы ступени R без слоёв R+ (кроме выхода по EMA3 — ось xf).
CARRIERS: Dict[str, Dict] = {
    "k4_1444": {"tf": "2h", "frame": "K4", "entry": {"n": 20}, "state": "off", "thr": None, "sl": 2.5, "hb": 72, "ts": 0,
                "vol": 0.8, "side": "long", "xf": 0, "node": 1444, "dir": "K4_2h_r2a"},
    "k4_1012": {"tf": "2h", "frame": "K4", "entry": {"n": 20}, "state": "off", "thr": None, "sl": 2.5, "hb": 24, "ts": 0,
                "vol": 0.8, "side": "long", "xf": 0, "node": 1012, "dir": "K4_2h_r2a"},
    "k2_388": {"tf": "2h", "frame": "K2", "entry": {"lo": 25, "hi": 75}, "state": "off", "thr": None, "sl": 2.0, "hb": 24,
               "ts": 1, "vol": 0.8, "side": "long", "xf": 0, "node": 388, "dir": "K2_2h_r2a"},
    "k1_1444": {"tf": "2h", "frame": "K1", "entry": {"k": 2.0}, "state": "off", "thr": None, "sl": 3.0, "hb": 48, "ts": 0,
                "vol": 0.8, "side": "long", "xf": 0, "node": 1444, "dir": "K1_2h_r2a"},
    "k3_6204": {"tf": "4h", "frame": "K3", "entry": {"dev": 2.0, "candle": "none"}, "state": "er", "thr": 0.3, "sl": 3.0,
                "hb": 72, "ts": 0, "vol": 0.5, "side": "both", "xf": 0, "node": 6204, "dir": "K3_4h_r2a"},
}
# Ослабленные носители (v3 03.10, бриф §10.2 C = блок F §9.4; выбор — стенд C1 `out/ml_pool/v3F_loosen.md`, лучший по мин. PF среди прошедших §9.3
# в группе строгого носителя): барьеры / сторона / выход — как у строгого; ослаблены только вход и фильтр vol. В CARRIERS_2H НЕ входят
# (маска m_any и колонки ref кэша не меняются); метки / маски / правила — дозаписью `ml_fl_select.py addlab`.
CARRIERS.update({
    "k2_l": {"tf": "2h", "frame": "K2", "entry": {"lo": 29, "hi": 71}, "state": "off", "thr": None, "sl": 2.0, "hb": 24, "ts": 1,
             "vol": 0.6, "side": "long", "xf": 0, "node": 6, "dir": "K2_2h_v3F"},
    "k1_l": {"tf": "2h", "frame": "K1", "entry": {"k": 1.75}, "state": "off", "thr": None, "sl": 3.0, "hb": 48, "ts": 0,
             "vol": 0.6, "side": "long", "xf": 0, "node": 3, "dir": "K1_2h_v3F"},
    "k4_l": {"tf": "2h", "frame": "K4", "entry": {"n": 20}, "state": "off", "thr": None, "sl": 2.5, "hb": 72, "ts": 0,
             "vol": 0.6, "side": "long", "xf": 0, "node": 1, "dir": "K4_2h_v3F"},
    "k4_l24": {"tf": "2h", "frame": "K4", "entry": {"n": 20, "reb": 0.25}, "state": "off", "thr": None, "sl": 2.5, "hb": 24, "ts": 0,
               "vol": 0.6, "side": "long", "xf": 0, "node": 11, "dir": "K4_2h_v3F"},
})
# v4 (06.10, бриф §11.1): ослабленный K2 — только вход RSI 29/71 при прежнем фильтре vol ≥ 0.8 (пример пользователя; критерий N ×1.8 отменён).
# Как k2_l: в CARRIERS_2H и m_any_l НЕ входит; метки / маска / правило — дозаписью `ml_fl_select.py addlab`.
CARRIERS["k2_l8"] = {"tf": "2h", "frame": "K2", "entry": {"lo": 29, "hi": 71}, "state": "off", "thr": None, "sl": 2.0, "hb": 24, "ts": 1,
                     "vol": 0.8, "side": "long", "xf": 0, "node": 2, "dir": "K2_2h_v3F"}
# Часть 3 (08.10, бриф MR_Range_Short_2026-10 §5 + поправка v1.1 «только шорт»): шорт-носители ML — лучшие по мин. PF узлы итерации 1 без фильтров
# htf / btc (их нет в метках и движке). В CARRIERS_2H / CARRIERS_4H / m_any НЕ входят; метки / маски / правила — дозаписью `ml_fl_select.py addlab`.
CARRIERS.update({
    "k1s": {"tf": "2h", "frame": "K1", "entry": {"k": 2.0}, "state": "off", "thr": None, "sl": 3.0, "hb": 48, "ts": 0,
            "vol": 0.8, "side": "short", "xf": 0, "node": 0, "dir": "K1_2h_s1_pk"},
    "k2s": {"tf": "2h", "frame": "K2", "entry": {"lo": 25, "hi": 75}, "state": "off", "thr": None, "sl": 2.0, "hb": 24, "ts": 1,
            "vol": 0.5, "side": "short", "xf": 0, "node": 0, "dir": "K2_2h_s1_pk"},
    "k3s": {"tf": "4h", "frame": "K3", "entry": {"dev": 2.0, "candle": "none"}, "state": "er", "thr": 0.3, "sl": 3.0, "hb": 72, "ts": 0,
            "vol": 0.5, "side": "short", "xf": 0, "node": 1, "dir": "K3_4h_s1_pk"},
})
# Часть 3 v3 (09.10, бриф MR_Range_Short §13.1): шорт-носители ML — новые базы v2 (свип вход × стоп, соседи по барьеру, сочетания «И» — frame KC с вложенными
# параметрами). В CARRIERS_2H / CARRIERS_4H / m_any не входят; метки / маски / правила — дозаписью `ml_fl_select.py addlab`.
_PK2, _PK1, _PK4, _PK3 = {"lo": 25, "hi": 75}, {"k": 2.0}, {"n": 20, "reb": 0.5}, {"dev": 2.0, "candle": "none"}
CARRIERS.update({
    "c1": {"tf": "2h", "frame": "K2", "entry": {"lo": 25, "hi": 75}, "state": "off", "thr": None, "sl": 3.0, "hb": 48, "ts": 1,
           "vol": 0.5, "side": "short", "xf": 0, "node": 2, "dir": "K2_2h_s2_hb"},
    "c2": {"tf": "2h", "frame": "K2", "entry": {"lo": 25, "hi": 80}, "state": "off", "thr": None, "sl": 3.0, "hb": 48, "ts": 1,
           "vol": 0.5, "side": "short", "xf": 0, "node": 5, "dir": "K2_2h_s2_hb"},
    "c3": {"tf": "2h", "frame": "KC", "entry": {"a": "K2", "pa": _PK2, "b": "K1", "pb": _PK1, "w": 1, "mean": "a"}, "state": "off", "thr": None,
           "sl": 2.0, "hb": 48, "ts": 0, "vol": 0.5, "side": "short", "xf": 0, "node": 24, "dir": "KC_2h_s2_kc2"},
    "c4": {"tf": "2h", "frame": "KC", "entry": {"a": "K2", "pa": _PK2, "b": "K4", "pb": _PK4, "w": 3, "mean": "a"}, "state": "off", "thr": None,
           "sl": 3.0, "hb": 48, "ts": 0, "vol": 0.5, "side": "short", "xf": 0, "node": 13, "dir": "KC_2h_s2_kc2"},
    "c5": {"tf": "2h", "frame": "K4", "entry": {"n": 20, "reb": 0.5}, "state": "off", "thr": None, "sl": 3.5, "hb": 72, "ts": 0,
           "vol": 0.8, "side": "short", "xf": 0, "node": 2, "dir": "K4_2h_s2_sw"},
    "c6": {"tf": "4h", "frame": "KC", "entry": {"a": "K3", "pa": _PK3, "b": "K4", "pb": _PK4, "w": 1, "mean": "b"}, "state": "off", "thr": None,
           "sl": 3.0, "hb": 72, "ts": 0, "vol": 0.5, "side": "short", "xf": 0, "node": 84, "dir": "KC_4h_s2_kc4"},
})
# K2·388 + EMA3 использует голову r_k2_388 (упрощение брифа §2: уровень выхода тот же, отличается только триггер); так же k2_l + EMA3 — r_k2_l
CARRIERS_2H = ("k4_1444", "k4_1012", "k2_388", "k1_1444")
CARRIERS_4H = ("k3_6204",)


# ----------------------------------------------------------------------------------------------
# Кадр: лаборатория отдаёт DatetimeIndex, движок — колонку date и RangeIndex
# ----------------------------------------------------------------------------------------------
def as_time_indexed(df: pd.DataFrame) -> pd.DataFrame:
    """Кадр с DatetimeIndex (UTC) и колонками OHLCV — без копирования значений, если уже так."""
    if isinstance(df.index, pd.DatetimeIndex):
        return df
    if "date" not in df.columns:
        raise ValueError("mr_labels: нужен DatetimeIndex или колонка date")
    out = df.set_index(pd.to_datetime(df["date"], utc=True))
    out.index.name = "date"
    return out


def infer_tf(df: pd.DataFrame) -> str:
    """Таймфрейм кадра по медиане шага времени (2h / 4h / 1h)."""
    idx = as_time_indexed(df).index
    step = pd.Series(idx[1:] - idx[:-1]).median()
    hours = int(round(step.total_seconds() / 3600.0))
    tf = f"{hours}h"
    if tf not in mc.TF_HOURS:
        raise ValueError(f"mr_labels: неподдерживаемый шаг {step}")
    return tf


def _context(df: pd.DataFrame, tf: Optional[str]) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    d = as_time_indexed(df)
    tf = tf or infer_tf(d)
    ind = mc.build_indicators(d, tf)
    return d, ind, tf


# ----------------------------------------------------------------------------------------------
# Маска сетапа носителя (= сигналы узла без ML: вход каркаса & состояние & vol & сторона; как стенд до цепочки)
# ----------------------------------------------------------------------------------------------
def setup_signals(df: pd.DataFrame, carrier: str, tf: Optional[str] = None,
                  _ctx: Optional[Tuple[pd.DataFrame, pd.DataFrame, str]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Маски сигналов лонга и шорта носителя (bool-массивы по барам) и ряд «средней».

    Совпадает с `mr_stand.chain_node` до цепочки (gl / gs без проверки будущих баров и окна лет) и с
    `MRRangeBaseline.populate_entry_trend` без `trade_from`."""
    c = CARRIERS[carrier]
    d, ind, tf = _ctx if _ctx is not None else _context(df, tf)
    lm, sm, mean = mc.entry_masks(d, ind, c["frame"], c["entry"])
    st = mc.state_mask(ind, c["state"], c["thr"], n_donch=int(c["entry"].get("n", 40))).values
    a = ind["atr14"].values.astype(float)
    ok = st & np.isfinite(a) & (a > 0) & np.isfinite(d["close"].values.astype(float))
    gl = lm.values & ok
    gs = sm.values & ok
    if float(c["vol"]) > 0:
        vm = np.nan_to_num(mc.vol_rank_365(d, ind, tf).values.astype(float), nan=-1.0) >= float(c["vol"])
        gl &= vm
        gs &= vm
    if c["side"] == "long":
        gs = np.zeros_like(gs)
    elif c["side"] == "short":
        gl = np.zeros_like(gl)
    both = gl & gs
    gl &= ~both
    gs &= ~both
    return gl, gs, mean.values.astype(float)


def setup_mask(df: pd.DataFrame, carrier: str, tf: Optional[str] = None) -> pd.Series:
    """Маска сетапа носителя (обе стороны) на индексе входного кадра."""
    gl, gs, _ = setup_signals(df, carrier, tf)
    return pd.Series(gl | gs, index=df.index)


def setup_mask_any(df: pd.DataFrame, carriers: Tuple[str, ...]) -> pd.Series:
    """Объединение масок носителей одного ТФ (маска рыночных голов mae / ext)."""
    ctx = _context(df, None)
    m = np.zeros(len(df), dtype=bool)
    for k in carriers:
        gl, gs, _ = setup_signals(df, k, _ctx=ctx)
        m |= gl | gs
    return pd.Series(m, index=df.index)


# ----------------------------------------------------------------------------------------------
# Метки
# ----------------------------------------------------------------------------------------------
def r_outcome(df: pd.DataFrame, carrier: str, tf: Optional[str] = None, fixed: bool = False) -> pd.Series:
    """Исход сделки носителя в R с его барьерами и издержками (см. модуль); вне сетапа 0.0, хвост — NaN.

    fixed (голова `rfix_<носитель>`, v2 02.10, бриф §9.4 E): цель ЗАМОРОЖЕНА на уровне средней сигнального бара t (стоп, тайм-стоп и
    барьер те же) — эмпирический ответ на вопрос о подвижной средней; fixed=False — исполнение бота (бит-в-бит v1)."""
    c = CARRIERS[carrier]
    ctx = _context(df, tf)
    d, ind, tf = ctx
    gl, gs, mean = setup_signals(df, carrier, _ctx=ctx)
    o = d["open"].values.astype(float)
    hi = d["high"].values.astype(float)
    lo = d["low"].values.astype(float)
    cl = d["close"].values.astype(float)
    a = ind["atr14"].values.astype(float)
    xv = mc.ema(d["close"], int(c["xf"])).values.astype(float) if int(c["xf"]) > 0 else cl
    n = len(d)
    htf = int(c["hb"]) // mc.TF_HOURS[tf]
    tk = (htf // 2) if int(c["ts"]) else 0
    sl = float(c["sl"])
    out = np.zeros(n, dtype=float)
    out[max(0, n - htf - 1):] = np.nan                    # нет полного горизонта — метка не определена
    for side, sig in ((1, gl), (-1, gs)):
        for t in np.flatnonzero(sig):
            if t + htf >= n:
                continue
            entry = o[t + 1]
            risk = sl * a[t]
            if not (np.isfinite(entry) and np.isfinite(risk) and risk > 0):
                out[t] = np.nan
                continue
            stop = entry - side * risk
            px = np.nan
            m_fix = mean[t]
            for k in range(1, htf + 1):
                j = t + k
                if side == 1 and lo[j] <= stop:            # стоп первым (в том же баре, что и средняя)
                    px = min(o[j], stop) if k > 1 else stop
                    break
                if side == -1 and hi[j] >= stop:
                    px = max(o[j], stop) if k > 1 else stop
                    break
                m_j, x_j = (m_fix if fixed else mean[j]), xv[j]
                if np.isfinite(m_j) and np.isfinite(x_j) and ((side == 1 and x_j >= m_j) or (side == -1 and x_j <= m_j)):
                    px = cl[j]
                    break
                if tk and k == tk and side * (cl[j] - entry) <= 0:
                    px = cl[j]
                    break
                if k == htf:
                    px = cl[j]
            out[t] = side * (px - entry) / risk - COST_FRAC * entry / risk
    return pd.Series(out, index=df.index, name=f"{'rfix' if fixed else 'r'}_{carrier}")


def mae_fwd(df: pd.DataFrame, horizon: int, side: int = 1) -> pd.Series:
    """−MAE за horizon баров от open[t+1] в ATR14[t], клип [−8, 0]; хвост — NaN."""
    d = as_time_indexed(df)
    a = mc.atr(d, 14).values.astype(float)
    o = d["open"].values.astype(float)
    n = len(d)
    entry = np.full(n, np.nan)
    entry[:-1] = o[1:]
    if side == 1:
        ext = d["low"].rolling(horizon, min_periods=horizon).min().shift(-horizon).values.astype(float)
        mae = entry - ext
    else:
        ext = d["high"].rolling(horizon, min_periods=horizon).max().shift(-horizon).values.astype(float)
        mae = ext - entry
    val = -np.clip(np.maximum(mae, 0.0) / np.where(a > 0, a, np.nan), 0.0, MAE_CLIP)
    return pd.Series(val, index=df.index, name=f"mae_{horizon}")


def maes_fwd(df: pd.DataFrame, horizon: int) -> pd.Series:
    """−MAE ШОРТА за horizon баров от open[t+1] в ATR14[t] (голова `maes_H` 4h-трека: K3·6204 торгует обе стороны), клип [−8, 0]."""
    return mae_fwd(df, horizon, side=-1).rename(f"maes_{horizon}")


def pa_fwd(df: pd.DataFrame, horizon: int, side: int = 1) -> pd.Series:
    """(MFE − MAE) за horizon баров от open[t+1] в ATR14[t] (сторона side); хвост — NaN."""
    d = as_time_indexed(df)
    a = mc.atr(d, 14).values.astype(float)
    o = d["open"].values.astype(float)
    n = len(d)
    entry = np.full(n, np.nan)
    entry[:-1] = o[1:]
    hh = d["high"].rolling(horizon, min_periods=horizon).max().shift(-horizon).values.astype(float)
    ll = d["low"].rolling(horizon, min_periods=horizon).min().shift(-horizon).values.astype(float)
    if side == 1:
        mfe, mae = hh - entry, entry - ll
    else:
        mfe, mae = entry - ll, hh - entry
    val = (np.maximum(mfe, 0.0) - np.maximum(mae, 0.0)) / np.where(a > 0, a, np.nan)
    return pd.Series(np.clip(val, -MAE_CLIP, MAE_CLIP), index=df.index, name=f"pa_{horizon}")


def _impulse_peak(sigma: float) -> float:
    """Пик гауссова сглаживания одиночного единичного импульса (нормировка ext без зависимости от длины ряда)."""
    w = int(4 * sigma + 0.5)
    imp = np.zeros(2 * w + 1)
    imp[w] = 1.0
    return float(gaussian_filter1d(imp, sigma=sigma)[w])


def ext_smoothed(df: pd.DataFrame, order: int) -> pd.Series:
    """Сглаженный экстремум порядка order (см. модуль); первые и последние 2·order баров — NaN."""
    d = as_time_indexed(df)
    lows = d["low"].values.astype(float)
    highs = d["high"].values.astype(float)
    n = len(d)
    lab = np.zeros(n, dtype=float)
    lab[argrelextrema(lows, np.less_equal, order=order)[0]] = -1.0
    lab[argrelextrema(highs, np.greater_equal, order=order)[0]] = 1.0
    sigma = max(1.0, order / 4.0)
    sm = gaussian_filter1d(lab, sigma=sigma) / _impulse_peak(sigma)
    sm = np.clip(sm, -1.0, 1.0)
    sm[: 2 * order] = np.nan
    sm[max(0, n - 2 * order):] = np.nan
    return pd.Series(sm, index=df.index, name=f"ext_{order}")


# ----------------------------------------------------------------------------------------------
# Колонки «правило вместо модели» (только прошлое)
# ----------------------------------------------------------------------------------------------
def ref_columns(df: pd.DataFrame, tf: Optional[str] = None, ext_orders: Tuple[int, ...] = (6, 12)) -> pd.DataFrame:
    """ref_mae (ATR14 / close), ref_ext_O (позиция close в окне [t−O, t], [−1, 1]), ref_r_<носитель> (глубина до средней в ATR)."""
    ctx = _context(df, tf)
    d, ind, tf = ctx
    out = pd.DataFrame(index=df.index)
    a = ind["atr14"].values.astype(float)
    out["ref_mae"] = a / d["close"].values.astype(float)
    for o_ in ext_orders:
        w = o_ + 1
        ph = d["high"].rolling(w).max()
        pl = d["low"].rolling(w).min()
        rng = (ph - pl).replace(0, np.nan)
        out[f"ref_ext_{o_}"] = (2.0 * (d["close"] - pl) / rng - 1.0).values
    carriers = CARRIERS_2H if tf == "2h" else CARRIERS_4H
    for k in carriers:
        c = CARRIERS[k]
        _, _, mean = mc.entry_masks(d, ind, c["frame"], c["entry"])
        out[f"ref_r_{k}"] = (mean.values.astype(float) - d["close"].values.astype(float)) / np.where(a > 0, a, np.nan)
    return out


def ref_r(df: pd.DataFrame, carrier: str, tf: Optional[str] = None) -> pd.Series:
    """Правило «глубина сетапа до средней» одного носителя (та же формула, что ref_r_<носитель> в `ref_columns`; v2 — для новых носителей)."""
    c = CARRIERS[carrier]
    d, ind, tf = _context(df, tf)
    _, _, mean = mc.entry_masks(d, ind, c["frame"], c["entry"])
    a = ind["atr14"].values.astype(float)
    val = (mean.values.astype(float) - d["close"].values.astype(float)) / np.where(a > 0, a, np.nan)
    return pd.Series(val, index=df.index, name=f"ref_r_{carrier}")


def ref_extra(df: pd.DataFrame, name: str, tf: Optional[str] = None) -> pd.Series:
    """v4 (06.10, бриф §11.2 «правило вместо модели» (б)): колонки «строгое условие входа внутри ослабленного» (только прошлое).

    rsidip<L> — минимум RSI14 в непрерывном отрезке баров с RSI14 < L, закончившемся на баре t−1 (NaN, если RSI14[t−1] ≥ L): на сигнале
                K2 с уровнем L (RSI пересёк L снизу на баре t) это глубина провала; строгое условие K2·388 внутри RSI 29/71 —
                «провал ниже 25» ⇔ rsidip29 < 25; гейт той же доли — `veto:nref_rsidip29:q` (оставляет самые глубокие провалы);
    volrank   — ранг ATR % за 365 дней (`mc.vol_rank_365`, фильтр vol носителей): строгое условие vol ≥ 0.8 внутри vol ≥ 0.6;
    ext_<O>   — v5: правило «позиция close в окне [t−O, t]» для новых порядков экстремума (ref_ext_24), формула `ref_columns`."""
    d, ind, tf = _context(df, tf)
    if name.startswith("rsidip"):
        lvl = float(name[len("rsidip"):])
        r = ind["rsi14"]
        below = r < lvl
        run_id = (~below).cumsum()
        runmin = r.where(below).groupby(run_id).cummin()
        val = runmin.shift(1).values.astype(float)
    elif name == "volrank":
        val = mc.vol_rank_365(d, ind, tf).values.astype(float)
    elif name.startswith("ext_"):                        # v5 (06.10): позиция close в окне [t−O, t] (та же формула, что ref_ext_O в `ref_columns`)
        w = int(name[4:]) + 1
        ph = d["high"].rolling(w).max()
        pl = d["low"].rolling(w).min()
        rng = (ph - pl).replace(0, np.nan)
        val = (2.0 * (d["close"] - pl) / rng - 1.0).values.astype(float)
    else:
        raise ValueError(f"mr_labels: неизвестная колонка правила {name}")
    return pd.Series(val, index=df.index, name=f"ref_{name}")


def head_label(df: pd.DataFrame, head: str, tf: Optional[str] = None) -> pd.Series:
    """Метка головы по имени: r_<носитель> | rfix_<носитель> | mae_<H> | ext_<O> | pa_<H> (лонг)."""
    if head.startswith("r_"):
        return r_outcome(df, head[2:], tf)
    if head.startswith("rfix_"):
        return r_outcome(df, head[5:], tf, fixed=True)
    kind, _, par = head.partition("_")
    if kind == "mae":
        return mae_fwd(df, int(par))
    if kind == "maes":
        return maes_fwd(df, int(par))
    if kind == "ext":
        return ext_smoothed(df, int(par))
    if kind == "pa":
        return pa_fwd(df, int(par))
    raise ValueError(f"mr_labels: неизвестная голова {head}")


def head_mask(df: pd.DataFrame, head: str, tf: Optional[str] = None) -> pd.Series:
    """Маска отбора признаков головы (#47): r — сетап своего носителя; mae / ext / pa — объединение носителей ТФ."""
    tf = tf or infer_tf(df)
    if head.startswith("r_"):
        return setup_mask(df, head[2:], tf)
    if head.startswith("rfix_"):
        return setup_mask(df, head[5:], tf)
    return setup_mask_any(df, CARRIERS_2H if tf == "2h" else CARRIERS_4H)
