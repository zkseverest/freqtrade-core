"""
Grid-Range — единая точка истины стратегии «решётка в боковике» (`user-data-ai/strategies_grid/GridRangeBaseline.py`) и офлайн-стенда
(`analytics/runs/grid_range/grid_stand.py`). Версия 2 (12.10.2026, бриф `agent/factory/briefs/Grid_Range_2026-10.md` §3):

Здесь живут: индикаторы коридора (канал Дончиана предыдущих n баров, касания краёв, «протестированный» коридор, профиль объёма — POC и область
стоимости, VWAP от начала коридора), состояния рынка (уровень и затухание волатильности, расширение, тренд пары дневной и локальный, CUSUM),
триггеры первого входа (dev / dev_x / edge / candle / rsi / bb / cusum) и ряд «средней» (цель выхода: mid / poc / ema20 / vwap).
Исполнение решётки (докупки, тейки ног, стоп, ранние выходы) — в движке и стенде, по одним и тем же колонкам этой таблицы.

Базовые индикаторы (ATR14, ADX14, ER20, Боллинджер, RSI14, EMA20/50, ранги 100 дней, свечи разворота) берутся из `mr_core` — те же формулы, что у
ветки MR-Range. Только pandas/numpy, shift ≥ 0 (без заглядывания; свинг-уровни подтверждаются через 2 бара и помечаются на баре подтверждения).
Окна в ДНЯХ переводятся в бары через `mr_core.bars_per_day(tf)` — одно место для всех потребителей (ошибка #43).
Значения по умолчанию = поведение версии 1 (бит-в-бит: регрессия `smoke3`).

Копия `_tf` (15.10.2026, фабрика Grid_TF_Compare, бриф `agent/factory/briefs/Grid_TF_Compare_2026-10.md` §2.1 «окна во времени»): на ВПС2 заменяет
`analytics/signals/grid_range.py`; в репозиторий ВПС1 — отдельным файлом, пока идёт фабрика Grid_Range_ML. Добавлены ключи с умолчаниями бит-в-бит:
`atr_n` (14 — ATR14 из mr_core; иначе колонка atr14 = ATR(atr_n) Уайлдера — стоп, корзины профиля, ранг ATR % и все потребители) и
`mean_n` + `mean_mode` "sman" (средняя = SMA(mean_n) закрытий; ось «выход SMA ТФ против SMA во времени»). Регрессия — журнал Grid_TF_Compare t·0.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from analytics.signals import mr_core as mc

# Параметры ядра (состояние + триггер + средняя). Исполнение (шаг решётки, тейки, стоп, ранние выходы) — в движке / стенде.
DEFAULTS: Dict = {
    # --- коридор ---
    "n": 100,            # период канала Дончиана — ПРЕДЫДУЩИЕ n баров ТФ (текущий бар может пробивать границу)
    "box": "donch",      # donch — канал как есть; tested — оба края протестированы за tested_bars (цена ходила от края до края)
    "tested_bars": 60,   # окно «оба края протестированы» (бары ТФ)
    "touch_tol": 0.25,   # касание края: low ≤ нижний край + tol·ATR (high ≥ верхний − tol·ATR)
    "age_min": 24,       # коридор сформирован: ≥ age_min закрытых баров подряд без нового экстремума канала
    "w_min": 4.0,        # ширина канала в ATR14 ≥ w_min (0 = off) — «размах» боковика
    "w_max": 12.0,       # ширина канала в ATR14 ≤ w_max (0 = off) — отсев трендовых размахов
    "w_rank_max": 0.0,   # ранг ширины канала за rank_days ≤ порога (0 = off)
    "rank_days": 100,    # окно ранга ширины канала (дни)
    # --- средняя (цель выхода) и профиль объёма ---
    "mean_mode": "mid",  # mid — середина канала; poc — POC объёма за n баров; ema20 — EMA20 закрытий; vwap — VWAP от начала коридора
    "vp_bin": 0.5,       # ширина корзины профиля объёма в ATR14
    "vp_area": 0.70,     # доля объёма области стоимости (VAL/VAH)
    # --- триггер первого входа ---
    "trigger": "dev",    # dev | dev_x | edge | candle | rsi | bb | cusum (бриф §3.6)
    "unit": "atr",       # единица отклонения/шага: atr — ATR14; width — половина ширины канала
    "d0": 1.0,           # dev / dev_x / candle: отклонение от средней ≥ d0 единиц
    "d_max": 0.0,        # отклонение ≤ d_max единиц (0 = без ограничения)
    "edge_tol": 0.25,    # edge: касание края ≤ tol·ATR (та же величина — допуск докупки «у края» в движке)
    "edge_reb": 0.5,     # edge: отбой закрытием ≥ reb·ATR от края
    "candle": "any",     # candle: ppr | pin | ob | any
    "rsi_lo": 25.0,      # rsi: пересечение уровня снизу вверх (лонг); шорт — rsi_hi сверху вниз
    "rsi_hi": 75.0,
    "quiet": 0.0,        # квалификатор: ATR(quiet_bars) / ATR14 ≤ quiet на сигнальном баре (толчок выдохся); 0 = off
    "quiet_bars": 3,
    # --- волатильность ---
    "vol_min": 0.0,      # ранг ATR % за 365 д ≥ (0 = off)
    "vol_max": 0.0,      # ранг ATR % за 365 д ≤ (0 = off)
    "vdecay": 0.0,       # затухание: ATR14 / ATR14[−vdecay_bars] ≤ vdecay (0 = off)
    "vdecay_bars": 24,
    "vpeak": 0,          # затухание после всплеска: за vpeak дней был ранг ≥ vpeak_rank и ATR14 ниже пика на ≥ vpeak_drop (0 = off)
    "vpeak_rank": 0.8,
    "vpeak_drop": 0.2,
    "vexp_max": 0.0,     # расширение: ATR14 / ATR(atr_long) ≤ порога (0 = off)
    "atr_long": 100,
    "bbw_max": 0.0,      # сжатие: ранг ширины Боллинджера ≤ (0 = off)
    "bbw_min": 0.0,      # широкие ленты: ранг ширины Боллинджера ≥ (0 = off)
    # --- тренд ---
    "adx_max": 0.0,      # ADX14 < adx_max (0 = off)
    "er_max": 0.0,       # ранг ER Кауфмана(20) ≤ порога (0 = off)
    "slope_max": 0.0,    # |наклон средней линии за slope_bars| в ATR ≤ порога (0 = off)
    "slope_bars": 12,
    "htf": "off",        # дневной тренд пары EMA20/50 по закрытым дням: off | with (по тренду) | against (против тренда)
    "htf_dist": 0.0,     # лонг только если цена ниже дневной EMA20 на ≥ htf_dist дневных ATR (шорт зеркально); 0 = off
    # --- CUSUM (симметричный, на лог-доходностях 2h в единицах ATR %) ---
    "cs_h": 2.0,         # порог события (единицы ATR)
    "cs_drift": 0.25,    # дрейф (единицы ATR на бар)
    "cs_veto": 0,        # вето входа: событие CUSUM любого направления за последние cs_veto баров (0 = off)
    # --- режим неопределённости (v3, 12.10: «заходить, когда рынок в неопределённости») — токены через «+», напр. "adx+ribbon" ---
    "regime": "donch",   # donch — коридор Дончиана (возраст/ширина, как v1–v2) · adx · chop · vhf · vr · ribbon · er · inside · va · off (любой бар)
    "chop_min": 61.8,    # Choppiness Index(14) ≥ (боковик)
    "vhf_max": 0.35,     # Vertical Horizontal Filter(28) ≤
    "vr_max": 0.8,       # variance ratio (q = 8, окно 200 баров) ≤ (возврат к среднему)
    "rib_max": 1.5,      # сжатие ленты EMA 8/21/55: (max − min) / ATR ≤
    "inside_min": 0.25,  # доля внутренних баров за 24 бара ≥ (медиана ≈ 0.17 на 2h)
    "regime_adx": 20.0,  # ADX14 < (для токена adx; `adx_max` остаётся отдельным фильтром)
    # --- старт тренда (детекторы для выхода `regime_exit`, токены через «+»): brk24 · cs · adx · ribbon · bbwalk · va · bigbar · any ---
    "adx_on": 25.0,      # ADX14 ≥ и растёт (3 бара) — старт тренда
    "rib_on": 2.0,       # лента EMA раскрылась: (max − min) / ATR ≥
    "bigbar_k": 2.0,     # импульсный бар: TR ≥ k·ATR и закрытие в крайних 20 % бара
    # --- подтверждение разворота свечным паттерном (библиотека проекта: pinbar / ppr / outside_bar; указание пользователя 12.10) ---
    "confirm": "off",    # off | pin | ppr | ob | any — первый вход любого триггера только при паттерне на сигнальном баре (сторона сделки)
    "confirm_vol": 0.0,  # объём сигнального бара ≥ k × SMA20 объёма (база знаний: поглощение без объёма — случайность); 0 = off
    "confirm_win": 0,    # окно подтверждения в барах: сетап (триггер) был на одном из последних k баров, паттерн — на текущем; 0 = тот же бар
    # --- ширины каналов (v4, указание 12.10 19:40): лента Боллинджера, канал Кельтнера, окно баланса по объёму ---
    "bb_n": 20,          # период ленты Боллинджера для триггера bb (20 — как mr_core, бит-в-бит)
    "bb_k": 2.0,         # ширина ленты в σ (1.5 / 2.0 / 2.5 / 3.0)
    "kc_m": 2.0,         # канал Кельтнера: EMA20 ± kc_m·ATR14 (триггер kc)
    "vp_n": 0,           # окно профиля объёма (баланс va, POC, VAL/VAH); 0 = период канала n
    # --- флэт / передышка после сильного движения при сохранившейся волатильности (режимы pause / nr / erlo / volhi) ---
    "imp_bars": 24,      # импульс: |close − close[−imp_bars]| ≥ imp_k·ATR …
    "imp_k": 3.0,
    "imp_days": 5,       # … случившийся за последние imp_days дней
    "pause_bars": 8,     # передышка: диапазон (max high − min low) последних pause_bars баров ≤ pause_w·ATR
    "pause_w": 2.5,
    "pause_vol": 0.5,    # … при ранге ATR % за 365 д ≥ pause_vol (волатильность ещё есть)
    "nr_bars": 12,       # узкий диапазон: диапазон последних nr_bars баров ≤ nr_w·ATR
    "nr_w": 3.0,
    "erlo_max": 0.3,     # «много движения без направления»: ранг ER ≤ erlo_max (токен erlo) …
    "volhi_min": 0.5,    # … при ранге ATR % ≥ volhi_min (токен volhi)
    "vwap_k": 1.5,       # VWAP-баланс (токен vwapb, фабрика f1): |close − VWAP предыдущих vp_n баров| ≤ vwap_k·ATR
    # --- издержки ---
    "atr_pct_min": 0.0,  # ATR14 / close ≥ % (0 = off): ход 1 ATR должен многократно покрывать комиссию 0.1 % + проскальзывание
    "rsi2_lo": 10.0, "rsi2_hi": 90.0, "rsi7_lo": 20.0, "rsi7_hi": 80.0, "zs_k": 2.0, "ibs_k": 0.2, "ndown_k": 3,
    # --- окна во времени (фабрика Grid_TF_Compare, 15.10), умолчания = бит-в-бит ---
    "atr_n": 14,         # период ATR (бары ТФ): 14 — ATR14 из mr_core; иначе колонка atr14 заменяется ATR(atr_n) до всех вычислений, где она нужна
    "mean_n": 20,        # период SMA для mean_mode "sman" (средняя = SMA(mean_n) закрытий; при mean_n 20 = sma20)
}

TRIGGERS = ("dev", "dev_x", "edge", "candle", "rsi", "bb", "cusum",
            "dev24", "dev48", "dev200", "rsi2", "rsi7", "pctb", "zs", "ibs", "ndown", "va_edge", "kc")
MEAN_MODES = ("mid", "poc", "ema20", "vwap", "mid24", "mid48", "mid200", "sma20", "bbmid", "sman")
REGIMES = ("donch", "adx", "chop", "vhf", "vr", "ribbon", "er", "inside", "va", "off", "pause", "nr", "erlo", "volhi", "vwapb")
ONSETS = ("brk24", "cs", "adx", "ribbon", "bbwalk", "va", "bigbar")


def params(p: Optional[Dict] = None) -> Dict:
    """Параметры ядра с заполненными умолчаниями (лишние ключи — например, исполнения — проходят без изменений)."""
    out = dict(DEFAULTS)
    if p:
        out.update(p)
    return out


def _dates(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Даты баров: колонка date (движок freqtrade) либо индекс (стенд)."""
    if "date" in df.columns:
        d = pd.to_datetime(df["date"])
        if d.dt.tz is None:
            d = d.dt.tz_localize("UTC")
        return pd.DatetimeIndex(d.values if d.dt.tz is None else d)
    return pd.DatetimeIndex(df.index)


# ----------------------------------------------------------------------------------------------
# Помощники: возраст, касания, свинги, профиль объёма, CUSUM
# ----------------------------------------------------------------------------------------------
def bars_since(flag: pd.Series) -> pd.Series:
    """Число баров с последнего True (0 на самом баре события); до первого события — NaN."""
    f = flag.fillna(False).astype(bool)
    grp = f.cumsum()
    age = grp.groupby(grp).cumcount().astype(float)
    return age.where(grp > 0)


def range_age(df: pd.DataFrame, hi: pd.Series, lo: pd.Series) -> pd.Series:
    """Возраст коридора: число закрытых баров подряд, у которых high ≤ граница сверху и low ≥ граница снизу
    (границы — канал ПРЕДЫДУЩИХ n баров). Бар с новым экстремумом (пробой) обнуляет счётчик; бары без канала — NaN."""
    valid = hi.notna() & lo.notna()
    brk = ((df["high"] > hi) | (df["low"] < lo)) | ~valid
    grp = brk.cumsum()
    age = grp.groupby(grp).cumcount().astype(float)
    return age.where(valid)


def swing_levels(df: pd.DataFrame, k: int = 2) -> Tuple[pd.Series, pd.Series]:
    """Свинг-минимумы / максимумы (фрактал k×k): low[t] ниже k баров слева и справа. Уровень подтверждается через k баров и
    помечается на баре подтверждения t + k (без заглядывания): значение = цена свинга, иначе NaN."""
    low, high = df["low"], df["high"]
    is_lo = pd.Series(True, index=df.index)
    is_hi = pd.Series(True, index=df.index)
    for s in range(1, k + 1):
        is_lo &= (low < low.shift(s)) & (low < low.shift(-s))
        is_hi &= (high > high.shift(s)) & (high > high.shift(-s))
    sw_lo = low.where(is_lo).shift(k)
    sw_hi = high.where(is_hi).shift(k)
    return sw_lo, sw_hi


def volume_profile(df: pd.DataFrame, hi: pd.Series, lo: pd.Series, atr: pd.Series, n: int, bin_atr: float, area: float
                   ) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Профиль объёма по ПРЕДЫДУЩИМ n барам (типичная цена × объём, корзины шириной bin_atr·ATR14 от нижнего края канала):
    POC (цена корзины с максимальным объёмом), VAL / VAH — границы области, содержащей долю area объёма (расширение от POC
    к более тяжёлому соседу). Расчёт по барам (≈ 1 с на пару 2h за 6 лет)."""
    tp = ((df["high"] + df["low"] + df["close"]) / 3.0).values.astype(float)
    vv = df["volume"].values.astype(float)
    hiv, lov, av = hi.values.astype(float), lo.values.astype(float), atr.values.astype(float)
    N = len(tp)
    poc = np.full(N, np.nan)
    val = np.full(N, np.nan)
    vah = np.full(N, np.nan)
    for t in range(n, N):
        H, L, a = hiv[t], lov[t], av[t]
        if not (np.isfinite(H) and np.isfinite(L) and np.isfinite(a)) or a <= 0 or H <= L:
            continue
        binw = a * bin_atr
        nb = int((H - L) / binw) + 1
        if nb < 2 or nb > 2000:
            continue
        win_tp = tp[t - n:t]
        win_v = vv[t - n:t]
        okm = np.isfinite(win_tp) & np.isfinite(win_v)
        if not okm.any():
            continue
        idx = np.clip(((win_tp[okm] - L) / binw).astype(int), 0, nb - 1)
        w = np.bincount(idx, weights=win_v[okm], minlength=nb)
        total = w.sum()
        if total <= 0:
            continue
        k = int(np.argmax(w))
        poc[t] = L + (k + 0.5) * binw
        lo_i = hi_i = k
        acc = w[k]
        target = area * total
        while acc < target and (lo_i > 0 or hi_i < nb - 1):
            left = w[lo_i - 1] if lo_i > 0 else -1.0
            right = w[hi_i + 1] if hi_i < nb - 1 else -1.0
            if right > left:
                hi_i += 1
                acc += w[hi_i]
            else:
                lo_i -= 1
                acc += w[lo_i]
        val[t] = L + lo_i * binw
        vah[t] = L + (hi_i + 1) * binw
    return pd.Series(poc, index=df.index), pd.Series(val, index=df.index), pd.Series(vah, index=df.index)


def cusum_events(r: np.ndarray, h: float, drift: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Симметричный CUSUM (Лопес де Прадо): S⁺ = max(0, S⁺ + r − drift), S⁻ = min(0, S⁻ + r + drift); событие вверх при S⁺ ≥ h,
    вниз при S⁻ ≤ −h, после события обе суммы обнуляются. NaN в r — пропуск бара (суммы не меняются).
    Возвращает: событие вверх, событие вниз (bool), S⁺ и S⁻ ПОСЛЕ обработки бара (0 на баре события)."""
    N = len(r)
    up = np.zeros(N, dtype=bool)
    dn = np.zeros(N, dtype=bool)
    sp = np.zeros(N)
    sn = np.zeros(N)
    s_pos = 0.0
    s_neg = 0.0
    for t in range(N):
        x = r[t]
        if x == x:                                       # не NaN
            s_pos = max(0.0, s_pos + x - drift)
            s_neg = min(0.0, s_neg + x + drift)
            if s_pos >= h:
                up[t] = True
                s_pos = 0.0
                s_neg = 0.0
            elif s_neg <= -h:
                dn[t] = True
                s_pos = 0.0
                s_neg = 0.0
        sp[t] = s_pos
        sn[t] = s_neg
    return up, dn, sp, sn


# ----------------------------------------------------------------------------------------------
# Сборка таблицы индикаторов (один вызов на пару × ТФ × параметры ядра)
# ----------------------------------------------------------------------------------------------
def build_indicators(df: pd.DataFrame, tf: str, p: Optional[Dict] = None) -> pd.DataFrame:
    """Таблица индикаторов решётки: базовые из `mr_core` + коридор (канал, касания, протестированность, возраст, ширина, наклон),
    профиль объёма (POC / VAL / VAH), VWAP от начала коридора, средняя по `mean_mode`, волатильность (ранг 365 д, затухание, пик,
    расширение, микро-затухание), дневной тренд пары, CUSUM, свинг-уровни, дневные уровни (аннотация)."""
    p = params(p)
    ind = mc.build_indicators(df, tf)
    if int(p["atr_n"]) != 14:                                          # окна во времени: ATR другого периода во всех потребителях колонки atr14
        ind["atr14"] = mc.atr(df, int(p["atr_n"]))
    close, high, low, vol = df["close"], df["high"], df["low"], df["volume"]
    a = ind["atr14"]
    bpd = mc.bars_per_day(tf)
    n = int(p["n"])
    hi, lo = mc.donchian_prev(df, n)
    ind["g_hi"] = hi
    ind["g_lo"] = lo
    ind["g_mid"] = (hi + lo) / 2.0
    ind["g_w"] = (hi - lo) / a                                         # ширина канала в ATR
    ind["g_age"] = range_age(df, hi, lo)
    # касания краёв и «протестированный» коридор
    tol = float(p["touch_tol"])
    t_lo = (low <= lo + tol * a) & lo.notna()
    t_hi = (high >= hi - tol * a) & hi.notna()
    tb = int(p["tested_bars"])
    ind["g_touch_lo"] = t_lo.astype(bool)
    ind["g_touch_hi"] = t_hi.astype(bool)
    ind["g_tlo_age"] = bars_since(t_lo)
    ind["g_thi_age"] = bars_since(t_hi)
    ind["g_lo_touches"] = t_lo.astype(float).rolling(tb, min_periods=1).sum()
    ind["g_hi_touches"] = t_hi.astype(float).rolling(tb, min_periods=1).sum()
    ind["g_tested"] = ((ind["g_tlo_age"] <= tb) & (ind["g_thi_age"] <= tb)).fillna(False).astype(bool)
    ind["g_slope"] = (ind["g_mid"] - ind["g_mid"].shift(int(p["slope_bars"]))) / a
    tr = mc.true_range(df)
    ind["g_vexp"] = a / mc.wilder(tr, int(p["atr_long"]))
    ind["g_quiet"] = tr.rolling(int(p["quiet_bars"]), min_periods=int(p["quiet_bars"])).mean() / a   # ATR(k) простой / ATR14
    ind["g_vdecay"] = a / a.shift(int(p["vdecay_bars"]))
    ind["g_dev"] = (ind["g_mid"] - close) / a                          # > 0 — цена НИЖЕ середины канала (кандидат в лонг)
    half = (hi - lo) / 2.0
    ind["g_devw"] = (ind["g_mid"] - close) / half.replace(0.0, np.nan)  # то же в долях половины ширины канала (−1..1)
    ind["g_pos"] = (close - lo) / (hi - lo).replace(0.0, np.nan)        # положение в канале: 0 — низ, 1 — верх
    ind["g_w_rank"] = mc.rolling_rank(ind["g_w"], int(p["rank_days"]) * bpd)
    ind["vol_rank_365"] = mc.vol_rank_365(df, ind, tf)
    pk = int(p["vpeak"]) if int(p["vpeak"]) > 0 else 10
    ind["g_vpeak_rank"] = ind["vol_rank_365"].rolling(pk * bpd, min_periods=1).max()
    ind["g_vpeak_atr"] = a.rolling(pk * bpd, min_periods=1).max()
    # профиль объёма по предыдущим vp_n барам (0 = n); границы корзин — канал того же окна
    vp_n = int(p["vp_n"]) if int(p["vp_n"]) > 0 else n
    if vp_n == n:
        ind["g_poc"], ind["g_val"], ind["g_vah"] = volume_profile(df, hi, lo, a, n, float(p["vp_bin"]), float(p["vp_area"]))
    else:
        hi_v, lo_v = mc.donchian_prev(df, vp_n)
        ind["g_poc"], ind["g_val"], ind["g_vah"] = volume_profile(df, hi_v, lo_v, a, vp_n, float(p["vp_bin"]), float(p["vp_area"]))
    # ленты других ширин / периодов и канал Кельтнера (v4)
    bb_n, bb_k = int(p["bb_n"]), float(p["bb_k"])
    if bb_n == 20 and bb_k == 2.0:
        ind["g_bb_up"], ind["g_bb_lo"], ind["g_bb_mid"] = ind["bb_up20"], ind["bb_lo20"], ind["sma20"]
    else:
        ind["g_bb_mid"], ind["g_bb_up"], ind["g_bb_lo"], _ = mc.bbands(close, bb_n, bb_k)
    ind["kc_up"] = ind["ema20"] + float(p["kc_m"]) * a
    ind["kc_lo"] = ind["ema20"] - float(p["kc_m"]) * a
    # импульс и передышка
    ind["g_imp"] = (close - close.shift(int(p["imp_bars"]))).abs() / a
    ind["g_imp_recent"] = ind["g_imp"].rolling(int(p["imp_days"]) * bpd, min_periods=1).max()
    pb = int(p["pause_bars"])
    ind["g_rng_pause"] = (high.rolling(pb, min_periods=pb).max() - low.rolling(pb, min_periods=pb).min()) / a
    nb = int(p["nr_bars"])
    ind["g_rng_nr"] = (high.rolling(nb, min_periods=nb).max() - low.rolling(nb, min_periods=nb).min()) / a
    # VWAP от начала коридора (бар после последнего пробоя): кумулятивно внутри группы между пробоями
    valid = hi.notna() & lo.notna()
    brk = ((high > hi) | (low < lo)) | ~valid
    grp = brk.cumsum()
    tpv = ((high + low + close) / 3.0) * vol
    ind["g_vwap"] = tpv.groupby(grp).cumsum() / vol.groupby(grp).cumsum().replace(0.0, np.nan)
    # Дончианы других периодов (середины и отклонения) — триггеры dev24 / dev48 / dev200, средние mid24 / mid48 / mid200
    for k in (24, 48, 200):
        dh_k, dl_k = mc.donchian_prev(df, k)
        ind[f"g_mid{k}"] = (dh_k + dl_k) / 2.0
        ind[f"g_dev{k}"] = (ind[f"g_mid{k}"] - close) / a
        if k == 24:                                                    # пробой 24-барного канала — детектор старта тренда
            ind["on_up_brk24"] = (close > dh_k).fillna(False).astype(bool)
            ind["on_dn_brk24"] = (close < dl_k).fillna(False).astype(bool)
    # --- режим неопределённости: индикаторы ---
    tr_sum14 = tr.rolling(14, min_periods=14).sum()
    rng14 = high.rolling(14, min_periods=14).max() - low.rolling(14, min_periods=14).min()
    ind["chop14"] = 100.0 * np.log10(tr_sum14 / rng14.replace(0.0, np.nan)) / np.log10(14)
    ind["vhf28"] = (close.rolling(28, min_periods=28).max() - close.rolling(28, min_periods=28).min()) / \
        close.diff().abs().rolling(28, min_periods=28).sum().replace(0.0, np.nan)
    lr = np.log(close / close.shift(1))
    q = 8
    ind["vr8"] = lr.rolling(q).sum().rolling(200, min_periods=100).var() / (q * lr.rolling(200, min_periods=100).var()).replace(0.0, np.nan)
    e8, e21, e55 = mc.ema(close, 8), mc.ema(close, 21), mc.ema(close, 55)
    rib = pd.concat([e8, e21, e55], axis=1)
    ind["ribbon"] = (rib.max(axis=1) - rib.min(axis=1)) / a
    ind["rib_dir"] = np.sign(e8 - e55)
    inside = ((high < high.shift(1)) & (low > low.shift(1))).astype(float)
    ind["inside24"] = inside.rolling(24, min_periods=24).mean()
    ind["in_va"] = ((close >= ind["g_val"]) & (close <= ind["g_vah"])).fillna(False).astype(bool)
    # VWAP-баланс (фабрика f1 блок В, 12.10): VWAP предыдущих vp_n баров и расстояние закрытия до него в ATR (токен режима vwapb)
    vwap_r = tpv.rolling(vp_n, min_periods=vp_n).sum().shift(1) / vol.rolling(vp_n, min_periods=vp_n).sum().shift(1).replace(0.0, np.nan)
    ind["g_vwap_r"] = vwap_r
    ind["g_vwap_dist"] = (close - vwap_r) / a
    ind["atr_pct"] = 100.0 * a / close
    ind["vol_ratio20"] = vol / vol.rolling(20, min_periods=20).mean().replace(0.0, np.nan)
    # разворотные паттерны по сторонам (any = pin ∪ ppr ∪ ob) — подтверждение входа и докупок на уровнях
    ind["pat_any_l"] = (ind["ppr_l"] | ind["pin_l"] | ind["ob_l"]).astype(bool)
    ind["pat_any_s"] = (ind["ppr_s"] | ind["pin_s"] | ind["ob_s"]).astype(bool)
    # --- триггеры короткого возврата ---
    ind["rsi2"] = mc.rsi(close, 2)
    ind["rsi7"] = mc.rsi(close, 7)
    ind["pctb"] = (close - ind["bb_lo20"]) / (ind["bb_up20"] - ind["bb_lo20"]).replace(0.0, np.nan)
    std20 = close.rolling(20, min_periods=20).std(ddof=0)
    ind["zs20"] = (close - ind["sma20"]) / std20.replace(0.0, np.nan)
    ind["ibs"] = (close - low) / (high - low).replace(0.0, np.nan)
    dn = (close < close.shift(1)).astype(int)
    up_ = (close > close.shift(1)).astype(int)
    ind["ndown"] = dn.groupby((dn == 0).cumsum()).cumsum()
    ind["nup"] = up_.groupby((up_ == 0).cumsum()).cumsum()
    # --- старт тренда (детекторы, причинные, по закрытому бару) ---
    adx_rise = (ind["adx14"] >= float(p["adx_on"])) & (ind["adx14"] > ind["adx14"].shift(3))
    ind["on_up_adx"] = (adx_rise & (ind["dip14"] > ind["dim14"])).fillna(False).astype(bool)
    ind["on_dn_adx"] = (adx_rise & (ind["dim14"] > ind["dip14"])).fillna(False).astype(bool)
    rib_open = ind["ribbon"] >= float(p["rib_on"])
    ind["on_up_ribbon"] = (rib_open & (ind["rib_dir"] > 0)).fillna(False).astype(bool)
    ind["on_dn_ribbon"] = (rib_open & (ind["rib_dir"] < 0)).fillna(False).astype(bool)
    above = close > ind["bb_up20"]
    below = close < ind["bb_lo20"]
    ind["on_up_bbwalk"] = (above & above.shift(1)).fillna(False).astype(bool)
    ind["on_dn_bbwalk"] = (below & below.shift(1)).fillna(False).astype(bool)
    va_up = close > ind["g_vah"]
    va_dn = close < ind["g_val"]
    ind["on_up_va"] = (va_up & va_up.shift(1)).fillna(False).astype(bool)
    ind["on_dn_va"] = (va_dn & va_dn.shift(1)).fillna(False).astype(bool)
    big = tr >= float(p["bigbar_k"]) * a
    pos_in_bar = (close - low) / (high - low).replace(0.0, np.nan)
    ind["on_up_bigbar"] = (big & (pos_in_bar >= 0.8)).fillna(False).astype(bool)
    ind["on_dn_bigbar"] = (big & (pos_in_bar <= 0.2)).fillna(False).astype(bool)
    # средняя (цель выхода)
    mode = str(p["mean_mode"])
    if mode == "mid":
        ind["g_mean"] = ind["g_mid"]
    elif mode == "poc":
        ind["g_mean"] = ind["g_poc"]
    elif mode == "ema20":
        ind["g_mean"] = ind["ema20"]
    elif mode == "vwap":
        ind["g_mean"] = ind["g_vwap"]
    elif mode in ("mid24", "mid48", "mid200"):
        ind["g_mean"] = ind[f"g_{mode}"]
    elif mode == "sma20":
        ind["g_mean"] = ind["sma20"]
    elif mode == "bbmid":                                              # середина ленты bb_n (= SMA(bb_n))
        ind["g_mean"] = ind["g_bb_mid"]
    elif mode == "sman":                                               # SMA(mean_n) закрытий (окна во времени, Grid_TF_Compare)
        ind["g_mean"] = ind["sma20"] if int(p["mean_n"]) == 20 else mc.sma(close, int(p["mean_n"]))
    else:
        raise ValueError(f"mean_mode {mode}")
    ind["g_devm"] = (ind["g_mean"] - close) / a                        # отклонение от выбранной средней в ATR
    # дневной тренд пары (закрытые дни, shift(1))
    dates = _dates(df)
    frame = df[["open", "high", "low", "close"]].copy()
    frame.index = dates
    htf = mc.daily_trend(frame, tf)
    for c in ("htf_state", "htf_slope", "htf_dist", "htf_er"):
        ind[c] = htf[c].values
    # CUSUM на лог-доходностях в единицах ATR % (ATR закрытого бара — без заглядывания)
    r = (np.log(close / close.shift(1)) / (a / close)).values.astype(float)
    up, dn, sp, sn = cusum_events(r, float(p["cs_h"]), float(p["cs_drift"]))
    ind["cs_up"] = up
    ind["cs_dn"] = dn
    ind["cs_up_age"] = bars_since(pd.Series(up, index=df.index))
    ind["cs_dn_age"] = bars_since(pd.Series(dn, index=df.index))
    ind["cs_spos"] = sp
    ind["cs_sneg"] = sn
    ind["on_up_cs"] = ind["cs_up"]
    ind["on_dn_cs"] = ind["cs_dn"]
    ind["on_up_any"] = ind[[f"on_up_{t}" for t in ONSETS]].any(axis=1)
    ind["on_dn_any"] = ind[[f"on_dn_{t}" for t in ONSETS]].any(axis=1)
    # свинг-уровни (подтверждение через 2 бара)
    ind["g_swl_px"], ind["g_swh_px"] = swing_levels(df, 2)
    # дневные уровни (аннотация): расстояние закрытия до ближайшего из вчерашних high / low / close в ATR
    daily = frame.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).shift(1)
    dl = daily.reindex(dates, method="ffill")
    dist = pd.concat([(close.values - dl[c].values) for c in ("high", "low", "close")], axis=1) if False else None  # noqa: F841 — см. ниже
    lv = np.stack([dl["high"].values, dl["low"].values, dl["close"].values], axis=1)
    dd = np.abs(close.values[:, None] - lv) / a.values[:, None]
    ind["g_dlev_dist"] = np.nanmin(dd, axis=1)
    return ind


# ----------------------------------------------------------------------------------------------
# Состояние, триггеры, средняя
# ----------------------------------------------------------------------------------------------
def state_mask(ind: pd.DataFrame, p: Optional[Dict] = None) -> pd.Series:
    """Маска «коридор сформирован и рынок в нужном состоянии». Каждый фильтр включается своим порогом (0 / off = выключен),
    базовые условия всегда: есть канал и средняя, ATR > 0, возраст коридора ≥ age_min."""
    p = params(p)
    m = ind["g_hi"].notna() & ind["g_lo"].notna() & ind["g_mean"].notna() & ind["atr14"].notna() & (ind["atr14"] > 0)
    tokens = [t for t in str(p["regime"]).split("+") if t]
    for t in tokens:
        if t not in REGIMES:
            raise ValueError(f"regime {t}")
    if "donch" in tokens:                                     # коридор Дончиана: возраст, протестированность, ширина (v1–v2)
        m &= ind["g_age"] >= float(p["age_min"])
        if str(p["box"]) == "tested":
            m &= ind["g_tested"]
        elif str(p["box"]) != "donch":
            raise ValueError(f"box {p['box']}")
        if float(p["w_min"]) > 0:
            m &= ind["g_w"] >= float(p["w_min"])
        if float(p["w_max"]) > 0:
            m &= ind["g_w"] <= float(p["w_max"])
        if float(p["w_rank_max"]) > 0:
            m &= ind["g_w_rank"] <= float(p["w_rank_max"])
    # режимы неопределённости (v3)
    if "adx" in tokens:
        m &= ind["adx14"] < float(p["regime_adx"])
    if "chop" in tokens:
        m &= ind["chop14"] >= float(p["chop_min"])
    if "vhf" in tokens:
        m &= ind["vhf28"] <= float(p["vhf_max"])
    if "vr" in tokens:
        m &= ind["vr8"] <= float(p["vr_max"])
    if "ribbon" in tokens:
        m &= ind["ribbon"] <= float(p["rib_max"])
    if "er" in tokens:
        m &= ind["er_rank"] <= (float(p["er_max"]) if float(p["er_max"]) > 0 else 0.5)
    if "inside" in tokens:
        m &= ind["inside24"] >= float(p["inside_min"])
    if "va" in tokens:
        m &= ind["in_va"]
    if "vwapb" in tokens:                                     # VWAP-баланс: |close − VWAP(vp_n)| ≤ vwap_k·ATR
        m &= ind["g_vwap_dist"].abs() <= float(p["vwap_k"])
    # флэт / передышка (v4)
    if "pause" in tokens:                                     # был импульс, сейчас узкий диапазон, волатильность ещё высокая
        m &= (ind["g_imp_recent"] >= float(p["imp_k"])) & (ind["g_rng_pause"] <= float(p["pause_w"])) & (ind["vol_rank_365"] >= float(p["pause_vol"]))
    if "nr" in tokens:
        m &= ind["g_rng_nr"] <= float(p["nr_w"])
    if "erlo" in tokens:
        m &= ind["er_rank"] <= float(p["erlo_max"])
    if "volhi" in tokens:
        m &= ind["vol_rank_365"] >= float(p["volhi_min"])
    if float(p["atr_pct_min"]) > 0:                           # издержки: ход 1 ATR должен покрывать комиссию многократно
        m &= ind["atr_pct"] >= float(p["atr_pct_min"])
    # волатильность
    if float(p["vol_min"]) > 0:
        m &= ind["vol_rank_365"] >= float(p["vol_min"])
    if float(p["vol_max"]) > 0:
        m &= ind["vol_rank_365"] <= float(p["vol_max"])
    if float(p["vdecay"]) > 0:
        m &= ind["g_vdecay"] <= float(p["vdecay"])
    if int(p["vpeak"]) > 0:
        m &= (ind["g_vpeak_rank"] >= float(p["vpeak_rank"])) & (ind["atr14"] <= (1.0 - float(p["vpeak_drop"])) * ind["g_vpeak_atr"])
    if float(p["vexp_max"]) > 0:
        m &= ind["g_vexp"] <= float(p["vexp_max"])
    if float(p["bbw_max"]) > 0:
        m &= ind["bbw_rank"] <= float(p["bbw_max"])
    if float(p["bbw_min"]) > 0:
        m &= ind["bbw_rank"] >= float(p["bbw_min"])
    if float(p["quiet"]) > 0:
        m &= ind["g_quiet"] <= float(p["quiet"])
    # тренд
    if float(p["adx_max"]) > 0:
        m &= ind["adx14"] < float(p["adx_max"])
    if float(p["er_max"]) > 0:
        m &= ind["er_rank"] <= float(p["er_max"])
    if float(p["slope_max"]) > 0:
        m &= ind["g_slope"].abs() <= float(p["slope_max"])
    # CUSUM: структура спокойна
    if int(p["cs_veto"]) > 0:
        k = float(p["cs_veto"])
        m &= ~((ind["cs_up_age"] <= k) | (ind["cs_dn_age"] <= k)).fillna(False)
    return m.fillna(False).astype(bool)


def pattern_columns(kind: str) -> Tuple[str, str]:
    """Колонки паттерна (лонг, шорт) по имени: pin | ppr | ob | any | candle (= any)."""
    if kind in ("any", "candle"):
        return "pat_any_l", "pat_any_s"
    if kind in ("pin", "ppr", "ob"):
        return f"{kind}_l", f"{kind}_s"
    raise ValueError(f"паттерн {kind}")


def deviation(ind: pd.DataFrame, p: Optional[Dict] = None) -> pd.Series:
    """Отклонение цены от средней в выбранных единицах (> 0 — цена ниже средней)."""
    p = params(p)
    if p["unit"] in ("atr", "pct"):                       # pct — единица шага решётки (1 % цены), отклонение входа остаётся в ATR
        return ind["g_devm"] if str(p["mean_mode"]) != "mid" else ind["g_dev"]
    return ind["g_devw"]


def entry_masks(df: pd.DataFrame, ind: pd.DataFrame, p: Optional[Dict] = None) -> Tuple[pd.Series, pd.Series]:
    """Маски первого входа (лонг, шорт) на закрытом баре t по триггеру `trigger` — вход по open бара t+1 (это делает потребитель).
    Общее для всех триггеров: закрытие внутри канала и на «своей» стороне средней (лонг — ниже, шорт — выше); фильтр состояния
    применяет потребитель (`state_mask`). Дневной тренд (`htf`, `htf_dist`) — здесь, так как зависит от стороны."""
    p = params(p)
    close, low, high = df["close"], df["low"], df["high"]
    a = ind["atr14"]
    mean, hi, lo = ind["g_mean"], ind["g_hi"], ind["g_lo"]
    dev = deviation(ind, p)
    d0, d_max = float(p["d0"]), float(p["d_max"])
    trig = str(p["trigger"])
    if trig == "dev":
        long_m = dev >= d0
        short_m = -dev >= d0
    elif trig == "dev_x":
        long_m = (dev >= d0) & (dev.shift(1) < d0)
        short_m = (-dev >= d0) & (-dev.shift(1) < d0)
    elif trig == "edge":
        tol, reb = float(p["edge_tol"]), float(p["edge_reb"])
        long_m = (low <= lo + tol * a) & (close > lo + reb * a)
        short_m = (high >= hi - tol * a) & (close < hi - reb * a)
    elif trig == "candle":
        c = str(p["candle"])
        cl = (ind["ppr_l"] | ind["pin_l"] | ind["ob_l"]) if c == "any" else ind[f"{c}_l"]
        cs = (ind["ppr_s"] | ind["pin_s"] | ind["ob_s"]) if c == "any" else ind[f"{c}_s"]
        long_m = (dev >= d0) & cl
        short_m = (-dev >= d0) & cs
    elif trig == "rsi":
        r = ind["rsi14"]
        lo_lvl, hi_lvl = float(p["rsi_lo"]), float(p["rsi_hi"])
        long_m = (r.shift(1) < lo_lvl) & (r >= lo_lvl)
        short_m = (r.shift(1) > hi_lvl) & (r <= hi_lvl)
    elif trig == "bb":                                    # возврат внутрь ленты (bb_n, bb_k; по умолчанию 20 / 2σ — бит-в-бит)
        long_m = (close.shift(1) < ind["g_bb_lo"].shift(1)) & (close > ind["g_bb_lo"])
        short_m = (close.shift(1) > ind["g_bb_up"].shift(1)) & (close < ind["g_bb_up"])
    elif trig == "kc":                                    # возврат внутрь канала Кельтнера EMA20 ± kc_m·ATR
        long_m = (close.shift(1) < ind["kc_lo"].shift(1)) & (close > ind["kc_lo"])
        short_m = (close.shift(1) > ind["kc_up"].shift(1)) & (close < ind["kc_up"])
    elif trig == "cusum":
        # капитуляция (событие вниз на предыдущем или позапрошлом баре) и стабилизация (закрытие выше предыдущего)
        long_m = (ind["cs_dn_age"].between(1, 2)) & (close > close.shift(1))
        short_m = (ind["cs_up_age"].between(1, 2)) & (close < close.shift(1))
    elif trig in ("dev24", "dev48", "dev200"):            # отклонение от середины Дончиана другого периода (в ATR)
        dk = ind[f"g_{trig}"]
        long_m = dk >= d0
        short_m = -dk >= d0
    elif trig == "rsi2":
        r2 = ind["rsi2"]
        long_m = r2 <= float(p["rsi2_lo"])
        short_m = r2 >= float(p["rsi2_hi"])
    elif trig == "rsi7":
        r7 = ind["rsi7"]
        long_m = r7 <= float(p["rsi7_lo"])
        short_m = r7 >= float(p["rsi7_hi"])
    elif trig == "pctb":                                  # закрытие за лентой Боллинджера (%B < 0 / > 1)
        long_m = ind["pctb"] < 0.0
        short_m = ind["pctb"] > 1.0
    elif trig == "zs":                                    # z-score к SMA20
        long_m = ind["zs20"] <= -float(p["zs_k"])
        short_m = ind["zs20"] >= float(p["zs_k"])
    elif trig == "ibs":                                   # закрытие у минимума бара после снижения
        long_m = (ind["ibs"] <= float(p["ibs_k"])) & (close < close.shift(1))
        short_m = (ind["ibs"] >= 1.0 - float(p["ibs_k"])) & (close > close.shift(1))
    elif trig == "ndown":                                 # серия закрытий в одну сторону
        long_m = ind["ndown"] >= int(p["ndown_k"])
        short_m = ind["nup"] >= int(p["ndown_k"])
    elif trig == "va_edge":                               # край области стоимости (баланс по объёму): ниже VAL / выше VAH
        long_m = close <= ind["g_val"]
        short_m = close >= ind["g_vah"]
    else:
        raise ValueError(f"trigger {trig}")
    if d_max > 0 and trig in ("dev", "dev_x", "candle", "dev24", "dev48", "dev200"):
        long_m &= dev <= d_max
        short_m &= -dev <= d_max
    if trig != "dev" and trig != "dev_x":                 # у остальных триггеров — на своей стороне средней (dev уже это требует)
        long_m &= close < mean
        short_m &= close > mean
    long_m &= close > lo
    short_m &= close < hi
    # подтверждение разворота свечным паттерном (+ объём): на том же баре (confirm_win 0) либо в окне после сетапа —
    # сетап был на одном из последних k баров, паттерн закрылся на текущем, цена всё ещё на своей стороне средней и внутри канала
    conf = str(p["confirm"])
    if conf != "off":
        col_l, col_s = pattern_columns(conf)
        w = int(p["confirm_win"])
        if w > 0:
            recent_l = long_m.astype(float).rolling(w + 1, min_periods=1).max() > 0.5
            recent_s = short_m.astype(float).rolling(w + 1, min_periods=1).max() > 0.5
            long_m = recent_l & (close < mean) & (close > lo)
            short_m = recent_s & (close > mean) & (close < hi)
        long_m &= ind[col_l].astype(bool)
        short_m &= ind[col_s].astype(bool)
    if float(p["confirm_vol"]) > 0:
        vr = ind["vol_ratio20"] >= float(p["confirm_vol"])
        long_m &= vr
        short_m &= vr
    # дневной тренд пары
    if str(p["htf"]) == "with":
        long_m &= ind["htf_state"] == 1.0
        short_m &= ind["htf_state"] == -1.0
    elif str(p["htf"]) == "against":
        long_m &= ind["htf_state"] == -1.0
        short_m &= ind["htf_state"] == 1.0
    elif str(p["htf"]) != "off":
        raise ValueError(f"htf {p['htf']}")
    if float(p["htf_dist"]) > 0:
        k = float(p["htf_dist"])
        long_m &= ind["htf_dist"] <= -k
        short_m &= ind["htf_dist"] >= k
    return long_m.fillna(False).astype(bool), short_m.fillna(False).astype(bool)


def add_levels_swing(ind: pd.DataFrame, i_sig: int, n: int, p0: float, side: int, min_gap: float, max_levels: int) -> List[float]:
    """Уровни докупок по свинг-минимумам (лонг; для шорта — свинг-максимумы), подтверждённым к сигнальному бару i_sig в последних n барах,
    по «неправильную» сторону от первого входа p0 (ниже для лонга) и не ближе min_gap к входу / друг к другу; от ближнего к дальнему."""
    col = "g_swl_px" if side == 1 else "g_swh_px"
    px = ind[col].values[max(0, i_sig - n + 1): i_sig + 1]
    px = px[np.isfinite(px)]
    cand = sorted(set(float(x) for x in px if (p0 - x) * side >= min_gap), key=lambda x: -x * side)
    out: List[float] = []
    for x in cand:
        if not out or (out[-1] - x) * side >= min_gap:
            out.append(x)
        if len(out) >= max_levels:
            break
    return out


def hvn_levels(df: pd.DataFrame, i_sig: int, n: int, lo_v: float, atr_v: float, bin_atr: float, p0: float, side: int, min_gap: float,
               max_levels: int, share: float = 0.5) -> List[float]:
    """Узлы высокого объёма (локальные максимумы профиля предыдущих n баров с объёмом ≥ share·POC) по «неправильную» сторону от p0."""
    t0 = max(0, i_sig + 1 - n)
    sub = df.iloc[t0: i_sig + 1]
    tp = ((sub["high"] + sub["low"] + sub["close"]) / 3.0).values.astype(float)
    vv = sub["volume"].values.astype(float)
    binw = atr_v * bin_atr
    if not np.isfinite(binw) or binw <= 0:
        return []
    okm = np.isfinite(tp) & np.isfinite(vv)
    if not okm.any():
        return []
    idx = ((tp[okm] - lo_v) / binw).astype(int)
    nb = int(idx.max()) + 1 if len(idx) else 0
    if nb < 3:
        return []
    idx = np.clip(idx, 0, nb - 1)
    w = np.bincount(idx, weights=vv[okm], minlength=nb)
    peak = w.max()
    levels = []
    for k in range(nb):
        left = w[k - 1] if k > 0 else -1.0
        right = w[k + 1] if k < nb - 1 else -1.0
        if w[k] >= share * peak and w[k] >= left and w[k] >= right:
            levels.append(lo_v + (k + 0.5) * binw)
    cand = sorted([x for x in levels if (p0 - x) * side >= min_gap], key=lambda x: -x * side)
    out: List[float] = []
    for x in cand:
        if not out or (out[-1] - x) * side >= min_gap:
            out.append(x)
        if len(out) >= max_levels:
            break
    return out


def compute(df: pd.DataFrame, tf: str = "2h", p: Optional[Dict] = None) -> pd.Series:
    """Совместимость с лабораториями (`mask: grid_range`): маска состояния «сформированный коридор» на параметрах по умолчанию."""
    if df.empty:
        return pd.Series(False, index=df.index)
    return state_mask(build_indicators(df, tf, p), p)
