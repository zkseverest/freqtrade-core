"""Группа interactions: ПРЕДЗАРЕГИСТРИРОВАННЫЕ взаимодействия «энергия × структура».

Мотив (анализ трейдов 2026-07-14, дерево решений на 599 сделках Ишимоку):
эффект ATR УСЛОВЕН на choppiness — высокая вола платит в чистом тренде (WR 65%) и убивает
в пиле; в пиле платит сильный ADX (WR 72%). Маргинальный IC-отбор таких признаков не видит
(знак зависит от контекста → IC размывается к нулю) — взаимодействия нужно подавать явно.

Все компоненты — перцентильные ранги (rolling 200) → продукты шкало-стабильны между режимами.
Бинарные карманы порогов дерева (56 / 1.26% / 21) — предзарегистрированы, НЕ подгонялись
в этом модуле (источник: дерево на 2024-2026, риск in-sample признан в журнале).
"""
import numpy as np
import pandas as pd

GROUP = "interactions"

_WIN = 200  # окно перцентильного ранга


def _rank(s: pd.Series) -> pd.Series:
    return s.rolling(_WIN, min_periods=30).rank(pct=True)


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if df.empty:
        return out

    h, l, c = df["high"], df["low"], df["close"]

    # ── базовые компоненты ──
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    # ⚠️ ПРАВКА ЛИНИИ SOL (2026-07-22, ошибка #30): было tr.rolling(14).mean() (SMA), а в
    # лаборатории (analytics/feature_lab/features/interactions.py) — ta.atr, сглаживание
    # Уайлдера. Из-за этого 5 интеракций ОТБИРАЛИСЬ по одной формуле, а в прогоне считались
    # по другой: corr(лаб, прод) = 0.948–0.995 вместо 1.0 (аудит sol_lab_prod_audit.py).
    # Уайлдер — стандартное определение ATR и то, на чём получено IC-доказательство,
    # поэтому линия SOL выравнивается НА ЛАБОРАТОРИЮ.
    # Общий user-data-ai/strategies/fl_interactions.py НЕ трогаем: он обслуживает ветку R3
    # и задеплоенный bot23 — правка там сменила бы поведение живого бота.
    atr14 = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    atr_pct = (atr14 / c) * 100.0  # ATR в % от цены

    # ADX(14) по Уайлдеру (упрощённо через EMA-сглаживание)
    up = h.diff()
    dn = -l.diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    atr_w = tr.ewm(alpha=1 / 14, adjust=False).mean().replace(0, np.nan)
    pdi = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr_w
    mdi = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / atr_w
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / 14, adjust=False).mean()

    # choppiness(14)
    hh = h.rolling(14).max()
    ll = l.rolling(14).min()
    chop = 100 * np.log10(tr.rolling(1).sum().rolling(14).sum() / (hh - ll)) / np.log10(14)

    e50 = c.ewm(span=50, adjust=False).mean()
    e50_slope_abs = ((e50 - e50.shift(10)) / atr14).abs()

    atr_r = _rank(atr_pct)
    chop_r = _rank(chop)
    adx_n = (adx / 50.0).clip(0, 2)
    slope_r = _rank(e50_slope_abs)

    # ── непрерывные взаимодействия (ранговые продукты) ──
    out["i_energy_trend"] = atr_r * (1.0 - chop_r)   # карман 1: высокая вола × чистый тренд
    out["i_chop_adx"] = chop_r * adx_n               # карман 2: пила × сильный ADX
    out["i_atr_adx"] = atr_r * adx_n                 # энергия × направленность
    out["i_atr_chop"] = atr_r * chop_r               # анти-карман: вола в пиле (ожид. минус)
    out["i_adx_slope"] = adx_n * slope_r             # сила тренда × скорость тренда
    out["i_energy_dead"] = (1.0 - atr_r) * (1.0 - chop_r)  # тихий тренд (болото?)

    # ── бинарные карманы (пороги дерева, предзарегистрированы) ──
    out["i_pocket_trend_vol"] = ((chop <= 56.0) & (atr_pct > 1.26)).astype("float32")
    out["i_pocket_chop_adx"] = ((chop > 56.0) & (adx > 21.0)).astype("float32")
    out["i_dead_zone"] = ((chop <= 56.0) & (atr_pct <= 1.26)).astype("float32")

    # ── i2_*: волна 2 (скрин P3-B, Interactions_Research §6, 2026-07-17) ──
    # 6 кандидатов критерия B с подтверждённым знаком на контроле-2026.
    # Компоненты — из родных fl-модулей (те же формулы, что в скрине p3_screen.py).
    out = pd.concat([out, _build_i2(df)], axis=1)

    # ── i_sol_*: находки анализа сделок SOL (S-1, 2026-07-21) ──
    out = pd.concat([out, _build_sol(df, chop, chop_r, atr14)], axis=1)

    # ── i_zec_*: находки анализа сделок ZEC (Z-3, 2026-08-03) ──
    out = pd.concat([out, _build_zec(df)], axis=1)

    return out.replace([np.inf, -np.inf], np.nan)


def _dow(df: pd.DataFrame) -> pd.Series:
    """День недели (0=Пн … 6=Вс) из колонки date (прод) или DatetimeIndex (лаборатория)."""
    if "date" in df.columns:
        return pd.Series(pd.to_datetime(df["date"]).dt.dayofweek.to_numpy(), index=df.index)
    return pd.Series(pd.DatetimeIndex(df.index).dayofweek, index=df.index)


def _build_sol(df: pd.DataFrame, chop: pd.Series, chop_r: pd.Series,
               atr14: pd.Series) -> pd.DataFrame:
    """Интеракции из анализа истории сделок SOL (1536 трейдов базовой стратегии, 3 периода).

    Источник (журнал IchimokuFreqAI_1h_SOL.md, S-1 2026-07-21): дерево решений (max_depth=3,
    обучено на 2024+2025, H1-2026 — контроль) дало 5 листьев, ВСЕ сохранили знак на контроле.
    Ведущая ось — choppiness; неочевидное пересечение — chop × день недели:
      • лист 1  chop ≤ 35.74                 → WR 51.3%, E +1.570 (dev) / +0.889 (контроль)
      • лист 5  chop > 35.74 & dow ≤ 2.5     → WR 28.4%, E −1.866 (dev) / −1.358 (контроль)
      • лист 7  chop 35.74–51.47 & dow > 2.5 → WR 45.1%, E +0.559 (dev) / +1.081 (контроль)
    Пороги дерева ПРЕДЗАРЕГИСТРИРОВАНЫ (проверяются прогоном, повторно не подгоняются).

    ⚠️ Формулы синхронизированы 1:1 с analytics/feature_lab/features/interactions.py.
    """
    out = pd.DataFrame(index=df.index)
    dow = _dow(df)
    early_week = (dow <= 2).astype(float)           # Пн–Ср
    dow_early_c = (1.0 - dow / 6.0).clip(0.0, 1.0)  # непрерывно: Пн=1.0 … Вс=0.0

    # ⚠️ ATR считаем ЗДЕСЬ явной формулой, НЕ берём из вызывающего кода: в этом модуле
    # atr14 = tr.rolling(14).mean() (SMA), а в lab-модуле atr14 = ta.atr (Уайлдер) —
    # пред-существующее расхождение (ошибка #30). Локальный расчёт гарантирует, что i_sol_*
    # воспроизводятся лабораторией и продом бит-в-бит.
    h, l, c = df["high"], df["low"], df["close"]
    tr_ = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr_loc = tr_.rolling(14).mean()

    e20 = c.ewm(span=20, adjust=False).mean()
    slope_abs_r = _rank(((e20 - e20.shift(3)) / (atr_loc + 1e-9)).abs())

    out["i_sol_chop_dow"] = chop_r * early_week
    out["i_sol_chop_dow_c"] = chop_r * dow_early_c
    out["i_sol_cleantrend"] = (1.0 - chop_r) * slope_abs_r
    return out


def _build_i2(df: pd.DataFrame) -> pd.DataFrame:
    """Волна 2 интеракций (P3-B): CVD/OBV × нервозность/режим, Δ-нервозность, фаза месяца.

    IC (2024/2025/2026H1, маска Ишимоку, мета-таргет base):
      i2_kurtcalm_cvd   −0.069/−0.107/−0.079  CVD-давление при спокойных хвостах
      i2_dom_atrratio   +0.052/+0.066/+0.057  фаза месяца × сжатие (corr_base 0.049)
      i2_atrratio_dvov  +0.043/+0.060/+0.074  расширение × разгон нервозности (8/8 кв.)
      i2_cvd_dulcer     −0.054/−0.062/−0.127  CVD-рост при растущем стрессе
      i2_obv_ichiunc    −0.074/−0.067/−0.043  OBV-аномалия при неопределённом Ишимоку
      i2_trend_disthigh +0.040/+0.070/+0.088  чистый тренд × глубина от хая
    """
    import fl_volatility
    import fl_strategy_metrics
    import fl_regime
    import fl_microstructure
    import fl_volume
    import fl_swing_position
    import fl_ichimoku_ext
    import fl_trend

    vol = fl_volatility.build(df)
    sm = fl_strategy_metrics.build(df)
    reg = fl_regime.build(df)
    micro = fl_microstructure.build(df)
    volm = fl_volume.build(df)
    swing = fl_swing_position.build(df)
    ichx = fl_ichimoku_ext.build(df)
    trd = fl_trend.build(df)

    r_atrratio = _rank(vol["atr_ratio_100"])
    r_adx28 = _rank(trd["adx_28"])
    r_kurt = _rank(reg["ret_kurt_50"])
    r_chop28 = _rank(reg["choppiness_28"])
    r_cvd = _rank(micro["cvd_change_50"])
    r_obv = _rank(volm["obv_zscore_100"])
    r_disthigh = _rank(swing["dist_to_high_48"])
    r_ichiunc = _rank(ichx["ichi_uncertainty_18"])
    r_vov = _rank(sm["vov_168"])
    r_ulcer = _rank(sm["ulcer_168"])
    # Δ-нервозность: ранг изменения ранга за 24ч (как в скрине)
    d24_vov = _rank(r_vov - r_vov.shift(24))
    d24_ulcer = _rank(r_ulcer - r_ulcer.shift(24))
    # фаза месяца (не ранг — циклическая величина)
    if "date" in df.columns:
        dom_sin = pd.Series(
            np.sin(2 * np.pi * (pd.to_datetime(df["date"]).dt.day - 1) / 31).to_numpy(),
            index=df.index,
        )
    else:
        dom_sin = pd.Series(np.nan, index=df.index)

    i2 = pd.DataFrame(index=df.index)
    i2["i2_kurtcalm_cvd"] = (1.0 - r_kurt) * r_cvd
    i2["i2_dom_atrratio"] = dom_sin * r_atrratio
    i2["i2_atrratio_dvov"] = r_atrratio * d24_vov
    i2["i2_cvd_dulcer"] = r_cvd * d24_ulcer
    i2["i2_obv_ichiunc"] = r_obv * r_ichiunc
    i2["i2_trend_disthigh"] = (1.0 - r_chop28) * r_disthigh
    # P4b (2026-07-17): сжатие × сила тренда — мотив DT-A-инверсии
    # (скрин: inv_atr_ratio_100*adx_28, IC −0.058/−0.087/−0.028, corr_base 0.473)
    i2["i2_compression_adx"] = (1.0 - r_atrratio) * r_adx28
    # G5b (2026-07-18): «кризисный чемпион» — CVD-давление при ЗАТУХАЮЩЕЙ нервозности.
    # Скрин x|cvd_change_50*inv_d24_vov_168: IC −0.098/−0.044/−0.149 (знак минус →
    # высокое значение = плохой исход), tail-lift G1 +0.09/+0.14/**+0.30** — сильнейший
    # на обвале-2026. Формула 1:1 со скрином; инверсия знака — через context_weight_w<0.
    i2["i2_crisis_cvd"] = r_cvd * (1.0 - d24_vov)
    return i2


def _build_zec(df: pd.DataFrame) -> pd.DataFrame:
    """Интеракции из анализа истории сделок ZEC (Z-3, 1476 трейдов базы, 3 периода).

    Источник (журнал IchimokuFreqAI_1h_ZEC.md, Z-3 2026-08-03). Карман-матрица ATR × ADX —
    единственная структура анализа, сохранившая знак на ВСЕХ трёх периодах:
      • «ATR низк × ADX выс» → E[R] +0.130 / +0.479 / +0.379 (2024 / 2025 / H1-2026)
      • «ATR выс × ADX выс» → E[R] −0.055 / −0.023 / −0.103
    IC к исходу сделки в R (2024 / 2025 / H1-2026-контроль):
      i_zec_calm_trend28 +0.040 / +0.032 / −0.006   (знак 24=25, правило линии выполнено)
      i_zec_calm_chop    +0.044 / +0.055 / −0.005   (знак 24=25)
      i_zec_hot_trend    −0.018 / −0.100 / −0.083   (знак стабилен на 3/3, |IC24| ниже порога)
      i_zec_calm_trend   +0.013 / +0.067 / −0.023
    Кандидаты подаются в общий пул Z-4 и проходят там ту же честную конкуренцию, что
    и остальные признаки (правило §Общие правила п.6) — предварительного мандата у них нет.

    ⚠️ ВСЕ компоненты считаются ЛОКАЛЬНО (Уайлдер), а не берутся из вызывающего кода:
    lab- и prod-модули расходятся в определении atr14/adx (пред-существующая ошибка #30),
    локальный расчёт гарантирует бит-в-бит совпадение лаборатории и прода.
    """
    out = pd.DataFrame(index=df.index)
    h, l, c = df["high"], df["low"], df["close"]

    tr_ = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr_w = tr_.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    atr_pct = 100.0 * atr_w / c

    # ADX по Уайлдеру — локальная реализация (одинакова в lab и prod)
    up, dn = h.diff(), -l.diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)

    def _adx(n: int) -> pd.Series:
        atr_n = tr_.ewm(alpha=1 / n, adjust=False).mean().replace(0, np.nan)
        pdi = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr_n
        mdi = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr_n
        dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
        return dx.ewm(alpha=1 / n, adjust=False).mean()

    hh, ll = h.rolling(14).max(), l.rolling(14).min()
    chop_z = 100 * np.log10(tr_.rolling(14).sum() / (hh - ll).replace(0, np.nan)) / np.log10(14)

    r_atr = _rank(atr_pct)
    r_calm = 1.0 - r_atr                      # сжатие волатильности
    r_adx14, r_adx28 = _rank(_adx(14)), _rank(_adx(28))
    r_chop = _rank(chop_z)

    out["i_zec_calm_trend"] = r_adx14 * r_calm     # направленность в сжатии (ожид. знак +)
    out["i_zec_calm_trend28"] = r_adx28 * r_calm   # то же на медленном ADX
    out["i_zec_hot_trend"] = r_adx14 * r_atr       # направленность в расширении (ожид. знак −)
    out["i_zec_calm_chop"] = r_chop * r_calm       # пила в сжатии
    return out
