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
import pandas_ta as ta  # ta.atr — та же цепочка 1d ATR, что в fl_multi_timeframe (см. _build_clong)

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
    atr14 = tr.rolling(14).mean()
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

    # ── i_clong_*: дерево каскадной long-ветки ETH (Этап 20, шаг 3, 2026-07-22) ──
    out = pd.concat([out, _build_clong(df)], axis=1)

    # ── i_cshort_*: дерево каскадной short-ветки ETH (Этап 21, шаг 4, 2026-07-22) ──
    out = pd.concat([out, _build_cshort(df)], axis=1)

    # ── i_ichi15m_*: интеракции 15m-линии (Эксп.28/3, 2026-07-25) ──
    out = pd.concat([out, _build_ichi15m(df)], axis=1)

    return out.replace([np.inf, -np.inf], np.nan)


def _build_ichi15m(df: pd.DataFrame) -> pd.DataFrame:
    """Интеракции 15m-линии Ишимоку: продукты rank(4h_atr_pct) × rank(контекст).

    Источник: `scripts/ichi_15m_pocket_interactions.py` (парный скрин на метке трипл-барьера
    5R/24ч). Отбор: знак IC совпал на 2024 И 2025, min|IC| ≥ shuffle-пол, IC БЬЁТ обе одиночные,
    и — в отличие от каскадных i2_* — подтверждено на **holdout 2026H1** (знак+пол). 4h-волатильность
    оказалась доминирующей контекст-переменной 15m: одиночный IC ~0.05 → интеракции ~0.10 (IS),
    держатся на OOS (IC26 0.036–0.065). Компоненты — из родных fl-модулей (как в `_build_cshort`);
    эмит-always (NaN на коротком срезе — ошибка #37)."""
    import fl_multi_timeframe
    import fl_strategy_metrics
    import fl_regime
    import fl_levels
    import fl_volatility

    names = ["i_ichi15m_4hatr_invpdl", "i_ichi15m_4hatr_kurt24", "i_ichi15m_4hatr_invchop",
             "i_ichi15m_4hatr_kurt50", "i_ichi15m_4hatr_exp", "i_ichi15m_inv1dvs1h_inv4hatr"]
    out = pd.DataFrame(index=df.index)
    try:
        mtf = fl_multi_timeframe.build(df)
        met = fl_strategy_metrics.build(df)
        reg = fl_regime.build(df)
        lev = fl_levels.build(df)
        vol = fl_volatility.build(df)
        need = {"4h_atr_pct": mtf, "1d_vs_1h_atr_ratio": mtf, "ret_kurt_24": met,
                "ret_kurt_50": reg, "choppiness_28": reg, "dist_pdl": lev,
                "expansion_age_96": vol}
        missing = [c for c, s in need.items() if c not in s.columns]
    except Exception:
        missing = ["<источник упал на коротком срезе>"]
    if missing:
        for n in names:
            out[n] = np.nan
        return out

    r_4h = _rank(mtf["4h_atr_pct"])
    r_1dvs = _rank(mtf["1d_vs_1h_atr_ratio"])
    r_pdl = _rank(lev["dist_pdl"])
    r_k24 = _rank(met["ret_kurt_24"])
    r_chop = _rank(reg["choppiness_28"])
    r_k50 = _rank(reg["ret_kurt_50"])
    r_exp = _rank(vol["expansion_age_96"])
    out["i_ichi15m_4hatr_invpdl"] = r_4h * (1.0 - r_pdl)          # IC24/25/26 +0.052/+0.087/+0.065
    out["i_ichi15m_4hatr_kurt24"] = r_4h * r_k24                  # +0.058/+0.107/+0.048
    out["i_ichi15m_4hatr_invchop"] = r_4h * (1.0 - r_chop)        # +0.066/+0.092/+0.044
    out["i_ichi15m_4hatr_kurt50"] = r_4h * r_k50                  # +0.058/+0.113/+0.039
    out["i_ichi15m_4hatr_exp"] = r_4h * r_exp                     # +0.071/+0.102/+0.036
    out["i_ichi15m_inv1dvs1h_inv4hatr"] = r_1dvs * (1.0 - r_4h)   # −0.068/−0.112/−0.028
    return out


def _build_cshort(df: pd.DataFrame) -> pd.DataFrame:
    """Интеракции из дерева каскадной SHORT-ветки ETH (`eth_clong_tree.py` CLONG_SIDE=short).

    Дерево (глубина 3, min_leaf 400) на 4807 short-барах ETH 2024+2025 при доступном предсказании
    режим-головы Ур.1 (`pred_regime` в разбиения НЕ вошло — как и на лонге) дало 6 переменных;
    24 ранговых продукта их пар проверены критерием «знак IC совпадает на 2024 и 2025 И
    min|IC| ≥ shuffle-пол», 2026H1 в отборе НЕ участвовал. Прошли ШЕСТЬ (у лонга — 1 из 40).

    ⚠️ Компоненты берутся из РОДНЫХ fl-модулей (как в `_build_i2`), а не пересчитываются
    локально: при порте лонговой интеракции локальная формула дала расхождение IC на 0.03–0.09
    (см. `_build_clong` и `scripts/verify_i_clong.py`).
    """
    import fl_multi_timeframe
    import fl_smart_money
    import fl_strategy_metrics
    import fl_time_features
    import fl_volume

    out = pd.DataFrame(index=df.index)
    names = ["i_cshort_bear_invobv", "i_cshort_dom_invobv", "i_cshort_inv1dtr_bull",
             "i_cshort_bear_obv", "i_cshort_vov_dom", "i_cshort_invbear_vov"]

    # ⚠️ Колонки эмитятся ВСЕГДА, независимо от длины среза (тот же мотив, что в `_build_clong`:
    # переменное число колонок = ошибка #37). Сами модули-источники на коротком срезе НЕ
    # защищены: `fl_multi_timeframe.build` роняется на 400 барах (ta.ema возвращает None),
    # и без этой обёртки падала бы вся группа `interactions` — то есть ЛЮБОЙ конфиг с ней,
    # включая двусторонний каскадный лидер.
    try:
        mtf = fl_multi_timeframe.build(df)
        smart = fl_smart_money.build(df)
        metr = fl_strategy_metrics.build(df)
        tim = fl_time_features.build(df)
        volm = fl_volume.build(df)
        need = {"obv_zscore_100": volm, "ob_bear_dist": smart, "ob_bull_dist": smart,
                "vov_168": metr, "dom_cos": tim, "1d_trend": mtf}
        missing = [c for c, s in need.items() if c not in s.columns]
    except Exception:
        missing = ["<источник упал на коротком срезе>"]
    if missing:
        for n in names:
            out[n] = np.nan
        return out

    r_obv = _rank(volm["obv_zscore_100"])
    r_bear = _rank(smart["ob_bear_dist"])
    r_bull = _rank(smart["ob_bull_dist"])
    r_vov = _rank(metr["vov_168"])
    r_dom = _rank(tim["dom_cos"])
    r_1dtr = _rank(mtf["1d_trend"])

    out["i_cshort_bear_invobv"] = r_bear * (1.0 - r_obv)
    out["i_cshort_dom_invobv"] = r_dom * (1.0 - r_obv)
    out["i_cshort_inv1dtr_bull"] = (1.0 - r_1dtr) * r_bull
    out["i_cshort_bear_obv"] = r_bear * r_obv
    out["i_cshort_vov_dom"] = r_vov * r_dom
    out["i_cshort_invbear_vov"] = (1.0 - r_bear) * r_vov
    return out


def _build_clong(df: pd.DataFrame) -> pd.DataFrame:
    """Интеракции из дерева каскадной long-ветки ETH (`eth_clong_tree.py`, Этап 20).

    Дерево (глубина 3, min_leaf 400) на 5834 long-барах ETH 2024+2025 при доступном предсказании
    режим-головы Ур.1 (`pred_regime` в разбиения НЕ вошло) дало пары переменных на общих путях;
    40 ранговых продуктов проверены критерием «знак IC совпадает на 2024 и 2025 И
    min|IC| ≥ shuffle-пол 0.0396», 2026H1 в отборе НЕ участвовал. Прошла одна:

      i_clong_atr1d_dom = rank(1d_atr_pct) × rank(dom_sin)   IC +0.068 / +0.058 (2024 / 2025)

    ⚠️ На 2026H1 её IC = −0.078 (знак противоположный). 2026H1 — holdout, в критерий не входит;
    факт зафиксирован для последующей сверки, признак принят по предзарегистрированному правилу.

    ⚠️ Компонент `1d_atr_pct` берётся ТОЙ ЖЕ цепочкой, что в `fl_multi_timeframe`
    (resample 1D → `ta.atr(14)` → **shift(1)** → ffill). Первая версия порта считала ATR
    локальной формулой и БЕЗ `shift(1)` — это и лукахед внутри дня, и другие числа: сверка
    `verify_i_clong.py` дала IC −0.017 / +0.027 / −0.109 вместо офлайновых
    +0.068 / +0.058 / −0.078. Локальный пересчёт компонентов здесь запрещён.
    """
    out = pd.DataFrame(index=df.index)
    idx = pd.DatetimeIndex(df["date"]) if "date" in df.columns else pd.DatetimeIndex(df.index)

    d = pd.DataFrame({"high": df["high"].to_numpy(), "low": df["low"].to_numpy(),
                      "close": df["close"].to_numpy()}, index=idx)
    d1 = d.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    # ⚠️ Колонка эмитится ВСЕГДА, даже когда дневных баров не хватает на ATR(14): иначе
    # число колонок группы зависит от длины среза, и это (а) роняет любой конфиг с группой
    # `interactions` при переиспользовании моделей — `ta.atr` возвращает None на коротком
    # кадре, и деление падает; (б) воспроизводит ошибку #37. Значения при нехватке истории —
    # NaN (движок заменит на 0), но такой срез и так непригоден для предсказания.
    atr1d = ta.atr(d1["high"], d1["low"], d1["close"], length=14) if len(d1) > 15 else None
    if atr1d is None:
        out["i_clong_atr1d_dom"] = np.nan
        return out
    # shift(1) — предыдущая ЗАВЕРШЁННАЯ дневная свеча (защита от lookahead, ошибка #21)
    atr1d_pct = (atr1d / d1["close"]).shift(1).reindex(idx, method="ffill")

    dom_sin = pd.Series(np.sin(2 * np.pi * idx.day / 31), index=df.index)
    out["i_clong_atr1d_dom"] = (_rank(pd.Series(atr1d_pct.to_numpy(), index=df.index))
                                * _rank(dom_sin))
    return out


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
