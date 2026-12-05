"""
Группа interactions: взаимодействия «энергия × структура» (произведения рангов).

✅ ДОКАЗАННАЯ ПОЛЬЗА (исследование IchimokuFreqAI rimae, 2026-07-15, журнал
   IchimokuFreqAI_4h_ETH.md, «ПАСПОРТ ВЕХИ RIMAE»):
   3 интеракции (i_atr_adx, i_adx_slope, i_energy_dead) вошли в топ-30 отбора под мета-таргет
   с IC, знак-стабильным на 2024/2025/2026 (i_atr_adx: +0.035/+0.104/+0.026), и подняли
   слабый год стратегии почти вдвое (2024: +0.73% → +1.37%, PF 1.16 → 1.25; в финальной
   конфигурации rimae медианный PF 1.92/1.73/1.48 по трём периодам).

⭐ ОТКУДА ВЗЯЛИСЬ (методика — agent/workflows/trade-analysis-feature-discovery.md):
   анализ ИСТОРИИ СДЕЛОК базовой стратегии (599 трейдов, 3 года) деревом решений показал,
   что эффект волатильности УСЛОВЕН на режиме: высокий ATR платит в чистом тренде
   (chop низкий → WR 65%, E[ret] ×10 к среднему) и убивает в пиле; в пиле платит сильный
   ADX (WR 72%). Маргинальный (пофичевый) IC-отбор таких признаков НЕ ВИДИТ: у признака,
   чей знак зависит от контекста, одиночный IC размывается к нулю. Решение — подать
   взаимодействие явно, как произведение перцентильных РАНГОВ компонент (ранги делают
   произведение шкало-стабильным между режимами рынка).

   Урок переносим: если дерево/срезы по сделкам показывают условный эффект признака —
   строй ранговое произведение и прогоняй через стандартный отбор.

Состав: 6 непрерывных интеракций + 3 бинарных «кармана» (пороги из дерева решений,
предзарегистрированы; в отбор rimae бинарные не прошли — низкая вариативность, оставлены
для будущих скринов).
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

GROUP = "interactions"

_WIN = 200  # окно перцентильного ранга компонент


def _rank(s: pd.Series) -> pd.Series:
    """Перцентильный ранг в скользящем окне — шкало-стабильная нормировка компоненты."""
    return s.rolling(_WIN, min_periods=30).rank(pct=True)


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    atr14 = ta.atr(df["high"], df["low"], df["close"], length=14)
    atr_pct = (atr14 / df["close"]) * 100.0  # ATR в % от цены

    adx_df = ta.adx(df["high"], df["low"], df["close"], length=14)
    adx = adx_df["ADX_14"] if adx_df is not None and "ADX_14" in adx_df else pd.Series(np.nan, index=df.index)

    # choppiness(14): 100*log10(sum(TR)/(HH-LL))/log10(14); высокий = пила, низкий = тренд
    tr1 = ta.true_range(df["high"], df["low"], df["close"])
    hh = df["high"].rolling(14).max()
    ll = df["low"].rolling(14).min()
    chop = 100 * np.log10(tr1.rolling(14).sum() / (hh - ll)) / np.log10(14)

    e50 = df["close"].ewm(span=50, adjust=False).mean()
    e50_slope_abs = ((e50 - e50.shift(10)) / atr14).abs()  # скорость тренда в ATR-единицах

    atr_r = _rank(atr_pct)
    chop_r = _rank(chop)
    adx_n = (adx / 50.0).clip(0, 2)
    slope_r = _rank(e50_slope_abs)

    # ── непрерывные интеракции (ранговые произведения) ──
    # энергия × чистота тренда (карман 1 дерева: вола платит В ТРЕНДЕ)
    out["i_energy_trend"] = atr_r * (1.0 - chop_r)
    # пила × сила тренда (карман 2: в пиле платит сильный ADX)
    out["i_chop_adx"] = chop_r * adx_n
    # ⭐ энергия × направленность — самый стабильный по годам (rimae)
    out["i_atr_adx"] = atr_r * adx_n
    # анти-карман: вола В ПИЛЕ (ожидаемо отрицательный фактор)
    out["i_atr_chop"] = atr_r * chop_r
    # ⭐ сила тренда × скорость тренда (rimae)
    out["i_adx_slope"] = adx_n * slope_r
    # ⭐ «тихое болото»: и энергия, и трендовость низкие (отрицательный фактор, rimae)
    out["i_energy_dead"] = (1.0 - atr_r) * (1.0 - chop_r)

    # ── бинарные карманы (пороги дерева решений 2026-07-14, предзарегистрированы) ──
    out["i_pocket_trend_vol"] = ((chop <= 56.0) & (atr_pct > 1.26)).astype("float32")
    out["i_pocket_chop_adx"] = ((chop > 56.0) & (adx > 21.0)).astype("float32")
    out["i_dead_zone"] = ((chop <= 56.0) & (atr_pct <= 1.26)).astype("float32")

    # ── i_sol_*: находки анализа сделок SOL (S-1, 2026-07-21) ──
    out = pd.concat([out, _build_sol(df, chop, chop_r, atr14)], axis=1)

    # ── i_zec_*: находки анализа сделок ZEC (Z-3, 2026-08-03) ──
    out = pd.concat([out, _build_zec(df)], axis=1)

    return out.replace([np.inf, -np.inf], np.nan)


def _dow(df: pd.DataFrame) -> pd.Series:
    """День недели (0=Пн … 6=Вс) из DatetimeIndex (лаборатория) или колонки date (прод)."""
    if "date" in df.columns:
        return pd.Series(pd.to_datetime(df["date"]).dt.dayofweek.to_numpy(), index=df.index)
    return pd.Series(pd.DatetimeIndex(df.index).dayofweek, index=df.index)


def _build_sol(df: pd.DataFrame, chop: pd.Series, chop_r: pd.Series,
               atr14: pd.Series) -> pd.DataFrame:
    """Интеракции из анализа истории сделок SOL (1536 трейдов базовой стратегии, 3 периода).

    Источник (журнал IchimokuFreqAI_1h_SOL.md, запись S-1 2026-07-21): дерево решений
    (max_depth=3, обучено на 2024+2025, H1-2026 — контроль) дало 5 листьев, ВСЕ сохранили
    знак на контроле. Ведущая ось — choppiness; неочевидное пересечение — chop × день недели:
      • лист 1  chop ≤ 35.74               → WR 51.3%, E +1.570 (dev) / +0.889 (контроль)
      • лист 5  chop > 35.74 & dow ≤ 2.5   → WR 28.4%, E −1.866 (dev) / −1.358 (контроль)
      • лист 7  chop 35.74–51.47 & dow > 2.5 → WR 45.1%, E +0.559 (dev) / +1.081 (контроль)
    Пороги дерева ПРЕДЗАРЕГИСТРИРОВАНЫ (проверяются прогоном, повторно не подгоняются).

    ⚠️ Кросс-подтверждение: параллельная линия R3 (Interactions_Research §12) независимо,
    tail-отбором, получила доминирование группы `time` на SOL (dow_sin/cos, dom_cos,
    hours_to_friday — 4 из 16 признаков). Два разных метода сошлись на значимости дня недели.
    """
    out = pd.DataFrame(index=df.index)
    dow = _dow(df)
    early_week = (dow <= 2).astype(float)          # Пн–Ср
    dow_early_c = (1.0 - dow / 6.0).clip(0.0, 1.0)  # непрерывно: Пн=1.0 … Вс=0.0

    # ⚠️ ATR считаем ЗДЕСЬ явной формулой, НЕ берём из вызывающего кода: в lab-модуле atr14 =
    # ta.atr (сглаживание Уайлдера), в прод-модуле atr14 = tr.rolling(14).mean() (SMA) —
    # пред-существующее расхождение (ошибка #30). Локальный расчёт гарантирует, что i_sol_*
    # воспроизводятся в проде бит-в-бит.
    h, l, c = df["high"], df["low"], df["close"]
    tr_ = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr_loc = tr_.rolling(14).mean()

    e20 = c.ewm(span=20, adjust=False).mean()
    slope_abs_r = _rank(((e20 - e20.shift(3)) / (atr_loc + 1e-9)).abs())

    # пила × начало недели — предзарегистрированный карман листа 5 (ожидаемый знак −)
    out["i_sol_chop_dow"] = chop_r * early_week
    # непрерывный вариант того же (обычно бьёт бинарный — выше вариативность)
    out["i_sol_chop_dow_c"] = chop_r * dow_early_c
    # чистый тренд × скорость хода — лист 1 (ожидаемый знак +)
    out["i_sol_cleantrend"] = (1.0 - chop_r) * slope_abs_r
    return out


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
