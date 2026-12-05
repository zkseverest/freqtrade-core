"""
Группа levels: близость / нахождение в зоне / пересечение ценой значимых уровней.

Мотивация: extrema = разворот ОТ уровня. swing_position даёт лишь скользящую
дистанцию до экстремума окна — это слабый прокси. Здесь — РЕАЛЬНЫЕ уровни,
от которых рынок отскакивает: вчерашние/недельные/месячные H/L, круглые числа,
фракталы (точки свинга), rolling H/L.

Для каждого уровня L три признака:
  dist_L    = (close − L) / ATR        — знаковая дистанция (≷ 0)
  inzone_L  = 1, если |close − L| ≤ 0.5·ATR  — цена в зоне уровня (любая сторона)
  cross_L   = 1, если за бар цена пересекла L (смена знака close − L)

LOOKAHEAD-БЕЗОПАСНОСТЬ (критично):
  - Календарные уровни — ТОЛЬКО прошлый завершённый период (groupby + shift(1)).
    Текущий «формирующийся» день/неделя НЕ используется.
  - Фракталы Williams (5-бар, центрированный) подтверждаются лишь через +2 бара.
    Поэтому уровень фрактала сдвигается вперёд на 2 бара (.shift(2)) перед ffill —
    на баре t используется только фрактал, подтверждённый к моменту t.
  - Rolling H/L — прошлое окно (rolling), causal по построению.
  - Round numbers — функция текущей цены, causal.
"""
import numpy as np
import pandas as pd

GROUP = "levels"

ZONE_ATR = 0.5  # полуширина зоны уровня в ATR


def _add_level(out: pd.DataFrame, close: pd.Series, atr: pd.Series,
               level: pd.Series, name: str) -> None:
    """Добавляет dist/inzone/cross для одного уровня."""
    d = (close - level) / atr
    out[f"dist_{name}"] = d.clip(-30.0, 30.0)
    out[f"inzone_{name}"] = (d.abs() <= ZONE_ATR).astype(float)
    prev = d.shift(1)
    out[f"cross_{name}"] = (
        ((d > 0) & (prev <= 0)) | ((d < 0) & (prev >= 0))
    ).fillna(False).astype(float)


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    h, l, c = df["high"], df["low"], df["close"]
    # Дата может быть колонкой (стратегия freqtrade) или индексом (FL после set_index)
    if "date" in df.columns:
        date = pd.Series(pd.to_datetime(df["date"]).values, index=df.index)
    else:
        date = pd.Series(pd.to_datetime(df.index).values, index=df.index)
    atr = (h - l).rolling(14, min_periods=5).mean().replace(0, np.nan)

    # ── Календарные уровни: прошлый завершённый период ──────────────────────
    for period, tag in [("D", "pd"), ("W", "pw"), ("M", "pm")]:
        per = date.dt.to_period(period)
        grp_h = h.groupby(per).max()
        grp_l = l.groupby(per).min()
        # .shift(1) по периодам → прошлый период; map обратно на бары
        prior_h = per.map(grp_h.shift(1))
        prior_l = per.map(grp_l.shift(1))
        prior_h.index = out.index
        prior_l.index = out.index
        _add_level(out, c, atr, prior_h, f"{tag}h")  # prior-period high
        _add_level(out, c, atr, prior_l, f"{tag}l")  # prior-period low

    # ── Круглые числа: адаптивная сетка по порядку цены ─────────────────────
    order = 10.0 ** np.floor(np.log10(c.clip(lower=1e-9)))
    step_fine = order / 10.0          # ~10 уровней на декаду (мелкая сетка)
    step_coarse = order               # крупные психологические уровни
    nearest_fine = (c / step_fine).round() * step_fine
    nearest_coarse = (c / step_coarse).round() * step_coarse
    _add_level(out, c, atr, nearest_fine, "round_f")
    _add_level(out, c, atr, nearest_coarse, "round_c")

    # ── Фракталы Williams (5-бар), lookahead-safe (сдвиг подтверждения +2) ──
    frac_hi = (
        (h > h.shift(1)) & (h > h.shift(2)) & (h > h.shift(-1)) & (h > h.shift(-2))
    )
    frac_lo = (
        (l < l.shift(1)) & (l < l.shift(2)) & (l < l.shift(-1)) & (l < l.shift(-2))
    )
    # уровень фрактала известен только через 2 бара после центра → .shift(2)
    frac_h_level = h.where(frac_hi).shift(2).ffill()
    frac_l_level = l.where(frac_lo).shift(2).ffill()
    _add_level(out, c, atr, frac_h_level, "frac_h")
    _add_level(out, c, atr, frac_l_level, "frac_l")

    # ── Rolling H/L (causal) ────────────────────────────────────────────────
    for n, tag in [(24, "roll24"), (120, "roll120")]:
        _add_level(out, c, atr, h.rolling(n + 1).max(), f"{tag}h")
        _add_level(out, c, atr, l.rolling(n + 1).min(), f"{tag}l")

    return out
