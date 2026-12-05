"""Сетап JKS (уровни ЖКС): подтверждённый пробой пивота базового ТФ, лонг ИЛИ шорт.

Единая точка истины для Target Lab / Feature Lab / стратегии `JKSLevels_15m`
(режим nearest_alive, ТЗ пользователя 2026-09-04): вход — свеча закрылась за уровнем
входа (пивот 3/4) с отступом 0.02%, предыдущее закрытие по другую сторону, стоп-уровень
(ближайшая значимая поддержка/сопротивление, разрыв ≥ 1%) на расстоянии 1.5–5%,
потенциал до ближайшего ЖИВОГО уровня > 1.0% либо живых уровней нет («путь свободен»),
уровень входа и стоп не пробивались последние 3 бара.

Каузальность: модуль уровней проверен префикс-тестом (журнал JKS §3, §7.1).
Базовый ТФ определяется по шагу df.date (15m/30m/1h).
"""
from __future__ import annotations

import os
import sys

import pandas as pd

# Модуль уровней живёт в каталоге линии; кандидаты: локально (относительно analytics/),
# в контейнере VPS-2 (маунт strategies_jks) или явно через переменную JKS_DIR
_CANDIDATES = [
    os.environ.get("JKS_DIR", ""),
    os.path.join(os.path.dirname(__file__), "..", "..", "user-data-ai", "strategies_jks"),
    "/freqtrade/user_data/strategies_jks",
]
for _d in _CANDIDATES:
    if _d and os.path.isfile(os.path.join(_d, "jks_levels.py")):
        sys.path.insert(0, os.path.abspath(_d))
        break
from jks_levels import JKSLevelConfig, add_jks_levels, rolling_untouched  # noqa: E402

LADDER = {"30min": 7, "1h": 14, "2h": 30, "4h": 60, "1D": 365}
RULE_MIN = {"15min": 15, "30min": 30, "1h": 60, "2h": 120, "4h": 240, "1D": 1440, "W-MON": 10080, "MS": 44640}
MIN_POTENTIAL = 1.0      # порог потенциала входа, %
RISK_MIN, RISK_MAX = 1.5, 5.0
LEVEL_OFFSET = 0.02 / 100.0
UNTOUCHED_BARS = 3


def _with_date(df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV-фрейм с колонкой `date`: Feature/Target Lab подают дату ИНДЕКСОМ, стратегия — колонкой."""
    w = df[["open", "high", "low", "close", "volume"]].copy()
    w["date"] = df["date"].to_numpy() if "date" in df.columns else pd.DatetimeIndex(df.index)
    return w[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _base_rule(w: pd.DataFrame) -> str:
    """Правило ресемпла базового ТФ по шагу даты."""
    step = int(pd.Series(w["date"]).diff().dt.total_seconds().median() // 60)
    return {15: "15min", 30: "30min", 60: "1h"}.get(step, "15min")


def jks_levels_frame(df: pd.DataFrame, ladder: dict | None = None) -> pd.DataFrame:
    """Датафрейм с уровнями JKS (nearest_alive) и флагами свежести — для повторного использования.

    ladder — лестница {правило ресемпла: жизнь, дней}; по умолчанию LADDER движка (JKS Bounce передаёт расширенную).
    """
    w = _with_date(df)
    base = _base_rule(w)
    bm = RULE_MIN[base]
    ladder = {r: d for r, d in (LADDER if ladder is None else ladder).items() if RULE_MIN[r] > bm}
    cfg = JKSLevelConfig(min_potential_pct=MIN_POTENTIAL, stop_potential_pct=1.0,
                         timeframe_life_days=ladder)
    out = add_jks_levels(w, cfg, base_rule=base, target_mode="nearest_alive")
    out["long_level_fresh"] = rolling_untouched(out["high"], out["long_entry_level"], UNTOUCHED_BARS, True)
    out["short_level_fresh"] = rolling_untouched(out["low"], out["short_entry_level"], UNTOUCHED_BARS, False)
    out["long_stop_fresh"] = rolling_untouched(out["low"], out["long_stop_level"], UNTOUCHED_BARS, False)
    out["short_stop_fresh"] = rolling_untouched(out["high"], out["short_stop_level"], UNTOUCHED_BARS, True)
    return out


def compute_sides(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(маска лонга, маска шорта) с индексом df."""
    lv = jks_levels_frame(df)
    lv.index = df.index
    long_ok = (
        lv["long_entry_level"].notna() & lv["long_stop_level"].notna()
        & (lv["long_risk_pct"] > RISK_MIN) & (lv["long_risk_pct"] < RISK_MAX)
        & (lv["long_target_level"].isna() | (lv["long_potential_pct"] > MIN_POTENTIAL))
        & (lv["close"].shift(1) <= lv["long_entry_level"])
        & (lv["close"] > lv["long_entry_level"] * (1.0 + LEVEL_OFFSET))
        & lv["long_level_fresh"] & lv["long_stop_fresh"] & (lv["volume"] > 0)
    )
    short_ok = (
        lv["short_entry_level"].notna() & lv["short_stop_level"].notna()
        & (lv["short_risk_pct"] > RISK_MIN) & (lv["short_risk_pct"] < RISK_MAX)
        & (lv["short_target_level"].isna() | (lv["short_potential_pct"] > MIN_POTENTIAL))
        & (lv["close"].shift(1) >= lv["short_entry_level"])
        & (lv["close"] < lv["short_entry_level"] * (1.0 - LEVEL_OFFSET))
        & lv["short_level_fresh"] & lv["short_stop_fresh"] & (lv["volume"] > 0)
    )
    return long_ok.fillna(False).astype(bool), short_ok.fillna(False).astype(bool)


def compute(df: pd.DataFrame) -> pd.Series:
    """True на барах сетапа JKS (лонг или шорт)."""
    long_ok, short_ok = compute_sides(df)
    return (long_ok | short_ok).astype(bool)
