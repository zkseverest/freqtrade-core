"""
Таргет T25: Meta Rule Outcome — мета-лейблинг поверх правила C1∧EMA (каскад «правило → ML-фильтр»).

Гипотеза (ETH_Solo, 2026-07): ML-направление на ETH OOS мёртво (Пакеты A/B), живое
направление — только правило C1∧EMA (DA 0.705 OOS×2, Пакет C). Меняем задачу ML:
знак даёт ПРАВИЛО, ML предсказывает КАЧЕСТВО сигнала («выстрелит ли этот вход»).
Задача качества по построению ближе к безнаковым (excursion/vol) — а они переносятся.

  rule_dir = direction(C1∧EMA)  ∈ {+1, −1}  (только на барах сигнала)
  target   = rule_dir × (close[t+horizon] − close[t]) / ATR   — исход сделки правила
  target   = NaN вне баров сигнала (обучение/оценка ТОЛЬКО на сигналах — mask обязательна!)

>0 — правило заплатило, <0 — нет. ML-фильтр порогом отбирает лучшие сигналы.
Аналог meta-labeling (Lopez de Prado). В конфиге ОБЯЗАТЕЛЬНО: mask: c1_ema_any.

⚠️ regression. Lookahead только shift(-horizon).
"""
import numpy as np
import pandas as pd
import sys
from pathlib import Path

# сигнал-модуль (analytics/signals) — единая точка истины паттерна
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from signals.c1_ema_any import direction as rule_direction  # noqa: E402

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    horizon: int = 8,
    atr_period: int = 14,
    clip: float = 6.0,
) -> pd.Series:
    """target = rule_dir × fwd_ret ÷ ATR на барах сигнала; NaN вне сигнала."""
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean().replace(0, np.nan)

    rdir = rule_direction(df)
    fwd_ret = c.shift(-horizon) - c
    target = (rdir * fwd_ret / atr).clip(-clip, clip)
    target = target.where(rdir != 0)  # вне сигнала — NaN (mask-протокол агента 05)
    return target.rename(f"meta_c1ema_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 8,
    atr_period: int = 14,
    **kwargs,
) -> pd.Series:
    """
    Past-only: сила согласия правила = |c1_pos| × sign-совпадение (масштаб уверенности
    правила из прошлых данных). Если reference ≈ модель → фильтр тривиален (сила C1
    уже всё говорит), ML не нужен.
    """
    c = df["close"]
    ph, pl = df["high"].shift(1), df["low"].shift(1)
    c1_range = (ph - pl).replace(0, np.nan)
    c1_pos = (c - pl) / c1_range - 0.5
    return c1_pos.abs().replace([np.inf, -np.inf], np.nan).rename("c1_pos_strength")
