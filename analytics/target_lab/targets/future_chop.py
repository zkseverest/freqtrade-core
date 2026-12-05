"""
T33 — Будущая «пила» (choppiness вперёд на H баров). Таргет Уровня 1 каскада.

Гипотеза (SOL, Вариант Б 2026-07-21): предсказывать не направление и не персистентность
режима, а НАСКОЛЬКО ПИЛЬНЫМ будет ближайшее окно. Основание — анализ сделок SOL (S-1):
драйвер №1 меты на SOL — интеракция `i_sol_chop_dow` (пила × календарь), а оракульный канал
режим→мета пуст (−0.002/+0.103/+0.046, знак плывёт), тогда как канал пила→мета непуст и
знак стабилен на всех трёх периодах (−0.118/−0.024/−0.137).

Формула — та же choppiness(14), что в `feature_lab/features/interactions.py`, но окно взято
ВПЕРЁД (t+1 … t+H):
    chop_fwd[t] = 100 · log10( Σ TR[t+1..t+H] / (max H[t+1..t+H] − min L[t+1..t+H]) ) / log10(H)
Высокое значение = боковик/пила (цена «намотала» много пути в узком диапазоне),
низкое = чистый направленный ход.

Режимы (`mode`):
  "raw"        — сырое значение choppiness (≈20…70). GBDT инвариантен к монотонной шкале.
  "percentile" — ранг в скользящем окне rank_win (как `&-vol_ratio` движка, mode=percentile):
                 шкало-стабильная метка ∈ [0,1], сопоставима между режимами рынка.

Lookahead: только сдвиг вперёд внутри окна (задача таргета). Хвост без полного окна → NaN
(зеркально мета-метке T32 и `&-regime` движка, фикс аудита R2).

⚠️ Синк лаборатория↔прод: этот модуль — источник истины метки. Голова движка `&-chop`
(`IchimokuFreqAI_4h_ETH.set_freqai_targets`, флаг `use_chop_target`) считает то же самое
теми же формулами. Правка формулы = правка ОБОИХ мест (правило #7 ветки SOL).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"

DEFAULT_HORIZON = 24
DEFAULT_RANK_WIN = 200


def compute(
    df: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    mode: str = "raw",
    rank_win: int = DEFAULT_RANK_WIN,
) -> pd.Series:
    """Choppiness будущего окна t+1..t+H.

    Args:
        df: OHLC с колонками high/low/close.
        horizon: длина окна вперёд в барах.
        mode: "raw" (сырая choppiness) | "percentile" (ранг в окне rank_win, [0,1]).
        rank_win: окно перцентильного ранга для mode="percentile".

    Returns:
        pd.Series меток, хвост длиной horizon — NaN.
    """
    if mode not in ("raw", "percentile"):
        raise ValueError(f"future_chop: mode='{mode}' недопустим (raw|percentile)")

    high, low, close = df["high"], df["low"], df["close"]
    tr = ta.true_range(high, low, close)

    # Окно ВПЕРЁД: shift(-H) сдвигает t+H в позицию t, затем rolling(H) агрегирует t+1..t+H
    tr_sum = tr.shift(-horizon).rolling(horizon).sum()
    hh = high.shift(-horizon).rolling(horizon).max()
    ll = low.shift(-horizon).rolling(horizon).min()

    rng = (hh - ll).where(lambda x: x > 0, np.nan)
    chop = 100.0 * np.log10(tr_sum / rng) / np.log10(horizon)
    chop = chop.replace([np.inf, -np.inf], np.nan)

    if mode == "percentile":
        chop = chop.rolling(rank_win, min_periods=20).rank(pct=True)

    lab = chop.astype("float32")
    lab.iloc[-horizon:] = np.nan  # хвост без полного окна вперёд
    return lab


def future_vol_rank(
    df: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    rank_win: int = DEFAULT_RANK_WIN,
) -> pd.Series:
    """Порт `&-vol_ratio` движка в режиме percentile (для сверки лаборатория↔прод).

    future_vol = среднее (H−L)/C за t+1..t+H, затем ранг в окне rank_win → [0,1].
    Соответствует `IchimokuFreqAI_4h_ETH.set_freqai_targets`, ветка vol_target_mode="percentile"
    при vol_horizon=horizon, vol_rank_win=rank_win.
    """
    hl_range = (df["high"] - df["low"]) / df["close"]
    fv = hl_range.shift(-horizon).rolling(horizon).mean()
    lab = fv.rolling(rank_win, min_periods=20).rank(pct=True).astype("float32")
    lab.iloc[-horizon:] = np.nan
    return lab
