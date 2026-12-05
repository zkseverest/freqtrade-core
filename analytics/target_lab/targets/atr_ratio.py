"""
Таргет: ATR Ratio — изменение нормированного диапазона свечей через N часов
Гипотеза: волатильность кластеризуется; паттерны сжатия/расширения диапазона
предсказуемы через текущие характеристики рынка. XGBoost учится детектировать
переход из low-vol в high-vol режим и обратно.

✅ DT-A ЗАВЕРШЕНО (2026-06, журнал user-data-ai/strategies/PPRFreqAI_1h_ATR_DT_A.md):
   как ВТОРОЙ таргет DT-A (fwd_sharpe × atr_ratio, ортогональны corr −0.08). atr_ratio предсказуем
   РЕЗКО (per-target val-IC ≈0.51 — намного выше abs_return 0.14). Безнаковый (режим vol), поэтому
   ПРЯМОЙ гейт расширения (atr_ratio > порога) УБИВАЕТ деньги. НО ИНВЕРСИЯ работает: гейт СЖАТИЯ
   (`entry_params.dt_max_vol_expand ≈ −0.05` — входить, когда модель ждёт СЖАТИЯ диапазона) робастно
   улучшил: DD÷2.6 (3.5%→1.35%), Calmar ×2.1 (~18→~39), σ_run-устойчиво. Прибыльные PPR-сделки сидят
   в режиме предсказанного сжатия. Сильнее DT-C. PPR остаётся несущим (без него −19…−33%).
   Урок: безнаковый режим-таргет полезен как ИНВЕРТИРОВАННЫЙ фильтр, не как прямой.
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(df: pd.DataFrame, atr_period: int, horizon: int, mode: str = "ratio",
            rank_win: int = 200) -> pd.Series:
    """
    target = mean((H-L)/C за следующие horizon баров) / mean((H-L)/C за последние atr_period) - 1
    Положительный => волатильность вырастет, отрицательный => сожмётся.
    shift(-horizon).rolling(horizon).mean() вычисляет среднее по барам [t+1..t+horizon].

    `mode` (17.09.2026, правило #47 — vol-голова `&-vol_ratio` движков Ишимоку, `vol_target_mode`;
    atr_period = vol_denom_bars, horizon = vol_horizon):
      "ratio"      (дефолт, прежнее поведение бит-в-бит) — V0: future/current − 1;
      "log"        — V2: ln(max(future/current, 1e-8));
      "percentile" — V1: ранг future_vol в окне rank_win (min_periods 20), pct → [0, 1].
    """
    if mode not in ("ratio", "log", "percentile"):
        raise ValueError(f"atr_ratio: неизвестный mode {mode!r}")
    hl_range = (df["high"] - df["low"]) / df["close"]
    current_vol = hl_range.rolling(atr_period).mean()
    current_vol = current_vol.where(current_vol > 1e-8, np.nan)
    future_vol = hl_range.shift(-horizon).rolling(horizon).mean()
    if mode == "log":
        target = np.log((future_vol / current_vol).clip(lower=1e-8))
    elif mode == "percentile":
        target = future_vol.rolling(rank_win, min_periods=20).rank(pct=True)
    else:
        target = future_vol / current_vol - 1
    suffix = "" if mode == "ratio" else f"_{mode}"
    return target.rename(f"target_atr_ratio{suffix}_{atr_period}p_{horizon}h")


def reference_feature(df: pd.DataFrame, atr_period: int = 14, **kwargs) -> pd.Series:
    """
    Процентильный ранг текущей волатильности в скользящем окне 200 свечей.
    Низкий ранг = затишье (ожидаем расширение), высокий = уже высокая волатильность.
    """
    hl_range = (df["high"] - df["low"]) / df["close"]
    current_vol = hl_range.rolling(atr_period).mean()
    return current_vol.rolling(200).rank(pct=True).rename(f"vol_percentile_{atr_period}p")
