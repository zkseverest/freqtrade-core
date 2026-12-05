"""
Таргет: Sign-Flip Rate — частота смены знака доходности на горизонте H.

Гипотеза: forward_efficiency (net/path, IC≈0) измеряет МАГНИТУДУ-взвешенную
"прямоту" хода и не показал предсказуемости. Sign-flip rate — другой объект:
чистый счётчик СМЕН ЗНАКА доходности по барам, игнорирующий величину.

target[t] = доля j=2..horizon, где sign(ret[t+j]) != sign(ret[t+j-1])  ∈ [0,1]
  0.0 → монотонное движение (чистый тренд, ret не меняет знак)
  1.0 → знак меняется КАЖДЫЙ бар (максимальная "пила"/чоппи)

Direction-agnostic, континуальный, БЕЗ цензуры (всегда определён на
фиксированном окне). Назначение — фильтр входа: избегать входа, когда
прогнозируется высокая частота разворотов (даже если direction-таргет
(atr_hit_21) даёт сигнал — высокий flip-rate означает рваный путь к барьеру).

⚠️ Oracle/Tradability — та же оговорка, что и для forward_efficiency /
regime_persistence: target ∈ [0,1] ≥ 0 → oracle_regression может выдавать
только LONG/0 сигналы, метрики Oracle здесь не основной критерий.
Основной критерий — IC (автокорреляция "режима шумности", аналог vol-clustering
но для частоты смены знака, а не амплитуды).

⚠️ reference_feature — past-only (flip-rate за ПРЕДЫДУЩИЕ horizon баров).
Lookahead отсутствует.
"""
import numpy as np
import pandas as pd

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    horizon: int = 24,
) -> pd.Series:
    """
    ret[t] = close[t]/close[t-1] - 1
    target[t] = доля смен знака среди ret[t+1..t+horizon]  ∈ [0,1]
    (horizon-1 пар соседних баров в окне)
    """
    ret = df["close"].pct_change().values
    sign = np.sign(ret)

    n = len(sign)
    target = np.full(n, np.nan, dtype=np.float32)

    for t in range(n - horizon):
        future = sign[t + 1: t + 1 + horizon]
        if np.isnan(future).any():
            continue
        flips = np.sum(future[1:] != future[:-1])
        target[t] = flips / (horizon - 1)

    out = pd.Series(target, index=df.index)
    out.iloc[-horizon:] = np.nan
    return out.rename(f"sign_flip_rate_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    horizon: int = 24,
    **kwargs,
) -> pd.Series:
    """
    Past-only: доля смен знака доходности за ПРЕДЫДУЩИЕ horizon баров
    (rolling-окно по уже закрытым свечам).
    Гипотеза: "режим шумности" автокоррелирован (тренд порождает тренд,
    пила порождает пилу) → ожидаем положительный IC.
    """
    ret = df["close"].pct_change()
    sign = np.sign(ret)
    flip = (sign != sign.shift(1)).astype(float)
    feat = flip.rolling(horizon).mean()
    return feat.rename(f"past_flip_rate_h{horizon}")
