"""
Таргет: Regime Persistence — устойчивость текущего EMA-режима на горизонте H.

Гипотеза: вместо «когда наступит профит» (T15 time_to_tp — провалился из-за
цензуры) предсказываем «какая доля следующих H баров текущий тренд-режим
(бычий/медвежий по кроссу EMA_fast/EMA_slow) сохранится». Таргет ВСЕГДА
определён на фиксированном окне → censoring отсутствует, target ∈ [0,1].

Direction-agnostic (как forward_efficiency, T-серия): не говорит КУДА пойдёт
цена, а говорит НАСКОЛЬКО СТАБИЛЕН текущий режим. Назначение — не самостоятельный
сигнал входа, а confidence-множитель поверх direction-таргета (atr_hit_21):
высокая persistence → текущий тренд с высокой вероятностью продолжится →
можно держать позицию дольше / увеличивать stake.

⚠️ Oracle/Tradability интерпретируются с той же оговоркой, что и для
forward_efficiency: target ∈ [0,1] всегда ≥ 0, поэтому oracle_regression
может генерировать только LONG-сигналы (или 0) — Sharpe/WinRate Oracle
здесь не про "торговлю по таргету", а про побочный артефакт направления;
основной критерий качества — IC (автокорреляция персистентности режима).

⚠️ reference_feature — past-only (персистентность режима за ПРЕДЫДУЩИЕ H баров).
Lookahead отсутствует.
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

TARGET_TYPE = "regression"
HORIZON_TYPE = "fixed"


def compute(
    df: pd.DataFrame,
    ema_fast: int = 20,
    ema_slow: int = 50,
    horizon: int = 24,
    ema_method: str = "ta",
) -> pd.Series:
    """
    regime[t] = sign(EMA_fast[t] - EMA_slow[t])  ∈ {-1, 0, +1}
    target[t] = доля баров j=1..horizon, где regime[t+j] == regime[t]  ∈ [0,1]

    ema_method (17.09.2026, правило #47): "ta" (дефолт, прежнее поведение) — pandas_ta/TA-Lib EMA
    с SMA-затравкой; "ewm" — `close.ewm(span, adjust=False)` как `&-regime` движков Ишимоку
    (regime_ema_fast/slow, по умолчанию 50/200; horizon = dt_params.horizon).
    """
    if ema_method == "ewm":
        ema_f = df["close"].ewm(span=ema_fast, adjust=False).mean()
        ema_s = df["close"].ewm(span=ema_slow, adjust=False).mean()
    else:
        ema_f = ta.ema(df["close"], length=ema_fast)
        ema_s = ta.ema(df["close"], length=ema_slow)
    regime = np.sign((ema_f - ema_s).values)

    n = len(regime)
    target = np.full(n, np.nan, dtype=np.float32)

    for t in range(n - horizon):
        cur = regime[t]
        if np.isnan(cur):
            continue
        future = regime[t + 1: t + 1 + horizon]
        if np.isnan(future).any():
            continue
        target[t] = np.mean(future == cur)

    out = pd.Series(target, index=df.index)
    out.iloc[-horizon:] = np.nan
    return out.rename(f"regime_persist_ema{ema_fast}_{ema_slow}_h{horizon}")


def reference_feature(
    df: pd.DataFrame,
    ema_fast: int = 20,
    ema_slow: int = 50,
    horizon: int = 24,
    **kwargs,
) -> pd.Series:
    """
    Past-only: доля баров j=1..horizon в прошлом, где regime[t-j] == regime[t].
    Гипотеза: устойчивость режима автокоррелирована (если режим уже долго
    держится — он с большей вероятностью продержится и дальше) → ожидаем
    положительный IC.
    """
    ema_f = ta.ema(df["close"], length=ema_fast)
    ema_s = ta.ema(df["close"], length=ema_slow)
    regime = np.sign((ema_f - ema_s).values)

    n = len(regime)
    feat = np.full(n, np.nan, dtype=np.float32)

    for t in range(horizon, n):
        cur = regime[t]
        if np.isnan(cur):
            continue
        past = regime[t - horizon: t]
        if np.isnan(past).any():
            continue
        feat[t] = np.mean(past == cur)

    return pd.Series(feat, index=df.index).rename(f"past_regime_persist_h{horizon}")
