"""
Группа prediction_proxy: прокси-статистики "консенсуса предсказаний".

Идея: FreqAI-модель не обучена в момент отбора фич → реальных prediction нет.
Вместо этого строим COMPOSITE DIRECTIONAL SIGNAL из N нормализованных бинарных
индикаторов (RSI, EMA, MACD, ROC, CCI, momentum). Среднее этих N сигналов трактуем
как "что предсказывал бы ансамбль простых правил" в данном баре.

Rolling-статистики composite signal:
  - ppx_consensus_{w}    — медиана "предсказаний" (куда смотрит большинство сигналов)
  - ppx_uncertainty_{w}  — std (разброс = неопределённость / смена режима)
  - ppx_bull_ratio_{w}   — доля баров с bull-консенсусом (>0)
  - ppx_momentum_{w}     — изменение консенсуса за последние w//4 баров (дрейф)
  - ppx_flip_rate_{w}    — частота смены знака сигнала (= волатильность режима)

⚠️ Lookahead: все индикаторы считаются на закрытом баре t. Shift не требуется —
   это данные прошлого. НЕТ ресэмплинга HTF → ошибка #21 не применима.

Типичное применение:
  - ppx_uncertainty высокий → рынок в переходном режиме (useful для входа/выхода)
  - ppx_bull_ratio тренд → модель переключается из медвежьего в бычий режим
  - ppx_flip_rate высокий → choppy market, SL% выше → signal quality ниже
"""
import numpy as np
import pandas as pd

GROUP = "prediction_proxy"

# Окна в барах (для 1h TF: 12ч, 1д, 2д, 4д)
WINDOWS = [12, 24, 48, 96]


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """EWM RSI без ta-lib."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(com=period - 1, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(com=period - 1, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    """CCI (Commodity Channel Index)."""
    tp = (high + low + close) / 3.0
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
    return (tp - sma) / (0.015 * mad.replace(0, np.nan))


def build(df: pd.DataFrame) -> pd.DataFrame:
    """
    Возвращает rolling-статистики composite directional signal.
    Безопасно для Feature Lab — только past-only операции.
    """
    out = pd.DataFrame(index=df.index)
    if df.empty:
        return out

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- Composite signal: каждый индикатор в {-1, 0, +1} ---

    # 1) RSI(14): > 55 → bull (+1), < 45 → bear (-1)
    rsi = _rsi(close, 14)
    rsi_sig = pd.Series(0.0, index=df.index)
    rsi_sig[rsi > 55] = 1.0
    rsi_sig[rsi < 45] = -1.0

    # 2) Цена относительно EMA(20): выше → +1, ниже → -1
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema_sig = np.sign(close - ema20)

    # 3) MACD histogram знак: fast=12, slow=26, signal=9
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal
    macd_sig = np.sign(macd_hist)

    # 4) ROC(10) знак: rate of change цены за 10 баров
    roc10 = close.pct_change(10)
    roc_sig = np.sign(roc10)

    # 5) CCI(20): > 50 → bull, < -50 → bear
    cci = _cci(high, low, close, 20)
    cci_sig = pd.Series(0.0, index=df.index)
    cci_sig[cci > 50] = 1.0
    cci_sig[cci < -50] = -1.0

    # 6) Short-term price momentum: close vs close 5 баров назад
    mom5 = close - close.shift(5)
    mom_sig = np.sign(mom5)

    # Composite = среднее 6 нормализованных сигналов → [-1, +1]
    signals_df = pd.DataFrame({
        "rsi": rsi_sig,
        "ema": ema_sig,
        "macd": macd_sig,
        "roc": roc_sig,
        "cci": cci_sig,
        "mom": mom_sig,
    })
    composite = signals_df.mean(axis=1)  # среднее по 6 сигналам

    # --- Rolling-статистики composite по окнам ---
    for w in WINDOWS:
        # "Медиана предсказаний" — насколько сильно и куда смотрит консенсус
        out[f"ppx_consensus_{w}"] = composite.rolling(w).mean()

        # Разброс — неопределённость; высокий std = рынок в смене режима
        out[f"ppx_uncertainty_{w}"] = composite.rolling(w).std()

        # Доля "бычьих" баров (composite > 0) в окне — long/short баланс
        out[f"ppx_bull_ratio_{w}"] = (composite > 0).rolling(w).mean()

        # Дрейф консенсуса: разность short-average и long-average → смена режима
        short_w = max(w // 4, 3)
        out[f"ppx_momentum_{w}"] = (
            composite.rolling(short_w).mean() - composite.rolling(w).mean()
        )

        # Частота смены знака composite — "choppy" рынок
        sign_changes = np.sign(composite).diff().abs() / 2.0  # 0 или 1 за бар
        out[f"ppx_flip_rate_{w}"] = sign_changes.rolling(w).mean()

    # Чистка inf/nan от деления на 0
    out = out.replace([np.inf, -np.inf], np.nan)

    return out
