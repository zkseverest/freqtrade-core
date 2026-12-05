"""
Группа divergence: дивергенции цены vs RSI / MACD.
Оптимизировано для 1h TF — окна до 24 баров (= 24 часа).
Все фичи lookahead-safe (только rolling/shift с положительным сдвигом).

❌ DT-исследование 2026-06 (журнал PPRFreqAI_1h_ATR_DT.md): для таргетов fwd_sharpe и abs_return
   на PPR-барах группа = ШУМ (выжила лишь 1/5 пар в per-pair скрининге, на уровне shuffle-пола).
   В FreqAI-модель под эти таргеты НЕ добавлять. Использовалась как негативный контроль (калибровка гейта).

Три типа дивергенций:
  1. Направленная (div_dir): цена и индикатор движутся в разные стороны за N баров.
     Прямой аналог divergence_5/10 из macd_extended, но охватывает RSI и более длинные окна.

  2. Пиковая (div_bull / div_bear): классическая дивергенция.
     Медвежья — цена у верхней границы N-барового окна, индикатор при этом падает.
     Бычья    — цена у нижней границы окна, индикатор при этом растёт.
     Прокси peak-to-peak без lookahead: не ищет явные свинг-точки, но достаточно
     надёжно ловит классические ситуации за окна 10/14/20/24 часа.

  3. Корреляционная (div_corr): скользящая корреляция цены с индикатором.
     0..+1 = согласованы, 0..-1 = сильная дивергенция.

  4. Персистентность (div_persist): сколько последовательных баров подряд
     наблюдается направленная дивергенция (window=5) — мера "давления".

Индикаторы: RSI(14), RSI(21), MACD-line (12/26/9).
"""
import numpy as np
import pandas as pd
import pandas_ta as ta

GROUP = "divergence"

# Окна в барах (1 бар = 1 час на 1h TF)
_DIR_WINDOWS  = [5, 10, 20, 24]       # направленные: 5h / 10h / 20h / 1 день
_PEAK_WINDOWS = [10, 14, 20, 24]      # пиковые: включаем 14h ≈ половина дня
_CORR_WINDOWS = [10, 20, 24]          # корреляционные


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Дивергенции цены vs RSI(14), RSI(21), MACD-line."""
    out = pd.DataFrame(index=df.index)

    c = df["close"]

    # --- Вычисляем базовые индикаторы ---
    rsi14 = ta.rsi(c, length=14)
    rsi21 = ta.rsi(c, length=21)

    macd_df = ta.macd(c)
    macd_line: pd.Series | None = (
        macd_df.iloc[:, 0]
        if macd_df is not None and not macd_df.empty
        else None
    )

    indicators: dict[str, pd.Series] = {"rsi14": rsi14, "rsi21": rsi21}
    if macd_line is not None:
        indicators["macd"] = macd_line

    # === 1. Направленная дивергенция ===
    # 1.0 = расходятся, 0.0 = согласованы, NaN = нет данных
    for w in _DIR_WINDOWS:
        price_dir = np.sign(c.diff(w))
        for name, ind in indicators.items():
            ind_dir = np.sign(ind.diff(w))
            valid = price_dir.notna() & ind_dir.notna()
            diverges = (price_dir != ind_dir).astype(float)
            out[f"div_dir_{name}_{w}"] = diverges.where(valid, other=np.nan)

    # === 2. Пиковая дивергенция ===
    for w in _PEAK_WINDOWS:
        for name, ind in indicators.items():
            bull, bear = _peak_divergence(c, ind, w)
            out[f"div_bull_{name}_{w}"] = bull
            out[f"div_bear_{name}_{w}"] = bear

    # === 3. Корреляционная дивергенция ===
    # Значение < 0 = явная дивергенция (цена и индикатор уходят в разные стороны)
    for w in _CORR_WINDOWS:
        for name, ind in indicators.items():
            out[f"div_corr_{name}_{w}"] = c.rolling(w).corr(ind)

    # === 4. Персистентность ===
    # Сколько баров подряд активна направленная дивергенция (окно 5h как триггер)
    for name in indicators:
        col = f"div_dir_{name}_5"
        if col in out:
            out[f"div_persist_{name}"] = _consecutive_bars(out[col])

    return out


def _peak_divergence(
    price: pd.Series,
    indicator: pd.Series,
    window: int,
) -> tuple[pd.Series, pd.Series]:
    """
    Пиковая дивергенция на скользящем окне.

    Медвежья: цена в верхних 20% диапазона последних `window` баров
              И индикатор ниже, чем `window` баров назад.
    Бычья:    цена в нижних 20% диапазона последних `window` баров
              И индикатор выше, чем `window` баров назад.
    """
    q_high = price.rolling(window).quantile(0.80)
    q_low  = price.rolling(window).quantile(0.20)
    ind_chg = indicator.diff(window)

    valid = q_high.notna() & q_low.notna() & ind_chg.notna()

    bear = ((price >= q_high) & (ind_chg < 0)).astype(float).where(valid, other=np.nan)
    bull = ((price <= q_low)  & (ind_chg > 0)).astype(float).where(valid, other=np.nan)
    return bull, bear


def _consecutive_bars(flag: pd.Series) -> pd.Series:
    """
    Количество последовательных баров с активной дивергенцией (flag == 1.0).
    Сброс в 0 при каждом флаге != 1.
    """
    # Группы последовательных одинаковых значений
    group_id = (flag.fillna(0) != flag.fillna(0).shift()).cumsum()
    # Порядковый номер внутри группы (0-based) + 1
    count = flag.groupby(group_id).cumcount() + 1
    # Обнуляем там где flag != 1 (включая NaN → 0)
    return (count * (flag.fillna(0) == 1.0)).astype(float)
