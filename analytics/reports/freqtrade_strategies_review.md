# Стратегии из репозитория freqtrade-strategies

## Обзор

Репозиторий [`freqtrade/freqtrade-strategies`](https://github.com/freqtrade/freqtrade-strategies) содержит примеры стратегий для Freqtrade. Ниже представлена сводка по основным стратегиям.

---

## Таблица стратегий

### Основные стратегии (корневая папка)

| Стратегия | Описание | Индикаторы | Timeframe | Stoploss | Особенности |
|-----------|----------|------------|-----------|----------|-------------|
| **Bandtastic** | Стратегия на основе Bollinger Bands | RSI, MFI, EMA, BB (4 уровня) | 15m | -0.345 | Trailing stop (0.01/0.058), гибкие параметры для входа/выхода |
| **BreakEven** | Стратегия для закрытия позиций в безубыток | Нет | 5m | -0.05 | Управление через ROI, закрывает прибыльные сделки |
| **CustomStoplossWithPSAR** | Демонстрация кастомного стопа на основе PSAR | SAR | 1h | -0.2 | **Кастомный стопloss на основе SAR** |
| **FixedRiskRewardLoss** | Фиксированное Risk/Reward соотношение | ATR | - | -0.9 | **Кастомный стоп: ATR-based с risk/reward 3.5, break-even** |
| **MultiMa** | Мульти-MA (TEMA) стратегия | TEMA | 4h | -0.345 | Пересечение множественных TEMA |
| **Supertrend** | Стратегия на основе Supertrend | Supertrend | - | - | Трендовая стратегия |
| **Diamond** | Алмазная формация | - | - | - | Паттерн свечей |
| **GodStra** | - | - | - | - | - |
| **Heracles** | - | - | - | - | - |
| **HourBasedStrategy** | Стратегия по часам | - | - | - | Входы в определённое время |
| **InformativeSample** | Пример использования informative pairs | - | - | - | Обучающий пример |
| **PatternRecognition** | Распознавание паттернов | - | - | - | Свечные паттерны |
| **PowerTower** | - | - | - | - | - |
| **Strategy001-005** | Базовые примеры стратегий | Разные | Разные | Разные | Обучающие примеры |
| **SwingHighToSky** | Стратегия свинговой торговли | - | - | - | Долгосрочные сделки |
| **UniversalMACD** | Универсальная MACD | MACD | - | - | Классический MACD |
| **hlhb** | Hilo London Breakout | - | - | - | Лондонский пробой |
| **mabStra** | Moving Average Bundle | MA | - | - | Набор MA |
| **multi_tf** | Multi Timeframe | Множественные TF | - | - | Мульти-таймфрейм |

### Папка berlinguyinca (27 стратегий)

| Стратегия | Описание | Индикаторы |
|-----------|----------|------------|
| ADXMomentum | Momentum на основе ADX | ADX |
| ASDTSRockwellTrading | Стратегия Rockwell | - |
| AdxSmas | ADX + SMA | ADX, SMA |
| AverageStrategy | Средних значений | MA |
| AwesomeMacd | AO + MACD | Awesome Oscillator, MACD |
| BbandRsi | BB + RSI | Bollinger Bands, RSI |
| BinHV27/HV45 | Бинарные сигналы | HV |
| CCIStrategy | Commodity Channel Index | CCI |
| CMCWinner | - | - |
| ClucMay72018 | Cluster | - |
| CofiBitStrategy | - | - |
| CombinedBinHAndCluc | Комбинированная | - |
| DoesNothingStrategy | Пустая стратегия | - |
| EMASkipPump | EMA с фильтром | EMA |
| Low_BB | Боллинджер у_LOW | BB |
| MACDStrategy / MACDStrategy_crossed | MACD | MACD |
| MultiRSI | Несколько RSI | RSI |
| Quickie | Быстрая скальпинг | - |
| ReinforcedAverageStrategy | Усиленная средняя | MA |
| ReinforcedQuickie | Усиленный Quickie | - |
| ReinforcedSmoothScalp | Скальпинг | - |
| Scalp | Скальпинг | - |
| Simple | Простая | - |
| SmoothOperator | Сглаживание | - |
| SmoothScalp | Скальп | - |
| TDSequentialStrategy | TD Sequential | TD Sequential |
| TechnicalExampleStrategy | Технический пример | - |

### Папка futures (8 стратегий)

| Стратегия | Описание | Тип |
|-----------|----------|-----|
| FAdxSmaStrategy | ADX + SMA для фьючерсов | Futures |
| FOttStrategy | OTT для фьючерсов | Futures |
| FReinforcedStrategy | Усиленная для фьючерсов | Futures |
| FSampleStrategy | Пример для фьючерсов | Futures |
| FSupertrendStrategy | Supertrend для фьючерсов | Futures |
| TrendFollowingStrategy | Следование тренду | Futures |
| VolatilitySystem | Волатильность | Futures |

---

## Типы стопов в стратегиях Freqtrade

### 1. Стандартный Stoploss (stoploss)

Простое процентное значение:
```python
stoploss = -0.345  # -34.5%
```

**Стратегии**: Bandtastic, MultiMa, BreakEven, CustomStoplossWithPSAR

### 2. Trailing Stop

```python
trailing_stop = True
trailing_stop_positive = 0.01      # 1% профита
trailing_stop_positive_offset = 0.058 # 5.8% смещение
trailing_only_offset_is_reached = False
```

**Стратегии**: Bandtastic

### 3. Кастомный Stoploss (use_custom_stoploss = True)

Это метод `custom_stoploss()` в классе стратегии.

#### 3.1. CustomStoplossWithPSAR - Стоп по PSAR (_PARABOLIC SAR)

```python
use_custom_stoploss = True

def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
    # Получаем последнее значение SAR из свечи
    relative_sl = last_candle['sar']
    # Вычисляем новый стоп относительно текущей цены
    new_stoploss = (current_rate - relative_sl) / current_rate
    return new_stoploss - 1
```

**Особенность**: Стоп следует за ценой, используя индикатор PSAR. Когда цена опускается ниже PSAR - срабатывает стоп.

#### 3.2. FixedRiskRewardLoss - ATR-based + Risk/Reward

```python
use_custom_stoploss = True
custom_info = {
    'risk_reward_ratio': 3.5,        # R:R = 1:3.5
    'set_to_break_even_at_profit': 1, # Выход в безубыток при 1x риска
}

def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
    # Начальный стоп: close - ATR*2
    initial_sl_abs = open_df['stoploss_rate']
    initial_sl = initial_sl_abs / current_rate - 1
    
    # Risk/Reward
    risk_distance = trade.open_rate - initial_sl_abs
    reward_distance = risk_distance * self.custom_info['risk_reward_ratio']
    take_profit_price_abs = trade.open_rate + reward_distance
    take_profit_pct = take_profit_price_abs / trade.open_rate - 1
    
    # Break-even
    break_even_profit_pct = ...
    break_even_sl = (trade.open_rate * (1 + fee_open + fee_close) / current_rate) - 1
    
    # Логика:
    # 1. Если profit < break-even → initial_sl
    # 2. Если profit >= break-even → break_even_sl  
    # 3. Если profit >= take_profit_pct → takeprofit_sl
```

### 4. ROI (minimal_roi)

```python
minimal_roi = {
    "0": 0.162,    # Сразу 16.2%
    "69": 0.097,  # Через 69 свечей
    "229": 0.061, # Через 229 свечей
    "566": 0      # После 566 - без ограничений
}
```

---

## Кастомные стопы под High/Low свечи

### Как реализовать стоп под High/Low текущей или предыдущей свечи:

```python
class HighLowStopStrategy(IStrategy):
    use_custom_stoploss = True
    
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # Добавляем high/low предыдущей свечи
        dataframe['prev_low'] = dataframe['low'].shift(1)
        dataframe['prev_high'] = dataframe['high'].shift(1)
        return dataframe
    
    def custom_stoploss(self, pair, trade, current_time, current_rate, current_profit, **kwargs) -> float:
        """
        Кастомный стопloss на основе Low предыдущей свечи
        """
        if self.dp:
            dataframe, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
            last_candle = dataframe.iloc[-1].squeeze()
            
            # Стоп под low предыдущей свечи
            prev_low = last_candle['prev_low']
            
            if prev_low is not None:
                # Вычисляем относительный стоп
                new_stoploss = (current_rate - prev_low) / current_rate
                return new_stoploss - 1
        
        return -1  # Используем стандартный стоп
```

### Другие варианты:

```python
# Стоп под low текущей свечи (intra-bar)
current_low = last_candle['low']

# Стоп под low последних N свечей
rolling_low = dataframe['low'].rolling(window=5).min().iloc[-1]

# Стоп под локальный минимум (atr-based)
atr = last_catr['atr']
atr_stop = current_rate - (atr * 2)
new_stoploss = (current_rate - atr_stop) / current_rate
```

---

## Результаты бэктестирования

Тестирование проводилось на:
- **Пара**: BTC/USDT:USDT
- **Период**: 01.09.2025 - 01.03.2026 (6 месяцев)
- **Начальный баланс**: 10000 USDT
- **Режим**: Futures (isolated margin)

| Стратегия | Timeframe | Сделок | Avg Profit % | Tot Profit USDT | Tot Profit % | Avg Duration | Win% | Drawdown |
|-----------|-----------|--------|--------------|-----------------|--------------|--------------|------|----------|
| Bandtastic | 15m | 316 | -0.24 | -424.21 | -4.24% | 8:29:00 | 55.4% | 478.22 USDT (4.77%) |
| BreakEven | 5m | 0 | 0 | 0 | 0% | - | 0% | 0 USDT (0%) |
| CustomStoplossWithPSAR | 1h | 9 | -6.00 | -314.74 | -3.15% | 20д 1:40 | 11.1% | 343.26 USDT (3.43%) |
| FixedRiskRewardLoss | 1h | 9 | -6.00 | -314.74 | -3.15% | 20д 1:40 | 11.1% | 343.26 USDT (3.43%) |
| MultiMa | 4h | 18 | -0.05 | 1.10 | 0.01% | 2д 16:27 | 50.0% | 78.15 USDT (0.78%) |

### Анализ результатов:

1. **Bandtastic** (316 сделок): Убыток -4.24%. Высокая волатильность рынка BTC (падение -39%) не позволила стратегии показать прибыль. 55.4% Win Rate.

2. **BreakEven** (0 сделок): Служебная стратегия для закрытия позиций. Не генерирует сигналы входа.

3. **CustomStoplossWithPSAR** (9 сделок): Убыток -3.15%. Стратегия на основе PSAR дала только 1 прибыльную сделку из 9.

4. **FixedRiskRewardLoss** (9 сделок): Убыток -3.15%. Те же 9 сделок, что и CustomStoplossWithPSAR (вероятно, из-за одинаковых входов).

5. **MultiMa** (18 сделок): Практически безубыточно +0.01%. Лучший результат по Drawdown (0.78%).

### Выводы

1. **В репозитории ~50+ стратегий** различных типов
2. **Типы стопов**:
   - Стандартный `stoploss` - простой процент
   - Trailing stop - динамический стоп
   - `custom_stoploss()` - полный контроль над логикой стопа
3. **Кастомные стопы под High/Low**:
   - `CustomStoplossWithPSAR` - использует PSAR (аналог динамического high/low)
   - `FixedRiskRewardLoss` - использует ATR (не High/Low напрямую, но адаптивный)
   - Для стопа под High/Low свечи нужно реализовать свой `custom_stoploss()` метод

---

*Источник: https://github.com/freqtrade/freqtrade-strategies*
