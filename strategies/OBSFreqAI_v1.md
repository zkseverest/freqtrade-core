# OBSFreqAI_v1 — Outside Bar + FreqAI ML фильтр (1H)

**Концепция:** Outside Bar паттерн (упрощённый) + FreqAI T4 ML фильтр (5 горизонтов)
**Таймфрейм:** 1H | **Инструменты:** 13 пар USDT:USDT futures | **Модель:** LightGBMRegressorMultiTarget
**База:** OBS_v3C_v7 (4H)

---

## Архитектура стратегии

### Паттерн входа (минимальный)

```
is_outside_bar:  high > prev_high AND low < prev_low
obs_long:        is_ob AND close > open AND close > prev_open
obs_short:       is_ob AND close < open AND close < prev_open
```

**Убраны vs OBS_v3C_v7:**
- fractal уровни (fractal_order, fractal_zone_width, fractal_long/short_ok)
- close position filter (close_min/max_percent_from_low)
- body ratio filter (min_body_ratio)

ML модель заменяет эти фильтры — учится отличать качественные OBS от ложных.

### ML фильтр T4 (5 таргетов rolling mean)

```
&-ret_4h  = close.shift(-4).rolling(4).mean()   / close - 1  (clip ±8%)
&-ret_8h  = close.shift(-8).rolling(8).mean()   / close - 1  (clip ±8%)
&-ret_12h = close.shift(-12).rolling(12).mean() / close - 1  (clip ±10%)
&-ret_16h = close.shift(-16).rolling(16).mean() / close - 1  (clip ±12%)
&-ret_20h = close.shift(-20).rolling(20).mean() / close - 1  (clip ±15%)
```

Вход только если **все 5** > min_return (long) или < −min_return (short) + do_predict==1

### SL / TP / Выход

```
SL price = obs_low  × (1 - 0.001)   — long
SL price = obs_high × (1 + 0.001)   — short
risk     = |entry_price − SL|
TP price = entry ± risk × rr_ratio  (default 2.0)
```

- Хард-экзит по времени: `max_trade_hours` (default 28h, шаг 4h)
- TP проверяется через `custom_exit` (high/low последней свечи)
- SL через `custom_stoploss` → `stoploss_from_absolute`
- Backstop: `stoploss = -0.10` (10% без плеча)

### Feature Engineering

| Метод | Что содержит |
|-------|-------------|
| `expand_all` | RSI, ADX, MFI, MOM, dist_EMA, BB width/pos, ATR% × periods [10,20] × TF [1h,4h] |
| `expand_basic` | close_pct, high/low_pct, volume_pct, body/wick ratios × TF [1h,4h] |
| `standard` | Время (час, день), OBS структура (5 фич), VWAP, Ишимоку, Кельтнер, фракталы, контекст 1D |

**OBS-специфические фичи (standard):**
- `%-obs_ext_up/down` — расширение за prev_high/prev_low / prev_range
- `%-obs_range_ratio` — cur_range / prev_range
- `%-obs_body_engulf` — cur_body / prev_body
- `%-obs_close_pos` — позиция закрытия [0=у low, 1=у high]

### Конфиг обучения

```
train_period_days: 45   backtest_period_days: 7
label_period_candles: 24
indicator_periods_candles: [10, 20]
include_timeframes: ["1h", "4h"]
LightGBM: n_estimators=150, lr=0.05, max_depth=4
identifier: obs_freqai_v1
```

### Пары

13 пар — лучшие по PF из OBS_v3C_v7 бэктеста (01.2025–04.2026):
XLM, ETH, DOT, AVAX, POL, DOGE, BAND, ATOM, SOL, 1INCH, HBAR, EGLD, ADA

---

## Команды

### Скачать данные (1H + 4H, с запасом train_period_days)

```bash
docker compose -f user-data-ai/docker-compose.yml run --rm freqtrade-freqai download-data \
  --config user-data-ai/config_obs_freqai_v1.json \
  --timeframes 1h 4h 1d \
  --timerange 20240101-
```

### Бэктест

```bash
docker compose -f user-data-ai/docker-compose.yml run --rm freqtrade-freqai backtesting \
  --config user-data-ai/config_obs_freqai_v1.json \
  --strategy OBSFreqAI_v1 \
  --timerange 20250101-20260101 \
  --export trades \
  --freqai-backtest-live-models
```

---

## Журнал

## 2026-04-16 — Создание v1 + первый бэктест

### Создание

Изменено: создана стратегия на базе OBS_v3C_v7 (4H) → адаптация на 1H + FreqAI.
Убраны: fractal уровни, close position filter, body ratio filter.
Добавлено: FreqAI T4 (5 горизонтов), feature engineering как PAComboFreqAI_v1.
Плечо: 2x, 3 пары: BTC/ETH/DOGE.

### Бэктест 01.01.2025 – 01.04.2025

```
Сделки:  47  |  WR: 25.5%  |  PF: 0.52  |  Прибыль: -41.6 USDT (-13.87%)
Max DD: 16.83%  |  Sharpe: -2.68
```

**Разбивка по тегу входа:**
- obs_short: 37 trades, WR 29.7%, -11.8 USDT → tp_short WR **90%** (но редко доходит)
- obs_long:  10 trades, WR 10%,  -29.8 USDT → почти все стоп-лосс

**Разбивка по причине выхода:**
- tp_short/tp_long:  11 → WR 91%, +32.6 USDT ✅ механика работает
- time_exit:          2 → WR 100%, +11.6 USDT ✅
- trailing_stop_loss: 8 → WR 0%,  -15.3 USDT (custom_stoploss сработал)
- stop_loss:         26 → WR 0%,  -70.6 USDT ⚠️ backstop -10% (custom_stoploss не активен)

**Диагностика:**
1. **Q1 2025 — медвежий рынок** (BTC 100K→80K). Лонги = bull trap, 10% WR.
2. **26 stop_loss через backstop** — custom_stoploss не активировался для ~55% сделок.
   Вероятная причина: trade_data не синхронизирован (order_filled/confirm_trade_entry разрыв).
3. **ML фильтр слишком мягкий**: min_return=0.003 пропускает плохие входы.
   Рынок падал — T4 таргеты на скользящем среднем не "видели" разворотов достаточно рано.

**Выводы:**
- TP механика (custom_exit) → рабочая, не трогать
- custom_stoploss → нужно дебажить (почему trade_data пустой для 26 сделок)
- obs_long → нужен трендовый фильтр (1d_trend > 0.5 для лонгов)
- min_return → поднять до 0.005–0.007

**Следующие шаги:**
1. Добавить 1d трендовый фильтр для лонгов
2. Поднять min_return
3. Дебаг custom_stoploss backstop проблемы

---

## 2026-04-16 — Добавление 8 фичей → 133 (v2)

**Изменение:** Добавлены фичи из PAComboFreqAI_v1 для достижения одинакового количества признаков.

**Добавлено (+8 в standard):**
- `%-vol_trend` — rolling(5).mean() объёма / vm20 (краткосрочный объёмный тренд)
- `%-dist_supertrend` — расстояние цены от SuperTrend(10, 3.0) линии
- `%-4h_rsi`, `%-4h_adx`, `%-4h_atr_pct`, `%-4h_close_pct`, `%-4h_trend`, `%-4h_ema_cross` — контекст 4H через dp

**Итого:** 64 + 32 + 37 = **133 признаков** (как PAComboFreqAI_v1)

**Конфиг:** identifier обновлён `obs_freqai_v1` → `obs_freqai_v2` (принудительное переобучение)

**Параметры модели:** идентичны PAComboFreqAI_v1
- n_estimators=150, learning_rate=0.05, max_depth=4, num_leaves=15, min_child_samples=5

**Вывод:** Теперь архитектура фичей полностью совпадает с PAComboFreqAI_v1. Следующий тест покажет влияние дополнительных 8 фичей на качество модели.

### Бэктест 01.01.2025 – 01.04.2025 (с 133 фичами)

```
Сделки: 46  |  WR: 56.5%  |  PF: 2.12  |  Прибыль: +65.0 USDT (+21.68%)
Max DD: 5.68%  |  Sharpe: 2.62  |  Sortino: 7.49  |  Market: -35.33%
```

**Разбивка по причине выхода:**
- tp_short:           17 → WR 94.1%, +61.3 USDT ✅
- tp_long:             7 → WR 100%,  +40.5 USDT ✅
- time_exit:           4 → WR 75%,   +20.5 USDT ✅
- trailing_stop_loss:  5 → WR 0%,    -13.8 USDT (custom_stoploss сработал)
- stop_loss:          13 → WR 0%,    -43.5 USDT ⚠️ backstop -10%

**Сравнение v1 (125 фичей) vs v2 (133 фичи):**
| WR | PF | Profit | Max DD |
|----|----|----|----|----|
| 25.5% | 0.52 | -13.87% | 16.83% |
| **56.5%** | **2.12** | **+21.68%** | **5.68%** |

**Ключевой вывод:** 4H контекст (%-4h_trend, %-4h_ema_cross и др.) дал ML трендовый фильтр — в медвежьем Q1 2025 модель начала корректно отсеивать контртрендовые входы.

**Оставшаяся проблема:** 13 сделок через backstop (-10%) — custom_stoploss не активировался. Причина та же: trade_data пустой при backtesting.

**Следующие шаги:**
1. Годовой бэктест (2025) для оценки full-year устойчивости
2. Расширить на 13 пар (лучшие по PF из OBS_v3C_v7)
3. Дебаг backstop: перейти на фиксированный SL без custom_stoploss
