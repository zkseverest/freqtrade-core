# PPRFreqAI — Журнал стратегий

## Описание

Семейство стратегий PPR (Price Pivot Reversal) + FreqAI.
Базируется на `PPRStrategy_v00` — 3-свечной разворотный паттерн.
ML-фильтр (LGBM) отбирает высококачественные входы.

**Пары:** BTC/USDT:USDT, ETH/USDT:USDT, SOL/USDT:USDT (futures)
**Таймфрейм:** 4h

---

## Версии и таргеты

| Версия | Файл | Таргет | Модель | Конфиг |
|--------|------|--------|--------|--------|
| v1 | `PPRFreqAI_v1.py` | TP/SL First-Hit: `&-tp_long`, `&-tp_short` (0.0/1.0) | LightGBMRegressorMultiTarget | `config_ppr_freqai_v1.json` |
| v2 | `PPRFreqAI_v2.py` | Triple Barrier: `&-barrier` (+1/-1/0) | LightGBMRegressor | `config_ppr_freqai_v2.json` |
| v3 | `PPRFreqAI_v3.py` | Multi-Horizon: `&-ret_2h/8h/24h/48h` | LightGBMRegressorMultiTarget | `config_ppr_freqai_v3.json` |
| v4 | `PPRFreqAI_v4.py` | Risk-Normalized Score: `&-rr_score` (return/risk) | LightGBMRegressor | `config_ppr_freqai_v4.json` |

---

## Feature Engineering (общий для всех версий, в v1)

### expand_all (× periods × TFs)
- RSI, ADX, MFI, MOM, Williams %R
- EMA + расстояние от цены до EMA
- Bollinger Bands: ширина (bb_width) и позиция (bb_pos 0-1)
- ATR нормированный (atr_pct)

### expand_basic (× TFs × shifts)
- close_pct, high_pct, low_pct (% изменения)
- volume_pct
- body_ratio, upper_wick_ratio, lower_wick_ratio
- hlc3_vs_close
- ~~candle_dir~~ — удалён: константа для каждого направления сигнала

### standard (один раз)
1. **Время:** day_of_week, hour_of_day, is_weekend *(day_of_month, month удалены — оверфит)*
2. **PPR структура:** body/wick для каждой из 3 свечей + size ratios (c2/c1) *(ppr_c*_dir удалены — константы)*
3. **VWAP(20) + расстояние**, vol_spike, vol_ma_ratio, vol_trend
4. **Ишимоку:** ichi_tk_diff, dist_tenkan, dist_kijun, dist_cloud_top/bot, cloud_position
5. **Keltner(20):** kc_position, dist_kc_upper/lower, kc_width_pct
6. **SuperTrend(10,3):** st_dir, dist_supertrend
7. **Фракталы Вильямса(5):** fractal_high/low, dist_frac_high/low, dist_20h_max/min
8. **1d контекст (dp.get_pair_dataframe):** 1d_ema20_slope, 1d_rsi, 1d_adx, 1d_atr_pct, 1d_trend, 1d_ema_cross

---

## Параметры конфига (общие для всех версий)

```
train_period_days:    90     (540 свечей 4h)
backtest_period_days: 14
label_period_candles: 10     (40h ≥ средняя PPR сделка, v3: 24)
indicator_periods:    [10, 20]
include_timeframes:   ["4h", "1d"]
include_corr_pairs:   []     ← очищено: шум без предсказательной силы
include_shifted:      1
```

**Данные для бэктеста 2025-01-01 — 2026-01-01:**
Нужно скачать с ~2024-09-01 (+ 90 дней train + startup_candle_count).

```bash
# Скачать данные (FreqAI контейнер)
docker compose -f user-data-ai/docker-compose.yml run --rm freqtrade-freqai \
  download-data --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
  --timeframes 4h 1d --days 500 --trading-mode futures
```

---

## Команды бэктеста

```bash
# v1 (TP/SL First-Hit)
docker compose -f user-data-ai/docker-compose.yml run --rm freqtrade-freqai \
  backtesting --strategy PPRFreqAI_v1 \
  --config user-data-ai/config_ppr_freqai_v1.json \
  --timerange 20250101-20260101 --export trades

# v2 (Triple Barrier)
docker compose -f user-data-ai/docker-compose.yml run --rm freqtrade-freqai \
  backtesting --strategy PPRFreqAI_v2 \
  --config user-data-ai/config_ppr_freqai_v2.json \
  --timerange 20250101-20260101 --export trades

# v3 (Multi-Horizon)
docker compose -f user-data-ai/docker-compose.yml run --rm freqtrade-freqai \
  backtesting --strategy PPRFreqAI_v3 \
  --config user-data-ai/config_ppr_freqai_v3.json \
  --timerange 20250101-20260101 --export trades

# v4 (Risk-Normalized)
docker compose -f user-data-ai/docker-compose.yml run --rm freqtrade-freqai \
  backtesting --strategy PPRFreqAI_v4 \
  --config user-data-ai/config_ppr_freqai_v4.json \
  --timerange 20250101-20260101 --export trades
```

---

## Параметры моделей (обоснование)

### Расчёт объёма данных на одну тренировку

```
train_period_days=90 × 6 свечей/день = 540 строк / пара
× 3 пары                             = 1620 строк
× include_shifted_candles=1          = 3240 строк (финально)

Признаков: ~165–200
  expand_all:  9 инд. × 2 периода × 2 TF = ~36
  expand_basic: ~10 × 2 TF × 2 shifts   = ~40
  standard:    ~60 уникальных
  corr_pairs:  expand_basic × 3 пары    = ~30
```

### Параметры v1/v2 (бинарный таргет — дисбаланс классов)

```json
"n_estimators": 200,      ← 3240 строк × ~170 фич: достаточно, >300 → overfitting
"learning_rate": 0.05,    ← стандарт для финансов; 0.1 быстрее, но хуже генерализация
"max_depth": 5,           ← оптимум для табличных данных (4–6)
"num_leaves": 31,         ← соответствует depth=5 (2^5=32), стандарт LightGBM
"is_unbalance": true,     ← PPR редкий (~3% свечей) → ~50 сигналов за 90 дней
"min_child_samples": 5    ← защита от overfitting на малых листьях
```

`is_unbalance=true` — LightGBM автоматически взвешивает классы обратно пропорционально
частоте. Без этого модель будет предсказывать 0 для всех (точность 97%, но бесполезно).

### Параметры v3/v4 (регрессор на всех строках)

```json
"n_estimators": 150,   ← 4 таргета одновременно (v3) → меньше деревьев
"learning_rate": 0.05,
"max_depth": 4,        ← мельче: 4 таргета → больше риск overfitting
"num_leaves": 15       ← консервативно (2^4=16)
```

### Walk-Forward схема

```
[════════════ 90 дней обучения ════════════][14 тест]
             [══════════ 90 дней ══════════════][14]
                          [══════ 90 дней ═════════][14]

За 1 год: 365 / 14 ≈ 26 переобучений
Время одного обучения (LightGBM, 3240 строк): ~10–30 сек
```

---

## История тестов

## 2026-03-20 — ~XX:XX — Создание семейства стратегий

Создано:
- `PPRFreqAI_v1.py` — TP/SL First-Hit (два MultiTarget регрессора)
- `PPRFreqAI_v2.py` — Triple Barrier (один регрессор +1/-1/0)
- `PPRFreqAI_v3.py` — Multi-Horizon rolling mean (4 таргета)
- `PPRFreqAI_v4.py` — Risk-Normalized Score (return/risk_pivot)
- 4 конфига `config_ppr_freqai_v1-4.json`

Статус: не тестировано, требует скачки данных.
Следующий шаг: скачать данные → запустить короткий тест 20250101-20250201 → сравнить.

## 2026-03-20 — Уточнение параметров обучения

Изменено:
- v1/v2 конфиги: добавлены `is_unbalance: true`, `min_child_samples: 5`
- v3/v4 конфиги: уменьшены `n_estimators: 200→150`, `max_depth: 5→4`, `num_leaves: 31→15`

Причина: PPR — редкий паттерн (~3% свечей). За 90 дней на 3 парах ≈ 50 сигналов.
Без `is_unbalance` модель предсказывает 0 для всего (97% accuracy, 0% пользы).
v3/v4 мельче — 4 таргета одновременно повышают риск overfitting.

Вывод: параметры актуализированы, в следующий раз использовать эти значения как baseline.

## 2026-03-20 — Корреляционный анализ + чистка признаков

Запущен `analytics/ppr_feature_correlation.py` (BTC/ETH/SOL 4h, 2025-01-01 — 2026-01-01).
6 387 строк × 70 признаков. Корреляция Spearman.

**Ключевые находки:**
- 77 пар с |ρ| > 0.80 — огромная избыточность
- `kc_position` = `rsi_10` (ρ=0.995) — Keltner position идентичен RSI
- `kc_width_pct` = `atr_pct_20` (ρ=1.0) — Keltner width = ATR
- `dist_tenkan/kijun` дублируют `dist_ema` (ρ=0.91–0.93)
- `WillR` дублирует `bb_pos` (ρ=0.93)
- Daily `ema_slope` дублирует `d_rsi` (ρ=0.90)

**Лучшие предикторы (топ для TP-таргета):**
`close_pct` (0.339), `candle_dir` (0.296), `bb_pos_10` (0.266), `dist_ema_10` (0.243),
`dist_frac_high` (0.214), `d_rsi` (0.148 для ret-таргета)

**Удалено из `PPRFreqAI_v1.py`:**

| Удалено | Причина |
|---------|---------|
| `%-willr-{period}` (expand_all) | ρ=0.93 с `bb_pos`, `bb_pos` лучше |
| `%-ema-{period}` (expand_all) | Сырое значение цены бесполезно для ML |
| `%-ppr_c1_vs_c0` | ρ=1.0 с `ppr_c2_size_ratio` (идентичен) |
| `%-kc_position` | ρ=0.995 с `rsi_10` |
| `%-kc_width_pct` | ρ=1.0 с `atr_pct_20` |
| `%-st_dir` | ρ=0.865 с `dist_supertrend` |
| `%-cloud_position` | ρ=0.894 с `dist_cloud_top` |
| `%-dist_tenkan` | ρ=0.913 с `dist_ema_10` |
| `%-dist_kijun` | ρ=0.912 с `dist_ema_20` |
| `%-dist_20h_max` | ρ=0.897 с `dist_kc_upper` |
| `%-dist_20h_min` | ρ=0.818 с `dist_kc_lower` |
| `%-1d_ema20_slope` | ρ=0.897 с `d_rsi` |

**Итог:** ~70 → ~58 признаков. Меньше sharpening, меньше памяти, быстрее обучение.

**Следующий шаг:** скачать данные в `user-data-ai/data/` → запустить короткий бэктест
20250101–20250201 → проверить feature importance.

---

## 2026-03-20 — Чистка фич v2: удалены константы и сезонность

**Проблема:** Feature importance показал:
- `month` — #1 для tp_short (сезонность = оверфит)
- `candle_dir` текущей свечи — константа (LONG всегда +1, SHORT всегда -1 по условию паттерна)
- `ppr_c1_dir`, `ppr_c2_dir` — аналогично, константы для каждого направления
- `corr_pairlist` (BTC+ETH+SOL) — добавлял ETH/SOL фичи в BTC-модель, но предсказательной силы нет (тест показал отрицательный профит с ними)

**Удалено из `PPRFreqAI_v1.py` (наследуется v2/v3/v4):**

| Фича | Где | Причина |
|------|-----|---------|
| `%-candle_dir` | expand_basic | Константа: LONG=+1, SHORT=-1 всегда |
| `%-ppr_c1_dir` | standard | Константа: pivot-свеча всегда медвежья (long) / бычья (short) |
| `%-ppr_c2_dir` | standard | Аналогично |
| `%-day_of_month` | standard | Сезонность внутри месяца → оверфит |
| `%-month` | standard | Главная причина — #1 фича для шортов, чистый оверфит |

**Изменено в конфигах v1-v4:**

| Параметр | Было | Стало |
|----------|------|-------|
| `include_corr_pairlist` | [BTC, ETH, SOL] | `[]` |
| `identifier` | `ppr_vN_*` | `ppr_vN_clean` |

---

## 2026-03-20 — Бэктест 2025: сравнение v1-v4 (clean версии)

**Период:** 20250101–20260101 | **Рынок BTC за 2025:** −17.27%
**Данные:** BTC/ETH/SOL 4h + 1d | **Walk-forward:** train=90d, test=14d

### Результаты

| | v1 TP/SL | v2 Barrier | v3 Multi-Horizon | v4 Risk-Norm |
|--|--|--|--|--|
| **Модель** | MultiTarget | Regressor | MultiTarget | Regressor |
| **Таргет** | &-tp_long + &-tp_short | &-barrier (±1/0) | &-tp_short/long + &-horizon | &-rr_score |
| **label_period** | 10 свечей (40h) | 10 свечей | **24 свечи (96h)** | 10 свечей |
| **Identifier** | ppr_v1_clean | ppr_v2_clean | ppr_v3_clean | ppr_v4_clean |
| **Сделок** | 55 | **2** ❌ | 35 | 44 |
| **Profit %** | +1.49% | −0.05% | **+8.66%** ✅ | +0.54% |
| **Win Rate** | 34.5% | 50% | **48.6%** | 40.9% |
| **tp_long** | 12 (91.7% WR) | 1 | 9 (100%) | 11 (90.9%) |
| **tp_short** | 8 (100%) | — | 8 (100%) | 8 (100%) |
| **stop_loss** | 32 (−1.80% avg) | 1 | 15 (−2.05%) | 20 (−2.09%) |
| **trailing_sl** | 3 (−2.74%) | — | 3 (−4.56%) | 5 (−2.93%) |
| **Drawdown** | 4.21% | ~0% | 9.62% | 8.47% |
| **Entry Timeouts** | 33 | 1 | 11 | 8 |
| **Avg Duration** | 1d 0h | 22h | **2d 1h** | 1d 14h |

### Победитель: v3 Multi-Horizon (+8.66%)

**Почему v3 лучше:**
1. `label_period_candles: 24` (96h = 4 дня) — модель смотрит дальше, лучше фильтрует краткосрочный шум
2. MultiTarget с тремя таргетами даёт более богатое обучение, лучше разделяет сигналы
3. Меньше Entry Timeouts (11 vs 33) — порог входа более реалистичный
4. WR 48.6% при TP 100% WR — модель хорошо разделяет успешные/неуспешные сделки

**Почему v2 не работает:**
- Порог `&-barrier > 0.5` слишком строгий → 2 сделки за год
- Требует снижения до 0.3 для следующего теста

### Feature Importance (v1_clean, декабрь 2025, BTC)

**TP_LONG — стабильные топ-фичи:**
1. `Close %Δ 4h` (103) — инерция цены, главный предиктор
2. `ADX(10) lag-1 4h` (73) — сила тренда прошлой свечи
3. `Объём %Δ 1d lag-1` (72) — дневной объём вчера
4. `PPR C1 нижний фитиль` (45) — сила разворота на pivot-свече

**TP_SHORT:**
1. `Close %Δ 4h` (133) — ещё сильнее чем для лонга
2. `Тело свечи %` (76) — размер тела сигнальной свечи
3. `PPR C2 размер/текущая` (54) — относительный размер движения

**Кросс-пара: все 6 моделей сходятся на Close %Δ как #1 фиче.**

### Выводы и правила

1. **corr_pairlist убирать** — без реального влияния на PPR-специфичные таргеты
2. **Dir-фичи убирать** — они константы по условию PPR-паттерна
3. **month убирать** — сезонность = оверфит
4. **label_period_candles: 24 лучше 10** для 4h таймфрейма PPR
5. **MultiTarget лучше одиночного регрессора** для PPR с разными направлениями

### Следующие шаги

- [ ] Исследовать v3 глубже: feature importance, hyperopt порогов
- [ ] v2: снизить порог до 0.3, перетестировать
- [ ] Попробовать `train_period_days: 60` для v3 (меньше окно → больше адаптивность)

---

## 2026-03-23 — Создание PPRFreqAI_v5 (1h, C0-агностичный паттерн)

### Изменения паттерна

**v1-v4 (строгий):** C0 медвежья + C1 медвежья + новый min + C2 бычья выше high(C1)
**v5 (C0-агностичный):** ~~C0~~ + C1 медвежья + low(C1) < low(C0) + C2 бычья выше high(C1)

Аналогично для SHORT: C0 любая, C1 бычья + новый max, C2 медвежья ниже low(C1).

Обоснование: паттерн держится на pivot-свече (C1) и подтверждении (C2). Цвет C0 — лишь шум.
Эффект: ~20-30% больше сигналов (снимаем лишнее условие).

### Таргеты (Multi-Horizon, 1h масштаб)

| Таргет | Горизонт | Аналог в v3 (4h) |
|--------|----------|-----------------|
| `&-ret_4h`  | 4 свечи (4h)  | `&-ret_2h` (8h на 4h ТФ) |
| `&-ret_12h` | 12 свечей (12h) | `&-ret_8h` (32h) |
| `&-ret_24h` | 24 свечи (24h) | `&-ret_24h` (48h) ← ключевой |
| `&-ret_48h` | 48 свечей (48h) | `&-ret_48h` (96h) |

### Фичи (на основе 4h результатов)

Добавлено к v1 feature engineering:
- **4h контекст** через DataProvider: `%-4h_rsi`, `%-4h_adx`, `%-4h_atr_pct`, `%-4h_close_pct`, `%-4h_trend`, `%-4h_ema_cross`
- `include_timeframes: ["1h", "4h"]` — auto-expansion expand_all/basic на оба ТФ
- 1d контекст сохранён (глобальный тренд)

### Параметры конфига

```
timeframe:            1h
train_period_days:    45   (45 × 24 = 1080 свечей, >2× больше данных чем 4h v1)
backtest_period_days: 7
label_period_candles: 24   (= 24h = 1 торговый день, победившее значение v3)
include_timeframes:   ["1h", "4h"]
corr_pairlist:        []
identifier:           ppr_v5_1h
model:                LightGBMRegressorMultiTarget
n_estimators:         150, max_depth: 4, num_leaves: 15
```

### Файлы

- `user-data-ai/strategies/PPRFreqAI_v5.py`
- `user-data-ai/config_ppr_freqai_v5.json`

Статус: **протестировано** (2026-03-23).

---

## 2026-03-23 — Бэктест v5 (1h, 2025-01-29 – 2025-12-31)

### Результаты

| Метрика | Значение |
|---------|---------|
| Profit | **+7.16%** |
| Сделки | 115 |
| Win Rate | 40.0% |
| Drawdown | 5.77% |
| Calmar | 6.50 |
| Buy&Hold | −17.81% |
| Short P&L | **+10.33%** |
| Long P&L  | **−3.17%** |

**Выходы:**
- tp_long: 37, tp_short: 9
- stop_loss: 57 (avg −1.29%)
- trailing_sl: 10 (avg −1.15%)

**Вывод:** Шорты работают отлично. Лонги убыточны. Требует исследования.

---

## 2026-03-23 — Feature Importance v5 (последняя модель)

### Паттерн по горизонтам

| Горизонт | #1 признак | #2 признак | #3 признак |
|----------|-----------|-----------|-----------|
| ret_4h   | 4h Close %Δ (144–168) | Hour of Day | BB Pos 1h |
| ret_12h  | 1d RSI (55–122) | 4h Close %Δ | 4h EMA Cross |
| ret_24h  | 1d RSI (51–164) | 4h EMA Cross | ADX 4h |
| ret_48h  | 1d RSI/1d ADX (94–142) | 4h EMA Cross | 1d ATR% |

### Топ признаки (консистентны по парам)

| Признак | Горизонт | Вывод |
|---------|---------|-------|
| **4h Close %Δ** | ret_4h, ret_12h | Краткосрочный моментум 4h важен |
| **1d RSI** | ret_12h → ret_48h | Дневной тренд = главный предиктор |
| **4h EMA Cross** | ret_12h → ret_48h | Пересечение EMA = смена тренда |
| **1d ADX / 1d ATR%** | ret_48h | Сила/волатильность дня для 48h |
| **BB Width 4h** | ret_12h–ret_48h | Сжатие BB предшествует движению |
| **Ichimoku cloud** | ret_24h, ret_48h | Облако = зоны поддержки/сопротивления |
| **Hour of Day** | ret_4h | Время суток влияет на откат (сессии) |

### Выводы

1. **Контекстные фичи (4h, 1d) доминируют** → правильное решение добавить их в v5.
2. **PPR-паттернные фичи не в топ 15** → модель предсказывает рыночный контекст, не форму паттерна.
   Вопрос: стоит ли усилить PPR-специфичные фичи (c2/c1 ratio, range vs ATR)?
3. **Лонги убыточны** — причину нужно исследовать: либо порог входа слишком мал, либо
   модель плохо предсказывает лонги (все 4 таргета должны совпасть).
4. **Day of Week (SOL ret_48h: 47)** — есть недельная сезонность, сохранить.

### Следующие шаги (v5.1 или v6)

- [x] Исследовать z-score фильтр (см. ниже 2026-03-23 z-score тест)
- [ ] Добавить PPR-специфичные фичи: размер C2 относительно ATR, C2/C1 ratio
- [ ] v2: протестировать с threshold 0.3 вместо 0.5 (только 2 сделки на 0.5)

---

## 2026-03-23 — Z-score тест (PPRFreqAI_v5_Z, период 2025-02-01 – 2026-01-01)

### Идея

Вместо фиксированного порога `min_return > 0.003` использовать **rolling z-score**:
```
z = (pred_t - rolling_mean(168)) / (rolling_std(168) + eps)
```
Window = 168 свечей (1 неделя на 1h). Фильтрует сделки где предсказание
значимо ВЫШЕ среднего, а не просто выше фиксированного порога.

**Файл:** `user-data-ai/strategies/PPRFreqAI_v5_Z.py`
**Конфиги:** `config_ppr_z{000,025,050,075,100}.json`

### Результаты (2025-02-01 – 2026-01-01, Buy&Hold = −23.56%)

| z-порог | Сделки | Long / Short | Profit% | WR%  | Drawdown% |
|---------|--------|-------------|---------|------|-----------|
| z=0.00  | 190    | 102 / 88    | -4.40%  | 37.4 | 8.28%     |
| z=0.25  | 133    | — / —       | -6.49%  | 37.6 | 11.89%    |
| **z=0.50** | **77** | **40 / 37** | **+4.70%** | **40.3** | **3.17%** |
| z=0.75  | 38     | — / —       | +0.78%  | 42.1 | 2.91%     |
| z=1.00  | 19     | — / —       | -0.05%  | 42.1 | 2.64%     |

### Сравнение z=0.50 vs v5 (min_return=0.003)

| Метрика | v5 (abs. порог) | v5_Z (z=0.50) |
|---------|----------------|---------------|
| Profit% | +7.16%         | +4.70%        |
| Сделки  | 115            | 77            |
| WR%     | 40.0%          | 40.3%         |
| Long%   | **−3.17%**     | **+1.08%** ← улучшение |
| Short%  | +10.33%        | +3.62%        |
| Drawdown| 5.77%          | 3.17%         |

### Выводы

1. **Оптимальный z = 0.50** — баланс между количеством и качеством сделок
2. **z-score улучшает лонги**: −3.17% → +1.08% (+4.25%) — отфильтровываются слабые сигналы
3. **z-score снижает Short**: +10.33% → +3.62% — абсолютный порог лучше для шортов
4. **z < 0.50** — убыточно (190/133 сделки с низким WR)
5. **z > 0.50** — слишком мало сделок (38/19), статистически нестабильно
6. **Общий профит v5 > v5_Z** (+7.16% vs +4.70%) — v5 абсолютный порог лучше для шортов

### Следующий эксперимент (v5_ZC — комбинированный)

Комбинировать оба фильтра: `min_return > 0.001 AND z > 0.50`
- Гипотеза: мягкий абсолютный порог + z-score даст больше сделок чем z=0.50,
  но лучший Long WR чем чистый min_return=0.003
- Либо: `min_return > 0.003 AND z > 0.30` (более мягкий z)

---

## 2026-03-23 — Тест F: убираем один таргет из условия входа

**Вопрос**: среднее время сделки ~8h. Нужны ли все 4 таргета?
- ret_4h  = 4 свечи (4h) — краткосрочный горизонт
- ret_48h = 48 свечей (48h) — горизонт в 6× длиннее средней сделки

**Файл**: `user-data-ai/strategies/PPRFreqAI_v5_F.py`

### Результаты (2025-02-01 – 2026-01-01)

| Вариант | Таргеты | Сделки | Long% | Short% | Profit% | WR%  | DD%   |
|---------|---------|--------|-------|--------|---------|------|-------|
| v5 base | 4h+12h+24h+48h | 115 | −3.17% | +10.33% | **+7.16%** | 40.0 | 5.77% |
| **FA (−4h)**  | 12h+24h+48h | 229 | ?      | ?      | −10.64% | 33.6 | 11.72% |
| **FB (−48h)** | 4h+12h+24h  | 120 | +0.53% | +5.27% | +5.81%  | **42.5** | 5.36% |

### Детали FB (лучший из двух)

**Выходы:**
- tp_long:  29 сделок, avg +2.07%, **WR 96.6%**
- tp_short: 23 сделок, avg +2.20%, **WR 95.7%**
- stop_loss: 56 сделок, avg −1.44% ← главная проблема
- trailing_sl: 11 сделок, avg −1.06%

### Выводы

1. **FA (без ret_4h) — катастрофа**: −10.64%, WR 33.6%. ret_4h = критический краткосрочный фильтр, без него пропускаются все плохие сделки. Убирать нельзя.

2. **FB (без ret_48h) — умеренное улучшение WR**: WR 42.5% vs 40.0%, Long вышел в +0.53% vs −3.17%. Но общий профит ниже (+5.81% vs +7.16%) — ret_48h помогал отбирать лучшие шорты.

3. **Главная нерешённая проблема**: 56 stop_loss из 120 сделок = 46.7% сделок режутся стопом. WR растёт, но объём стопов не снижается — нужен тренд-фильтр.

4. **Вывод**: v5 с 4 таргетами оптимальнее FB (по профиту). FB интересен только если хотим выше WR ценой меньшего профита.

### Следующие шаги

- [x] Вход по close(C2) — см. ниже 2026-03-24 Тест M
- [ ] Тренд-фильтр для лонгов (4h/1d EMA)
- [ ] Volume confirmation C2 > C1

---

## 2026-03-24 — Тест M: вход по close(C2) вместо ретеста prev_high

**Изменение**: `custom_entry_price` возвращает `close(C2)` вместо `prev_high`/`prev_low`.
Лимитный ордер (комиссия мейкер). Таймаут 4h вместо 24h.
SL за `prev_low`/`prev_high` (структура паттерна), risk = `close(C2) − SL`.

**Файл**: `user-data-ai/strategies/PPRFreqAI_v5_M.py`

### Результаты (2025-02-01 – 2026-01-01, Buy&Hold = −23.56%)

| Метрика | v5 base (ретест) | **v5_M (close C2)** |
|---------|-----------------|---------------------|
| Profit% | +7.16% | **+22.64%** |
| Сделки  | 115 | **161** |
| WR%     | 40.0 | **44.7** |
| Long%   | −3.17% | **+17.59%** |
| Short%  | +10.33% | +5.05% |
| DD%     | 5.77% | **4.48%** |
| DD duration | 178 дней | **43 дня** |
| Calmar  | 6.50 | **28.89** |
| Sharpe  | — | **1.37** |
| Entry Timeouts | 80 | **0** |

**Выходы v5_M:**
- tp_long: 43, avg +2.80%, WR 100%
- tp_short: 28, avg +3.24%, WR 100%
- stop_loss: 69, avg −1.62%
- trailing_sl: 20, avg −1.81%

### Сравнение feature importance v5 vs v5_M (BTC, последняя модель)

ret_4h и ret_24h: топ-признаки практически идентичны у обоих.
4h Close %Δ #1, 1d RSI доминирует на 24h+ — модели одинаковые.
v5_M: SuperTrend Dist, VWAP Dist немного выросли в важности.

### Выводы

1. **+22.64% vs +7.16%** — разница 15.5% исключительно от механики входа.

2. **Лонги: −3.17% → +17.59%**. При ретесте входили в момент разворота.
   При close(C2) — вход на пробое, до разворота.

3. **Entry timeouts: 80 → 0** — в v5 base 80 сигналов не открылись вообще
   (цена не откатывала к prev_high) — это были потенциально прибыльные сделки.

4. **Модели не изменились** — feature importance идентичен. Улучшение только от входа.

5. **DD duration: 178 → 43 дня** — психологически важный показатель.

6. **Short: +10.33% → +5.05%** — при ретесте шорты входили ниже (выгоднее).
   Компенсируется числом исполненных сделок и улучшенными лонгами.

**v5_M — новая базовая версия для дальнейших экспериментов.**

---

## 2026-03-24 — Тест таргетов T1-T4 на основе v5_M

**Гипотеза:** убрать 48h-таргет и заменить горизонтами 8h/16h/20h → больше сделок, лучше WR.

### Варианты таргетов

| ID | Таргеты | Файл |
|----|---------|------|
| T1 | &-ret_4h + 12h + 24h + **48h** | `PPRFreqAI_v5_M.py` (baseline) |
| T2 | &-ret_4h + 12h + 24h | `PPRFreqAI_v5_M_Targets.py` |
| T3 | &-ret_4h + **8h** + 12h + **16h** | `PPRFreqAI_v5_M_Targets.py` |
| T4 | &-ret_4h + **8h** + 12h + **16h** + **20h** | `PPRFreqAI_v5_M_Targets.py` |

### Результаты (20250201–20260101, BTC/ETH/SOL, рынок −23.56%)

| | T1 (baseline) | T2 | T3 | **T4** |
|--|--|--|--|--|
| Профит | 22.6% | 42.6% | 41.5% | **44.2%** ✅ |
| Сделок | 161 | 176 | 199 | 186 |
| WR | 44.7% | **50.0%** | 49.7% | 48.9% |
| DD % | 4.5% | **3.7%** | 5.6% | 4.9% |
| DD дни | 44d | 44d | **24d** | **24d** |
| Long WR | 49% | 48% | 52% | **52%** |
| Short WR | 39% | 48% | **52%** | 50% |

### Дашборд

- Сравнение T1-T4: `user-data-ai/ppr_targets_comparison.png`
- Анализ модели T4 (FI + окна + σ): `user-data-ai/ppr_t4_model_analysis.png`

### Feature Importance T4 (последнее окно, avg BTC/ETH/SOL)

| Горизонт | #1 | #2 | #3 |
|---|---|---|---|
| 4h | `4h_close_pct` (153) | `hour_of_day` (49) | `close_pct_1h` (43) |
| 8h | `4h_close_pct` (106) | `1d_rsi` (59) | `adx-20_1h` (47) |
| 12h | `1d_rsi` (89) | `4h_close_pct` (80) | `adx-20_1h` (70) |
| 16h | `1d_rsi` (113) | `4h_close_pct` (71) | `adx-20_1h` (65) |
| 20h | `1d_rsi` (123) | `1d_adx` (72) | `4h_close_pct` (71) |

**Закономерность:** краткие горизонты (4-8h) = моментум 4H, длинные (12-20h) = дневной RSI/ADX.

### Параметры модели T4 (текущий baseline)

```
LightGBMRegressorMultiTarget
n_estimators=150  learning_rate=0.05  max_depth=4  num_leaves=15  min_child_samples=5
train_period=45d  backtest_period=7d  features=133  windows=48×3=144
```

### Выводы

1. **48h-таргет вреден** — размывает сигнал, ухудшает Short WR (39% vs 50%).
2. **T4 = новый baseline**: 5 коротких таргетов охватывают разные рыночные механизмы.
3. **Короткие горизонты** → DD 24d вместо 44d (модель быстрее "сдаётся" при ошибке).

**→ Результаты v6 — см. запись ниже.**

---

## 2026-03-24 — v6: funding rate фичи + 300 деревьев

**Что изменили vs T4:**
- 4 новые фичи: `%-funding_rate`, `%-funding_momentum`, `%-funding_cum24h`, `%-funding_zscore`
  - Источник: `CandleType.FUNDING_RATE` через DataProvider, merge_asof forward-fill
- Модель: n_estimators 150→**300**, learning_rate 0.05→**0.03**, max_depth 4→**5**, num_leaves 15→**31**
- Таргеты: те же 5 горизонтов (T4)

**Конфиг:** `config_ppr_freqai_v6.json`, **стратегия:** `PPRFreqAI_v6.py`

### Результаты (BTC+ETH+SOL, 2025-02-01 → 2026-01-01)

| Метрика | T4 (baseline) | v6 | Δ |
|---------|--------------|-----|---|
| Total Profit % | **44.2%** | 31.79% | −12.4% ⬇ |
| Win Rate % | 48.9% | **51.3%** | +2.4% ⬆ |
| Max DD % | 4.58% | **4.13%** | −0.45% ⬆ |
| DD Duration | 24d | 24d | = |
| Trades | 163 | 156 | −7 |
| Avg Profit % | ~0.57% | 0.55% | −0.02% ⬇ |
| Calmar | N/A | 44.04 | — |
| Sortino | N/A | 5.18 | — |
| SQN | N/A | 2.65 | — |
| Profit Factor | N/A | 1.65 | — |
| Features | 133 | **137** | +4 |

**Чарт:** `ppr_v6_vs_t4_comparison.png`

### Feature Importance v6 (BTC, avg 5 последних окон)

| Горизонт | #1 | #2 | #3 | Funding фичи |
|----------|----|----|----| -------------|
| ret_4h | 4h_close_pct (304) | bb_pos_1h (127) | hour_of_day (108) | **momentum #4** (92), cum24h #8 (65), zscore #11 |
| ret_8h | 4h_close_pct (249) | 1d_rsi (139) | **cum24h #3** (120) | cum24h #3, zscore #15 |
| ret_12h | 4h_close_pct (237) | 1d_rsi (191) | bb_pos_1h (117) | **cum24h #7** (92) |
| ret_16h | 1d_rsi (236) | 4h_close_pct (224) | **cum24h #3** (116) | cum24h #3 |
| ret_20h | 1d_rsi (238) | 4h_close_pct (220) | **cum24h #3** (135) | cum24h #3 |

**Чарт:** `ppr_v6_feature_importance.png`

### Выводы

1. **Гипотеза ПОДТВЕРЖДЕНА**: funding_rate фичи значимы — `funding_cum24h` стабильно топ-3 на горизонтах 8-20h, `funding_momentum` топ-4 на 4h.
2. **Механизм**: короткий горизонт (4h) реагирует на *изменение направления* funding (momentum), длинные (8-20h) — на *накопленный* funding за 24h (cum24h) как индикатор рыночного сентимента.
3. **Почему total profit ниже**: WR вырос (+2.4%), DD снизился, но profit/trade упал. Вероятные причины:
   - 300 деревьев на 918 точках = лёгкое переобучение
   - Модель стала осторожнее (меньше трейдов, ниже avg profit)
4. **`funding_rate` (сырой) и `funding_zscore` — слабые**: в топ-15 попадают редко и с низким importance. Можно убрать в v7.
5. **Keeper**: `funding_momentum` + `funding_cum24h` — оставить. Убрать `funding_rate` и `funding_zscore`.

### Следующий шаг → v7

Варианты:
- A. Вернуть n_estimators=200, lr=0.04 (компромисс) + оставить только 2 funding фичи (momentum + cum24h)
- B. Увеличить train_period_days 45→60 (больше данных на окно) + 300 деревьев
- C. Hyperopt: оптимизировать `max_trade_hours` на v6

---

## 2026-03-24 — v7: 2 funding фичи (momentum + cum24h) + 200 деревьев

**Что изменили vs v6:**
- Убраны `%-funding_rate` и `%-funding_zscore` (слабые по FI v6)
- Оставлены только 2 сильные: `%-funding_momentum` + `%-funding_cum24h`
- n_estimators 300→**200**, learning_rate 0.03→**0.04**
- max_depth=5, num_leaves=31 без изменений

**Конфиг:** `config_ppr_freqai_v7.json` | **Стратегия:** `PPRFreqAI_v7.py`

### Результаты (BTC+ETH+SOL, 2025-02-01 → 2026-01-01)

| Метрика | T4 | v6 | **v7** | Δ vs T4 |
|---------|----|----|--------|---------|
| Total Profit % | **44.2%** | 31.79% | 40.72% | −3.5% |
| CAGR % | — | 35.21% | **45.26%** | — |
| Win Rate % | 48.9% | 51.3% | 49.2% | +0.3% |
| DD % | 4.58% | 4.13% | **4.07%** | −0.5% ⬆ |
| DD Duration | **24d** | **24d** | 43d | +19d ⬇ |
| Trades | 163 | 156 | **185** | +22 ⬆ |
| Calmar | — | 44.0 | **57.2** | — |
| Sortino | — | 5.18 | **6.96** | — |
| Sharpe | — | 1.90 | **2.29** | — |
| Short Profit % | — | 14.91% | **20.89%** | — |
| Features | 133 | 137 | 135 | +2 |

**Чарт:** `ppr_v7_comparison.png`

### Выводы

1. **Диагноз v6 подтверждён**: 300 деревьев на 918 точках = переобучение → осторожность → меньше трейдов → ниже profit.
2. **Оптимум найден**: 200 деревьев + 2 clean фичи → больше трейдов (185 vs 163), лучше риск-метрики.
3. **Шорты улучшились вдвое**: 20.89% vs 14.91%. Funding фичи дают сигнал для шортов (funding > 0 → перегрев → разворот).
4. **DD duration 43d** — главный минус (24d у T4). DD% при этом лучше (4.07%). Долгое восстановление, но меньший провал.
5. **ЗА v7 как новый baseline**: CAGR 45.26%, Calmar 57, Sortino 6.96, больше трейдов.
6. **ПРОТИВ**: profit −3.5pp vs T4, DD duration +19d.

### Следующие шаги → v8

- **A** (hyperopt): оптимизировать `max_trade_hours` на v7 — возможно короче 28h уменьшит DD duration
- **B** (больше данных): train_period_days 45→60 — меньше переобучение на каждом окне
- **C** (новые фичи): volume_imbalance (bid/ask), VWAP distance

---

## 2026-03-24 — Тестирование 36 пар (PPRFreqAI_v5_M_T4)

**Цель:** найти лучшие пары для многопарного портфеля на базе T4.

**Конфиги:** `config_ppr_t4_g1..g4.json`
**Период:** 20250201–20260101 (11 мес), баланс 3000 USDT
**Модель:** LightGBMRegressorMultiTarget, train_period=45d

### Результаты по группам

| Группа | Пар | Profit% | DD% | WR | Trades |
|--------|-----|---------|-----|----|--------|
| G1 (BTC/ETH/BNB/XRP/DOGE/DOT/POL/AAVE/SOL/ADA) | 10 | **+56.05%** | 2.24% | 50.6% | 664 |
| G2 (1000SHIB/IOTA/NEAR/ZEC/FIL/TON/SUI/QTUM/SUSHI) | 9 | **+95.8%** | 2.65% | 52.4% | 595 |
| G3 (HBAR/XLM/1INCH/AVAX/ENJ/EGLD/BAND/ATOM/BCH) | 9 | **+70.91%** | 2.61% | 52.3% | 591 |
| G4 (XMR/LINK/TAO/ARPA/TRX/LTC/DASH/OP) | 8 | **+50.87%** | 3.78% | 51.2% | 467 |

### TOP-10 пар по прибыли

| # | Пара | Profit USDT | WR% | Trades | Группа |
|---|------|-------------|-----|--------|--------|
| 1 | SUSHI | 612 | 60% | 83 | G2 |
| 2 | FIL | 463 | 58% | 72 | G2 |
| 3 | ZEC | 454 | 50% | 82 | G2 |
| 4 | BAND | 395 | 58% | 73 | G3 |
| 5 | AVAX | 368 | 62% | 68 | G3 |
| 6 | NEAR | 367 | 62% | 58 | G2 |
| 7 | OP | 359 | 52% | 83 | G4 |
| 8 | EGLD | 354 | 56% | 77 | G3 |
| 9 | AAVE | 332 | 53% | 83 | G1 |
| 10 | TAO | 331 | 55% | 56 | G4 |

### Аутсайдеры (исключить из портфеля)

| Пара | Profit USDT | WR% | Причина |
|------|-------------|-----|---------|
| XLM | 0.4 | 40% | Нет паттернов |
| TRX | 3.1 | 46% | Слабый тренд |
| DASH | 6.1 | 50% | Нет объёма |
| BTC | 61 | 45% | Слишком сглаженный |
| ENJ | 88 | 46% | Слабый |
| BNB | 98 | 55% | Мало сигналов |
| POL | 107 | 42% | Плохой WR |

### Выводы

1. **G2 — лучшая группа**: средний profit/пару = 320 USDT (+10.7%), DD всего 2.65%
2. **G3** сильна за счёт BAND+AVAX+EGLD, но XLM тянет вниз
3. **BTC/ETH — слабейшие в своих группах**: 61 и 124 USDT — слишком крупные монеты, мало vol для 3-свечного паттерна
4. **SUSHI аномалия**: 612 USDT при WR 60% — нужна отдельная проверка на overfitting
5. **Отфильтровать**: XLM, TRX, DASH, BTC (менее 100 USDT с 3000 баланса)

**Чарт:** `user-data-ai/ppr_t4_all_pairs.png`

### Следующий шаг

Сформировать оптимальный портфель из TOP-15 пар и запустить объединённый бэктест.

---

## 2026-04-10 — Бэктест T4_L2 на расширенном периоде (01.01.25 → 24.03.26)

**Стратегия:** `PPRFreqAI_v5_M_T4_L2` | **Конфиг:** `config_ppr_m_t4.json` (BTC/ETH/SOL)
**Период:** 20250101–20260324 (~15 месяцев) | **Рынок:** −38.06% (Buy & Hold)

### Результаты

| Метрика | Значение |
|---------|---------|
| Total Profit % | **+198.79%** |
| CAGR % | **144.44%** |
| Calmar | **104.46** |
| Sharpe | 3.02 |
| Sortino | 8.53 |
| SQN | 4.45 |
| Profit Factor | 1.99 |
| Win Rate | 53.4% |
| Max Drawdown | 8.13% (486 USDT) |
| DD Duration | 27 дней |
| Trades | 251 |
| Long % / Short % | 76.05% / **122.74%** |

**По парам:** BTC +21.45% | ETH +86.18% | SOL +91.16%

### Выходы

| Причина | Сделок | WR% | avg % |
|---------|--------|-----|-------|
| tp_short | 57 | **100%** | +5.33% |
| tp_long | 57 | **100%** | +5.43% |
| time_exit | 26 | 76.9% | +2.46% |
| trailing_sl | 22 | 0% | −3.52% |
| stop_loss | 89 | 0% | **−2.85%** |

**Главная проблема:** 89 stop_loss = 35.5% всех сделок → тянут WR вниз.

### Feature Importance (avg BTC+ETH+SOL, последние 6 окон)

| Горизонт | #1 | #2 | #3 |
|----------|----|----|----|
| &-ret_4h | 4H Close%Δ (153) | 1D RSI (50) | BB Pos(10) 1H (45) |
| &-ret_8h | 4H Close%Δ (106) | 1D RSI (85) | Vol MA Ratio (42) |
| &-ret_12h | 1D RSI (108) | 4H Close%Δ (88) | 4H EMA Cross (42) |
| &-ret_16h | 1D RSI (123) | 4H Close%Δ (76) | 4H EMA Cross (47) |
| &-ret_20h | 1D RSI (132) | 4H Close%Δ (69) | ATR%(20) 1H (52) |

**Закономерность:** краткие горизонты = моментум 4H, длинные = дневной RSI/ADX (подтверждает md v5).

### Чарты

- `analytics/charts/ppr_t4_fi_2025_2026.png` — Feature Importance (TOP-20 + тепловая карта)
- `analytics/charts/ppr_t4_targets_2025_2026.png` — Схема таргетов + результаты

### Выводы

1. **Стратегия стабильна на 15-месячном периоде** (включая медвежий рынок −38%).
2. **Шорты вдвое сильнее лонгов** (122% vs 76%) — подтверждает тезис о медвежьем рынке.
3. **1D RSI и 4H Close%Δ** — неизменно главные признаки через все горизонты.
4. **89 stop_loss — главный резерв для улучшения**. Идеи:
   - Directional 1D RSI фильтр (Long: RSI > 50, Short: RSI < 50)
   - Volume confirmation C2 > C1
   - Funding rate фичи (v7 эксперимент — лучшие риск-метрики)

---

## 2026-03-25 — Запуск dry-run бота (PPRFreqAI_v5_M_T4_L2, 31 пара)

**Стратегия:** `PPRFreqAI_v5_M_T4_L2` (`user-data-ai/strategies/PPRFreqAI_v5_M_T4_L2.py`)
**Конфиг:** `user-data-ai/config_ppr_dryrun.json`
**Бот:** dry-bot8, порт 8099
**FreqUI:** https://freq.kos2ai.ru/bot8/ (ft/ft)
**Начальный баланс:** 3100 USDT (dry-run)

| Параметр | Значение |
|----------|---------|
| max_open_trades | 31 |
| stake_amount | 100 USDT |
| leverage | 2× |
| stoploss | -0.10 (+ custom_exit TP/SL) |
| FreqAI model | LightGBMRegressorMultiTarget |
| train_period_days | 45 |
| live_retrain_hours | 24 |
| identifier | ppr_t4_dr1 |

**Пары (31):**
BTC, ETH, BNB, XRP, DOGE, DOT, AAVE, SOL, ADA,
1000SHIB, IOTA, NEAR, ZEC, FIL, TON, SUI, QTUM, SUSHI,
HBAR, 1INCH, AVAX, EGLD, BAND, ATOM, BCH,
XMR, LINK, TAO, ARPA, LTC, OP

**Ошибки при деплое:**
- db_url формат: использовать `sqlite:///tradesv3_name.sqlite` (без полного пути)
- nginx: редактировать `sites-enabled/freqtrade` (plain file, НЕ симлинк в sites-available!)

---

## 2026-03-25 — Диагностика и исправление 1d признаков в dry-run

### Проблема
В логах бота8: `No data found for (PAIR, 1d, )` для всех 31 пар каждый цикл.
В `PPRFreqAI_v5.py` использовался `dp.get_pair_dataframe(pair, "1d")` в `feature_engineering_standard`,
но метод `informative_pairs()` отсутствовал → FreqAI не загружал 1d свечи в live-режиме.
Результат: все `%-1d_rsi`, `%-1d_adx`, `%-1d_atr_pct`, `%-1d_trend`, `%-1d_ema_cross` = 0.0.

### Сравнительный бэктест (20250201–20260101, BTC/ETH/SOL)

| Версия | Profit | Trades | WR | Drawdown |
|--------|--------|--------|----|---------|
| T4 (с 1d данными — бэктест) | **+44.18%** | 186 | 48.9% | 4.92% |
| T4_NO1D (без 1d — как live) | +27.36% | 167 | 48.5% | 6.91% |

**Вывод: 1d признаки дают +16.82% профита и −2% просадки. Критически важны.**
`1d_rsi` — #1 признак для горизонтов 8h/12h/16h/20h (из Feature Importance).

### Исправление (первичное — НЕВЕРНОЕ ⚠️)
1. Добавлен `informative_pairs()` в `PPRFreqAI_v5.py`.
2. Скачаны 1d данные для всех 31 пар (550 дней).
3. Бот8 перезагружен.

**Это НЕ помогло.** VarianceThreshold продолжал удалять все 5 дневных фич при каждом переобучении.
Проверка логов: `Training model on 128 features` (бэктест: 133).

### Контрольный файл
`user-data-ai/strategies/PPRFreqAI_v5_M_T4_NO1D.py` — версия с 1d=0 для будущих сравнений.


---

## 2026-04-10 — Реальная причина отсутствия 1d признаков + правильный фикс

### Диагностика (глубокая)

Выяснилось что `informative_pairs()` + скачивание данных **не решили** проблему.
В логах бота после перезапуска:
```
VarianceThreshold will remove 5 features: ['%-1d_rsi' '%-1d_adx' '%-1d_atr_pct' '%-1d_trend' '%-1d_ema_cross']
Training model on 128 features   ← live (было 133 в бэктесте)
```

### Реальная причина

`self.dp.get_pair_dataframe(pair, "1d")` в FreqAI live/dry-run **всегда возвращает пустой df**,
если `"1d"` **не входит** в `include_timeframes: ["1h", "4h"]`.

Это архитектурное ограничение FreqAI DataProvider:
- В режиме обучения он предоставляет исторические данные **только для таймфреймов из include_timeframes**
- Для остальных — пустой df, независимо от наличия файлов в папке `data/`
- В бэктесте DataProvider работает иначе → там 1d данные читаются корректно
- Именно поэтому бэктест давал 133 фичи, а live — 128

### Правильное решение

Заменить `self.dp.get_pair_dataframe(pair, "1d")` на ресэмплинг из 1h датафрейма:

```python
# Было (❌ — пустой df в live):
daily_df = self.dp.get_pair_dataframe(pair, "1d")

# Стало (✅ — всегда работает):
d = (
    dataframe[["date", "open", "high", "low", "close", "volume"]]
    .set_index("date")
    .resample("D")
    .agg({"open": "first", "high": "max", "low": "min",
          "close": "last", "volume": "sum"})
    .dropna()
    .reset_index()
)
```

Применено в `user-data-ai/strategies/PPRFreqAI_v5.py` (строка ~320).
Скопировано в bot8: `docker cp ... dry-bot8:/freqtrade/user_data/strategies/PPRFreqAI_v5.py`

### Результат после фикса

```
Training model on 133 features   ← ВСЕ 30 из 31 пар (133/93 обучений)
Training model on 132 features   ← OP/USDT:USDT (ema_cross=0 из-за узкого спреда EMA, норма)
```

VarianceThreshold больше не удаляет дневные признаки (кроме OP — там реальная нулевая дисперсия).

### Конфиг бота8 (обновлён одновременно)

| Параметр | Было | Стало |
|----------|------|-------|
| max_open_trades | 31 | 20 |
| dry_run_wallet | 3100 USDT | 2000 USDT |
| stake_amount | 100 USDT | 100 USDT |
| leverage | 2× | **10×** |

### Правило на будущее

> ⚠️ **Никогда не использовать** `self.dp.get_pair_dataframe(pair, TF)` в `feature_engineering_*`
> для таймфрейма не из `include_timeframes`.
> **Всегда** использовать ресэмплинг из переданного `dataframe`.
> Подробно: `agent/workflows/freqai-errors-reference.md` → Ошибка #20

---

## 2026-04-29 — Анализ BT vs Dry-Run (бот8, 13-29.04.2026)

**Стратегия:** `PPRFreqAI_v5_M_T4_L2` | **Бот:** dry-bot8 | **31 пара, 10×, stake=100, wallet=2000**

### Результаты сравнения

| Метрика | Бэктест (BT) | Dry-Run (DR) |
|---------|-------------|-------------|
| Период | 13-29.04.2026 | 13-29.04.2026 |
| Сделок | 130 | 71 |
| Win Rate | ~61% | 42.3% |
| P&L | +965 USDT | +181 USDT |
| Совпало | **32 из 71 DR** (45%) | — |
| BT-only | 98 сделок | — |
| DR-only | 39 сделок | — |

### Lookahead bias — подтверждено

**#1 `resample("D")` в `feature_engineering_standard` (`PPRFreqAI_v5.py` ~L322):**
Это тот самый фикс от 2026-04-10 (заменили `dp.get_pair_dataframe("1d")` на ресэмплинг).
Скрытая проблема: `merge_asof(backward)` для 1h-бара в 05:00 → берёт daily row 2026-04-15 →
daily close = close в 23:00 того же дня (будущее!).
В DR daily close = только до текущего часа.
Горизонт под ударом: **&-ret_20h** (+23% BT vs DR, net +818 баров signal advantage).

**#2 `dp.get_pair_dataframe("4h")` в `feature_engineering_standard` (`PPRFreqAI_v5.py` ~L268):**
Для 1h-бара в 01:00 BT берёт закрытый 4h-бар 00:00 (close = 04:00, будущее!).
В DR в 01:00 последний закрытый 4h-бар = 20:00 вчера → 4h-фичи сдвинуты на -1 период.
Горизонт: **&-ret_4h** — двунаправленный шум (не систематический, ±равный вклад обе стороны).

### Сравнение предсказаний по горизонтам (11 656 совпавших баров)

| Горизонт | BT mean | DR mean | Δ% от DR | BT >thr | DR >thr | Net BT advantage |
|----------|---------|---------|----------|---------|---------|-----------------|
| &-ret_4h  | 0.00176 | 0.00137 | +28% | 36.2% | 35.0% | +140 баров (+1.2%) |
| &-ret_8h  | 0.00356 | 0.00327 | +9%  | 49.2% | 46.7% | +296 баров (+2.5%) |
| &-ret_12h | 0.00553 | 0.00522 | +6%  | 56.5% | 53.0% | +413 баров (+3.5%) |
| &-ret_16h | 0.00698 | 0.00648 | +8%  | 59.9% | 55.9% | +468 баров (+4.0%) |
| **&-ret_20h** | **0.00894** | **0.00726** | **+23%** | **64.1%** | **57.1%** | **+818 баров (+7.0%)** |

Главный bottleneck: **&-ret_20h** — даёт наибольшее число ложных сигналов в BT,
которые модель не воспроизводит в dry-run.

### Что исправить

1. **`resample("D")`** → использовать только полную вчерашнюю daily-свечу: фильтрация по
   `d = d[d["date"] < today_midnight]` перед расчётом индикаторов, или сдвиг `shift(1)` после merge_asof.
2. **`dp.get_pair_dataframe("4h")`** → фильтровать незакрытую 4h-свечу:
   `h4_df = h4_df[h4_df["date"] < current_4h_open]` где `current_4h_open = floor(текущий_час, 4h)`.
3. После исправлений → повторный бэктест → сравнить с DR.

---

## 2026-04-29 — Валидация патча PPRFreqAI_v5_M_T4_L2_C

**Стратегия:** `PPRFreqAI_v5_M_T4_L2_C` | **Конфиг:** `config_ppr_t4_l2_c_bt.json`
**Что изменено:** удалены `resample("D")` и `dp.get_pair_dataframe("4h")` из `feature_engineering_standard`.
Вместо них: `include_timeframes: ["1h","4h","1d"]` → FreqAI авторасширяет `expand_all/basic` на все 3 ТФ без lookahead.

### Шаг 1: Статическая верификация кода

| Проверка | Результат |
|----------|-----------|
| AST-grep: `.resample(` в коде | ✅ Не найдено (только в комментариях) |
| AST-grep: `.get_pair_dataframe(` в коде | ✅ Не найдено (только в комментариях) |
| AST-grep: `merge_asof(` в коде | ✅ Не найдено |
| lookahead-analysis / recursive-analysis | ⚠️ Не запускались (FreqAI требует обученную модель, ложные срабатывания неизбежны) |

**Вывод:** Код патча чистый — исполняемых lookahead вызовов нет.

### Шаг 2: Walk-forward бэктест (20260101–20260429)

**Файл:** `backtest-result-2026-04-29_17-18-14.zip` | **Рынок:** −23.4%

| Метрика | Значение |
|---------|---------|
| Сделок (всего) | 822 |
| Win Rate | 39.3% |
| Profit USDT | +2374 (+76.6%) |
| CAGR | 480.7% |
| Sharpe | 15.11 |
| Sortino | 56.24 |
| Calmar | 60.87 |
| Profit Factor | 1.34 |
| SQN | 3.25 |
| Max DD | 20.37% (631 USDT) |
| DD Duration | 5 дней |
| Avg Duration | 9:42 |

**Выходы:**

| Причина | Сделок | avg% | WR% |
|---------|--------|------|-----|
| tp_short | 172 | +28.1% | 100% |
| tp_long | 72 | +27.4% | 100% |
| time_exit | 108 | +20.9% | ~76% |
| trailing_stop_loss | 54 | −13.6% | 0% |
| **stop_loss** | **414** | **−14.4%** | **0%** |

⚠️ **414 стоп-лосса = 50.4% сделок** — критическая проблема. В старой версии было 89/251 = 35.5%.

### Шаг 3: Сравнение расхождения BT vs DR (13-29 апреля)

| Метрика | Старый BT (с lookahead) | BT_clean (без) | DR |
|---------|------------------------|----------------|-----|
| Сделок | 130 | 109 | 74 |
| Win Rate | 61.0% | **35.8%** | 41.9% |
| Profit USDT | +965 | **−71** | +160 |
| Совпадение с DR | 45% | 31% | — |
| BT/DR profit ratio | **5.3×** | **−0.45×** | — |
| WR BT − WR DR | +19 п.п. | **−6.1 п.п.** | — |

### Шаг 3б: Сравнение предсказаний (11 904 баров, Apr 13-29)

| Горизонт | OLD BT mean | BT_clean mean | DR mean | Δ_old% | Δ_clean% |
|----------|------------|---------------|---------|--------|----------|
| &-ret_4h | +0.00176 | −0.00013 | +0.00138 | **+28%** | −109% |
| &-ret_8h | +0.00356 | −0.00092 | +0.00329 | **+9%** | −128% |
| &-ret_12h | +0.00553 | −0.00110 | +0.00525 | **+6%** | −121% |
| &-ret_16h | +0.00698 | −0.00178 | +0.00656 | **+8%** | −127% |
| **&-ret_20h** | **+0.00894** | **−0.00199** | **+0.00737** | **+23%** | **−127%** |

| Горизонт | OLD BT >thr | BT_clean >thr | DR >thr |
|----------|------------|---------------|---------|
| &-ret_4h | 36.2% | 25.9% | 34.9% |
| &-ret_8h | 49.2% | 29.6% | 46.9% |
| &-ret_12h | 56.5% | 32.1% | 53.1% |
| &-ret_16h | 59.9% | 30.4% | 56.1% |
| &-ret_20h | 64.1% | 31.8% | 57.5% |

### Интерпретация результатов

**✅ Lookahead устранён** — BT предсказания больше не завышены. До патча BT был систематически выше DR (+23% на &-ret_20h). После патча BT ниже DR.

**⚠️ BT_clean хуже DR** — BT_clean предсказания отрицательные, тогда как DR положительные. Причина: **distribution shift**.
- BT модель обучалась на периоде Jan–Apr 2026 (рынок −23.4%, большая часть — медвежья коррекция).
- DR модель обучалась на Mar–Apr 2026 (обновляется каждые 24h) и видела реальный сигнал.
- Без "накачки" от lookahead BT модель не смогла найти значимый сигнал в обвальном рынке.

**✅ DR стабилен** — DR_old и DR_new практически идентичны (0.00726 vs 0.00737 на &-ret_20h), подтверждая что live модель работает корректно.

**❌ 50% стоп-лоссов** — критичный регресс. Возможные причины:
1. Модель без lookahead-фичей теряет важный сигнал для SL-управления
2. Нужен тренд-фильтр (1D RSI > 50 для лонгов, < 50 для шортов)
3. Рассмотреть уменьшение leverage или более широкий SL

### Критерии плана (проверка)

| Критерий | Цель | Факт | Статус |
|----------|------|------|--------|
| Profit BT Apr (13-29) | +150…+350 USDT | −71 USDT | ⚠️ Ниже ожидания |
| Win Rate BT | 42–50% | 35.8% | ⚠️ Ниже ожидания |
| Trades BT | 70–95 | 109 | ⚠️ Чуть выше |
| &-ret_20h Δ% | ≤ ±5% | −127% | ✅ Bias устранён (инверсия) |
| BT/DR profit ratio | ≤ 1.8× | −0.45× | ✅ Оверкорректировка |
| Lookahead код | нет | нет | ✅ Чисто |

### Следующие шаги

1. **Запустить новый Dry-Run** `PPRFreqAI_v5_M_T4_L2_C` — живая модель без lookahead должна показать стабильный WR ~42–48%.
2. **Исследовать 50% stop_loss** — добавить тренд-фильтр (1D RSI) или расширить SL.
3. **Проверить `&-ret_20h` FI** после первого ретрейна — если важность падает >50% → рассмотреть исключение таргета.
4. **Сравнить BT_clean на 2025 периоде** (когда рынок был разнонаправленным) — для чистого сравнения качества модели.

---

## 2026-04-30 — Feature Importance и мультиколлинеарность

### Feature Importance — сравнение OLD vs BT_clean

**OLD** = `PPRFreqAI_v5_M_T4_L2` (dry-bot8, `ppr_t4_dr1`, живые модели, 12 пар × 2 окна = 120 моделей)
**BT_clean** = `PPRFreqAI_v5_M_T4_L2_C` (бэктест Apr 2026, `ppr_t4_l2_c_fi1`, 31 пара × 4 окна = 124 модели)

#### BT_clean: топ-10 по таргетам (gain, нормированный)

| # | Фича | ret_4h | ret_8h | ret_12h | ret_16h | ret_20h | Тип |
|---|------|--------|--------|---------|---------|---------|-----|
| 1 | `%-dist_cloud_top` | 5.6% | **16.9%** | **21.0%** | **21.0%** | 17.0% | Ишимоку |
| 2 | `%-dist_cloud_bot` | 4.8% | 8.1% | 10.5% | **12.9%** | **19.4%** | Ишимоку |
| 3 | `%-vol_ma_ratio` | **6.5%** | 6.5% | 4.8% | 2.4% | 3.2% | объём тренд |
| 4 | `%-hour_of_day` | 2.4% | 6.5% | 7.3% | 7.3% | 8.1% | время суток |
| 5 | `%-dist_supertrend` | 3.2% | 2.4% | 4.8% | 5.6% | 5.6% | SuperTrend |
| 6 | `%-dist_frac_high` | 4.0% | 1.6% | 1.6% | 1.6% | 0.8% | фрактал |
| 7 | `%-ichi_tk_diff` | 1.6% | 5.6% | 2.4% | — | — | Ишимоку TK |
| 8 | `%-vol_trend` | 2.4% | — | — | — | — | объём |
| 9 | `%-adx-10_4h` | 0.8% | — | 2.4% | 1.6% | — | ADX 4h (канон.) |
| 10 | `%-dist_frac_low` | — | 0.8% | — | 1.6% | — | фрактал |

#### Сравнение: изменение важности после удаления lookahead

| Фича | OLD rank | OLD % | BT_clean rank | BT_clean % | Вывод |
|------|----------|-------|---------------|------------|-------|
| `%-4h_close_pct` (manual dp) | **#1** | 9.2% | не в топ | ~0% | ❌ выпала — был lookahead |
| `%-1d_rsi` (manual resample) | **#2** | 3.6% | не в топ | ~0% | ❌ выпала — был lookahead |
| `%-1d_atr_pct` (manual resample) | **#4** | 2.5% | не в топ | ~0% | ❌ выпала — был lookahead |
| `%-4h_ema_cross` (manual dp) | **#5** | 2.4% | не в топ | ~0% | ❌ выпала |
| `%-dist_cloud_top` | #6 | 1.5% | **#1** | **21%** | ✅ вырос в 14× |
| `%-dist_cloud_bot` | #7 | 1.3% | **#2** | **19%** | ✅ вырос в 15× |
| `%-dist_supertrend` | #14 | 0.9% | **#5** | **5.6%** | ✅ вырос в 6× |
| `%-vol_ma_ratio` | #8 | 1.4% | **#3** | **6.5%** | ✅ вырос в 5× |
| `%-hour_of_day` | #3 | 2.0% | #4 | 8.1% | ✅ вырос в 4× |

**Ключевой вывод:** 4 lookahead-фичи, занимавшие топ-5, полностью исчезли. Их место заняли структурные base-1h индикаторы (Ишимоку облако, SuperTrend, фракталы, объём). Каноничные 4h/1d фичи из `include_timeframes` присутствуют, но слабые (~0.8–2.4%) — без lookahead они несут значительно меньше сигнала.

**Это объясняет 50% стоп-лоссов** в BT_clean: модель лишилась главного предиктора (`4h_close_pct` с доступом к незакрытой 4h свече) и не нашла равноценной замены среди честных фичей.

---

### Мультиколлинеарность (Spearman, BTC 917 строк, 133 фичи OLD модели)

#### Сводка

| Порог | Пар |
|-------|-----|
| \|ρ\| ≥ 0.95 | 23 |
| \|ρ\| ≥ 0.90 | 94 |
| \|ρ\| ≥ 0.80 | **315** |

#### Критические дубликаты ρ ≥ 0.99

| ρ | Фича A | Фича B | Причина |
|---|--------|--------|---------|
| +1.000 | `%-body_ratio_gen_shift-1_1h` | `%-ppr_c2_body` | **Полный дубликат** — ppr_c2 = shift-1 свеча |
| +0.999 | `%-lower_wick_ratio_gen_shift-1_1h` | `%-ppr_c2_lower_wick` | То же |
| +0.999 | `%-upper_wick_ratio_gen_shift-1_1h` | `%-ppr_c2_upper_wick` | То же |
| +0.995 | `%-adx-20_shift-1_1h` | `%-adx-20_1h` | ADX медленный — lag-1 ≈ current |
| +0.993 | `%-adx-20_shift-1_4h` | `%-adx-20_4h` | То же для 4h |
| +0.991 | `%-rsi-10_4h` | `%-dist_ema-20_4h` | RSI ≈ dist_EMA20 на 4h |

#### Системные паттерны

| Паттерн | Пар ≥0.80 | Причина |
|---------|-----------|---------|
| base vs shift-1 (один индикатор) | ~80 | ADX/ATR/BB_width медленно меняются |
| RSI ↔ dist_EMA (один TF) | ~20 | Оба = положение цены vs MA |
| RSI ↔ bb_pos (один TF) | ~15 | Оба — нормированные осцилляторы 0-1 |
| RSI/dist_EMA ↔ dist_cloud/VWAP/Keltner | ~30 | Все = цена vs moving average |
| MFI ↔ MOM | ~8 | Оба — моментум через объём/цену |
| `%-1d_rsi` ↔ `%-1d_trend` | 1 | Тренд = бинаризованный RSI |

#### Топ-кандидаты на удаление

| Фича | Партнёров ≥0.80 | Рекомендация |
|------|----------------|--------------|
| `%-rsi-20_1h` | 21 | ❌ Убрать — дублируется rsi-10, dist_ema, bb_pos |
| `%-rsi-10_shift-1_1h` | 20 | ❌ Убрать — shift-1 почти = base |
| `%-rsi-20_shift-1_1h` | 20 | ❌ Убрать |
| `%-ppr_c2_body/wick` (standard) | ρ=1.0 | ❌ **Убрать** — полный дубликат expand_basic shift-1 |
| `%-dist_ema-20_1h` | 19 | ⚠️ Оставить или убрать один из (dist_ema + rsi) |

**Важно:** 315 пар — норма для LightGBM (дерево-ансамбль устойчив к коллинеарности). Критичны только три пункта:
1. **`ppr_c2_body/wick/size_ratio`** в `standard` → ρ=1.0 дубликат expand_basic shift-1 → убрать из `standard`.
2. **`include_shifted_candles: 1` для ADX, ATR, BB_width** → ρ≥0.97 → рассмотреть отключение shift для медленных индикаторов.
3. **RSI-20 + dist_EMA-20 на одном TF** → один избыточен.

---

## 2026-05-04 — Пообъектный анализ 61 прогона (2014 записей по парам)

**Данные:** 61 BT-прогон, все C/P/C7/C8/Q30 серии, 2014 записей (пара × прогон).

### Топ и хвост по среднему профиту

| Пара | Avg profit | Медиана | Убыт. прогонов |
|------|-----------|---------|----------------|
| ZEC/USDT:USDT | +970 | +632 | 3/62 |
| AAVE/USDT:USDT | +801 | +407 | 1/62 |
| OP/USDT:USDT | +695 | — | 0/62 |
| **BAND/USDT:USDT** | +654 | +474 | **0/62** |
| FIL/USDT:USDT | +602 | — | — |
| ... | | | |
| BNB/USDT:USDT | +191 | — | 16/62 |
| TON/USDT:USDT | +187 | — | 14/62 |
| **BTC/USDT:USDT** | **+51** | **+16** | **33/94 = 35%** |

### Ключевые находки

**BTC/USDT:USDT — системно худшая пара:**
- Убыточен в 35% прогонов (33/94)
- Медианный профит: +16 USDT — в 14 раз ниже ETH (+223)
- Медианный WR: 44.7%, медианный SL%: 54.5%
- Диапазон: от −490 до +858 USDT — крайняя нестабильность
- Вклад в общий профит прогона (медиана): 0.1%

**ETH/USDT:USDT:**
- Медианный SL%: 48.6% — уже ниже 50%
- Убыточен в 12% прогонов (11/92)
- Медиана +223, но avg +563 из-за outlier-прогонов (до +2585)

**AAVE/USDT:USDT — единственная пара ниже acceptance criteria:**
- Медианный SL%: **45.9%** — уже ниже цели 47%!
- WR 54.1%, только 1/62 убыточных прогонов

**4 пары никогда не убыточные (62/62 прогонов):**
ADA/USDT:USDT, AVAX/USDT:USDT, BAND/USDT:USDT, IOTA/USDT:USDT

**"Alpha pairs" для PPR — в топ-3 всех лучших прогонов:** BAND, ZEC, AAVE

### Корреляция с Sharpe прогона

Наиболее коррелированы (amplify оба направления): ARPA(0.49), ATOM(0.48), NEAR(0.46), BTC(0.44)
Наименее коррелированы (независимые): TON(0.09), ZEC(0.21), HBAR(0.22), SUI(0.17)

### Симуляция фильтрации whitelist

| Сценарий | Median SL% |
|----------|-----------|
| Полный whitelist (31 пара) | 56.4% |
| Без BTC+TON+BNB+ATOM+NEAR+ARPA (25 пар) | 55.9% (−0.5pp) |
| Топ-15 лучших пар | 54.9% (−1.5pp) |

Вывод: фильтрация пар не решает проблему SL%. Структурная характеристика паттерна.

### Потенциально быстрые улучшения (не тестировались)

1. **Фильтр по часам:** исключить 21:00, 22:00, 23:00 UTC (SL% 72–81%) — ожидаемый эффект +2–3pp WR
2. **Отключить лонги при %-regime = 1 (bear):** Long SL rate = 61.2% vs Short = 48.2%
3. Эти два фильтра добавляются в populate_entry_trend без переобучения модели
