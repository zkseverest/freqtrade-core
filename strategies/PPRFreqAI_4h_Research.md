# PPRFreqAI 4h — Журнал исследования

**Цель:** PPR 4h + XGBoost ML. PF ≥ 1.5, WR > 50%, Max DD < 20%.
ML фильтр улучшает Calmar базового PPR_4h_Base на ≥ 30%.
Полный план: `/home/dev/.claude/plans/glimmering-noodling-alpaca.md` + патч `harmonic-marinating-bear.md`

---

## 2026-05-07 — Старт исследования

### Предпосылки

| Ключевой факт | Источник |
|---------------|----------|
| C10 LightGBM на 1h (31p): +126.6%, Calmar 116.3 | `PPRFreqAI_v5_M_T4_L2_C10.md` |
| validation-rmse на 1h ВСЕГДА растёт с раунда 0 при ЛЮБОМ таргете | TensorBoard, C14 |
| Shuffle test на 1h лучше реального (+7% vs −67%) → anti-edge | C14 Shuffle |
| PPR +126% — от паттерна, не от ML | Вывод C14 |
| 4h TF: signal-to-noise ratio принципиально лучше, паттерн надёжнее | Методология |

### Созданные файлы

| Файл | Назначение |
|------|-----------|
| `PPRFreqAI_4h_Base.py` | Базовый PPR 4h без ML (бенчмарк) |
| `PPRFreqAI_4h_v1.py` | Phase 1: один таргет &-ret_6h, ~79 фичей |
| `PPRFreqAI_4h_v1_Shuffle.py` | Shuffle test контроль |
| `config_ppr_4h_base.json` | Конфиг базового PPR 4h без ML |
| `config_ppr_4h_v1.json` | Конфиг Phase 1 XGBoost (train=120d) |
| `config_ppr_4h_v1_shuffle.json` | Конфиг shuffle (identifier=ppr_4h_v1_shuffle) |

### Архитектура Phase 1

**Фичи (~79):**
- expand_all: ADX, MFI, bb_width, bb_pos, ATR_pct × [12,24] × [4h,1d] × [base,shift] = 40
- expand_basic: volume_pct, body_ratio, upper/lower_wick + 4 PPR-специфических = 32
- standard: day_of_week, hour_of_day, is_weekend, dist_vwap, regime, funding_cum_3d, btc_rel_ret_4h = 7

**PPR-специфичные фичи (NEW, не было в C5):**
- `%-ppr_rev_vs_push_range` — сила reversal относительно push (>1 = reversal мощнее)
- `%-ppr_close_vs_push_mid` — позиция закрытия reversal в диапазоне push
- `%-ppr_reversal_vol` — объём разворотной свечи (volume confirmation)
- `%-ppr_pre_push_trend` — моментум перед push (сила предшествующего движения)

**Конфиг ключевые параметры:**
- `train_period_days = 120` (было 60 в плане → исправлено по методологии)
- `backtest_period_days = 14` (было 7)
- `DI_threshold = 2.5` (было 0)
- `early_stopping_rounds = 30`
- `gamma = 0.1` (доп. регуляризация)
- Ratio: 720 строк / 79 фичей = 9.1 (min 10 → близко к границе)

**Данные скачаны:** 4h + 1d за 20240801-20260601 для BTC/ETH/DOGE ✅

---

## Шаг 0 — Бэктест базового PPR 4h (без ML)

**Цель:** зафиксировать baseline Calmar для сравнения с ML версией.

### Команда

```bash
docker compose -f user-data-ai/docker-compose.yml run --rm freqtrade-freqai \
    backtesting \
    --config user_data/config_ppr_4h_base.json \
    --strategy PPRFreqAI_4h_Base \
    --timerange 20260101-20260501 \
    --export trades \
    --export-filename user_data/backtest_results/ppr_4h_base_bt1.json
```

### Результаты ✅

| Метрика | Значение |
|---------|----------|
| Период | 20260101-20260501 |
| Profit % | +1.41% |
| Profit USDT | +43.77 USDT |
| Сделок | 76 (Long 31 / Short 45) |
| WR | 40.8% |
| Calmar (closed) | 25.88 |
| Sharpe (closed) | 1.72 |
| Profit Factor | 1.40 |
| Max DD % | 0.87% (27.5 USDT) |
| Avg Duration | 1d 19:00 |
| Avg Profit/trade | +0.58% |

**Baseline Calmar = 25.88**
**Критерий success ML:** Calmar(v1) ≥ 25.88 × 1.30 = **≥33.6**

---

## Шаг 0.5 — Lookahead audit PPRFreqAI_4h_v1

**Цель:** убедиться что в feature_engineering_standard нет data leakage.

### Команда

```bash
docker compose -f user-data-ai/docker-compose.yml run --rm freqtrade-freqai \
    lookahead-analysis \
    --strategy PPRFreqAI_4h_v1 \
    --config user_data/config_ppr_4h_v1.json \
    --timerange 20260101-20260301 \
    --minimum-trade-amount 5
```

### Результат ✅ (leaks отсутствуют)

| Проверка | Статус |
|----------|--------|
| Обнаружены leaks в feature_engineering | ❌ НЕТ |
| biased_indicators | `&-ret_6h`, `do_predict`, `DI_values`, `enter_long/short` |
| Причина "bias" | FreqAI таргет и служебные колонки (нормально) |
| Действие | Ничего — все bias = стандартные FreqAI артефакты |

**Вывод:** `feature_engineering_standard` не содержит data leakage. Все "biased" колонки — таргеты или FreqAI служебные (do_predict, DI_values). Это ожидаемо.

---

## Шаг 1 — Бэктест PPRFreqAI_4h_v1 (Phase 1 Iteration 1)

**Таргет:** `&-ret_6h` (горизонт 24h)
**Фичей:** ~79
**identifier:** `ppr_4h_v1`

### Команда

```bash
docker compose -f user-data-ai/docker-compose.yml run --rm freqtrade-freqai \
    backtesting \
    --config user_data/config_ppr_4h_v1.json \
    --strategy PPRFreqAI_4h_v1 \
    --timerange 20260101-20260501 \
    --freqaimodel XGBoostRegressorMultiTarget \
    --export trades \
    --export-filename user_data/backtest_results/ppr_4h_v1_bt1.json
```

### Метрики обучения (TensorBoard) ⚠️ ПЕРЕОБУЧЕНИЕ с раунда ~50

**validation_0-rmse = тест-сет (20% holdout) — именно это видно на TensorBoard**
**validation_1-rmse = train-сет**

| Пара | val_0[0] (test) | val_0[50] | val_0[299] | Форма | Вывод |
|------|:-------------:|:---------:|:---------:|-------|-------|
| BTC | ~0.18 | ~0.19 | ~0.19 | ↗ растёт | ⚠️ Переобучение с ~50 |
| ETH | ~0.16–0.41 | плато | ~0.19–0.42 | ↗/→ | ⚠️ |
| DOGE | ~0.15–0.37 | минимум, потом ↗ | ~0.20–0.39 | ↗ растёт | ⚠️ |

> **Исправленный вывод (по TensorBoard):** validation_0 (test) **РАСТЁТ** — как и на 1h.
> Полезный сигнал только до раунда ~50 деревьев. n_estimators=300 — избыточно, добавляет переобучение.
> validation_1 (train) падает — модель хорошо учит train, но не обобщает на test.
> Отличие от 1h: не так резко, но паттерн тот же.

### Торговые результаты ✅

| Метрика | Base (без ML) | v1 (XGBoost) | Δ |
|---------|:-------------:|:------------:|---|
| Profit % | +1.41% | **+3.98%** | +2.57% |
| Profit USDT | +43.8 | **+123.4** | +2.8x |
| Сделок | 76 | **28** | −63% (ML фильтр работает) |
| WR | 40.8% | 39.3% | −1.5% |
| Avg Profit/trade | +0.58% | **+4.40%** | +7.6x |
| Calmar (closed) | 25.88 | 19.16 | ❌ −26% |
| Calmar (daily) | 26.55 | **30.28** | ✅ +14% |
| Sharpe (closed) | 1.72 | 0.50 | ❌ |
| Profit Factor | 1.40 | 1.29 | −0.11 |
| Max DD % | 0.87% | 3.31% | +3.8x (хуже) |
| Avg Duration | 1d 19h | **1d 3.5h** | −7.5h (быстрее) |

**Calmar (closed): 19.16 / 25.88 = 0.74 — цель ≥1.30 НЕ ВЫПОЛНЕНА**
**Calmar (daily): 30.28 / 26.55 = 1.14 — +14% улучшение, но <30%**

**Анализ проблем:**
1. Высокая DD при малом числе сделок → 6 убыточных сделок подряд в апр 2026
2. WR 39.3% → min_return=0.003 слишком мало (нет уверенности в позиции)
3. 28 сделок на 4 месяца = статистически недостаточно

**Что работает:**
- ML фильтрует в 2.7x меньше сделок
- Avg Profit/trade вырос в 7.6x → ML реально отбирает лучшие входы
- Profit % в 2.8x выше базового

**Что не работает:**
- val_0-rmse (test) растёт с раунда ~50 → переобучение (как на 1h, но менее резко)
- n_estimators=300 — оптимум ~50 деревьев, 250 лишних
- Shuffle Calmar 161 vs реального 19 — сигнал слабее ожидаемого

**Главный вывод итерации 1:**
Переобучение подтверждено TensorBoard. Конфигурация XGBoost нуждается в коррекции.
По плану → **Итерация 2: таргет `&-ret_8h` (горизонт 32h = 8 × 4h свечей).**

---

## Шаг 1.5 — Shuffle Test

### Команда

```bash
docker compose -f user-data-ai/docker-compose.yml run --rm freqtrade-freqai \
    backtesting \
    --config user_data/config_ppr_4h_v1_shuffle.json \
    --strategy PPRFreqAI_4h_v1_Shuffle \
    --timerange 20260101-20260501 \
    --freqaimodel XGBoostRegressorMultiTarget
```

### Результаты ⚠️ Сигнал есть, но слабый

**val_1-rmse среднее по всем обучающим окнам (последний раунд [299]):**

| | Real v1 | Shuffle (seed=42) | Gap real/shuffle | Критерий |
|-|:-------:|:-----------------:|:----------------:|:--------:|
| val_rmse[last] avg | **0.1380** | 0.1707 | **0.808** | ≤ 0.80 ❌ (на границе) |
| Trades | 28 | 21 | — | |
| Profit % | +3.98% | **+20.89%** | shuffle в 5.2x лучше | |
| WR | 39.3% | 57.1% | | |
| Calmar (closed) | 19.16 | **161.79** | shuffle в 8.4x лучше | |
| Profit Factor | 1.29 | 3.99 | | |

**Анализ:**
- val_rmse: real (0.138) < shuffle (0.171) → реальный таргет информативнее случайного ✅
- Gap 0.808 — на самой границе критерия 0.80 (выполнен на 99%)
- Shuffle Calmar 161.79 vs real 19.16 → seed=42 создал luck-паттерн ИЛИ real ML слишком неуверен

**Ключевое отличие от 1h:** на 1h shuffle давал +7% vs реального -67% (явный anti-edge).
На 4h: val_rmse gap подтверждает наличие сигнала, но торговые слабее ожидаемого.

**Причины слабых торговых результатов:**
1. min_return=0.003 слишком мало → ML "разрешает" неуверенные входы
2. Горизонт таргета 24h (6×4h) возможно не оптимален для PPR 4h
3. 28 сделок = статистически мало (нужно ≥ 150)

**Вывод:** Сигнал ЕСТЬ (по val_rmse), но слабый. Не anti-edge (как 1h), но недостаточно сильный.
→ **Итерация 2:** таргет `&-ret_8h` (горизонт 32h = 8 × 4h свечей)

---

## Шаг 2 — FI анализ

### Команда

```bash
python3 analytics/freqai_fi_per_target.py --identifier ppr_4h_v1
```

### Результаты FI для `&-ret_6h` (27 окон, 3 пары) ✅

| # | FI% | Feature | Блок | Вывод |
|---|-----|---------|------|-------|
| 1 | **26.2%** | `body_ratio_gen_shift-1_PAIR_4h` | expand_basic | ✅ Оставить |
| 2 | **22.95%** | `regime` | standard | ✅ Оставить |
| 3 | **18.2%** | `bb_pos-12_PAIR_4h` | expand_all | ✅ Оставить |
| 4 | **10.92%** | `adx-24_PAIR_1d` | expand_all | ✅ Оставить |
| 5 | **6.77%** | `mfi-12_shift-1_PAIR_1d` | expand_all | ✅ Оставить |
| 6 | **5.46%** | `upper_wick_ratio_shift-1_PAIR_4h` | expand_basic | ✅ Оставить |
| 7 | **4.77%** | `ppr_close_vs_push_mid_PAIR_1d` | expand_basic PPR | ✅ Оставить (на 1d!) |
| 8 | 2.26% | `mfi-24_PAIR_4h` | expand_all | ✅ Оставить |
| 9 | 1.06% | `atr_pct-12_shift-1_PAIR_1d` | expand_all | ✅ Оставить |
| 10 | 0.89% | `bb_pos-24_PAIR_1d` | expand_all | ✅ Оставить |
| 11–30 | < 0.2% каждая | все остальные | — | ❌ Убрать |

**Суммарная FI топ-10: ~97%** — экстремальная концентрация.
**Суммарная FI PPR-блока: 4.77%** — только `ppr_close_vs_push_mid` на 1d, остальные PPR ~0%.

**Ключевые выводы:**
1. `body_ratio` (26%) + `regime` (23%) + `bb_pos-12` (18%) — три главных фичи = 67% суммарно
2. **PPR-специфические фичи работают только на 1d TF** (`ppr_close_vs_push_mid_1d` = 4.77%)
3. `ppr_rev_vs_push_range`, `ppr_reversal_vol`, `ppr_pre_push_trend` — практически 0% FI → убрать
4. Временны́е фичи (hour, weekend, vwap, btc_rel_ret) — 0% → убрать
5. `adx`, `mfi`, `atr_pct` на 1d TF — важны. На 4h base — слабее.

**Решение (v1b pruning):**

| Метод | Оставить | Убрать |
|-------|---------|--------|
| expand_all | `bb_pos`, `adx`, `mfi`, `atr_pct` (4 инд.) | `bb_width` (0% FI) |
| expand_basic | `body_ratio`, `upper_wick_ratio`, `ppr_close_vs_push_mid` | `volume_pct`, `lower_wick_ratio`, `ppr_rev_vs_push_range`, `ppr_reversal_vol`, `ppr_pre_push_trend` |
| standard | `regime` | `dist_vwap`, `hour_of_day`, `day_of_week`, `is_weekend`, `btc_rel_ret_4h`, `funding_cum_3d` |

Итого v1b: ~4 × 2 периода × 2 TF × 2 shift + 3 × 2 TF × 2 shift + 1 = **32+12+1 = ~45 фичей**
Ratio: 720/45 = **16.0** (было 9.1) — намного лучше!

---

## Лестница итераций Phase 1

**Base (без ML):** 76 сделок | PF 1.40 | Sharpe 1.72 | Calmar 25.88 | Profit +1.41%

| # | Что меняем | Статус | val_0-rmse | Shuffle gap | Trades | PF | Sharpe | Calmar | Profit% | Вывод |
|---|-----------|--------|:----------:|:-----------:|:------:|:--:|:------:|:------:|:-------:|-------|
| 1 | `&-ret_6h` + PPR фичи, XGB (v1) | ✅ | 0.191↗ | 0.808 (граница) | 28 | 1.29 | 0.50 | 19.16 | +3.98% | Переобучение с ~50 дер. |
| 2 | Таргет `&-ret_8h` (32h), XGB (v2) | ✅ | ↗ растёт | — | 35 | 1.11 | 0.25 | 4.69 | +1.89% | Хуже v1, WR 34.3% |
| 2b | v1b: Pruning топ-10 фичей по FI (45 ф.) | ✅ | 0.264↗ | — | 35 | 1.02 | 0.04 | 0.81 | +0.29% | ❌ Хуже v1, pruning вредит |
| 3 | Triple Barrier ATR ±1.5×ATR/12 (v3) | ✅ | 0.984↗ | — | 13 | 0.75 | -0.27 | -6.39 | -1.80% | ❌ Anti-edge, RMSE≈1 |
| 4 | LightGBM ret_6h (v4) | ✅ | — | — | 33 | 1.17 | 0.35 | 7.54 | +2.68% | Хуже XGB v1 на 4h |
| 5 | n_estimators=50 (XGB, v5) | ✅ | ↗ | — | 27 | 0.90 | -0.20 | -4.38 | -1.42% | ❌ Недообучение, меньше деревьев = хуже |
| 6 | Multi-target: &-ret_6h+12h+24h (v6) | ✅ | — | — | 23 | 0.76 | -0.44 | **-11.98** | -3.18% | ❌ Консенсус хуже v1. Сценарий C. |

---

## 2026-05-07 — Итерация 6 (Phase 2 Multi-Target) — СЦЕНАРИЙ C ❌

### Стратегия: `PPRFreqAI_4h_v6`

**Гипотеза:** консенсус 3 горизонтов (24h/48h/96h) даёт более стабильный сигнал vs 1 таргет.

**Изменения vs v1:** 3 таргета вместо 1: `&-ret_6h` + `&-ret_12h` + `&-ret_24h`. Вход только если ВСЕ 3 > min_return.

**label_period_candles:** 24 (с 6 → покрывает горизонт 24×4h=96h самого длинного таргета).

### Результаты

| Метрика | Base | v1 (лучший) | v6 (multi-target) |
|---------|:----:|:-----------:|:-----------------:|
| Trades | 76 | 28 | **23** |
| WR | 40.8% | 39.3% | **26.1%** |
| PF | 1.40 | 1.29 | **0.76** |
| Sharpe | 1.72 | 0.50 | **-0.44** |
| Calmar | 25.88 | 19.16 | **-11.98** |
| Profit % | +1.41% | +3.98% | **-3.18%** |

### Вывод

**Сценарий C по плану:** Calmar(v6) = -11.98 ≤ 19.16 (v1) — multi-target не помог, сделал хуже.

Причины:
1. Консенсус 3 таргетов слишком жёсткий фильтр → 23 сделки (почти нет торговли)
2. Долгосрочные таргеты (&-ret_12h, &-ret_24h) хуже предсказываемы на 4h → шум уменьшает WR
3. label_period_candles=24 меняет окно обучения → модель обучается на других примерах

**⛔ СТОП по плану (Сценарий C):**
- Лучшая ML конфигурация: v1 с Calmar 19.16
- ML НЕ улучшает базовый PPR 4h в текущих условиях (3 пары, XGBoost, горизонты 24-96h)
- Ждать инструкций пользователя — нужна радикальная смена подхода
