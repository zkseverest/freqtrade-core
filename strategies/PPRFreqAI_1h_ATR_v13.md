# PPRFreqAI_1h_ATR_v13 — Журнал стратегии

**Описание:** Развитие `PPRFreqAI_1h_ATR` (v9/v11b) с двумя задачами: устранить lookahead bias (Ошибка #21) и сравнить вклад трёх новых групп признаков (MACD, спот-аналог пары, уровни) через матрицу 5 × 2 (группы × горизонт таргета).

**Архитектурные изменения относительно v11b:**
- `feature_engineering_standard` перезаписывает три фичи через `resample + shift(1)`:
  - `%-4h_trend` — было через `dp.get_pair_dataframe("4h")` → MainRank #1 FI, но в live всегда = 0
  - `%-1d_atr_pct` — было `resample("D")` без shift → lookahead в 77% баров
  - `%-market_phase` — было аналогично, тоже без shift
- Группы фич через конфиг `freqai.feature_groups: ["baseline", "macd", "spot", "levels"]`.
- Spot OHLCV читается **напрямую из feather** (минуя FreqAI DataProvider — `informative_pairs` не поддерживает гибрид futures+spot в одном run).
- Горизонт таргета (N=12 или 24) через `freqai.target_params.N`.
- PPR-фильтр входа и custom_stoploss — без изменений (`_v13` наследуется от `PPRFreqAI_1h_ATR`).

**Период тестирования:** 2026-01-01 — 2026-05-01 (4 месяца).
**Пары (17, v11b_filt17):** 1INCH, TAO, BAND, FIL, DOT, BNB, BCH, IOTA, QTUM, XMR, EGLD, DOGE, SUSHI, TON, ATOM, SOL, ZEC.
**Инфраструктура:** VPS-2 (24 vCPU, 16 ГБ RAM), TensorBoard `:6006`, модели в S3 `beget://1659b4b9af66-laudable-luchia/models/v13/`.

---

## 2026-05-29 — Запуск матрицы и инциденты

### Ошибка 1: Spot OHLCV не загружается через DataProvider

**Симптом:** в логе `v13_g2_n12` все 4 spot-фичи отбрасывались VarianceThreshold (все = 0.0):
```
WARNING - No history for 1INCH/USDT, futures, 1h found
VarianceThreshold will remove 4 features: %-spot_perp_basis,
  %-spot_vol_zscore_20, %-spot_perp_vol_ratio, %-spot_vwap_dist
```

**Корневая причина:** в стратегии `informative_pairs()` возвращал `(spot_pair, "1h")`, но FreqAI DataProvider строго привязан к `trading_mode: futures` из конфига — пытается найти spot-пары в `data/binance/futures/`, где их нет. Хранение в отдельном datadir `data/binance_spot/` не помогает: DataProvider не использует кастомный datadir.

**Фикс:** прямое чтение feather в стратегии, минуя DataProvider:
```python
SPOT_DATA_DIR = "/freqtrade/user_data/data/binance_spot"

@staticmethod
def _load_spot_df(pair: str) -> pd.DataFrame:
    spot_pair = pair.replace(":USDT", "").replace("/", "_")
    path = os.path.join(SPOT_DATA_DIR, f"{spot_pair}-1h.feather")
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_feather(path)
```

`informative_pairs()` возвращает только `[(p, "4h") for p in whitelist]` (без spot).

**Проверка фикса:** в логе `v13_g4_n12` после фикса — `Training model on 59 features` (47 baseline + 3 macd + 4 spot + 5 levels). VarianceThreshold уже не отбрасывает spot-фичи.

**Делистинг на Binance Spot:** **XMR/USDT** недоступен (privacy coin compliance, Feb 2024). Возвращает empty df → все 4 фичи = 0.0 для этой пары. Остальные 16 пар v11b_filt17 + BTC/ETH/SOL имеют spot OHLCV.

### Ошибка 2: `No space left on device` на VPS-2

**Симптом:** через ~15 мин одновременной работы 4 параллельных бэктестов — все упали:
```
OSError: [Errno 28] No space left on device
```

**Корневая причина:** конфиги имели `purge_old_models: 0` (хранить все модели). Каждый ран генерирует 17 пар × 17 train-окон × 100 МБ ≈ 29 ГБ моделей. При 4 параллельных = >100 ГБ, диск VPS-2 = 96 ГБ. Очистка через `rclone + rm` в `run_v13_matrix.sh` срабатывала только после **успешного** завершения рана — а падали все ещё в процессе обучения.

**Фикс:**
1. `purge_old_models: 2` во всех 11 конфигах — FreqAI хранит только 2 последних sub-train на пару (~3 ГБ на ран вместо 29).
2. `PARALLEL=2` в `run_v13_failed.sh` (вместо 4) — макс 2 рана одновременно на диске.
3. После каждого `DONE`: архивирование `*metadata.json` + `feature_importances*` в `runs/v13/metadata_archive/<id>/`, rclone copy в S3, `rm -rf models/<id>` локально.
4. Перезапуск через `screen -dmS v13rerun` — отвязка от ssh сессии.

**Освобождение перед рестартом:** удалены `models/v13_*` локально (4 успешных уже в S3, остальные FAIL). Свободно: 95 МБ → 17 ГБ.

---

## Сводная таблица: 4 завершённых рана из 11

**Период:** 2026-01-01 → 2026-05-01, 17 пар, leverage ×10, stake 100 USDT, кошелёк 1000 USDT.

| Identifier | Группа | N | Фичи | Trades | Profit % | PF | Sharpe | Calmar | DD % | WR % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v13_baseline_v9filt`** | v9_filt (без fix) | 12 | 47 | 60 | **+48.90** | **2.44** | **3.62** | **179.21** | 4.34 | **56.7** |
| `v13_g0_n12` | baseline + lookahead fix | 12 | 47 | 61 | -0.84 | 0.98 | -0.07 | -0.86 | 15.58 | 37.7 |
| `v13_g0_n24` | baseline + lookahead fix | 24 | 47 | 171 | +32.79 | 1.22 | 2.19 | 37.53 | 13.91 | 38.0 |
| `v13_g1_n12` | baseline + MACD | 12 | 50 | 66 | +11.17 | 1.23 | 0.94 | 16.18 | 10.99 | 42.4 |

🔄 **В работе** (запущены в screen 12:58:47, PARALLEL=2):
`v13_g1_n24`, `v13_g2_n12`, `v13_g2_n24`, `v13_g3_n12`, `v13_g3_n24`, `v13_g4_n12`, `v13_g4_n24`.

---

## Главное открытие: размер lookahead bias

Прямое сравнение `baseline_v9filt` (старая `PPRFreqAI_1h_ATR` с lookahead) и `g0_n12` (та же стратегия v13 с lookahead-fix, идентичные фичи и параметры):

| Метрика | baseline_v9filt (lookahead) | g0_n12 (после fix) | Δ |
|---|---:|---:|---:|
| Trades | 60 | 61 | +1 |
| **Profit %** | **+48.90** | **-0.84** | **−49.7 pp** |
| **PF** | **2.44** | **0.98** | **−1.46** |
| Sharpe | 3.62 | -0.07 | −3.69 |
| **Calmar** | 179.21 | -0.86 | **−180** |
| Max DD % | 4.34 | 15.58 | +11.2 pp |
| **WR %** | **56.7** | **37.7** | **−19.0 pp** |

**Прямое подтверждение Ошибки #21:** убрав lookahead из 2 фич, мы вернулись к **реальной** производительности модели. Это в точности объясняет расхождение dry-run vs backtest у ботов 14/15/16:
- WR в dry-run ≈ 37-42% (наблюдается)
- WR в бэктесте ≈ 50-57% (был завышен из-за lookahead)

**Вывод:** в production-боте `bot14` (v9_filt) реальный PF близок к 1.0, а **+234%** на 16-месячном бэктесте — фантомная прибыль от утечки данных.

---

## Эффект увеличения горизонта таргета (N=12 → N=24)

`g0_n12` vs `g0_n24` (одинаковые 47 фич, разный горизонт TP/SL First-Hit):

| Метрика | N=12 | N=24 | Δ |
|---|---:|---:|---:|
| Trades | 61 | **171** | ×2.8 |
| Profit % | -0.84 | **+32.79** | +33.6 pp |
| PF | 0.98 | 1.22 | +0.24 |
| Calmar | -0.86 | 37.53 | +38 |
| Max DD % | 15.58 | 13.91 | -1.7 pp |
| WR % | 37.7 | 38.0 | +0.3 pp |

**Наблюдение:** при N=24 модель видит больше потенциальных TP-исходов и формирует **в 2.8× больше сигналов** при той же WR. Profit-per-trade низкий, но абсолютная прибыль растёт через объём. DD остаётся в той же зоне (~14%).

**Гипотеза для v14:** N=24 + early_stopping_rounds=30 даст лучший Sharpe при сохранении trade count.

---

## Эффект MACD-группы (G1: +3 фичи)

`g0_n12` vs `g1_n12` (47 → 50 фич, добавлены `macd_hist`, `macd_hist_slope`, `macd_signal_cross`):

| Метрика | g0_n12 | g1_n12 | Δ |
|---|---:|---:|---:|
| Trades | 61 | 66 | +5 |
| Profit % | -0.84 | **+11.17** | **+12.0 pp** |
| PF | 0.98 | 1.23 | +0.25 |
| Calmar | -0.86 | 16.18 | +17 |
| Max DD % | 15.58 | 10.99 | **-4.6 pp** |
| WR % | 37.7 | **42.4** | +4.7 pp |

**Наблюдение:** MACD-группа улучшила **все** ключевые метрики при минимальном росте числа сделок (+5). WR +4.7 pp — самый сильный эффект на качество входов. DD снизился на треть — модель стала избирательнее.

Это первый сигнал, что **MACD ценен в архитектуре v9+/v11b** — раньше (v5-v7) он показывал 0% FI, но тогда он жил в `expand_all` (по периодам/таймфреймам) и тонул среди десятков других. В G1 — 3 фичи на main pair, нормированы на ATR, и сразу попадают в обучение.

---

## Промежуточные выводы

1. **Production-боты 14/15/16 переоценены lookahead'ом.** Расхождение бэктест↔dry-run теперь объяснено: 19 pp WR и PF 2.44 → 0.98 — это и был размер bias.
2. **G0_n12 (чистая v11b)** реально на грани безубытка (PF 0.98). Модель в текущем виде не имеет alpha.
3. **N=24 даёт + объём при той же WR.** Горизонт 24h ловит больше TP-исходов чем 12h. Хороший кандидат для финального N в v14.
4. **MACD улучшает baseline** — это первый аддитивный кандидат. Жду G2/G3/G4 чтобы сравнить вклады остальных групп.
5. **Baseline_v9filt оставить как контроль** — это «прошлая правда» для измерения прогресса.

---

## Полная матрица 11 ранов — результаты (2026-05-29, 14:13 завершение)

Wallclock: первая фаза 12:13–12:39 (26 мин), фикс 12:39–12:59 (20 мин), вторая фаза 12:59–14:13 (74 мин). Итого ~2ч.

### Сводная таблица

| Identifier | Группа | N | Trades | L/S | Profit % | PF | Sharpe | Calmar | DD % | WR % |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `v13_baseline_v9filt` | v9_filt (no fix) | 12 | 60 | 23/37 | **+48.90** | **2.44** | 3.62 | **179.2** | 4.34 | **56.7** |
| `v13_g0_n12` | G0 baseline + fix | 12 | 61 | 16/45 | −0.84 | 0.98 | −0.07 | −0.9 | 15.58 | 37.7 |
| `v13_g0_n24` | G0 baseline + fix | 24 | 171 | 56/115 | +32.79 | 1.22 | 2.19 | 37.5 | 13.91 | 38.0 |
| `v13_g1_n12` | G1 + MACD | 12 | 66 | 13/53 | +11.17 | 1.23 | 0.94 | 16.2 | 10.99 | 42.4 |
| `v13_g1_n24` | G1 + MACD | 24 | 172 | 53/119 | +12.87 | 1.08 | 0.89 | 11.9 | 17.21 | 37.8 |
| `v13_g2_n12` | G2 + Spot | 12 | 62 | 17/45 | +11.47 | 1.22 | 0.88 | 13.4 | 13.62 | 40.3 |
| `v13_g2_n24` | G2 + Spot | 24 | 177 | 63/114 | +22.79 | 1.15 | 1.58 | 14.9 | 24.35 | 37.9 |
| `v13_g3_n12` | G3 + Levels | 12 | 70 | 22/48 | −12.13 | 0.81 | −1.06 | −7.9 | 24.39 | 34.3 |
| **`v13_g3_n24`** | **G3 + Levels** | **24** | **180** | **57/123** | **+49.01** | **1.33** | **3.26** | **51.9** | 15.04 | **42.8** |
| `v13_g4_n12` | G4 + all | 12 | 62 | 18/44 | −8.34 | 0.85 | −0.73 | −7.2 | 18.48 | 38.7 |
| `v13_g4_n24` | G4 + all | 24 | 172 | 53/119 | +2.12 | 1.01 | 0.16 | 1.7 | 20.36 | 37.8 |

### Размер lookahead bias (главный результат)

`baseline_v9filt` (PF 2.44) vs `g0_n12` (PF 0.98) на одних фичах: устранение lookahead `%-4h_trend` + `%-1d_atr_pct` сокращает PF **в 2.5 раза**. Это и есть размер искажения, который завышал результаты production-ботов 14/15/16.

### Эффект группы на каждом N

| Группа | N=12 PF | N=24 PF | Δ PF (N=12) vs G0 | Δ PF (N=24) vs G0 |
|---|---:|---:|---:|---:|
| G0 baseline | 0.98 | 1.22 | (baseline) | (baseline) |
| G1 MACD | 1.23 | 1.08 | **+0.25** | −0.14 |
| G2 Spot | 1.22 | 1.15 | **+0.24** | −0.07 |
| G3 Levels | 0.81 | **1.33** | −0.17 | **+0.11** |
| G4 all combined | 0.85 | 1.01 | −0.13 | −0.21 |

**Ключевые закономерности:**

1. **N=24 универсально лучше N=12** для всех групп: средний PF 1.16 (N=24) vs 1.02 (N=12), +14%. Модель видит больше потенциальных TP-исходов в окне.

2. **На N=12 работают MACD и Spot, но не Levels.** Краткий горизонт + структурные уровни (week_high/low, BB squeeze) — гипотеза не сошлась, levels недостаточно "быстрые".

3. **На N=24 работает только Levels.** Длинный горизонт + недельные уровни — это синергия (модель ищет уровни на которые цена пойдёт в ближайшие сутки). MACD и Spot теряют эффект — на 24h их сигнал уже устарел.

4. **G4 (все 4 группы вместе) хуже любой одиночной.** Классический overfit при +12 фичах: модель размывает гипотезы, FI становится плоским. Подтверждает урок v12_pinbar.

### Финальный winner: `v13_g3_n24`

- **Profit +49.01%** (равна baseline_v9filt **без** lookahead)
- **PF 1.33** (vs G0_n24 1.22, +9%)
- **Sharpe 3.26** (vs G0_n24 2.19, +49%)
- **Calmar 51.9** (vs G0_n24 37.5, +38%)
- **WR 42.8%** (vs G0_n24 38.0%, **+4.8 pp** — лучший прирост WR на матрице)
- 180 trades (57 long / 123 short) — здоровый объём

Это **первая v13-конфигурация, дающая такую же абсолютную прибыль как лживый baseline, но честно**.

### Дисбаланс лонги/шорты

Во всех v13-ранах short доминирует (1.5–4× больше шортов чем лонгов). Это структурное свойство PPR на 1h в мед­вежьей половине Jan-May 2026. Не критично.

---

## Что зафиксировать для v14

1. **N=24 — новый default** (вместо N=12 в v9_filt).
2. **G3 (Levels) — обязательная группа.** 5 фич: `dist_week_high/low`, `bb_squeeze`, `keltner_position`, `round_number_dist`.
3. **MACD/Spot — опциональны для N=12 экспериментов**, но не сочетаются с Levels (G4 хуже G3).
4. **Early stopping rounds=30** — добавить (TensorBoard показал переобучение после ~эпохи 100, validation-rmse 0.85 → 0.92).
5. **Lookahead-фиксы сохранить** во всех будущих стратегиях — это базовое требование.
6. **Полный 16-месячный re-test** v13_g3_n24 на 2025-01–2026-05 — чтобы валидировать на длинном периоде перед production.

---

## Сравнение Feature Importance — per-pair → between-pairs

⛔ **«Средняя температура по больнице» исключена** (по правилу из 06-feature-analyst.md).

Методология:
1. **Уровень 1 (внутри пары):** для каждой main_pair собрали FI из её 18 sub-train окон, посчитали медиану + std/med по окнам.
2. **Уровень 2 (между парами):** построили матрицу присутствия — «базовая фича в топ-15 у скольких пар». Robust = ≥70% пар (12+/17).
3. Подсветка аномалий: `std/med > 0.5` в окнах + outlier-пары с уникальным топ-3.

Сырые данные: `/tmp/v13_results/fi_per_pair/<id>.json` (11 файлов, ~750 КБ каждый — `{pair: {window_ts: {feature: fi}}}`).

Анализатор: `analytics/feature_lab/fi_per_pair_analysis.py`. Извлечение из `*_model.joblib` (XGBoost `feature_importances_` через `joblib.load`) — `runs/v13/extract_fi_per_pair.py` (22-worker multiprocessing внутри контейнера на VPS-2). 3366 моделей обработаны за ~6 мин.

### Главный результат: исчезновение lookahead-фичи `4h_trend` из robust-набора

**baseline_v9filt (с lookahead) — robust фичи (топ-15 у ≥12/17 пар):**

| Базовая фича | Где в топ-15 | Топ-3 у скольких пар |
|---|---|---:|
| 🚨 **`4h_trend`** | **17/17** ⚠️ | **13/17** (массовая опора на утечку) |
| `atr_pct_14` | 17/17 | 1 (BAND) |
| 🚨 `1d_atr_pct` | 16/17 | 6 (DOGE, FIL, IOTA, QTUM, TON, XMR, ZEC) |
| `ema_cross_20_50` | 15/17 | 3 (ATOM, EGLD, SUSHI) |
| `ema50_slope` | 15/17 | 1 (BNB) |
| `swing_position_w` | 14/17 | 3 (1INCH, SOL, TAO) |
| `price_vs_ema200` | 14/17 | 3 (1INCH, ATOM, IOTA) |
| `bb_width_20` | 14/17 | 3 (BAND, FIL, ZEC) |

**`v13_g3_n24` (winner после fix + Levels) — robust фичи:**

| Базовая фича | Где в топ-15 | Топ-3 у скольких пар |
|---|---|---:|
| `pivot_low_dist_w` | 15/17 | 5 (1INCH, BCH, DOGE, SOL, IOTA) |
| `ema50_slope` | 15/17 | 1 (TON) |
| `price_vs_ema200` | 14/17 | 3 (1INCH, ATOM, EGLD) |
| 🟢 **`dist_week_low`** | **14/17** | **4 (BAND, SOL, TAO, TON, ZEC)** |
| `ema_cross_20_50` | 14/17 | 1 (QTUM) |
| 🟢 **`dist_week_high`** | **14/17** | **3 (ATOM, BNB, TAO, XMR)** |
| `1d_atr_pct` (теперь честная) | 14/17 | 5 (BCH, IOTA, XMR, ZEC, +TAO) |
| `swing_position_w` | 13/17 | 1 (1INCH) |
| `atr_pct_14` | 13/17 | 2 (SUSHI, XMR) |
| `pivot_high_dist_w` | 13/17 | 6 (BAND, BNB, DOGE, DOT, SOL, TAO) |

**Прямое доказательство lookahead:**
- В baseline `4h_trend` была главной фичой у **17/17 пар** и стояла в топ-3 у **13/17**. Без неё модель v9_filt теряла бы PF 2.44.
- После шифта (`resample("4h") + shift(1)`) `4h_trend` **выпала из robust списка** и из топ-3 всех пар. Модель нашла альтернативы (`pivot_low_dist_w`, `dist_week_low/high`), но они слабее → PF упал до 0.98 (g0) и затем до 1.33 (g3+Levels).
- `1d_atr_pct` после шифта тоже сохранилась как robust, но её топ-3 присутствие снизилось с 6 пар (baseline) до 5 (g3_n24) — стала «честной» с меньшей вспышкой важности.

**Levels-фичи (Группа G3) реально работают:** `dist_week_low` (14/17) и `dist_week_high` (14/17) — оба попали в robust и в топ-3 у 3-4 пар. Это объясняет почему G3 на N=24 дал лучший результат матрицы.

### Топ-3 FI по каждой паре — `v13_g3_n24` (winner)

| Pair | #1 (med ⟂ std/med) | #2 | #3 |
|---|---|---|---|
| 1INCH | `price_vs_ema200` (0.0277, 0.17) | `swing_position_w` (0.0267, 0.15) | `pivot_low_dist_w` (0.0237, 0.20) |
| ATOM | `price_vs_ema200` (0.0252, 0.15) | `bb_width_20` (0.0250, 0.25) | `dist_week_high` (0.0241, 0.20) |
| **BAND** | **`round_number_dist`** (0.0278, 0.24) | `pivot_high_dist_w` (0.0258, 0.15) | `dist_week_low` (0.0242, 0.10) |
| BCH | `pivot_low_dist_w` (0.0262, 0.28) | `1d_atr_pct` (0.0248, 0.15) | `swing_position_d` (0.0244, 0.15) |
| BNB | `pivot_high_dist_w` (0.0272, 0.15) | `atr_ratio` (0.0262, 0.35) | `dist_week_high` (0.0262, 0.13) |
| DOGE | `pivot_high_dist_w` (0.0241, 0.18) | `pivot_low_dist_w` (0.0239, 0.16) | `atr_ratio` (0.0237, 0.11) |
| **DOT** | **`bb_squeeze`** (0.0252, 0.19) | `pivot_high_dist_w` (0.0240, 0.18) | `pivot_high_dist_d` (0.0235, 0.18) |
| **EGLD** | `price_vs_ema200` (0.0242, 0.11) | `bb_width_20` (0.0231, 0.11) | **`keltner_position`** (0.0227, 0.14) |
| FIL | `pivot_high_dist_d` (0.0283, 0.24) | `pivot_low_dist_w` (0.0255, 0.10) | `rsi_14` (0.0254, 0.13) |
| IOTA | `bb_width_20` (0.0264, 0.24) | `1d_atr_pct` (0.0260, 0.12) | `pivot_low_dist_w` (0.0252, 0.20) |
| **QTUM** | `ema_cross_20_50` (0.0240, 0.12) | `atr_ratio` (0.0239, 0.19) | **`bb_squeeze`** (0.0233, 0.16) |
| SOL | `pivot_low_dist_w` (0.0293, 0.16) | `pivot_high_dist_w` (0.0292, 0.19) | `dist_week_low` (0.0263, 0.19) |
| SUSHI | `bb_width_20` (0.0230, 0.17) | `dist_week_high` (0.0229, 0.15) | `atr_pct_14` (0.0229, 0.11) |
| **TAO** | `pivot_high_dist_w` (0.0264, 0.21) | `dist_week_high` (0.0257, 0.07) | `dist_week_low` (0.0236, 0.08) |
| TON | `ema50_slope_main` (0.0232, 0.13) | `dist_week_low` (0.0226, 0.08) | `ema50_slope` (0.0226, 0.06) |
| XMR | `dist_week_high` (0.0248, 0.13) | `atr_pct_14` (0.0231, 0.14) | `1d_atr_pct` (0.0224, 0.21) |
| ZEC | `atr_ratio` (0.0232, 0.14) | `1d_atr_pct` (0.0229, 0.11) | `dist_week_low` (0.0225, 0.08) |

**Наблюдения:**
- **Levels-фичи попадают в топ-3 у 6 пар**: BAND (`round_number_dist`), DOT/QTUM (`bb_squeeze`), EGLD (`keltner_position`), TAO/XMR (`dist_week_high`), TON/ZEC (`dist_week_low`).
- **Каждая Levels-фича находит свою нишу** — это здоровый сигнал. Модель не «упирается» в одну общую фичу.
- **Нет нестабильных топ-3** (max std/med = 0.35 у BNB `atr_ratio`, ниже порога 0.5). Модель стабильна между окнами.
- **Нет outlier-пар** — топ-3 каждой пары пересекается с минимум 3 другими парами через общие фичи.

### Сравнение топ-3 пар: baseline (с lookahead) vs g3_n24 (winner)

| Pair | baseline_v9filt топ-3 | g3_n24 топ-3 | Δ |
|---|---|---|---|
| 1INCH | `4h_trend`, `swing_position_w`, `price_vs_ema200` | `price_vs_ema200`, `swing_position_w`, `pivot_low_dist_w` | 4h_trend выпал, появился pivot_low_w |
| ATOM | `4h_trend`, `price_vs_ema200`, `ema_cross_20_50` | `price_vs_ema200`, `bb_width_20`, **`dist_week_high`** | Levels занял место |
| BAND | `atr_pct_14`, `4h_trend`, `bb_width_20` | **`round_number_dist`**, `pivot_high_dist_w`, `dist_week_low` | полная смена палитры, выигрыш у Levels |
| BCH | `swing_position_d`, `atr_ratio`, `ema50_slope_main` | `pivot_low_dist_w`, `1d_atr_pct`, `swing_position_d` | pivots / atr |
| DOGE | `4h_trend`, `1d_atr_pct`, `ema50_slope_main` | `pivot_high_dist_w`, `pivot_low_dist_w`, `atr_ratio` | pivots вытесняют 4h_trend |
| SOL | `4h_trend`, `swing_position_w`, `pivot_high_dist_w` | `pivot_low_dist_w`, `pivot_high_dist_w`, `dist_week_low` | 4h_trend → pivots/levels |
| TAO | `4h_trend`, `dist_vwap`, `swing_position_w` | `pivot_high_dist_w`, **`dist_week_high`**, **`dist_week_low`** | Levels-доминирующая |
| TON | `4h_trend`, `ema50_slope_main`, `1d_atr_pct` | `ema50_slope_main`, **`dist_week_low`**, `ema50_slope` | 4h_trend выпал, Levels |
| XMR | `4h_trend`, `1d_atr_pct`, `rsi_14` | **`dist_week_high`**, `atr_pct_14`, `1d_atr_pct` | Levels стал #1 |
| ZEC | `bb_width_20`, `4h_trend`, `1d_atr_pct` | `atr_ratio`, `1d_atr_pct`, **`dist_week_low`** | 4h_trend выпал, Levels |

В baseline `4h_trend` была в топ-3 у **13/17 пар**. В g3_n24 эта фича — **0/17 пар** в топ-3. Замены — структурные (pivots, Levels) и контекстные (`price_vs_ema200`, `ema_cross`).

### Аномалии

**Нестабильность по окнам (Уровень 1):** ни одна пара не имеет std/med > 0.5 в топ-3 (макс 0.35 — BNB `atr_ratio` в g3_n24). Модели стабильны между окнами.

**Outlier-пары (Уровень 2):** ни в одном из 11 ранов нет пар с уникальным топ-3 (все топ-3 пересекаются ≥3 другими через общие фичи). Это значит модели обучаются «похоже» — нет аномальных пар которые «учатся по-своему».

### MACD (G1) и Spot (G2) в FI

| Группа | Фича | Robust (топ-15 у ≥12/17 пар)? | В топ-3 у пар |
|---|---|---|---|
| G1 MACD | `macd_hist`, `macd_hist_slope`, `macd_signal_cross` | НЕТ ни в одном ране | 0 пар |
| G2 Spot | `spot_perp_basis`, `spot_vol_zscore_20`, `spot_perp_vol_ratio`, `spot_vwap_dist` | НЕТ ни в одном ране | 0 пар |

**Объяснение:** XGBoost feature_importance измеряет частоту использования фичи в split'ах. MACD/Spot могут работать как **interaction-фичи** — комбинируются с cross-asset через несколько деревьев. Их прямой FI низок, но они улучшают качество модели через нелинейные взаимодействия. На N=12 это даёт эффект для G1/G2 (+12 pp Profit), на N=24 — нет (сигнал устаревает за 24h).

Это нормально: PF-эффект и FI-rank не всегда коррелируют у multi-feature моделей со слабой регуляризацией. Решение — судить по PF, а не по FI.

### О self-фичах и cross-asset (методическая заметка)

FreqAI переименовывает фичи как `<base>_gen_<pair>_<tf>`. Для модели DOGE: `atr_pct_14_gen_DOGE` — это **self-фича** DOGE (своя ATR, переименована). В моделях других пар её нет (там `atr_pct_14_gen_<их main>`). Поэтому в анализе **per-pair → between-pairs** мы группируем фичи по **базовому имени** (отбрасываем `_gen_<main>` суффикс). Cross-asset = `gen_BTC/ETH/SOL` отдельно — они есть во всех 306 моделях.

Без такой группировки самофичи каждой пары получили бы искусственно высокий ранг (медиана по 18 значениям одной пары vs медиана по 306 значениям 17 пар).

### Lookahead audit `v13_g3_n24` — формальная проверка

5 новых Levels-фичей используют только rolling-статистики **на прошлом + текущий бар**:
- `dist_week_high/low` = `rolling(168).max/min` — включает текущий high/low, но он уже зафиксирован при `process_only_new_candles=True`
- `bb_squeeze`, `keltner_position` — BB/Keltner на текущем close
- `round_number_dist` — функция только текущего close

**Архитектурно lookahead отсутствует.** Финальная проверка через `freqtrade lookahead-analysis` будет запущена отдельно перед production-деплоем v14.

---

## Следующий шаг (v14 кандидат)

Стратегия `PPRFreqAI_1h_ATR_v14`:
- Наследует `v13` с `feature_groups: ["baseline", "levels"]`
- `target_params.N: 24`
- `model_training_parameters.n_estimators: 400` + `early_stopping_rounds: 30`
- Тест: 2025-01 → 2026-05 (16 месяцев) для прямого сравнения с production v9_filt
- Если PF ≥ 1.3 на длинном периоде → деплой как новый bot18 (rename из v9_filt)
