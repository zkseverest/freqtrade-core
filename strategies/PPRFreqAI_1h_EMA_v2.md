# PPRFreqAI_1h_EMA_v2 — Журнал стратегии

Семейство на основе PPRFreqAI_1h_EMA (EMA-deviation таргеты).
Базовый класс `v2` + 6 вариантов фильтров/таргетов (V1–V6).

**Пары:** 31 пара (BTC, ETH, SOL, DOGE, BNB + 26 altcoins), futures  
**Таймфрейм:** 1h  
**Модель:** XGBoostRegressorMultiTarget  

---

## Файлы

| Файл | Описание | Identifier модели |
|------|----------|-------------------|
| `PPRFreqAI_1h_EMA_v2.py` | Базовый класс (19 фичей, Ichimoku, ADX 4h) | `ppr_1h_ema_v2_2025` |
| `PPRFreqAI_1h_EMA_V1.py` | ADX(4h) > 22 hard filter | `ppr_1h_ema_v2_2025` (кэш) |
| `PPRFreqAI_1h_EMA_V2.py` | Dynamic threshold = 0.5 × 1d_ATR | `ppr_1h_ema_v2_2025` (кэш) |
| `PPRFreqAI_1h_EMA_V3.py` | Regime-weighted target (×0.2 в нейтральном 4h) | `ppr_1h_ema_v3_2025` |
| `PPRFreqAI_1h_EMA_V4.py` | ATR-нормализованный таргет, порог в ATR-единицах | `ppr_1h_ema_v4_2025` |
| `PPRFreqAI_1h_EMA_V5.py` | ADX + dynamic threshold (комбо) | `ppr_1h_ema_v2_2025` (кэш) |
| `PPRFreqAI_1h_EMA_V6.py` | Horizon term structure (ema50_16h vs ema20_8h) | `ppr_1h_ema_v2_2025` (кэш) |

**Конфиги:**
- `config_ppr_1h_ema_v2_2025_bt.json` — для v2/V1/V2/V5/V6
- `config_ppr_1h_ema_v3_2025_bt.json` — для V3
- `config_ppr_1h_ema_v4_2025_bt.json` — для V4

---

## Изменения vs PPRFreqAI_1h_EMA_v1

### Фичи (19 шт вместо 17)

| Категория | Добавлено | Удалено |
|-----------|-----------|---------|
| Тренд | `%-dist_cloud`, `%-cloud_bias` (Ichimoku облако) | `%-supertrend_dir` (CV=1.12, нестабилен) |
| Режим/Волат | `%-4h_adx_14` = ADX(14,4h)/100 | — |

**Полный список 19 признаков:**
- Тренд (5): ema20_dist, ema_cross_20_50, 4h_trend, dist_cloud, cloud_bias
- Осцилляторы (4): rsi_14, bb_pos_20, dist_vwap, ichi_tk_diff
- Режим/Волат (4): atr_pct_14, bb_width_20, 1d_atr_pct, 4h_adx_14
- Объём (3): vol_spike, close_pct, body_ratio
- Контекст (3): hour_sin, hour_cos, ppr_c1_body

### Таргеты (без изменений vs v1)
- `&-target_ema20_8h`  = (EMA20.shift(-8) - close) / close, clip(-0.05, 0.05)
- `&-target_ema50_16h` = (EMA50.shift(-16) - close) / close, clip(-0.05, 0.05)

---

## 2026-05-12 — Первый прогон 7 вариантов

### Параметры бэктеста
- Период: 20250101–20260101 (весь 2025 год)
- 31 пара, XGBoost, train=60d, backtest=7d
- Контекст: 2025 — ranging рынок апр–авг, baseline v1 давал PF=1.08, Calmar=5.51

### Найденный баг: %-колонки не доступны в populate_entry_trend

FreqAI удаляет все `%-`-колонки из выходного датафрейма после `freqai.start()`.
V1/V2/V5 проверяли `"%-4h_adx_14" in dataframe.columns` в `has_ml` → всегда False →
откат на нефильтрованный PPR → 11631 трейдов вместо ожидаемых ~2500.

**Решение:** метод `_add_filter_cols()` вызывается в `populate_indicators` ПОСЛЕ
`freqai.start()` и добавляет `adx_4h` и `atr_1d` как обычные колонки (без `%-`).
Эти колонки доступны в `populate_entry_trend`.

```python
# populate_indicators (v2 base):
dataframe = self.freqai.start(dataframe, metadata, self)
dataframe = self._add_filter_cols(dataframe, metadata)  # adx_4h, atr_1d
return dataframe
```

### Результаты

| Стратегия | Трейды | Win% | Profit% | MaxDD | Calmar | Итог |
|-----------|--------|------|---------|-------|--------|------|
| v2 base | 4427 | 37.4% | +10.91% | 12.40% | 4.60 | базовый |
| **V1 ADX>22** | 2627 | 38.6% | **+13.55%** | 10.22% | 6.96 | ✓ |
| V2 dyn thr | 1 | — | -0.06% | — | — | ✗ сломан |
| V3 regime | 4397 | 37.6% | +12.71% | 12.90% | 5.16 | ≈ базовый |
| **V4 ATR tgt** | 2100 | 39.2% | +12.60% | **5.18%** | **12.73** | ⭐ лучший |
| V5 ADX+dyn | 1 | — | -0.06% | — | — | ✗ сломан |
| V6 term str | 3847 | 36.8% | +7.53% | 11.22% | 3.50 | ✗ хуже базы |

### Анализ результатов

**V4 — победитель по риск-метрикам:**
- ATR-нормализованный таргет = `(EMA.shift(-n) - close) / ATR14`
- В боковике: ATR высокий, EMA сдвиг маленький → таргет ≈ 0 → модель молчит
- DD снизился с 12.40% до **5.18%** (-58%), Calmar вырос с 4.60 до **12.73** (+177%)
- Трейдов -52% (2100 vs 4427) — качество важнее количества

**V1 — лучший по абсолютному профиту:**
- ADX(4h) > 22 отсекает "мёртвый рынок"
- +13.55% vs +10.91% у базы, DD 10.22% vs 12.40%
- Calmar 6.96 vs 4.60

**V2/V5 — дизайн-дефект масштаба:**
- Порог = `atr_1d * 0.5` ≈ 1–2.5% (дневной ATR / 2)
- EMA-таргеты типично 0.1–0.3% — в 10× меньше порога → 0 сигналов
- Идея рабочая, нужен множитель 0.05–0.10 вместо 0.50

**V6 — term structure фильтрует полезные краткосрочные тренды:**
- Условие `ema50_16h > ema20_8h` (тренд продолжается за 16h) слишком жёсткое
- Убирает корректные PPR-сигналы на краткосрочных откатах → хуже базы

**V3 — нет улучшения:**
- Режимное взвешивание таргета (×0.2 в нейтральном 4h) не помогло
- Модель не научилась молчать в боковике только через downweighting
- DD 12.90% — даже хуже базового 12.40%

### Параметры XGBoost (текущие, без early stopping)
```json
"n_estimators": 200, "learning_rate": 0.05, "max_depth": 4,
"min_child_weight": 20, "subsample": 0.7, "colsample_bytree": 0.8,
"reg_alpha": 0.1, "reg_lambda": 1.0
```
**Замечание:** `early_stopping_rounds` не задан → всегда 200 деревьев.
Планируется добавить `early_stopping_rounds: 30` + `n_estimators: 500`.

---

---

## 2026-05-12 — Early Stopping: тест на v2 base (EMA % targets)

**Контекст:** Error #25 описывает что ES мониторил train-set (баг), исправлен через `data_name='validation_0'`.
Для ATR-таргетов (V4) вердикт: ES не подходит. Проверяем на стандартных EMA % таргетах.

**Тест:** n_estimators=500, early_stopping_rounds=30 vs baseline n_estimators=200, нет ES.

| Параметр | 200 деревьев (без ES) | 500 деревьев (ES=30) |
|----------|----------------------|----------------------|
| Trades | 4427 | 4298 |
| Win% | 37.4% | 36.3% |
| Profit | **+10.91%** | +3.44% |
| MaxDD | 12.40% | 14.96% |
| Calmar | **4.60** | 1.19 |
| Sharpe | 0.93 | 0.33 |

**Результат: ES значительно ухудшает даже стандартные EMA % таргеты.**
Причина та же: ES делает предсказания более консервативными (меньший разброс вокруг нуля),
меньше значений пересекают порог min_return=0.001 → сигналы теряются не из-за качества, а из-за уверенности.

**Вывод (финальный для всего семейства v2):** `n_estimators=200`, без `early_stopping_rounds`. Конфиг откатан.

---

## Следующие шаги

- [ ] Добавить `early_stopping_rounds: 30`, `n_estimators: 500` в конфиги V4/V1
- [ ] Optuna на кэше V4: оптимизировать `min_atr_move` (0.3–3.0)
- [ ] Исправить V2/V5: множитель 0.05–0.10 вместо 0.50, перетестировать
- [ ] Комбо V4 + ADX фильтр (лучшие идеи из V1 и V4)
