# `analytics/signals/` — общая библиотека сигнальных масок

## Назначение

Каждый файл в этой папке = одно определение торгового сигнала (паттерн, событие, условие входа). Эта же библиотека используется в трёх местах:

1. **Target Lab** — IC, Oracle Sharpe и Stability считаются только на барах где маска `True`
2. **Feature Lab** — MI и permutation importance считаются только на тех же барах
3. **FreqAI стратегия** — `populate_entry_trend` импортирует ту же функцию для определения входа

**Один источник правды** от гипотезы до боевой стратегии. Никакого дублирования формул.

---

## Формат файла

```python
# analytics/signals/<short_name>.py
"""Краткое описание паттерна одной строкой."""
import pandas as pd


def compute(df: pd.DataFrame) -> pd.Series:
    """Возвращает bool Series, True там где сигнал активен."""
    # ... pandas-логика над df.open / high / low / close / volume ...
    return mask  # длина = len(df), индекс = df.index, dtype = bool
```

**Жёсткие правила:**
- Одна функция `compute(df)` — никаких params, классов, конфигов
- Возвращает `pd.Series` с длиной равной длине входного df и индексом совпадающим с df.index
- Использует только колонки `open, high, low, close, volume, date` и их `.shift(N)` (N ≥ 1)
- **Никаких** обращений к будущим барам (`.shift(-N)` запрещён)
- Никакого NaN-fill — лидирующие NaN от shift() допустимы, резолвер их обработает

---

## Использование в Target Lab

```yaml
# analytics/target_lab/configs/<name>.yaml
target_module: atr_hit_21
mask: ppr_long                       # имя модуля из signals/

variants:
  - name: N12_TP2_SL1
    target_params: {horizon: 12, TP_K: 2.0, SL_K: 1.0}
```

В CLI Target Lab перед вычислением IC/Oracle:

```python
from analytics.signals import resolve_mask
mask = resolve_mask(cfg.get("mask"), df)
target  = target.where(mask)         # NaN на барах вне маски
feature = feature.where(mask)
```

Метрики IC, Oracle Sharpe, WR, Stability считаются автоматически по non-NaN значениям.

---

## Использование в Feature Lab

```yaml
# analytics/feature_lab/configs/<name>.yaml
target:
  module: atr_hit_21
  params: {horizon: 12, TP_K: 2.0, SL_K: 1.0}

mask: ppr_long                       # ТО ЖЕ САМОЕ что в Target Lab

groups: [trend, momentum, regime, volatility, returns]
```

В `run_selection` маска применяется к X и y перед MI и permutation.

**Опциональный dual-режим** — диагностика поведения фичи на anti-mask барах:

```yaml
mask: ppr_long
mask_diagnostic: dual               # считать perm на mask И anti-mask
```

Фичи с противоположным знаком perm на anti-mask **отбраковываются** из `selected_features.yaml` — это защита от distributional shift (см. ниже).

---

## Использование в FreqAI стратегии

```python
# user-data-ai/strategies/PPRFreqAI_*.py
from analytics.signals.ppr_long import compute as ppr_long_signal
from analytics.signals.ppr_short import compute as ppr_short_signal


class PPRFreqAI_v9_fl(IStrategy):
    def populate_indicators(self, dataframe, metadata):
        dataframe["ppr_long"]  = ppr_long_signal(dataframe)
        dataframe["ppr_short"] = ppr_short_signal(dataframe)
        # ... freqai.start(...)
        return dataframe

    def populate_entry_trend(self, dataframe, metadata):
        dataframe.loc[
            dataframe["ppr_long"] & (dataframe["&-tp_long"] > 0.60),
            "enter_long"
        ] = 1
        return dataframe
```

**Та же функция** что в Target Lab и Feature Lab — гарантия что обученная модель применяется к тем же барам на которых отбирались фичи.

---

## ⛔ КРИТИЧЕСКИЙ ЗАПРЕТ — маска не идёт в `set_freqai_targets`

В стратегии **НЕЛЬЗЯ** делать так:

```python
# ❌ ЗАПРЕЩЁНО — приведёт к развалу обучения
def set_freqai_targets(self, df, metadata, **kwargs):
    target = compute_target(df)
    mask = ppr_long_signal(df) | ppr_short_signal(df)
    target = target.where(mask)                    # NaN на 93% баров
    df["&-tp_target"] = target
    return df
```

**Почему запрещено** (правило из `agent/workflows/freqai-errors-reference.md`):

1. FreqAI дропает все строки с NaN в `&-target` → остаётся 2–5% (только PPR-бары)
2. На 300–500 строках VarianceThreshold убивает многие фичи (становятся константами)
3. DI/DBSCAN/SVM outlier-детекторы съедают ещё 30–50%
4. Итог: 150–250 строк при 60–100 фичах → переобучение гарантировано

**Правильный подход в стратегии:**

```python
# ✅ ПРАВИЛЬНО — таргет на всех барах, баланс через sample_weight
def set_freqai_targets(self, df, metadata, **kwargs):
    target = compute_target(df)                    # без маски, на всех барах
    df["&-tp_long"]  = target_long
    df["&-tp_short"] = target_short
    return df
```

Балансировка делается через **`sample_weight × N` на маске-барах** (механизм v9: патч `XGBoostRegressorMultiTarget` с параметром `ppr_sample_weight_multiplier` в конфиге FreqAI).

**Маска применяется только на этапах исследования** (Target Lab + Feature Lab) и в `populate_entry_trend` (для фильтра входов).

---

## Distributional shift и dual-диагностика

Маска в Feature Lab отбирает фичи которые предсказывают исход на mask-барах. Но модель обучается на ВСЕХ барах (через sample_weight, не через NaN). Возможны три варианта поведения фичи на не-mask барах:

| Вариант | Поведение | Что делает модель |
|---------|-----------|-------------------|
| 1 | Тот же знак perm на mask и anti-mask | Учит единое правило, отлично работает |
| 2 | Сильный perm на mask, ≈0 на anti-mask | Учит условное правило, работает |
| 3 | **Противоположный знак** perm на mask и anti-mask | **Деградирует** — non-mask голос противоречит mask голосу |

`mask_diagnostic: dual` отбраковывает вариант 3 автоматически — фичи с противоположным знаком perm не попадают в финальный `selected_features.yaml`.

---

## Inline expression (без отдельного файла)

Для быстрых гипотез / новых паттернов можно задать маску прямо в YAML, без создания файла:

```yaml
mask: "(close > high.shift(1)) & (low.shift(1) < low.shift(2)) & (close.shift(1) < open.shift(1))"
```

Резолвер автоматически определит выражение по наличию операторов и выполнит через `df.eval()`.

Когда гипотеза подтвердилась — выноси в отдельный файл `signals/<name>.py` чтобы можно было переиспользовать.

---

## Текущая библиотека

| Файл | Что делает |
|------|-----------|
| `always_on.py` | True на всех барах (default для не-паттерн стратегий) |
| `ppr_long.py` | Price Pivot Reversal long (бычий 3-свечной разворот) |
| `ppr_short.py` | Price Pivot Reversal short (медвежий 3-свечной разворот) |
| `ppr_any.py` | Объединение PPR long и short |
| `pinbar_long.py` | PinBar Hammer: нижняя тень ≥ 2× тела, верхняя ≤ 0.5× тела |
| `pinbar_short.py` | PinBar Shooting Star: верхняя тень ≥ 2× тела, нижняя ≤ 0.5× тела |
| `pinbar_any.py` | Объединение Hammer и Shooting Star |
| `ppr_pinbar_any.py` | PPR any ∪ PinBar any — универсальная маска разворота |
| `_ma_cross_core.py` | ⚙️ ядро паттерна «крест средних» (не сигнал): формулы + словарь `PRIMARY` = рабочая конфигурация линии MACross |
| `ma_cross_any.py` / `_long` / `_short` | Пересечение средних конфигурации `PRIMARY` (сейчас EMA10/50); `direction()` даёт знак сделки |
| `ma_cross_e5_20_any.py` | EMA5/20 — контрольная ветка «паттерн без базового эджа» (много событий, PF < 1) |
| `ma_cross_e20_100_any.py` | EMA20/100 — медленная ветка матрицы M1 |
