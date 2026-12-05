# Журнал: HMM-группа признаков (`feature_lab/features/hmm.py`)

Группа фич на основе скрытой марковской модели (HMM) для FreqAI (линия PPR).
Цель — дать иной взгляд на «режим рынка», чем группа `regime` (Hurst/ADX/choppiness):
вероятностные состояния, переходы, surprise как детектор слома режима.

---

## 2026-06-12 — ~08:30 — Создание группы + скрининг C1 по всем таргетам

### Что построено
- **Зависимости:** `hmmlearn 0.3.3`, `statsmodels 0.14.6` установлены в системный python3.12
  (`pip install --break-system-packages` — PEP 668; venv в `analytics/` нет).
- **Модуль** `feature_lab/features/hmm.py` (`GROUP="hmm"`, `build(df)`), **16 фич**, 3 семейства:
  - **volregime** (2-state, vol-обсервация): `hl_volregime_p_high/_surprise/_dwell/_pswitch`,
    `sm_volregime_p_high/_surprise` (Hamilton MarkovRegression, switching variance).
  - **surprise** (детектор слома, obs=доходность): `hl_surprise`, `hl_entropy`, `sm_surprise`.
  - **regime3** (3-state Gaussian HMM на `[log_ret, realized_vol]`, hmmlearn):
    `hl_regime3_p0/p1/p2/_state/_exp_ret/_exp_vol/_surprise` (состояния упорядочены по ср. доходности).
- `hl_` = hmmlearn, `sm_` = statsmodels. Pipeline добавляет префикс `hmm__`.

### ⚠️ Режим обучения — C1 (GLOBAL FIT, LOOKAHEAD LEAK)
Модель фитится один раз на всём окне, posteriors — сглаженные (forward-backward).
Осознанный leak: задача скрининга — «есть ли сигнал», НЕ прод-готовность.
**perm здесь нельзя интерпретировать как готовность к live.** Causal (C2: forward-only /
`filtered_marginal_probabilities`) — отдельный шаг для выживших.

### Скрининг
- `batch_run_fl_hmm.py`: BTC/USDT 1h, `20250101-20260101`, ~31 таргет × 2 маски
  (`always_on` Stage 1 = 8784 бара; `ppr_any` Stage 2 = 579 баров), horizon=24.
- HMM-фичи строятся ОДИН раз (~10s, EM statsmodels доминирует), use_reduced=false (без PCA).
- Результаты: `runs/feature_lab/hmm_screen_20260612_083153/`
  (`<mask>_perm_matrix.csv`, `<mask>_mi_matrix.csv`, `report_<mask>.md`).
- Визуальная проверка: `runs/feature_lab/20260612_082907_hmm_screen_regime_persistence_btc/`
  (report.md + hexbin/MI-vs-perm плоты).

### Итоги скрининга (presence across 31 targets)

**Кросс-библиотечная валидация:** на `regime_persistence` топ-2 фичи — `hl_volregime_p_high`
(perm 0.0367) и `sm_volregime_p_high` (0.0366), почти идентичны → hmmlearn и statsmodels
независимо ловят один vol-режим. Дизайн сравнения подтверждён.

**Лидеры по частоте присутствия (always_on / ppr_any):**
| Feature | freq always_on | freq ppr_any |
|---|---|---|
| `hl_regime3_surprise` | 30 | 14 |
| `sm_volregime_p_high` | 26 | 17 |
| `hl_entropy` | 26 | 10 |
| `hl_surprise` | 26 | 13 |
| `sm_volregime_surprise` | 26 | 13 |
| `hl_volregime_p_high` | 16 | 13 |
| `hl_regime3_exp_vol` | 12 (med perm 0.064) | 16 |

**Кандидаты на отсев — freq = 0 в ОБЕИХ масках:**
- `hl_volregime_pswitch` — только 2 различных значения (1−a_ss), нет сигнала.
- `hl_regime3_exp_ret` — ожидаемая доходность per-bar ≈ шум.
- `sm_surprise` — дубликат `sm_volregime_surprise` (оба из log_ret), corr-фильтр убивает всегда.

**⚠️ Артефакт leak/механики на vol-таргетах:** на `atr_ratio`/`realized_vol_ratio`/`parkinson_natr`/
`bb_width_change`/`volume_regime_shift`/`abs_return` perm аномально высок (0.4–1.5). Это НЕ эдж:
HMM-фичи сами выведены из realized_vol, а таргет = будущая волатильность → почти тождество + C1 leak.
**Настоящий сигнал — на НЕ-vol таргетах** (regime_persistence, ppr_native, directional/return).

### Решение
**Отложено** — пользователь принимает решение «кто выживший» отдельно по этому отчёту.
После отбора выживших → перевод на causal C2 → multipair-валидация (per-pair → between-pairs).

---

## 2026-06-12 — ~09:40 — Скрининг-КАМПАНИЯ (план v2): максимум вариантов до обучения

По запросу пользователя расширили скрининг до полной кампании по осям пространства вариантов
(Feature Lab = исчерпать варианты дёшево до дорогого обучения FreqAI).

### Расширение модуля → 61 фича
`features/hmm.py` теперь: obs(vol/ret/rv/trend) × k(2/3/4) × TF(1h/4h/1d) × lib(hl/sm)
+ multi-TF agreement (mtf_volagree_1h4h/1h1d, mtf_voldiff, mtf_rvstate). Build ~34s/пара, NaN<3%.
Старшие ТФ (4h/1d) резэмплятся из 1h, режим мапится на 1h reindex(ffill). C1 (leak) сохранён.
Имена: `<lib>_<obs><k>_<tf>_<output>`.

### Round 1 Discovery — `runs/feature_lab/hmm_r1_discovery_20260612_093451/`
BTC+ETH+SOL+BAND+ZEC × 2 маски (always_on/ppr_any) × 25 не-vol таргетов. 25/25 отобрано везде.
Параметризованный `batch_run_fl_hmm.py --pairs r1 --targets nonvol`.

**🏆 ГЛАВНЫЙ ВЫВОД: старшие ТФ доминируют.** Топ-фичи по presence (5/5 пар, обе маски) —
**1d и 4h**, а не 1h:
| Фича | total_hits always_on / ppr | median_perm |
|---|---|---|
| `hl_rv3_1d_surprise` | 92 / 65 | 0.028 / 0.042 |
| `hl_rv3_1d_p2` | 90 / 65 | 0.014 / 0.013 |
| `hl_rv3_4h_p0` | 83 / 50 | 0.008 |
| `hl_vol2_1d_surprise` | 76 / 59 | 0.017 / 0.010 |
| `hl_rv3_4h_surprise` | 74 / 42 | 0.004 / 0.009 |
| `sm_vol3_1h_phigh` | 64 / 56 | 0.006 / 0.009 |
| `hl_trend3_1h_p1/p2` | 71-73 / 43-54 | 0.006-0.019 |
| `mtf_volagree_1h1d/1h4h` | 51-58 / 37-38 | 0.005 |

**Выводы Round 1:**
- **Daily (1d) regime3 surprise + posteriors** — сильнейшее семейство. Старший ТФ несёт больше сигнала.
- **4h regime3** — второй по силе. Multi-TF agreement фичи выживают 5/5 — добавляют ценность.
- **statsmodels `sm_vol3_1h_phigh`** в топе → обе библиотеки нужны (подтверждение для абляции).
- **Слабые:** `*_state` (категориальный Viterbi, median_perm ~0.0001-0.001) ≪ posteriors/surprise.
  `hl_rv3_*_state`, `sm_vol3_1h_surprise` — кандидаты на отсев.
- trend-обсервация (`hl_trend2/3_1h`) даёт самостоятельный сигнал (directional регрессия).

### Кандидаты-выжившие для Round 2 (multipair × 36 пар)
~20 фич: 1d/4h regime3 (surprise+posteriors), vol2_1d/4h surprise, sm_vol3_1h_phigh,
trend2/3_1h, vol2_1h dwell/entropy, ret2/3_1h surprise, rv2_1h_phigh, mtf_volagree_1h1d/4h.

### Round 3 — Абляция библиотек (`hmm_ablation.py`) — `runs/feature_lab/hmm_ablation_20260612_095717/`
OOS R² (TimeSeriesSplit XGBoost) наборов {HL}/{SM}/{BOTH} на 4 таргетах × 3 пары.
**Все R² отрицательные** (HMM-фичи САМОСТОЯТЕЛЬНО не бьют baseline-среднее):
- mean R²_hl = −0.18 | R²_sm = −0.05 | R²_both = −0.17
- Matched-pair (1-vs-1, vol-режим): sm чуть лучше hl во ВСЕХ 12, но обе < 0; **hl+sm хуже sm** (синергии нет)
- **Вывод:** permutation/presence ≠ предсказательная сила. Большой hl-набор (55) переобучается;
  малый sm-набор (6) обобщает лучше. «Оставлять обе» в standalone-смысле OOS не подтверждается.

### Round 5 — Инкрементальная абляция (`hmm_incremental.py`) — `runs/feature_lab/hmm_incremental_20260612_100439/`
РЕШАЮЩИЙ тест: `baseline (147 фич: momentum/trend/volatility/regime/returns/micro/divergence)`
vs `baseline + 12 топ-HMM`, OOS R² на 5 таргетах × 4 пары.
**lift>0 в 16/20, mean lift = +0.0228**, ВСЕ 5 таргетов в плюс по среднему:
forward_sortino +0.027, atr_hit_21 +0.026, time_to_tp +0.024, ppr_native +0.019, regime_persist +0.019.
Сильнее всего на трудных таргетах (barrier/sortino), где режим-контекст важен.
**Вывод: HMM-фичи зарабатывают место КАК КОНТЕКСТНЫЕ (add-on), не standalone.** Даже поверх causal
`regime` (Hurst/ADX) добавляют → ловят то, чего там нет.

### Round 2 — Multipair robustness (`batch_run_fl_hmm.py --pairs all`) — `runs/feature_lab/hmm_r2_multipair_20260612_100341/`
22 выживших × **36 пар** × 2 маски × 8 таргетов (r2sub). Почти все выжившие — в **30–36/36 пар** обеих масок.
36/36 в ОБЕИХ масках: `hl_rv3_4h_surprise`, `hl_rv3_1d_surprise`, `sm_vol3_1h_phigh`, `hl_trend2_1h_surprise`,
`hl_rv2_1h_phigh`. Высшая median_perm: 1d/4h surprise (0.018–0.026), trend3_p2 (0.013–0.017).
**Вывод: универсальные предикторы, не пара-специфичные. statsmodels (`sm_vol3`) робастен 36/36 → библиотека нужна.**

---

## 🏁 ИТОГ КАМПАНИИ (трёхслойная картина HMM)

1. **Standalone (R3):** слабые, OOS R² < 0 — не предикторы в одиночку.
2. **Incremental (R5):** +0.02 R² стабильно (16/20) поверх 147-фич baseline — **контекстная ценность есть**.
3. **Robustness (R1/R2):** выжившие селектируются в 30–36/36 пар обеих масок — универсальны.
4. **Таймфреймы:** старшие ТФ (1d/4h) regime3 surprise/posteriors — сильнейшее семейство.
5. **Библиотеки:** обе вносят вклад; рабочий набор = смесь higher-TF `hl` + `sm_vol3`; **держать МАЛО фич** (≈12, не 55).

**Рекомендованный набор выживших (≈12, для гейта C2):**
`hl_rv3_1d_surprise`, `hl_rv3_4h_surprise`, `hl_vol2_1d_surprise`, `hl_rv3_1d_p2`, `hl_rv3_4h_p0`,
`sm_vol3_1h_phigh`, `hl_trend3_1h_p2`, `hl_trend2_1h_phigh`, `hl_trend2_1h_dwell`,
`hl_vol2_1h_entropy`, `hl_ret2_1h_surprise`, `hl_rv2_1h_phigh`.

**Кандидаты на отсев (подтверждены):** `*_expret/_expvol` (0/0), `*_state` (Viterbi, perm~0.0001),
`hl_vol2_1h_phigh` (вытеснен старшими ТФ), `sm_surprise`/`sm_ret2`/`sm_vol2_surprise` (слабые/дубли).

**⚠️ ГЕЙТ перед обучением FreqAI:** всё это C1 (leak). Финальная проверка — повторить Round 5 (инкремент)
на **C2 (causal: forward-only posteriors + shift(1) на старших ТФ)**. Если +0.02 lift устоит без leak →
переносить ≈12 фич в стратегию. Решение «кто выживший» и запуск C2 — за пользователем.

---

## 2026-06-12 — ~12:50 — ⛔ АУДИТ ОПРОВЕРГ ВЫВОД КАМПАНИИ: lift был во многом утечкой

Самокритичный аудит кода + валидация числами. **Главный вывод кампании («HMM зарабатывают место,
+0.02 lift, старшие ТФ доминируют») — артефакт утечки. После её устранения сигнал ≈ плацебо.**

### Найденные дефекты
- **P1 (критичный):** intraday-утечка в TF-фичах. `_tf_block` раздавал бар дня D (со всем днём)
  на все часы дня D без `shift(1)`. corr(`hl_rv3_1d_surprise`, вола ОСТАТКА дня = будущее) = **+0.39**,
  4h = +0.36. Ранг утечки (1d>4h>1h) точно совпал с «доминированием старших ТФ» → вывод был ложным.
- **P2:** presence-порог `final = perm[perm>0]` + `final_top_n=30` при 22 фичах → «в final» = всё с perm>0.
  «Робастность 36/36 пар» переоценена (плацебо проходит тот же порог).
- **P3:** permutation_rank считает важности даже при R²<0 модели → ранги Round 0/1/2 частично шум.

### Fix P1 + валидация (`hmm_validate.py` → `runs/feature_lab/hmm_validate_20260612_125653/`)
Добавлен флаг `hmm.build(causal_tf=True)` → `shift(1)` на TF (убирает intraday-leak; остаётся
принятый C1 smoothing-leak — т.е. lift_causal это ВЕРХНЯЯ оценка). Инкремент в 3 версиях:
| | mean lift |
|---|---|
| legacy (с утечкой) — «успех кампании» | **+0.0226** |
| causal (утечка убрана) | **−0.0098** |
| placebo (циркулярный сдвиг, нуль) | **−0.0144** |
- lift_causal > placebo_p95 лишь в **6/16**. causal сохранил −43% legacy-lift.
- **`forward_sortino` — 100% утечка:** legacy +0.04…+0.08 → causal −0.05…−0.08 (leaky vol-фичи
  предсказывали будущую волу в составе sortino).
- **Остаточный реальный сигнал, тонкий:** `ppr_native_structural` бьёт плацебо в 3/4 пар
  (+0.013…+0.018); SOL `regime_persistence` +0.096. Но пара-зависимо и в пределах высокого шума
  (плацебо p95 доходит до +0.119 — оценка R² очень шумная: 4 фолда, 1 год, overlap horizon).

### ИСПРАВЛЕННЫЙ вердикт
- ⛔ «HMM как блок добавляют ценность» — **ОТКЛОНЕНО** (causal-lift ≈ плацебо, и это ещё верхняя оценка).
- ⛔ «Старшие ТФ доминируют» — **артефакт утечки** (ранг ТФ = ранг утечки).
- ⚠️ Возможен тонкий реальный сигнал именно на **`ppr_native_structural`** (целевой PPR-паттерн) —
  требует отдельной строгой проверки (clean-only фичи + purged CV + больше пар).
- ✅ Standalone-слабость (R3, R²<0) — устояла (утечка только завышала).
- ✅ Методологический урок: presence/permutation Feature Lab без skill-gate и без leak-аудита
  даёт ложные позитивы. Нужны: skill-gate (perm валиден при R²>0), purged CV, плацебо-калибровка.

### Что проверить дальше (если продолжать HMM)
1. **Clean-only набор:** исключить заражённые raw-daily-return фичи, оставить `hl_vol2_1d_surprise`
   (rolling-10d, НЕ заражена) + 1h-фичи → отделить «HMM бесполезен» от «наши leaky-фичи всё испортили».
2. **Фокус на `ppr_native_structural`** + purged CV (embargo=horizon) + 10+ пар + 3 сида EM.
3. Настоящий **C2** (forward-filtered posteriors, не smoothed) — текущий causal_tf это лишь верхняя оценка.
4. **Skill-gate в `run_selection`** (общий fix Feature Lab, не только HMM).
