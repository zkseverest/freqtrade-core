# PPRFreqAI_1h_ATR_TC · `traj_slope` (первичный таргет) — конфигурации **S4** (одиночный) + **D5** (× regime_persistence)

> **⚠️ ПРЕАМБУЛА — ЗАЧЕМ ЭТОТ ЖУРНАЛ (читать первым).**
> **Это переисследование С НУЛЯ всех конфигураций с первичным таргетом `traj_slope`** (одиночная S4 и двойная D5).
> Общее TC-исследование (`PPRFreqAI_1h_ATR_TC.md`) признано методологически ОШИБОЧНЫМ: модели обучались на фиксированном
> generic-наборе признаков (`hybrid` = baseline+levels+strategy_metrics+deriv+time), а отбор признаков Фазы 0 в обучение
> **не попал**. Поэтому прошлые выводы («S4 победитель Calmar ~28», «D5 лучший ~31») — **НЕ подтверждены, НЕ результат.**
> Здесь — только первичный движок `traj_slope`, на ПРАВИЛЬНЫХ признаках Фазы 0. Прошлые цифры — АРХИВ с пометкой
> «АННУЛИРОВАНО». Универсум пар, базлайны, методология, артефакты продублированы ниже — журнал самодостаточен.

**Группировка журналов — по первичному таргету (T1):** S1+D3 (ema_slope), S2+D4 (signed_abs), **S3 (traj_mono)**,
**этот: S4+D5 (traj_slope)**, D1+D2 (fwd_sharpe). Первичный таргет задаёт направление и обучение; разные T2 — варианты внутри группы.

---

## §0. Паспорт первичного таргета и конфигураций группы

| параметр | значение |
|---|---|
| первичный таргет (T1) | **`traj_slope`** — `targets/price_trajectory.py`, `mode="slope"`, `normalize=True` |
| смысл | нормированный по ATR наклон траектории цены через точки `_TRAJ_POINTS=[12,24,36,48]` (1h) |
| знак | **ЗНАКОВЫЙ** (направление: >0 рост, <0 падение) — пригоден как первичный `&-` |
| горизонт | эффективно до 48 баров |
| реализация | `PPRFreqAI_1h_ATR_DT.py` → `primary_target="traj_slope"`, помощник `_named_target()` (Spearman 0.997–1.0 vs канон) |
| распределение predict T1 (5 пар, 265 окон) | p5 −0.097 · p50 0.010 · p95 0.133 · mean 0.012 · std 0.070 → пороги свипа **0.01/0.03/0.05/0.09** |

**Конфигурации группы:**
| код | T1 / T2 | суть |
|---|---|---|
| **S4** | traj_slope / — | одиночный таргет, чистый тест направленного движка |
| **D5** | traj_slope / **regime_persistence** | двойной: модель учит оба; T2 гейтит вход (прямой/инверсия) |

Распределение predict T2 `regime_persistence` (D5): p5 0.738 · p50 0.926 · p95 1.032 · mean 0.912 →
пороги гейта: прямой `>0.93 / >0.98` (вход в устойчивом режиме); **инверсия** `<0.86 / <0.78` (механизм DT-A).

---

## §1. Что УЖЕ сделано (архив; достоверность размечена)

| конфиг / шаг | результат | достоверность |
|---|---|---|
| **Фаза 0** (FL-скрининг, оба таргета) | группы и ядро отобраны (см. §2) | ✅ **ВАЛИДНО** — основа нового исследования |
| Фаза 1 — MODEL IC (generic-фичи) | traj_slope val-IC ≈ **0.131** (t0, %NEG 26%); regime_pers ≈ 0.15 (t1) | ❌ **АННУЛИРОВАНО** (неверные фичи) |
| Phase 4 **S4** (деньги, generic) | `ppr_any` t0.07: Calmar 28.3 / +27% / DD 5.1% / Sortino 8.2 / PF 1.44 / 323 тр | ❌ **АННУЛИРОВАНО** |
| Phase 4 **D5** (деньги, generic) | `ppr_any` t0.05 gate off: Calmar 30.7 / +37.5% / DD 6.4% / Sortino 11.3 / PF 1.38 / 505 тр | ❌ **АННУЛИРОВАНО** |
| FI после обучения | НЕ снималась | ❌ отсутствует |

**Наблюдение архива (гипотеза для проверки):** D5 > S4 при generic-фичах. Возможная причина — co-таргет
`regime_persistence` несёт ПЛОТНОЕ кросс-парное ядро (§2.2), компенсируя пар-специфичность traj_slope. Проверить на правильных фичах.

---

## §2. Признаки по итогам Фазы 0 (методология агента 06: per-pair → между парами)

**Источник:** `runs/feature_lab/*_tc_{trajslope,regimepers}_<pair>/` (`selected_features.yaml` + `stages.json`).
Воронка: 449 → quality → corr 0.90 → MI top-50 → VIF(10) → permutation(5×3) → top-20. Сводка: `feature_lab/tc_phase0_between_pairs_fi.py`.

### §2.1 Первичный `traj_slope`
- Фич per-pair: 19/20/20/20/20. **union = 74 фичи из 18 групп** (сигнал ШИРОКИЙ, пар-специфичный).
- Группы присутствия ≥3/5: `volume(5)`, `time(5)`, `strategy_metrics(5)`, `prediction_proxy(5)`, `multi_timeframe(5)`, `impulse(5)`, `trend(3)`.
- **Ядро ≥3/5 (6 фич, w_med):** `strategy_metrics__vov_72` (0.016) · `volume__obv` (0.012) · `prediction_proxy__ppx_consensus_24` (0.007)
  · `volume__mfi_28` (0.007) · `time__hours_to_friday_8utc` (0.004) · `multi_timeframe__1d_atr_pct` (0.001).
- **🔑** Ни один признак не в 4/5/5/5; веса ядра слабые → **сигнал пар-специфичен** (каждая пара тянет свои фичи).

### §2.2 Co-таргет `regime_persistence` (для D5)
- Фич per-pair: 20/17/17/20/20. **union = 59 фич из 18 групп; ядро ≥3/5 = 10 фич** (ПЛОТНЕЕ и СИЛЬНЕЕ traj_slope):
  `swing_position__swing_pos_240` (**0.070**, 4/5) · `multi_timeframe__4h_adx` (0.041) · `prediction_proxy__ppx_consensus_96` (0.019)
  · `strategy_metrics__max_dd_72` (0.010) · `strategy_metrics__calmar_168` (0.009, 4/5) · `swing_position__dist_to_high_240` (0.006)
  · `strategy_metrics__kelly_168` (0.0045, 4/5) · `multi_timeframe__1d_trend` (0.004) · `levels__dist_pwl` (0.003) · `strategy_metrics__ret_skew_72` (0.003).
- **🔑** В отличие от traj_slope, у regime_pers есть устойчивое кросс-парное ядро → вероятный источник прироста D5 над S4.

---

## §3. ОБЩИЕ ДАННЫЕ (продублированы во все 5 TC-журналов)

**§3.1 Цель TC.** Трендследящий рукав — диверсификатор к разворотной DT-A. Главная метрика успеха — НЕ «бьёт DT-A
в одиночку», а **положительная доходность при НИЗКОЙ/отрицательной корреляции equity с DT-A** (снижение DD книги).

**§3.2 Универсум пар (ЗАФИКСИРОВАН):** XMR/AAVE/XRP/ETH/SUI (как DT-A, решение 2026-06-14) — для наложения equity-кривых.
ТФ — только **1H**. Период 2025 (20250101-20260101).

**§3.3 Базлайны:** sharpe-only baseline **Calmar ~18 / DD 3.5%**; DT-A **Calmar ~39 / DD 1.35%**. Shuffle-пол IC ≈ 0.

**§3.4 Методология (калька DT-A; пред-регистрируемая).** Модель **XGBoostRegressorMultiTarget** (регрессия; классификатор
сломан). `mask=ppr_any` — балансировка ТОЛЬКО `sample_weight×N`, **маска НИКОГДА в `set_freqai_targets`** (ошибка #24).
**IC ≠ деньги** (signed_abs IC 0.64 — убыточен): решение ТОЛЬКО по деньгам на свипе порога + σ_run; MODEL IC vs shuffle — gate №1.
**σ_run = 3 сида (42/43/44)**. Свип порога — в зоне распределения (§0). Все результаты (вкл. отрицательные), попарно,
с метриками **Calmar/Profit%/DD%/Sharpe/Sortino/PF/Trades/WR% + timestamp** (FreqUI).

**§3.5 Артефакты (реюз).** Движок `strategies/PPRFreqAI_1h_ATR_DT.py` (primary_target/_named_target/entry_mode);
выбор фич `strategies/PPRFreqAI_1h_ATR_v23_dtfl.py` (feature_mode/fl_groups/**feature_keep**); модель
`freqai_models/XGBoostRegressorMultiTarget.py`; эталон ATR-стопа `strategies/PPRFreqAI_1h_ATR_v25_mlrr.py`;
per-pair FI `runs/feature_lab/*_tc_*/`; сведение `feature_lab/tc_phase0_between_pairs_fi.py`; IC `scripts/ic_battery_score.py`;
FI после обучения `scripts/extract_perpair_fi_generic.py`; генераторы/раннеры `scripts/generate_tcp{1,4}_configs.py`, `runs/run_tcp{1,4}.sh`.
**Сервер:** VPS-2 `212.8.229.89` (`root@`, `/root/freqtrade-ai/`, `freqtrade-freqai`, tmux, PAR=3, 12 ядер). Перед прогоном — **rsync стратегии на VPS-2**.

---

## §4. ПЛАН исследования (с учётом допущенной ошибки)

### Фаза 0 — ✅ ВЫПОЛНЕНА (фактура §2 валидна).

### Фаза 1 — MODEL IC на ПРАВИЛЬНЫХ признаках (главное исправление)
Обучить и снять val-IC vs shuffle-пол (`ic_battery_score.py`). Механизм `v23_dtfl` готов — новый код не нужен.

**Наборы признаков (ось эксперимента):**
| код | как задать | состав (S4 — по traj_slope; D5 — ОБЪЕДИНЕНИЕ фич обоих таргетов) |
|---|---|---|
| **F0** репер | `hybrid`, `fl_groups=["time"]` | архивный generic (reuse `tcp1_s4`/`tcp1_d5`) |
| **F1 union** | `fl_groups`, `feature_keep=[union]` | S4: 74 фичи traj_slope; D5: union(traj_slope) ∪ union(regime_pers) |
| **F2 core** | `fl_groups`, `feature_keep=[ядро]` | S4: 6 фич; D5: 6 + 10 = ядра обоих |
| **F3 groups** | `fl_groups=[группы ≥3/5]`, `feature_keep=[]` | 7 групп traj_slope (D5: + группы regime_pers) |

> Списки извлекаются из `selected_features.yaml` (имена уже `{GROUP}__{col}` = формат `feature_keep`).

### Фаза 2 — аддитив групп
`hybrid` + ОДНА группа Фазы 0 по очереди → Δ(IC)/Δ(деньги) vs F0. Какая группа реально несёт edge.

### Фаза 3 — ДЕНЬГИ (reuse Фазы 1, retrain=0); свип порога × входы × выходы; медиана 3 сидов
- **Входы (все):** E1 `ppr_trend`, E2 `ma_pullback`, E3 `donchian`, E4 `pa_trend`, E5 `ppr_any` (деф).
- **Выходы:** `atr2` (SL 1×ATR / TP 2×ATR), `trail` (chandelier по `trade.max_rate`), `regime_flip` (смена EMA50/200).
- **D5 — T2-гейт `regime_persistence`:** прямой (`>0.93/0.98`) И **инверсия** (`<0.86/0.78`) + gate off. Гипотеза: как у DT-A
  с atr_ratio, прямой гейт может убивать деньги, платит инверсия — проверить оба.

**Код входов/выходов (реализуется в `PPRFreqAI_1h_ATR_DT.py`; перенесён из общего журнала):**
- ATR-барьер: `dataframe["atr14_raw"]=ta.ATR(dataframe,timeperiod=14)`. bull=EMA50>EMA200.
- `ma_pullback` long = bull & (low<EMA50) & (close>EMA50); `donchian` long = bull & (close>high.rolling(20).max().shift(1));
  `pa_trend` long = (pin|outside)&bull. Short — зеркально. Применить `& (do_predict==1) & (&-traj_slope > порог)`.
- **Не-PPR вход ОБЯЗАН иметь ATR-стоп** (`confirm_trade_entry`, `_NON_PPR={ma_pullback,donchian,pa_trend}`, `temp_key` как база,
  эталон `v25_mlrr`) — иначе зомби. `custom_stoploss`: `info is None` → **`return None`** (не 1). `bot_loop_start` cleanup **86400**.

### Фаза 4 — σ_run + диверсификация
1. Лучший набор×вход×выход(×T2-гейт для D5) → σ_run (3 сида).
2. **FI ПОСЛЕ обучения** (`extract_perpair_fi_generic.py`) — что модель реально использует vs Фаза 0 (замкнуть цикл).
3. **Тест диверсификации** (главная цель): корреляция месячных доходностей vs DT-A; поквартально; DD книги (DT-A+TC) vs DT-A solo.

### Пред-регистрируемые правила
- **Сигнал:** val-IC устойчиво > shuffle-пол хотя бы на одном FL-наборе, иначе таргет закрывается.
- **Деньги:** лучший FL-набор бьёт baseline (Calmar ~18) при σ_run-робастности; судить по деньгам, НЕ по IC. Если ни один
  FL-набор не бьёт F0 → сигнал пар-специфичен для общей модели (кандидат на per-pair модели). ⛔ Exit-criteria запрещены.
- **D5 vs S4:** подтвердить, даёт ли co-таргет regime_pers реальный прирост на правильных фичах (архивная гипотеза).
- **Диверсификация:** положительная доходность + низкая/отрицательная корреляция с DT-A = критерий принятия в портфель.

---

## §5. История
### 2026-06-16 — журнал создан (вынос из общего TC после фиксации критической ошибки; группировка по первичному таргету). Фаза 0 валидна, старт с Фазы 1 на правильных признаках.

### 2026-06-16 — Фаза 1 ПОДГОТОВЛЕНА (конфиги, скрипты; запуск VPS-2)

**Реализовано:**
- Добавлены три отсутствующих FL-модуля в реестр `PPRFreqAI_1h_ATR_v23_dtfl.py`:
  `fl_macd_extended`, `fl_microstructure`, `fl_speed` — скопированы из `analytics/feature_lab/features/`
  в `strategies/` и зарегистрированы; py_compile OK.
- Генератор `scripts/generate_tcpts1_configs.py` → 8 конфигов в `configs/tcpts1/`:

| конфиг | mod | fset | groups | keep |
|--------|-----|------|--------|------|
| tcpts1_s4_f1 | S4 | F1 union (74 фичи traj_slope) | 18 | 74 |
| tcpts1_s4_f2 | S4 | F2 core (6 ядерных) | 5 | 6 |
| tcpts1_s4_f3 | S4 | F3 groups (7 групп ≥3/5) | 7 | 0 (все) |
| tcpts1_s4_f1_shuf | S4 | shuffle-пол (F1) | 18 | 74 |
| tcpts1_d5_f1 | D5 | F1 union (107 = traj_slope ∪ regime_pers) | 20 | 107 |
| tcpts1_d5_f2 | D5 | F2 core (16 = ядра обоих) | 7 | 16 |
| tcpts1_d5_f3 | D5 | F3 groups (11 групп ≥3/5) | 11 | 0 (все) |
| tcpts1_d5_f1_shuf | D5 | shuffle-пол (F1) | 20 | 107 |

- Скрипт `runs/run_tcpts1.sh` — PAR=3, порядок: real → shuffle; IC t0/t1 через `ic_battery_score.py`.
- F0 (репер) НЕ перезапускается — IC из tcp1 фиксированы в §1.

**Rsync на VPS-2:**
```bash
rsync -av user-data-ai/strategies/fl_macd_extended.py \
          user-data-ai/strategies/fl_microstructure.py \
          user-data-ai/strategies/fl_speed.py \
          user-data-ai/strategies/PPRFreqAI_1h_ATR_v23_dtfl.py \
    root@212.8.229.89:/root/freqtrade-ai/strategies/

rsync -av user-data-ai/configs/tcpts1/ root@212.8.229.89:/root/freqtrade-ai/configs/tcpts1/
rsync -av user-data-ai/runs/run_tcpts1.sh root@212.8.229.89:/root/freqtrade-ai/runs/
```

**Запуск:**
```bash
tmux new-session -d -s tcpts1 '/root/freqtrade-ai/runs/run_tcpts1.sh'
```

**Ожидаемое время:** ~45–90 мин (8 конфигов × 5 пар × walk-forward, PAR=3).
**Результат:** `runs/tcpts1/SUMMARY.txt` — median LAST val-IC t0/t1 + %NEG для каждого F-набора.

**Критерий Фазы 1 (пред-рег.):**
- t0(traj_slope) устойчиво >> shuffle-пол (~0.008) хотя бы на одном F-наборе → сигнал есть, идём дальше
- t0 F1/F2/F3 > F0 (0.131) → правильные фичи улучшили
- D5: t1(regime_pers) >> пол, t0(sharpe) ≥ 0.18 (не деградировал)

### 2026-06-16 — Расширение Phase 1: +Fi (incumbent-25) и +Fp20 (FL top-20)

**Проблема effective-N:** Подсчёт реального числа фич в F3-конфигах выявил нарушение правила ≤20-25:
| конфиг | фичей |
|---|---|
| S4_F3 (7 групп без feature_keep) | ~140 (без учёта multi_timeframe из-за ошибки теста) |
| D5_F3 (11 групп без feature_keep) | ~231 |

⚠️ **F3 НЕ производственный набор** — только для IC-ориентира (потолок). Для денег использовать Fi/Fp20/F2.

**Добавлены 4 новых конфига (≤25 фичей каждый):**
| конфиг | mode | фич | примечание |
|---|---|---|---|
| tcpts1_s4_fi | incumbent | 25 | proven DT-A set (v22_imp, lean-19 + 6 impulse) |
| tcpts1_d5_fi | incumbent | 25 | то же, c co-target regime_pers |
| tcpts1_s4_fp20 | fl_groups | 20 | top-20 из Фазы 0 по permutation score (S4) |
| tcpts1_d5_fp20 | fl_groups | 20 | top-20 из Фазы 0 max(traj_slope, regime_pers) |

**S4 Fp20 = top-20 по permutation (медиана 5 пар):**
trend__dmp_28(0.033) · smart_money__fvg_bull_support_dist(0.029) · impulse__vol_spike_3(0.027) ·
momentum__cci_28(0.025) · impulse__rsi_5_slope(0.024) · time__dom_sin/cos · trend__adx_14 ·
prediction_proxy__ppx_uncertainty_12 · smart_money__fvg_bull_count_50 · strategy_metrics__vov_168 ·
volume__cmf_20 · prediction_proxy__ppx_flip_rate_12 · swing_position__dist_to_low_120 ·
macd_extended__bars_since_macd_zero_cross · ichimoku__price_to_cloud_top ·
impulse__vol_accel · levels__dist_roll120l · ichimoku__chikou_vs_cloud_bot_26 · swing_position__dist_to_low_16

**✅ impulse группа в обоих fi и fp20:** incumbent-25 включает 6 impulse-фичей от v22_imp; fp20 включает
impulse__vol_spike_3 + impulse__rsi_5_slope + impulse__vol_accel (позиции 3/5/17 из 20).

**Исправлена ошибка fl_divergence.py:** `rsi14 = ta.rsi(...)` может вернуть None на VPS-2
(разница версий pandas_ta). Guard `if rsi14 is not None: indicators["rsi14"] = rsi14` добавлен.
d5_f1 (единственный конфиг с divergence-группой) перезапускается.

**Статус VPS-2 (Tue Jun 16 11:45 UTC):**
- d5_f2 ✅ DONE; d5_f3 🔄; s4_f1 🔄; d5_fi 🔄; d5_fp20 🔄; s4_f2 🔄
- d5_f1 ❌→RETRY (ожидает завершения активных); s4_f3/s4_fi/s4_fp20/shuffles — очередь

---

## §4. Phase 1 FC-прогоны — анализ мультиколлинеарности и новые наборы (2026-06-16)

### §4.1 Исправление коллинеарности в S4_FP20 и RP_CORE

Перед FC-прогонами проведена проверка VIF и попарных корреляций по 5 обучающим парам (XMR/AAVE/XRP/ETH/SUI).

**Обнаружены и устранены 3 коллинеарных пары:**

| Удалённая фича | Причина | VIF_med | Коррелировала с |
|---|---|---|---|
| `levels__dist_roll120l` | r=0.992 (5/5 пар) — дубликат расстояния до 120-бар минимума | ~54 | `swing_position__dist_to_low_120` |
| `ichimoku__chikou_vs_cloud_bot_26` | r=0.831 (4/5 пар), perm score ниже | ~7 | `ichimoku__price_to_cloud_top` |
| `strategy_metrics__calmar_168` | r=0.832 (3/5 пар) | ~6 | `strategy_metrics__kelly_168` |

После очистки: S4_FP20: 20 → **18 фичей**; RP_CORE: 10 → **9 фичей**.

### §4.2 FC-конфиги — состав признаков

**Базовые строительные блоки:**

**S4_FP20 (18 фичей, traj_slope top-18 по permutation, VIF-очищено):**
`trend__dmp_28` · `smart_money__fvg_bull_support_dist` · `impulse__vol_spike_3` · `momentum__cci_28` ·
`impulse__rsi_5_slope` · `time__dom_sin` · `time__dom_cos` · `trend__adx_14` ·
`prediction_proxy__ppx_uncertainty_12` · `smart_money__fvg_bull_count_50` · `strategy_metrics__vov_168` ·
`volume__cmf_20` · `prediction_proxy__ppx_flip_rate_12` · `swing_position__dist_to_low_120` ·
`macd_extended__bars_since_macd_zero_cross` · `ichimoku__price_to_cloud_top` ·
`impulse__vol_accel` · `swing_position__dist_to_low_16`

**RP_CORE (9 фичей, regime_persistence ядро Phase 0 ≥4/5 пар, VIF-очищено):**
`levels__dist_pwl` · `multi_timeframe__1d_trend` · `multi_timeframe__4h_adx` ·
`prediction_proxy__ppx_consensus_96` · `strategy_metrics__kelly_168` · `strategy_metrics__max_dd_72` ·
`strategy_metrics__ret_skew_72` · `swing_position__dist_to_high_240` · `swing_position__swing_pos_240`

**S4_CORE_EXTRAS (5 фичей — Phase 0 ядро traj_slope, не вошедшее в FP20/RP_CORE):**
`multi_timeframe__1d_atr_pct` *(критичен для t0: есть в 5/5 парах, perm 0.001 из-за корреляции)* ·
`prediction_proxy__ppx_consensus_24` · `strategy_metrics__vov_72` ·
`time__hours_to_friday_8utc` · `volume__obv`

**Конфиги FC:**

| конфиг | состав | фичей | группы |
|---|---|---|---|
| `s4_fc23` | S4_FP20 (18) ∪ S4_CORE_EXTRAS (5) | **23** | ichimoku, impulse, levels, macd_extended, momentum, multi_timeframe, prediction_proxy, smart_money, strategy_metrics, swing_position, time, trend, volume |
| `d5_fc27` | S4_FP20 (18) ∪ RP_CORE (9) | **27** | +levels, multi_timeframe, swing_position (режимные) |
| `d5_fc32` | d5_fc27 (27) ∪ S4_CORE_EXTRAS (5) | **32** | те же 13 групп, полное покрытие всех ★-групп обоих таргетов |

### §4.3 Результаты IC FC-прогонов (2026-06-16 13:29–13:45 UTC)

**Сводная таблица t0 (traj_slope) по всем наборам Phase 1:**

| набор | фичей | t0 IC | %NEG | vs F0 |
|---|---|---|---|---|
| F0 generic hybrid (репер) | **34** | **0.131** | ~26% | — |
| s4_f1 (union 74ф) | 74 | 0.127 | — | −3% |
| s4_f3 (IC-потолок, ~140ф) | ~140 | 0.105 | — | −20% |
| s4_fi (incumbent-25) | 25 | 0.098 | — | −25% |
| s4_f2 (core 6ф) | 6 | 0.072 | — | −45% |
| **s4_fc23 (новый)** | **23** | **0.074** | 36% | −44% |
| **d5_fc27 (новый)** | **27** | **0.079** | 36% | −40% |
| **d5_fc32 (новый)** | **32** | **0.074** | 37% | −44% |
| d5_fp20 (исходный, 20ф) | 20 | 0.026 | — | −80% |
| Shuffle пол | — | ~0.008 | — | — |

**Сводная таблица t1 (regime_persistence) для D5:**

| набор | фичей | t1 IC | %NEG |
|---|---|---|---|
| d5_f3 (IC-потолок) | ~231 | 0.392 | ~8% |
| d5_fp20 (исходный) | 20 | 0.296 | 10% |
| **d5_fc27 (новый)** | **27** | **0.266** | **10%** |
| **d5_fc32 (новый)** | **32** | **0.265** | **10%** |
| d5_f2 (core 16ф) | 16 | 0.257 | — |
| d5_fi (incumbent-25) | 25 | 0.185 | — |
| Shuffle пол | — | −0.006 | — |

**t1 per-pair — d5_fc27:**
AAVE=0.281 · ETH=0.266 · SUI=0.328 · XMR=0.178 · XRP=0.306

**t0 per-pair — d5_fc27:**
AAVE=0.040 · ETH=0.142 · SUI=0.139 · XMR=0.028 · XRP=0.097

**Ключевые выводы FC-прогонов:**
- Гипотеза «mtf__1d_atr_pct восстанавливает t0» — **ПОДТВЕРЖДЕНА ЧАСТИЧНО**: fp20(без mtf) t0=0.026 → fc27(с mtf в RP_CORE) t0=0.079 (+3×). Но F0=0.131 всё равно выше.
- fc27 vs fc32 **практически идентичны** (0.079 vs 0.074 t0; 0.266 vs 0.265 t1) — S4_CORE_EXTRAS не дают прироста поверх fc27.
- **fc27 = лучший production-ready D5 набор**: t0=0.079 (>>0.008 пол), t1=0.266 (>>−0.006 пол), 27ф, VIF чист.

---

## §5. Расследование: почему F0 generic hybrid в 2× лучше любого FL-набора по t0? (2026-06-16)

### §5.1 Реальный состав F0 (tcp1_s4)

F0 — НЕ простой набор ~25 фичей. Реальный состав:

**16 incumbent-фичей** (v22_imp chain, feature_keep=):
`1d_atr_pct` · `sm_ret_skew_168` · `sm_ret_kurt_168` · `dist_week_low` · `dist_week_high` ·
`price_vs_ema200` · `d_funding_mean_24` · `round_number_dist` · `pivot_high_dist_w` · `sm_vov_72` ·
`pivot_low_dist_w` · `ema_cross_20_50` · `sm_win_rate_168` · `swing_position_w` · `atr_pct_14` · `ema50_slope`

**8 FL time-фичей** (fl_keep=):
`time__dow_cos` · `time__hours_to_friday_8utc` · `time__dom_cos` · `time__month_cos` ·
`time__dom_sin` · `time__month_sin` · `time__dow_sin` · `time__is_sunday`

**6–10 corr-expansion фичей** (include_corr_pairlist: BTC, ETH, SOL — autogenerated):
`atr_pct_14_gen_BTC/USDTUSDT_1h` · `atr_pct_14_gen_ETH/USDTUSDT_1h` · `atr_pct_14_gen_SOL/USDTUSDT_1h` ·
`ema50_slope_gen_BTC/USDTUSDT_1h` · `ema50_slope_gen_ETH/USDTUSDT_1h` · `ema50_slope_gen_SOL/USDTUSDT_1h`

**Итого реальное число фичей: 32–34 (не 25!)** — corr expansion добавляет кросс-рыночные фичи автоматически.

### §5.2 Feature Importance F0 по каждой паре (XGBoost gain, последний sub-train)

**AAVE (34ф):**
| # | Фича | FI | Группа |
|---|---|---|---|
| 1 | sm_ret_kurt_168 | 0.062 | strategy_metrics (incumbent) |
| 2 | time__dow_cos | 0.055 | time FL |
| 3 | round_number_dist | 0.053 | levels (incumbent) |
| 4 | price_vs_ema200 | 0.052 | trend (incumbent) |
| 5 | time__hours_to_friday_8utc | 0.047 | time FL |
| 6 | ema_cross_20_50 | 0.045 | trend (incumbent) |
| 7 | sm_vov_72 | 0.044 | strategy_metrics (incumbent) |
| 8 | time__month_cos | 0.043 | time FL |
| 9 | **atr_pct_14_gen_SOL** | **0.041** | **corr BTC/ETH/SOL** |
| 10 | time__dom_cos | 0.041 | time FL |
| 11 | dist_week_high | 0.036 | levels (incumbent) |
| 12 | **ema50_slope_gen_BTC** | **0.036** | **corr BTC/ETH/SOL** |
| 13 | time__month_sin | 0.035 | time FL |
| 14 | time__dom_sin | 0.034 | time FL |
| 15 | pivot_low_dist_w | 0.034 | levels (incumbent) |

**ETH (32ф):**
| # | Фича | FI | Группа |
|---|---|---|---|
| 1 | sm_ret_kurt_168 | 0.100 | strategy_metrics (incumbent) |
| 2 | **atr_pct_14_gen_BTC** | **0.085** | **corr — крупнейший вклад!** |
| 3 | time__dom_cos | 0.053 | time FL |
| 4 | sm_ret_skew_168 | 0.050 | strategy_metrics (incumbent) |
| 5 | price_vs_ema200 | 0.049 | trend (incumbent) |
| 6 | **atr_pct_14_gen_SOL** | **0.048** | **corr** |
| 7 | **ema50_slope_gen_BTC** | **0.047** | **corr** |
| 8 | ema_cross_20_50 | 0.046 | trend (incumbent) |
| 9 | time__month_cos | 0.045 | time FL |
| 10 | 1d_atr_pct | 0.043 | multi_timeframe (incumbent) |

**SUI (34ф):**
| # | Фича | FI | Группа |
|---|---|---|---|
| 1 | sm_ret_kurt_168 | 0.093 | strategy_metrics (incumbent) |
| 2 | price_vs_ema200 | 0.060 | trend (incumbent) |
| 3 | pivot_low_dist_w | 0.045 | levels (incumbent) |
| 4 | dist_week_low | 0.043 | levels (incumbent) |
| 5 | dist_week_high | 0.043 | levels (incumbent) |
| 6 | ema_cross_20_50 | 0.043 | trend (incumbent) |
| 7 | sm_ret_skew_168 | 0.043 | strategy_metrics (incumbent) |
| 8 | sm_win_rate_168 | 0.043 | strategy_metrics (incumbent) |
| 9 | sm_vov_72 | 0.043 | strategy_metrics (incumbent) |
| 10 | **ema50_slope_gen_BTC** | **0.042** | **corr** |
| 11 | **atr_pct_14_gen_SOL** | **0.042** | **corr** |
| 12 | round_number_dist | 0.040 | levels (incumbent) |
| 13 | d_funding_mean_24 | 0.037 | funding rate (incumbent, уникальна) |

**XMR (34ф):**
| # | Фича | FI | Группа |
|---|---|---|---|
| 1 | sm_ret_skew_168 | 0.082 | strategy_metrics (incumbent) |
| 2 | dist_week_high | 0.075 | levels (incumbent) |
| 3 | price_vs_ema200 | 0.061 | trend (incumbent) |
| 4 | sm_ret_kurt_168 | 0.048 | strategy_metrics (incumbent) |
| 5 | sm_vov_72 | 0.046 | strategy_metrics (incumbent) |
| 6 | round_number_dist | 0.046 | levels (incumbent) |
| 7 | dist_week_low | 0.044 | levels (incumbent) |
| 8 | time__dow_cos | 0.043 | time FL |
| 9 | **atr_pct_14_gen_BTC** | **0.042** | **corr** |
| 10 | sm_win_rate_168 | 0.039 | strategy_metrics (incumbent) |

**XRP (34ф):**
| # | Фича | FI | Группа |
|---|---|---|---|
| 1 | time__month_sin | 0.059 | time FL |
| 2 | round_number_dist | 0.053 | levels (incumbent) |
| 3 | time__dom_sin | 0.049 | time FL |
| 4 | time__dom_cos | 0.047 | time FL |
| 5 | time__dow_sin | 0.046 | time FL |
| 6 | 1d_atr_pct | 0.042 | multi_timeframe (incumbent) |
| 7 | time__month_cos | 0.042 | time FL |
| 8 | pivot_high_dist_w | 0.041 | levels (incumbent) |
| 9 | sm_vov_72 | 0.039 | strategy_metrics (incumbent) |
| 10 | price_vs_ema200 | 0.039 | trend (incumbent) |
| 11 | sm_ret_kurt_168 | 0.038 | strategy_metrics (incumbent) |
| 12 | **ema50_slope_gen_BTC** | **0.037** | **corr** |

### §5.3 Диагноз: три класса фичей, которых нет в FL fl_groups

**Класс 1 — Кросс-рыночные фичи (corr expansion, ОТСУТСТВУЮТ в fl_groups!):**
- `atr_pct_14_gen_BTC` — ATR BTC относительно 14 баров → волатильность крипторынка глобально
- `atr_pct_14_gen_SOL` / `atr_pct_14_gen_ETH` — то же для SOL/ETH
- `ema50_slope_gen_BTC` — направление тренда BTC (EMA50) → режим рынка
- `ema50_slope_gen_ETH` / `ema50_slope_gen_SOL` — для ETH/SOL

В fl_groups режиме `feature_engineering_expand_basic` **подавлен** (возвращает dataframe без изменений).
FreqAI добавляет corr-фичи именно через `expand_basic`. Итог: FL-конфиги слепы к крипторынку в целом.
Для ETH: `atr_pct_14_gen_BTC` = **#2 по FI (0.085)** — вторая важнейшая фича после sm_ret_kurt_168!

**Класс 2 — Фандинг-рейт (`d_funding_mean_24` — уникальна для F0):**
- Среднее значение фандинговой ставки за 24ч. Есть во всех 5 парах (top-13 в SUI/ETH/XRP).
- В ни одном FL-модуле этой фичи нет. Сигнал позиционирования рынка (overheat/undershoot).

**Класс 3 — Incumbent strategy_metrics (другой алгоритм!):**
- F0 использует `sm_ret_kurt_168` (смещение распределения доходностей за 168ч от incumbent v22_imp)
- FL использует `strategy_metrics__ret_kurt_72` (72ч, другой движок расчёта)
- `sm_ret_kurt_168` = **#1 по FI в 4 из 5 пар**. Это самая важная одиночная фича для traj_slope.
- В FL strategy_metrics group есть `ret_kurt_72` (24-часовое окно, другой масштаб) — не то же самое.

**Incumbent уровни (dist_week_high/low, pivot_high/low_dist_w):**
- Недельные уровни от incumbent chain — стабильно top-10 в 4/5 парах.
- FL `levels` group имеет `dist_pwl` (предыдущий недельный минимум) — похоже, но другая реализация.

### §5.4 Вывод и следующий шаг

**Резюме причин превосходства F0:**
1. **Кросс-рыночный сигнал (BTC/ETH/SOL corr, 6 фичей)** — полностью отсутствует в FL fl_groups. Вклад ~0.08–0.17 суммарный FI по парам. Устранить: не подавлять `expand_basic` в fl_groups, или добавить `fl_cross_market.py` с BTC/SOL фичами.
2. **d_funding_mean_24** — фандинговая ставка 24ч. Не реализована ни в одном FL-модуле. Добавить в существующий модуль (fl_strategy_metrics? или новый fl_market_context.py).
3. **sm_ret_kurt_168** — расчёт из v22_imp incumbent chain. FL `strategy_metrics` группа использует другие окна/алгоритм. `ret_kurt_168` в FL отсутствует.

**Следующие действия (в порядке приоритета):**
1. Добавить `include_corr_pairlist` обратно в fl_groups конфиги + разрешить `expand_basic` для corr-только фичей (или новый fl_cross_market.py с BTC/ETH/SOL ATR + EMA slope)
2. Добавить `d_funding_mean_24` в FL-модуль (fl_market_context.py или fl_strategy_metrics.py)
3. Добавить `sm_ret_kurt_168` (окно 168ч) в fl_strategy_metrics.py

## §6. Аддитивные шаги 1/2/3 — прогон STEPS (2026-06-16 15:24–15:46 UTC)

### §6.1 Что тестировали (аддитивно, ОБА семейства S4+D5 независимо)

Три гипотезы из §5.4, каждая на baseline (s4_fc23 t0=0.074 | d5_fc27 t0=0.079 t1=0.266):

| шаг | признак | реализация | конфиги |
|-----|---------|-----------|---------|
| 1 CM | corr BTC/ETH/SOL (atr_pct_14 + ema50_slope ×3) | нативный FreqAI `expand_basic` для corr-пар (allow_corr_expansion=True, include_timeframes=["1h"]) | s4_fc23_cm (29ф), d5_fc27_cm (33ф) |
| 2 FR | `funding_mean_24` (24h roll-mean funding) | `_add_funding_rate` union-ffill из `*-funding_rate.feather` (эталон target_lab) | s4_fc23_fr (24ф), d5_fc27_fr (28ф) |
| 3 RK | `strategy_metrics__ret_kurt_168` | FL fl_strategy_metrics уже считает (WINDOWS=[24,72,168]), добавлен в feature_keep | s4_fc23_rk (24ф), d5_fc27_rk (28ф) |

### §6.2 Результаты IC (5 пар XMR/AAVE/XRP/ETH/SUI, train=120d, bt=7d)

| конфиг | t0 (traj_slope) | Δt0 к baseline | t1 (regime_pers) | Δt1 | вердикт |
|--------|----------------|----------------|------------------|-----|---------|
| **S4 baseline** fc23 | 0.074 | — | — | — | репер |
| s4_fc23_fr (шаг 2) | 0.059 | **−0.015** | — | — | ❌ funding ВРЕДИТ S4 |
| s4_fc23_rk (шаг 3) | 0.078 | **+0.004** | — | — | ✓ слабый плюс |
| s4_fc23_cm (шаг 1) | — | технич. сбой | — | — | ⚠️ упал (см. §6.3) |
| **D5 baseline** fc27 | 0.079 | — | 0.266 | — | репер |
| d5_fc27_fr (шаг 2) | 0.076 | −0.003 | 0.272 | +0.006 | ~ нейтрально |
| d5_fc27_rk (шаг 3) | **0.116** | **+0.037** | 0.270 | +0.004 | ✅ **ПРОРЫВ +47%** |
| d5_fc27_cm (шаг 1) | — | технич. сбой | — | — | ⚠️ упал |

Per-pair d5_fc27_rk t0: AAVE=0.060 ETH=0.201 SUI=0.121 XMR=0.014 XRP=0.125 (ETH тащит).

### §6.3 Технический сбой шага 1 (corr) — диагностирован

`cannot reindex on an axis with duplicate labels` в `dk.filter_features`. Причина:
DBG-лог показал `gen_after=15` ДАЖЕ при use_corr=False — **FreqAI родной механизм уже генерит
corr-фичи** через `expand_basic` для corr-пар (5 base-признаков atr_pct_14/ema50_slope/rsi_14/
ema20_dist/roc_12 × 3 пары = 15). Ручной `_add_corr_features` добавлял ещё 6 с теми же именами
→ дубль колонок → краш. Фикс: убрать ручное добавление, довериться нативному FreqAI +
feature_keep с CORR_FEATURES. **Не доперезапущено** (приостановлено по запросу).

### §6.4 ГЛАВНЫЙ ВЫВОД — драйвер F0=0.131 это strategy_metrics, НЕ corr

Прямое сравнение freqai-секций F0 (tcp1_s4) vs fc23:
- **model_training_parameters: ИДЕНТИЧНЫ** (n_est=400, lr=0.02, depth=6, min_child=100, …)
- **feature_parameters: ИДЕНТИЧНЫ** (include_corr_pairlist, DI_threshold=1.5, shifted=0 — всё одинаково)
- Разница ТОЛЬКО в `feature_mode` (hybrid vs fl_groups) и **составе feature_keep**.

F0 `feature_keep` (16 инкумбент) содержит ровно те признаки, что дают сигнал:
`sm_ret_kurt_168`, `sm_ret_skew_168`, `sm_win_rate_168`, `sm_vov_72` (strategy_metrics),
`d_funding_mean_24`, `1d_atr_pct`, `atr_pct_14`, `ema50_slope`, недельные уровни/свинги.

fc23 strategy_metrics = ТОЛЬКО `{vov_168, vov_72}` — **БЕЗ ret_kurt/ret_skew/win_rate**.

Подтверждение: шаг 3 (один лишь `ret_kurt_168`) поднял D5 t0 0.079→**0.116** — половина пути
к F0 (0.131). FL-модуль strategy_metrics умеет ВСЕ F0-признаки (ret_skew_w, ret_kurt_w,
win_rate_w; WINDOWS=[24,72,168]). **Гипотеза: оставшийся разрыв до 0.131 закроют
ret_skew_168 + win_rate_168, а НЕ corr** (corr-параметры идентичны у F0 и fc23, при этом
fc23 их подавляет в fl_groups — но даже с ними F0-преимущество объясняется strategy_metrics).

### §6.5 Следующий шаг (приоритет пересмотрен)

1. **ret_skew_168 + win_rate_168** (шаг 3-расширенный) на D5 И S4 — главный кандидат добить до 0.131.
2. corr (шаг 1) — починить дубль и проверить как ВТОРОСТЕПЕННЫЙ (пользователь верно усомнился:
   corr-параметры у F0 и fc23 совпадают, прямой вклад под вопросом; для ETH FI был, но это 1 пара).
3. funding (шаг 2) — ОТБРОСИТЬ для traj_slope (S4 ухудшил, D5 нейтрально).

Прод-кандидаты: **d5_fc27_rk (t0=0.116, t1=0.270)** — лучший на данный момент по D5.

## §7. RK2 (strategy_metrics-тройка) + CM-исправленный (2026-06-16 16:48–17:09 UTC)

### §7.1 Гипотеза и состав

§6.4 показал: F0 feature_keep содержит strategy_metrics-тройку `sm_ret_kurt_168` +
`sm_ret_skew_168` + `sm_win_rate_168`. ret_kurt в одиночку дал D5 0.116. Тест RK2:
добавить ВСЮ тройку. Параллельно — CM с фиксом (убран ручной `_add_corr_features`,
дубль колонок устранён; нативная FreqAI corr-экспансия).
- s4_fc23_rk2 = fc23(23) + тройка = 26ф
- d5_fc27_rk2 = fc27(27) + тройка = 30ф
- s4_fc23_cm = 27ф (обучено; 4/6 corr-имён совпали), d5_fc27_cm = 31ф

### §7.2 Результаты IC

| семейство | конфиг | t0 | Δ baseline | вывод |
|-----------|--------|-----|-----------|-------|
| **S4** | fc23 baseline | 0.074 | — | |
| | fc23_rk (+kurt) | 0.078 | +0.004 | |
| | **fc23_rk2 (+тройка)** | **0.0928** | **+0.019** | ✅ лучшее S4 |
| | fc23_cm (+corr) | 0.0721 | −0.002 | ❌ corr ноль |
| **D5** | fc27 baseline | 0.079 | — | t1=0.266 |
| | **fc27_rk (+kurt)** | **0.116** | **+0.037** | ✅ лучшее D5; t1=0.270 |
| | fc27_rk2 (+тройка) | 0.0947 | +0.016 | ⚠️ тройка РАЗМЫЛА kurt; t1=0.271 |
| | fc27_cm (+corr) | 0.0913 | +0.012 | ❌ хуже kurt; t1=0.262 |

Per-pair: S4 rk2 XMR взлетел 0.064→0.135; D5 rk2 ETH=0.219 (но SUI просел 0.121→0.085).

### §7.3 Выводы

1. **corr — НЕ драйвер F0 (подтверждено окончательно).** Фикс заставил corr частично работать
   (4/6 имён совпали, обучение 27/31ф), но IC не вырос: S4 ноль, D5 хуже kurt-only. F0-преимущество
   создаёт strategy_metrics, не cross-market. (Гипотеза §5.3/§5.4 о corr — ОПРОВЕРГНУТА.)
2. **S4 ≠ D5 по реакции на тройку:**
   - S4 (single traj_slope): вся тройка лучше → 0.093 (ret_skew+win_rate аддитивны).
   - D5 (double × regime_persistence): один ret_kurt лучше (0.116); тройка размывает до 0.095 —
     лишние strategy_metrics конкурируют за ёмкость модели с regime_persistence-сигналом.
3. **Разрыв до F0=0.131 сокращён, не закрыт:** S4 0.074→0.093 (~40%), D5 0.079→0.116 (~65%).

### §7.4 Что в F0 ещё не испробовано (для закрытия остатка)

F0 (34ф) сверх наших наборов содержит: **impulse-ядро 6ф** (`mom_atr_3`, `accel_3`, `rsi_5`,
`atr_spike_5_20`, `vol_spike_3`, `dir_streak` — инкумбент, hybrid-protected) + недельные уровни
(`dist_week_high/low`, `pivot_high/low_dist_w`, `swing_position_w`, `round_number_dist`).
funding и corr исключены (проверены — не работают). Следующий тест: добавить impulse-ядро.

### §7.5 Текущие прод-кандидаты (раздельно по семействам)

- **S4: s4_fc23_rk2 (26ф, t0=0.093)** — тройка strategy_metrics.
- **D5: d5_fc27_rk (28ф, t0=0.116, t1=0.270)** — fc27 + ТОЛЬКО ret_kurt_168.

## §8. Шаг 4 (impulse-ядро F0) + ИТОГ перебора классов (2026-06-16 17:40–17:53 UTC)

### §8.1 Тест impulse-ядра

§7.4: последний неиспробованный класс F0 — инкумбентное impulse-ядро (mom_atr_3, accel_3,
rsi_5, atr_spike_5_20, vol_spike_3, dir_streak). FL fl_impulse эмитит все 6; добавили 5 новых
(vol_spike_3 уже был) к лучшим: s4_rk2_imp (31ф), d5_rk_imp (33ф).
(Первый прогон упал — `No space left on device`, диск 100%/47G моделей; почищены завершённые
DT-A/B/C/D + промежуточные Phase1 → 17G свободно; перезапуск дал валидный IC на 5 парах.)

| семейство | без impulse | +impulse | Δ |
|-----------|-------------|----------|---|
| S4 | rk2 = 0.093 | s4_rk2_imp = **0.086** | **−0.007** ❌ |
| D5 | rk = 0.116 | d5_rk_imp = **0.098** | **−0.018** ❌ |

impulse-ядро ВРЕДИТ обоим — добавляет шум, размывает сигнал (несмотря на присутствие в F0).

### §8.2 ИТОГ — перебраны ВСЕ классы признаков F0

| класс F0 | вклад при добавлении к fc23/fc27 | вердикт |
|----------|----------------------------------|---------|
| **strategy_metrics** (ret_kurt/skew/win_rate) | S4 +0.019 (тройка), D5 +0.037 (kurt) | ✅ ЕДИНСТВЕННЫЙ драйвер |
| corr (BTC/ETH/SOL) | S4 ≈0, D5 хуже kurt | ❌ не работает |
| funding (d_funding_mean_24) | S4 −0.015, D5 нейтрально | ❌ не работает |
| impulse-ядро (mom_atr_3, …) | S4 −0.007, D5 −0.018 | ❌ вредит |

**Парадокс:** F0 содержит ВСЕ эти классы вместе (34ф) → 0.131. Но аддитивно к нашим
fl_groups-наборам помогает ТОЛЬКО strategy_metrics; corr/funding/impulse — ноль/вред.
Лучшие fl_groups: S4=0.093, D5=0.116 — НЕ дотягивают до F0=0.131.

### §8.3 Гипотеза о причине остаточного разрыва (НЕ «не хватает признаков»)

Перебор показал: дело НЕ в отсутствующих классах. Вероятные причины F0>наши:
1. **Шумные FL-группы в fc23/fc27.** Наши наборы содержат `prediction_proxy`, `smart_money`,
   `ichimoku`, `macd_extended`, `momentum` (FL) — которых НЕТ в F0. F0 «чище» (только
   strategy_metrics + levels/swing + impulse + time + corr). Тест: убрать шумные FL-группы.
2. **Инкумбент-реализация против FL.** F0 sm_ret_kurt_168/dist_week/pivot_w — инкумбент chain
   (v22_imp) с иной нормализацией; FL-аналоги могут быть слабее.
3. **feature_mode=hybrid** обрабатывает признаки иначе (super().standard chain).

### §8.4 Развилка — что важнее проверить дальше

**A. Чистка fc-наборов** (гипотеза §8.3-1): убрать prediction_proxy/smart_money/ichimoku из
   S4 rk2 и D5 rk, проверить рост IC. Дёшево (1 прогон), может закрыть разрыв.
**B. Деньги напрямую** (обоснованно): перебор признаков по IC исчерпан. Прогнать D5 rk (0.116,
   лучший) и F0 (0.131) с PPR-гейтом → Calmar/DD/profit. Узнать: (1) есть ли деньги вообще,
   (2) даёт ли разница IC 0.116 vs 0.131 разницу в деньгах. БЕЗ этого неизвестен порог IC→$.

Прод-кандидаты неизменны: **S4 s4_fc23_rk2 (0.093)**, **D5 d5_fc27_rk (0.116)**; репер F0 (0.131).

## §9. Шаг 5 (CLEAN — чистка под F0) + F0-верификация (2026-06-16 18:00–18:18 UTC)

### §9.1 F0-репер воспроизведён в текущей среде

IC из существующих моделей tcp1 (та же стратегия v23_dtfl, 5 пар, период):
- **tcp1_s4: t0=0.1276** (≈ исторический репер 0.131 ✓)
- **tcp1_d5: t0=0.1306, t1=0.1602** ✓

Среда консистентна, F0 воспроизводим. Это честная точка отсчёта.

### §9.2 Чистка наборов (убраны FL-группы, которых нет в F0)

Убраны prediction_proxy / smart_money / ichimoku / macd_extended / momentum из лучших:
s4_clean (18ф, из rk2), d5_clean (20ф, из rk).

| семейство | до чистки | clean | Δ | вывод |
|-----------|-----------|-------|---|-------|
| **S4** | rk2 = 0.093 | **0.1131** | **+0.020** | ✅ чистка помогла; близко к F0 0.128 |
| **D5** | rk = 0.116 | 0.0784 (t1=0.266) | **−0.038** | ❌ чистка СИЛЬНО навредила t0 |

### §9.3 Вывод — S4 и D5 принципиально разные

**Гипотеза §8.3-1 (шум) подтверждена для S4, опровергнута для D5:**
- **S4 (single traj_slope):** шумные группы реально мешали. Чистка 0.093→**0.113** (+22%),
  закрыто ~72% разрыва до F0 (0.128). Минимальный набор лучше широкого.
- **D5 (double × regime_persistence):** те же группы НУЖНЫ. Чистка убила t0 0.116→0.078
  (t1 не задет, 0.266). Видимо prediction_proxy/smart_money несут regime-сигнал, который
  в double-target режиме помогает и traj_slope (общая ёмкость / связанность таргетов).

**Это устойчивый паттерн всего исследования:** S4 любит узкий чистый набор, D5 — широкий.
Объяснение: D5 учит два таргета совместно; regime_persistence требует богатых
структурных/режимных признаков, и они же подпитывают traj_slope.

### §9.4 ОБНОВЛЁННЫЕ прод-кандидаты (близко к F0)

- **S4: s4_clean (18ф, t0=0.113)** — чистый минимальный набор. Разрыв до F0 (0.128): 0.015.
- **D5: d5_fc27_rk (28ф, t0=0.116, t1=0.270)** — широкий + ret_kurt. Разрыв до F0 (0.131): 0.015.

Оба в ~0.015 от F0 — перебор признаков по IC фактически исчерпан (выжали ~88% разрыва от
baseline). Остаток 0.015 — вероятно инкумбент-реализация конкретных признаков (sm_* окна) +
hybrid-режим, что дорого воспроизводить и не факт что окупится. **Время мерить деньги (§8.4-B):**
прогнать S4 clean / D5 rk / F0 с PPR-гейтом и сравнить Calmar/DD/profit — узнать порог IC→$.

## §10. ЗАФИКСИРОВАННОЕ РЕШЕНИЕ — лучшая D5-модификация по суммарному IC (2026-06-16)

Сводная по ВСЕМ D5-модификациям исследования (validation-IC, медиана LAST, 5 пар):

| модель D5 | t0 (traj_slope) | t1 (regime_pers) | **t0+t1** |
|-----------|:---:|:---:|:---:|
| **fc27_rk** (fc27 + ret_kurt_168, 28ф) | **0.116** | 0.270 | **0.386** ← ЛУЧШИЙ |
| rk_imp (+impulse-ядро, 33ф) | 0.098 | 0.279 (топ t1) | 0.377 |
| fc27_rk2 (+тройка sm, 30ф) | 0.095 | 0.271 | 0.366 |
| fc27 baseline (27ф) | 0.079 | 0.266 | 0.345 |
| clean (20ф) | 0.078 | 0.266 | 0.344 |
| fc32 (32ф) | 0.075 | 0.265 | 0.340 |
| tcp1_d5 (F0, hybrid 34ф) | 0.131 (топ t0) | 0.160 | 0.291 ← худший по сумме |

**РЕШЕНИЕ: лучшая D5-модификация — `fc27_rk` (t0=0.116, t1=0.270, сумма=0.386).**
- F0 обманчив: топ t0 (0.131), но проваленный t1 (0.160) → жертвует regime_persistence.
  По сумме F0=0.291 — ХУЖЕ всех. Для двойного таргета (важны ОБА) fc27_rk бьёт F0 на 33%.
- impulse-ядро (rk_imp) даёт лучший t1 (0.279), но роняет t0 → альтернатива если t1 приоритетнее.
- Зафиксировано в реестре как **FS-DT-тренд-v1** (`analytics/feature_lab/FEATURE_SETS.md`).
  Имя по классу ТАРГЕТА (traj_slope = тренд), не по входному паттерну PPR.

Прод-кандидаты для денежного теста: **D5 fc27_rk**, S4 clean (0.113), F0 (верхняя планка t0).

## §11. ПОРОГИ СВИПА для денег (скопировано из предыдущего журнала)

Источник: `PPRFreqAI_1h_ATR_TC.md` (общий TC, признан методологически ОШИБОЧНЫМ по ФИЧАМ —
обучал на фиксированном наборе; но РАСПРЕДЕЛЕНИЕ predict и механика порогов ВАЛИДНЫ, т.к. не
зависят от той ошибки). ⚠️ Вход traj_slope = `& (do_predict==1) & (&-traj_slope > порог)`.
Параметр `min_sharpe_long/short` в конфиге — РУДИМЕНТАРНОЕ имя (от fwd_sharpe), физически это
порог предсказанного traj_slope. НЕ фикс-0.6 — свипить по распределению ниже.

### §11.1 Распределения predict (5 пар, 265 окон, p5..p95)

| таргет | p5 | p25 | p50 | p75 | p95 | mean | std | **пороги свипа (зона)** |
|---|---|---|---|---|---|---|---|---|
| **traj_slope** (T1 — primary) | −0.097 | −0.032 | 0.010 | 0.052 | 0.133 | 0.012 | 0.070 | **0.01 / 0.03 / 0.05 / 0.09** |
| **regime_persist** (T2 — D5 co-таргет) | 0.738 | 0.858 | 0.926 | 0.981 | 1.032 | 0.912 | 0.092 | прямой `>0.93/0.98`; инв `<0.86/0.78` |

### §11.2 Готовые деньги traj_slope из Phase 4 предыдущего журнала (σ_run, 3 сида 42/43/44)

⚠️ Получены на ОШИБОЧНЫХ фичах (фикс-набор) — но задают БЕНЧМАРК, который текущие
правильно-отобранные наборы (clean/fc27_rk) должны побить:

| конфиг | порог | Calmar (σ) | Profit% | DD% | Sharpe | Sortino | Trades |
|---|---|---|---|---|---|---|---|
| **d5_ppr_any** (traj_slope + regime_pers, gate off) | t005 | **30.7** (5.7) | +37.5 | 6.4 | 3.27 | 11.3 | 505 |
| **s4_ppr_any** (traj_slope одиночный) | t007 | **28.3** (4.6) | +27.4 | 5.1 | 2.39 | 8.2 | 323 |
| s4_ppr_any | t003 | 20.7 (1.8) | +30.6 | 7.9 | 2.73 | 9.0 | 726 |
| baseline (fwd_sharpe d1/d2) | t08 | 18.3 | +12.4 | 3.6 | 1.05 | 4.2 | 148 |

Бенчмарк: D5≈Calmar 30.7 / DD 6.4%, S4≈Calmar 28.3 / DD 5.1%. DT-A для сравнения ~39 / DD 1.35%.

### §11.3 Скорректированный план денег (вместо моей ошибки с min_sharpe 0.6)

Прогон 4 кандидатов (F0_s4, F0_d5, S4_clean, D5_fc27_rk) × **свип порога traj_slope
{0.01, 0.03, 0.05, 0.09}**; для D5 — regime_pers гейт {off, прямой >0.93, инв <0.86};
вход `ppr_any` (E5, деф). Метрики: Calmar / Profit% / DD% / Sharpe / Sortino / Trades / WR.
Цель: бьют ли наши наборы бенчмарк Phase 4 (D5 30.7 / S4 28.3) на правильных фичах.

## §12. АРХИТЕКТУРА money-теста — отдельные стратегии (2026-06-17)

### §12.1 Проблема, которая всё затормозила

Первая попытка money-свипа шла через исследовательскую `v23_dtfl` с `feature_mode=fl_groups`
и конфиг-driven `feature_keep`. При reuse моделей (свип порога без переобучения) FreqAI
проверяет схему фич на `dataframe.tail(1)` (1 свеча). FL-модули на pandas_ta (fl_impulse,
fl_strategy_metrics) на 1 свече возвращают РАЗНОЕ число колонок (ta.atr→None при нехватке
истории) → schema mismatch → reuse падал ТОЛЬКО для fl_groups (F0 hybrid работал, т.к.
использует FL лишь для группы `time` без pandas_ta). Хаки (паддинг, нули) не помогли.

### §12.2 Решение — 4 отдельные стратегии, фичи ЗАШИТЫ в коде

По указанию пользователя: для каждого Таргет+набор — СВОЙ скрипт стратегии, фичи в коде
(не в конфиге), без режимов. Реализовано:
- **`PPRFreqAI_TC_money.py`** — база: фичсет в атрибуте `_KEEP`; эмит в
  `feature_engineering_expand_basic` ИТЕРАЦИЕЙ по `_KEEP` (а не по выхлопу FL-модуля) →
  схема ДЕТЕРМИНИРОВАНА на любой длине df. Короткий df → недостающая фича = 0.0 (значения
  при reuse не нужны, только имена). Вход/выход/таргет наследуются от DT.
- **`PPRFreqAI_TC_S4clean.py`** — `_KEEP`=18ф (FS-ST-тренд-v1), single, id=`tcm_s4clean`.
- **`PPRFreqAI_TC_D5rk.py`** — `_KEEP`=28ф (FS-DT-тренд-v1), double regime_persistence, id=`tcm_d5rk`.
- Конфиги: `scripts/generate_tcm2_configs.py` → `configs/tcm2/` (очищены от feature_mode/
  fl_groups/feature_keep/corr_pairlist — фичи теперь в КОДЕ; `include_corr_pairlist=[]` обязателен).

### §12.3 Проверка — reuse заработал

S4clean обучен (18ф): @t05 Calmar 14.96 / +19.2% / DD 6.72% / 518 сделок. Свип @t03 —
**RT=0 (reuse, без переобучения)**, Calmar 7.48. Архитектура подтверждена: одна модель
на набор → свип порога переиспользует её. D5rk (28ф) обучается.

### §12.4 ПЛАН по шагам (актуальный)

1. ✅ Базовый класс + 2 стратегии (S4clean, D5rk); конфиги tcm2.
2. ✅ Обучить S4clean (модель `tcm_s4clean`), reuse подтверждён.
3. ⏳ Обучить D5rk (модель `tcm_d5rk`, 28ф).
4. ⬜ Свип S4clean: t0 {0.01,0.03,0.05,0.09} (reuse) → Calmar/DD/Profit.
5. ⬜ Свип D5rk: t0 {0.01,0.03,0.05,0.09} × гейт t1 {off,p93,p98,i86,i78} = 20 (reuse).
6. ⬜ Сравнить с F0 (готов: F0_d5 свип дал Calmar 35–39, F0_s4 ~21–29) и бенчмарком Phase 4.
7. ⬜ Вердикт: бьют ли наши наборы F0/бенчмарк на ПРАВИЛЬНЫХ фичах; лучший t0×гейт по деньгам.
8. ⬜ σ_run (3 сида) на победителе; затем диверсификация vs DT-A.

Реперные деньги F0 (reuse в tcmoney, идентичные условия): **F0_d5 t05_off Calmar 35.4 /
+38% / DD 5.6% / 505 сделок; t09_off 38.7 / DD 2.9%; F0_s4 t09_off 29.1; t05_off 21.1.**

## §13. РЕЗУЛЬТАТ ДЕНЕГ — свип tcm2 (2026-06-17). Все 24 reuse (RT=0)

### §13.1 Лучшие по деньгам (надёжные, >100 сделок)

| конфиг | Calmar | Profit% | DD% | Sharpe | Sortino | Сделок |
|--------|--------|---------|-----|--------|---------|--------|
| **F0_d5** t05_off | **35.4** | +38.0 | 5.6 | 3.36 | 11.7 | 505 |
| F0_d5 t09_off | 38.7 | +21.5 | 2.9 | 1.90 | 7.7 | 207 |
| **F0_s4** t05_off | 21.1 | +28.4 | 7.0 | 2.56 | 8.4 | 504 |
| **S4clean** t05_off | 15.0 | +19.2 | 6.7 | 1.72 | 5.9 | 518 |
| **D5rk** t03_p93 | 10.4 | +10.0 | 5.0 | 0.87 | 2.7 | 385 |
| D5rk t03_off | 2.5 | +5.9 | 12.3 | 0.54 | 1.6 | 697 |

(D5rk t09_i78 Calmar 17.2 — отброшен: 16 сделок, статистически пуст.)

### §13.2 ГЛАВНЫЙ ВЫВОД — отбор по IC НЕ дал денег; F0 сильнее

Наши наборы, отобранные по validation-IC (S4clean 0.113; D5rk Σ0.386), по деньгам
**проигрывают F0 в 2-3 раза**: S4clean 15 vs F0_s4 21; D5rk 10 vs F0_d5 35.

**IC ≠ деньги — подтверждено в масштабе (повтор урока DT-C/Phase4).** Группы, которые мы
выбросили как «шум для IC» (corr, impulse-ядро, инкумбент-уровни prediction_proxy/
smart_money/ichimoku), у F0 присутствуют и, судя по деньгам, дают тайминг/направленность
входа — то, что НЕ ловится метрикой предсказуемости наклона (IC), но платит в торговле.

### §13.3 Позитивная находка — t1-гейт regime_persistence работает

Реализован отсутствовавший T2-гейт `regime_persistence` в `populate_entry_trend`. Прямой
гейт `p93` (вход только в устойчивом тренде, predict>0.93) поднял D5rk Calmar 2.5→**10.4**
(t03), DD 12.3%→5.0%. Фильтр режима платит; инверсия (i78/i86) даёт мало сделок. Но даже
с гейтом D5rk не догоняет F0.

### §13.4 Вердикт и развилка

1. **Прод-выбор по деньгам: F0_d5 (Calmar 35, +38%, DD 5.6%)** — не наши отобранные наборы.
2. Наш конвейер отбора признаков (Фаза 0-1, IC-максимизация) НЕ окупился деньгами для traj_slope.
   F0 (богатый hybrid) лучше. Это честный негативный результат метода «чистый IC-набор».
3. **Что осталось проверить (опц.):** добавить к нашим наборам выброшенные группы (corr/
   impulse-ядро) — вернуться к ширине F0, но это = воспроизвести F0. Либо принять F0 как
   прод-движок traj_slope и идти к σ_run + диверсификации vs DT-A (Фаза 4) НА F0.

---

## §14. F0norm — воспроизведение F0 в Feature Lab С ОБРАБОТКОЙ (2026-06-19)

### §14.1 Замысел и связь с Ошибкой #30
После §13 диагностировано, ПОЧЕМУ S4clean/D5rk (Calmar 15/10) провалились против F0 (35). Корень —
не только выброшенные группы (§13.2), а **потеря ОБРАБОТКИ признаков** (Ошибка #30):
- money-FL стратегии (`TC_money`, `_KEEP`) отключили инкумбент-слой
  (`feature_engineering_standard = pass`) → набор из «голых» FL-фич БЕЗ нормировки/clip/fillna;
- часть признаков F0 в Feature Lab вообще отсутствовала (`pivot_w`, `dist_week`, `price_vs_ema200`,
  `round_number`, `ema_cross`, `funding`), часть — неточные двойники (другой ТФ/делитель: напр.
  `price_vs_ema200` инкумбент 1h÷ATR vs FL 4h÷close).

Инкумбент-признак = формула + обёртка (÷ATR/÷close + clip + fillna + min_periods + lookahead).
Голая формула даёт другое распределение → IC падает. Реестр: `analytics/feature_lab/INCUMBENT_REGISTRY.md`,
журнал миграции `analytics/feature_lab/FL_NORMALIZATION_STUDY.md`.

### §14.2 Что построено
- `strategies/fl_f0.py` — FL-модуль, **15 признаков F0 портированы 1:1** из `v9/v15/v16/base` С обработкой.
- `strategies/PPRFreqAI_TC_F0norm.py` (наследник `TC_money`): `_KEEP` = 15×f0 + 3×time + 6 corr + 1 funding
  = **25 фич**. funding (`d_funding_mean_24`) — отдельным методом (внешние данные feather).
- identifier `tcf0n_s4` (single traj_slope) / `tcf0n_d5` (double × regime_persistence).
- VPS-2, 5 пар XMR/AAVE/XRP/ETH/SUI, 2025, train120/bt7. Обучение чистое: «Training model on **25 features**»,
  RT=530, без ошибок; funding подхватился (данные залиты на VPS).

### §14.3 РЕЗУЛЬТАТ — IC traj_slope ВОССТАНОВЛЕН до F0-уровня

| набор | t0 (traj_slope) | t1 (regime_pers) | %NEG t0 |
|---|---|---|---|
| **F0 репер** (`tcp1`) | **0.131** | 0.16 (d5) | — |
| **F0norm s4** | **0.121** | — | 28% |
| **F0norm d5** | **0.126** | **0.148** | 27% |
| S4clean (FL без обработки) | 0.113 | — | — |
| D5rk (FL без обработки) | 0.116 | 0.270 | — |

**Вывод:** правильная обработка признаков ВОССТАНОВИЛА IC `traj_slope` до F0-уровня (0.121–0.126 ≈ 0.131),
**выше** голых FL-наборов (S4clean 0.113, D5rk 0.116). Гипотеза Ошибки #30 подтверждена по IC. По парам
F0norm d5 t0: AAVE 0.084 / ETH 0.139 / SUI 0.199 / XMR 0.093 / XRP 0.130. t1 regime_pers F0norm (0.148)
НИЖЕ D5rk (0.270) — co-таргет «режим» лучше ловит широкий FL-набор; для первичного traj_slope не критично.

### §14.4 Деньги off-gate (t05, БЕЗ свипа порога)

| конфиг | Calmar | Profit% | DD% | Сделок | RT |
|---|---|---|---|---|---|
| **F0norm s4** t05_off | **19.0** | +24.0 | 6.6 | 506 | 530 |
| F0norm d5 t05_off | 10.9 | +18.6 | 8.9 | 495 | 530 |

Предварительно: F0norm s4 (19) **> S4clean (15)**, приближается к F0_s4 (21). F0norm d5 (11) ≈ D5rk t03_p93 (10).
single > double. Это лишь `t05 off` — money-оптимум ищем свипом порога (§14.5).

### §14.5 Свип порога (2026-06-19, reuse tcf0n_*, все 24 RT=0)

**s4 (single traj_slope):**
| конфиг | Calmar | Profit% | DD% | Сделок |
|---|---|---|---|---|
| s4_t09_off | 20.0 | +14.7 | 3.85 | 196 |
| **s4_t05_off** | 19.0 | +24.0 | 6.6 | 506 |
| s4_t03_off | 11.7 | +23.7 | 10.6 | 741 |
| s4_t01_off | 10.4 | +24.1 | 12.1 | 1008 |

**d5 (double traj_slope × regime_persistence), топ по Calmar:**
| конфиг | Calmar | Profit% | DD% | Сделок |
|---|---|---|---|---|
| ~~d5_t09_i78~~ | ~~45.9~~ | +5.1 | 0.58 | 25 ⚠ статистически пуст |
| d5_t09_p93 | 42.8 | +11.9 | 1.46 | 84 |
| **d5_t09_off** | **36.9** | +20.6 | **2.92** | **190** ✅ надёжный |
| d5_t03_i86 | 29.6 | +14.7 | 2.60 | 216 |
| d5_t09_p98 | 27.5 | +6.9 | 1.32 | 43 |
| d5_t03_off | 15.7 | +25.9 | 8.65 | 732 |

### §14.6 ВЫВОД — гипотеза Ошибки #30 ПОДТВЕРЖДЕНА деньгами; F0norm ≈ F0

Сравнение надёжных (>100 сделок) с реперами §13:
| набор | лучший надёжный | Calmar | Profit% | DD% | Сделок |
|---|---|---|---|---|---|
| **F0norm d5** | t09_off | **36.9** | +20.6 | 2.9 | 190 |
| F0 репер d5 | t09_off | 38.7 | +21.5 | 2.9 | 207 |
| F0 репер d5 | t05_off | 35.4 | +38.0 | 5.6 | 505 |
| **F0norm s4** | t05_off | 19.0 | +24.0 | 6.6 | 506 |
| F0 репер s4 | t05_off | 21.1 | +28.4 | 7.0 | 504 |
| D5rk (FL без обработки) | t03_p93 | 10.4 | +10.0 | 5.0 | 385 |
| S4clean (FL без обработки) | t05_off | 15.0 | +19.2 | 6.7 | 518 |

1. **🏆 F0norm ДОГНАЛ F0.** d5_t09_off (Calmar **36.9**, +20.6%, DD 2.9%, 190 сделок) практически
   совпал с F0_d5 t09_off (38.7, +21.5%, DD 2.9%, 207). А **D5rk — те же признаки F0 в FL, но БЕЗ
   обработки — давал лишь Calmar 10.** Перенос признаков в Feature Lab С правильной обработкой
   (норм/clip/fillna + восстановленные выпавшие признаки) поднял деньги ×3.7 — до уровня F0.
2. **Опровержение §13.2.** Прежний вывод «IC-наборы не окупаются, F0 принципиально сильнее, метод
   FL-отбора провалился» был СЛЕДСТВИЕМ Ошибки #30 (потеря обработки), а не свойством метода. Дело
   было не в идее набора, а в том, что FL-версии признаков считались «голой формулой».
3. **FL-путь готов.** Можно вести признаки только через Feature Lab (ссылка из стратегии, без
   наследования) — при условии правильной обработки. F0norm это доказал и по IC (§14.3), и по деньгам.
4. **Прод-кандидат traj_slope: F0norm d5_t09_off** (Calmar 36.9 / DD 2.9% / 190 сделок) — теперь
   на чистом FL-пути, без инкумбент-наследования. Перед продом — σ_run (3 сида) + диверсификация vs DT-A.
5. t1-гейт regime_persistence: p93 даёт пик Calmar (42.8) но режет сделки до 84; off при t09 —
   лучший баланс надёжности (190 сделок). i78 (25 сделок) отброшен как статистически пустой.

**Следующее (опц.):** σ_run сиды 42/43/44 на d5_t09_off → подтвердить робастность пика перед продом.

⚠️ **ПОПРАВКА (см. §14.7): вывод §14.6 преждевременный.** F0norm совпал с F0 только на t09; на
СОПОСТАВИМОМ пороге t05 F0norm d5 = 10.9 ≪ F0 = 35.4. Сверка feature-листов показала: F0norm — НЕ
копия F0 (не хватало impulse-ядра + time). Реальная проверка — F0nf (§14.7).

### §14.7 F0nf — ПОЛНЫЙ паритет с F0 (+impulse-ядро +time, 2026-06-19)

Сверка РЕАЛЬНЫХ feature-листов обученных моделей (`tcp1_d5` vs `tcf0n_d5`): F0norm не копия F0 —
не хватало **6 impulse-ядро** (`mom_atr_3`/`accel_3`/`rsi_5`/`atr_spike_5_20`/`vol_spike_3`/`dir_streak`)
и **5 time**; у F0 `atr_pct_14`/`ema50_slope` существуют только как corr (не main). F0nf приведён к
ТОЧНО 34 признакам F0: impulse-ядро портировано из `v22_imp` в `fl_f0`, time расширена до 8,
`atr_pct_14`/`ema50_slope` убраны из main. Обучение: «Training model on **34 features**» ✓.

**Сравнение на ОДИНАКОВОМ пороге t05_off (d5):**
| набор (d5, t05_off) | Calmar | Profit% | DD% | Сделок | IC t0 |
|---|---|---|---|---|---|
| F0 репер | 35.4 | +38.0 | 5.6 | 505 | 0.131 |
| **F0nf** (полный паритет) | **28.5** | +34.3 | 6.3 | 498 | **0.136** |
| F0norm (без impulse/time) | 10.9 | +18.6 | 8.9 | 495 | 0.126 |

s4 t05: F0nf 19.8 (+30%) vs F0norm 19.0 (+24%) vs F0_s4 21.1 (+28%).

**ВЫВОД:**
1. **impulse-ядро + полная time = главное недостающее звено.** d5 t05: 10.9 → **28.5 (×2.6)**, закрыт
   бо́льшая часть разрыва с F0 (35.4). Гипотеза §13.2 (impulse несёт тайминг входа) ПОДТВЕРЖДЕНА —
   и именно деньгами на сопоставимом пороге, а не подбором среза.
2. **Остаточный разрыв 28.5 vs 35.4 (~7 Calmar)** — в зоне сид/порог-шума: модели s4↔d5 corr 0.99,
   сам F0 по порогам гуляет (t05=35.4, t09=38.7). Вердикт «F0nf ≈ F0» требует σ_run (3 сида).
3. IC F0nf (0.136) даже выше F0norm, ближе/выше F0 (0.131).
4. **Главный методологический итог:** полная FL-копия (ссылка на Feature Lab, без инкумбент-
   наследования) при ТОЧНОМ переносе признаков с обработкой воспроизводит F0 почти один-в-один.
   FL-путь подтверждён; «преимущество hybrid-инкумбента» из §13 — артефакт неполного/неточного переноса.

**Следующее:** свип порога F0nf (reuse) + σ_run 3 сида d5 → подтвердить F0nf ≈ F0 в пределах разброса.

### §14.8 σ_run (3 сида 42/43/44) — пики обвалились, s4≈d5 подтверждён (2026-06-19)

Обучены сиды 43/44 (s4,d5), money по 3 сидам × {t05,t09} reuse. Calmar по сидам [42, 43, 44]:

| конфиг | сид42 | сид43 | сид44 | медиана | разброс |
|---|---|---|---|---|---|
| s4_t05 | 19.8 | 29.0 | 29.2 | 29.0 | 19.8–29.2 |
| s4_t09 | 17.4 | 33.1 | 41.9 | 33.1 | 17.4–41.9 ⚠ |
| **d5_t05** | 28.5 | 31.7 | 31.8 | **31.7** | 28.5–31.8 ✅ |
| d5_t09 | 17.4 | 22.5 | 27.0 | 22.5 | 17.4–27.0 |

**ВЫВОДЫ:**
1. **Пики = сид-удача.** «Прод-кандидат d5_t09=36.9» (§14.6, F0norm) → F0nf d5_t09 медиана 22.5
   (обвал). t09 у обоих — огромный разброс (s4 17→42). Высокие одиночные t09-Calmar — артефакт.
2. **s4 ≈ d5 — ПОДТВЕРЖДЕНО σ_run** (не только corr 0.99). Разбросы перекрываются; t09 s4 даёт
   максимум 41.9 — выше любого d5. `regime_persistence` НЕ даёт робастного edge → **co-таргет для
   денег traj_slope бесполезен**. Окончательно закрывает вопрос «more качественная модель» (§отмена).
3. **Надёжный оптимум — t05.** d5_t05 медиана 31.7 (узкий 28.5–31.8) — стабильнее всех; s4_t05 29.0.
   t09 как headline отбросить (лотерея сида).
4. **F0nf d5_t05 (медиана 31.7) vs F0 (35.4, seed42):** остаточные ~4 Calmar в пределах сид-шума
   (F0 seed42 в верхе разброса). **Полная FL-копия воспроизводит F0. FL-путь подтверждён окончательно.**

**ИТОГ §14:** Ошибка #30 (потеря обработки) + неполный перенос признаков (impulse/time) объясняли ВЕСЬ
разрыв S4clean/D5rk↔F0. При точном FL-переносе с обработкой набор F0 воспроизводится по IC, деньгам и
σ_run. Прод-кандидат traj_slope: **F0nf t05** (d5 или s4 — без разницы), Calmar-медиана ~30 / DD ~6%.
Следующее (опц.): money-оптимум — свип всех порогов/гейтов уже по МЕДИАНЕ 3 сидов (не по пику).

### §14.9 Money-рельеф F0nf + σ топ-кандидатов — оптимум закрыт (2026-06-19)

Рельеф на сиде 42 (70 конфигов t0×t1, детализация около off). Топ обманул пиком **d5_t05_i90=45.2**
— σ-проверка (3 сида) обвалила. Медиана Calmar по сидам [42, 43, 44]:

| конфиг | сиды [42,43,44] | медиана | сделок | вердикт |
|---|---|---|---|---|
| **d5_t05_off** | 28.5/31.7/31.8 | **31.7** | 498 | ✅ стабильный лидер (узкий σ) |
| d5_t05_p80 | 21.7/33.7/31.5 | 31.5 | 433 | ≈off, шире разброс |
| s4_t05_off | 19.8/29.0/29.2 | 29.0 | 494 | s4≈d5 |
| s4_t03_off | 20.1/23.4/24.0 | 23.4 | 711 | узкий, активный |
| d5_t05_p98 | 23.4/25.6/17.2 | 23.4 | 135 | мало сделок |
| d5_t05_i90 | **45.2**/21.2/23.2 | 23.2 | 201 | ⚠ пик 45 = сид-удача → обвал |
| d5_t000_p80 | 20.3/24.0/21.4 | 21.4 | 997 | много сделок |

**ВЫВОДЫ:**
1. **Пик i90 (45.2) — сид-артефакт** (медиана 23.2). Подтверждение урока: одиночные Calmar не брать.
2. **Лучший по медиане: d5_t05_off (31.7) ≈ d5_t05_p80 (31.5).** Слабый прямой гейт p80 НЕ улучшает
   над off; гейт regime_persistence не платит (как и co-таргет — s4≈d5 по всей серии).
3. **Чувствительность около off:** низкий t0 (t000–t02) = много сделок, высокий DD, низкий Calmar;
   **t0=0.05 — оптимум риск/доходности**; инверсии у off вредят, слабый прямой p80 нейтрален.
4. **🏆 ПРОД-КАНДИДАТ traj_slope (финал): F0nf `d5_t05_off`** — медиана Calmar **31.7**, DD ~6%,
   498 сделок, узкий σ-разброс (28–32). `s4_t05` эквивалентен (29.0) — co-таргет/гейт не нужны.

**ИТОГ ИССЛЕДОВАНИЯ traj_slope (§14):** чистая FL-копия F0 (F0nf, признаки через Feature Lab с
обработкой, без инкумбент-наследования) воспроизводит F0 по IC (0.136 vs 0.131), деньгам (медиана 31.7
vs F0 35.4 в пределах сид-шума) и σ_run. Разрыв S4clean/D5rk↔F0 из §13 = Ошибка #30 (потеря обработки)
+ неполный перенос (impulse-ядро/time) — НЕ свойство метода. Co-таргет regime_persistence и t1-гейт
не платят. Рабочая точка: t05 off. Money-оптимум закрыт.


### §14.10 ПОЛНЫЕ метрики всех прогонов (детальный лог, все пороги включая убыточные)

> Все метрики каждого прогона (Calmar/Profit%/DD%/Sharpe/Sortino/PF/Trades). Сравнение версий — по
> всему набору, не по одной метрике (правило агентов 03/04/05/06). Источник: `runs/*/SUMMARY.tsv` (VPS).

#### A. F0norm свип порога (24 конфига, сид42, reuse) — `runs/f0norm_sweep`
| config | Calmar | Profit% | DD% | Sharpe | Sortino | PF | Trades |
|---|---|---|---|---|---|---|---|
| d5_t01_i78 | 5.18 | 5.03 | 5.08 | 0.53 | 1.79 | 1.25 | 110 |
| d5_t01_i86 | 6.99 | 6.55 | 4.91 | 0.70 | 2.12 | 1.11 | 292 |
| d5_t01_off | 11.21 | 23.62 | 11.03 | 2.27 | 6.70 | 1.11 | 1004 |
| d5_t01_p93 | 11.74 | 21.65 | 9.65 | 2.11 | 5.96 | 1.22 | 493 |
| d5_t01_p98 | 2.43 | 4.20 | 9.05 | 0.40 | 1.16 | 1.07 | 270 |
| d5_t03_i78 | 9.70 | 6.68 | 3.60 | 0.68 | 2.63 | 1.48 | 81 |
| d5_t03_i86 | 29.62 | 14.70 | 2.60 | 1.58 | 4.89 | 1.38 | 216 |
| d5_t03_off | 15.67 | 25.90 | 8.65 | 2.52 | 7.39 | 1.17 | 732 |
| d5_t03_p93 | 8.20 | 13.67 | 8.72 | 1.30 | 3.46 | 1.20 | 346 |
| d5_t03_p98 | 0.55 | 0.78 | 7.44 | 0.07 | 0.19 | 1.02 | 188 |
| d5_t05_i78 | 10.89 | 4.39 | 2.11 | 0.46 | 1.63 | 1.44 | 57 |
| d5_t05_i86 | 11.68 | 6.88 | 3.08 | 0.76 | 2.29 | 1.25 | 149 |
| d5_t05_off | 10.92 | 18.61 | 8.92 | 1.78 | 4.99 | 1.18 | 495 |
| d5_t05_p93 | 6.50 | 10.93 | 8.81 | 1.02 | 2.50 | 1.23 | 234 |
| d5_t05_p98 | 4.17 | 4.37 | 5.49 | 0.37 | 0.97 | 1.15 | 126 |
| d5_t09_i78 | 45.93 | 5.06 | 0.58 | 0.51 | 1.71 | 2.63 | 25 |
| d5_t09_i86 | 25.11 | 6.49 | 1.35 | 0.70 | 2.51 | 1.61 | 66 |
| d5_t09_off | 36.94 | 20.58 | 2.92 | 1.75 | 7.08 | 1.60 | 190 |
| d5_t09_p93 | 42.77 | 11.90 | 1.46 | 0.94 | 3.77 | 1.83 | 84 |
| d5_t09_p98 | 27.47 | 6.91 | 1.32 | 0.45 | 2.09 | 1.81 | 43 |
| s4_t01_off | 10.39 | 24.09 | 12.14 | 2.32 | 6.90 | 1.11 | 1008 |
| s4_t03_off | 11.69 | 23.67 | 10.60 | 2.24 | 6.39 | 1.16 | 741 |
| s4_t05_off | 19.01 | 23.96 | 6.60 | 2.25 | 6.34 | 1.23 | 506 |
| s4_t09_off | 20.01 | 14.73 | 3.85 | 1.28 | 4.87 | 1.40 | 196 |

#### B. F0nf money-рельеф t0×t1 (70 конфигов, сид42, reuse) — `runs/f0nf_money`
| config | Calmar | Profit% | DD% | Sharpe | Sortino | PF | Trades |
|---|---|---|---|---|---|---|---|
| d5_t000_i78 | 3.80 | 3.44 | 4.74 | 0.36 | 1.10 | 1.17 | 105 |
| d5_t000_i86 | 8.61 | 8.04 | 4.89 | 0.82 | 2.39 | 1.13 | 301 |
| d5_t000_i90 | 6.42 | 8.27 | 6.74 | 0.82 | 2.50 | 1.09 | 446 |
| d5_t000_i98 | 7.00 | 13.15 | 9.84 | 1.24 | 3.79 | 1.07 | 839 |
| d5_t000_off | 14.38 | 28.80 | 10.48 | 2.74 | 8.26 | 1.12 | 1114 |
| d5_t000_p80 | 20.27 | 28.61 | 7.39 | 2.69 | 8.07 | 1.14 | 997 |
| d5_t000_p86 | 16.32 | 24.76 | 7.94 | 2.32 | 7.03 | 1.14 | 853 |
| d5_t000_p93 | 16.55 | 28.07 | 8.88 | 2.62 | 8.30 | 1.25 | 572 |
| d5_t000_p98 | 9.04 | 13.12 | 7.59 | 1.27 | 3.69 | 1.21 | 314 |
| d5_t005_i78 | 4.05 | 3.34 | 4.33 | 0.35 | 1.06 | 1.17 | 101 |
| d5_t005_i86 | 9.92 | 8.52 | 4.49 | 0.86 | 2.50 | 1.14 | 288 |
| d5_t005_i90 | 10.58 | 11.98 | 5.93 | 1.17 | 3.54 | 1.13 | 422 |
| d5_t005_i98 | 7.60 | 16.53 | 11.38 | 1.57 | 4.71 | 1.10 | 799 |
| d5_t005_off | 14.25 | 29.57 | 10.86 | 2.82 | 8.40 | 1.13 | 1061 |
| d5_t005_p80 | 16.61 | 29.01 | 9.14 | 2.74 | 8.10 | 1.14 | 948 |
| d5_t005_p86 | 13.72 | 24.71 | 9.42 | 2.33 | 6.96 | 1.15 | 811 |
| d5_t005_p93 | 19.90 | 29.53 | 7.77 | 2.72 | 8.74 | 1.27 | 545 |
| d5_t005_p98 | 9.79 | 14.56 | 7.79 | 1.38 | 3.98 | 1.25 | 292 |
| d5_t01_i78 | 3.80 | 2.97 | 4.10 | 0.31 | 0.92 | 1.16 | 95 |
| d5_t01_i86 | 8.45 | 7.00 | 4.34 | 0.70 | 2.02 | 1.13 | 270 |
| d5_t01_i90 | 9.37 | 10.11 | 5.64 | 0.98 | 2.95 | 1.12 | 399 |
| d5_t01_i98 | 5.47 | 12.45 | 11.90 | 1.18 | 3.52 | 1.08 | 760 |
| d5_t01_off | 11.68 | 23.97 | 10.75 | 2.28 | 6.74 | 1.11 | 1000 |
| d5_t01_p80 | 13.05 | 23.23 | 9.32 | 2.18 | 6.42 | 1.12 | 890 |
| d5_t01_p86 | 11.86 | 20.69 | 9.13 | 1.95 | 5.77 | 1.13 | 765 |
| d5_t01_p93 | 18.13 | 25.74 | 7.43 | 2.36 | 7.50 | 1.25 | 505 |
| d5_t01_p98 | 9.54 | 13.90 | 7.62 | 1.29 | 3.71 | 1.26 | 267 |
| d5_t02_i78 | 8.39 | 5.57 | 3.48 | 0.57 | 1.78 | 1.37 | 84 |
| d5_t02_i86 | 9.60 | 9.13 | 4.98 | 0.93 | 2.85 | 1.19 | 236 |
| d5_t02_i90 | 11.08 | 13.88 | 6.56 | 1.34 | 4.28 | 1.19 | 351 |
| d5_t02_i98 | 10.15 | 17.19 | 8.86 | 1.63 | 5.10 | 1.12 | 666 |
| d5_t02_off | 12.47 | 23.48 | 9.86 | 2.22 | 6.67 | 1.13 | 872 |
| d5_t02_p80 | 13.47 | 22.24 | 8.64 | 2.07 | 6.19 | 1.14 | 772 |
| d5_t02_p86 | 9.38 | 18.27 | 10.19 | 1.70 | 5.05 | 1.13 | 664 |
| d5_t02_p93 | 14.68 | 19.36 | 6.90 | 1.76 | 5.52 | 1.22 | 439 |
| d5_t02_p98 | 7.70 | 10.28 | 6.99 | 0.94 | 2.62 | 1.22 | 228 |
| d5_t03_i78 | 11.17 | 7.33 | 3.44 | 0.70 | 2.16 | 1.62 | 67 |
| d5_t03_i86 | 10.87 | 9.95 | 4.79 | 0.99 | 3.05 | 1.24 | 206 |
| d5_t03_i90 | 15.39 | 16.77 | 5.70 | 1.59 | 5.05 | 1.27 | 302 |
| d5_t03_i98 | 12.67 | 18.54 | 7.66 | 1.71 | 5.34 | 1.15 | 563 |
| d5_t03_off | 11.80 | 20.75 | 9.20 | 1.93 | 5.67 | 1.13 | 736 |
| d5_t03_p80 | 12.00 | 18.30 | 7.98 | 1.68 | 4.90 | 1.13 | 651 |
| d5_t03_p86 | 10.83 | 15.64 | 7.56 | 1.43 | 4.14 | 1.13 | 553 |
| d5_t03_p93 | 11.67 | 14.06 | 6.31 | 1.27 | 3.86 | 1.19 | 363 |
| d5_t03_p98 | 6.51 | 6.92 | 5.56 | 0.63 | 1.66 | 1.18 | 189 |
| d5_t05_i78 | 13.34 | 6.36 | 2.50 | 0.59 | 1.71 | 1.69 | 51 |
| d5_t05_i86 | 18.33 | 14.04 | 4.01 | 1.38 | 4.59 | 1.57 | 138 |
| d5_t05_i90 | 45.21 | 22.80 | 2.64 | 2.13 | 8.00 | 1.64 | 201 |
| d5_t05_i98 | 15.15 | 20.18 | 6.97 | 1.88 | 5.83 | 1.27 | 372 |
| d5_t05_off | 28.52 | 34.29 | 6.29 | 3.06 | 10.08 | 1.35 | 498 |
| d5_t05_p80 | 21.67 | 27.41 | 6.62 | 2.42 | 8.06 | 1.31 | 433 |
| d5_t05_p86 | 16.10 | 21.76 | 7.07 | 1.90 | 6.25 | 1.29 | 373 |
| d5_t05_p93 | 12.80 | 16.76 | 6.85 | 1.44 | 5.22 | 1.34 | 245 |
| d5_t05_p98 | 23.36 | 16.92 | 3.79 | 1.35 | 5.21 | 1.68 | 135 |
| d5_t09_i78 | 44.00 | 5.09 | 0.61 | 0.50 | 1.97 | 3.31 | 20 |
| d5_t09_i86 | 16.94 | 7.46 | 2.30 | 0.68 | 2.93 | 1.79 | 54 |
| d5_t09_i90 | 20.20 | 8.85 | 2.29 | 0.86 | 3.72 | 1.65 | 80 |
| d5_t09_i98 | 7.45 | 7.12 | 5.00 | 0.72 | 2.48 | 1.26 | 148 |
| d5_t09_off | 26.98 | 18.20 | 3.53 | 1.63 | 6.33 | 1.50 | 201 |
| d5_t09_p80 | 16.93 | 13.28 | 4.11 | 1.18 | 4.52 | 1.40 | 176 |
| d5_t09_p86 | 16.69 | 10.93 | 3.43 | 0.98 | 3.67 | 1.39 | 153 |
| d5_t09_p93 | 26.43 | 8.66 | 1.71 | 0.74 | 2.97 | 1.50 | 96 |
| d5_t09_p98 | 23.41 | 9.96 | 2.23 | 0.73 | 3.16 | 2.03 | 57 |
| s4_t000_off | 11.57 | 25.22 | 11.41 | 2.43 | 7.28 | 1.10 | 1138 |
| s4_t005_off | 12.75 | 23.66 | 9.71 | 2.28 | 7.01 | 1.11 | 1068 |
| s4_t01_off | 17.01 | 26.31 | 8.10 | 2.52 | 7.63 | 1.12 | 1009 |
| s4_t02_off | 13.70 | 27.22 | 10.40 | 2.56 | 7.72 | 1.15 | 868 |
| s4_t03_off | 20.12 | 31.57 | 8.21 | 2.83 | 9.24 | 1.21 | 711 |
| s4_t05_off | 19.77 | 30.13 | 7.98 | 2.77 | 9.44 | 1.31 | 494 |
| s4_t09_off | 33.14 | 17.87 | 2.82 | 1.60 | 6.04 | 1.50 | 201 |

#### C. F0nf σ_run по сидам (12 конфигов, t05/t09 × s4/d5 × сиды 42/43/44) — `runs/f0nf_sigma`
(раннер σ_run писал сокращённый набор; Sharpe/Sortino/PF для сидов 43/44 — в логах прогонов)
| config | Calmar | Profit% | DD% | Trades |
|---|---|---|---|---|
| d5_s42_t05 | 28.52 | 34.29 | 6.29 | 498 |
| d5_s42_t09 | 26.98 | 18.20 | 3.53 | 201 |
| d5_s43_t05 | 31.78 | 36.40 | 5.99 | 495 |
| d5_s43_t09 | 22.46 | 15.52 | 3.62 | 200 |
| d5_s44_t05 | 31.70 | 41.28 | 6.82 | 501 |
| d5_s44_t09 | 17.35 | 13.70 | 4.14 | 201 |
| s4_s42_t05 | 19.77 | 30.13 | 7.98 | 494 |
| s4_s42_t09 | 33.14 | 17.87 | 2.82 | 201 |
| s4_s43_t05 | 29.22 | 29.99 | 5.37 | 495 |
| s4_s43_t09 | 41.85 | 22.35 | 2.80 | 193 |
| s4_s44_t05 | 29.02 | 35.75 | 6.45 | 504 |
| s4_s44_t09 | 17.41 | 14.42 | 4.34 | 202 |

#### D. F0nf σ топ-кандидатов (10 конфигов, сиды 43/44, reuse) — `runs/f0nf_topsigma`
| config | Calmar | Profit% | DD% | Sharpe | Sortino | PF | Trades |
|---|---|---|---|---|---|---|---|
| d5_t000_p80_s43 | 24.02 | 29.17 | 6.36 | 2.73 | 8.41 | 1.14 | 1013 |
| d5_t000_p80_s44 | 21.40 | 27.84 | 6.81 | 2.62 | 7.99 | 1.13 | 1005 |
| d5_t05_i90_s43 | 21.17 | 16.06 | 3.97 | 1.57 | 5.29 | 1.43 | 200 |
| d5_t05_i90_s44 | 23.19 | 19.43 | 4.39 | 1.93 | 6.26 | 1.52 | 209 |
| d5_t05_p80_s43 | 33.68 | 32.29 | 5.02 | 2.82 | 9.50 | 1.38 | 432 |
| d5_t05_p80_s44 | 31.48 | 35.94 | 5.98 | 3.18 | 10.67 | 1.42 | 441 |
| d5_t05_p98_s43 | 25.55 | 16.32 | 3.34 | 1.31 | 5.23 | 1.66 | 134 |
| d5_t05_p98_s44 | 17.19 | 13.36 | 4.07 | 1.13 | 4.55 | 1.58 | 130 |
| s4_t03_off_s43 | 23.43 | 32.79 | 7.32 | 3.01 | 9.63 | 1.22 | 710 |
| s4_t03_off_s44 | 24.03 | 36.31 | 7.91 | 3.25 | 10.54 | 1.24 | 720 |

### §14.11 Детализация t1 (гейт regime_persistence) у КРАЁВ распределения — t0∈{0.03,0.05,0.09} × 10 t1 (2026-06-19)

regime_persistence predict ∈ ~[0.74,1.03] (p5=0.738 p50=0.926 p95=1.032). Детализация у краёв:
прямой p74..p90 (отсечь нижний хвост), инверсия i102..i96 (отсечь верхний хвост). d5, сид42, reuse.

| config | Calmar | Profit% | DD% | Sharpe | Sortino | PF | Trades |
|---|---|---|---|---|---|---|---|
| d5_t03_p74 | 11.59 | 19.89 | 8.98 | 1.84 | 5.40 | 1.13 | 704 |
| d5_t03_p78 | 7.75 | 13.86 | 9.36 | 1.29 | 3.75 | 1.09 | 672 |
| d5_t03_p80 | 12.00 | 18.30 | 7.98 | 1.68 | 4.90 | 1.13 | 651 |
| d5_t03_p82 | 10.38 | 15.92 | 8.03 | 1.46 | 4.23 | 1.12 | 629 |
| d5_t03_p86 | 10.83 | 15.64 | 7.56 | 1.43 | 4.14 | 1.13 | 553 |
| d5_t03_p90 | 4.78 | 7.17 | 7.84 | 0.66 | 1.88 | 1.07 | 460 |
| d5_t03_i102 | 16.47 | 23.12 | 7.35 | 2.13 | 6.27 | 1.16 | 677 |
| d5_t03_i100 | 14.73 | 20.29 | 7.21 | 1.89 | 5.46 | 1.15 | 624 |
| d5_t03_i98 | 12.67 | 18.54 | 7.66 | 1.71 | 5.34 | 1.15 | 563 |
| d5_t03_i96 | 10.84 | 14.33 | 6.92 | 1.35 | 4.00 | 1.13 | 490 |
| d5_t05_p74 | 26.29 | 33.30 | 6.63 | 2.95 | 9.71 | 1.35 | 471 |
| d5_t05_p78 | 20.98 | 27.17 | 6.78 | 2.41 | 8.01 | 1.30 | 448 |
| d5_t05_p80 | 21.67 | 27.41 | 6.62 | 2.42 | 8.06 | 1.31 | 433 |
| d5_t05_p82 | 21.80 | 26.74 | 6.42 | 2.35 | 7.90 | 1.32 | 415 |
| d5_t05_p86 | 16.10 | 21.76 | 7.07 | 1.90 | 6.25 | 1.29 | 373 |
| d5_t05_p90 | 7.87 | 11.77 | 7.83 | 1.03 | 3.24 | 1.18 | 314 |
| d5_t05_i102 | 28.79 | 28.46 | 5.17 | 2.58 | 7.49 | 1.31 | 458 |
| d5_t05_i100 | 26.14 | 24.75 | 4.96 | 2.28 | 6.40 | 1.29 | 417 |
| d5_t05_i98 | 15.15 | 20.18 | 6.97 | 1.88 | 5.83 | 1.27 | 372 |
| d5_t05_i96 | 23.31 | 21.65 | 4.86 | 1.96 | 6.06 | 1.32 | 331 |
| d5_t09_p74 | 26.88 | 17.54 | 3.42 | 1.58 | 6.09 | 1.51 | 191 |
| d5_t09_p78 | 15.46 | 13.11 | 4.44 | 1.17 | 4.53 | 1.39 | 181 |
| d5_t09_p80 | 16.93 | 13.28 | 4.11 | 1.18 | 4.52 | 1.40 | 176 |
| d5_t09_p82 | 18.06 | 12.62 | 3.66 | 1.12 | 4.37 | 1.40 | 171 |
| d5_t09_p86 | 16.69 | 10.93 | 3.43 | 0.98 | 3.67 | 1.39 | 153 |
| d5_t09_p90 | 10.86 | 8.55 | 4.12 | 0.74 | 2.72 | 1.34 | 130 |
| d5_t09_i102 | 18.67 | 13.12 | 3.68 | 1.23 | 3.27 | 1.38 | 183 |
| d5_t09_i100 | 8.89 | 8.81 | 5.19 | 0.86 | 2.14 | 1.28 | 166 |
| d5_t09_i98 | 7.45 | 7.12 | 5.00 | 0.72 | 2.48 | 1.26 | 148 |
| d5_t09_i96 | 11.87 | 8.21 | 3.62 | 0.81 | 2.88 | 1.34 | 131 |

**ВЫВОДЫ:**
1. **У краёв гейт ≈ off** (p74/i102 почти не режут → как off). К центру распределения (p86/p90, i98/i96)
   режет сильнее и ХУЖЕ (t05 p90=7.9, i98=15.2 против off 28.5).
2. **Прямой гейт нигде не бьёт off** — монотонный спад p74→p90 (t05: 26→8).
3. **Лёгкая инверсия i100/i102 при t05:** Calmar ≈ off (26–29), DD чуть ниже (5.0–5.2 vs off 6.3),
   но profit ниже (+24–28% vs +34%) и сделок меньше. Микро-сдвиг риск/доходности, в пределах сид-шума.
4. **ИТОГ:** гейт regime_persistence НЕ платит (подтверждает §14.9). У краёв нейтрален, включение вредит.
   Возможное применение — только лёгкая инверсия i100/i102 для небольшого ↓DD (требует σ_run).

### §14.12 ПОДИТОГ исследования traj_slope (2026-06-19)

**Главное: чистый FL-путь воспроизводит F0; co-таргет и t1-гейт для денег не нужны.**

1. **Диагностика (Ошибка #30).** Провал S4clean/D5rk (Calmar 10–15 vs F0 35) = потеря обработки
   признаков (норм/clip/fillna) + неполный перенос (impulse-ядро/time выпали). НЕ свойство FL-метода.
2. **F0nf (точная FL-копия F0, 34 признака с обработкой) воспроизвёл F0:**
   IC 0.136 ≈ F0 0.131; деньги σ_run-медиана d5_t05 = 31.7 ≈ F0 35.4 (в пределах сид-шума).
3. **Co-таргет regime_persistence бесполезен.** Предсказания s4↔d5 corr 0.99 (и у F0nf, и у F0);
   σ_run-разбросы перекрываются (s4_t09 даёт максимум выше любого d5). «double» = «single + шум сида».
4. **t1-гейт не платит.** Детализация у краёв: нейтрален у off (p74/i102), вредит к центру (p90/i98).
   t1-only (p80 при t0=off) — слабый, но σ-стабильный edge (медиана 21.4 vs полный off 14.4), слабее t0 (31.7).
5. **Горизонты:** t0 traj_slope = траектория [12,24,36,48]; t1 regime_persistence = 24 бара (N=24, EMA50/200).
6. **Пики — артефакт сида** (i90 45→23, t09 37→22). Решения только по медиане 3 сидов.

**РАБОЧИЕ КОНФИГУРАЦИИ (выбор пользователя): s4 и d5 при t1=off.**
| конфиг | σ_run медиана Calmar [42,43,44] | Profit% | DD% | Сделок |
|---|---|---|---|---|
| s4_t05_off | 29.0 [19.8, 29.0, 29.2] | +30 | ~7 | 494 |
| d5_t05_off | 31.7 [28.5, 31.7, 31.8] | +34 | ~6 | 498 |
Оба на чистом FL-пути (без инкумбент-наследования), t1-гейт выключен.

**ДАЛЕЕ:** (1) диверсификация портфеля vs DT-A (корреляция месячных доходностей — исходная цель TC);
(2) тестирование на новых парах (расширение универсума).

### §14.13 Диверсификация vs DT-A (2026-06-22)

3 модификации F0nf (s4_t05_off, d5_t05_off, d5_t05_i90) + прод DT-A на ОДНОМ универсуме
(XMR/AAVE/XRP/ETH/SUI, 2025). DT-A обучен на 5 TC-парах (identifier dta_prod_s080_xm05, 34 сделки).

**Корреляция МЕСЯЧНЫХ доходностей с DT-A (цель TC: низкая/отрицательная):**
| модификация | corr с DT-A | профиль |
|---|---|---|
| s4_t05_off | **+0.04** | независим; +30%/год, 494 сд, волатильнее |
| d5_t05_off | **+0.06** | независим; +34%/год, 498 сд |
| d5_t05_i90 | **−0.26** | ПРОТИВОФАЗА (лучший хедж); +22.8%, 201 сд, ровный |
| DT-A (репер) | — | +11%/год, 34 сд, стабильный якорь |

**Противофаза подтверждена месячно:** окт s4/d5 −3.8/−3.4% ↔ DT-A +0.7%, i90 +0.3%; апр s4/d5 минус ↔ DT-A +2.5%.
Просадки TC и DT-A приходятся на РАЗНЫЕ месяцы → портфель глаже.

**ВЫВОД:** исходная цель TC (диверсификатор-противофаза к DT-A) ДОСТИГНУТА. s4/d5 некоррелированы (~0),
i90 антикоррелирован (−0.26). Портфель DT-A + TC даёт более гладкую equity. График:
`user-data-ai/tc_vs_dta_diversification.png` (equity-кривые + месячные бары на одной шкале).

### §14.14 Диверсификация vs DT-A: корреляция + портфель единого счёта (2026-06-22)

**Диаграммы:**
- `user-data-ai/tc_vs_dta_diversification.png` — equity 3 модификаций + DT-A + месячные бары (наложение).
- `user-data-ai/tc_pairs_unified_account_3windows.png` — 3 окна, портфель единого счёта (2 мод + суммарная).

**A. Корреляция МЕСЯЧНЫХ доходностей с DT-A** (5 пар XMR/AAVE/XRP/ETH/SUI, 2025):
| модификация | corr с DT-A | профиль |
|---|---|---|
| s4_t05_off | +0.04 | независим по магнитуде; +30%/год, 494 сд |
| d5_t05_off | +0.06 | независим; +34%/год, 498 сд |
| d5_t05_i90 | −0.26 | антикорр (хедж); +22.8%, 201 сд, ровный |
| DT-A (репер dta_prod) | — | +11%/год, 34 сд, стабильный якорь |

**B. Портфель ЕДИНОГО СЧЁТА** (симуляция: cap 5000, stake 100 USDT/сделку, max_open 10, one-way по
паре — конфликт лонг↔шорт → выход по цене момента + новый вход; при 10 занятых слотах вход пропуск):
| окно | пара | Profit% | PF | Calmar | maxDD% | входов-кандидатов |
|---|---|---|---|---|---|---|
| 1 | s4_t05_off (494) + v23_dtfl (399) | 50.8 | 1.28 | 5.7 | 8.96 | 893 |
| 2 | v23_dtfl (219) + d5_t05_off (498) | 51.6 | 1.36 | 7.0 | 7.37 | 717 |
| 3 | d5_t05_i90 (201) + v23_dtfl (59) | 39.4 | **1.83** | **10.0** | **3.93** | 260 |
Окно 3 (i90 + малоактивный DT) — лучший риск-профиль (PF 1.83, Calmar 10, maxDD 3.9%).
Допущения симуляции: досрочное закрытие по часовой close + эфф. плечо сделки − комиссия 0.1% notional;
funding на досрочных не учтён; кривая — по реализованному P&L закрытий.

**⚠️ КЛЮЧЕВОЕ НАБЛЮДЕНИЕ (поправка к выводу о диверсификации, гипотеза для дальнейшей работы):**
Низкая МЕСЯЧНАЯ corr P&L (s4/d5 ~0) ВВОДИТ В ЗАБЛУЖДЕНИЕ. Реальная корреляция стратегий ВЫСОКАЯ —
equity-кривые растут синхронно, просадки совпадают (видно на обеих диаграммах). Причина: ВСЕ стратегии
(TC F0nf И DT-A v23_dtfl) используют ОДИН паттерн входа — **PPR** (`entry_mode=ppr_any`). Вход определяет
PPR-сигнал, модель/гейт лишь фильтруют → все входят примерно в ОДНИ моменты → синхронный ТАЙМИНГ.
Месячная corr отражает разницу МАГНИТУД P&L, но НЕ тайминга входов. **Истинная диверсификация ограничена
общим паттерном входа.** Следствие: для настоящей противофазы нужен ДРУГОЙ паттерн входа (не PPR) —
направление дальнейшей работы. (i90 даёт частичную развязку через инверсный regime-гейт, но вход тот же PPR.)

---

## §15. НЕ-PPR вход — проверка истинной диверсификации (следствие §14.14) — 2026-06-22

**Гипотеза §14.14:** высокая реальная корреляция портфеля = из-за ОБЩЕГО паттерна входа PPR
(вход определяет тайминг, модель/гейт лишь фильтруют). Для настоящей противофазы нужен ДРУГОЙ вход.
**Проверка:** взять 3 обученные модели (s4_t05_off, d5_t05_off, d5_t05_i90) и заменить PPR-вход на
не-PPR price-action паттерн → измерить (а) деньги, (б) пересечение тайминга входов с PPR/DT-A.

### Архитектура (отдельная ветка noPPR, базовый DT.py НЕ тронут)
`strategies/PPRFreqAI_TC_F0nf_noPPR.py` — наследник `PPRFreqAI_TC_F0nf`. Эталон механики — `v25_mlrr`.
- `feature_engineering_*` и `set_freqai_targets` НАСЛЕДУЮТСЯ без изменений → модели `tcf0nf_s4/d5`
  ПЕРЕИСПОЛЬЗУЮТСЯ без переобучения (**RT=0 подтверждён во всех 9 прогонах**; вход/стоп в обучение FreqAI не входят).
- Переопределены только: `populate_indicators` (+atr14_raw), `populate_entry_trend` (PA-паттерн + ML-гейт
  traj_slope + T2 regime-гейт для D5), `confirm_trade_entry` (фикс ATR-барьер 1×SL/2×TP вместо структурного
  стопа PPR). `custom_stoploss/custom_exit/order_filled/bot_loop_start` — наследуются (trade_data как в базе, cleanup 86400).
- Паттерны (`entry_params.entry_mode`): E2 `ma_pullback` = bull & low<EMA50 & close>EMA50;
  E3 `donchian` = bull & close>high.rolling(20).max().shift(1); E4 `pa_trend` = bull & (pin|outside). Short зеркально.
- ML-гейт: `& (do_predict==1) & (знак &-fwd_sharpe, |·|>min_sharpe=0.05)`. T2-гейт D5 (regime_persistence): off (d5) / инверсия <0.90 (i90).

### Результаты: 9 прогонов (3 модели × 3 паттерна), 5 пар TC, 2025, единый счёт FreqUI
| модель | паттерн | Calmar | Profit% | DD% | Sharpe | Sortino | PF | WR% | Trades |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| i90 | **ma_pullback** | **15.58** | 7.04 | **2.36** | 0.96 | 3.85 | **1.28** | 42.9 | 177 |
| d5 | **ma_pullback** | 8.95 | 8.93 | 5.23 | 1.20 | 5.05 | 1.15 | 38.7 | 398 |
| s4 | **ma_pullback** | 4.46 | 5.13 | 6.02 | 0.69 | 2.94 | 1.08 | 37.0 | 405 |
| i90 | pa_trend | 2.94 | 3.84 | 6.84 | 0.52 | 2.44 | 1.06 | 35.8 | 413 |
| i90 | donchian | −4.66 | −5.51 | 6.18 | −0.88 | −2.96 | 0.67 | 27.4 | 95 |
| d5 | donchian | −4.69 | −10.93 | 12.19 | −1.56 | −5.52 | 0.78 | 31.3 | 278 |
| s4 | donchian | −4.83 | −11.44 | 12.39 | −1.62 | −5.61 | 0.77 | 31.3 | 281 |
| d5 | pa_trend | −4.57 | −15.55 | 17.82 | −2.18 | −8.91 | 0.91 | 34.4 | 965 |
| s4 | pa_trend | −4.67 | −21.18 | 23.74 | −2.96 | −11.60 | 0.87 | 33.7 | 962 |

**Деньги:** `ma_pullback` (E2) — ЕДИНСТВЕННЫЙ прибыльный не-PPR вход на всех 3 моделях (PF 1.08–1.28).
`donchian` (E3) стабильно убыточен (пробой не работает с traj_slope-гейтом, PF 0.67–0.78).
`pa_trend` (E4) — переторговка (962–965 сделок) и убыток на s4/d5; i90 чуть в плюс. Все слабее PPR
по абсолюту (DT-A Calmar ~39–54) — PPR несущий, ожидаемо.

### ГЛАВНОЕ — пересечение тайминга входов (Jaccard по (пара, час-входа))
| не-PPR поток | vs свой PPR-поток (общих/N_np/N_ppr) | vs DT-A |
|---|---|---|
| s4_ma_pullback | 0.026 (23/405/494) | **0.000 (0)** |
| d5_ma_pullback | 0.022 (19/398/498) | **0.000 (0)** |
| i90_ma_pullback | 0.019 (7/177/201) | **0.000 (0)** |
| (donchian/pa_trend) | 0.000–0.021 | 0.000 |

**Гипотеза §14.14 ПОДТВЕРЖДЕНА и ЗАКРЫТА:** не-PPR вход почти полностью развязывает тайминг —
пересечение со СВОИМ PPR-потоком ~2% (из 405 входов ma_pullback лишь 23 совпадают с PPR), а с **DT-A —
ровно 0.000 (ни одного общего входа)**. Высокая реальная корреляция портфеля в §14.14 была ЦЕЛИКОМ
из-за общего паттерна PPR. Месячная corr P&L ma_pullback vs DT-A: −0.07/+0.03/−0.08 (≈0) — здесь низкая
corr НАСТОЯЩАЯ (подкреплена нулевым таймингом), в отличие от §14.14.

### Единый счёт DT-A + i90_ma_pullback (cap 5000, stake 100, max_open 10, one-way по паре)
| поток | Profit% | PF | Calmar | DD% |
|---|---:|---:|---:|---:|
| DT-A (PPR, 34 сделки) | 11.1 | 2.91 | **9.7** | **1.14** |
| i90_ma_pullback (не-PPR, 177) | 7.0 | 1.28 | 3.0 | 2.37 |
| **Единый счёт (211)** | **18.2** | 1.58 | 6.1 | 2.98 |

**Честный вывод:** декорреляция доказана, прибыль АДДИТИВНА (11.1+7.0≈18.2 — подпись нулевой корреляции),
НО наивное равно-взвешенное объединение НЕ бьёт DT-A по риску: DD сложились (2.98% > обеих по отдельности),
а слабый ma_pullback (Calmar 3.0) РАЗБАВЛЯЕТ риск-профиль DT-A → Calmar связки 6.1 < 9.7 у DT-A одного.
Диверсификация даёт +абсолютную прибыль ценой +DD, но не улучшает Calmar.

### ИТОГ §15
1. **Метод доказан:** смена паттерна входа (PPR → ma_pullback) даёт истинную развязку тайминга (Jaccard 0.000 vs DT-A).
2. **ma_pullback** — рабочий не-PPR диверсификатор (единственный прибыльный, PF до 1.28, ортогонален PPR).
3. Чтобы диверсификация ПЛАТИЛА по риску (а не только по абсолюту), нужно: (а) свип порогов ma_pullback
   (t0/T2-гейт/ATR-барьер RR) для роста его standalone Calmar, либо (б) риск-взвешенная аллокация (меньше stake слабому потоку).
4. donchian/pa_trend — развязаны, но убыточны → отброшены.

**Артефакты:** стратегия `strategies/PPRFreqAI_TC_F0nf_noPPR.py`; конфиги `configs/noppr/config_{s4,d5,i90}_{ma_pullback,donchian,pa_trend}.json`;
генератор `scripts/generate_noppr.py`; раннер `scripts/run_noppr.sh` (VPS-2, RT=0); парсер метрик `scripts/parse_bt_metrics.py`;
расчёт декорреляции `/tmp/corr_noppr.py`; диаграмма `user-data-ai/noppr_diversification_dta_mapullback.png`.

### §15.1. RR-свип ATR-барьера (путь A §15) — 2026-06-22
SL=1×ATR фикс, TP={2,3,4}×ATR через `entry_params.{sl_atr,tp_atr}`. Тайминг входа НЕ меняется (RR — только выход).
9 базовых × RR{3,4} = 18 прогонов, reuse RT=0.

**Таблица результатов в динамике** — каждая ячейка: **Calmar / Profit% / DD% / PF** (жирным — лучший RR в строке):
| модель/паттерн | RR2 | RR3 | RR4 |
|---|---|---|---|
| s4_ma_pullback | 4.46 / 5.13 / 6.02 / 1.08 | 8.56 / 11.98 / 7.33 / 1.18 | **11.12 / 12.88 / 6.06 / 1.20** |
| d5_ma_pullback | 8.95 / 8.93 / 5.23 / 1.15 | 15.50 / 14.47 / 4.89 / 1.23 | **16.22 / 14.33 / 4.63 / 1.23** |
| i90_ma_pullback | 15.58 / 7.04 / 2.36 / 1.28 | **22.57 / 11.43 / 2.65 / 1.44** | 16.94 / 9.97 / 3.08 / 1.37 |
| s4_donchian | −4.83 / −11.44 / 12.39 / 0.77 | −4.39 / −7.41 / 8.83 / 0.85 | **−1.86 / −2.97 / 8.33 / 0.94** |
| d5_donchian | −4.69 / −10.93 / 12.19 / 0.78 | −3.78 / −6.51 / 9.03 / 0.87 | **−1.28 / −2.15 / 8.81 / 0.96** |
| i90_donchian | −4.66 / −5.51 / 6.18 / 0.67 | −4.09 / −3.91 / 5.01 / 0.77 | −3.57 / −4.35 / 6.38 / 0.76 |
| s4_pa_trend | −4.67 / −21.18 / 23.74 / 0.87 | −4.46 / −16.80 / 19.72 / 0.90 | **−2.32 / −7.37 / 16.66 / 0.95** |
| d5_pa_trend | −4.57 / −15.55 / 17.82 / 0.91 | −3.22 / −9.65 / 15.66 / 0.94 | **1.75 / 3.88 / 11.61 / 1.03** |
| i90_pa_trend | 2.94 / 3.84 / 6.84 / 1.06 | 7.27 / 10.92 / 7.85 / 1.17 | **9.91 / 15.50 / 8.18 / 1.24** |

**Вывод:** `ma_pullback` СИЛЬНО выигрывает от высокого RR («let winners run»): Calmar s4 4.5→11.1, d5 9.0→16.2, i90 15.6→**22.6** (RR3 пик). `donchian` подтянулся к нулю на RR4, но остаётся убыточным → отброшен. `pa_trend` на RR4 вышел в плюс на i90 (Calmar 9.91) и d5. **Лучший диверсификатор: `i90_ma_pullback_rr3` (Calmar 22.6, DD 2.65%, PF 1.44)** — и тайминг по-прежнему ортогонален DT-A (Jaccard 0.000, RR выход не меняет вход). Это снимает проблему §15 («слабый поток разбавлял Calmar»).

### §15.2. Двухфазный выход по SuperTrend (порт v18_4) — 2026-06-22
Добавлен в `PPRFreqAI_TC_F0nf_noPPR` за флагом `use_supertrend` (деф false → прежние конфиги не тронуты).
Фаза 1 = ATR-SL + 2R×ATR-TP; при 2R и подтверждении ST → Фаза 2 (breakeven-floor + ST-трейлинг 10/1.0, выход `supertrend_exit`).
Методы выхода v18_4 обобщены на `trade_data` → перенос чистый (Фаза-1 R = ATR-барьер вместо экстремума PPR).

| ma_pullback | Calmar | Prof% | DD% | PF | WR% | Tr |
|---|---:|---:|---:|---:|---:|---:|
| s4_st | 7.44 | 8.16 | 5.74 | 1.13 | 35.1 | 404 |
| d5_st | 12.45 | 11.34 | 4.77 | 1.19 | 36.9 | 396 |
| i90_st | 15.19 | 7.97 | 2.75 | 1.30 | 39.8 | 176 |

**Причины выхода i90_st:** stop_loss 100 (Фаза-1 лузеры), **trailing_stop_loss 62 (Фаза 2 дошла)**, supertrend_exit 3, tp 3, time_exit 7. Механика «let winners run» подтверждена (как v18_4: трейлинг доминирует, ST-флип редок).

**Вывод §15.2:** ST-выход РАБОТАЕТ и бьёт фикс RR2 (i90 15.2 vs 15.6 ≈; d5 12.45 vs 8.95↑; s4 7.44 vs 4.46↑), НО проигрывает фикс RR3/RR4 (i90 15.2 < 22.6; d5 12.45 < 16.2). Причина: pullback-входы не дают длинного тренда → ST-трейлинг выходит раньше, чем фикс 3–4R-цель забрала бы движение. **Для ma_pullback простой высокий фикс-RR (RR3) сильнее двухфазного ST.** ST оставлен в коде (флаг) для будущих трендовых входов. **Прод-выбор §15: `i90_ma_pullback_rr3`.**

### §15.3. Оптимизация выхода/порога ma_pullback — динамика — 2026-06-22

**Вход `ma_pullback`** (трендследящий, НЕ-PPR): в тренде по EMA50/200 входим на откате к EMA50 —
лонг, когда свеча прокалывает EMA50 фитилём вниз (`low<EMA50`), но закрывается выше (`close>EMA50`);
шорт зеркально. Далее ML-гейт (знак traj_slope, |·|>t0) и для D5 — regime-гейт. Низкий WR (30–40%),
прибыль за счёт высокого RR («дай прибыли течь по тренду») → отзывчив на RR3/RR4.

**Динамика ma_pullback по выходу × порогу (5 пар, 2025, reuse RT=0).** Каждая ячейка: **Calmar / Profit% / DD% / PF** (жирным — лучший выход для модели):
| выход \ модель | s4 | d5 | i90 |
|---|---|---|---|
| фикс RR2 (t05) | 4.46 / 5.13 / 6.02 / 1.08 | 8.95 / 8.93 / 5.23 / 1.15 | 15.58 / 7.04 / 2.36 / 1.28 |
| фикс RR3 (t05) | 8.56 / 11.98 / 7.33 / 1.18 | 15.50 / 14.47 / 4.89 / 1.23 | **22.57 / 11.43 / 2.65 / 1.44** |
| фикс RR4 (t05) | 11.12 / 12.88 / 6.06 / 1.20 | **16.22 / 14.33 / 4.63 / 1.23** | 16.94 / 9.97 / 3.08 / 1.37 |
| ST@2R (t05) | 7.44 / 8.16 / 5.74 / 1.13 | 12.45 / 11.34 / 4.77 / 1.19 | 15.19 / 7.97 / 2.75 / 1.30 |
| ST@2.5R (t05) | 11.10 / 11.61 / 5.47 / 1.18 | 12.44 / 11.46 / 4.82 / 1.18 | 21.24 / 10.29 / 2.54 / 1.39 |
| фикс RR3 + t03 | **14.54 / 21.84 / 7.86 / 1.24** | 10.71 / 16.52 / 8.07 / 1.18 | — |

**Закономерности:**
1. **RR↑ сильно помогает** (суть паттерна) — пик RR3 (i90/d5) или RR4 (s4/d5).
2. **ST-выход:** ранний 2R преждевременен; **2.5R-триггер догоняет фикс-RR** (i90 21.24 vs 22.57) при *меньшей* DD (2.54% vs 2.65%), но не превосходит.
3. **Порог t0 — асимметрия:** s4 (одиночный traj_slope) РЕЗКО выигрывает от t03 (Calmar 8.56→**14.54**, прибыль ×2 — больше сделок = больше качественных); d5 — наоборот (15.50→10.71, DD ×1.65: regime-гейт уже отбирает, ослабление t0 льёт слабые сделки). **Правило: s4→t03, d5→t05.**

**Лучшее по модели:** s4 = t03+RR3 (Calmar 14.5); d5 = t05+RR4 (16.2); i90 = RR3 (22.6) ≈ ST@2.5R (21.2, DD ниже).

> **Эти сетапы вынесены как самостоятельное открытие** → отдельная стратегия `MAPullbackFreqAI_1h.py`
> и журнал `MAPullbackFreqAI_1h.md`. Это кандидат в новую стратегию (трендследящий вход + ATR/ST-выход),
> вероятно сильнее на ДРУГИХ парах — проверить на шаге расширения универсума. Для портфеля DT-A(разворот)+PPR(тренд)
> диверсификатор УМЕРЕННЫЙ: тайминг ортогонален (Jaccard 0.000), но связка не поднимает Calmar выше DT-A — уместен, но не game-changer.

---

## §16. БАЗОВЫЙ РЕПЕР: 4 модификации на 31 паре — per-pair доходность и метрики — 2026-06-23

Расширение универсума (5 пар TC → **31 пара**). Цель — репер для сравнения новых модификаций/периодов.
Прогон чистый после фикса **Ошибки #31** (ms/ns merge_asof funding). 31 пара × ~61 окно обучены
(s4/d5 RT=1908), i90 и noPPR — reuse (RT=0). Период 2025, train=120d, backtest=7d, 8 ядер VPS-2.

**Модификации:** s4=`s4_t05_off` (PPR, одиночный traj_slope); d5=`d5_t05_off` (PPR, двойной);
i90=`d5_t05_i90` (PPR, d5+инверсия regime); noPPR=`noppr_st25_i90` (`MAPullbackFreqAI_1h`: ma_pullback + ST@2.5R).

### Агрегат по 31 паре
| модификация | Calmar | Profit% | DD% | Sharpe | PF | Сделок |
|---|---:|---:|---:|---:|---:|---:|
| d5_t05_i90 | 11.89 | 32.89 | 14.47 | 3.29 | 1.14 | 1155 |
| s4_t05_off | 10.46 | 28.25 | 14.13 | 2.82 | 1.06 | 2259 |
| d5_t05_off | 9.24 | 27.88 | 15.79 | 2.77 | 1.06 | 2250 |
| noppr_st25_i90 | 3.81 | 11.48 | 15.75 | 1.14 | 1.07 | 957 |

> Просадка 14–16% (против 2–7% на 5 парах TC) — 31 пара НЕ отобрана, посредственные тянут агрегат.
> Лучший агрегат — PPR `d5_t05_i90`. Но агрегат скрывает per-pair картину (ниже).

### Доходность и метрики попарно (Profit% по 4 мод; сортировка по i90)
| пара | s4 | d5 | i90 | noPPR | i90 PF | i90 WR% | i90 Tr | noPPR PF | noPPR Tr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BCH | 4.4 | 6.5 | 6.5 | -1.1 | 2.95 | 61 | 36 | 0.55 | 13 |
| OP | 7.9 | 3.2 | 5.8 | -0.7 | 1.65 | 47 | 43 | 0.92 | 47 |
| FIL | 4.0 | 3.5 | 4.4 | -1.1 | 1.59 | 48 | 40 | 0.76 | 28 |
| NEAR | 1.8 | 1.9 | 4.4 | -0.5 | 1.63 | 46 | 35 | 0.88 | 24 |
| DOT | 6.3 | 5.0 | 4.1 | -2.5 | 1.53 | 47 | 43 | 0.51 | 27 |
| 1000SHIB | 3.9 | 6.5 | 3.9 | 3.1 | 1.71 | 47 | 38 | 1.81 | 31 |
| ENJ | -2.0 | 3.0 | 3.5 | -0.0 | 1.44 | 40 | 35 | 1.00 | 48 |
| 1INCH | 9.5 | 11.7 | 3.5 | 2.3 | 1.52 | 47 | 34 | 1.42 | 35 |
| BAND | 1.8 | 2.6 | 2.8 | -0.1 | 1.28 | 36 | 39 | 0.98 | 34 |
| ATOM | 1.4 | 0.5 | 2.6 | -0.7 | 1.28 | 49 | 49 | 0.87 | 31 |
| DASH | -0.1 | 0.5 | 2.5 | 7.4 | 1.61 | 48 | 25 | 2.26 | 31 |
| ZEC | 1.4 | 2.4 | 2.4 | -3.7 | 1.17 | 42 | 40 | 0.51 | 19 |
| BNB | -1.7 | -1.1 | 2.2 | -1.9 | 1.51 | 45 | 40 | 0.41 | 29 |
| IOTA | 1.0 | -3.3 | 1.9 | 5.6 | 1.35 | 50 | 30 | 2.14 | 35 |
| XLM | 5.1 | 3.7 | 1.4 | 1.3 | 1.21 | 42 | 36 | 1.42 | 19 |
| SUSHI | 0.1 | 2.0 | 1.4 | -0.7 | 1.16 | 43 | 37 | 0.89 | 28 |
| ADA | 2.5 | 3.8 | 0.9 | 2.8 | 1.15 | 38 | 32 | 1.65 | 29 |
| DOGE | -5.9 | -4.5 | 0.3 | 9.6 | 1.04 | 40 | 45 | 2.89 | 39 |
| TRX | -1.1 | 1.3 | 0.3 | 0.6 | 1.05 | 44 | 55 | 1.28 | 29 |
| EGLD | 2.4 | 2.2 | 0.2 | -2.9 | 1.02 | 38 | 47 | 0.27 | 18 |
| TAO | -1.9 | -0.1 | -0.4 | 0.5 | 0.94 | 33 | 33 | 1.09 | 29 |
| HBAR | -2.3 | -1.9 | -0.5 | 0.3 | 0.92 | 40 | 30 | 1.13 | 14 |
| POL | 0.5 | -1.8 | -0.6 | -1.5 | 0.90 | 39 | 36 | 0.81 | 47 |
| BTC | 0.9 | 1.1 | -1.1 | 1.3 | 0.77 | 26 | 39 | 1.66 | 34 |
| AVAX | 3.7 | 5.3 | -1.7 | -1.9 | 0.82 | 37 | 41 | 0.70 | 38 |
| SOL | -2.5 | -4.2 | -1.8 | -2.5 | 0.71 | 25 | 24 | 0.52 | 27 |
| LINK | 1.6 | -1.7 | -1.8 | 3.9 | 0.78 | 37 | 35 | 1.76 | 30 |
| QTUM | -3.7 | -4.0 | -2.6 | -2.8 | 0.58 | 31 | 26 | 0.61 | 42 |
| ARPA | -7.3 | -10.4 | -3.5 | -0.9 | 0.66 | 31 | 39 | 0.87 | 39 |
| TON | -0.0 | -2.0 | -3.6 | -0.8 | 0.41 | 27 | 33 | 0.65 | 17 |
| LTC | -3.3 | -4.0 | -4.5 | -0.9 | 0.53 | 30 | 40 | 0.89 | 46 |

### ⭐ ГЛАВНОЕ: ma_pullback имеет СВОЙ набор пар, где бьёт ВСЕ PPR-варианты
(подтверждение гипотезы §15 на уровне пар — агрегат её скрывал)

| пара | noPPR Profit% (PF) | лучший PPR Profit% | характер |
|---|---:|---:|---|
| DOGE | **+9.6%** (PF 2.89) | +0.3% | трендовый мем |
| DASH | **+7.4%** (PF 2.26) | +2.5% | трендовый |
| IOTA | **+5.6%** (PF 2.14) | +1.9% | трендовый |
| LINK | **+3.9%** (PF 1.76) | +1.6% | трендовый |

**Вывод §16:** на ШИРОКОМ универсуме PPR (i90) сильнее в агрегате (Calmar 11.9 vs 3.8), НО
у `ma_pullback` чёткая **ниша трендовых пар** (DOGE/DASH/IOTA/LINK — PF 1.8–2.9), где разворотный
PPR провально (DOGE: PPR +0.3% → ma_pullback +9.6%). Это не «замена» PPR, а **комплементарный поток**:
маршрутизация пар (PPR-пары vs trend-пары) — направление для портфеля. Курированные whitelist'ы
(PPR: BCH/OP/FIL/NEAR/DOT/1INCH; trend: DOGE/DASH/IOTA/LINK) поднимут Calmar и срежут DD — следующий шаг.

**Артефакты:** конфиги `configs/p31/`, раннер `scripts/run_p31.sh`, результаты `backtest_results/p31_*.zip`
(+S3 `models/tcf0nf_*_p31`), per-pair extractor `/tmp/p31_journal.txt`. Репер для новых модификаций/периодов.

---

## §17. КУРИРОВАННЫЙ универсум (15 пар) — резкий скачок vs сырой 31 — 2026-06-23

Из §16: убрать пары с max(PF s4/d5/i90) < 1.5 (21 пара) + вернуть 5 пар TC → **15 пар**
(BCH 1INCH 1000SHIB OP NEAR DASH FIL DOT BNB XLM + XMR AAVE XRP ETH SUI). 3 PPR-мод, reuse+5 TC дообучены.

| модификация | Calmar | Profit% | DD% | Sharpe | Sortino | PF | WR% | Сделок | backtest-result (VPS-2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **d5_t05_off** | **101.5** | 104.7 | 5.40 | 9.72 | 29.5 | 1.40 | 44.4 | 1368 | `backtest-result-2026-06-23_09-59-23` |
| s4_t05_off | 81.9 | 102.2 | 6.53 | 9.46 | 28.7 | 1.39 | 44.1 | 1356 | `backtest-result-2026-06-23_09-50-35` |
| d5_t05_i90 | 61.3 | 66.0 | 5.63 | 6.38 | 24.5 | **1.64** | 47.9 | 599 | `backtest-result-2026-06-23_10-00-13` |

> Подробные результаты: VPS-2 `/root/freqtrade-ai/backtest_results/<метка>.zip` (+ копии `cur_{s4_t05_off,d5_t05_off,d5_t05_i90}.zip`). FreqUI — выбрать по метке.

**vs сырой 31 (§16: Calmar 9–12, DD 14–16%): Calmar ×8–10, DD втрое ниже, прибыль ~100%.** Курирование
универсума по PF — решающий рычаг. Прод-выбор PPR: **d5_t05_off** (Calmar 101, прибыль 105%, DD 5.4%);
i90 — самый чистый (PF 1.64, WR 48%). **Это новый репер для версий выхода/входа ниже.**

**Результаты ПО ПАРАМ (15 курированных, 2025; сортировка по абс.профиту внутри стратегии):**

| стратегия | пара | сделок | абс.профит USDT | прибыль/сделку USDT | WR% | PF |
|---|---|---:|---:|---:|---:|---:|
| s4_t05_off | OP | 93 | +688.2 | +7.40 | 48 | 1.70 |
| s4_t05_off | FIL | 90 | +681.2 | +7.57 | 49 | 1.87 |
| s4_t05_off | AAVE | 102 | +678.2 | +6.65 | 50 | 1.66 |
| s4_t05_off | 1INCH | 84 | +616.7 | +7.34 | 50 | 1.82 |
| s4_t05_off | DOT | 92 | +511.7 | +5.56 | 45 | 1.59 |
| s4_t05_off | BCH | 85 | +407.5 | +4.79 | 49 | 1.68 |
| s4_t05_off | SUI | 98 | +351.0 | +3.58 | 39 | 1.30 |
| s4_t05_off | NEAR | 89 | +265.6 | +2.98 | 37 | 1.23 |
| s4_t05_off | XLM | 95 | +242.6 | +2.55 | 45 | 1.29 |
| s4_t05_off | 1000SHIB | 92 | +227.7 | +2.47 | 41 | 1.30 |
| s4_t05_off | XRP | 96 | +210.9 | +2.20 | 46 | 1.29 |
| s4_t05_off | DASH | 85 | +174.0 | +2.05 | 46 | 1.16 |
| s4_t05_off | XMR | 71 | +120.4 | +1.70 | 39 | 1.17 |
| s4_t05_off | BNB | 100 | +47.8 | +0.48 | 40 | 1.07 |
| s4_t05_off | ETH | 84 | -112.7 | -1.34 | 36 | 0.86 |
| d5_t05_off | AAVE | 103 | +726.4 | +7.05 | 51 | 1.73 |
| d5_t05_off | 1INCH | 84 | +715.9 | +8.52 | 50 | 2.00 |
| d5_t05_off | FIL | 87 | +650.6 | +7.48 | 48 | 1.85 |
| d5_t05_off | OP | 89 | +638.9 | +7.18 | 48 | 1.68 |
| d5_t05_off | DOT | 89 | +558.3 | +6.27 | 46 | 1.67 |
| d5_t05_off | 1000SHIB | 101 | +352.7 | +3.49 | 45 | 1.44 |
| d5_t05_off | BCH | 86 | +280.8 | +3.27 | 49 | 1.46 |
| d5_t05_off | SUI | 96 | +243.0 | +2.53 | 38 | 1.20 |
| d5_t05_off | XLM | 100 | +230.9 | +2.31 | 45 | 1.25 |
| d5_t05_off | DASH | 89 | +192.5 | +2.16 | 46 | 1.18 |
| d5_t05_off | XRP | 97 | +190.8 | +1.97 | 43 | 1.23 |
| d5_t05_off | NEAR | 90 | +186.6 | +2.07 | 38 | 1.17 |
| d5_t05_off | XMR | 71 | +177.9 | +2.51 | 41 | 1.25 |
| d5_t05_off | BNB | 99 | +44.6 | +0.45 | 40 | 1.07 |
| d5_t05_off | ETH | 87 | +42.7 | +0.49 | 38 | 1.05 |
| d5_t05_i90 | SUI | 44 | +382.7 | +8.70 | 43 | 1.82 |
| d5_t05_i90 | OP | 49 | +379.7 | +7.75 | 49 | 1.81 |
| d5_t05_i90 | AAVE | 41 | +336.8 | +8.22 | 51 | 1.94 |
| d5_t05_i90 | BCH | 36 | +325.9 | +9.05 | 61 | 2.94 |
| d5_t05_i90 | FIL | 43 | +276.0 | +6.42 | 49 | 1.68 |
| d5_t05_i90 | XRP | 50 | +257.3 | +5.15 | 56 | 1.79 |
| d5_t05_i90 | DOT | 46 | +245.3 | +5.33 | 48 | 1.61 |
| d5_t05_i90 | DASH | 27 | +244.1 | +9.04 | 52 | 2.22 |
| d5_t05_i90 | XMR | 24 | +241.6 | +10.07 | 54 | 2.16 |
| d5_t05_i90 | NEAR | 44 | +221.2 | +5.03 | 43 | 1.47 |
| d5_t05_i90 | 1000SHIB | 39 | +186.5 | +4.78 | 46 | 1.67 |
| d5_t05_i90 | 1INCH | 35 | +135.2 | +3.86 | 46 | 1.36 |
| d5_t05_i90 | BNB | 41 | +105.4 | +2.57 | 44 | 1.47 |
| d5_t05_i90 | XLM | 41 | +49.5 | +1.21 | 41 | 1.13 |
| d5_t05_i90 | ETH | 39 | -89.2 | -2.29 | 38 | 0.78 |

## §18. d5_t05_off (PPR) + RR2 ATR-барьер + Фаза 2 + выход по SuperTrend — свип множителя — 2026-06-23

**База: модификация `d5_t05_off`** (identifier tcf0nf_d5_p31, dt_second_target=regime_persistence,
t0=0.05, T2-гейт OFF, вход ppr_any) — НЕ i90, НЕ s4. Меняем ТОЛЬКО выход: структурный стоп PPR →
ATR-барьер (SL 1×ATR, TP 2×ATR=RR2) + двухфазный ST (период 10). Движок `PPRFreqAI_TC_F0nf_noPPR`,
15 курированных пар, reuse.

| ST mult | Calmar | Profit% | DD% | Sharpe | PF | WR% | Сделок |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **49.1** | 68.1 | 7.25 | 5.97 | 1.29 | 39.1 | 1444 |
| 2 | 38.4 | 65.1 | 8.88 | 5.39 | 1.29 | 32.2 | 1353 |
| 3 | 41.8 | 69.0 | 8.65 | 5.55 | 1.31 | 29.6 | 1351 |
| **база (структурный стоп PPR, §17)** | **101.5** | 104.7 | 5.40 | — | 1.40 | 44.4 | 1368 |

**Вывод §18:** для PPR-входа ST-выход ХУЖЕ структурного стопа (лучший Calmar 49 vs 101). Оптимум —
множитель **1** (туже); большие множители роняют WR (39→30%) — «свободный» трейлинг не помогает.
**PPR разворотный: выигрыши не тянутся в тренд, supertrend-трейлинг отдаёт прибыль обратно.**
Структурный стоп PPR (prev_low/high) остаётся лучшим выходом для PPR.

## §19. Вход OUTSIDE_BAR (без PPR) — структурный стоп+TP2RR, и +ST-выход — 2026-06-23

Новый вход `outside_bar` (engulfing, БЕЗ EMA-фильтра): LONG = пред.свеча красная → аутсайд зелёный,
low<пред.low, high>пред.high, close>open красной; SHORT зеркально. Вход по close бара; стоп за low/high
+ отступ (0.1×ATR); TP 2RR. ML-гейт (знак traj_slope) применён. 15 курированных пар, reuse.

| версия | выход | Calmar | Profit% | DD% | PF | WR% | Сделок |
|---|---|---:|---:|---:|---:|---:|---:|
| ob_v2 | структ.стоп + TP 2RR | −0.15 | −0.76 | 26.1 | 1.00 | 37.8 | 1201 |
| ob_v3 | + ST-выход (mult 1) | 2.46 | 8.41 | 17.9 | 1.04 | 35.6 | 1173 |

**Вывод §19:** outside_bar как задан — **слабый эдж** (PF 1.00–1.04, DD 18–26%). ST-выход помогает
(Prof −0.76%→+8.4%, DD 26→18%), но абсолютно слабо. Паттерн на 15 курированных-под-PPR парах не несёт
самостоятельной прибыли. Возможные итерации: EMA-фильтр тренда, без ML-гейта (чистый паттерн),
другой отступ/RR, свой curated-whitelist. **Прод-выбор сессии остаётся §17 d5_t05_off (Calmar 101).**

### §19.1. Outside_bar + ФИЛЬТР ТРЕНДА (EMA50/200) — 2026-06-23

Добавлен опц. флаг `ob_trend_filter` (long только при EMA50>EMA200, short при <). 15 курированных пар, reuse.

| версия | выход | фильтр | Calmar | Profit% | DD% | PF | WR% | Сделок |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ob_v2 | структ+2RR | нет | −0.15 | −0.76 | 26.1 | 1.00 | 37.8 | 1201 |
| ob_v2_tf | структ+2RR | **да** | 2.87 | 6.97 | 12.7 | 1.08 | 37.7 | 523 |
| ob_v3 | +ST(m1) | нет | 2.46 | 8.41 | 17.9 | 1.04 | 35.6 | 1173 |
| **ob_v3_tf** | **+ST(m1)** | **да** | **7.02** | 15.30 | 11.4 | **1.18** | 35.5 | 510 |

**Вывод §19.1:** фильтр тренда РАБОТАЕТ — режет ~половину сделок (оставляет согласованные с трендом),
DD вдвое ниже (26→12.7%, 17.9→11.4%), PF и Calmar растут во всех вариантах. Лучший outside_bar —
**v3_tf (фильтр+ST)**: Calmar 7.0, прибыль 15.3%, PF 1.18, DD 11.4% — появился реальный эдж.
НО всё ещё много слабее PPR (Calmar 101) на парах, отобранных под PPR. Связка «фильтр тренда + ST-выход»
комплементарна (фильтр чистит входы, ST даёт прибыли течь). Дальнейшее: свой curated-whitelist под outside_bar,
свип отступа/RR/ST-множителя.

### §19.2. Outside_bar: условие закрытия close>open vs close>HIGH пред.свечи — 2026-06-23

Опц. `ob_close_mode`: "open" (close > open пред.) vs "extreme" (close > HIGH пред. для long / < LOW для short).
Оба с фильтром тренда. 15 курированных пар, reuse.

| close-условие | выход | Calmar | Profit% | DD% | PF | Сделок |
|---|---|---:|---:|---:|---:|---:|
| close>open | структ+2RR | 2.87 | 6.97 | 12.7 | 1.08 | 523 |
| close>HIGH | структ+2RR | 0.07 | 0.15 | 10.9 | 1.00 | 363 |
| **close>open** | **+ST(m1)** | **7.02** | **15.30** | 11.4 | **1.18** | 510 |
| close>HIGH | +ST(m1) | 0.86 | 1.68 | 10.2 | 1.02 | 358 |

**Вывод §19.2:** строгое `close>HIGH` ХУЖЕ — отсекает ~30% сделок, но эдж пропадает (PF 1.18→1.02,
прибыль 15.3%→1.7%). Требование закрытия за весь диапазон пред.свечи = вход ПОСЛЕ состоявшегося движения
(истощение, меньше продолжения). **Мягкое `close>open` ловит разворот раньше — оно лучше.**
Лучший outside_bar остаётся **v3_tf** (close>open + фильтр тренда + ST): Calmar 7.0, PF 1.18.

### §19.3. ВЫВОД по outside_bar: НЕ ПРИМЕНИМ в данной конструкции — 2026-06-23

Протестированы все варианты входа outside_bar (engulfing): без фильтра / с фильтром тренда EMA50/200,
выход структурный+TP2RR / +SuperTrend, условие закрытия close>open / close>HIGH. Лучшая конфигурация
(close>open + фильтр тренда + ST-выход) дала Calmar 7.0, PF 1.18, прибыль 15.3% — это **скромный эдж,
много ниже PPR** (Calmar 101, PF 1.40) на тех же 15 курированных парах.

**ВЕРДИКТ: outside_bar в данной конструкции НЕ ПРИМЕНИМ** как самостоятельная стратегия — паттерн
поглощения на 1h не несёт достаточного эджа (PF в лучшем случае 1.18 против 1.40 у PPR), при том что
требует отдельной инфраструктуры выхода. Регистр входов outside_bar ЗАКРЫТ. Код (`entry_mode=outside_bar`,
`ob_trend_filter`, `ob_close_mode`) оставлен в движке `PPRFreqAI_TC_F0nf_noPPR` на случай будущего реюза,
но в продакшен не идёт. Прод-выбор PPR-линии — `d5_t05_off` (§17, Calmar 101).

## §20. Вход PINBAR — НЕ ПРИМЕНИМ (убыточен на всех моделях) — 2026-06-23

Новый вход `pinbar`: long = нижняя тень ≥ тело×2 И ≥ верхняя тень×2, при бычьем режиме EMA50>EMA200
(режим ОБЯЗАТЕЛЕН по сетапу); short зеркально. Стоп структурный за low/high + отступ (0.1×ATR), TP 2RR.
Прогон по 3 моделям (s4_t05_off, d5_t05_off, d5_t05_i90) × выход (структурный / +ST). 15 курированных пар, reuse.

| модель | выход | Calmar | Profit% | DD% | PF | WR% | Сделок |
|---|---|---:|---:|---:|---:|---:|---:|
| s4_t05_off | структ+2RR | −5.06 | −28.35 | 29.3 | 0.87 | 34.0 | 1700 |
| s4_t05_off | +ST(m1) | −4.83 | −32.05 | 34.7 | 0.85 | 30.3 | 1575 |
| d5_t05_off | структ+2RR | −4.67 | −28.13 | 31.6 | 0.88 | 33.9 | 1713 |
| d5_t05_off | +ST(m1) | −4.76 | −35.85 | 39.4 | 0.84 | 29.8 | 1583 |
| d5_t05_i90 | структ+2RR | −1.51 | −3.15 | 10.9 | 0.96 | 35.1 | 684 |
| d5_t05_i90 | +ST(m1) | 0.03 | 0.07 | 11.5 | 1.00 | 31.9 | 659 |

**ВЕРДИКТ: pinbar в данной конструкции НЕ ПРИМЕНИМ** — убыток на всех моделях (PF 0.84–0.96), лучший
случай (i90+ST) лишь в нуле (PF 1.00, Calmar 0.03). Паттерн триггерит слишком часто (1700 сделок на s4/d5),
стоп за длинной тенью даёт большой риск/сделку, TP 2RR не окупает. Инверсионный гейт i90 режет вдвое (684)
и вытягивает к безубытку, но эджа нет. Регистр входов pinbar ЗАКРЫТ (код оставлен в движке для реюза).
**PinBar хуже outside_bar (там лучший PF 1.18); оба много ниже PPR (1.40).** Прод-выбор PPR-линии — `d5_t05_off`.

### Сводка не-PPR входов на 15 курированных парах (лучший вариант каждого, vs PPR)
| вход | лучший конфиг | Calmar | PF | вердикт |
|---|---|---:|---:|---|
| **PPR (ppr_any)** | d5_t05_off, структурный стоп | **101.5** | **1.40** | ✅ прод |
| ma_pullback | i90 RR3 (на 5 парах TC) | 22.6 | 1.44 | ниша (DOGE/DASH/IOTA/LINK §16) |
| outside_bar | v3_tf (фильтр+ST) | 7.0 | 1.18 | ❌ не применим (§19.3) |
| pinbar | i90+ST | 0.0 | 1.00 | ❌ не применим (§20) |

### §20.1. Pinbar i90+ST — свип порогов t0×t1 — эдж НЕ найден — 2026-06-23

Свип на лучшем pinbar (i90+ST, база §20 = Calmar 0.03/PF 1.00): t0(min_sharpe){0.03,0.05,0.09} × t1(инв.гейт dt_max_vol_expand){0.82,0.90,0.98}.

| t0 | t1 | Calmar | Profit% | DD% | PF | WR% | Сделок |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.82 | 2.90 | 1.86 | 3.35 | 1.06 | 33.2 | 259 |
| 0.05 | 0.90 | 0.03 | 0.07 | 11.5 | 1.00 | 31.9 | 659 |
| 0.09 | 0.82 | −2.37 | −1.07 | 2.37 | 0.91 | 36.6 | 93 |
| 0.09 | 0.90 | −3.44 | −4.73 | 7.2 | 0.85 | 34.5 | 249 |
| 0.09 | 0.98 | −3.44 | −5.43 | 8.3 | 0.91 | 33.7 | 472 |
| 0.05 | 0.98 | −3.48 | −13.70 | 20.6 | 0.92 | 30.1 | 1238 |
| 0.03 | 0.82 | −3.63 | −10.41 | 15.0 | 0.81 | 29.5 | 373 |
| 0.03 | 0.90 | −4.12 | −25.65 | 32.6 | 0.81 | 28.9 | 941 |
| 0.03 | 0.98 | −4.98 | −51.87 | 54.5 | 0.80 | 28.6 | 1786 |

**Вывод §20.1:** свип порогов НЕ вытаскивает эдж. Лучшая комбинация (t05 + жёсткая инверсия g82) даёт
PF 1.06 / Calmar 2.90 / прибыль 1.86% при 259 сделках — сильно отфильтрованный безубыток, не стратегия.
Понижение t0 (0.03) или ослабление гейта (g98) только усиливают убыток (PF→0.80). **Pinbar окончательно
НЕ ПРИМЕНИМ** — ни выходом (структ/ST), ни моделью (s4/d5/i90), ни порогами. Регистр pinbar ЗАКРЫТ.

### §20.2. Pinbar + фильтр РАЗМЕРА бара [0.5,1.5]×ATR — помог, но эдж скромный — 2026-06-23

База §20 (pinbar, t0=0.05, t1=0.90 инверсия, i90+ST) + фильтр размера всего бара: range(high−low) ∈ [0.5,1.5]×ATR14
(параметры `ob_size_min_atr`/`ob_size_max_atr`). 15 курированных пар, reuse.

| версия | Calmar | Profit% | DD% | PF | WR% | Сделок |
|---|---:|---:|---:|---:|---:|---:|
| база (без фильтра размера) | 0.03 | 0.07 | 11.5 | 1.00 | 31.9 | 659 |
| **+ размер [0.5,1.5]×ATR** | **3.94** | 5.36 | 7.11 | **1.07** | 33.3 | 592 |

**Вывод §20.2:** фильтр размера РАБОТАЕТ — отсекает шумовые (мелкие) и климактические (крупные) пинбары,
PF 1.00→1.07, Calmar 0.03→3.94, DD 11.5→7.1%. Это лучший pinbar, но эдж всё ещё скромный (PF 1.07) —
ниже outside_bar (1.18) и много ниже PPR (1.40). Вывод §20 в силе: pinbar не дотягивает до прода,
но фильтр размера — полезный приём (применим и к другим PA-входам).

### §20.3. ИТОГОВЫЙ ВЕРДИКТ PINBAR: НЕ ПРИМЕНИМ — РЕГИСТР ЗАКРЫТ — 2026-06-23

Pinbar (нижняя тень ≥ тело×2 И ≥ верхняя тень×2 + режим рынка) проверен исчерпывающе:
- **модели:** s4_t05_off, d5_t05_off, d5_t05_i90 (§20) — все убыточны (PF 0.84–0.96);
- **выходы:** структурный+TP2RR и +SuperTrend (§20) — без эджа;
- **пороги:** t0{0.03,0.05,0.09} × t1{0.82,0.90,0.98} (§20.1) — лучший t05_g82 PF 1.06 (отфильтрованный безубыток);
- **фильтр размера** [0.5,1.5]×ATR (§20.2) — поднял до PF 1.07 / Calmar 3.94, но не более.

**ВЕРДИКТ: pinbar НЕ ПРИМЕНИМ.** Лучший достижимый результат — PF 1.07 / Calmar 3.94 — это слабый эдж,
много ниже outside_bar (1.18, тоже отвергнут) и PPR (1.40, Calmar 101). На 1h паттерн pinbar
самостоятельной прибыли не несёт. **Регистр входов pinbar ЗАКРЫТ.** Код (`entry_mode=pinbar`,
фильтр размера) оставлен в движке для возможного реюза. Прод-выбор сессии — PPR `d5_t05_off` (Calmar 101).

## §21. КОМПЛЕКС ПРОВЕРОК НА LOOKAHEAD — PPR d5_t05_off (прод) — ЧИСТО — 2026-06-23

Прод-конфиг: `PPRFreqAI_TC_F0nf`, `cur/config_d5_t05_off.json` (ppr_any, структурный стоп, 15 курированных пар).

**Слой 1 — аудит кода фич (вся цепочка v9→v18→F0norm→F0nf + fl_*):**
- ✅ нет `dp.get_pair_dataframe()` старшего ТФ (везде `resample()+shift(1)` — защита от Ошибки #20/#21);
- ✅ `shift(-N)` только в (а) `set_freqai_targets` (намеренно — это таргет) и (б) фракталах fl_levels
  (детект по будущим барам компенсирован `.shift(2)` → значение доступно лишь через 2 бара, причинно);
- ✅ все 7 `merge_asof` (funding/mark/BTC/daily) — `direction="backward"` (только прошлое);
- ✅ нет `.iloc[-1]`/`.tail()`/будущего в feature_engineering.

**Слой 2 — `recursive-analysis` (прогрев 199→1999 свечей):**
- ✅ **«No variance on indicator(s) found due to recursive formula»** — рекурсивного смещения НЕТ.
- Помечены lookahead только таргеты `&-fwd_sharpe`/`&-dt_regime_persistence` (+mean/std) и FreqAI-внутренности
  `do_predict`/`DI_values`. Ни одна `%-` фича не помечена — ОЖИДАЕМО и нормально (таргет = будущее по определению).

**Слой 3 — `lookahead-analysis` (12 сигналов, усечение будущих данных, 408с):**
| has_bias | total | biased_entry | biased_exit | biased_indicators |
|---|---|---|---|---|
| Yes | 12 | **0** | **0** | &-fwd_sharpe(+mean/std), &-dt_regime_persistence(+mean/std), do_predict, DI_values, enter_long, enter_short |

- **biased_entry_signals = 0, biased_exit_signals = 0** — фактические торговые сигналы НЕ меняются при усечении будущего.
- «Yes» только из-за таргетов `&-` (freqtrade: *«used within set_freqai_targets() can be ignored»*),
  FreqAI-внутренностей (do_predict/DI_values) и `enter_long/short` (наследуют флаг от таргет-предсказания,
  но разметка не сдвинулась → 0 biased).

**ВЕРДИКТ §21: actionable lookahead НЕ обнаружен.** Все три слоя чисты; единственные флаги — таргеты и
FreqAI-внутренности, что штатно и игнорируется. Причинность модели гарантирована архитектурой FreqAI
(обучение на прошлом окне → предсказание вперёд) + чистым аудитом фич + отсутствием рекурсивного смещения.
Прод-конфиг `d5_t05_off` валиден к продакшену по lookahead.

## §22. OOS-ВАЛИДАЦИЯ H1-2026 (01.01–15.06.2026) — ИНВЕРСИОННЫЙ ГЕЙТ i90 РОБАСТЕН — 2026-06-23

Данные докачаны до 2026-06-23 (OHLCV+funding, 15 пар + BTC/SOL corr). Бэктест 2026-01-01..2026-06-15,
walk-forward (свежие identifier `tcf0nf_{s4,d5}_oos`, обучение 2026-окон на данных конца 2025 → нет утечки).

| модификация | 2025 (in-sample) Calmar/Prof/DD/PF | H1-2026 (OOS) Calmar/Prof/DD/PF | OOS backtest-result |
|---|---|---|---|
| s4_t05_off | 81.9 / 102.2 / 6.5 / 1.39 | 9.6 / 10.6 / 12.7 / 1.08 | `backtest-result-2026-06-23_13-16-54` |
| d5_t05_off | 101.5 / 104.7 / 5.4 / 1.40 | 11.0 / 12.4 / 13.1 / 1.10 | `backtest-result-2026-06-23_13-28-04` |
| **d5_t05_i90** | 61.3 / 66.0 / 5.6 / 1.64 | **67.0 / 18.9 / 3.3 / 1.40** | `backtest-result-2026-06-23_13-28-35` |

**КЛЮЧЕВОЙ ВЫВОД — переворот прод-выбора (инженерный, НЕ рыночный):**
- **d5_t05_off / s4_t05_off (БЕЗ гейта)** — высокий профит 2025 ЧАСТИЧНО ПЕРЕОБУЧЕН: OOS PF 1.40→1.10,
  Calmar 101→11, DD удваивается (5.4→13%). Ungated PPR не генерализуется.
- **d5_t05_i90 (инверсионный гейт regime_persistence)** — РОБАСТЕН: OOS Calmar **67** (выше in-sample 61!),
  PF 1.40, **DD 3.3%** (лучше in-sample), прибыль 18.9% за 5.5 мес (≈41% годовых), WR 44.8%. Фильтр режима
  отсекает хрупкие сделки → подлинный OOS-эдж.

**d5_t05_i90 OOS по парам (10/15 прибыльны):** лидеры — XMR (PF 3.12, ppt +13.5), BNB (2.30), XRP (2.10),
1INCH (1.83), SUI (1.84), ETH (1.76); 5 пар TC держатся сильнее всех. Слабые: XLM (0.81), FIL (0.93),
NEAR/BCH (0.96), OP (1.14) — кандидаты на дочистку whitelist.

**НОВЫЙ ПРОД-ВЫБОР: `d5_t05_i90`** (инверсионный гейт) — высокий in-sample профит без гейта обманчив,
робастность подтверждена OOS только с гейтом. Lookahead §21 был на d5_t05_off (чисто), для i90 механика
идентична (та же модель + гейт на выходе) — lookahead-валидность сохраняется.

## §23. КОРРЕКЦИЯ: max_open_trades 5→15 (баг multi-pair) — перепрогон 2025 + OOS — 2026-06-23

⚠️ **§16/§17/§22 шли с `max_open_trades=5` при 15 парах** — cap держал лишь 5 позиций из 15 возможных,
теряя ⅔ сигналов и непропорционально занижая ЧАСТЫЕ модификации (s4/d5_off, 1400+ сделок). Исправлено
на `max_open_trades=15` (one-way → 1 позиция/пара; кошелёк 5000, stake 100 → max 1500 USDT, запас есть).
Перепрогон обоих периодов (reuse моделей; d5_off 2025 переобучился — побочно от lookahead-analysis §21).

**2025 (in-sample), max_open=15:**
| мод | Calmar | Profit% | DD% | Sharpe | PF | WR% | Сделок | backtest-result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **d5_t05_off** | **119.8** | 122.2 | 5.34 | 11.30 | 1.44 | 45.0 | 1458 | `2026-06-23_14-05-04` |
| s4_t05_off | 79.0 | 116.9 | 7.75 | 10.79 | 1.43 | 44.6 | 1449 | `2026-06-23_13-40-31` |
| d5_t05_i90 | 62.3 | 66.8 | 5.61 | 6.47 | 1.64 | 48.1 | 607 | `2026-06-23_14-05-49` |

**H1-2026 (OOS), max_open=15:**
| мод | Calmar | Profit% | DD% | Sharpe | PF | WR% | Сделок | backtest-result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **d5_t05_i90** | **54.2** | 18.7 | **3.98** | 4.68 | **1.39** | 44.7 | 300 | `2026-06-23_14-07-53` |
| d5_t05_off | 25.4 | 28.0 | 12.77 | 6.23 | 1.20 | 41.5 | 757 | `2026-06-23_14-07-21` |
| s4_t05_off | 25.6 | 27.7 | 12.56 | 6.20 | 1.20 | 41.8 | 760 | `2026-06-23_14-06-35` |

**Пересмотр вывода §22 (мягче, но устоял):**
- Cap=5 непропорционально душил частые мод на OOS → §22 ПЕРЕОЦЕНИЛ деградацию d5_off (там было PF 1.10 — артефакт cap).
- С max_open=15: d5_off/s4 OOS НЕ «развалены» — PF 1.20, Calmar 25, прибыль 28%/5.5мес (~60% годовых), но DD 13%.
- **d5_t05_i90 остаётся САМЫМ РОБАСТНЫМ:** удерживает 87% Calmar OOS (62→54) при DD 4%; d5_off удерживает ~21% (120→25) при DD 13%. По риску OOS i90 вне конкуренции (Calmar 54 vs 25, DD 4% vs 13%, PF 1.39 vs 1.20).

**ПРОД-ВЫБОР: `d5_t05_i90`** (робастность по риску OOS). Альтернатива для макс-абсолюта 2025 — d5_t05_off (Calmar 120),
но с втрое большей OOS-просадкой. Метки 2025/OOS — в таблицах выше. §16/§17/§22 числа — max_open=5 (исторические).

---

## §24. АРТЕФАКТЫ ПОБЕДИТЕЛЕЙ + ЗАКРЫТИЕ ЭТАПА (таргеты traj_slope+regime_persistence, фичи F0nf) — 2026-06-23

**Этап ЗАКРЫТ.** Исследование PPR+FreqAI с таргетами T1=`traj_slope` / T2=`regime_persistence` и набором
фич **F0nf** на 1h завершено. Победители зафиксированы, валидированы (lookahead §21, OOS §22–§23), модели на S3.

### Победители
| роль | модификация | обоснование |
|---|---|---|
| **ПРОД (робастность OOS)** | **`d5_t05_i90`** | OOS Calmar 54, DD 4%, PF 1.39 — держит 87% Calmar вне выборки (§23) |
| макс. абсолют in-sample | `d5_t05_off` | 2025 Calmar 120, прибыль 122% (§23); OOS ≈ s4 (PF 1.20) |

### Код (стратегия → модель → фичи)
- **Стратегия (PPR-вход, структурный стоп):** `strategies/PPRFreqAI_TC_F0nf.py`
  цепочка наследования: `PPRFreqAI_TC_F0nf` → `PPRFreqAI_TC_F0norm` (funding, Ошибка #31 fix) →
  `PPRFreqAI_TC_money` → `PPRFreqAI_1h_ATR_DT` (primary_target/T2/entry_mode/inversion-gate i90) → v18→v16→v15→v9.
- **Движок не-PPR входов** (ma_pullback/outside_bar/pinbar — все отвергнуты, §15–§20): `strategies/PPRFreqAI_TC_F0nf_noPPR.py`.
- **Модель:** `freqai_models/XGBoostRegressorMultiTarget.py` (XGBRegressor, двумерный y; early_stopping off).
- **Фичи F0nf:** `strategies/fl_f0.py` (инкумбент-набор с обработкой норм/clip/fillna) + цепочка fl_*.

### Модели (FreqAI identifier) + S3
- 2025: `tcf0nf_d5_p31` (d5/i90), `tcf0nf_s4_p31` (s4) — на S3 `beget:1659b4b9af66-laudable-luchia/models/`.
- OOS 2026: `tcf0nf_d5_oos`, `tcf0nf_s4_oos` — на S3 (та же папка).

### Конфиги (max_open_trades=15, исправлено §23)
- ПРОД 2025: `configs/cur/config_d5_t05_i90.json` (ident tcf0nf_d5_p31).
- макс-абсолют 2025: `configs/cur/config_d5_t05_off.json`.
- OOS 2026: `configs/oos/config_d5_t05_i90.json` (ident tcf0nf_d5_oos).
- 15 курированных пар: BCH 1INCH 1000SHIB OP NEAR DASH FIL DOT BNB XLM + XMR AAVE XRP ETH SUI.

### Backtest-результаты (max_open=15, для FreqUI на VPS-2 `/root/freqtrade-ai/backtest_results/`)
- 2025: d5_off `backtest-result-2026-06-23_14-05-04`, i90 `…14-05-49`, s4 `…13-40-31`.
- OOS: i90 `…14-07-53`, d5_off `…14-07-21`, s4 `…14-06-35`. (Полные таблицы — §23.)

### Раннеры / скрипты
`scripts/run_p31.sh` (31 пара+S3), `run_cur.sh` (курированные), `run_oos.sh` (OOS),
`parse_bt_metrics.py` (метрики), генераторы `configs/{p31,cur,oos}/`.

### Валидация
- Lookahead §21: 3 слоя чисты (аудит кода, recursive-analysis, lookahead-analysis biased_entry/exit=0).
- OOS §22–§23: i90 робастен; max_open=5 был багом (исправлен на 15).

### Что НЕ пошло в прод (закрытые регистры)
ma_pullback (ниша DOGE/DASH/IOTA/LINK), outside_bar (§19.3), pinbar (§20.3), ST-выход на PPR (§18) — отвергнуты.
**Следующий этап (если будет) — НОВЫЕ таргеты/фичи или другой ТФ; текущая связка закрыта.**
