# PPRFreqAI_1h_ATR_DT-B — Журнал исследования (T2 = extrema)

> **Назначение:** исследование двойного таргета **DT-B** = `fwd_sharpe × extrema_smoothed`,
> по структуре завершённых **DT-A** (`fwd_sharpe × atr_ratio`, журнал `PPRFreqAI_1h_ATR_DT_A.md`)
> и **DT-C** (`fwd_sharpe × abs_return`, журнал `PPRFreqAI_1h_ATR_DT.md`).
>
> **✅ СТАТУС: ИССЛЕДОВАНИЕ ЗАВЕРШЕНО (2026-06-13).** Главный итог: DT-B **работает через SEEK (инверсия) —
> гипотеза плана (S>G) подтверждена, но СЛАБЕЕ DT-A.** extrema предсказуем (IC t1=0.47), guard НЕ платит,
> reversal-seek режет DD ÷1.45 (3.5%→2.4%) и растит Calmar +19% (18→21.6), но Calmar не вполне робастен по
> сидам, а No-PPR показывает слабый standalone-вклад. **DT-A (atr_ratio-инверсия, Calmar ~39/DD 1.35%) остаётся
> сильнее.** Полный вердикт — в конце файла (раздел «ИТОГОВЫЙ ВЕРДИКТ DT-B»).
>
> **Почему DT-B был следующим:** DT-C (abs_return) и DT-A (atr_ratio) — оба **БЕЗНАКОВЫЕ** T2: не платят
> напрямую (DC-C гейт бесполезен; DT-A работает только ИНВЕРТИРОВАННО). `extrema` — первый **ЗНАКОВЫЙ
> непрерывный** T2 (не first-hit псевдо-классификатор, который уже отклонён): по конструкции
> направление-специфичен → платит через seek. Это недостающий тип второго таргета.

---

## 0. Что такое DT-B и зачем

| | T1 (направление) | T2 (ортогональный) | corr T1↔T2 | механизм T2 |
|---|---|---|---|---|
| **DT-B** | `fwd_sharpe` h24 | **`extrema_smoothed`** (order=12) | **−0.32** (слабо анти-корр) | близость к локальному экстремуму [−1,+1] |
| DT-A ✅ | `fwd_sharpe` h24 | `atr_ratio` h24 | −0.083 | расширение/сжатие vol (БЕЗНАКОВЫЙ) |
| DT-C ✅ | `fwd_sharpe` h24 | `abs_return` h24 | +0.007 | магнитуда хода (БЕЗНАКОВЫЙ) |

**`extrema_smoothed[t]`** (`analytics/target_lab/targets/extrema_smoothed.py`, `TARGET_TYPE=regression`,
`HORIZON_TYPE=extrema` — НЕ фикс-горизонт): argrelextrema по low/high в окне ±`order` баров → метки
−1 (локальный минимум) / +1 (локальный максимум) / 0, затем Gaussian-сглаживание (σ=order/4).
- `< −0.3` → свеча близка к локальному **дну** → ожидаем отскок ВВЕРХ.
- `> +0.3` → свеча близка к локальной **вершине** → ожидаем отскок ВНИЗ.
Look-ahead только в таргете (±order будущих баров для разметки); reference_feature past-only.

**Гипотеза DT-B (ДВЕ, пред-регистрируем ОБЕ — урок DT-A об инверсии):**
- **(G) exhaustion-guard** (momentum-логика, текущий гейт стратегии `dt_max_extrema`): НЕ входить у
  экстремума — блок long при `extrema>+thr` (вершина), short при `extrema<−thr` (дно). Ставка: ход продолжится.
- **(S) reversal-seek** (mean-reversion, ИНВЕРСИЯ — вероятный победитель): входить ТОЛЬКО у экстремума —
  long требует `extrema<−thr` (дно), short требует `extrema>+thr` (вершина). **PPR — сам разворотный паттерн**,
  поэтому концентрация на предсказанных экстремумах может усилить лучшие reversal-сетапы (прямой аналог
  инверсии DT-A: наивный гейт провалился, инвертированный — выстрелил).

**Отличие от DT-A/DT-C:** extrema — ЗНАКОВЫЙ и НАПРАВЛЕНИЕ-СПЕЦИФИЧНЫЙ (вето по стороне входа), а не
симметричный keep-фильтр. Это и новизна, и риск (corr −0.32 → может частично ДУБЛИРОВАТЬ направление Шарпа).

---

## 1. Выводы DT-A/DT-C, которые ПЕРЕНОСИМ (чтобы не повторять)

1. **T1-фичсет общий.** Направление (fwd_sharpe) одинаковое → лучший T1-фичсет уже найден:
   **impulse-25 + группа `time`** (база `config_dta1_real_bt.json`). DT-B стартует с него, исследуется
   ТОЛЬКО предсказуемость extrema (T2) и нужны ли extrema-специфичные фичи.
2. **Конфаундер порога ОБЯЗАТЕЛЕН.** Смена таргета/фич сдвигает амплитуду предсказаний → сравнивать
   деньги ТОЛЬКО после свипа порога (`min_sharpe × dt_max_extrema` И инверсия), не на фикс-значении.
   Сначала снять РАСПРЕДЕЛЕНИЕ предсказанного `&-dt_extrema` (`models/<id>/backtesting_predictions/*.feather`),
   потом свипать порог по его перцентилям (как делали для atr_ratio: p25/p50/p75).
3. **IC ≠ деньги.** DT-A: IC 0.51 atr_ratio был огромен, но прямой гейт деньги УБИЛ; ценность реализовалась
   только инверсией как risk-adjusted (DD÷2.6). Судить DT-B по Calmar/DD при ОПТИМУМЕ порога, не по IC.
4. **Аддитивность > замена.** Паттерн lean→impulse→+time: выигрывает ДОБАВЛЕНИЕ группы к ядру. Для
   T2-extrema кандидаты-группы (структура/позиция цены): `swing_position, levels, smart_money,
   sequence_patterns, prediction_proxy` — проверить per-pair скринингом (Фаза 0).
5. **⭐ ГЛАВНЫЙ урок (знаковость).** DT-C (abs_return) и DT-A (atr_ratio) — БЕЗНАКОВЫЕ → прямой гейт не
   платит (DT-A пришлось инвертировать). `extrema` ЗНАКОВЫЙ → ГИПОТЕЗА: может платить напрямую (guard).
   НО **ВСЕГДА тестировать и инверсию** (reversal-seek) — у DT-A именно инверсия выстрелила.
6. **⭐ No-PPR контроль ОБЯЗАТЕЛЕН** (по запросу пользователя в DT-A). `use_ppr_gate=false` + T2-гейт:
   является ли extrema-гейт самостоятельным edge или только надстройкой над PPR. (DT-A: PPR несущий,
   гейт сжатия — комплементарный, не самостоятельный.)
7. **σ_run ОБЯЗАТЕЛЕН** перед доверием к пику (сиды 43/44/45). Пики на 20-60 сделках = одна реализация
   (DT-A: seed42 Calmar 45-49 → робастно ~33-39 по 3 сидам; глубокие хвосты 5-11 сделок = артефакт).
8. **Инфра-грабли:** `plot_feature_importances: 0`; `rm -rf models/<prefix>_*` перед батчем;
   `noise_standard_deviation: 0` для интерпретируемости IC; деньги — `noise 0.01` только в финале.
9. **corr −0.32 (НЕ строго ортогон.):** extrema частично анти-коррелирует с направлением → в Фазе 1
   проверить, что добавление T2 НЕ роняет t0 (как у DT-A vol-групп: t1↑ но t0↓ = effective-N).

---

## 2. План DT-B по фазам (аналог DT-A, переиспользование инфраструктуры)

### Фаза 0 — Скрининг предсказуемости extrema (T2) [агент 06/05, локально, ~25 мин]
- **Oracle** одиночного extrema: `analytics/target_lab/batch_run_extrema.py` (extrema — `HORIZON_TYPE=extrema`,
  generic CLI НЕ годится). Снять Oracle Sharpe/IC/Stability/Tradability на 5 парах → предсказуем ли вообще.
- **Per-pair FL-скрининг** групп против таргета **extrema** (5 пар XMR/AAVE/XRP/ETH/SUI, mask `ppr_any`):
  адаптировать `analytics/feature_lab/dt_per_pair_screen_atr.py` → `TARGETS={"extrema":{"module":
  "extrema_smoothed","params":{"order":12}}}`. Цель: какие группы кросс-парно (≥3/5) предсказывают extrema.
  ⚠️ Проверить, что feature_lab.cli принимает таргет с `HORIZON_TYPE=extrema` (сигнатура `compute(df, order=...)`).
- Ожидание: сильны структура/позиция — `swing_position, levels, smart_money, sequence_patterns`; шум —
  `divergence, macd_extended` (как в DT-A).

### Фаза 1 — Валидация T2-сигнала extrema на лучшем T1-фичсете [VPS-2, ~30 мин]
- База `config_dta1_real_bt.json` (impulse-25+time) → переключить `dt_second_target: extrema`,
  `dt_params: {extrema_order: 12}`. Прогнать **S1 (реальный) vs S4 (shuffle-пол)** (`shuffle_target=true`),
  снять per-target IC: `validation-ic` (t0=sharpe ≈0.18) + `validation-ic-t1` (t1=extrema).
- **Решающий вопрос:** t1(extrema) ≫ пол S4? И t0 НЕ деградирует (corr −0.32 → риск дублирования направления)?
  Сравнить t1(extrema) с DT-A t1(atr_ratio)=0.51 и DT-C t1(abs_return)=0.14.

### Фаза 2 — Аддитивный свип структурных групп под T2 [VPS-2, ~40 мин]
- От базы (impulse-25+time, extrema) аддитивно: **+ swing_position**, **+ swing_position + levels**
  (по итогам Фазы 0). Скоринг: t1(extrema) растёт без потери t0; effective-N gap не раздувается.
  Брать НАЧАЛО плато (минимальная добавка). Конфиги-клоны `config_dta2_*` (заменить fl_groups/fl_keep).

### Фаза 3 — Money + свип гейта, ОБА направления [VPS-2, reuse, ~20 мин]
- Снять распределение `&-dt_extrema`, свипать порог в его зоне.
- **(G) exhaustion-guard:** `dt_max_extrema ∈ {0.2, 0.3, 0.4, 0.5}` × `min_sharpe ∈ {0.6..0.9}`.
- **(S) reversal-seek (ИНВЕРСИЯ):** требует НОВОГО флага в стратегии (см. инструкции) — `dt_min_extrema`
  или `dt_extrema_mode: seek`: long требует `extrema<−thr`, short `extrema>+thr`. Свип thr × sharpe.
- **voff (гейт OFF)** = sharpe-only baseline для сравнения (= DT-A voff: s0.80 Calmar ~18, DD ~3.5%).
- Reuse предсказаний (без переобучения). Сравнить с DT-A инверсия-победителем (Calmar ~39, DD 1.35%).

### Фаза 4 — Tier 0/1 валидация победителя [VPS-2, ~90 мин]
- σ_run (сиды 43/44/45 — переобучение + reuse-свип гейта), per-quarter/per-pair (export trades),
  lookahead-аудит (extrema look-ahead в таргете — проверить, что не течёт в фичи; reference_feature past-only).
- **No-PPR контроль** (`use_ppr_gate=false` + extrema-гейт): самостоятельный edge или надстройка над PPR.
- DT-vs-sharpe-only: бьёт ли extrema-гейт voff по risk-adjusted.

---

## 3. Инструкции агенту (для новой сессии)

**Маршрутизация:** Target Analyst (05) — предсказуемость extrema (Oracle + batch_run_extrema);
Feature Analyst (06) — per-pair скрининг, отбор структурных групп (правило: per-pair → between-pairs,
БЕЗ «средней температуры»); FreqAI Agent (03) — обучение, IC, конфаундер порога, батарея, инверсия-гейт.

**Жёсткие правила (CLAUDE.md + память):**
- Перед FreqAI-прогоном спросить локально/VPS-2 (исследование DT-A шло на **VPS-2** `212.8.229.89`,
  путь `/root/freqtrade-ai/`, сервис `freqtrade-freqai`, tmux).
- НЕ объяснять плохие результаты «другим рынком» — искать инженерное решение.
- `lightrag_save`/заметки — только после подтверждения пользователя.
- Журнал DT-B вести в ЭТОМ файле (каждый тест: что менял / результат / вывод; таблица §5).
- **Псевдо-классификаторы (first-hit/triple_barrier/atr_hit/dual_barrier) — НЕ использовать** (отклонены
  пользователем: пробовали в v16, отключили). Только непрерывные регрессионные таргеты.

**Готовая инфраструктура (переиспользовать, НЕ писать заново — всё с DT-A):**
| артефакт | путь | что менять для DT-B |
|---|---|---|
| стратегия (DT + гейт extrema) | `strategies/PPRFreqAI_1h_ATR_DT.py` | гейт `dt_max_extrema` УЖЕ есть; для reversal-seek ДОБАВИТЬ флаг (аналог `dt_max_vol_expand` из DT-A) |
| стратегия (фичсет) | `strategies/PPRFreqAI_1h_ATR_v23_dtfl.py` | — (hybrid, fl_groups/fl_keep) |
| модель (per-target IC + shuffle) | `freqai_models/XGBoostRegressorMultiTarget.py` | — |
| базовый конфиг (impulse-25+time) | `configs/dtfl2/config_dta1_real_bt.json` | `dt_second_target: extrema`, `dt_params:{extrema_order:12}`, `entry_params:{dt_max_extrema:...}` |
| per-pair скрининг | `analytics/feature_lab/dt_per_pair_screen_atr.py` | TARGETS → `extrema_smoothed` (order=12); проверить HORIZON_TYPE=extrema |
| Oracle extrema | `analytics/target_lab/batch_run_extrema.py` | Фаза 0 одиночный oracle |
| money-свип раннер | `runs/run_dta_porog.sh` + генератор (см. DT-A §Phase3) | configs/dtfl2_porog_dtb/; гейт `dt_max_extrema` (+ inverse флаг) |
| No-PPR раннер | `runs/run_dta_nppr.sh` | `use_ppr_gate=false` |
| train+IC раннер | `runs/run_dtfl2.sh <prefix>` | tmux на VPS-2 |
| IC-скоринг | `user_data/scripts/ic_battery_score.py <model> validation-ic-t1` | t1=extrema |

**Чтение вердикта:** IC через `ic_battery_score.py <model> validation-ic-t1` (LAST val-IC + %NEG,
peak игнорировать); деньги — только после свипа гейта (обоих режимов G/S); диагноз по матрице из DT-A журнала.

**⚙️ Новый код, который НАДО написать (минимум):**
1. **reversal-seek гейт** в `PPRFreqAI_1h_ATR_DT.py` (ветка extrema, по аналогии с тем, как для DT-A
   добавили `dt_max_vol_expand`): флаг `dt_extrema_mode: "guard"|"seek"` ИЛИ параметр `dt_min_extrema`.
   - guard (есть): block_long `t2>+dt_max_extrema`, block_short `t2<−dt_max_extrema`.
   - seek (новый): require_long `t2<−thr`, require_short `t2>+thr` (вход ТОЛЬКО у экстремума).
2. **Phase 0 скрипт** — клон `dt_per_pair_screen_atr.py` → `dt_per_pair_screen_extrema.py` (TARGETS extrema).

---

## 4. Пре-регистрируемые решающие правила DT-B
- **T2-жизнеспособность:** t1(extrema) LAST-IC ≫ пол S4. Если ≈пол → extrema непредсказуем, закрыть/искать структурные фичи.
- **T1 не деградирует:** t0(sharpe) ≥ ~0.18 при добавлении T2 extrema (corr −0.32 → особый риск дублирования направления; если t0 падает заметно — extrema дублирует Шарп, а не дополняет).
- **Money — ОБА режима гейта:** сравнить exhaustion-guard (G) И reversal-seek (S) против voff (sharpe-only). Гипотеза: **S (reversal-seek) победит** (аналог инверсии DT-A; PPR — разворотный паттерн).
- **Порог в зоне распределения** предсказанного `&-dt_extrema` (урок DT-A/DT-C #5a).
- **σ_run:** Calmar победителя должен держаться по сидам 43/44/45 (DT-A: пики на малых выборках — артефакт).
- **No-PPR:** edge самостоятельный или надстройка над PPR (ожидание: надстройка, как DT-A).
- **Вердикт DT-B vs DT-A:** какой ортогональный T2 даёт лучший risk-adjusted на P_time-базе. DT-A-планка:
  s0.80 инверсия-сжатие Calmar ~39, DD 1.35% (робастно по 3 сидам).

## 5. Тесты DT-B
| дата | фаза | что | t0 IC | t1 IC | Calmar | DD% | вывод |
|---|---|---|---|---|---|---|---|
| 2026-06-13 | P0 | Oracle extrema (5 пар × order 8/12/16, ts36h) | — | Oracle IC ~0.4 | — | — | extrema предсказуем РЕЗКО кросс-парно: Oracle IC 0.37–0.46, cond-IC на хвостах 0.46–0.74, WR 0.85–0.94, TP-hit 0.77–0.90 на ВСЕХ 5 парах. order=12: med IC 0.39, ic_cond 0.67, WR 0.91, TP 0.87, 333 тр. Слабость — stability_std ~2.25 (>1.0 → REWORK, квартальная нестабильность Oracle). Гейт «предсказуем?» пройден. |
| 2026-06-13 | P0 | per-pair FL-скрининг групп vs extrema (5 пар, mask ppr_any, final_top20) | — | — | — | — | структуру/позицию кросс-парно предсказывают (≥3/5): sequence_patterns 5/5, impulse 5/5 (в базе), prediction_proxy 5/5, trend 5/5, momentum/smart_money/volume/levels 4/5, ichimoku/macd_extended 3/5. Шум 1/5: returns, multi_timeframe, regime. **Аномалия: swing_position 2/5** (reference_feature, но доминируется — выжил лишь на AAVE+SUI как dist_to_low_*). |
| 2026-06-13 | P1 | dtb1_real (impulse-25+time, extrema o12) vs shuffle | **0.1813** | **0.4734** (0%NEG) | — | — | extrema жизнеспособен (t1≫пол −0.015, 2-й после atr_ratio 0.51); t0 НЕ деградировал |
| 2026-06-13 | P3 | money свип G/S × sharpe (reuse) | — | — | G≈voff; **S k010 20.4** | S 2.30 | **Guard НЕ платит; Seek платит** (s080 k010 vs voff 18.3/3.56). Гипотеза S>G подтверждена |
| 2026-06-13 | P2 | dtb2_seq (+sequence_patterns) | 0.1597 | 0.5007 | seek 24.0 (шум) | — | t1↑ t0↓ (effective-N); деньги не лучше базы → несём dtb1_real |
| 2026-06-13 | P4 | σ_run s080 k010 (s42/43/44) + No-PPR | t0 σ≈0.002 | t1 σ≈0.001 | **~21.6** (15–29) | **~2.41** | DD÷1.45 робастно, Calmar+19% НЕ робастен; No-PPR −15% (PPR несущий); лонг-смещён. **DT-B < DT-A** |

### Вердикт Phase 0 (extrema) — 2026-06-13
**extrema IC-жизнеспособен и резко предсказуем.** Oracle (swing_position past-only → extrema) IC ~0.4 кросс-парно,
conditional-IC на хвостах |t|>0.5 = 0.46–0.74, WR/TP-hit очень высокие на всех 5 парах. order=12 (целевой) —
рабочий выбор. → Фаза 1 (обучение FreqAI на impulse-25+time, переключить T2=extrema) оправдана.

**Пересмотр кандидатов Phase 2 (по реальности Phase 0, не по гипотезе плана):**
- Ведущий НОВЫЙ структурный кандидат = **`sequence_patterns`** (5/5), НЕ swing_position (план ошибался —
  swing_position 2/5, доминируется коллинеарными levels/sequence в VIF/corr-прунинге).
- Топ-фичи ≥3/5: `prediction_proxy__ppx_consensus_12`, `ppx_momentum_24`, `trend__macd_hist`, `volume__mfi_14`,
  `sequence_patterns__dir_signature_8`, `impulse__ema5_slope`, `levels__dist_frac_l` (4/5);
  `volume__eom_14`, `impulse__mfi_5`, `trend__dmn_14` (3/5).
- Phase 2 аддитив: **+ sequence_patterns**, затем **+ sequence_patterns + trend** (вместо плановых swing_position/levels).

**Caveats:**
- `prediction_proxy` 5/5 сильна, но это «прокси-предсказания» группа → обязателен past-only/lookahead-аудит в P4
  (extrema-таргет имеет look-ahead в разметке ±order; фичи обязаны быть строго past-only).
- Oracle stability_std >1.0 (квартальная нестабильность) — учитывать в σ_run по деньгам (P4).

**Артефакты P0:** Oracle — `analytics/target_lab/batch_run_extrema_dtb5.py` + `runs/target_lab/batch_*_extrema_dtb5_1h/`;
скрининг — `analytics/feature_lab/dt_per_pair_screen_extrema.py` + `/tmp/dtb_p0_screen.log`.
Конфиги Фазы 1 готовы: `configs/dtfl2/config_dtb1_{real,shuf}_bt.json` (impulse-25+time, T2=extrema order=12).
reversal-seek (S) гейт добавлен в `PPRFreqAI_1h_ATR_DT.py` (`dt_extrema_mode: guard|seek`, `dt_min_extrema`).

### Тесты Phase 1 (валидация T2-сигнала extrema, VPS-2, noise0, 2025, 5 пар) — 2026-06-13
| ран | фичсет | t0 IC | t0 %NEG | t1 IC | t1 %NEG | вывод |
|---|---|---|---|---|---|---|
| **dtb1_real** | impulse-25+time, T2=extrema o12 | **0.1813** | 19 | **0.4734** | **0** | t0 = уровень impulse-25+time (не деградировал!); t1 резко предсказуем, 0%NEG на всех 5 пар (0.435–0.494) |
| dtb1_shuf | shuffle-пол | 0.0075 | 43 | −0.0149 | 49 | пол подтверждён по обоим таргетам |

**Вердикт Phase 1 (extrema) — extrema IC-жизнеспособен, T1 не задет.**
1. t1(extrema)=0.473 ≫ пол −0.015 (0%NEG), 2-й по предсказуемости T2 (atr_ratio 0.51 > **extrema 0.47** > abs_return 0.14).
2. t0(sharpe)=0.1813 — ТОЧНО уровень impulse-25+time (DT-A/DT-C). Риск из corr −0.32 (extrema дублирует направление → роняет t0) НЕ реализовался. Пройдены ОБА пред-рег. критерия P1.
3. **Caveat (главный урок DT-A):** высокий IC ≠ деньги. extrema ЗНАКОВЫЙ → гипотеза «платит напрямую (guard)»,
   но ВСЕГДА тестируем инверсию (reversal-seek). Решающий тест — Phase 3 money (G vs S гейт). Конфиги `config_dtb1_{real,shuf}_bt.json`.

### Распределение предсказанного `&-dt_extrema` (dtb1_real, 43800 баров) — 2026-06-13
mean −0.008, std 0.162, min −0.695, max 0.669. **Амплитуда СЖАТА к нулю** (модель редко зовёт сильный экстремум).
ABS-перцентили: p50 0.113 / p70 0.17 / p80 0.21 / p90 0.26. Хвосты: |t2|>0.2=21.5%, |t2|>0.3=5.4%, |t2|>0.4=1.4%.
**Асимметрия:** t2<−0.3 (дно)=3.7% vs t2>+0.3 (вершина)=1.7% — модель увереннее зовёт ДНО, чем вершину → seek-short редкий, edge в seek-long.
→ урок #5a: дефолт-порог 0.3 почти не биндит; свип в зоне **0.05–0.20**.

### Тесты Phase 3 (money + свип гейта G/S, reuse dtb1_real, 2025, 5 пар) — 2026-06-13
voff (gate off) = sharpe-only: s070 12.90/+15.7/DD6.37/230 · **s080 18.32/+12.4/DD3.56/148** (= DT-A voff, инфра-OK).

| sharpe | G g010 | G g015 | G g020 | **S k010** | **S k015** | S k020 |
|---|---|---|---|---|---|---|
| s0.70 | 12.37/DD5.9/210 | 14.26/DD6.1/219 | 12.48/DD6.4/225 | 13.05/DD4.5/124 | **15.87/DD3.07/87** | 9.45/DD2.7/47 |
| s0.80 | 17.22/DD3.6/137 | 17.33/DD3.6/142 | 17.54/DD3.6/144 | **20.42/DD2.30/84** | 13.59/DD2.1/57 | 4.25/DD3.6/33 |

**Вердикт Phase 3 — DT-B платит через SEEK (инверсия), но СЛАБЕЕ DT-A:**
1. **G (exhaustion-guard) НЕ платит** — flat/ниже voff на обоих sharpe (блок входов у экстремума убирает хорошие PPR-развороты). Наивная momentum-гипотеза отклонена.
2. **S (reversal-seek) платит** — лучший s080 k010: **Calmar 20.42, DD 2.30%, +8.96%, 84 тр** (vs voff 18.32/DD3.56/148): Calmar +11%, DD ÷1.55. s070 k015: 15.87/DD3.07/87 (vs voff 12.90/DD6.37): Calmar +23%, DD ÷2.07.
3. **Гипотеза плана подтверждена** (S>G; PPR разворотный → seek концентрирует развороты). Та же ФОРМА, что DT-A инверсия (risk-adjusted ценой ~30–40% прибыли и ~½ сделок), но МАГНИТУДА вдвое слабее (DT-A: Calmar ~39 / DD 1.35% / ÷2.6).
4. Глубокий seek (k020) — Calmar коллапсирует (33–47 сделок) → не углубляться за k010–k015.
**Кандидат на σ_run: s080 k010** (Calmar 20.4 / DD 2.30 / 84 тр). Свип — `configs/dtfl2_porog_dtb/`, раннер `runs/run_dtb_porog.sh`.

### Тесты Phase 2 (аддитив +sequence_patterns, dtb2_seq) — 2026-06-13
| ран | фичсет | t0 IC | t1 IC | вывод |
|---|---|---|---|---|
| dtb1_real | impulse-25+time (база) | **0.1813** | 0.4734 | лучший t0 |
| dtb2_seq | + sequence_patterns (6 фич) | 0.1597 | **0.5007** | t1 +6%, но t0 −12% (effective-N, как vol-группы DT-A) |

**Вердикт Phase 2:** +sequence_patterns поднимает t1(extrema) 0.473→0.501, НО роняет t0(направление) 0.181→0.160. Money (reuse): seq voff 14.6 (хуже базы 18.3 — t0 драйвит), seq seek k010 24.0 (в пределах сид-шума базы 15–29). **НЕ улучшает робастно — несём базу dtb1_real (лучший t0), как и в DT-A.**

### Phase 4 — Tier 0/1 валидация seek-победителя (2026-06-13)

**IC сид-стабильность (s42/43/44):** t0 = 0.1813/0.1785/0.1781 (σ≈0.002); t1(extrema) = 0.4734/0.4759/0.4732 (σ≈0.001); shuffle-пол t0=0.008 t1=−0.015. → IC 0.47 жёстко сид-стабилен.

**σ_run по деньгам (s080 k010 seek vs voff, 3 сида):**
| конфиг | seed42 | seed43 | seed44 | mean Calmar | DD (3 сида) |
|---|---|---|---|---|---|
| **s080 k010 (seek)** | 20.42 | 15.45 | 28.88 | **~21.6** | 2.30/2.73/2.19 (**~2.41%**) |
| s080 voff (база) | 18.32 | 19.77 | 16.50 | ~18.2 | 3.56/3.33/3.61 (~3.5%) |

→ **DD режется робастно ÷~1.45 на ВСЕХ сидах**, но **Calmar +19% в среднем НЕ робастен** (s43: k010 15.45 < voff 19.77 — на одном сиде seek не бьёт voff по Calmar). voff = точно σ_run DT-A (16.5–19.8) → инфра-консистентна. s070 k015 отвергнут (2.8→25.5 по сидам — артефакт).

**Per-quarter/side (s080 k010, seed42, 84 тр, Calmar 20.36, PF 1.55, Sortino 3.43):**
- **Long 53 тр +10.64% / Short 31 тр −1.68%** → **ЛОНГ-СМЕЩЁН (как DT-A)**; seek-short редкий+убыточный (асимметрия распределения: дно зовётся увереннее вершины). Edge в seek-LONG (развороты от дна).
- Месяцы 8/12 плюс; слабые авг–окт 2025 (чоп −24/−27/−52). tp_long 22 (WR 100%, avg +35.5%), stop_loss 46 (−15.9%).

**No-PPR контроль (use_ppr_gate=false, reuse):**
| конфиг (без PPR) | Calmar | Profit% | DD% | Trades |
|---|---|---|---|---|
| s080 sharpe-only (voff) | −4.85 | **−25.0** | 27.1 | 1828 |
| s080 + seek k010 | −3.39 | −15.1 | 23.4 | 1441 |
| s070 + seek k015 | −2.49 | −14.0 | 29.5 | 1586 |

**Вывод No-PPR:** sharpe-only = катастрофа −25% (точно DT-A → **PPR несущий**). seek-extrema едва улучшает (−25%→−15%, DD 27→23) — **слабый самостоятельный фильтр**, СЛАБЕЕ гейта сжатия DT-A (тот доводил No-PPR до −0.7%/DD8). PPR и seek комплементарны, но seek-вклад мал.

**Lookahead-аудит:** (а) IC сид-стабилен + walk-forward (retrain 7d) + shuffle≈0 → не утечка; (б) extrema look-ahead — ТОЛЬКО в разметке таргета (±order), фичи базы (impulse-25+time) past-only; prediction_proxy в базу НЕ вошёл (только в скрининге) → нет утечки прокси. (в) DD-снижение качественное: seek концентрирует развороты от дна (tp_long avg +35.5%).

## 🏁 ИТОГОВЫЙ ВЕРДИКТ DT-B (2026-06-13)

**DT-B РАБОТАЕТ через SEEK (инверсия), гипотеза плана подтверждена — но СЛАБЕЕ DT-A.** extrema как второй (ЗНАКОВЫЙ непрерывный) таргет:
1. **Предсказуем хорошо** (IC t1=0.47, сид-стабилен, 0%NEG; 2-й после atr_ratio 0.51, ×3.4 abs_return 0.14). **t0(направление) НЕ деградировал** (риск из corr −0.32 не реализовался).
2. **Guard (exhaustion, momentum) НЕ платит** — flat/ниже voff. **Seek (reversal-seek, инверсия) платит:** PPR разворотный → концентрация на предсказанных экстремумах усиливает развороты. Пред-рег. гипотеза «S>G» ПОДТВЕРЖДЕНА.
3. **Магнитуда вдвое слабее DT-A:** seek s080 k010 σ_run mean Calmar ~21.6 (vs voff ~18.2, +19%), DD ~2.41% (÷1.45). DD-выигрыш робастен, Calmar — нет (1/3 сида ниже voff). **DT-A инверсия: Calmar ~39 / DD 1.35% / робастно ×2.1.**
4. **No-PPR:** seek-extrema — слабый standalone (−15% vs DT-A гейт сжатия −0.7%). PPR несущий, seek лишь комплементарен и слабее.
5. **Phase 2 (+sequence_patterns):** t1↑ t0↓ (effective-N) — не улучшает деньги робастно; база dtb1_real чище.

**Вердикт DT-B vs DT-A: ПОБЕЖДАЕТ DT-A.** atr_ratio-инверсия (Calmar ~39 / DD 1.35%, робастно) > extrema-seek (Calmar ~21.6 / DD 2.41%, Calmar не вполне робастен). DT-B — реальный, но более слабый risk-adjusted edge; знаковость T2 дала прямой (seek) edge без инверсии vol-режима, но меньшего масштаба.

**Production-кандидат DT-B (если нужен extrema-вариант): `dtb1_real` (impulse-25+time, extrema o12) @ s080, `dt_extrema_mode=seek`, `dt_min_extrema=0.10`.** Робастно: Calmar ~15–29 (mean 21.6), DD ~2.4%, +8–12%, ~80–96 сделок. Но **рекомендация проекта — оставить DT-A** (сильнее).

**Ограничения / следующие шаги:**
- **Лонг-смещение** (шорты −1.7%) — как DT-A, edge на бычьем 2025. OOS-2024 обязателен (общая проблема всех DT, блокирована данными 2023 на VPS).
- Calmar-выигрыш seek не робастен по сидам (DD — да) → DT-B = «DD-фильтр», не «Calmar-усилитель».
- Не углубляться за k010 (k015/k020 — артефакты малых выборок).

**Артефакты P3/P4 (VPS-2):** модели `models/dtb1_{real,s43,s44}`, `models/dtb2_seq`; свипы `configs/dtfl2_porog_dtb/` (money G/S), `configs/dtfl2_porog_dtb_p4/` (σ_run+No-PPR+Phase2); раннеры `runs/run_dtb_porog.sh`, `runs/run_dtb_p4sweep.sh`, `runs/run_dtb_p4.sh`. Локально: `config_dtb1_{real,shuf,s43,s44}_bt.json`, `config_dtb2_seq_bt.json`.

---

## 📎 Аппендикс: Sortino-T1 вместо Sharpe-T1 (по запросу, 2026-06-13)

**Гипотеза пользователя:** заменить fwd_sharpe → fwd_sortino (не штрафует рост вверх) → поднять потолок прибыли;
extrema-seek держит DD. Реализация: флаг `freqai.t1_metric: "sharpe"|"sortino"` в `PPRFreqAI_1h_ATR_v16.py`
(дефолт sharpe, обратно-совместимо; имя колонки `&-fwd_sharpe` сохранено → downstream без правок).

**IC (dtbso_real):** t0(fwd_sortino)=**0.168** (20%NEG, пол 0.009) — предсказуем, чуть ниже Шарпа (0.181); t1(extrema)=0.473 (тот же таргет).

**Конфаундер порога:** sortino-шкала иная (mean 0.669/std 1.093 vs sharpe 0.106/0.550, право-скошена). s=0.8 на sortino-лонге = 40.6% баров vs 10.4% на sharpe → сравнивать ТОЛЬКО при равном числе сделок (свип sortino-порога {0.8,1.2,1.6,2.0}).

**Money (matched-selectivity, reuse dtbso_real):**
| движок | ~сделок | Profit% | DD% | Calmar |
|---|---|---|---|---|
| Sharpe voff s080 | 148 | +12.4 | 3.56 | **18.3** |
| Sortino voff s160 | 186 | +12.76 | 4.83 | 13.9 |
| Sortino voff s200 | 105 | +7.64 | 3.55 | 11.3 |
| Sharpe seek k010 s080 | 84 | +8.96 | 2.30 | **20.4** |
| Sortino seek k010 s160 | 86 | +7.24 | 3.47 | 11.0 |

**Вердикт Sortino — ОТКЛОНЁН, Sharpe лучше.** При сопоставимых сделках Sortino: прибыль та же/ниже, **DD выше, Calmar ниже** (13.9 vs 18.3; seek 11.0 vs 20.4). Толерантность к апсайд-vol → бóльшая просадка, не бóльшая прибыль. **Потолок прибыли движка ~12–16% НЕ зависит от sharpe/sortino** — его задают качество PPR + 5 пар + плечо; смена T1-метрики лишь двигает по границе profit/DD (здесь хуже). Эмпирически подтверждает планочное отклонение Sortino.
**Артефакты:** `config_dtbso_{real,shuf}_bt.json`, `configs/dtfl2_porog_dtbso/`, `runs/run_dtbso{,_sweep}.sh`, модель `models/dtbso_real`. Флаг `t1_metric` в v16 остаётся (полезен для будущих тестов).

---

## Артефакты-референсы (откуда переиспользуем)
- **DT-A (завершён, образец):** журнал `PPRFreqAI_1h_ATR_DT_A.md` (резюме для неспециалиста + раздел «Артефакты»),
  production `configs/_best/config_DTA_BEST_inv_compression_s080_xm05_bt.json`.
- **DT-C (завершён):** журнал `PPRFreqAI_1h_ATR_DT.md` (батарея, IC-методология, money-свип, Tier 0/1, No-PPR v25).
- **Реестр двойных таргетов:** `analytics/target_lab/configs/dt_double_targets_btc_1h.yaml` (DT-B id зарегистрирован, verdict PENDING).
- **Базовая модель/предсказания на VPS-2:** `models/dta1_real|dta1_s43|dta1_s44` (T1=sharpe общий, переиспользовать фичсет).
