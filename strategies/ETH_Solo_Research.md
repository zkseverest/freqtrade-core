# ETH-perp SOLO — исследование робастной одно-парной стратегии

> **Цель.** Робастная стратегия на ОДНОЙ паре `ETH/USDT:USDT` (perp, 1h осн.), работающая
> «в среднем выше рынка» с PF>1.5 и на 2025, и на 2026 (OOS). Причина выделения ETH в соло:
> на мультипарных наборах фич/таргетов (заточены под альты-развороты) ETH стабильно проигрывает.
> **Создан:** 2026-06-30. **Сервер:** Target/Feature Lab — локально, обучение/бэктест — VPS-2.

---

## §0. Паспорт

| Параметр | Значение |
|---|---|
| Пара | `ETH/USDT:USDT` (futures/perp) |
| ТФ | **1h основной**; 4h — опционально, если скрининг 1h даст положит. результат |
| Горизонт трейда | **8–12h целевой** (зафиксировано 2026-06-30) |
| Движок | **ПЕРЕСОБРАТЬ С НУЛЯ** `ETHSolo_FreqAI.py` (только `IStrategy`+freqai, без цепочки PPRFreqAI/>180 файлов) |
| Модель | `XGBoostRegressorMultiTarget` (regression; classifier сломан) |
| Маска/вход | **скрининг** (always_on/ppr/pinbar/outside/inside/trending) — выбрать по данным ETH |
| Обучение | равномерное на ВСЕХ барах, `sample_weight=1.0` (от ×N отказались в traj_short p3b); маска — только вход+метрики лабов |
| Сервер | Target/Feature Lab — **локально**; train+backtest — **VPS-2** (`root@212.8.229.89`, `/root/freqtrade-ai/`) |

> **Единый журнал.** Все записи — ТОЛЬКО сюда (не дублировать в память). Память `memory/project_eth_solo_research_2026-06.md` — краткий recall-якорь со ссылкой на этот файл.

## §0.1 Операционка (команды — журнал самодостаточен)

- **Данные** (докачка в user-data-ai, rw-volume + `--userdir`):
  `docker compose run --rm -v /home/dev/trade/user-data-ai:/freqtrade/user-data-ai freqtrade download-data --userdir /freqtrade/user-data-ai --pairs "ETH/USDT:USDT" --timeframes 1h 4h --trading-mode futures --timerange 20240101-` (+`--prepend` для начала 1h). dtype `[ms,UTC]` → #31 при merge aux на train.
- **Target/Feature Lab — локально:** `cd /home/dev/trade/analytics && python3 -m <module>`. Скрипты скрина: `target_lab._eth_solo_screen [tf]` (naive-IC), `_eth_model_ic [tf]` (MODEL IC vs shuffle), `_eth_dir_check`, `_eth_ppr_check/_lookahead/_geom/_horizon`, `_eth_dir_oos [tf] [targets…]`.
- **Train + backtest — VPS-2:** `ssh root@212.8.229.89`, `/root/freqtrade-ai/`. `docker compose run --rm freqtrade-freqai backtesting --config <c> --timerange <t>`; синк `rsync -avz user-data-ai/strategies/ root@212.8.229.89:/root/freqtrade-ai/strategies/`.

## §0.2 🧭 НАВИГАЦИЯ ПОСЛЕ КОМПАКТИНГА (читать первым делом)

**🏗️ СТРУКТУРА РАБОТ (директива пользователя 2026-07-03):** этот журнал = **ИССЛЕДОВАНИЕ** (как работают
таргеты × признаки на ETH, проверка гипотез: скрины, абляции, IC, переносимость). **СЕТАПЫ** (торговые идеи,
доросшие до money-разработки) выделяются в **ОТДЕЛЬНЫЕ ветки-журналы** — возможно отдельная сессия/агент.
Протокол выделения сетапа: создать `user-data-ai/strategies/ETH_<Setup>_Strategy.md` по шаблону готовых
([`ETH_Breakout_Strategy.md`](ETH_Breakout_Strategy.md), [`ETH_Extrema_Strategy.md`](ETH_Extrema_Strategy.md)):
§происхождение+обратная ссылка сюда · §вердикт-факты из исследования · §гипотеза · §артефакты/среда ·
§план · **§ЗАДАНИЕ агенту** (что делать, какими инструментами, гейты приёмки). Здесь — только строка-ссылка.
**Этот файл — ЕДИНСТВЕННЫЙ источник истины ИССЛЕДОВАНИЯ.** Все записи только сюда. Память `memory/project_eth_solo_research_2026-06.md` — лишь якорь-ссылка (не дублировать туда).
Порядок восстановления: §0 паспорт → §0.1 команды → §6 реестр таргетов → последние записи «Истории» внизу.

**Инструкции агентов / файлы проекта (читать при работе):**
- Маршрутизация задач — `CLAUDE.md` (корень проекта).
- `agent/agents/05-target-analyst.md` (таргеты, IC-пороги, lookahead), `06-feature-analyst.md` (фичи, MI/perm/VIF/dual/плацебо), `03-freqai-agent.md` (обучение, батарея «4 сигнатуры»), `04-devops-agent.md` (VPS-2, docker, деплой).
- Ошибки FreqAI — `agent/workflows/freqai-errors-reference.md` (#24 NaN-маска, #28 corr-pairlist, #30 обработка фич, #31 dtype, #137 OOM).
- **Эталон пайплайна direction-таргетов** — `user-data-ai/strategies/PPRFreqAI_1h_ATR_TC_traj_slope.md`: **gate №1 = val-IC vs shuffle-пол (~0.008), НЕ деньги** (always-on почти всегда убыточен; деньги дают свип порога + PPR-вход). Драйвер IC там = strategy_metrics `sm_ret_kurt_168` (инкумбент, НЕ FL `ret_kurt_72`).

**VPS-2 (train/backtest) — ssh `root@212.8.229.89`, `/root/freqtrade-ai/` (8 vCPU / 9 GB RAM → OOM-риск на широких наборах):**
- ⚠️ Маунт: `/root/freqtrade-ai/{configs,strategies,data,models,logs,backtest_results}` → `/freqtrade/user_data/{...}` НАПРЯМУЮ (НЕ через `user_data/`). Конфиги класть в `configs/`, движки/fl_ в `strategies/`.
- Бэктест: `docker compose run --rm freqtrade-freqai backtesting --config /freqtrade/user_data/configs/<..>.json --freqaimodel XGBoostRegressorMultiTarget --timerange <t>`.
- Синк: `scp <file> root@212.8.229.89:/root/freqtrade-ai/strategies|configs/…`.
- ⚠️ nohup detached: ssh с `... &` держит сессию (таймаут ssh — норма, процесс ЖИВ). Проверять: `pgrep -af backtesting`, `tail лог`.
- Движок prod: `PPRFreqAI_1h_ATR_v23_dtfl`. `feature_mode:fl_groups`, `feature_keep:[]`=все фичи групп, `primary_target`, `dt_second_target:none`.
  - **Режимы входа:** `use_ppr_gate:false`=always_on ML-only (для IC/feature-скрина, для ДЕНЕГ непригоден); `use_ppr_gate:true`=вход только на PPR-паттерне (money-каркас).
  - **⭐ Барьерные таргеты (Пакет B) ПОРТИРОВАНЫ:** `PPRFreqAI_1h_ATR_DT._barrier_target` + сет `_BARRIER`. Реализованы `ppr_native_structural` + `triple_barrier` (first-hit {-1,0,+1}, N=24; для ATR-барьеров есть помощник `_atr_wilder`). Чтобы добавить новый barrier-таргет: (1) написать ветку в `_barrier_target(name,df,N)` (порт из `analytics/target_lab/targets/<name>.py`), (2) добавить имя в `_BARRIER` (→ авто в `_VALID_PRIMARY`), (3) py_compile + **проверить паритет метки vs target_lab** + scp движка. `gen_eth_ablation.py` уже знает barrier-имена (hz=24).
  - `_VALID_PRIMARY` = {fwd_sharpe, ema_slope_angle, signed_abs_return, traj_slope, traj_mono} ∪ `_BARRIER`. `traj_slope` точки `dt_params.traj_points` (ETH `[24,36,48]`).
  - **⭐ orderflow ПОДКЛЮЧЁН:** группы `orderflow`(48ф)+`orderflow_intrabar`(12ф,4×15м) в `_FL_MODULES`; метод `_enrich_orderflow` грузит feather (перп/спот aggTrades+intrabar) и подмешивает of_*/квартили. Данные `data/binance/orderflow/ETHUSDT-*` на VPS-2 есть.
  - **⭐ Запрет перевхода:** `confirm_trade_entry` в v23_dtfl, флаг `block_same_candle_reentry` (деф True) — блок входа если сделка закрылась в той же 1h-свече. ОБЯЗАТЕЛЕН для money (иначе always-on-перевходы завышают PF).
- **⭐ ИЗВЛЕЧЬ val-IC (gate №1, БЕЗ переобучения)** — модели пишут TensorBoard, если `save_backtest_models+activate_tensorboard=true`. По идентификатору: `docker run --rm -v /root/freqtrade-ai/models:/mnt/models -v /root/freqtrade-ai/scripts:/scripts --entrypoint python3 freqtrade-ai-freqtrade-freqai:latest /scripts/ic_battery_score.py /mnt/models/<identifier>` → строка «ОБЩАЯ median LAST val-IC» + по парам. Тег `validation-ic`=t0 (primary), `validation-ic-t1`=T2. Судить по LAST (не peak), shuffle-пол ≈0.008.

**Локально (Target/Feature Lab) — `cd /home/dev/trade/analytics && python3 -m <module>`:**
- 🚦 **ГЕЙТ СКРИНА ТАРГЕТОВ = `python3 -m target_lab.screen_v2 <targets…>`** (2026-07-03): честный forward MODEL-IC (train2024→2025, train24+25→2026, БЕЗ median фолдов) + shuffle-пол + тавтология-батарея (ref + past_ret/vol_pct/c1_pos/atr_pct) + вердикт NOISE/NO-TRANSFER/UNSTABLE/ANCHOR/CANDIDATE. **Валидирован против ПОЛНОГО FreqAI-пайплайна: 12 таргетов = 11/12 точных вердиктов + 1 нюанс (dbanrm→ANCHOR при PROD ✗, вывод тот же); групповой уровень (atr_ratio, 8 групп): Spearman ранжирования 0.881 IS / 0.762 OOS, Pearson 0.944/0.826.** Правило: ANCHOR на ЗНАКОВОМ таргете с величинным якорем (atr_pct/vol_pct) ≠ торговый сигнал. ⛔ naive `_eth_solo_screen` и `_eth_model_ic` как гейт DEPRECATED (naive ложноположителен/-отрицателен, model_ic завышает median фолдов).
- Legacy-скрины (история Фазы 1): `_eth_solo_screen [tf]`, `_eth_model_ic [tf]`, `_eth_dir_check`, `_eth_ppr_check/_lookahead/_geom/_horizon`, `_eth_dir_oos [tf] [targets]`, `_eth_dir_overlay`.
- 🆕 **Пакет G (T22–T25):** модули `target_lab/targets/{fwd_ret_skipfirst,path_asymmetry,traj_slope_short,meta_rule_outcome}.py` — у каждого `compute()` + `reference_feature()` (past-only зеркало для tautology-теста). Сигнал/знак правила: `signals/c1_ema_any.py` (`compute`→bool-маска, `direction`→±1). YAML-конфиги создавать по workflow агента 05 (шаблон `atr_ratio_btc_1h.yaml`; для T25 поле `mask: c1_ema_any` ОБЯЗАТЕЛЬНО). Данные ETH: `user-data-ai/data/binance/futures/ETH_USDT_USDT-1h-futures.feather` (21878 баров 2024-01→2026-06).
- Feature val-IC: `feature_lab._eth_val_ic <run_dir> <target> <H> [mode]`. FL прогон: `python3 -m feature_lab.cli run --config feature_lab/configs/<..>.yaml`.
- Генератор prod-конфигов: `python3 analytics/gen_eth_ablation.py {pilot|standalone <target>}` → `user-data-ai/configs/eth_ablation/`.
- ⚠️ feature-модули: правишь фичу → синхронизируй ОБА `analytics/feature_lab/features/X.py` + `user-data-ai/strategies/fl_X.py` (+scp на VPS). Имя группы `time`=файл `time_features.py`.

**📌 ТЕКУЩИЙ СТАТУС (2026-07-01, для продолжения после компактинга):**
- **Пакет A (НАПРАВЛЕНИЕ continuous) — НА ПАУЗЕ** (не закрыт, решение пользователя). Итог: fs/traj_slope OOS не переносятся; робастна только группа `volatility`. См. §6.1 матрицу.
- **Пакет B (НАПРАВЛЕНИЕ барьерные) — АКТИВНЫЙ.** `ppr_native_structural` ЗАВЕРШЁН: solo-таргет ML-денег НЕ даёт (геометрия-тавтология, IC 0.475 у одной структурной фичи > ML; свипы/фильтры не подняли PF>1.5). Выделен в отдельный журнал **[`ETH_Breakout_Strategy.md`](ETH_Breakout_Strategy.md)** (паттерн пробоя hi/lo пред. свечи + фильтры).
- **✅ Пакет B barrier — 6 из 6 ЗАВЕРШЕНЫ, ПАКЕТ ЗАКРЫТ (2026-07-02), сводка (детали §6.1 + История):**
  - **ЗНАКОВЫЕ (direction) — ❌ все 4 OOS НЕ переносятся:** `triple_barrier` (Spearman IS↔OOS −0.34), `dual_barrier` (−0.24, знаковая волат., `volatility` инвертируется), `atr_hit_21` (−0.14, ни одна группа не держит), `dual_barrier_atr_norm` (**−0.20, редундант dual_barrier**, ÷ATR знак не чинит, `volatility` 0.071→−0.165, 11/22 флип). 4 знаковых barrier + Пакет A = **направление ETH на OOS мёртво (окончательно)**. `orderflow` эджа не даёт (кроме геометрии ppr_native). Порты: `_BARRIER={ppr_native_structural, triple_barrier, atr_hit_21}` (+`_atr_wilder`); `dual_barrier`/`dual_barrier_atr_norm` в `_named_target`.
  - **`excursion_atr` (БЕЗНАКОВЫЙ=величина/MAE) — ⚠️✅ ЧАСТИЧНЫЙ перенос:** Spearman −0.06, 5 групп держат IС>0.03 IS≈OOS (`time` 0.118→0.118). Величина переносится, знак нет. Vol-мера (гейт/сайзинг, не вход). Порт в `_named_target`.
  - **`extrema_smoothed` (РАЗВОРОТ) — ❌ solo ML-money нет:** IC 0.5–0.6 = момент-реактивность (FI: MACD 38%/осц 25%/структура 16%), не форкаст. Деньги: order12=убыток, order24 MR=PF~1.05/DD14–19%. **→ отдельный журнал [`ETH_Extrema_Strategy.md`](ETH_Extrema_Strategy.md)** (+ чистая стратегия `ExtremaMR.py`, FreqUI-грабли внутри). Порт extrema в `_named_target` (order из dt_horizon).
- **⭐ ORDERFLOW ИСПРАВЛЕН:** `orderflow`+`orderflow_intrabar` в `PROD_GROUPS` (`gen_eth_ablation.py`) → все абляции теперь 22 группы.
- **⭐ ПАРАЛЛЕЛЬНЫЙ РАННЕР:** `run_dual_par.sh` (scratchpad + VPS) — пул `xargs -P N` по всем 44 конфигам (IS+OOS вместе), env-кап потоков (n_jobs=3 в конфиге). P=3 → 44 прогона за 11 мин (×5 к последовательному). RAM 9GB → P=3 предел (~2GB/прогон, 3GB запас); P=4 рискует OOM. **8 vCPU / 9GB** (НЕ 12/15).
- **✅ Пакет D (ВОЛАТИЛЬНОСТЬ ML) — старт 2026-07-02:** `atr_ratio` ПРОГНАН PROD IS+OOS (портирован в `_named_target` как primary, паритет 1.0; конфиги `eth_A_atr_ra_{solo,oos26}_*` на VPS). **РЕЗУЛЬТАТ: Spearman IS↔OOS +0.963, 22/22 групп держат, 0 флип, OOS≥IS** — ЗЕРКАЛО направления (§6.1 + факт №5). Screening 0.56/0.65 подтверждён в честном walk-forward. Оговорки: безнаковый (гейт, не знак); часть IC=vol-автокорр (тавтология-аудит ⏳); деньги через ИНВЕРСИЮ (DT-A).
- **✅ ТАВТОЛОГИЯ-АУДИТ atr_ratio ВЫПОЛНЕН (2026-07-02):** одна past-фича `vol_percentile_200` |IC| 0.51/0.44 ≈/> ML-групп ⇒ бо́льшая часть IC = тривиальная vol-mean-reversion; ЗАМЕТНО сверх пола лишь `time` 0.56 (интрадей-сезонность) и `impulse` 0.47. Перенос реален, но скрытой альфы нет — vol-фичи достаточно для гейта (§6.1).
- **✅ ПАКЕТ D ЗАКРЫТ (2026-07-02) — все 4 vol-таргета прогнаны PROD IS+OOS:** ВСЕ робастно переносятся (Spearman 0.86–0.96, 22/22 держат, 0 флип) — **волатильность ETH предсказуема железно и OOS-стабильно (факт №6).** Иерархия: `atr_ratio` ЯДРО (нетривиальный вклад = `time`-сезонность 0.55); `realized_vol_ratio`+`parkinson_natr` РЕДУНДАНТНЫ (corr таргета 0.84/0.90–0.97, HL-vol родня); `bb_width_change` иной профиль (momentum/vol, corr групп 0.20), IC выше НО тривиален (голая `bb_width` |IC| 0.42 = медиана ML). Общий урок: vol = единое предсказуемое ядро, но БЕЗНАКОВОЕ = гейт/сайзинг, НЕ деньги. Порты в движке (`_named_target`), теги `rvr`/`park`/`bbw`, все таблицы+вердикты §6.1.
- **🆕 ИНФРАСТРУКТУРА direction-v2 СОЗДАНА (2026-07-03):** (а) таргеты **T22–T25** в `target_lab/targets/` (fwd_ret_skipfirst / path_asymmetry / traj_slope_short / meta_rule_outcome) + сигнал `signals/c1_ema_any.py` (`compute`=маска, `direction`=знак правила) — смоук-тест пройден; (б) **14 новых фич** в 4 группах, синхронно lab+fl_ (time: funding_dist/is_funding_hour/session_first_hour/hour_vol_ratio; volatility: atr_3/vol_percentile_200/squeeze_age_96/expansion_age_96; momentum: roc_3/roc_5/rsi_5; microstructure: wick_asym_12/sweep_low_rate_24/sweep_high_rate_24) — ⚠️ fl_-файлы НЕ scp-нуты на VPS-2 (сделать перед PROD-прогоном + новый identifier); (в) **комбо C1–C9 + G0** зафиксированы a-priori в `analytics/feature_lab/FEATURE_SETS.md` («ETH-solo комбо-реестр», там же список «что НЕ брать»); (г) инструкции агентов дополнены: 05 — реестр T22–T25 + раздел «Направление v2» (path/skip/meta/каскад-протокол), 06 — «Обработка признаков» (норм/клип/NaN/периоды-под-горизонт/синк).
- **✅ SCREEN V2 СОЗДАН + ПАКЕТ G ЗАКРЫТ (2026-07-03):** по директиве «naive не отражает post-train IC» создан `target_lab/screen_v2.py` — единый гейт (forward MODEL-IC ×2 периода + shuffle-пол + тавтология-батарея + вердикт), валидирован **4/4 против PROD-правды**; naive/_eth_model_ic как гейт DEPRECATED. Скрин Пакета G: **все 4 таргета (T22 skip / T23 path / T24 short-traj / T25 meta-endpoint) = ✗ NOISE** — direct-direction v2 мёртв, как и v1 (5-е независимое подтверждение: направление ETH не предсказуемо ML ни в какой подаче). Открытые хвосты T25: barrier-исход как метка; каскад-IC по vol-бакетам (низкий приоритет).
- **✅ ВЫПОЛНЕНО 2026-07-03 (Пакеты E, D-хвост, претест C→F):** E: regime_persistence=ЯКОРЬ (глубина тренда 0.449≈model 0.460), volume_regime_shift=предсказуем 0.695/0.654 но тривиален (time-соло 0.548 = календарь объёма; кандидат гейт-фича), cross_pair_alpha=вне screen (нужен BTC-фрейм); D-хвост: abs_return×3=ANCHOR — **Пакеты D и E исчерпаны**. Претест C→F: 🔑 **DA 0.70 Пакета C = свойство барьерной метки; endpoint-DA C1∧EMA = 0.458/0.458 (ниже монетки, стабильно); ФЕЙД в предсказанном сжатии = 0.576/0.564 (переносится) — новая MR-гипотеза.** C1∧EMA×atr_ratio (тайм-экзит) исключён из F.
- **✅ ПАКЕТ F ЭТАП 1 ВЫПОЛНЕН (2026-07-03):** exd — обе головы переносятся (t0 0.51/0.52, t1 0.31/0.38), кандидаты combo отобраны; tsd — ❌ direction в dual не ожил (t0 0.018/0.015 = шум; вынос: atr_ratio@48 сильнейший vol-сигнал 0.67–0.71). Детали в шапке Пакета F.
- **✅ ПАКЕТ F ЭТАП 2 ВЫПОЛНЕН (2026-07-03):** exd-combo 25 фич: IS t0 0.561/t1 0.666, OOS t0 0.502/**t1 0.731** — гейт усилен combo (> всех одиночных), t0 на геом-потолке. Конфиги `eth_D_exdC_{solo,oos26}`, keep-лист в них. Связка готова к money.
- **➡️ СЛЕДУЮЩИЙ ШАГ — ветки-сетапы (исследование Пакетов A–F закрыто по ML-части):** (1) ✅ задание ВЫДАНО в ветку [`ETH_Extrema_Strategy.md`](ETH_Extrema_Strategy.md) §4 (money-каркас exd-combo: свипы t0×t1 reuse-ом обученных моделей, σ_run, гейты приёмки; движок уже умеет dt_max_vol_expand/dt_min_extrema); (2) ветка MR-фейд C1∧EMA в сжатии (новый журнал); (3) ветка Breakout (журнал есть, дополнить заданием); (4) S4 time-сезонность — исследовательский заход. Непроверенные направленческие зоны (carry/funding, daily-TSMOM) — отдельные исследования по переформулировке. (2) **Выделить ветки-сетапы** по протоколу (журналы+задания): S1 Breakout (каркас готов), 🆕 **MR-фейд C1∧EMA в сжатии** (свежая находка, C8-гейт + C6-фичсет), S4 time-сезонность; S3 Extrema-MR — журнал уже есть. (3) Непроверенные направленческие зоны (carry/funding 8h–3d, daily-TSMOM) — отдельные исследовательские заходы по переформулировке.
- ~~**➡️ СТАРЫЙ ШАГ — КАРКАС (план сетапов S1–S6):**~~ (заменён строкой выше; план S1–S6 остаётся справочным для веток): (1) **S2-претест vol-conditional** (локально, дёшево): DA(C1∧EMA) по бакетам предсказанного atr_ratio — решает прямой/инверсный гейт для S1/S2/S5; (2) **S1 Breakout+фильтры** (без ML-входа, каркас проверен) — первый dry-run кандидат; (3) S4-исследование time-сезонности параллельно; (4) S2 money → S5 (extrema×atr_ratio dual) → S3 (Extrema-MR). Гейты каждого сетапа: money-каркас → свип IS-2025 → OOS-2026 → **OOS-2024** → σ_run 3 сида → PF≥1.3 оба периода / DD<5%. ⚠️ Перед PROD-прогонами: **scp fl_-модулей на VPS-2** (14 новых фич) + новый identifier.
- **Пайплайн для каждого barrier-таргета:** (0) tautology-тест (не геометрия ли) → (1) портировать в `_barrier_target` + `_BARRIER` → (2) абляция всех групп (вкл. orderflow) IS 2025 → (3) val-IC + OOS 2026 → (4) отбор фич (corr/VIF+stability, БЕЗ PCA/регуляризации, БЕЗ FI-на-train) → (5) combo → (6) money-каркас если IC несёт.

**🔒 СТАНДАРТЫ (жёсткие, из этой сессии):**
- **Money-каркас:** `use_ppr_gate:true` (PPR-гейт) + структурный стоп (prev_low/high)/TP по RR + тайм-выход + **`block_same_candle_reentry:true`** + свип порога. Судить по OOS PF при IS≈OOS. always-on = только для IC/скрина.
- **Отбор фич:** corr>0.90/VIF>10 дедуп → stability/cross-period; ⛔ PCA, ⛔ регуляризация (пока), ⛔ FI-на-всём-train→тест (оверфит, доказано combo3k).
- **Tautology-тест таргета (ОБЯЗАТЕЛЬНО первым):** сравнить «модель на всех фичах» vs «одна простая фича из цены»; если фича ≥ модели → таргет геометрический, ML не нужен.

**Артефакты последних прогонов (VPS `/root/freqtrade-ai/`):** ppr_native абляция `eth_ppr_na.txt`/`eth_ppr_na_oos.txt`; модели `models/eth_A_ppr_na_{solo,oos26}_*`; свипы `eth_aoban.txt`(always-on+бан)/`eth_pprg.txt`(PPR-гейт). Генератор `gen_eth_ablation.py {standalone|combo} <target> [timerange] [label]`. IC: `scripts/ic_battery_score.py`. Аудит геометрии: `analytics/target_lab/_ppr_geometry_audit.py`.

## §1. Проблематика (подтверждена данными проекта)

- **traj_short §12c:** при отборе пар по PnL-2025 ETH в DROP-15 убыточных — «майоры BTC/ETH/XRP/BNB/LINK в 2025 теряли».
- **traj_short §13:** ETH «+» в 5-парной связке → минус на 36-парном прогоне. Эдж (traj_slope+regime_pers+PPR) — это эдж разворотов АЛЬТОВ, на ETH структурно не переносится. Повторилось в 2025 и 2026.
- **ETH Orderflow Research:** на 1h НАПРАВЛЕНИЕ = шум (IC −0.03…+0.03), ВОЛАТИЛЬНОСТЬ предсказуема (n_trades IC 0.34); направление ETH/BTC сильнее на 4h. Спот-объём (`vol_spot_zscore`) — сильнейший предиктор волатильности.

**Гипотеза:** ETH (майор, эффективнее альтов) требует СВОЕЙ комбинации таргет×фичи×вход. Возможный исход — эдж не в чистом направлении на 1h, а в волатильностном режиме / направлении на 4h / их связке (double target).

## §2. Критерий успеха (жёсткий, выше OOS-достижений проекта)

| Метрика | 2025 (in-sample) | 2026 (OOS) |
|---|---|---|
| Calmar | > 15 | схожий (> 15) |
| Max DD | < 5% | < 5% |
| Прибыль | ≥ 1000 USDT (stake 100 USDT/сделка) | схожая |
| Profit Factor | > 1.5 | > 1.5 |

Возможный честный исход — «робастно, но Calmar 8–12». Сравниваем по числам (полный набор метрик + σ_run), без ярлыков.

## §3. Периоды (данные готовы 2026-06-30)

| Период | Диапазон | Назначение |
|---|---|---|
| **train / in-sample** | 2025-01-01 … 2026-01-01 | отбор, обучение, money-свип |
| **OOS-prior** | 2024-01-01 … 2025-01-01 | прошлый OOS (есть весь 2024) |
| **OOS-forward** | 2026-01-01 … 2026-06-30 | форвардный OOS (решающий) |

## §4. План (воронка)

1. **Target Lab** — MODEL IC скрин ~35 таргетов (1h), primary=знаковые (price_trajectory slope / signed_abs_return / ema_distance / log_return / forward_sharpe…) vs T2=волатильностные (atr_ratio / regime_persistence / atr_hit_21 / bb_width…). Отбор по MODEL IC vs shuffle-пол, НЕ naive-IC.
2. **Маска-скрин** — primary-short-list × масок; выбрать вход по концентрации предсказуемости/деньгам.
3. **Feature Lab** — 25 групп с ETH-источниками (orderflow perp+spot, volume+spot-zscore, derivatives/funding, microstructure, regime, volatility, multi_timeframe shift1). dual+плацебо+skill-gate. Наборы — компактные И широкие.
4. **FreqAI train (VPS-2)** — движок с нуля; батарея «4 сигнатуры» (GATE №1) ПЕРЕД свипом; single → double.
5. **Money-свип 2025 (VPS-2)** — порог/гейт(прямой vs инверсия)/тайм-экзит/RR; полный набор метрик + σ_run (3 сида, медиана).
6. **OOS 2024 + 2026 (VPS-2)** — walk-forward; принять только при схожих метриках на 2026. Lookahead-аудит 3 слоя.

## §5. Грабли (защита заложена)

naive-IC врёт в обе стороны → MODEL IC · деньги≠IC (atr_ratio IC 0.51, прямой гейт убил прибыль) ·
curve-fit по периоду → OOS обязателен · lookahead HTF shift(1) · NaN-маска в обучении запрещена (#24) ·
«другой рынок» как объяснение запрещён — искать инженерное решение.

---

## §6. Реестр таргетов (сводная — трекинг по мере обучения)

**Скрин** = лучшее намеренное на ETH 1h/2025 (naive-IC или MODEL-IC, помечено). **Вердикт** — по скрину.
Колонки `MODEL-IC(обуч)`, `OOS 24/26`, `Bt Calmar/PF` заполняются ФАКТОМ после обучения/бэктеста. `⏳`=не мерян, `✗`=отброшен, `✅`=прошёл, `⚠`=под вопросом.

### Пакет A — НАПРАВЛЕНИЕ соло (forward-return / trajectory / EMA-distance)
| Таргет | Предсказывает | Скрин (ETH 1h) | Вердикт / почему | MODEL-IC | OOS 24/26 | Bt |
|---|---|---|---|---|---|---|
| price_trajectory:slope (=traj_slope [24,36,48]) | наклон траектории (тренд) | val-IC 2025→2026: volatility 0.083→0.075, pred_proxy 0.069→0.142, smart_money/swing частично | ⚠ НАПРАВЛЕНИЕ НЕ переносится (большинство групп OOS-коллапс), КРОМЕ volatility (робастно оба) = vol-компонент | volatility 0.075 OOS-роб | 0.075(26) | ✗ деньги always-on (20 групп <0) |
| price_trajectory:mono | монотонность хода | MODEL −0.04 | ✗ шум | ⏳ | ⏳ | ⏳ |
| price_trajectory:h24 | ход к 24-му бару | MODEL −0.01 | ✗ шум | ⏳ | ⏳ | ⏳ |
| multi_trajectory | мульти-горизонт траектория | MODEL 0.01 | ✗ шум — FL+обуч подтвердил: FL MODEL_LAB ложный, OOS DA 0.50 | 0.06ᵢ | 0.01/0.01 | ⏳ |
| log_return | знак+величина future log-ret | MODEL 0.07 / DA 0.51 | ✗ шум (median завысил, OOS шум) | ⏳ | ⏳ | ⏳ |
| signed_abs_return | знак×\|ret\|÷atr | MODEL 0.74 | ✗ мираж: знак=sign(close−EMA), triv 0.91 | ⏳ | ⏳ | ⏳ |
| forward_sharpe | risk-adj доходность вперёд | MODEL 0.06 / DA 0.51; PROD val-IC 2025: **0.109 strategy_metrics / 0.098 macd / 0.087 pred_proxy** (пол 0.008) | ✗ ITOG: val-IC 2025 ЕСТЬ (переобуч), но OOS 0.04/−0.02 = коллапс + деньги <0. Вердикт по OOS, НЕ по деньгам | 0.13ᵢ | 0.04/−0.02 | ✗ деньги always-on (19/20 <0) |
| forward_sortino | то же, downside-риск | 4h in-samp 0.99→OOS −0.07 | ✗ переобучение малой выборки | ⏳ | ⏳ | ⏳ |
| forward_efficiency | эффективность хода (net/gross) | MODEL −0.01 | ✗ шум | ⏳ | ⏳ | ⏳ |
| ema_distance | (future close−EMA) расстояние | MODEL 0.18 | ✗ персистентность режима (не эдж) | ⏳ | ⏳ | ⏳ |
| ema_distance_atr | то же ÷ATR | naive 0.35 | ⚠ вероятно персистентность (MODEL ⏳) | ⏳ | ⏳ | ⏳ |
| ema_slope_angle | угол наклона EMA | naive 0.64 (autocorr .996) | ✗ сглаж. артефакт (T02) | ⏳ | ⏳ | ⏳ |
| ema_combined_atr_slope | комбо EMA-наклон ÷ATR | naive 0.41 | ⚠ вероятно артефакт (MODEL ⏳) | ⏳ | ⏳ | ⏳ |
| bb_zscore | z-score цены к BB (возврат) | naive −0.02 | ⚠ шум (MODEL ⏳) | ⏳ | ⏳ | ⏳ |

### Пакет B — НАПРАВЛЕНИЕ барьерные (triple-barrier, TP/SL first-hit) — 🎯 АКТИВНЫЙ (2026-07-01)
> Пайплайн: все группы (вкл. orderflow) → val-IC → OOS → отбор (corr/VIF + stability) → combo → OOS. ⛔ НЕ проверяем `trailing_stop_2rr`, `time_to_tp`.
| Таргет | Предсказывает | Скрин (ETH 1h) | Вердикт / почему | MODEL-IC | OOS 24/26 | Bt |
|---|---|---|---|---|---|---|
| **ppr_native_structural** | какой барьер C1 сработает (+1/−1/0) | MODEL 0.39 / inside-C1 DA 0.66 | ✅ ЖИВОЙ (структ. momentum; ⚠ 43%=геометрия пробоя) | 0.39 | 0.40/0.38 | ⏳ |
| ppr_native_adx | ppr-барьер + ADX-фильтр | naive 0.36 | ⚠ родня structural (MODEL ⏳) | ⏳ | ⏳ | ⏳ |
| triple_barrier | ATR-барьеры TP/SL (±2×ATR, first-hit) | naive 0.01 | ❌ ЗАКРЫТ: НЕ геометричен (хорошо), но НЕ переносится OOS (Spearman IS↔OOS **−0.34**, 7/8 топ-групп сменили знак). Держит на обоих только `volatility` 0.045→0.041 (= известная vol-предсказуемость, не новое) | IS 0.06 / OOS шум | 0.041(vol)/flip | ✗ не дошёл |
| dual_barrier | net = max_profit+min_loss (знаковая волатильность) | naive −0.04 | ❌ ЗАКРЫТ: знак OOS не переносится (Spearman −0.24, 6/8 флип); `volatility` инвертируется 0.066→−0.114 (конфаундер: \|net\|=волат.); **orderflow не помог** (−0.016/−0.063) | IS 0.08 / OOS флип | нет робастных | ✗ |
| dual_barrier_atr_norm | dual ÷ATR-норм | naive 0.02 | ❌ ЗАКРЫТ (РЕДУНДАНТ dual_barrier): нормировка÷ATR знак НЕ починила. IS слабый (smart_money 0.10, volatility 0.07, trend 0.05), OOS Spearman **−0.20**, 11/22 групп флип; `volatility` инвертируется 0.071→**−0.165** (тот же конфаундер, сильнее dual_barrier); держат оба лишь `multi_timeframe`/`trend` (шум) | IS 0.07(vol) / OOS флип | нет робастных | ✗ |
| ~~trailing_stop_2rr~~ | исход трейлинг-стопа 2RR | naive 0.00 | ⛔ НЕ ПРОВЕРЯЕМ (директива 2026-07-01) | — | — | — |
| atr_hit_21 | асимм. first-hit TP2×/SL1× (знак ±1) | MODEL 1h 0.01 / 4h 0.13 | ❌ ЗАКРЫТ: знаковый → OOS не переносится (Spearman −0.14, 5/8 флип); НИ ОДНА группа не держит IC>0.03 на обоих; orderflow ~0 | IS 0.07 / OOS флип | нет робастных | ✗ |
| excursion_atr | MAE=просадка÷ATR (БЕЗНАКОВЫЙ, величина) | naive −0.07 | ⚠️✅ ЧАСТИЧНЫЙ ПЕРЕНОС (1-й такой): 5 групп держат IC>0.03 IS≈OOS, `time` 0.118→0.118; безнаковый=vol-мера, НЕ направление (гейт/сайзинг, не вход) | IS 0.12(time) | time 0.118/0.118 | ⏳ |
| ~~time_to_tp~~ | баров до TP | naive 0.16 | ⛔ НЕ ПРОВЕРЯЕМ (директива 2026-07-01; censoring+confound) | — | — | — |
| extrema_smoothed | близость к лок. экстремуму (РАЗВОРОТ, знак ±1) | corr 0.39 (прошлое) | ❌ ГЕОМЕТРИЯ/момент-реактивность: IC 0.5–0.6 (Spearman IS↔OOS 0.95), но roc даёт 0.54≈ML; FI=MACD38%/осц25%/структура16% (детекция отката, не форкаст). Solo money: order12=убыток, order24 MR=PF~1.05/DD14–19%. **Журнал [`ETH_Extrema_Strategy.md`](ETH_Extrema_Strategy.md)** | 0.5–0.6(геом) | ~0.5(геом) | ✗ ML-money |

### Пакет C — ИМПУЛЬС / СТРУКТУРА (overlay-предикторы направления, не ML-таргеты)
> ⚠️ **КРИТИЧЕСКОЕ УТОЧНЕНИЕ (претест 2026-07-03):** DA 0.66–0.71 ниже — против БАРЬЕРНОЙ метки (какой барьер C1 сработает
> первым = свойство ПУТИ/асимметрии TP·2×range vs структурный стоп), НЕ против endpoint-направления. Против sign(close[t+8]−close[t])
> C1∧EMA даёт **DA 0.458 (оба периода 2025/2026 — стабильно НИЖЕ монетки)**. Практически: правило живёт ТОЛЬКО с барьерным
> исполнением (структурный стоп/TP, как S1 breakout), с тайм-экзитом по endpoint — мертво; а его ФЕЙД в предсказанном сжатии —
> отдельная MR-гипотеза (см. претест Пакета F ниже).
| Сигнал | Что даёт | Скрин (DA inside-C1, H=8/12) | Вердикт | Bt |
|---|---|---|---|---|
| **C1_pos** | позиция close в пред. свече | DA 0.66–0.69 | ✅ базовый overlay (простое > ML) | ⏳ |
| range_pos_3/6 | позиция в диапазоне 3/6 баров | DA 0.58–0.63 | ⚠ слабее C1 | ⏳ |
| roc_4/8 | короткий импульс (ret 4/8 бар) | DA 0.55–0.57 | ✗ слабый один; хорош как confirm | ⏳ |
| ema9_21 / close_ema20 | EMA-режим (тренд-контекст) | DA 0.52–0.57 | ✗ слабый один; хорош как confirm | ⏳ |
| **C1 ∧ ema9_21** | C1, подтверждённый EMA-режимом | DA 0.705/0.705, cov 52% | ✅✅ ЛУЧШИЙ overlay (OOS-стабилен) | ⏳ |
| C1 ∧ roc4 | C1, подтверждённый импульсом | DA 0.70/0.68, cov 62% | ✅ хорош | ⏳ |
| C1 ∧ roc4 ∧ ema | тройное подтверждение | DA 0.71/0.705, cov 37% | ✅ точнее, реже | ⏳ |

### Пакет D — ВОЛАТИЛЬНОСТЬ соло (T2-гейт, безнаковые)
| Таргет | Предсказывает | Скрин (ETH 1h) | Вердикт / почему | MODEL-IC | OOS 24/26 | Bt |
|---|---|---|---|---|---|---|
| **atr_ratio** | future ATR ÷ текущий (расшир/сжатие) | MODEL 0.58 | ✅✅ ЖЕЛЕЗО PROD-подтверждён: Spearman IS↔OOS **+0.963**, 22/22 групп держат, 0 флип, OOS≥IS (медиана 0.25→0.29); безнаковый=гейт/сайзинг, деньги через ИНВЕРСИЮ (DT-A); тавтология-аудит ⏳ | IS 0.25 med / OOS 0.29 med | **+0.96** перенос | ⏳ money |
| realized_vol_ratio | realized vol future/current | naive 0.53 | ✅ переносится (Spearman IS↔OOS 0.944, 22/22), НО **РЕДУНДАНТЕН atr_ratio**: corr таргетов 0.84, corr групп-IC 0.88/0.91; чуть слабее (ср.OOS 0.28 vs 0.30, `time` 0.38 vs 0.55) → atr_ratio предпочтительнее | IS 0.25/OOS 0.32 med | +0.94 перенос | ✗ редундант |
| parkinson_natr | Parkinson-волатильность вперёд | naive 0.39 | ✅ переносится (Spearman 0.859, 22/22), **РЕДУНДАНТЕН atr_ratio** (HL-vol): corr таргетов 0.90/0.97, групп-IC 0.97/0.91; держит `time` 0.53 (как atr), но ср.OOS 0.28 < 0.30 → atr_ratio лучше | IS 0.22/OOS 0.28 med | +0.86 перенос | ✗ редундант |
| bb_width_change | изменение ширины BB (сжатие→расшир) | naive 0.56 | ✅ переносится (Spearman 0.911, 22/22), IC выше atr (ср.OOS 0.36), профиль ИНОЙ (momentum/vol, corr групп-IC с atr 0.20), НО ТРИВИАЛЬНО: голая `bb_width` \|IC\| 0.42=медиана ML (mean-rev уровня); `time` слабый 0.20. Иной якорь ≠ новая размерность → atr_ratio ядро | IS 0.40/OOS 0.37 med | +0.91 перенос | ✗ тривиальный |
| abs_return | \|future ret\|÷atr (величина хода) | naive 0.13 | ✗ ANCHOR (screen_v2: 0.177/0.205 ≈ якорь atr_pct 0.185/0.223) — слабый редундант vol-семьи | scr 0.18/0.21 | = якорь | ✗ |
| abs_return_clipped | abs_return с clip выбросов | naive 0.13 | ✗ ANCHOR (0.173/0.225 ≈ якорь) | scr | = якорь | ✗ |
| abs_return_ema_ref | \|ret\| относительно EMA-ref | naive 0.08 | ✗ ANCHOR (0.172/0.211 ≈ якорь) | scr | = якорь | ✗ |

### Пакет E — РЕЖИМ / ПРОЧЕЕ
| Таргет | Предсказывает | Скрин (ETH 1h) | Вердикт / почему | MODEL-IC | OOS 24/26 | Bt |
|---|---|---|---|---|---|---|
| regime_persistence | сохранится ли режим (прилипчивость тренда) | naive 0.05 | ⚠ ANCHOR (screen_v2 07-03: model 0.460/0.440, НО якорь \|ema20−ema50\|/ATR даёт 0.449/0.379 = глубина тренда; time-соло NOISE) — «прилипчивость» = геометрия глубины, ML не добавляет; как T2-гейт возможен, источник тривиален | scr 0.46/0.44 | перенос есть | ✗ якорь |
| sign_flip_rate | частота смены знака (шумность) | naive 0.04 | ✗ IC≈0 (T17 ARCHIVE, не перепроверяем) | — | — | ✗ |
| volume_regime_shift | сдвиг объёмного режима | naive 0.17 | ✅⚠ ПРЕДСКАЗУЕМ и переносится (screen_v2: 0.695/0.654!), но содержание тривиально-структурное: **time-соло 0.548/0.568 = КАЛЕНДАРНАЯ сезонность объёма** (weekend/dow/час) + mean-rev уровня (vol+returns 0.478; якорь vol_now/long −0.42/−0.38). Не торгуем сам (T18 Oracle знаконепост) → кандидат гейт-фича/T2 «объёмный режим» | scr 0.70/0.65 | перенос жел. | ⏳ гейт |
| funding_rate_forecast | future funding rate | naive 0.59 | ✗ артефакт (T19, не перепроверяем). ⚠ НЕ путать: funding как ФИЧА направления (carry, 8h–3d) — непроверенная зона (см. переформулировку) | — | — | ✗ |
| cross_pair_alpha | альфа ETH vs BTC (residual return) | naive −0.01 | ⚠ screen_v2 не применим (нужен BTC-фрейм в compute) — проверка в inter-pair пайплайне; относительное направление = непроверенная зона | nan | nan | ⏳ |

### Пакет F — ДВОЙНЫЕ (T1 × T2, XGBMultiTarget, ОБЩИЙ фичсет) — план обновлён 2026-07-03
> **🔬 ПРЕТЕСТ vol-conditional (2026-07-03, `_eth_vol_conditional_da.py`, honest forward, C8-гейт):** DA(C1∧EMA vs endpoint H=8)
> по терцилям ПРЕДСКАЗАННОЙ atr_ratio: безусловно **0.458/0.458** (2025/2026 — ниже монетки, стабильно!); при предсказанном
> РАСШИРЕНИИ 0.501/0.511 (=монетка); при предсказанном СЖАТИИ **0.424/0.436** → **ФЕЙД правила в сжатии = endpoint-DA 0.576/0.564,
> переносится**. Выводы для связок: (1) C1∧EMA × atr_ratio с тайм-экзитом НЕ работает (прямой гейт лишь спасает до монетки);
> (2) правило годно только с БАРЬЕРНЫМ исполнением (ветка S1 Breakout); (3) 🆕 **MR-фейд C1∧EMA в предсказанном сжатии** —
> новая сетап-гипотеза (согласуется с DT-A инверсией, extrema-MR, «ETH 1h mean-reverting в сжатии») → кандидат в отдельную ветку.
> **ПРОТОКОЛ DUAL-ПРОГОНОВ (директива 2026-07-03): Этап 1 — по-групповая абляция dual-конфигом (22 группы × IS+OOS,
> снимать ОБЕ головы: validation-ic=t0, validation-ic-t1=T2) — видеть вклад и устойчивость каждой группы ОТДЕЛЬНО;
> Этап 2 — только после этого combo из групп, устойчивых на обеих головах (feature_keep ≤ 35–40 после corr/VIF/stability).**
> **📊 ЭТАП 1 ВЫПОЛНЕН (2026-07-03, 88 dual-конфигов, все rc=0, обе головы из TensorBoard):**
>
> **exd = extrema24 × atr_ratio24 — ✅ ОБЕ головы живы и переносятся:** t0 (extrema): медиана 0.507→0.519, Spearman IS↔OOS 0.748,
> топ momentum 0.574/0.593, orderflow 0.529/0.591, returns 0.505/0.582 — t0 НЕ деградировал от dual (уровни = сольная абляция);
> t1 (atr_ratio): медиана 0.307→0.379, Spearman 0.899, топ impulse 0.555/0.589, volatility 0.539/0.575, time 0.489/0.512,
> levels 0.368/0.557. **Группы, устойчивые на ОБЕИХ головах (кандидаты combo):** impulse, volatility, multi_timeframe, levels,
> volume, swing_position, momentum, returns (+time для t1-гейта, t0~0 — не балласт, несёт вторую голову).
> ⚠️ Помнить: t0-IC extrema = геометрия (аудит) — ценность связки в money-каркасе (reversal-seek + гейт СЖАТИЯ, рычаги DT-B), не в IC.
>
> **tsd = traj_slope[24,36,48] × atr_ratio48 — ❌ direction-голова НЕ ожила в dual:** t0 медиана **0.018→0.015 (шум)**, Spearman 0.529;
> топ t0 — снова только volatility 0.073/0.075 (= сольный Пакет A 0.083/0.075, vol-компонент, не знак); остальные группы шум/флип.
> Dual-соседство vol-головы направление НЕ стабилизировало — прямой ответ на директиву «хотя бы один direction-dual»: проверено,
> не работает. t1 при hz=48 — интересный побочный факт: IC ВЫШЕ, чем на hz=12/24 (медиана 0.395→0.472; volatility 0.672/0.709,
> impulse 0.680/0.686, mtf 0.627/0.642, time 0.581/0.602) — более длинное окно волы предсказуемее (агрегация). → tsd ЗАКРЫТ по t0;
> вынос: atr_ratio-гейт на длинном горизонте (48) — самый сильный vol-сигнал проекта, кандидат для гейта медленных сетапов.
>
> Принцип общего фичсета: включать ОБЪЕДИНЕНИЕ сильных групп T1 и T2 (группа, нулевая для обеих голов — балласт);
> редундантные пары (corr таргетов >0.8) не брать — вторая голова впустую. Комбо-наборы — `FEATURE_SETS.md` (C1–C9, G0).
| Связка | Идея | Фичсет | Статус | Bt |
|---|---|---|---|---|
| **meta_c1ema (T25) × atr_ratio** | ML-фильтр качества правила × vol-гейт сжатия | C2 (тренд-контекст) | 🆕 приоритет №1 после скрина T25 | ⏳ |
| **fwd_ret_skipfirst (T22) × excursion_atr** | «чистый ход»: дрейф после шума + низкий предсказанный MAE | C1 + time + volatility | 🆕 план (после скрина T22) | ⏳ |
| ~~C1∧EMA × atr_ratio~~ | direction-overlay × vol-гейт | C8 | ✗ ИСКЛЮЧЁН претестом (endpoint-DA 0.458; гейт спасает до монетки). Правило → только барьерный каркас (ветка Breakout) | — |
| **ФЕЙД C1∧EMA × atr_ratio-сжатие** | MR: ПРОТИВ правила в предсказанном сжатии (DA 0.576/0.564 endpoint, переносится) | C8 (гейт) | ✅ выделен в ветку **[`ETH_MRFade_Strategy.md`](ETH_MRFade_Strategy.md)** (журнал+задание §4 выданы 2026-07-03) | → ветка |
| **extrema × atr_ratio** | реверс-seek × сжатие (+levels, рычаги DT-B) | Этап 2 ✅ ВЫПОЛНЕН: отбор 4×feature_lab (t0/t1×IS/OOS, corr/VIF/MI/perm) → stability: 11 стаб. t0 (levels pdh/pdl, swing-дистанции, volume eom/mfi/obv_z, roc_20, mtf) + 3 стаб. t1 (**vol_percentile_200**, hours_to_friday, dow_sin) + добор = **25 фич**. Combo dual IS/OOS: **t0 0.561→0.502, t1 0.666→0.731 (OOS>IS!)**. t1-гейт combo ЛУЧШЕ всех одиночных групп (0.73 vs impulse 0.59); t0 на уровне одиночных (геом-потолок, ожидаемо). → **готов к money-каркасу: передача в ветку [`ETH_Extrema_Strategy.md`](ETH_Extrema_Strategy.md) (гипотеза C: vol-фильтр)** | ✅ → ветка | ⏳ money |
| ~~traj_slope × atr_ratio~~ | прямое направление × vol-гейт (директива ≥1 direction-dual) | абляция 22 гр ВЫПОЛНЕНА | ❌ ЗАКРЫТ Этапом 1: t0-медиана 0.018→0.015 (шум), только volatility 0.073/0.075 = сольный результат — dual направление НЕ оживил. Побочный вынос: t1 atr_ratio@48 — сильнейший vol-сигнал (0.67–0.71) | ✗ |
| ppr_native × excursion_atr | пробой × предсказанная просадка (фильтр фейкаутов) | C7 + time+vol | 🆕 резерв | ⏳ |
| C1∧EMA × regime_persistence | direction × режим-гейт | — | ⏳ резерв | ⏳ |
| C1∧EMA × bb_width_change | direction × сжатие→расширение | — | ✗ T2 редундантен atr_ratio по роли (Пакет D) | — |

### Пакет G — НАПРАВЛЕНИЕ v2: path / skip / meta (T22–T25) — ❌ ЗАКРЫТ СКРИНОМ (screen_v2, 2026-07-03): все 4 NOISE на честном forward
> Конструкция против 3 дефектов провалившегося direct-direction (см. агент 05 «Направление v2»):
> (а) endpoint→ПУТЬ; (б) горизонты краевые (3–5h или 24+ со skip-окном — стопы выбивает в первые часы);
> (в) знак/величина разделены (мета: знак у правила, ML — безнаковое качество).
> Пайплайн агента 05: naive-скрин → MODEL-IC vs shuffle → tautology ПЕРВЫМ → OOS 2024+2026.
> Гейт: Spearman IS↔OOS ≥ 0 И нет инверсии vol-группы. Все мертвы ⇒ direct-direction закрыт окончательно.
| T-код | Таргет | Формула (суть) | Горизонт | Скрин | Вердикт |
|---|---|---|---|---|---|
| T22 | `fwd_ret_skipfirst` | (close[t+H]−close[t+skip])/ATR — дрейф ПОСЛЕ шумового окна | H=24, skip=4 | screen_v2: IC25 0.032 / IC26 0.013 < пол 0.066 | ✗ NOISE |
| T23 | `path_asymmetry` | (MFE−MAE)/ATR — направление как асимметрия пути | H=5 | screen_v2: 0.035 / 0.020 ≈ пол 0.030 | ✗ NOISE |
| T24 | `traj_slope_short` | наклон траектории по коротким точкам [1,2,3,5] | 1–5 | screen_v2: 0.015 / −0.023 | ✗ NOISE |
| T25 | `meta_rule_outcome` | исход правила C1∧EMA ÷ATR, **mask: c1_ema_any** | H=8 | screen_v2: 0.013 / 0.008 (на сигнальных барах) | ✗ NOISE (endpoint); ⚠️ открыто: barrier-исход как метка + каскад по vol-бакетам |
| — | каскад-протокол | IC/DA любого T22–T24 доп. считать ПО БАКЕТАМ предсказанной волы (atr_ratio Stage-1) IS и OOS | — | ⏳ | ⏳ |

### Резерв (непроверенные идеи новых direction-таргетов)
mean-reversion fade экстремумов · orderflow-direction (perp/spot CVD) · range-breakout (Donchian/ORB) · BTC lead-lag/beta-residual.

---

## §6.1 📊 МАТРИЦА ГРУППА × ТАРГЕТ (val-IC IS-2025 / OOS-2026) — для кросс-таргетного анализа и переноса на др. пары

> Назначение: видеть, какие ГРУППЫ признаков работают на каких ТАРГЕТАХ → упрощает выбор групп для новых
> таргетов и переноса на другие монеты. Значения — median LAST val-IC (TensorBoard `validation-ic`, гейт always-on ML,
> shuffle-пол ≈0.008). IS = train(2024)→test окнами 2025; OOS = train(2025)→test окнами 2026 (forward-only, 13 окон).
> ⚠️ Высокий IS ≠ эдж (см. combo3k-оверфит, ppr_native-геометрия). Доверие — по IS≈OOS (малый gap).

**Таргет `forward_sharpe` (Пакет A, направление) — OOS per-group НЕ прогонялся (агрегат val-IC 0.13→OOS 0.04/−0.02):**
| группа | IS | группа | IS | группа | IS |
|---|---|---|---|---|---|
| strategy_metrics | 0.109 | volume | 0.072 | levels | 0.028 |
| macd_extended | 0.098 | volatility | 0.072 | time | 0.028 |
| prediction_proxy | 0.087 | microstructure | 0.071 | speed | 0.021 |
| regime | 0.087 | trend | 0.065 | impulse | 0.017 |
| returns | 0.080 | swing_position | 0.041 | ichimoku | 0.004 |
| smart_money | 0.079 | sequence_patterns | 0.033 | divergence | −0.019 |
| multi_timeframe | 0.076 | momentum | 0.076 | | |

**Таргет `traj_slope` [24,36,48] (Пакет A, направление) — IS / OOS:**
| группа | IS | OOS | группа | IS | OOS |
|---|---|---|---|---|---|
| volatility | 0.083 | **0.075** | trend | 0.032 | −0.018 |
| swing_position | 0.075 | 0.047 | ichimoku | 0.024 | 0.076 |
| prediction_proxy | 0.069 | **0.142** | sequence_patterns | 0.017 | 0.021 |
| smart_money | 0.066 | 0.051 | regime | 0.015 | −0.059 |
| levels | 0.061 | 0.022 | divergence | 0.015 | −0.040 |
| returns | 0.060 | 0.008 | momentum | 0.012 | 0.018 |
| macd_extended | 0.056 | 0.013 | impulse | 0.007 | 0.040 |
| volume | 0.053 | 0.014 | time | −0.021 | −0.019 |
| microstructure | 0.047 | −0.020 | speed | −0.022 | −0.000 |
| multi_timeframe | 0.044 | −0.003 | strategy_metrics | −0.032 | −0.003 |
> traj_slope вывод: OOS-робастна ТОЛЬКО `volatility` (0.083→0.075); prediction_proxy OOS↑ = персистентность+шум (не эдж); остальное коллапс.

**Таргет `ppr_native_structural` (Пакет B, барьерный first-hit N=24) — IS / OOS ⚠️ ~43% лейбла = геометрия пробоя:**
| группа | IS | OOS | Δgap | группа | IS | OOS |
|---|---|---|---|---|---|---|
| **impulse** | 0.429 | **0.423** | 0.006 | swing_position | 0.243 | 0.194 |
| sequence_patterns | 0.418 | 0.376 | 0.042 | ichimoku | 0.199 | 0.155 |
| macd_extended | 0.400 | 0.339 | 0.061 | levels | 0.178 | 0.152 |
| microstructure | 0.400 | 0.383 | 0.017 | volatility | 0.149 | 0.101 |
| momentum | 0.363 | 0.343 | 0.020 | volume | 0.143 | 0.080 |
| returns | 0.362 | 0.349 | 0.013 | strategy_metrics | 0.096 | 0.067 |
| **orderflow** | 0.321 | **0.322** | −0.001 | multi_timeframe | 0.010 | 0.038 |
| trend | 0.300 | 0.258 | 0.042 | time | 0.034 | 0.034 |
| smart_money | 0.292 | 0.228 | 0.064 | regime | 0.021 | −0.038 |
| orderflow_intrabar | 0.256 | 0.227 | 0.029 | prediction_proxy | 0.018 | −0.027 |
| | | | | speed / divergence | ~0 | ~0 |
> **🔒 ИТОГОВЫЙ ВЕРДИКТ ppr_native_structural (аудит завершён 2026-07-01):**
> **IC переносится на OOS почти без потерь** (impulse 0.429→0.423, orderflow 0.321→0.322, micro 0.400→0.383) — но это НЕ форкаст-эдж, а **ГЕОМЕТРИЯ**: одна структурная фича «позиция close в предыдущей свече C1» даёт IC **0.475 — ВЫШЕ любой ML-группы (≤0.42)** и идентична IN/OOS. 42.6% свечей — пробойные (close уже за границей C1), 15% лейбла решается баром i+1 механически. Placebo (shuffle) IC≈0 → таргет и IC считаются КОРРЕКТНО, это не баг, а свойство таргета: ответ «какой барьер первым» ~заложен в текущей структуре, не требует прогноза. **Lookahead ОТСУТСТВУЕТ** (корректный labeling).
>
> **ЧТО ПРОБОВАЛИ (соло-таргет, детально):**
> 1. **Абляция 22 групп фич** (IS+OOS, включая orderflow/intrabar) — ни одна группа НЕ бьёт тривиальную структурную фичу 0.475; **отдельные группы эджа сверх геометрии НЕ создают**.
> 2. **Свип порога входа** (always-on, min_sharpe 0.05→0.45) — **пороги неэффективны**: PF не растёт (IS монотонно падает 1.42→1.01), «уверенность» модели не выделяет лучшие сделки.
> 3. **Запрет перевхода на свече выхода** — always-on OOS PF 1.27→**0.90** (прибыль была из мгновенных перевходов «всегда в рынке»).
> 4. **PPR-гейт + структурный стоп/TP + тайм-выход + свип** — каркас чистый (OOS PF 1.20, DD 2–3%), но **IS плоский (PF~1.0)**, OOS-плюс не подтверждён IS = удача периода, **не робастный эдж. PF>1.5 не достигнут.**
>
> **ПРЯМОЙ ВЫВОД: solo-таргет ppr_native_structural как источник ML-денег НЕ работает** — геометрический таргет (IC=тавтология из цены), пороги не помогают, группы фич эджа не дают, IS/OOS money несогласованы.
>
> **✨ НО ЕСТЬ СЕТАП ДЛЯ НОВОЙ СТРАТЕГИИ (с ML или без):** сама геометрия = **реальный (хоть и слабый) паттерн продолжения пробоя** на ETH. Вход: `close > high пред. свечи` → лонг, `close < low пред. свечи` → шорт; стоп структурный (prev_low/high), TP по RR, тайм-выход, запрет перевхода. Голое правило ≈ то, что делал ML (он выучил геометрию) → PF ~1.1–1.2. **Рост PF даёт НЕ вход, а ФИЛЬТРЫ** (vol-режим atr_ratio, тренд EMA50/200, сила пробоя ×ATR, orderflow-подтверждение). **Гипотеза: добавление 2-го таргета (vol/режим) или фильтров может довести до PF>1.5.** → Развитие идеи в отдельном журнале: **[`ETH_Breakout_Strategy.md`](ETH_Breakout_Strategy.md)** (артефакт-ссылка).

**Таргет `triple_barrier` (Пакет B, симметричные ±2×ATR first-hit N=24) — IS / OOS — ❌ НЕ переносится:**
| группа | IS | OOS | группа | IS | OOS |
|---|---|---|---|---|---|
| sequence_patterns | 0.061 | **−0.011** | levels | 0.030 | 0.007 |
| microstructure | 0.060 | **−0.021** | returns | 0.027 | **−0.057** |
| swing_position | 0.058 | **−0.051** | smart_money | 0.026 | −0.001 |
| volume | 0.051 | **−0.025** | macd_extended | 0.024 | −0.000 |
| **volatility** | 0.045 | **0.041** | trend | 0.011 | 0.061 |
| regime | 0.042 | **−0.055** | multi_timeframe | 0.007 | 0.051 |
| time | 0.041 | −0.011 | divergence | 0.005 | 0.044 |
| ichimoku | 0.040 | **−0.040** | speed | 0.003 | 0.001 |
| strategy_metrics | 0.031 | 0.037 | momentum | −0.009 | 0.023 |
| impulse | 0.030 | 0.020 | prediction_proxy | −0.015 | **−0.085** |
> **🔒 ВЕРДИКТ triple_barrier (завершён 2026-07-02):** tautology-тест ✅ ПРОЙДЕН (симметричные ATR-барьеры,
> close НИКОГДА не за барьером на входе=0%, naive-фича dist_ema/ATR IC 0.035/0.059 ≈ shuffle-пол, механика i+1 лишь 5–6%)
> — таргет **НЕ геометричен**, в отличие от ppr_native. НО **IS→OOS перенос отрицательный: Spearman −0.34, Pearson −0.23,
> 7 из 8 топ-по-IS групп СМЕНИЛИ ЗНАК на OOS** (sequence 0.061→−0.011, micro 0.060→−0.021, swing 0.058→−0.051, regime 0.042→−0.055).
> IS-потолок 0.06 = in-sample оверфит (ᵢ). Держат IC>0.03 на ОБОИХ лишь `volatility` (0.045→0.041) и `strategy_metrics`
> (0.031→0.037, маргинально). **Прямой вывод:** triple_barrier — направленный barrier-таргет, страдает тем же, что Пакет A:
> направление ETH in-sample-фиттится, но период-специфично, не переносится. Единственный устойчивый сигнал (`volatility`)
> = уже известная vol-предсказуемость ETH (не новое, и это vol-группа на direction-таргете = артефакт трендового 2026).
> → **triple_barrier как источник эджа ЗАКРЫТ; НЕ строить на нём.** Следующий barrier: `dual_barrier`. Money-каркас НЕ гонялся (IC-гейт не пройден).

**Таргет `dual_barrier` (Пакет B, net=max_profit+min_loss, знаковая волат., clip±0.15, N=24) — IS / OOS — ❌ НЕ переносится:**
| группа | IS | OOS | группа | IS | OOS |
|---|---|---|---|---|---|
| strategy_metrics | 0.079 | **−0.018** | trend | 0.020 | 0.039 |
| microstructure | 0.070 | **−0.070** | ichimoku | 0.020 | 0.007 |
| **volatility** | 0.066 | **−0.114** | time | 0.006 | 0.047 |
| smart_money | 0.053 | 0.006 | speed | −0.003 | 0.019 |
| multi_timeframe | 0.050 | 0.044 | momentum | −0.008 | −0.035 |
| regime | 0.047 | **−0.089** | sequence_patterns | −0.009 | −0.066 |
| prediction_proxy | 0.039 | **−0.052** | **orderflow** | **−0.016** | **−0.063** |
| returns | 0.039 | **−0.079** | **orderflow_intrabar** | −0.006 | −0.009 |
| volume | 0.030 | **−0.079** | levels | −0.024 | 0.039 |
| macd_extended | 0.020 | −0.024 | divergence | −0.027 | 0.008 |
| swing_position | 0.013 | **−0.085** | impulse | −0.039 | −0.067 |
> **🔒 ВЕРДИКТ dual_barrier (завершён 2026-07-02, IS+OOS параллельно P=3, 11 мин):** tautology-разбор — знак (net>0/<0)
> сбаланс 50/50 и тривиально НЕ предсказуем (naive vol→net −0.02/−0.09), НО **\|net\| = волатильность** (vol→\|net\| +0.18/+0.22).
> **OOS-перенос отрицательный: Spearman −0.24, Pearson −0.23, 6/8 топ-групп сменили знак.** Держит IC>0.03 на ОБОИХ
> только `multi_timeframe` (0.050→0.044) — но она кросс-таргетно НЕ стабильна (на triple_barrier была ~0 IS) = шум.
> **`volatility` ИНВЕРТИРУЕТСЯ 0.066→−0.114** — прямое подтверждение конфаундера: модель ловит vol-ВЕЛИЧИНУ in-sample,
> но связь величины со ЗНАКОМ на OOS переворачивается → net-IC отрицательный. **`orderflow` НЕ дал эджа** (−0.016/−0.063;
> intrabar ~0) — на dual_barrier ордерфлоу не работает (в отличие от 0.32 на геометричном ppr_native, где это была геометрия).
> **Прямой вывод: dual_barrier мёртв** — знаковый barrier-таргет, направление ETH не переносится (третий подряд после
> triple_barrier и Пакета A). → `dual_barrier_atr_norm` = тот же net÷ATR (нормировка НЕ чинит проблему знака) — КАНДИДАТ НА ПРОПУСК.

**Таргет `dual_barrier_atr_norm` (Пакет B, net÷ATR — dual_barrier без clip, ÷ATR-норм., знак, N=24) — IS / OOS — ❌ РЕДУНДАНТ, НЕ переносится:**
| группа | IS | OOS | группа | IS | OOS |
|---|---|---|---|---|---|
| **smart_money** | 0.104 | **−0.019** | prediction_proxy | 0.029 | **−0.023** |
| **volatility** | 0.071 | **−0.165** | swing_position | 0.022 | **−0.067** |
| trend | 0.051 | 0.035 | orderflow_intrabar | 0.009 | **−0.026** |
| strategy_metrics | 0.038 | **−0.143** | speed | 0.004 | 0.019 |
| returns | 0.038 | **−0.099** | divergence | 0.001 | 0.012 |
| volume | 0.033 | **−0.096** | time | 0.001 | 0.007 |
| multi_timeframe | 0.033 | 0.047 | momentum | −0.008 | **−0.066** |
| macd_extended | 0.032 | **−0.063** | sequence_patterns | −0.010 | −0.022 |
| regime | 0.032 | **−0.116** | ichimoku | −0.007 | −0.031 |
| microstructure | 0.031 | **−0.077** | impulse | −0.047 | **−0.118** |
| orderflow | −0.057 | −0.061 | levels | −0.046 | 0.041 |
> **🔒 ВЕРДИКТ dual_barrier_atr_norm (завершён 2026-07-02, IS+OOS P=3, 44 конфига, все rc=0):** ПОСЛЕДНИЙ barrier Пакета B.
> ÷ATR-нормировка (вместо clip±0.15) — та же информация: **знак не починился.** IS слабее clip-версии (топ smart_money 0.104,
> `volatility` 0.071, trend 0.051 — против strategy_metrics 0.079 у dual_barrier), но структура OOS ИДЕНТИЧНА:
> **Spearman IS↔OOS −0.20, Pearson −0.18; 11 из 22 IS-положительных групп флипают в минус на OOS.** Держат IC>0.008 на ОБОИХ
> только `multi_timeframe` (0.033→0.047) и `trend` (0.051→0.035) — те же слабые/кросс-таргетно-нестабильные шумовые группы, что у dual_barrier.
> **`volatility` инвертируется 0.071→−0.165 — конфаундер ЕЩЁ СИЛЬНЕЕ, чем dual_barrier (0.066→−0.114):** ÷ATR не убрал связь
> «модель ловит vol-величину in-sample → знак на OOS переворачивается». `smart_money` (top-IS 0.104) коллапсирует до −0.019; `orderflow`
> бесполезен (−0.057/−0.061). **Прямой вывод: dual_barrier_atr_norm мёртв и РЕДУНДАНТЕН dual_barrier** — как и предсказано в §6.1
> (КАНДИДАТ НА ПРОПУСК подтверждён фактом). Это **4-й знаковый barrier подряд** (triple/dual/atr_hit_21/dbanrm) → **Пакет B barrier ЗАКРЫТ.**

**Таргет `atr_hit_21` (Пакет B, асимм. first-hit TP=2×ATR/SL=1×ATR, знак ±1, N=24) — IS / OOS — ❌ НЕ переносится:**
| группа | IS | OOS | группа | IS | OOS |
|---|---|---|---|---|---|
| time | 0.068 | 0.017 | volume | 0.033 | **−0.013** |
| multi_timeframe | 0.063 | 0.009 | momentum | 0.030 | 0.023 |
| regime | 0.060 | **−0.071** | strategy_metrics | 0.026 | **−0.032** |
| microstructure | 0.055 | **−0.064** | levels | 0.022 | **−0.042** |
| trend | 0.054 | 0.005 | ichimoku | 0.020 | 0.021 |
| sequence_patterns | 0.053 | **−0.044** | orderflow_intrabar | 0.017 | 0.018 |
| swing_position | 0.053 | **−0.082** | prediction_proxy | 0.000 | **−0.105** |
| returns | 0.049 | **−0.030** | divergence | −0.006 | −0.003 |
| macd_extended | 0.040 | 0.025 | speed | −0.018 | 0.011 |
| volatility | 0.039 | 0.004 | orderflow | −0.023 | 0.006 |
| smart_money | 0.038 | **−0.022** | impulse | 0.014 | **−0.025** |
> **🔒 ВЕРДИКТ atr_hit_21 (2026-07-02):** знаковый асимметричный first-hit → **OOS не переносится: Spearman −0.14, 5/8 топ-групп флип,
> НИ ОДНА группа не держит IC>0.03 на обоих** (даже `volatility` 0.039→0.004 схлопывается — слабее triple_barrier, где держала).
> `orderflow` ~0 (−0.023/0.006). **4-й знаковый direction-таргет подряд, что не переносится** (после traj_slope/triple_barrier/dual_barrier).
> Асимметрия TP>SL не изменила класс. → мёртв, для реестра.

**Таргет `excursion_atr` (Пакет B, MAE=max adverse excursion÷ATR, БЕЗНАКОВЫЙ, N=24) — IS / OOS — ⚠️✅ ЧАСТИЧНЫЙ ПЕРЕНОС:**
| группа | IS | OOS | группа | IS | OOS |
|---|---|---|---|---|---|
| **time** | 0.118 | **0.118** | swing_position | 0.048 | −0.028 |
| **volatility** | 0.104 | **−0.048** | volume | 0.034 | **0.068** |
| strategy_metrics | 0.082 | 0.009 | returns | 0.017 | −0.114 |
| trend | 0.070 | **0.037** | microstructure | 0.012 | −0.025 |
| multi_timeframe | 0.066 | −0.022 | ichimoku | 0.012 | 0.054 |
| smart_money | 0.064 | **0.068** | sequence_patterns | 0.006 | 0.014 |
| impulse | 0.048 | **0.059** | speed | 0.002 | 0.013 |
| macd_extended | −0.003 | 0.076 | prediction_proxy | −0.034 | 0.042 |
| orderflow | −0.041 | 0.118 | levels | −0.008 | 0.064 |
| divergence | −0.008 | −0.005 | orderflow_intrabar | −0.003 | −0.015 |
> **🔒 ВЕРДИКТ excursion_atr (2026-07-02):** **ПЕРВЫЙ таргет из всех с реальным multi-group переносом на OOS.** Spearman(IS,OOS)
> −0.06 (≈0, НЕ резко минус как у direction −0.14…−0.34), топ-флип 3/8. **5 групп держат IC>0.03 на ОБОИХ:** `time` 0.118→0.118
> (почти идеально), smart_money 0.064→0.068, volume 0.034→0.068, impulse 0.048→0.059, trend 0.070→0.036. **Таргет БЕЗНАКОВЫЙ** —
> предсказывается ВЕЛИЧИНА хода (просадка÷ATR), не направление ⇒ данные показывают: на ETH переносится ВЕЛИЧИНА, а не знак (наблюдение,
> не предпосылка). **Оговорки:** (1) `volatility`-группа флипает 0.104→−0.048 (перенос «грязный», Spearman всё ещё ~0). (2) `orderflow`
> IS −0.041→OOS 0.118 — скачок, но IS-негатив ⇒ на IS-гейте отброшена = ОПИРАТЬСЯ НЕЛЬЗЯ (случайный OOS). (3) `time` 0.118 = вероятно
> intraday-сезонность волатильности (стабильна) — но проверить не-time-конфаундер. **Торговое применение:** excursion_atr = риск/vol-мера,
> НЕ вход; годна как гейт/сайзинг при отдельном источнике направления. НЕ money-каркас (нет знака). → для реестра ⏳, кандидат в T2-гейт.

**Таргет `extrema_smoothed` (Пакет B, РАЗВОРОТ, знак ±1, gaussian-сглаж.) — IS / OOS, order=12 | order=24 — ❌ ГЕОМЕТРИЯ:**
| группа | IS₁₂ | OOS₁₂ | IS₂₄ | OOS₂₄ | группа | IS₁₂ | OOS₁₂ | IS₂₄ | OOS₂₄ |
|---|---|---|---|---|---|---|---|---|---|
| momentum | 0.60 | 0.56 | 0.57 | 0.58 | levels | 0.47 | 0.50 | 0.54 | 0.53 |
| impulse | 0.59 | 0.55 | 0.46 | 0.43 | ichimoku | 0.46 | 0.46 | 0.56 | 0.50 |
| returns | 0.58 | 0.53 | 0.49 | 0.58 | smart_money | 0.54 | 0.50 | 0.55 | 0.54 |
| trend | 0.57 | 0.54 | 0.52 | 0.56 | orderflow | 0.40 | 0.43 | 0.53 | 0.59 |
| prediction_proxy | 0.56 | 0.51 | 0.50 | 0.57 | multi_timeframe | 0.37 | 0.36 | 0.40 | 0.47 |
| regime | 0.43 | 0.43 | 0.55 | 0.49 | **time** | **0.03** | **0.12** | **0.02** | **0.03** |
| volatility | 0.52 | 0.48 | 0.47 | 0.42 | **speed** | **0.04** | **−0.01** | **0.01** | **−0.05** |
| volume | 0.54 | 0.51 | 0.51 | 0.51 | **divergence** | **0.02** | **0.00** | **0.00** | **0.02** |
| microstructure | 0.52 | 0.51 | 0.50 | 0.53 | **orderflow_intrabar** | **0.02** | **0.05** | **0.01** | **0.00** |
| macd_extended | 0.49 | 0.48 | 0.54 | 0.56 | swing_position | 0.53 | 0.50 | 0.54 | 0.54 |
| strategy_metrics | 0.45 | 0.45 | 0.50 | 0.49 | sequence_patterns | 0.49 | 0.48 | 0.37 | 0.43 |
> **🔒 ВЕРДИКТ extrema_smoothed (2026-07-02) — ГЕОМЕТРИЯ, не эдж (близнец ppr_native):** IC 0.5–0.6 переносится IS≈OOS
> (Spearman групп IS↔OOS **0.954**, 18/22 держат IC>0.3) — но это НЕ форкаст. **Аудит `_named_target`-паритетный (локально):
> одна past-only фича `roc_order` (прошлый ретёрн за order баров) даёт IC 0.54, `ref` past-only 0.43–0.49 — ≈ как ЛЮБАЯ ML-группа.**
> Механизм: сглаженная метка экстремума почти детерминирована недавним движением (у дна цена только что падала → roc<0 → «метка дна»);
> IC ловит обнаружение ОТКАТА, не прогноз РАЗВОРОТА. Прямое подтверждение — группы, НЕ кодирующие цену (`time` 0.03, `speed` 0.04,
> `divergence` 0.02, `orderflow_intrabar` 0.02) дают ~0, а все ценовые (momentum/returns/trend/impulse/levels/…) ~0.5. Placebo shuffle ~0
> (метка корректна, не баг). **order 12 vs 24 — идентичная геометрия** (вывод от горизонта не зависит). Реальный разворот (будущая половина окна)
> near-random — WR~32% (ExtremaFreqAI, задокументировано). **ML-money как solo НЕ работает** (геометрия=тавтология из цены, как ppr_native).
> Известная ценность extrema — НЕ solo-IC, а DD-инструмент через reversal-seek+PPR+levels в DT-B (Calmar/DD, не деньги; OOS не валидирован).
> **FI чистой модели (27 окон):** MACD 19.5%+ROC 10.6% (~38% момент), осцилляторы RSI/Stoch/MFI ~25%, структурные dist ~16% — модель детектирует
> РАСТЯНУТЫЙ ОТКАТ (момент-реактивность), НЕ буквальный «минимум цены» и НЕ форкаст разворота. **Деньги solo:** order12+стоп=убыток (PF<1);
> order24+без стопа+EMA-выход=MR-профиль маргинально+ (PF~1.05, WR 71–84%, DD 14–19%, жирный хвост). **→ Отдельный журнал развития:
> [`ETH_Extrema_Strategy.md`](ETH_Extrema_Strategy.md)** (вердикт, артефакты, гипотеза confirmation/levels+PPR/vol/MR-reframe).

**Таргет `atr_ratio` (Пакет D, ВОЛАТИЛЬНОСТЬ, безнаковый: future_vol÷current_vol−1, hz=12) — IS / OOS — ✅✅ ЖЕЛЕЗНЫЙ ПЕРЕНОС:**
| группа | IS | OOS | группа | IS | OOS |
|---|---|---|---|---|---|
| **time** | 0.560 | 0.553 | swing_position | 0.293 | 0.340 |
| **impulse** | 0.474 | 0.535 | returns | 0.277 | 0.341 |
| **volatility** | 0.405 | 0.450 | regime | 0.269 | 0.292 |
| levels | 0.341 | 0.464 | microstructure | 0.241 | 0.289 |
| volume | 0.338 | 0.375 | orderflow | 0.216 | 0.266 |
| multi_timeframe | 0.300 | 0.434 | smart_money | 0.209 | 0.276 |
| sequence_patterns | 0.303 | 0.302 | strategy_metrics | 0.208 | 0.291 |
| momentum | 0.261 | 0.285 | trend | 0.189 | 0.203 |
| divergence | 0.155 | 0.118 | speed | 0.178 | 0.229 |
| macd_extended | 0.150 | 0.221 | prediction_proxy | 0.079 | 0.149 |
| ichimoku | 0.137 | 0.142 | orderflow_intrabar | 0.056 | 0.057 |
> **🔒 ВЕРДИКТ atr_ratio (завершён 2026-07-02, IS+OOS P=3, 44 конфига, все rc=0) — ЗЕРКАЛЬНАЯ ПРОТИВОПОЛОЖНОСТЬ НАПРАВЛЕНИЮ:**
> **Spearman IS↔OOS +0.963 (p<0.0001), Pearson +0.951; 22/22 групп >floor на ОБОИХ; 0 смен знака; 19/22 OOS≥IS (OOS СИЛЬНЕЕ);
> медиана IS 0.25 → OOS 0.29.** Это фактическое PROD walk-forward подтверждение (не screening 0.56/0.65): **волатильность ETH
> предсказуема и робастно переносится на OOS.** `volatility`-группа 0.405→0.450 (на direction-таргетах ИНВЕРТИРОВАЛАСЬ 0.07→−0.16 —
> здесь держит и растёт). Топ: `time` 0.56/0.55 (интрадей-сезонность волатильности — стабильна), `impulse` 0.47/0.53, `levels` 0.34/0.46,
> `multi_timeframe` 0.30/0.43. **Объективные оговорки (не переоценивать):** (1) высокий IC частью — тривиальная АВТОКОРРЕЛЯЦИЯ волатильности
> (vol-кластеризация — реальное, но известное статистическое свойство; это НЕ lookahead-баг, метка честная); полезно ⇒ надо проверить,
> сколько даёт голая past-фича `current_vol` vs ML (тавтология-аудит, как у extrema). (2) Таргет **БЕЗНАКОВЫЙ** — предсказывается ВЕЛИЧИНА/режим,
> **НЕ направление** ⇒ это гейт/сайзинг, для денег нужен отдельный источник знака. (3) Урок DT-A: прямой гейт расширения деньги УБИВАЕТ —
> платит ИНВЕРСИЯ (гейт СЖАТИЯ). **Прямой вывод: atr_ratio = ЖЕЛЕЗНОЕ vol-ядро (OOS-подтверждено в PROD), но само по себе не торгует —**
> кандидат-ядро vol-primary связки (Пакет F: направление-overlay × atr_ratio-гейт). → реестр ✅✅, деньги/тавтология — следующий шаг.
>
> **🔬 ТАВТОЛОГИЯ-АУДИТ (локально, 2026-07-02) — перенос РЕАЛЕН, но содержание в основном ТРИВИАЛЬНО:** одна past-only фича
> `vol_percentile_200` даёт \|IC\| **0.51(IS)/0.44(OOS)**, `current_vol` \|0.46/0.41\|, `atr14/close` \|0.37/0.32\| — то есть **выше медианы
> ML-групп (0.25/0.29) и ≈ ML-группе `volatility` (0.41/0.45)**. ⇒ БОЛЬШАЯ часть IC = тривиальная mean-reversion уровня волатильности
> (высокая вола сейчас → просядет к среднему), НЕ выученный режим. Знак naive-фич отрицательный (mean-rev), ML учит эту же связь.
> **Единственное, что ЗАМЕТНО превышает тривиальный пол — `time` 0.56/0.55 (интрадей-сезонность волы, НЕ автокорреляция уровня) и
> `impulse` 0.47/0.53.** Практический вывод: перенос на OOS настоящий (в отличие от направления — это НЕ отменяется), НО скрытой альфы нет —
> простой `vol_percentile` ловит ~90% предсказуемости, тяжёлый ML почти не добавляет. Для ГЕЙТА/сайзинга (единственная роль безнакового
> таргета) достаточно дешёвой vol-фичи + `time` как честный сверх-тривиальный вклад. (Тот же паттерн, что extrema: single feature ≈ ML.)

**🚦 SCREEN V2 — сверка с PROD на atr_ratio (2026-07-03, применимость скрина) + КОМБО-скрин:**

*Per-group сверка (screen_v2 = один forward-фит train2024→25 / train24+25→26H1; PROD = FreqAI walk-forward 120d/14d):*
| группа | scr IC25 | PROD IS | scr IC26 | PROD OOS | | группа | scr IC25 | PROD IS | scr IC26 | PROD OOS |
|---|---|---|---|---|---|---|---|---|---|---|
| **time** | 0.551 | 0.560 | 0.606 | 0.553 | | momentum | 0.342 | 0.261 | 0.395 | 0.285 |
| **volatility** | 0.483 | 0.405 | 0.544 | 0.450 | | returns | 0.320 | 0.277 | 0.389 | 0.341 |
| **impulse** | 0.482 | 0.474 | 0.521 | 0.535 | | multi_timeframe | 0.318 | 0.300 | 0.365 | 0.434 |
| levels | 0.410 | 0.341 | 0.439 | 0.464 | | microstructure | 0.236 | 0.241 | 0.275 | 0.289 |
> **Согласие: Spearman ранжирования 0.881 (IS) / 0.762 (OOS), Pearson 0.944/0.826.** Топ (`time`) и дно (`microstructure`) совпадают точно.
> **Применимость screen_v2:** (а) дешёвый прокси PROD-абляции — минуты локально vs ~11 мин×VPS на таргет; годен для ОТБОРА таргетов и
> ранжирования групп ДО VPS; (б) систематическое смещение +0.03–0.05 вверх (длинный трейн без 14d-retrain) — сравнивать РАНЖИРОВАНИЕ/вердикт,
> не абсолюты; переоценивает vol-автокорр группы (volatility +0.09, momentum +0.11), недооценивает HTF (mtf −0.07, ему помогает частый retrain);
> (в) НЕ заменяет PROD: CANDIDATE подтверждать walk-forward-абляцией; деньги — только money-каркасом; (г) ANCHOR на ЗНАКОВОМ таргете
> с величинным якорем (atr_pct/vol_pct) ≠ торговый сигнал (класс dbanrm). Полная валидация: 12 таргетов, 11/12 вердиктов + 1 нюанс.

*КОМБО-скрин (FEATURE_SETS C1–C9/G0, синтаксис `target@g1+g2`; C3/C9 с orderflow — вне скрина, требуют feather):*
| комбо @ таргет | nф | IC25 | IC26 | якорь | вывод |
|---|---|---|---|---|---|
| G0 vol-гейт @ atr_ratio | 127 | 0.635 | 0.667 | 0.52/0.48 | ✅ = потолок полного набора (0.623/0.672) |
| **C8 squeeze (vol+time) @ atr_ratio** | **42** | **0.630** | **0.660** | 0.52/0.48 | ✅✅ **МИНИМАЛЬНЫЙ ГЕЙТ: потолок при 3× меньше фич** |
| C2 тренд-контекст @ atr_ratio | 106 | 0.632 | 0.659 | 0.52/0.48 | ✅ = потолок (тренд-ядро ничего не добавило к vol+time) |
| C4 levels @ extrema | 98 | 0.563 | 0.560 | 0.565/0.56 | ⚠ ровно НА якоре (геом-потолок) |
| C5 mr-osc @ extrema | 91 | 0.581 | 0.587 | 0.565/0.56 | ⚠ +0.02 над якорем — в пределах шума |
| C6 mr-risk @ extrema | 157 | 0.583 | 0.572 | 0.565/0.56 | ⚠ то же; 157ф не помогли |
| C7 breakout @ ppr_native | 88 | 0.433 | 0.450 | 0.475 | ⚠ НИЖЕ голой c1_pos (как PROD-абляция) |
| C1 trend-core @ ppr_native | 64 | 0.422 | 0.422 | 0.475 | ⚠ ниже якоря |
> **Анализ комбо:** (1) **гейт-модель atr_ratio сводится к C8 = volatility+time (42 фичи)** — G0 (127ф) и C2 (106ф) НЕ добавляют
> ни пункта IC (0.630 vs 0.635 vs 0.632) — прямое подтверждение effective-N-урока и тавтология-аудита (vol-якорь + time-сезонность =
> весь сигнал); для PROD-гейта брать C8 (меньше поверхность переобучения). (2) extrema: НИ ОДНО комбо не пробило геометрический якорь
> 0.565 (max +0.02) — согласуется с PROD-combo (0.596/0.524, «отбор IC не поднял»). (3) ppr: комбо < голой c1_pos 0.475 — как PROD
> («ни одна группа не бьёт тривиальную фичу»). Комбо-скрин работает и согласуется с PROD-фактами по всем трём таргетам.

**Таргет `realized_vol_ratio` (Пакет D, ВОЛАТИЛЬНОСТЬ, безнаковый: rv_future÷rv_current−1, rv=std(log-ret), hz=12) — IS / OOS — ✅ ПЕРЕНОС, но РЕДУНДАНТЕН atr_ratio:**
| группа | IS | OOS | группа | IS | OOS |
|---|---|---|---|---|---|
| **time** | 0.349 | 0.379 | swing_position | 0.260 | 0.314 |
| **impulse** | 0.420 | 0.479 | returns | 0.338 | 0.352 |
| **volatility** | 0.452 | 0.478 | regime | 0.373 | 0.386 |
| levels | 0.287 | 0.406 | microstructure | 0.233 | 0.224 |
| volume | 0.279 | 0.357 | orderflow | 0.135 | 0.120 |
| multi_timeframe | 0.309 | 0.388 | smart_money | 0.229 | 0.248 |
| sequence_patterns | 0.255 | 0.318 | strategy_metrics | 0.254 | 0.337 |
| momentum | 0.253 | 0.329 | trend | 0.199 | 0.232 |
| divergence | 0.134 | 0.044 | speed | 0.203 | 0.227 |
| macd_extended | 0.203 | 0.279 | prediction_proxy | 0.097 | 0.069 |
| ichimoku | 0.106 | 0.106 | orderflow_intrabar | 0.028 | 0.058 |
> **🔒 ВЕРДИКТ realized_vol_ratio (2026-07-02, IS+OOS P=3, 44 конфига rc=0):** робастный перенос как у atr_ratio — **Spearman IS↔OOS
> 0.944, 22/22 групп держат, 0 флип, медиана OOS 0.316.** НО это ТОТ ЖЕ сигнал: **corr ТАРГЕТОВ atr_ratio↔rvr = 0.84** (локально),
> **corr групповых OOS-IC = 0.88 Pearson / 0.91 Spearman** — ранжирование групп почти идентично. Отличия минорны и в пользу atr_ratio:
> средний OOS-IC 0.279 (rvr) < 0.301 (atr_ratio); ключевое — `time` 0.35/0.38 у rvr против **0.56/0.55** у atr_ratio (HL-range ловит
> интрадей-сессионную структуру лучше, чем close-to-close std). `volatility`-группа чуть выше у rvr (0.45/0.48). **Вывод: redundant
> vol-ядро, atr_ratio ОСТАЁТСЯ предпочтительным** (сильнее + держит time-сезонность). НЕ добавлять отдельно. (Аналог DT-D: bb_width редундант atr_ratio.)

**Таргет `parkinson_natr` (Пакет D, ВОЛАТИЛЬНОСТЬ, безнаковый: (park_fut÷park_cur−1)÷NATR, park=|log(H/L)|, hz=12) — IS / OOS — ✅ ПЕРЕНОС, РЕДУНДАНТЕН atr_ratio:**
| группа | IS | OOS | группа | IS | OOS |
|---|---|---|---|---|---|
| **time** | 0.549 | 0.526 | swing_position | 0.253 | 0.294 |
| **impulse** | 0.431 | 0.499 | returns | 0.246 | 0.286 |
| **volatility** | 0.361 | 0.456 | regime | 0.213 | 0.265 |
| levels | 0.306 | 0.417 | microstructure | 0.223 | 0.253 |
| volume | 0.282 | 0.407 | orderflow | 0.172 | 0.282 |
| multi_timeframe | 0.300 | 0.406 | smart_money | 0.181 | 0.235 |
| sequence_patterns | 0.254 | 0.272 | strategy_metrics | 0.191 | 0.304 |
| momentum | 0.235 | 0.280 | trend | 0.172 | 0.171 |
| divergence | 0.142 | 0.070 | speed | 0.160 | 0.203 |
| macd_extended | 0.141 | 0.291 | prediction_proxy | 0.062 | 0.139 |
| ichimoku | 0.134 | 0.120 | orderflow_intrabar | 0.028 | 0.043 |
> **🔒 ВЕРДИКТ parkinson_natr (2026-07-02, IS+OOS P=3, 44 конфига rc=0):** робастный перенос — **Spearman IS↔OOS 0.859, 22/22 держат,
> 0 флип, медиана OOS 0.281.** Оценка Паркинсона из \|log(H/L)\| — тот же HL-класс, что atr_ratio ⇒ **РЕДУНДАНТЕН: corr ТАРГЕТОВ 0.90
> Pearson / 0.97 Spearman, corr групповых OOS-IC 0.97 / 0.91.** В отличие от rvr (close-to-close) **СОХРАНЯЕТ `time`-сезонность 0.55/0.53
> ≈ atr_ratio** (оба из H/L → ловят интрадей-сессии). Но чуть слабее: средний OOS-IC 0.283 < 0.301 (atr_ratio), перенос Spearman 0.86 < 0.96.
> **Вывод: то же vol-ядро (HL-волатильность), atr_ratio ОСТАЁТСЯ предпочтительным** (сильнее + чуть лучший перенос). НЕ добавлять отдельно.

**Таргет `bb_width_change` (Пакет D, ВОЛАТИЛЬНОСТЬ, безнаковый: mean(bb_width_fut N)÷bb_width_cur−1, bb_width=(верх−низ)/сред, hz=12) — IS / OOS — ✅ ПЕРЕНОС, иной профиль, но ТРИВИАЛЬНЫЙ:**
| группа | IS | OOS | группа | IS | OOS |
|---|---|---|---|---|---|
| **time** | 0.179 | 0.204 | swing_position | 0.478 | 0.457 |
| impulse | 0.409 | 0.433 | **returns** | 0.554 | 0.514 |
| **volatility** | 0.585 | 0.575 | regime | 0.381 | 0.375 |
| levels | 0.398 | 0.397 | microstructure | 0.330 | 0.324 |
| volume | 0.409 | 0.388 | orderflow | 0.256 | 0.287 |
| multi_timeframe | 0.182 | 0.205 | smart_money | 0.444 | 0.390 |
| sequence_patterns | 0.375 | 0.328 | strategy_metrics | 0.280 | 0.306 |
| **momentum** | 0.563 | 0.544 | trend | 0.342 | 0.332 |
| divergence | 0.470 | 0.402 | speed | 0.388 | 0.326 |
| **macd_extended** | 0.564 | 0.471 | prediction_proxy | 0.426 | 0.357 |
| ichimoku | 0.441 | 0.313 | orderflow_intrabar | 0.089 | 0.077 |
> **🔒 ВЕРДИКТ bb_width_change (2026-07-02, IS+OOS P=3, 44 конфига rc=0) — ПОСЛЕДНИЙ vol-таргет Пакета D:** робастный перенос
> **Spearman IS↔OOS 0.911, 22/22 держат, 0 флип, медиана OOS 0.366** (IC ВЫШЕ atr_ratio: ср.OOS 0.364 vs 0.301). **Профиль ИНОЙ:**
> corr групп-OOS-IC с atr_ratio всего **0.20** — драйверы `volatility` 0.58, `momentum` 0.54, `returns` 0.51, `macd` 0.47 (у atr_ratio ведёт `time`).
> **НО тавтология-аудит (локально) вскрыл, что это ТРИВИАЛЬНО:** голая past-фича `bb_width` (уровень) даёт \|IC\| **0.42(IS)/0.41(OOS) = медиана
> ML-групп** (0.40/0.37); `bb_width_percentile` \|0.40/0.38\|. Т.е. бо́льшая часть IC = mean-reversion УРОВНЯ ширины полос (высокая ширина сейчас →
> ratio<1), просто ДРУГОЙ тривиальный якорь, чем у atr_ratio (диапазон). ML volatility/momentum-группы превышают пол (0.58 > 0.42) — модель
> добавляет, но в пределах vol-семьи (BB width = rolling std(close) → механически завязан на величину ретёрнов ⇒ высокий momentum/returns IC =
> автокорреляция std, а не направленный моментум; согласуется с DT-D: не-vol сигнал bb_width ≈+0.007). **Ключевое: честной `time`-сезонности
> (atr_ratio 0.55) здесь НЕТ (0.20).** **Вывод: робастный, но тривиальный vol/величина-таргет (иной якорь ≠ новая торгуемая размерность),
> тот же безнаковый гейт-РОЛЬ. atr_ratio остаётся ядром** (его нетривиальный вклад — time-сезонность — реален; у bb_width лишний IC = vol-семья).
> ⚠️ Открытый минорный вопрос: bb_width как ВТОРОЙ гейт-флейвор (squeeze) — group-IC corr 0.20 ≠ DT-D corr-pred 0.737; не приоритет до каркаса.

**🔄 ПЕРЕФОРМУЛИРОВКА ВЕРДИКТА НАПРАВЛЕНИЯ (2026-07-03, согласована с пользователем):** вместо «направление ETH мёртво» —
**«направление ETH из ПРАЙС-ОНЛИ фич на 1h (горизонты 3–48h) не даёт устойчивого знака 2025↔2026H1 — ЭТА ЗОНА исчерпана и закрыта»**.
Обоснование: (а) блокер — НЕ величина IC: in-sample коридор ETH 0.08–0.13 = рабочий (альты: val-IC 0.131–0.136 → ДЕНЬГАМИ Calmar 28–38,
PF 1.4, журнал traj_slope §13–14; для фин.рынков IC 0.10–0.15 — верхний коридор); блокер — неустойчивость ЗНАКА между периодами;
(б) OOS-выборка 13 окон НЕ имеет мощности отличить устойчивый IC 0.03–0.05 от нуля — «мёртво» статистически неправомерно;
(в) prediction_proxy IS 0.045→OOS 0.124 = профиль РЕЖИМ-УСЛОВНОГО эджа, трек не закрыт; (г) отраслевая карта: направление майоров
живёт в микроструктуре (сек–мин, OFI) и на daily+/carry (funding/basis 8h–3d, TSMOM 1–4 нед, кросс-секция, событийная) — зона
«часы-из-цены» общепризнанно самая мёртвая, наш результат её КАРТИРУЕТ, а не опровергает предсказуемость. Альты платили = кросс-
секционная неэффективность (retail, каскады); ETH — институционализированный майор, прайс-онли зона съедена арбитражем.
**НЕ проверенные направленческие зоны ETH:** funding/basis/OI-фичи 8h–3d (carry; `derivatives.py` есть в lab, в prod НЕ подключён!) — ⚡ ПЕРВЫЙ ПРЕТЕСТ 2026-07-03 ПОДТВЕРДИЛ carry-условность: лонг-MR ниже EMA50 при f<0 платит на 2024+2025+2026 (+1.58/+0.23/+0.58 ATR за 24h против минуса при нормальном f) — детали в ветке ETH_Extrema §4;
daily-TSMOM 1–4 нед; режим-условное направление (каскад по бакетам); T25 с barrier-исходом; относительное направление vs BTC.

**Кросс-таргетное наблюдение (обновлено 2026-07-02):** **ГЛАВНЫЙ ПАТТЕРН (факт по данным): направление ETH не переносится на OOS — 4 знаковых таргета подряд** (traj_slope, triple_barrier, dual_barrier, atr_hit_21 — Spearman IS↔OOS −0.14…−0.34, топ-группы флипают; + агрегатно forward_sharpe), НЕЗАВИСИМО от подачи (continuous / first-hit / net / асимм. first-hit). `volatility`-группа держит IS≈OOS на continuous/unsigned direction-таргетах (traj_slope 0.083→0.075, triple_barrier 0.045→0.041), НО на ЗНАКОВОМ dual_barrier ИНВЕРТИРУЕТСЯ (0.066→−0.114) — т.к. vol ловит ВЕЛИЧИНУ движения, а ЗНАК не переносится. `orderflow` даёт IC только на геометричном ppr_native (=геометрия), на dual_barrier/atr_hit_21 бесполезен. **Установленный факт №1: ML-direction (barrier/continuous/net/асимм.) на ETH OOS не работает — 4 знаковых таргета подряд.** **Установленный факт №2 (excursion_atr, 2026-07-02): БЕЗНАКОВЫЙ таргет (величина=MAE÷ATR) частично ПЕРЕНОСИТСЯ** — 5 групп держат IS≈OOS, `time` 0.118→0.118. Т.е. по факту прогонов на ETH переносится ВЕЛИЧИНА хода, а не ЗНАК. ⚠️ Это НЕ значит «строить vol-стратегию» автоматически: (а) величина = риск/сайзинг, не направление (нужен отдельный источник знака); (б) перенос «грязный» (Spearman ~0, `volatility`-группа сама флипает); (в) atr_ratio 0.56 из target_lab — screening, НЕ этот PROD-OOS, не фиксировать. **Установленный факт №3 (extrema_smoothed, 2026-07-02): разворотный таргет = ГЕОМЕТРИЯ** (2-й геом-таргет после ppr_native): IC 0.5–0.6 переносится OOS, но одна past-фича `roc` даёт 0.54 ≈ ML → тавтология из недавнего отката, не прогноз разворота; реальный разворот near-random (WR~32%). Т.е. на ETH из barrier-класса: direction не переносится (шум), reversal и continuation-structural = геометрия (высокий IC, но не деньги), безнаковая величина (excursion) частично переносится. **Установленный факт №4 (dual_barrier_atr_norm, 2026-07-02): 4-й знаковый barrier подряд ПОДТВЕРДИЛ провал** — ÷ATR-нормировка не чинит знак (Spearman −0.20, `volatility` 0.071→−0.165, редундант dual_barrier). **Пакет B barrier ЗАКРЫТ (6/6).** Итог класса: направление ❌, геометрия (structural/reversal) IC-высок-но-не-деньги, величина (excursion÷ATR) ⚠️ частично. **Установленный факт №5 (atr_ratio, Пакет D, 2026-07-02): ВОЛАТИЛЬНОСТЬ = ЗЕРКАЛЬНАЯ ПРОТИВОПОЛОЖНОСТЬ НАПРАВЛЕНИЮ** — Spearman IS↔OOS **+0.963** (против −0.14…−0.34 у direction), 22/22 групп >floor на обоих, 0 флип, OOS≥IS. `volatility`-группа держит и растёт 0.41→0.45 (на direction инвертировалась). Скрининг 0.56/0.65 подтверждён в честном PROD walk-forward. **Оговорки объективности:** (а) часть IC = тривиальная vol-автокорреляция (не lookahead, но известное свойство — ✅ тавтология-аудит: голая `vol_percentile` |IC| 0.51/0.44 ≈ ML-групп, сверх пола лишь `time` 0.56); (б) БЕЗНАКОВЫЙ = гейт/сайзинг, не направление; (в) деньги только через ИНВЕРСИЮ (гейт сжатия, урок DT-A), прямой гейт расширения убивает. → atr_ratio = ядро vol-primary, но не торгует соло. **Установленный факт №6 (Пакет D ЗАКРЫТ, 2026-07-02): ВСЕ 4 vol-таргета робастно переносятся на OOS (Spearman 0.86–0.96, 22/22 держат, 0 флип) — волатильность ETH предсказуема железно и OOS-стабильно.** Иерархия: `atr_ratio` ЯДРО (нетривиальный вклад = `time`-сезонность); `realized_vol_ratio`/`parkinson_natr` РЕДУНДАНТНЫ (corr таргета 0.84/0.90–0.97, HL-vol родня, чуть слабее); `bb_width_change` — иной профиль (momentum/vol, corr групп 0.20), IC выше, но тавтология-аудит: голая `bb_width` |IC| 0.42 = медиана ML (mean-rev уровня, иной тривиальный якорь). **Общий урок Пакета D: волатильность = ЕДИНОЕ предсказуемое ядро (разные таргеты = разные тривиальные якоря той же липкости), но БЕЗНАКОВОЕ — это гейт/сайзинг, НЕ источник денег.** → нужен источник ЗНАКА (Пакет C overlay) + инверсия (гейт сжатия).

---

## История

> **ᵢ = in-sample-переобучение** (val-IC 2025 TSCV высокий, но OOS-перенос его не подтверждает).

### 2026-07-03 — 📐 S4 time-сезонность ИССЛЕДОВАН и закрыт → детерминированные торговые окна (ось для всех веток)
Профиль внутридневной волы ((H−L)/C по часам UTC, ratio к среднему периода) **железно стабилен: Spearman 2024↔2025 = 0.963, 2025↔2026H1 = 0.932, 2024↔2026H1 = 0.880.** Структура: **расширение = US-сессия 13–17 UTC** (пик 14:00, ratio 1.44–1.52 все периоды); **затишье = азиатско-утреннее окно 3–11 UTC** (0.75–0.87); funding-часы (0/8/16) НЕ выделяются (1.041 vs соседние 1.034) — сезонность реальна, не артефакт клока. DOW: будни ≈1.0–1.17, **суббота 0.69 (3/3 периода)**, воскресенье 0.77–0.86. Это объясняет `time`-драйвер atr_ratio (0.55) и hours_to_friday/dow_sin в ядре exdC-гейта. **Вывод: S4 — не отдельная стратегия, а ДЕТЕРМИНИРОВАННАЯ ось для веток:** пробойные входы — окно 13–17 UTC; MR/фейд — окно затишья 3–11 UTC; суббота — тайм-фильтр всем. Оси добавлены в задания Breakout/Extrema/MRFade. Опция на потом: session-breakout (вход на открытии США × предсказанное расширение).

### 2026-07-03 — 🌿 ветка ETH_MRFade_Strategy.md создана (фейд C1∧EMA в предсказанном сжатии): журнал по протоколу (факты/гипотеза/артефакты/задание §4 с локальными претестами go-no-go против издержек, money-каркасом на чистой стратегии, σ_run, 2024-контуром). Родительская строка Пакета F → «→ ветка».

### 2026-07-03 — 🔥 претесты для ветки Extrema: T26 ✗ / T27 ⚠✅ / FUNDING-условность ✅ (3/3 периода)
По идеям пользователя для MR-сетапа. (1) T26 `ema_gap_revert` (доля закрытия гэпа к EMA за 4/8/12h, маска |gap|≥1ATR) — ❌ NOISE все варианты (IC 0.01–0.04≈пол): СКОРОСТЬ возврата непредсказуема; идеи «часы до пересечения» (⛔ клон time_to_tp) и «бинарное пересечение» (клон T26) отклонены разбором. (2) T27 `mae_before_revert` (MAE первых H часов MR-входа) — ⚠✅ переносится (IC26 0.18–0.24, OOS>IS), якорь-класс vol → стоп/сайзинг. (3) 🔥 **funding-претест (carry-зона): лонг-MR gap≤−1ATR платит ТОЛЬКО при f<0 — устойчиво на ТРЁХ периодах** (+1.58 ATR/WR 0.88 в 2024; +0.23 в 2025; +0.58 в 2026H1; при нормальном f: −0.71/−0.26/−1.41). Первый мульти-периодный direction-условный эдж проекта. Обе рабочие оси переданы в задание ветки ETH_Extrema §4; режим-наукаст и wick-confirm — там же осями рельефа.

### 2026-07-03 — ✅ ПАКЕТ F Этап 2 (exd combo): t1-гейт усилен combo, t0 на потолке — готов к money (передача в ветку)
Отбор: 4 прогона feature_lab (exdT0/exdT1 × IS/OOS, пул 9 групп Этапа 1, corr>0.90/VIF/MI/perm, final_top 25). Stability IS∩OOS: t0 = 11 фич (levels dist_pdh/pdl, swing dist_to_low/high, volume eom_14/mfi_28/obv_zscore_100, roc_20, mtf 1d_atr/4h_rsi, cum_ret_50), t1 = 3 фичи (**vol_percentile_200 — новая фича 07-03 сразу в ядре гейта**, hours_to_friday_8utc, dow_sin); union+добор из IS-топов = **25 фич** (лимит ≤35–40 соблюдён). Примечательно: группа impulse (сильная в абляции) пофичево НЕ пережила MI/perm — отбор не по «средней температуре».
Dual-combo (8 групп, keep=25): **IS t0 0.561 / t1 0.666; OOS t0 0.502 / t1 0.731.** Гейт-голова t1 combo ПРЕВЗОШЛА все одиночные группы Этапа 1 (лучшая impulse 0.589 OOS) и растёт на OOS; t0 — на уровне лучших одиночных (0.50–0.56 vs momentum 0.59) = геометрический потолок extrema (3-е подтверждение, IC-надежд на t0 нет — вход остаётся reversal-seek порогом). **Вердикт: связка готова к money-фазе** (вход t0-порог reversal-seek + гейт СЖАТИЯ по t1, инверсия DT-A) — по протоколу структуры работ уходит ЗАДАНИЕМ в ветку `ETH_Extrema_Strategy.md` (гипотеза C: vol-фильтр). ⚠️ Грабли раннера: ID `*_oos26` без хвоста не матчился маской `*_oos26_*` → OOS-конфиг сперва прогнался на IS-периоде (идентичные IC выдали баг); перегнан с явным `--timerange`.

### 2026-07-03 — 🎯 ПАКЕТ F Этап 1: dual-абляции exd/tsd (88 конфигов, VPS-2, P=3, все rc=0)
По директиве (по-групповая абляция ПЕРЕД combo; ≥1 прямой direction в dual). Сняты ОБЕ головы (validation-ic / validation-ic-t1).
- **exd (extrema24×atr_ratio24): ✅ обе головы живы.** t0 медиана 0.507→0.519 (Spearman 0.748, НЕ деградировал от dual), t1 0.307→0.379 (0.899). Кандидаты combo (обе головы): impulse, volatility, mtf, levels, volume, swing, momentum, returns (+time для t1). → Этап 2: отбор ≤35–40 фич → dual-combo → money-каркас.
- **tsd (traj_slope×atr_ratio48): ❌ t0 = шум** (медиана 0.018→0.015; только volatility 0.073/0.075 = сольный Пакет A). Direction в dual НЕ ожил — вопрос direction-dual закрыт фактом. 🔑 Побочный вынос: **t1 atr_ratio@hz48 — сильнейший vol-сигнал проекта** (volatility 0.672/0.709, impulse 0.680/0.686, mtf 0.627/0.642; медиана 0.395→0.472 > hz12/24) — длинное vol-окно предсказуемее; кандидат-гейт медленных сетапов.
- Технич.: раннер `run_dualF_par.sh` (eth_D_*); фикс extract-бага (grep «median LAST» цеплял строку per-pair → t1 терялся; теперь grep «ОБЩАЯ»). Новые 14 фич fl_ участвовали в группах (scp перед прогоном).

### 2026-07-03 — 📦 Пакеты E/D закрыты скрином + претест C→F: DA-метка развенчана, найден MR-фейд
По директиве (структура: журнал=исследование, сетапы=ветки). **Пакет E (screen_v2 лок):** `regime_persistence` 0.460/0.440 → ЯКОРЬ (спец-аудит: \|ema20−ema50\|/ATR даёт 0.449/0.379 = глубина тренда, time-соло NOISE — «прилипчивость»=геометрия); `volume_regime_shift` 0.695/0.654 → предсказуем ЖЕЛЕЗНО, но структурно-тривиален: **time-соло 0.548/0.568 = календарная сезонность объёма** (+mean-rev уровня 0.478) — не торгуем сам (T18), кандидат гейт-фича; `cross_pair_alpha` — screen не применим (нужен BTC-фрейм); sign_flip/funding — не перепроверяли (T17/T19). **Хвост D:** abs_return×3 = ANCHOR (0.17–0.23 ≈ atr_pct) — Пакет D исчерпан полностью. **Претест C→F (`_eth_vol_conditional_da.py`):** 🔑 **DA 0.70 Пакета C — свойство БАРЬЕРНОЙ метки, НЕ endpoint**: против sign(close[t+8]) C1∧EMA = **0.458/0.458** (ниже монетки, стабильно); прямой vol-гейт (расширение) спасает лишь до 0.501/0.511; **СЖАТИЕ: анти-DA 0.424/0.436 ⇒ ФЕЙД правила в предсказанном сжатии = 0.576/0.564, переносится** — новая MR-сетап-гипотеза (созвучна DT-A-инверсии и extrema-MR). Следствия: C1∧EMA×atr_ratio (тайм-экзит) из Пакета F исключён; правило — только в барьерном каркасе (ветка Breakout); MR-фейд — кандидат в отдельную ветку.

### 2026-07-03 — 🚦 SCREEN V2 (замена naive) + ❌ Пакет G ЗАКРЫТ: все 4 direction-v2 таргета NOISE
По директиве пользователя «naive-скрин не отражает post-train IC — поправь или удали». Аудит подтвердил нерепрезентативность обоих скринов: naive ложноположителен (signed_abs 0.725/ema_slope 0.638/funding 0.59 — миражи) и ложноотрицателен (fs −0.04→PROD 0.109; excursion −0.07→0.118); `_eth_model_ic` — median TSCV-фолдов завышает (log_return), нет OOS/тавтологии. **Создан `target_lab/screen_v2.py`** — за 1 прогон: честный forward MODEL-IC (train2024→test2025; train24+25→test2026H1; минус horizon на границе), shuffle-пол p95×3 сида, тавтология-батарея (ref модуля + past_ret_H/vol_pct_200/c1_pos/atr_pct), вердикт NOISE/NO-TRANSFER/UNSTABLE/ANCHOR/CANDIDATE. **Валидация 4/4 про PROD-правду:** ppr→ANCHOR (c1_pos 0.475≈модель 0.42), fs→NOISE, triple_barrier→NO-TRANSFER, atr_ratio→CANDIDATE (0.623/0.672, +0.10–0.19 сверх лучшего якоря — модель добавляет к тривиальному, соотв. time/impulse из аудита). naive помечен ⛔ DEPRECATED (файл сохранён: история Фазы 1а + словарь DEF).
**Расширенная валидация по требованию пользователя (12 таргетов с известным FreqAI-исходом): 11/12 точных + 1 нюанс.** CANDIDATE: atr_ratio 0.623/0.672, rvr 0.608/0.606, parkinson 0.603/0.600, bb_width 0.661/0.668, excursion 0.090/0.179 (все переносились в PROD). ANCHOR: extrema 0.600≈past_ret 0.565 (PROD: геометрия roc), ppr 0.421≈c1_pos 0.475. NOISE/NO-TRANSFER: fs, triple, dual, atr_hit_21 (все ✗ PROD). Нюанс: dbanrm→ANCHOR (IC 0.124/0.191 = якорь atr_pct 0.19, величина-нормировка, не знак) при PROD ✗ — практический вывод совпал (ML-эджа нет); введено правило «ANCHOR на знаковом ≠ сигнал». **Групповой уровень (atr_ratio, 8 групп): Spearman ранжирования screen↔PROD 0.881 IS / 0.762 OOS (Pearson 0.944/0.826)** — скрин воспроизводит и ранжирование групп walk-forward, не только вердикты. Фиксы по ходу: DEF+=order:12 (extrema падал), горизонт якоря past_ret_H ← order для order-таргетов (иначе якорь недооценивался 0.45 vs 0.565 → ложный CANDIDATE).
**КОМБО-скрин (синтаксис `target@g1+g2`, добавлен в screen_v2):** гейт atr_ratio сводится к **C8 = volatility+time, 42 фичи = потолок** (0.630/0.660 vs G0-127ф 0.635/0.667 vs full-187ф 0.623/0.672) — G0/C2 не добавляют ни пункта; extrema-комбо (C4/C5/C6) не пробивают геометрический якорь 0.565 (max +0.02); ppr-комбо (C7/C1) ниже голой c1_pos 0.475. Всё согласуется с PROD-фактами (effective-N, combo-потолок extrema, «ни одна группа не бьёт 0.475»). Таблицы сверки per-group (Spearman 0.881/0.762) и комбо — в §6.1 при atr_ratio.
**Пакет G скринен и ЗАКРЫТ:** T22 skipfirst 0.032/0.013 (<пол 0.066), T23 path_asym 0.035/0.020 (≈пол), T24 traj_short 0.015/−0.023, T25 meta-endpoint 0.013/0.008 — **все ✗ NOISE**. Пятое независимое подтверждение: направление ETH не предсказуемо ML ни в endpoint, ни в path/skip/meta-подаче. Открыто (низкий приоритет): T25 с barrier-исходом вместо endpoint; каскад-IC по vol-бакетам. → фокус на каркас S1–S6 (знак = правило C1∧EMA/пробой, ML = vol-гейт atr_ratio).

### 2026-07-03 — 🏗️ ИНФРАСТРУКТУРА direction-v2: таргеты T22–T25 + 14 фич + комбо C1–C9/G0 + инструкции 05/06
По директиве пользователя (после аудита исследования и плана ≥5 сетапов). Создано:
- **Таргеты (Пакет G):** `fwd_ret_skipfirst` (T22, дрейф после skip-окна — стопы выбивает в первые часы), `path_asymmetry` (T23, (MFE−MAE)/ATR H=3–5 — направление как путь), `traj_slope_short` (T24, точки [1,2,3,5] — короткий горизонт не тестировался), `meta_rule_outcome` (T25, мета-лейблинг C1∧EMA: знак у правила, ML — качество; mask обязательна). Сигнал `signals/c1_ema_any.py` (compute+direction, формулы 1:1 из `_eth_dir_overlay`). Смоук: все считаются, маска 29.4% баров, naive-IC ref 0.01–0.04 (метки не тавтологичны из коробки); ⚠️ T25 endpoint-WR 0.449 на коротком срезе → проверить barrier-исход как альтернативную метку.
- **Фичи (lab+fl_ синхронно, py_compile+смоук чисты, NaN≤1.1%):** time+4 (funding_dist/is_funding_hour/session_first_hour/hour_vol_ratio), volatility+4 (atr_3/vol_percentile_200/squeeze_age_96/expansion_age_96), momentum+3 (roc_3/5, rsi_5 — короткие горизонты), microstructure+3 (wick_asym_12/sweep_low_rate_24/sweep_high_rate_24 — stop-hunt). ⚠️ scp fl_ на VPS-2 — перед PROD-прогоном.
- **Комбо C1–C9 + G0** — a-priori в `FEATURE_SETS.md» (тренд/уровни-MR/пробой-squeeze/vol-гейт) + список «что НЕ брать». Удалений кода НЕ делал: ни одна группа не бесполезна универсально (пример: divergence хвост на atr_ratio 0.12, но 0.47 на bbw) — depreciation зафиксирован списком, не rm.
- **Инструкции:** 05 — реестр T22–T25 + раздел «Направление v2» (5 принципов: путь-не-endpoint, краевые горизонты, разделение знака/величины, каскад-протокол по vol-бакетам, gate по переносу); 06 — раздел «Обработка признаков» (норм/клип/NaN/lookahead/периоды-под-горизонт/синк lab↔prod) + указатель комбо.
→ Следующий шаг: скрин Пакета G локально (порядок в §0.2), выжившие — в Пакет F (обновлён: meta×atr_ratio приоритет №1, T22×excursion, C1∧EMA×atr_ratio).

### 2026-07-02 — 💰 ДЕНЕЖНЫЙ тест solo extrema + combo (reversal-seek вход, EMA50-выход, свип порога) — УБЫТОК
Стратегия `ExtremaMR_v23combo.py` (подкласс v23_dtfl: пайплайн фич+модель наследован, вход/выход переопределены):
вход reversal-seek по прогнозу extrema (`&-fwd_sharpe`: <−thr=дно→long, >+thr=вершина→short), выход mean-reversion (close vs EMA50),
структурный/тайм-выход отключены, статик-стоп −0.15. Curated combo (feature_keep=10), order=12, 2025, свип порога 0.05/0.10/0.15/0.20.
| порог | сделок | USDT | % | PF | WR% | DD% |
|---|---|---|---|---|---|---|
| 0.05 | 858 | −250.8 | −5.02 | 0.97 | 42.4 | 18.7 |
| 0.10 | 815 | −309.8 | −6.20 | 0.96 | 42.3 | 19.4 |
| 0.15 | 734 | −246.8 | −4.94 | 0.96 | 42.0 | 18.8 |
| 0.20 | 619 | −337.0 | −6.74 | 0.94 | 39.7 | 16.8 |
**ВЕРДИКТ (order=12, порог+стоп −0.15): убыток на всех порогах** (PF 0.94–0.97, −5…−7%, WR~40–42%, DD 17–19%). Порог не помогает.
Артефакты FreqUI: `backtest-result-2026-07-02_11-4{5-47,6-22,6-53,7-23}.zip` (порог 0.05/0.10/0.15/0.20).

**Итерация 2 (order=24, СТОП ОТКЛЮЧЁН −0.99, EMA-выход свип 50/100/200, порог 0.10 фикс) — MR-профиль, маргинально плюс:**
| EMA | сделок | USDT | % | PF | WR% | DD% |
|---|---|---|---|---|---|---|
| 50 | 336 | +172.4 | +3.45 | 1.04 | 73.2 | 18.9 |
| 100 | 249 | −3.1 | −0.06 | 1.00 | 71.5 | 16.4 |
| **200** | 205 | +192.7 | +3.85 | **1.05** | 74.1 | **14.1** |
**Отключение стопа перевернуло WR 42%→71–74%** (без стопа убыточные MR-трейды дожидаются возврата к EMA вместо выбивания −15%). Но PF едва >1
(1.0–1.05), DD 14–19% (жирный хвост: трейды, что НЕ вернулись, теряют крупно). Классический MR: много мелких вин, редкие крупные лоссы. **Далеко от
цели PF>1.5/DD<5%**, но впервые solo extrema в плюсе. e200 лучший (+3.85%, PF 1.05, DD 14%). **FreqUI-индикаторы починены:** `--export signals` →
`_signals.pkl` в zip + `plot_config` в стратегии (ema_exit, extrema-прогноз, do_predict). Файлы: `12-0{0-49,1-19,1-49}.zip` (EMA 50/100/200).
Стратегия `ExtremaMR_v23combo.py` (EMA-период и порог из config).

### 2026-07-02 — 🔬 extrema COMBO через пайплайн отбора фич (corr/VIF+stability) — НЕ улучшил IC (геометрия-потолок)
По запросу пользователя: подобрать combo для solo extrema пайплайном `feature_lab/core/selection.py` (corr>0.90 dedup → MI → permutation → VIF>10),
БЕЗ PCA (use_reduced=false), БЕЗ FI-on-train. Прогон IS(2025) + OOS(2026), cross-period stability = пересечение топ-20.
**Стабильные 10 фич (в обоих периодах):** trend(macd_hist,macd), momentum(roc_10,stoch_k_9), macd_extended(macd_zscore_50),
swing_position(swing_pos_48), **levels(dist_pdl,dist_frac_l)**, smart_money(eqh_dist_50,bos_low_dist_10). Stability отсеяла чистый
momentum-оверфит (rsi/willr-варианты выпали), СОХРАНИЛА структурные levels/smart_money (денежные драйверы DT-B).
**PROD-прогон curated combo (feature_keep=10, order=12):** IS val-IC **0.596** / OOS **0.524**. **= тот же геом-потолок,
что одна группа momentum (0.60/0.56) и одна фича roc (0.54).** ⇒ **отбор фич IC НЕ улучшает** — эджа сверх геометрии нет
(тавтология отката). Config `eth_A_exC_{solo,oos26}`; feature_lab configs `extrema_eth_combo_{is,oos}_raw.yaml`.
**Польза combo:** чистый стабильный набор с levels/структурой для денежной стадии (двойные таргеты) — где levels реально платят.

### 2026-07-02 — 🎯 ПАКЕТ B: `extrema_smoothed` — ГОНИТСЯ (order=12 И 24, IS+OOS); предыстория собрана
**Предыстория (2 больших цикла — extrema самый исследованный таргет проекта; журналы `ExtremaFreqAI_1h.md`, `PPRFreqAI_1h_ATR_DT_B.md`, `_DT_B2.md`):**
- **Семантика:** `argrelextrema` order=k → метка ±1, если свеча — min/max в окне **±k баров** (k до И k после); 0 иначе (~90% меток). Look-ahead в метке (k будущих баров), фичи past-only. Модель предсказывает «текущая свеча = дно/вершина» → reversal. Гориз. ≈ order: **order=12 = ~12ч** (весь прошлый цикл, corr 0.39/IC 0.47), **order=24 = ~24ч** (как остальные barrier Пакета B).
- **Предсказуемость реальна:** честная фича↔таргет corr 0.39 (order=12); как T2 в DT-B **IC t1=0.47 сид-стабилен**, ⊥ fwd_sharpe (−0.32). НЕ lookahead.
- **Структурный потолок (задокументирован «не повторять» №3):** метка на 90% ≈0 → RMSE награждает «нет разворота», торгуем в хвостах где **WR~32%**; порог 0.1→0.7 WR не двигает — гиперпараметрами НЕ чинится.
- **Механизм денег:** голое ML-предсказание разворота = минус/breakeven (S1 −17-19%). Платят: (1) **`levels`/структура** (фракталы, dist_roll24l, dist_ema200 — FI схлопывается на них; лучший чистый ML S1+levels +3.86%/DD2.83%); (2) **reversal-SEEK** (инверсия, вход У экстремума) в DT-B: DD÷1.45 робаст, Calmar +19% (не сид-робаст), No-PPR слабый −15% (extrema несущий ТОЛЬКО с PPR); (3) reframe в mean-reversion (вход далеко от средней, TP к средней) — лучший всего цикла +7.59%/DD8.32%.
- **extrema-ВЫХОД (DT-B2):** не рычаг прибыли (2ATR ловит полный ход винеров), но лучший risk-adj (Calmar 23.2/DD1.84%).
- **⚠️ OOS по extrema НИКОГДА не гоняли** («проверка лидера на 2026 — не делал») — текущий прогон первый. order=24 весь прошлый опыт НЕ покрывает (только 12).
**РЕЗУЛЬТАТ (88 конфигов order 12+24 × IS+OOS, P=3, ~22 мин):** IC **0.5–0.6** обоих горизонтов, переносится IS≈OOS почти
идеально (Spearman групп 0.954, 18/22 держат IC>0.3). **Но это ГЕОМЕТРИЯ, не эдж (близнец ppr_native):** аудит локально — одна past-фича
`roc_order` даёт IC **0.54** ≈ как любая ML-группа; не-ценовые группы (`time`/`speed`/`divergence`/`orderflow_intrabar`) ~0, все ценовые ~0.5.
Сглаженная метка детерминирована недавним откатом (у дна roc<0), IC ловит откат, не разворот. Placebo ~0. order 12/24 идентичны.
Реальный разворот near-random (WR~32%, ExtremaFreqAI). **Solo ML-money НЕ работает.** Известная ценность — DD-инструмент (reversal-seek+PPR, DT-B),
не solo. Таблица+вердикт в §6.1. Артефакты: `models/eth_A_ex{12,24}_{solo,oos26}_*`, `pblog_eth_A_ex*`. → последний barrier: `dual_barrier_atr_norm` (редундант).

### 2026-07-02 — 🎯 ПАКЕТ B: `excursion_atr` — ⚠️✅ ПЕРВЫЙ частичный OOS-перенос (безнаковый=величина)
Порт в `_named_target` (MAE long ÷ATR, clip[0,6]), паритет vs target_lab corr 1.0. Абляция 22 групп IS+OOS параллельно (P=3, 44 прогона ~17 мин).
**Результат (§6.1): Spearman(IS,OOS) −0.06 (≈0, НЕ резко минус), топ-флип 3/8, 5 групп держат IC>0.03 на ОБОИХ** — `time` 0.118→0.118,
smart_money 0.064→0.068, volume 0.034→0.068, impulse 0.048→0.059, trend 0.070→0.036. **Ключ: таргет БЕЗНАКОВЫЙ** (величина просадки, не
направление) → прямое свидетельство: на ETH переносится ВЕЛИЧИНА, не ЗНАК. Оговорки: `volatility`-группа флипает (0.104→−0.048, перенос
грязный); `orderflow` IS−0.041→OOS0.118 = случайный (IS-негатив, опираться нельзя); `time` вероятно intraday-vol-сезонность. **Не money-каркас**
(безнаковый = гейт/сайзинг, не вход). Артефакты: `pblog_eth_A_excurs_*`, `models/eth_A_excurs_{solo,oos26}_*`. Далее: `extrema_smoothed` (разворотный).

### 2026-07-02 — 🎯 ПАКЕТ B: `atr_hit_21` — ❌ не переносится (4-й знаковый direction подряд)
Порт в `_barrier_target` (асимм. first-hit TP=2×ATR/SL=1×ATR, `_atr_wilder`), паритет метки vs target_lab = 100%. `_BARRIER` +=`atr_hit_21`.
Абляция 22 групп IS+OOS параллельно (P=3, 44 прогона за ~17 мин; раннер `run_pkgb4_par.sh` по тегам). **Результат (§6.1): Spearman(IS,OOS) −0.14,
5/8 топ-групп флип, НИ ОДНА группа не держит IC>0.03 на обоих** (`volatility` 0.039→0.004). orderflow ~0. Асимметрия TP>SL класс не поменяла —
тот же знаковый direction, что не переносится. Мёртв. Артефакты: `eth_pkgb4.txt`, `pblog_eth_A_atr_hi_*`, `models/eth_A_atr_hi_{solo,oos26}_*`.
По решению пользователя гоню остаток Пакета B по одному таргету: далее `excursion_atr` (безнаковый — величина/vol-класс, первый нетривиально-иной).

### 2026-07-02 — 🎯 ПАКЕТ B: `dual_barrier` — ❌ мёртв (знак не переносится); orderflow добавлен в абляцию, не помог
**Пайплайн 0→3 (IS+OOS ПАРАЛЛЕЛЬНО, пул P=3, 44 прогона за 11 мин — ×5 быстрее последовательного).** (0) tautology: `dual_barrier`
непрерывный знаковый `net=max_profit+min_loss` clip±0.15; порт в `_named_target` (НЕ `_barrier_target` — не first-hit), паритет vs
target_lab Δ=0. Знак 50/50, тривиально не предсказуем, НО \|net\|=волатильность (IC vol→\|net\| 0.18/0.22 — конфаундер величины).
(1) **orderflow ИСПРАВЛЕН:** `orderflow`+`orderflow_intrabar` добавлены в `PROD_GROUPS` (`gen_eth_ablation.py`) — были упущены в triple_barrier;
теперь 22 группы. orderflow обучился на 48 фичах (enrich feather сработал). (2+3) абляция 22 групп IS-2025 + OOS-2026.
**Результат (§6.1 таблица):** **Spearman(IS,OOS) −0.24, 6/8 топ-групп флип.** Робастных нет (`multi_timeframe` 0.05→0.044 —
кросс-таргетно нестабильна = шум). `volatility` инвертируется 0.066→−0.114 (знаковый конфаундер). **orderflow −0.016/−0.063 = не помог**
(на dual_barrier ордерфлоу не работает; его 0.32 на ppr_native была геометрия). **ВЕРДИКТ: мёртв — 3-й знаковый barrier подряд, что
не переносится.** `dual_barrier_atr_norm` (net÷ATR) = редундант, нормировка знак не чинит → КАНДИДАТ НА ПРОПУСК. Артефакты VPS:
`eth_dual.txt`, `dblog_eth_A_dual_b_*`, модели `models/eth_A_dual_b_{solo,oos26}_*`, раннер `run_dual_par.sh` (пул P, переменная FLGRPS).

### 2026-07-02 — 🎯 ПАКЕТ B: `triple_barrier` — tautology ✅ / OOS ❌ (закрыт), реестр barrier продолжается
**Полный пайплайн пройден (0→3):** (0) **tautology-тест** `analytics/target_lab/_triple_barrier_audit.py` — таргет НЕ геометричен (симметричные ±2×ATR, close за барьером на входе = 0.0% vs 42.7% у ppr_native; naive past-фича dist_ema/ATR IC 0.035 IN/0.059 OOS ≈ shuffle-пол; механика i+1 = 5–6%; placebo чист). (1) **Порт в движок** `PPRFreqAI_1h_ATR_DT._barrier_target` ветка `triple_barrier` + `_atr_wilder` (Wilder-ATR как pandas_ta); паритет метки vs target_lab = **100% на 21840 барах**; `_BARRIER={ppr_native_structural, triple_barrier}`. (2) **Абляция 20 групп IS-2025** (all rc=0, ppr-gate off, val-IC). (3) **OOS-2026 20 групп** (train2025→test2026 forward).
**Результат — таблица в §6.1.** IS-потолок 0.06 (sequence/micro/swing), но **OOS-перенос ОТРИЦАТЕЛЬНЫЙ: Spearman(IS,OOS) −0.34, 7/8 топ-групп сменили знак.** Устойчивы IS≈OOS только `volatility` (0.045→0.041) и `strategy_metrics` (0.031→0.037 маргинально).
**ВЕРДИКТ:** triple_barrier = направленный barrier-таргет → тот же провал, что Пакет A (направление ETH in-sample-фиттится, период-специфично, OOS не держит). IC-гейт №1 НЕ пройден на OOS → money-каркас не гонялся (нечего гейтить). **Закрыт как источник эджа**, НЕ строить. Багаж: `volatility` — единственная кросс-таргетно-робастная группа (см. кросс-наблюдение §6.1). Артефакты VPS: `eth_triple_is.txt`/`eth_triple_oos.txt`, модели `models/eth_A_triple_{solo,oos26}_*`, раннеры `run_triple_{is,oos}.sh`. → следующий barrier `dual_barrier`.
**Грабли (записать):** `GROUPS` — зарезервированная переменная bash (массив GID), присваивание игнорируется → батч-раннеры использовать `FLGRPS` и т.п., НЕ `GROUPS`.

### 2026-07-01 — money-каркас ppr_native/microstructure: 2 свипа (always-on vs PPR-гейт) — каркас верен, сигнал слаб
Реализован запрет входа на свече выхода (`confirm_trade_entry` в v23_dtfl, `block_same_candle_reentry`). Структурный стоп (prev_low/high)+TP по RR + тайм-выход — в базе. microstructure (reuse модели), пороги min_sharpe, IS 2025 / OOS 2026:
**Свип 1 — always-on + запрет перевхода** (PF по порогам 0.05/0.15/0.25/0.35/0.45):
- IS: 1.03 / 1.01 / 1.04 / 0.98 / 1.00 — **плоско (эдж исчез при запрете перевхода)**.
- OOS: 0.90 / 0.99 / 0.98 / 1.09 / 1.36 — низкие пороги убыток; 0.45 PF 1.36 (121 сд.) НЕ подтверждён IS (там 1.00) = шум.
**Свип 2 — PPR-гейт + структурный стоп/TP + тайм-выход** (пороги 0.05/0.15/0.25/0.35):
- IS: 1.04 / 1.03 / 1.00 / 0.89 — **плоско**.
- OOS: **1.20 / 1.13 / 1.19** / 0.98, DD **2–3%**, деньги +3–5%. Лучше always-on (PF 0.9→1.2, DD 10%→3%).
**ВЕРДИКТ:** (1) **PPR-гейт+структурный стоп+тайм-выход+запрет перевхода — ПРАВИЛЬНЫЙ money-каркас** (чистые сделки, DD 2–3%, OOS в плюсе) → оставляем стандартом. (2) НО **сигнал microstructure/ppr_native слаб: IS плоский (PF~1.0) на обоих свипах**, OOS-плюс (1.2) не подтверждён IS = режим-удача периода, НЕ робастный эдж. **PF>1.5 не достигнут (макс OOS 1.20).** (3) ppr_native как источник денег ИСЧЕРПАН (геометрия-таргет + несогласованный IS/OOS). → Нужен таргет/данные, где сигнал не выводится из текущей цены; money-каркас применять к нему.

### 2026-07-01 — 🔬 АУДИТ ГЕОМЕТРИИ ppr_native_structural: IC=геометрия (не ML-эдж), НО паттерн OOS-торгуем (PF 1.2–1.3)
Скрипт `analytics/target_lab/_ppr_geometry_audit.py` (локально, ETH 1h, IN 2024H2-2025 / OOS 2026):
| метрика | IN | OOS |
|---|---|---|
| **IC(структурная позиция close в C1, label)** | **0.475** | **0.475** |
| лучшая ML-группа (impulse) | 0.429 | 0.423 |
| пробойные свечи (close уже за C1-барьером) | 42.7% | 42.6% |
| решено баром i+1 (механически) | 14.7% | 15.9% |
| placebo shuffle IC | −0.009 | +0.016 |
**Часть 1 (геометрия):** ОДНА current-bar фича (позиция close в пред. свече) даёт IC **0.475 > любой ML-группы (≤0.42)**, идентична IN/OOS. ⇒ высокий OOS-IC = предсказание ДЕТЕРМИНИРОВАННОЙ геометрии (period-invariant, переносится тривиально), **ML-группы НЕ добавляют эджа сверх структуры** (переучивают её, чуть хуже). 42.6% = пробойные свечи (= «43% геометрии» реестра). Placebo чист (IC~0) → измерение корректно, **lookahead НЕ проблема** (корректный labeling).
**Часть 3 (честные OOS-метрики train2025→2026):** micro PF 1.27/DD 3.83%/Sharpe 3.27, returns PF 1.30/DD 4.40%, momentum Calmar(d) 42.7/DD 4.91%/Sharpe 3.61, orderflow PF 1.25/DD 4.73%, impulse PF 1.20/DD 5.32%. Calmar(daily) 25–46 — ЗАВЫШЕН коротким периодом (6 мес), доверять PF.
**ВЕРДИКТ (нюанс):** (1) высокий IC — ГЕОМЕТРИЯ, не ML-alpha; ML избыточен (простое структурное правило = то же). (2) НО паттерн РЕАЛЬНО торгуем на OOS (не lookahead: placebo чист, реальные деньги 2026) — по сути **breakout-continuation**: PF 1.2–1.3, DD<5.3%, Sharpe 2.4–3.6. (3) ⚠️ **PF 1.20–1.30 < целевого 1.5**; Calmar завышен. **Первый OOS-робастный торгуемый паттерн на ETH с плюс-деньгами на обоих метриках — но простой/геометрический, ML не нужен, PF пока недотягивает.** → Следующее: (a) threshold-свип + структурный сигнал → поднимет ли PF>1.5; (b) простое структурное правило (breakout) как база vs ML; (c) прочие barrier-таргеты — есть ли НЕ-геометрический сигнал.

### 2026-07-01 — 🎯 ПАКЕТ B старт: ppr_native_structural — движок расширен, IS 22 группы сняты
**Enablement движка (compile OK, легаси не сломан):** (1) barrier-таргет `ppr_native_structural` портирован в `PPRFreqAI_1h_ATR_DT._barrier_target` (first-hit {-1,0,+1}, SL=структурный экстремум C1, TP=2×C1_range, N=24) + добавлен в `_VALID_PRIMARY` + маршрутизация в set_freqai_targets. Локальная проверка таргета: 38% не-ноль (19%/19% long/short, сбаланс). (2) **orderflow подключён**: `fl_orderflow`(48ф)+новый `fl_orderflow_intrabar`(12ф, 4×15м квартили) в `_FL_MODULES`/`_REGISTRY`; метод `_enrich_orderflow` грузит feather (перп/спот aggTrades + intrabar) и подмешивает of_*/квартили в src ДО build(); 3 feather на VPS-2 `data/binance/orderflow/`. Лок-тест enrich+build: 48+12 фич без NaN.
**IS val-IC 2025 (22 группы, ppr_native, гейт always-on ML):**
| impulse 0.429 · sequence_patterns 0.418 · macd_extended 0.400 · microstructure 0.400 · momentum 0.363 · returns 0.362 · **orderflow 0.321** · trend 0.300 · smart_money 0.292 · **orderflow_intrabar 0.256** · swing_position 0.243 · ichimoku 0.199 · levels 0.178 · volatility 0.149 · volume 0.143 · strategy_metrics 0.096 · time 0.034 · regime 0.021 · prediction_proxy 0.018 · speed −0.009 · divergence −0.021 |
**IS-IC в 4–5× выше направления (там ~0.08)** — но ⚠️ **геометрический конфаундер: ppr_native ~43% лейбла = детерминированная геометрия пробоя** (реестр §6). Высокий IS-IC/деньги могут = модель выучила геометрию, не эдж. IS-деньги always-on: **orderflow +47.6% WR 44.1%**, intrabar +16.75% WR 38.6% (WR≫направленческих 29% — но IS!). **orderflow на барьерном таргете сразу в топе (0.32)** — в отличие от направления, где был шум. Импульсно-структурные группы ведут (логично для first-hit). → OOS 2026 (22 группы, ИДЁТ) — решающий фильтр геометрии.

### 2026-07-01 — 🧭 РЕШЕНИЯ СЕССИИ + СТАНДАРТ ПАЙПЛАЙНА ОТБОРА ФИЧ (директива пользователя)
1. **Пакет A (НАПРАВЛЕНИЕ continuous) — НА ПАУЗЕ** (НЕ закрыт). Вернёмся позже; пока смотрим, как признаки ведут себя на ДРУГИХ таргетах.
2. **prediction_proxy — отложен для доп.изучения.** combo4 дал OOS↑0.124/деньги+1.37%, но IS↔OOS инверсия (режимно-условно). Пронаблюдать его на других таргетах → аномалия OOS-2026 или устойчивый паттерн; вернуться к детальному разбору позже.
3. **📐 СТАНДАРТ ПАЙПЛАЙНА для комбо (все будущие таргеты):**
   (a) **Мультиколлинеарность + дубликаты** — исключить (corr>0.90 / VIF>10, unsupervised, target-free);
   (b) **Stability / cross-period selection** — фичу/группу брать по устойчивости на НЕСКОЛЬКИХ окнах/периодах, НЕ по одному фиту (анти-оверфит, урок combo3k gap 0.072);
   (c) **PCA — НЕ используем**; (d) **Регуляризация — пока НЕ используем**; (e) остальное по ситуации.
   ⛔ FI-на-всём-train→тест ЗАПРЕЩЁН как отбор (даёт оверфит, доказано combo3k: IS↑0.107/OOS↓0.035). FI допустим лишь внутри nested-CV / как медиана по окнам с отложенной оценкой. Финальный gate — **IS≈OOS (малый gap)**, НЕ высокий IS.
4. **Переход к Пакету B — НАПРАВЛЕНИЕ барьерные.** ⛔ НЕ проверяем `trailing_stop_2rr` и `time_to_tp`. Пайплайн: прогон ВСЕХ групп (включая **orderflow** — требует wiring в движок) → извлечение val-IC → OOS (train2025→test2026) → отбор фич для комбо (пайплайн п.3) → combo прогон → OOS.

--- (детальные записи Пакета A ниже) ---

### 2026-07-01 — ⚡ combo4 (combo3k+prediction_proxy, 50ф): OOS↑0.124 + ПЕРВЫЕ плюсовые деньги OOS, но IS↔OOS ИНВЕРСИЯ = режимно-условно
По запросу (использовать персистентность режима; 13 окон=полгода принято достаточным). combo3k(30) + вся группа prediction_proxy(20 фич consensus/uncertainty/bull_ratio/momentum/flip_rate ×[12,24,48,96]) = 50ф. IS 2025 + OOS 2026:
| набор | фич | IS val-IC | OOS val-IC | OOS деньги |
|---|---|---|---|---|
| volatility (одиночн.) | ~15 | 0.083 | 0.075 | − |
| combo3k (+ichimoku) | 30 | 0.107 | 0.035 | − |
| **combo4 (+prediction_proxy)** | 50 | **0.045** | **0.124** | **+1.37%** (+68 USDT, WR 32.3%, 421 тр) |
**prediction_proxy уронил IS 0.107→0.045, но поднял OOS 0.035→0.124 — ПЕРВЫЕ плюсовые деньги always-on на OOS за всё направление.** Гипотеза пользователя (персистентность режима) на 2026 подтвердилась. ⚠️ НО инверсия **IS 0.045 << OOS 0.124** = флаг: сигнал **режимно-условный**, не стабильный (робастный набор даёт IS≈OOS, как vol 0.083/0.075). 2025 пильный → prox плохо ложится (IS низкий); 2026 H1 трендовый → «тренд продолжится» платит (OOS высокий). Совпадает с leak-аудитом: prox=персистентность тренда, платит КОГДА режим персистентен, промахивается на пиле. Один OOS-период это не различает.
**→ Проверка стабильности (подход №3, anti-overfit): разбить 2025 H1/H2 + 2026 — prox помогает ВЕЗДЕ (эдж) или только в трендовых кусках (регрежим-фильтр, применять через детектор режима).** Money IS всё ещё −9.18% (плюс только OOS = тоже инверсия). Persistence как режим-фильтр — валидное направление (пользователь прав, что «можно использовать»), но через regime-gate, не как стабильный direction-предиктор.

### 2026-07-01 — 🧪 FI-абляция combo3 73→30 фич + ichimoku (combo3k): курирование по IS = ПЕРЕОБУЧЕНИЕ (OOS упал)
По запросу: combo3 (73ф) курирована до 30ф по FI обученной на 2025 модели (top-24 vol+sm+swing из `extract_fi_rank.py` + top-6 ichimoku по FI одиночной ichimoku-модели). FI combo3: волатильность несёт (bb_width_50/realized_vol_60/atr_28/atr_ratio_*), swing (dist_to_low/high_240), smart_money (ob_*/fvg_*); ichimoku FI: chikou_vs_cloud/senkou_a_vs_b/price_to_cloud. Прогон IS 2025 + OOS 2026:
| набор | фич | IS val-IC | OOS val-IC | gap |
|---|---|---|---|---|
| volatility (одиночн.) | ~15 | 0.083 | **0.075** | 0.008 ✅ |
| combo3 (vol+sm+swing) | 73 | 0.080 | 0.050 | 0.030 |
| combo3k (курир.+ichimoku) | 30 | **0.107** | **0.035** | 0.072 ⚠️ |
**Курирование подняло IS 0.080→0.107 (выше vol-одиночки!), но OOS УПАЛ 0.050→0.035** — подпись оверфита (фичи подогнаны под 2025-train, gap IS−OOS раздулся ×9). ichimoku не спас (его OOS-«рост» — шум 13 окон, см. аудит). **Закономерность: чем больше инженерии направления, тем ХУЖЕ OOS (vol 0.075 → combo3 0.050 → combo3k 0.035).** Одиночная `volatility` — OOS-чемпион и единственная IS≈OOS-робастная. Направленческий сигнал не переносится на новый период; volatility — переносится. Деньги always-on: IS −10.1%, OOS −5.67%.

### 2026-07-01 — 🔍 prediction_proxy leak-аудит: утечки НЕТ, рост OOS = персистентность тренда + шум 13 окон
Аудит по запросу (IC вырос на OOS 0.069→0.142 — подозрение на leak). Проверены ВСЕ формулы `fl_prediction_proxy.py`: признаки = rolling-статы (consensus/uncertainty/bull_ratio/momentum/flip_rate) композита 6 индикаторов (RSI/EMA/MACD/ROC/CCI/mom5). Все операции past-only (rolling/ewm/shift+/diff/pct_change); grep по `shift(-`/`center=True`/`bfill`/future — пусто. **Lookahead в коде НЕТ.**
Причина роста IC на OOS (2 артефакта, НЕ эдж): (1) **персистентность тренда** — prediction_proxy = сглаженный momentum/trend-композит («текущее направление»), traj_slope = будущий наклон; в трендовом 2026 H1 коррелируют через автокорреляцию тренда (та же ловушка, что `ema_distance`) — режимная персистентность, не торгуемый эдж. (2) **малая OOS (13 окон)** — на ней «подросли» и ichimoku 0.024→0.076, impulse 0.007→0.040 → OOS-оценки на 13 окнах шумны, 0.142 частично раздут. **Вердикт: не утечка, но и не доверяемый эдж; исключение из combo верно.** ⚠️ Калибрует доверие ко ВСЕМ OOS-числам на 13 окнах (volatility 0.075 подкреплена сильным IS+vol-тезисом, прочие одиночные OOS — с осторожностью).

### 2026-07-01 — ⚠️ ДАННЫЕ ПРОТИВ НАПРАВЛЕНИЯ (решение о закрытии Пакета A — за пользователем, НЕ автоматически): a-priori combo traj_slope < одиночной volatility на OOS
Последняя честная проверка направления (выбор пользователя B, анти-переопт: 3 группы заданы ЗАРАНЕЕ по OOS-робастности, без поиска победителя). Комбинация `traj_slope` на **volatility+smart_money+swing_position** (73 фичи), два прогона IS 2025 + OOS 2026, val-IC:
| набор | фич | IS 2025 | OOS 2026 |
|---|---|---|---|
| volatility (одиночная) | ~15 | 0.083 | **0.075** |
| combo3 (vol+sm+swing) | 73 | 0.080 | **0.050** |
**Комбинация НИЖЕ одиночной volatility на ОБОИХ периодах.** Направленческие группы (smart_money OOS 0.051, swing 0.047 — обе ниже vol 0.075) только разбавили сигнал (73≫25 effective-N). Курирование подтянет к vol-одиночке, но не превысит. **Направленческие группы не несут переносимого эджа сверх волатильности.** Деньги always-on OOS −6.6%.
**4 независимых замера ПРОТИВ направления:** traj_slope OOS-коллапс (§ниже) · forward_sharpe OOS 0.13→0.04/−0.02 · orderflow direction=шум (макс 0.06) · combo direction 0.050 < vol 0.075. → сильный сигнал к VOL-PRIMARY (решение о закрытии Пакета A — за пользователем): ядро `atr_ratio` (Пакет D, IC 0.56–0.65) + компаньоны orderflow-vol (avgtr_z/ib_delta_std/disp_z/ntr_z) + группа volatility; направление — только лёгкий overlay C1∧EMA (Пакет C, DA 0.70).

### 2026-07-01 — 📊 orderflow PER-FEATURE скрин (локально, aggTrades 2024H2–2026): direction=шум, VOLATILITY=робастный эдж
Пользователь (вариант B + «посмотреть отдельные признаки: 4×15м профиль, дисперсии, число сделок»). Данные ЕСТЬ локально (VPS-2 НЕ нужен для скрина): `user-data-ai/data/binance/orderflow/ETHUSDT-{um,spot}-orderflow_aggtrades-1h.feather` + **`ETHUSDT-um-intrabar15m-1h.feather`** (квартили d_q0..3/v/n). ⚠️ На VPS-2 этих данных НЕТ; в движке `v23_dtfl` группа `orderflow` НЕ зарегистрирована (`_FL_MODULES` = 20 без неё), подмешивание of_* — через `OrderflowMixin` (наследование стратегией), intrabar — через `orderflow_intrabar.build`.
Скрипт `analytics/feature_lab/_eth_orderflow_ic.py` (60 признаков через prod-модули, паритет; Spearman IC IN<2026-01 / OOS>=2026-01):
- **Направление (dir24/traj_slope): эджа НЕТ.** Лучший `delta_persist_spot_24` IC 0.061/0.075 (мелкий); остальное <0.05, не переносится. Per-feature подтвердил: ордерфлоу-направление на ETH 1h = шум.
- **ВОЛАТИЛЬНОСТЬ (atr_ratio): СТАБИЛЬНЫЙ OOS-робастный эдж ✅** (знак совпадает IN/OOS): `avgtr_z` 0.102/**0.148** (крупные сделки→рост волы), `disp_z` −0.098/−0.063, `ntr_z_100` −0.089/−0.060, **`ib_delta_std` (4×15м разброс дельты) 0.069/0.095** (рваный внутричасовой поток→рост волы), `vol_z_spot_100` −0.066/−0.063, `avgtr`/`xm_vol_ratio` 0.05–0.06→0.09.
- absret24 — слабее (макс avgtr_z 0.047).
**ВЕРДИКТ:** orderflow «заморочиться СТОИТ», но эдж НЕ направленческий (B как direction-группа данными не подтверждён), а **волатильностный** — 5–6 признаков дают устойчивый OOS-IC 0.06–0.15 на atr_ratio. Кандидат-КОМПАНЬОН к `atr_ratio` (Пакет D), НЕ к traj_slope. Intrabar-идея пользователя (4×15м) подтверждена: `ib_delta_std` робастен на OOS. → Интеграция orderflow в vol-сторону: наследовать OrderflowMixin + добавить intrabar-миксин + scp 3 feather на VPS-2, тестировать как vol-предиктор с atr_ratio.

### 2026-07-01 — ✅ ЧЕСТНЫЙ OOS traj_slope: train(2025)→test окнами 2026 (forward-only) — направление НЕ переносится, кроме volatility
Те же 20 конфигов на `--timerange 20260101-20260623` (данные ETH до 2026-06-23; первые окна 2026 обучаются на конце 2025). val-IC снят `ic_battery_score.py` (13 окон). Сравнение 2025 (train2024→2025) vs 2026 (train2025→2026), пол ≈0.008:
- **РОБАСТНО оба периода:** `volatility` **0.083→0.075** (железо), `prediction_proxy` 0.069→**0.142** (вырос, ⚠️ мета-группа consensus/uncertainty/flip_rate — проверить на утечку), `smart_money` 0.066→0.051, `swing_position` 0.075→0.047.
- **КОЛЛАПС/В МИНУС на 2026:** levels 0.061→0.022, returns 0.060→0.008, macd 0.056→0.013, volume 0.053→0.014, microstructure 0.047→−0.020, multi_timeframe 0.044→−0.003, trend 0.032→−0.018, regime 0.015→−0.059, divergence 0.015→−0.040.
**ВЕРДИКТ:** большинство 2025-IC = in-sample переобучение (OOS-коллапс, как fs, как урок §14). **Направление traj_slope на ETH НЕ переносится — КРОМЕ волатильностного компонента.** `volatility` держит IC на обоих периодах даже для направленного таргета → жёсткое подтверждение **ETH = vol-predictable, direction-weak**: traj_slope «работает» в vol-части, не в чистом направлении.
**→ Фаза комбинаций: брать OOS-РОБАСТНЫЕ группы (volatility+prediction_proxy+smart_money+swing_position), НЕ 2025-топ (levels/returns/macd коллапсировали). Отбор по устойчивости на ОБОИХ периодах = анти-curve-fit. Сначала аудит prediction_proxy на утечку.**

### 2026-07-01 — 🔑 КОРРЕКЦИЯ GATE: деньги always-on = НЕ тест сигнала, gate №1 = val-IC vs shuffle (урок из журнала traj_slope)
Пользователь указал на `PPRFreqAI_1h_ATR_TC_traj_slope.md`: пайплайн там иной — после прогона по фичам смотрят **val-IC (TensorBoard `validation-ic`), НЕ деньги**, т.к. практически все always-on прогоны убыточны; деньги дают **свип порога + PPR-вход** (улучшение Calmar/PF на порядки). §3.4: «IC ≠ деньги, MODEL IC vs shuffle — gate №1». Shuffle-пол traj_slope ≈ 0.008.
**Мой money-греп IC не снимал → вердикты fs/traj по деньгам были НЕВЕРНЫМ gate'ом.** Но конфиги уже писали TensorBoard (`save_backtest_models+activate_tensorboard=true`), поэтому val-IC снят пост-фактум скриптом `scripts/ic_battery_score.py` (docker freqai-freqai, тег `validation-ic`=t0, медиана LAST по 27 окнам) — БЕЗ переобучения.
**val-IC 2025 per-group (ETH-solo, пол 0.008):**
- `forward_sharpe`: strategy_metrics **0.109**, macd_extended 0.098, prediction_proxy 0.087, regime 0.087, returns/smart_money/mtf/momentum ~0.076–0.080, volatility/volume/micro ~0.072; хвост: time/levels 0.028, impulse 0.017, ichimoku 0.004, divergence −0.019. → **сигнал ЕСТЬ у ~12 групп (9–13× пола)**.
- `traj_slope [24,36,48]`: **volatility 0.083**, swing_position 0.075, prediction_proxy 0.069, smart_money 0.066, levels 0.061, returns 0.060, macd 0.056, volume 0.053; НЕГАТИВ: strategy_metrics **−0.032**, speed −0.022, time −0.021.
**3 вывода:** (1) деньги always-on минусят у обоих таргетов по ВСЕМ 20 группам — но это ожидаемо (нет свипа/PPR/ATR-стопа), НЕ приговор сигналу. (2) **strategy_metrics-драйвер мультипарного traj_slope на ETH-solo НЕ воспроизвёлся** (там несущая `sm_ret_kurt_168` инкумбент; FL-группа считает `ret_kurt_72` — §5.3 того журнала, «не та фича»): для traj_slope FL-strategy_metrics даже НЕГАТИВ. (3) **топ-IC у direction-таргетов на ETH — `volatility`** (traj_slope) и strategy_metrics/macd (fs) — снова vol-primary тезис.
**⚠️ Всё это val-IC 2025 IN-SAMPLE.** По fs OOS уже был = 0.04/−0.02 (коллапс, переобуч). По traj_slope OOS НЕ мерян → обязательный след. шаг перед любым выводом «сигнал есть». Money-судейство — только после свип-порога + PPR-вход (фаза 5 §4).
**Комбинации групп (важно, пользователь):** таблицы выше — ОДИНОЧНЫЕ группы. Комбинация может быть выше. Факт: fs-пилот (6 групп trend/vol/volume/momentum/regime/returns вместе) = val-IC **0.100** > лучшей одиночной из них (regime 0.087) = +15%. НО ниже общей лучшей одиночной (strategy_metrics 0.109). ⚠️ Оговорка journal traj_slope §4 (effective-N): объединение ВСЕХ групп раздувает фичи >25 → IC ПАДАЕТ (F3 все группы ~140–231 фич = 0.105 vs курированный fc27 0.116). Правильно = **курированная комбинация ТОП-групп + feature_keep top-permutation, НЕ все 20 групп**.
⛔ **АНТИ-ПЕРЕОПТИМИЗАЦИЯ (поправка пользователя):** НЕ перебирать комбинации и брать «лучшую на 2025» → потом OOS (это подгонка под OOS). Правильно: выбрать **3–4 перспективные группы ЗАРАНЕЕ по тезису+OOS-робастности** (volatility[тезис+робаст], smart_money, swing_position; prediction_proxy — после leak-аудита) и проверить ИМЕННО их на обоих периодах. Одна комбинация, не поиск победителя.
→ Дальше — ЧЕСТНЫЙ OOS (walk-forward ТОЛЬКО вперёд; поправка пользователя): текущий 2025-прогон = train(конец 2024)→test окнами 2025 (это и есть val-IC 0.083). Нужен второй период: **train(2025)→test окнами 2026** = те же конфиги на `--timerange 20260101-20260701` (первые окна 2026 обучаются на конце 2025). Сравнить val-IC 2025 vs 2026 по лучшим группам. ⛔ НЕ «train2025→test2024» (предсказание прошлого = бессмысленно). Если IC переносится на 2026 — money-фаза (свип порога + PPR-вход + ATR-стоп, НЕ always-on); иначе direction закрыт → разворот к vol-primary (`atr_ratio`, Пакет D).
⚠️ Поправка №2: FreqAI обучает ОТДЕЛЬНУЮ модель на пару (`sub-train-ETH_*`) — ETH solo и в мультипарном ките видит ОДНИ данные ETH, перекрёстного обучения НЕТ. Разрыв val-IC (мультипар ETH 0.14–0.22 vs solo 0.083) — от КУРИРОВАННОГО набора фич (fc27_rk с `sm_ret_kurt_168`), НЕ от объёма данных.

### 2026-07-01 — PROD standalone-абляция `forward_sharpe` (20 групп, VPS-2, 2025): деньги always-on ✗ (IC-переоценка выше)
Каждая группа = отдельный конфиг, 1 группа × все её фичи (`feature_keep=[]`), always_on ML-only, H12, 2025 in-sample. Раннер `run_ablation_fs.sh` → `eth_ablation_fs.txt`.
**Итог: 19 из 20 групп УБЫТОЧНЫ. WR по всем 27–32% (< 50% = хуже случайного).** Единственный «плюс» — `speed` +1.48% (+74 USDT, WR 32%, DD 11.94%) = тривиальный шум ниже значимости, не торгуемо.
- Топ (наименьший убыток): macd_extended −0.55%, smart_money −3.2%, ichimoku −3.3%, prediction_proxy −4.6%, impulse −4.6%.
- Дно: strategy_metrics −28.2%, microstructure −25.2%, multi_timeframe −21.6%, volatility −16.2%, levels −15.0%.
- Медиана ≈ −7%. Ни одна группа не «спасает» направление.
**Вывод:** production FreqAI на `forward_sharpe` ПОЛНОСТЬЮ СОГЛАСУЕТСЯ со скринингом (шум). Правило пользователя «если prod ≠ скрин → доверяем prod» проверено: **prod = скрин**, доверие к скринингу для direction-таргетов подтверждено. Пакет A `forward_sharpe` ЗАКРЫТ ✗ и в prod.
→ Далее: `multi_trajectory` тем же standalone-прогоном (2-й direction-таргет из директивы Пакета A), затем сверка. Ожидание по скрину — тоже шум; если prod подтвердит на обоих direction-таргетах, разворот к vol-primary (Пакет D `atr_ratio`) как ядру, direction — только overlay C1∧EMA (Пакет C/F).

### 2026-07-01 — PROD-валидация Пакета A (VPS-2): pipeline РАБОТАЕТ, pilot forward_sharpe убыточен
Настройка prod-пути: маунт VPS-2 = `/root/freqtrade-ai/{configs,strategies,data}` напрямую (НЕ через user_data/); backtesting требует `--freqaimodel XGBoostRegressorMultiTarget` флагом; **always_on = `use_ppr_gate:false`** (v18 no-gate вход по &-fwd_sharpe порогу). Генератор `analytics/gen_eth_ablation.py` (v23_dtfl, fl_groups, feature_keep=[] = все фичи, ETH-solo).
- **Pilot `forward_sharpe`** (6 групп trend/vol/volume/momentum/regime/returns, always_on, H12, 2025, min_sharpe 0.05): 1421 сделок, **Tot −8.7% / −435 USDT, WR 29%, DD 14.14%**. WR 29% < 50% = хуже случайного → forward_sharpe в prod УБЫТОЧЕН, СОГЛАСУЕТСЯ со скрином (шум). Pipeline подтверждён end-to-end.
- → standalone group-ablation (20 групп по одной) для forward_sharpe.

### 2026-07-01 — 🔑 НАХОДКА: lab↔prod feature-код РАСХОДИТСЯ (архитектурный долг)
Перед production-валидацией Пакета A: лаборатория (`analytics/feature_lab/features/*.py`, где ОТБИРАЮТ фичи) и production (`user-data-ai/strategies/fl_*.py`, где ТОРГУЕТ v23_dtfl) — ДВА параллельных дубликата feature-кода, поддерживаются раздельно → разошлись. Из 22 модулей: **14 идентичны, 6 разошлись, 4 нет в prod** (derivatives/hmm/orderflow_intrabar/inter_pair).
- **Вероятная доп-причина проблематики проекта:** часть lab-сигнала физически НЕ воспроизводится в prod (разный код фич).
- Природа расхождений: `multi_timeframe`/`volatility`/`time_features` — только docstring (логика та же, не трогать); `orderflow`(94)/`divergence` — **prod НОВЕЕ** (обработка #30, guard — не трогать); `trend`/`volume` — **lab новее** (мои нормировки macd÷close / obv-zscore) → синхронизировал в fl_trend/fl_volume.
- **Правило на будущее:** правка фичи → синхронизировать ОБА (`features/` + `fl_`) + сменить identifier + переобучить. Раскат fl_trend/fl_volume на VPS-2.

### 2026-07-01 — Обработка признаков: доработка нормировки (вариант 1, точечно)
Аудит `feature_lab/features` (вопрос пользователя): большинство модулей нормируют ВНУТРИ (÷ATR/÷close/z-score/clip) — применяется и в скринах (без стратегии; MinMax FreqAI в скринах НЕ работает). Точечно сырые нестационарные найдены и исправлены:
- `trend.py`: MACD/hist/signal → ÷close + clip (были в ед. цены → нестационарны на OOS). Стало ±0.04–0.07.
- `volume.py`: голый кумулятивный OBV → `obv_zscore_100` (rolling z-score, clip ±4); obv_change clip ±5.
Пакет A НЕ перепрогоняю (obv/macd = 2/18 не-доминирующих, вывод «шум на OOS» устойчив). Далее признаки чистые. ⚠️ Кандидат на доп-проверку: `macd_extended` (divide=0 — возможны сырые MACD-производные).

### 2026-07-01 — Пакет A (направление-соло): ВЕРДИКТ ✗ + урок «FL MODEL_LAB лжёт без OOS»
По просьбе — проверить forward_sharpe и multi_trajectory полным циклом (FL широкий 22 группы + orderflow + spot → отбор → обучение → OOS), несмотря на скрин.
- Оба получили FL-вердикт **MODEL_LAB** (forward_sharpe top_perm 0.040/18ф; multi_traj 0.118/14ф) и ненулевой val-IC 2025 (0.133 / 0.064).
- **OOS-перенос (train2025→2024/2026) развенчал оба:** in-sample IC 0.83–0.85 (переобучение) → OOS IC 0.01–0.04, DA_sig 0.49–0.52 (шум). Отобранные фичи почти все волатильностные (realized_vol/vov/max_dd/atr_pct) — модель училась на волатильности, не направлении.
- **🔑 УРОК (для ВСЕХ пакетов):** Feature Lab MODEL_LAB + validation-IC 2025 (TSCV) НЕ гарантируют сигнал — обманывают in-sample-переобучением. ТОЛЬКО OOS-перенос на 2024+2026 даёт правду. Каждый таргет пакета гнать через OOS.
- **ВЕРДИКТ Пакет A:** направление-соло (forward-return / trajectory / EMA-distance) на ETH = ✗ мёртв. Живое направление только структурное — Пакет B (`ppr_native_structural` ✅) и Пакет C (`C1∧EMA` overlay ✅). → следующий пакет.

### 2026-06-30 — Фаза 0: данные + журнал
- Докачаны ETH `1h`+`4h` futures (+mark/funding) с 2024-01-01 до 2026-06-30 в `user-data-ai` (`--prepend` для начала 1h).
- Целостность 1h: 21878 баров, 0 разрывов >1ч, 0 дублей, dtype `datetime64[ms, UTC]` (⚠️ #31 — при merge_asof aux на обучении коэрсить dtype).
- Orderflow ETH (perp+spot+intrabar15m) есть с 2024-07-01 — хватит для feature-фазы train-2025/OOS-2026; начало 2024 для orderflow докачать при необходимости.
- Журнал заведён.

### 2026-06-30 — Фаза 1а: naive-IC скрин 35 таргетов на ETH 1h (2025), скрипт `_eth_solo_screen.py`
**Вывод: naive-IC НЕ годится для отбора direction-таргетов на ETH 1h** (подтвердил урок агента 05):
- Высокие naive — артефакты, НЕ сигнал:
  - `signed_abs_return` IC 0.725 → `sign(ref)==sign(tgt)` в **100%** = тавтология знака (reference повторяет таргет), IC невалиден;
  - `ema_slope_angle` 0.638 при `autocorr(lag1)=0.996` = пересглажен (артефакт T02, model был 0.47);
  - сюда же высокие ema_distance/ema_combined/ppr_native (0.35–0.48) — проверять MODEL IC, не верить naive.
- Реальные direction-кандидаты naive-СЛЕПЫ (внизу списка): `forward_sharpe` −0.04 (sign_match 0.47=шум), `price_trajectory` slope −0.05, `log_return` −0.04, `multi_trajectory` −0.03. На мультипарных их MODEL IC = 0.13–0.18 → проверить на ETH.
- **Волатильность ETH предсказуема (naive валиден — автокорреляция реальна):** `bb_width_change` 0.56, `realized_vol_ratio` 0.53, `atr_ratio` 0.50, `parkinson_natr` 0.39, `abs_return` 0.13, `volume_regime_shift` 0.17 → сильные T2-гейт кандидаты. `funding_rate_forecast` 0.59 — артефакт вычитания персистентного ряда (T19 ARCHIVE), исключить.
- **Решение:** primary-отбор только через MODEL IC vs shuffle-пол (Фаза 1б). T2-пул для гейта — волатильностные выше.

### 2026-06-30 — Фаза 1б: MODEL IC + directional check (XGB TSCV5 gap=24, 275 фич OHLCV)
Скрипты: `_eth_model_ic.py` (MODEL IC vs shuffle), `_eth_dir_check.py` (IC vs торговый эдж).
- **traj_slope на ETH МЁРТВ:** `price_trajectory` slope/mono/h24 ВСЕ ✗ noise (IC≤0) — на альтах несущий, на ETH нет. `multi_trajectory`/`forward_efficiency` тоже шум.
- **«Высокий IC» развенчан как тривиальность:** `signed_abs_return` IC 0.74 → `triv_sign=0.91` (знак=sign(close−EMA50)), `IC_trivpos=0.70` → персистентность режима, НЕ эдж. `ema_distance` 0.12 — наполовину тривиальна.
- **forward_sharpe/sortino/log_return — ШУМ** на ETH 1h (DA_sig≈0.51, IC≈0 на полном OOS; медиана фолдов в MODEL IC их завысила до 0.06). Классический direction-арсенал проекта на ETH 1h не работает.
- **Единственная зацепка — `ppr_native_structural`** (структурный triple-barrier, C1-барьеры): IC 0.38, DA_sig 0.76, `triv_sign 0.22` (знак НЕ тривиален), `IC_trivpos 0.09`. Lookahead чистый (reference past-only). Проверяется баланс классов (бычий 2025) + перенос на OOS-2024/2026 — `_eth_ppr_check.py`.
- `atr_ratio` IC 0.58 (T2-волатильность) — подтверждён.
- **Если ppr_native_structural не переносится на OOS → развилка:** 4h-direction ИЛИ волатильностно-режимная стратегия (волатильность ETH предсказуема устойчиво).

### 2026-06-30 — Фаза 1в/г: ppr_native_structural разобран (баланс/OOS/lookahead/геометрия)
Скрипты: `_eth_ppr_check`, `_eth_ppr_lookahead`, `_eth_ppr_geom`, `_eth_ppr_horizon`.
- **Баланс 2025:** +1=19.4%, −1=19.1%, 0=61.5% — DA не от перекоса (majority≈0.50).
- **OOS-перенос** (train2025→тест): 2024 IC 0.40/DA 0.78; 2026 IC 0.38/DA 0.74 — оба независимых периода.
- **Lookahead ЧИСТ:** топ-importance = past-only momentum (`impulse__ema3_dist`, `microstructure__direction`, `roc_2`), top1/top2=1.62. Голый `reference` (C1-позиция) DA 0.816 БЬЁТ full-модель 0.745 → сигнал структурный, ML не добавляет.
- **🔑 Геометрия пробоя (решающий тест):** ~43% баров (close ВНЕ C1) — метка детерминирована (breakout_up→всегда +1, down→−1; edge 0.000) = артефакт мгновенного SL, раздувал сырой DA. **ВНУТРИ C1 (~57%, оба барьера живы): DA 0.66–0.70, edge +0.12(2026)/+0.19(2024), классы 50/50 → РЕАЛЬНЫЙ направленный эдж, устойчив на обоих OOS.**
- **ВЫВОД Ф1:** на ETH 1h direction ЕСТЬ, но скромный (DA~0.66 OOS на чистых барах) и структурный (momentum: позиция close в C1), НЕ ML. Классический арсенал (traj_slope/fwd_sharpe/log_return) мёртв. T2 = atr_ratio (IC 0.58). Для торговли: пробойные бары = геометрия (исключать/обрабатывать отдельно), вход inside C1.
- Открыто (Фаза 1д): оптимальный горизонт (свип идёт) + проверить 4h-direction (orderflow намекал 4h сильнее 1h).

### 2026-06-30 — Фаза 1е: 4h direction РАЗВЕНЧАН на OOS → разворот к VOLATILITY-PRIMARY, скрипт `_eth_dir_oos`
- 4h MODEL IC «оживание» (forward_sortino 0.22 / sharpe 0.14 / log_return 0.13) = АРТЕФАКТ median-фолдов + переобучения на малой 4h-выборке (2196 баров). Честный train2025→OOS: in-sample IC **0.99(!)**, но OOS-2024/2026 edge ОТРИЦАТЕЛЬНЫЙ (DA ниже majority). **Идея HTF→1h на forward_* — без фундамента.** (3-е подтверждение in-sample≠OOS.)
- Устойчиво OOS на ОБОИХ ТФ: **`atr_ratio` (vol) IC 0.56(24)/0.65(26) железно** (на 2026 сильнее 2025); `ppr_native_structural` edge +0.24(24)/+0.15(26) — структурный momentum+геометрия, скромно.
- **🔑 ВЫВОД (жёстко: OOS×2 × ТФ×2): ETH = volatility-predictable, direction-weak.** Разворот к **VOLATILITY-PRIMARY**: главное предсказание = vol (надёжно), direction = простой overlay (C1-momentum/breakout), НЕ forward-return ML (мираж).
- Варианты vol-primary: (C) vol-gated direction; (B) vol-breakout; (D) mean-reversion после vol-спайка. Резерв direction-overlay (непроверено): mean-reversion fade, orderflow CVD, extrema (чинить).

### 2026-06-30 — Фаза 1ж: direction-overlay расширен → C1 ∧ EMA-режим (DA 0.70 OOS-стабильно), скрипт `_eth_dir_overlay`
Горизонт трейда зафиксирован **8–12h**. Barrier-таргет ppr_native_structural H=8/12, только inside-C1, DA направления, OOS 2024/2026.
- **Single-предикторы:** `C1_pos` лучший (DA 0.66–0.69); `range_pos_3/6` (0.58–0.63), `roc_4/8` импульс (0.55–0.57), `ema9_21`/`close_ema20` (0.52–0.57) — слабее. **Чистый импульс/EMA-тренд на ETH слабы поодиночке.**
- **🔑 ПОДТВЕРЖДЁННЫЙ вход (согласие знаков) — лучше И стабильнее:**
  - **`C1 ∧ ema9_21`: DA 0.705/0.705 (H=8), 0.711/0.694 (H=12), cov 52% — ~0.70 на ОБОИХ OOS** (vs C1-один 0.66, нестабильный). EMA-confirm +4–5пп И выровнял периоды.
  - `C1 ∧ roc4`: 0.70/0.68, cov 62%. Тройной `C1∧roc4∧ema`: 0.71/0.705, cov 37% (точнее, реже).
- **ВЫВОД:** direction-overlay = **C1-position, подтверждённый EMA-режимом** (DA ~0.70, H=8–12, OOS-устойчиво). Идея пользователя про confirm-режим подтвердилась: single импульс/EMA слабы, но как ФИЛЬТР поверх C1 поднимают и стабилизируют. H=8 чуть стабильнее H=12 на 2026.
- Далее: vol-conditional (DA при atr_ratio-расширении ↑?) — ядро vol-primary связки.

### 2026-06-30 — Фаза 1д: horizon-свип ppr_native_structural (честный inside-C1), скрипт `_eth_ppr_horizon`
- Горизонт влияет, но inside-C1 эдж ПОЛОГИЙ по H=24–48 (edge24 +0.12→+0.13 растёт с H; edge26 +0.025→+0.035; H=16 провал на 2026). Короткие H=8–12 слабее на 2026. Оптимум ~H=36–48.
- **🔑 ML переобучается:** inside-C1 эдж обученной модели на OOS-2026 слабый (+0.02–0.03, DA~0.57), а голый `reference` C1-позиция давал +0.123 (DA 0.66). Простая структурная фича > ML на OOS. И эдж 2026 (+0.12) вдвое слабее 2024 (+0.19) — momentum ETH нестабилен по периодам.
- **Острая развилка:** чистого 1h-direction (DA 0.57–0.66) может не хватить на PF>1.5. Проверяю 4h-direction (`_eth_model_ic 4h`) перед решением primary+ТФ. Кандидаты исхода: (а) 4h-direction сильнее → primary на 4h; (б) волатильностно-режимная стратегия (atr_ratio IC 0.58) + слабый direction-гейт; (в) C1-momentum inside как простой не-ML primary на 1h.
