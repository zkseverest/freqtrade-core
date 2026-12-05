# Полный индекс `.md`-файлов и исследований на `45.67.57.74`

## 1. Общая статистика

Всего из бэкапа восстановлено и размещено на диске `/root/freqtrade-ai/` и `/root/scripts/` **4 277 `.md`-файлов** (включая 763 `.md`-сводки объёмом 14.3 МБ, дополнительно извлечённые из архивной папки `runs/`):

| Категория | Кол-во файлов | Где расположены на `45.67.57.74` | Назначение |
| :--- | :---: | :--- | :--- |
| **1. Авторские журналы стратегий, методология и документация лабораторий** | **63** | `/root/freqtrade-ai/strategies/*.md`, `analytics/feature_lab/*.md`, `analytics/target_lab/*.md`, `analytics/reports/*.md`, `data/indices*/*.md` | Главные исследовательские дневники, паспорта гипотез, выводы OOS-тестов, правила лабораторий и аудиты признаков |
| **2. Сводные таблицы и отчёты осенних кампаний (август – октябрь 2026)** | **407** | `/root/freqtrade-ai/research/grid_range/out/*.md`, `/root/freqtrade-ai/runs/{crypto_index,ltf_exit,extrema,stk2}/*.md` | Многолетние сводные таблицы по Crypto Index, 15m LTF-выходам, решёткам Grid-Range v5, Extrema цикл 3 и MACross |
| **3. Автоматические отчёты одиночных прогонов (`report.md`) и тех. копии `README`** | **3 807** | `analytics/runs/{feature_lab,grid_range,target_lab,m2h}/*`, `analytics/target_lab/runs/*` | Автоматически сгенерированные паспорта единичных прогонов скрининга таргетов и отбора признаков по парам |
| **ИТОГО** | **4 277** | `/root/freqtrade-ai/` + `/root/scripts/` | Все текстовые материалы бэкапа доступны на диске |

> [!NOTE]
> Осенние расчётные таблицы на сервере прямо ссылаются на верхнеуровневые журналы августа–октября (`Crypto_Index_Research.md`, `Crypto_Index_v2_2026-10.md`, `MACrossFreqAI_4h_ETH_Part2.md`), которые велись через Claude Code в вашем GitHub-репозитории / локальном рабочем каталоге — они дополнят этот индекс после подключения GitHub.

---

## 2. Лаборатории, архитектура признаков и индексов (`analytics/` и `data/`)

| Дата | Объём | Путь на сервере | Содержание документа |
| :---: | :---: | :--- | :--- |
| `2026-10-27` | 111 стр. | `/root/freqtrade-ai/data/indices/idx_build.md` *(+ копия в `indices_cut/`)* | **Межпарные индексы (`inter_pair_indices`)**: паспорт сборки сетки 1h (2020-12 — 2026-10, 51 606 ч), 105 общих колонок и 288 признаков «пара против MAJ» для 36 пар. |
| `2026-08-10` | 197 стр. | `/root/freqtrade-ai/analytics/signals/README.md` *(+ 5 копий в снепшотах)* | **Библиотека сигнальных масок**: единый контракт торговых сигналов для Target Lab, Feature Lab и стратегий FreqAI; правила против утечки маски в `set_freqai_targets`. |
| `2026-07-10` | 211 стр. | `/root/freqtrade-ai/analytics/feature_lab/FEATURE_NATURE_AUDIT_2026-07.md` | **Супервайзерский аудит природы признаков Feature Lab**: проверка всех 26 групп признаков на способность предсказывать направление и итоги ветки `FeatureSources`. |
| `2026-07-03` | 130 стр. | `/root/freqtrade-ai/analytics/feature_lab/FEATURE_SETS.md` | **Реестр фиксированных наборов признаков**: готовые переиспользуемые наборы (`FS-ST-тренд-v1` 18 фич, `FS-DT-тренд-v1` 28 фич, a-priori комбо-реестр `ETH-solo`). |
| `2026-06-19` | 120 стр. | `/root/freqtrade-ai/analytics/feature_lab/FL_NORMALIZATION_STUDY.md` | **Доменная нормировка в Feature Lab**: перевод признаков на нормировку внутри модуля (`÷ATR`, `÷close`, `clip`, `fillna`) и совместимость с `MinMax`. |
| `2026-06-17` | 61 стр. | `/root/freqtrade-ai/analytics/feature_lab/INCUMBENT_REGISTRY.md` | **Реестр инкумбент-признаков F0**: описание 16 базовых признаков `feature_keep` и правила их миграции в Feature Lab. |
| `2026-06-12` | 199 стр. | `/root/freqtrade-ai/analytics/feature_lab/HMM_FEATURES.md` | **HMM-признаки скрытых режимов рынка**: скрининг-кампания и последующий аудит, выявивший утечку в первичном lift. |
| `2026-05-19` | 101 стр. | `/root/freqtrade-ai/analytics/feature_lab/HOW_TO_USE.md` | **Инструкция по Feature Lab**: workflow отбора ортогонального набора фич под валидированный таргет, чтение вердиктов и диагностика `REWORK`. |
| `2026-05-18` | 71 стр. | `/root/freqtrade-ai/analytics/target_lab/HOW_TO_USE.md` | **Инструкция по Target Lab**: проверка гипотез таргетов за 10 минут, интерпретация IC / Oracle Sharpe / Stability. |
| `2026-05-16` | 118 стр. | `/root/freqtrade-ai/analytics/ml_quality_v8_struct/REPORT.md` *(и `v9_sw5x/REPORT.md`)* | **Отчёты ML Quality (`v8_struct` и `v9_sw5x`)**: сводка AUC и `Precision@K` на 271 560 PPR-барах (2025 г.). |
| `2026-03-04` | 257 стр. | `/root/freqtrade-ai/analytics/reports/freqtrade_strategies_review.md` | **Обзор стратегий `freqtrade-strategies`**: сравнение логики входов, типов стоп-лоссов и базовых бэктестов. |
| `2026-03-03` | 306 стр. | `/root/freqtrade-ai/analytics/reports/LOSING_TRADES_ANALYSIS_2026-03-03.md` | **Анализ убыточных сделок `OutsideBarStrategy_v2_ADX_Volume`**: разрез убытков по парам, причинам закрытия, `long vs short` и длительности. |
| `2026-05-23` | 95 стр. | `/root/scripts/README.md` | **Скрипты пакетных сессий VPS-2**: оркестрация длинных прогонов, формат `state.json` и `resume` после сбоев. |

---

## 3. Авторские журналы стратегий (`/root/freqtrade-ai/strategies/`)

### 3.1. Семейство `ETH Solo`, `Orderflow` и `Ichimoku` (июнь – июль 2026)

| Дата | Объём | Файл в `/root/freqtrade-ai/strategies/` | Описание исследования |
| :---: | :---: | :--- | :--- |
| `2026-07-04` | 942 стр. (94 КБ) | `IchimokuFreqAI_4h_ETH.md` | Классический Ишимоку (PA-гейт) + FreqAI XGBoost double-target на 4h с обязательным OOS-гейтом 2026 H1. |
| `2026-07-03` | 936 стр. (175 КБ) | `ETH_Solo_Research.md` | **Флагманский журнал ETH-perp SOLO**: поиск робастной однопарной стратегии на `ETH/USDT:USDT` (1h) с PF > 1.5 на 2025 и OOS 2026. |
| `2026-07-03` | 168 стр. (17 КБ) | `ETH_Breakout_Strategy.md` | Ветка пробоя/продолжения на ETH (выделена из `ppr_native_structural` в `ETH_Solo_Research`). |
| `2026-07-03` | 133 стр. (18 КБ) | `ETH_Extrema_Strategy.md` | Ветка возврата к среднему `Extrema Mean-Reversion` на ETH и money-каркас `exd-combo`. |
| `2026-07-03` | 59 стр. (7 КБ) | `ETH_MRFade_Strategy.md` | Фейд `C1 ∧ EMA` в режиме предсказанного сжатия волатильности (`vol-conditional DA`). |
| `2026-06-30` | 255 стр. (22 КБ) | `ETH_Orderflow_Microstructure_Research.md` | Признаки ордерфлоу и микроструктуры из тиковой ленты `aggTrades` Binance (перп + спот ETH). |

### 3.2. Портфельные аудиты Dry-Run

| Дата | Объём | Путь | Описание исследования |
| :---: | :---: | :--- | :--- |
| `2026-07-05` | 336 стр. (36 КБ) | `/root/freqtrade-ai/strategies/DryRun_Portfolio_Investigation_2026-07.md` | Системное расследование просадок портфеля запущенных dry-run ботов: реестр инстансов, сверка live vs backtest, фазы диагностики. |
| `2026-07-05` | 59 стр. (15 КБ) | `/root/freqtrade-ai/investigation_progress.md` | Оперативный лог контрольных бэктестов по `bot1..bot22` в рамках портфельного аудита. |

### 3.3. Линия `PPRFreqAI` — Trend-Continuation (`TC`) и Meta-Cascade (`MC`) (июнь 2026)

| Дата | Объём | Файл в `/root/freqtrade-ai/strategies/` | Описание исследования |
| :---: | :---: | :--- | :--- |
| `2026-06-30` | 703 стр. (74 КБ) | `PPRFreqAI_1h_ATR_TC_traj_short.md` | Короткогоризонтная траектория `traj_short` `[8, 16, 24]` под тайм-экзит ~24h (ортогональность и OOS). |
| `2026-06-26` | 519 стр. (58 КБ) | `PPRFreqAI_1h_ATR_TC_ema_slope_angle.md` | Переисследование конфигураций **S1** (одиночный) и **D3** (`ema_slope_angle × atr_ratio`). |
| `2026-06-26` | 195 стр. (20 КБ) | `PPRFreqAI_1h_ATR_TC_traj_mono.md` | Переисследование одиночной конфигурации **S3** с таргетом монотонности траектории `traj_mono`. |
| `2026-06-25` | 765 стр. (81 КБ) | `PPRFreqAI_1h_ATR_TC_fwd_sharpe.md` | Двойные конфигурации **D1** (`× regime_persistence`) и **D2** (`× sign_flip_rate`) на чистых фичах Feature Lab. |
| `2026-06-24` | 575 стр. (58 КБ) | `PPRFreqAI_1h_ATR_MC_traj_slope.md` | **Meta-Cascade (Путь A)**: двухмодельный каскад по Lopez de Prado (`traj_slope` + мета-модель фильтрации). |
| `2026-06-23` | 1 845 стр. (143 КБ) | `PPRFreqAI_1h_ATR_TC_traj_slope.md` | **Крупнейший журнал серии TC**: полное исследование конфигураций **S4** (`traj_slope`) и **D5** (`traj_slope × regime_persistence`). |
| `2026-06-16` | 834 стр. (84 КБ) | `PPRFreqAI_1h_ATR_TC.md` | Базовый архитектурный журнал рукава `Trend-Continuation` («давать прибыли течь») как диверсификатора к `DT-A`. |
| `2026-06-16` | 131 стр. (12 КБ) | `PPRFreqAI_1h_ATR_TC_signed_abs_return.md` | Конфигурации **S2** и **D4** (`signed_abs_return × excursion_mfe`). |

### 3.4. Линия `PPRFreqAI` — Double-Target (`DT`) и диагностическая батарея `v19` (июнь 2026)

| Дата | Объём | Файл в `/root/freqtrade-ai/strategies/` | Описание исследования |
| :---: | :---: | :--- | :--- |
| `2026-06-17` | 491 стр. (46 КБ) | `PPRFreqAI_1h_ATR_DT_A.md` | Двойной таргет **DT-A** (`fwd_sharpe × atr_ratio`) — топ-конфигурации 2025 г. и правила отбора. |
| `2026-06-14` | 241 стр. (28 КБ) | `PPRFreqAI_1h_ATR_DT_D.md` | Двойной таргет **DT-D** (`fwd_sharpe × bb_width_change`, сжатие → расширение полос Боллинджера). |
| `2026-06-13` | 353 стр. (34 КБ) | `PPRFreqAI_1h_ATR_DT.md` | Головной журнал ортогональной двухтаргетной архитектуры (`DT-C`: `fwd_sharpe × abs_return` и линейка `T2`). |
| `2026-06-13` | 320 стр. (36 КБ) | `PPRFreqAI_1h_ATR_DT_B.md` | Двойной таргет **DT-B** (`fwd_sharpe × extrema_smoothed`). |
| `2026-06-13` | 79 стр. (9 КБ) | `PPRFreqAI_1h_ATR_DT_B2.md` | Проверка мульти-скейл входа и `extrema`-выхода (3-таргетная модель `DT-B2`). |
| `2026-06-12` | 652 стр. (60 КБ) | `PPRFreqAI_1h_ATR_v19_diag_battery.md` | **Диагностическая батарея «4 сигнатуры»**: методика быстрой отбраковки слабых моделей и конфаундера порога. |
| `2026-06-11` | 1 406 стр. (146 КБ) | `PPRFreqAI_1h_ATR_v19_research.md` | Масштабный свип 42 прогонов параметров XGBoost и конвейера FreqAI, проверка утечек `pred_vs_outcome`. |

### 3.5. Ранние и альтернативные стратегии (`PPR v1–v17`, `Extrema`, `Pullback`, `PinBar`, `OBS`, `PACombo`, `ORB`)

| Дата | Объём | Файл в `/root/freqtrade-ai/strategies/` | Описание исследования |
| :---: | :---: | :--- | :--- |
| `2026-06-23` | 96 стр. (7 КБ) | `MAPullbackFreqAI_1h.md` | Трендследящий ML-вход на откате к `EMA50` (не-PPR) с ATR/SuperTrend выходом. |
| `2026-06-09` | 889 стр. (85 КБ) | `PPRFreqAI_1h_ATR_v17.md` | Переход на чистый `Sharpe-trigger` цикл (`&-fwd_sharpe`). |
| `2026-06-04` | 325 стр. (28 КБ) | `PPRFreqAI_1h_ATR_v16.md` | Двухтаргетная матрица `TP/SL First-Hit + Forward Sharpe`. |
| `2026-06-03` | 311 стр. (23 КБ) | `PPRFreqAI_1h_ATR_v15.md` | Сравнение одиночного таргета `v9` и 3-таргетного `v11b` на 17 парах + per-pair Feature Importance. |
| `2026-06-02` | 279 стр. (21 КБ) | `PPRFreqAI_1h_ATR_v14.md` | Матрица `v14` (7 ранов на VPS-2) по группам признаков. |
| `2026-05-31` | 366 стр. (28 КБ) | `PPRFreqAI_1h_ATR_v13.md` | Устранение lookahead bias (Ошибка #21) и переход горизонта `N=12 → N=24`. |
| `2026-05-28` | 451 стр. (39 КБ) | `ExtremaFreqAI_1h.md` | Разворотный регрессор на `extrema_smoothed` (полный цикл `Target Lab → Feature Lab → FX/CT/MR`). |
| `2026-05-22` | 1 459 стр. (88 КБ) | `PPRFreqAI_1h_ATR.md` | Базовый многонедельный журнал `PPRFreqAI_1h_ATR` (`v1 → v8_struct`) на 31 perp-паре Binance. |
| `2026-05-13` | 158 стр. (8 КБ) | `PPRFreqAI_1h_EMA_v2.md` | Семейство `EMA-deviation` таргетов (`V1–V6`) и тесты Early Stopping. |
| `2026-05-07` | 705 стр. (40 КБ) | `PPRFreqAI_v5_M_T4_L2_C10.md` | Добавление 4 новых классов признаков и анализ мультиколлинеарности на ~106 фичах. |
| `2026-05-07` | 337 стр. (17 КБ) | `PPRFreqAI_4h_Research.md` | Исследование PPR + XGBoost на 4h, lookahead audit и shuffle test. |
| `2026-05-06` | 299 стр. (15 КБ) | `PPR_050526.md` | План мультитаймфреймовой оптимизации PPR (Supertrend выход, паттерн на 2h/4h + ML на 1h). |
| `2026-05-04` | 1 326 стр. (67 КБ) | `PPRFreqAI.md` | Корневой журнал семейства `PPRFreqAI` (база `PPRStrategy_v00`, версии, таргеты и гиперпараметры). |
| `2026-04-21` | 1 174 стр. (62 КБ) | `PinBarFreqAI.md` | Журнал семейства `PinBar + FreqAI T4 Multi-Horizon` (`v0..v2_1`, двухфазный Supertrend). |
| `2026-04-16` | 201 стр. (9 КБ) | `OBSFreqAI_v1.md` | Паттерн `Outside Bar` + FreqAI T4 ML-фильтр (1h, 13 фьючерсных пар). |
| `2026-04-14` | 222 стр. (12 КБ) | `PAComboFreqAI_v1.md` | Комбинация 4 PA-паттернов (`PinBar`, `OBS`, `PPR`, `IBS`) + ML-фильтр на 31 паре с плечом ×10. |
| `2026-03-26` | 402 стр. (20 КБ) | `ORBFreqAIStrategy.md` | Пробой диапазона открытия US-сессии (`Opening Range Breakout`, 1m, 9:30 ET) + фильтр FreqAI (`v5`). |
| `2026-03-17` | 109 стр. (6 КБ) | `ORBFreqAIStrategy_v6.md` | Модификация `ORB v6` с таргетом минимального убытка `&-min_loss` за 120 минутных баров. |
| `2026-03-16` | 642 стр. (33 КБ) | `FreqAIReturn1m.md` | Регрессор доходности на 1m (горизонт 60 свечей, годовые тесты на SOL). |

---

## 4. Сводные таблицы и аналитика осенних кампаний (август – октябрь 2026)

Все эти сводные `.md`-таблицы также находятся на диске `45.67.57.74`:

1. **Crypto Index Research (`2026-10-26`, 30 файлов в `/root/freqtrade-ai/runs/crypto_index/out/`)**:
   - Главные сводные таблицы: `Crypto_Index_Research_tables.md` (8 398 строк, 1.1 МБ) и `Crypto_Index_Research_tables_c2.md` (5 643 строки, 625 КБ).
   - Ступени `X1..X6` (одновременная связь, опережение индекса над парой `x3_table.md`, дневной PnL носителя vs индекс, продолжение индекса после события) и `Y1..Y5` (суммарный фандинг и оборот индекса, гейты «индекс НЕ во флэте» для Grid/MR).
2. **LTF Exit — тонкие выходы по форме 15m окна (`2026-10-23 .. 2026-10-26`, 49 файлов в `/root/freqtrade-ai/runs/ltf_exit/`)**:
   - Полные таблицы паттернов и деревьев решений `p1_tables.md`, `p2_tables.md` и денежные сводки `S2`/`S3` (`out_bot48/`, `out_bot49/`, `out_c4reg/`).
3. **Grid-Range v5 / v5b / v5c (`2026-10-12`, 14 файлов в `/root/freqtrade-ai/research/grid_range/out/`)**:
   - Многолетние отчёты решёточной стратегии на 36 парах (`v5_vol05_report.md` — единственный плюсовой вариант `+1 229 USDT` из базовой серии `v5`, `v5_base_states.md` — матрица состояний входа по терцилям `ADX14`, `er_rank`, `bbw_rank`, `vol_rank_365`).
4. **Extrema цикл 3 и ложный пробой EMA200 4h (`2026-10-23`, 126 файлов в `/root/freqtrade-ai/runs/extrema/`)**:
   - Разрезы по парам и годам (`z/w2/pairs_w2.md`, `z/z0*/pairs_z0.md`), тесты диверсификации (`ft/diversify*.md`) и паритета (`ft/parity_*.md`).
5. **MACross 2H/4H — Stack vs Pair и декомпозиции `X6–X8` (`август – октябрь 2026`, `/root/freqtrade-ai/runs/`)**:
   - Снимок исследования `runs/stk2/MACross_StackVsPair_SL_Research_snapshot_2026-08-27_session2.md` и сводные таблицы `x6_A.md`..`x8p_decomp.md`, `pp3b_T4*.md`..`pp3d_T6.md`, `pu_table.md`, `b0_t13.md`.

---

## 5. Автоматические отчёты прогонов лабораторий (`report.md`, 3 800+ файлов)

| Каталог прогонов | Кол-во `.md` | Что внутри |
| :--- | :---: | :--- |
| `/root/freqtrade-ai/analytics/target_lab/runs/target_lab/*` + `analytics/runs/target_lab/*` | **1 690** | Паспорта скрининга таргетов по 36 парам (`bb_zscore_1h`, `ema_slope_angle_1h`, `ema_combined_atr_slope_1h`, `extrema_smoothed_1h`, `ema_distance_1h`, `triple_barrier_1h`, `dual_barrier_1h`). |
| `/root/freqtrade-ai/analytics/runs/feature_lab/*` *(+ слепки в `runs/ratchet` и `runs/grid_m7`)* | **1 582** | Попарные отчёты отбора фич (`ppr_long`, `ppr_short`, `stage1`, `atr_hit_21`, `ema20_h16`). |
| `/root/freqtrade-ai/analytics/runs/grid_range/*` | **444** | Узловые автоотчёты экспериментов решёточной стратегии `GridRange`. |
| `/root/freqtrade-ai/analytics/runs/m2h/*` | **73** | Отчёты прогонов линейки `MACross 2H`. |
| Прочие (`season`, `waves`, `xlm_fc`, `stk1`, `pair_behavior_study`) | **18** | Локальные серии проверки сезонности, волновой разметки и кластеризации пар. |
