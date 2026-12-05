# Реестр фиксированных наборов признаков (Feature Sets)

Переиспользуемые наборы признаков FreqAI, отобранные в исследованиях.
Цель: не пересобирать набор заново — взять готовый кандидат как стартовую точку.

> ⚠️ Статус: исследование начато. Наборы показали себя ТОЛЬКО по validation-IC
> (деньги/σ_run/OOS не проверены). Ниже — наблюдения, не правила: подтверждаются
> практически (Calmar/DD на бэктесте + OOS) ИЛИ отбрасываются.

## Схема именования

```
FS-<TT>-<класс-таргета>-v<N>
```
- **FS** — Feature Set (всегда).
- **TT** — тип таргета: **ST** (single target) | **DT** (double target).
- **класс-таргета** — ЧТО предсказываем (не входной паттерн стратегии!): `тренд`
  (traj_slope, наклон траектории), `разворот`, `волатильность` (atr_ratio) и т.д.
- **vN** — версия набора. Улучшили состав и он устойчиво лучше → новый индекс (v2, v3…).

⚠️ Классификация — по ТАРГЕТУ, не по входу. PPR (разворотный паттерн) — лишь точка входа
стратегии-источника; сами наборы ниже служат ТРЕНДОВОМУ таргету traj_slope → `тренд`.

---

## FS-ST-тренд-v1 — single traj_slope, чистый минимальный (18ф)

**Состав (7 групп):**
- `strategy_metrics`: ret_kurt_168, ret_skew_168, win_rate_168, vov_168, vov_72
- `impulse`: rsi_5_slope, vol_accel, vol_spike_3
- `swing_position`: dist_to_low_120, dist_to_low_16
- `trend`: adx_14, dmp_28
- `volume`: cmf_20, obv
- `time`: dom_cos, dom_sin, hours_to_friday_8utc
- `multi_timeframe`: 1d_atr_pct

**Где показал себя:** PPRFreqAI_1h_ATR (TC · traj_slope), 5 пар (XMR/AAVE/XRP/ETH/SUI),
train=120d/bt=7d. validation-IC **t0=0.113** (baseline fc23=0.074; F0-репер hybrid=0.128).
Деньги (Calmar/DD) — не мерены.

**Комментарии:**
- Усиливают: `strategy_metrics` ret_kurt_168 (главный драйвер), ret_skew_168, win_rate_168.
- Для single-таргета часто шумят (убраны → IC вырос): `prediction_proxy`, `smart_money`,
  `ichimoku`, `macd_extended`, `momentum`.
- Не помогли: cross-market corr (BTC/ETH/SOL), funding, impulse-ядро (mom_atr/accel/dir_streak).

---

## FS-DT-тренд-v1 — double traj_slope × regime_persistence, широкий (28ф)

**Состав (отличие от ST — намеренно широкий):**
- `strategy_metrics`: ret_kurt_168, ret_skew_72, vov_168, kelly_168, max_dd_72
- `impulse`: rsi_5_slope, vol_accel, vol_spike_3
- `swing_position`: dist_to_low_120, dist_to_low_16, dist_to_high_240, swing_pos_240
- `prediction_proxy`: ppx_consensus_96, ppx_flip_rate_12, ppx_uncertainty_12
- `smart_money`: fvg_bull_count_50, fvg_bull_support_dist
- `trend`: adx_14, dmp_28 · `volume`: cmf_20 · `levels`: dist_pwl
- `multi_timeframe`: 1d_trend, 4h_adx · `ichimoku`: price_to_cloud_top
- `macd_extended`: bars_since_macd_zero_cross · `momentum`: cci_28 · `time`: dom_cos, dom_sin

**Где показал себя:** та же стратегия/данные. validation-IC **t0=0.116, t1=0.270,
сумма t0+t1=0.386 — ЛУЧШИЙ суммарный среди всех D5-модификаций** (baseline fc27=0.345;
F0-репер hybrid t0=0.131/t1=0.160/сумма=0.291). F0 однобок: топ t0, но проваленный t1 →
по сумме хуже. Для двойного таргета (важны ОБА сигнала) fc27_rk бьёт F0 на 33%. Деньги — не мерены.

**Комментарии:**
- Усиливает: `strategy_metrics__ret_kurt_168` (один даёт t0 0.079→0.116).
- В отличие от ST — `prediction_proxy`/`smart_money`/`ichimoku` НУЖНЫ: их удаление роняет
  t0 до 0.078. Наблюдение (1 прогон, НЕ подтверждено практически): single-таргет, похоже,
  любит узкий набор, double — широкий. Проверить на деньгах/OOS прежде чем считать закономерностью.
- Не помогли: corr, funding (как и для ST).

---

## Как применять

В конфиге FreqAI (`feature_mode: fl_groups`): перечислить группы в `fl_groups` и точные имена
в `feature_keep` (формат `{group}__{col}`). Стратегия-движок: `PPRFreqAI_1h_ATR_v23_dtfl`.
Генератор-образец: `user-data-ai/scripts/generate_tcpts1_configs.py` (функция `build_fc`).

---

## 🆕 ETH-solo комбо-реестр (2026-07-03, a-priori — состав зафиксирован ДО прогонов, анти-переоптимизация)

Основание: матрица §6.1 `ETH_Solo_Research.md` (val-IC IS-2025/OOS-2026 по 22 группам × 7 таргетов).
Статус (screen_v2 комбо-скрин 2026-07-03, `target@g1+g2`, деньги НЕ проверены):
- **C8 (vol+time) @ atr_ratio — ✅✅ МИНИМАЛЬНЫЙ ГЕЙТ:** 42 фичи = потолок полного набора (0.630/0.660 vs 187ф 0.623/0.672). Для PROD-гейта брать C8.
- G0 (127ф) / C2 (106ф) @ atr_ratio — ✅ = потолок, но лишние группы IC не добавляют (не брать, C8 достаточно).
- C4/C5/C6 @ extrema — ⚠ геометрический якорь 0.565 не пробит (max +0.02) — MR-комбо судить ДЕНЬГАМИ, не IC.
- C7/C1 @ ppr_native — ⚠ ниже голой c1_pos 0.475 (как PROD) — breakout-комбо судить деньгами каркаса.
- C3/C9 (orderflow) — скрином не проверяемы (нужен feather-мердж) → сразу PROD.
**⚠️ ЖЁСТКОЕ ПРАВИЛО (2026-07-03): составы C1–C9/G0 = СКРИН-ПУЛЫ (сырые объединения групп, 42–157ф) —
только для screen_v2 (там train 1–2 года, 55–110 баров/фичу). В PROD walk-forward (120d = 2880 баров)
подавать ТОЛЬКО курированный feature_keep ≤ 35–40 фич** (effective-N-урок: >40 IC падает; на 157ф
отношение 18:1). Скрин сам подтвердил: C8-42ф = G0-127ф = full-187ф (жир не добавляет ни пункта IC).
Vol-пул коллинеарен по построению (atr_7/14/28+bb_width+realized_vol+parkinson+gk ≈ 1 фактор, VIF≫10)
— после dedup остаётся 3–4 представителя. Пайплайн отбора: corr>0.90 dedup → VIF>10 → cross-period
stability (IS∩OOS) → ≤35–40 итоговых. ⛔ PCA, ⛔ FI-на-train.

### Тренд / continuation (сетапы S1 breakout, S2 overlay, мета-таргет T25)
| Код | Состав (группы) | Обоснование (§6.1) |
|---|---|---|
| **FS-ST-тренд-core-v1** (C1) | impulse + momentum(+roc_3/5, rsi_5) + multi_timeframe | impulse робастен на vol И геометрии (0.53/0.43 OOS); mtf держит IS≈OOS |
| **FS-DT-тренд-контекст-v1** (C2) | C1-ядро + time(+hour_vol_ratio/funding_dist) + volatility(+squeeze_age) | vol/time-контекст внутри фичсета — для мета-модели и дабл-таргетов |
| **FS-ST-тренд-flow-v1** (C3) | impulse + orderflow (дельта/n_trades) + volume | orderflow работал на barrier-классе (ppr 0.32/0.32) |

### Уровни / mean-reversion (сетапы S3 extrema-MR, S5 дабл)
| Код | Состав | Обоснование |
|---|---|---|
| **FS-ST-уровни-v1** (C4) | levels + swing_position + smart_money | levels: extrema 0.53 / atr_ratio 0.46; smart_money: extrema 0.54 |
| **FS-ST-возврат-v1** (C5) | momentum-осцилляторы + returns + divergence | FI extrema: осцилляторы ~25% — детекция перепроданности |
| **FS-ST-возврат-риск-v1** (C6) | C4 + volatility + microstructure(wick_asym/sweep_*) + time | контроль DD-хвоста MR (холды до 25 дней у ExtremaMR) |

### Импульс-пробой / squeeze (сетапы S1, S4 session-vol)
| Код | Состав | Обоснование |
|---|---|---|
| **FS-ST-пробой-core-v1** (C7) | impulse + microstructure + sequence_patterns | топ-3 геометрии ppr_native (0.43/0.40/0.42, IS≈OOS) |
| **FS-ST-сжатие-v1** (C8) | volatility(+squeeze_age/expansion_age/vol_percentile) + time(+funding_dist) | сжатие→расширение; time-сезонность расширения (0.55 OOS на atr_ratio) |
| **FS-ST-пробой-flow-v1** (C9) | C7 + orderflow + volume | подтверждение пробоя потоком (of на ppr 0.32) |

### Гейт-модель (T2 в дабл-таргетах, инверсия = гейт сжатия)
| Код | Состав | Обоснование |
|---|---|---|
| **FS-DT-волатильность-гейт-v1** (G0) | time + impulse + levels + multi_timeframe + volatility (+of-vol: avgtr_z, ib_delta_std, disp_z, ntr_z, vol_z_spot) | топ-5 PROD-профиля atr_ratio (0.55/0.53/0.46/0.43/0.45 OOS); of-vol пятёрка OOS-валидирована per-feature (0.06–0.15) |

### ⚠️ Что НЕ брать в комбо (по фактам ETH-прогонов, БЕЗ удаления кода)
- `prediction_proxy` — режимно-условен (IS 0.045 ↔ OOS 0.124 инверсия), только через regime-gate.
- `strategy_metrics`, `microstructure` (для direction-таргетов) — флип знака на OOS; для vol/geometry — допустимы.
- `orderflow_intrabar` как ГРУППА — слаба во всех PROD-абляциях (0.03–0.09); брать точечно `ib_delta_std` в G0.
- `divergence`, `speed`, `ichimoku` — хвост почти во всех абляциях; не включать в стартовые комбо.
