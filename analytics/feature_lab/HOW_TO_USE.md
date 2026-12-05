# Как пользоваться Feature Lab

Feature Lab берёт **уже валидированный таргет** из Target Lab (вердикт `MODEL_LAB`) и подбирает к нему компактный ортогональный набор фич для FreqAI/Model Lab. Идеология та же что у Target Lab: один YAML конфиг → один прогон → один отчёт с вердиктом.

---

## Что внутри

```
feature_lab/
├── cli.py                  # точка входа
├── core/
│   ├── groups.py           # PCA / rank / agg внутри групп
│   ├── selection.py        # quality → corr → MI → permutation → VIF
│   ├── pipeline.py         # оркестрация
│   ├── plots.py            # 11 визуализаций + hexbin
│   └── report.py           # report.md + selected_features.yaml + verdict
├── features/
│   ├── momentum.py         # RSI / Stoch / CCI / ROC / WilliamsR
│   ├── trend.py            # EMA distances / MACD / ADX / SuperTrend
│   ├── volatility.py       # ATR / BB / realized vol / Parkinson / GK
│   ├── volume.py           # OBV / MFI / CMF / vol ratios / EOM
│   ├── time_features.py    # sin/cos времени + торговые сессии
│   ├── microstructure.py   # body/wicks/gaps/CVD-proxy/VWAP
│   ├── regime.py           # trend strength / Hurst / vol regime / ADX
│   ├── returns.py          # лаги / cum returns / autocorr / z-score
│   └── derivatives.py      # funding / OI (если в df)
├── configs/
│   └── ema20_h16_btc.yaml  # шаблон
└── runs/feature_lab/       # выход
```

---

## Workflow

### Шаг 1 — таргет должен пройти Target Lab
Запусти его в Target Lab, получи вердикт `MODEL_LAB`. Без этого Feature Lab бессмыслен — будем подбирать фичи к мусорному таргету.

### Шаг 2 — скопируй конфиг
```bash
cp feature_lab/configs/ema20_h16_btc.yaml feature_lab/configs/<новое-имя>.yaml
```
Поменяй секцию `target:` под свой (тот же `module` и `params`, что прошли Target Lab) и при необходимости `groups:`.

### Шаг 3 — запуск
```bash
cd /home/dev/trade/analytics
python3 -m feature_lab.cli run --config feature_lab/configs/<имя>.yaml
```
Время: 1–5 минут на конфиг (зависит от числа групп и фолдов).

### Шаг 4 — читай `runs/feature_lab/<latest>/report.md`
В отчёте: воронка отбора, таблица финальных фич, VIF, вердикт и 11+ картинок.

---

## Финальный вердикт

| Метрика | ❌ ARCHIVE | ⚠️ REWORK | ✅ MODEL_LAB |
|---|---|---|---|
| Кол-во финальных фич | < 4 | 4–7 | ≥ 8 |
| Топ permutation | < 0.001 | 0.001–0.005 | > 0.005 |
| Max VIF | > 20 | 10–20 | < 10 |

**Правило:** в Model Lab уходит только если `count ≥ 8` И `top_perm > 0.005` И `max_vif < 10`.

---

## Что делать при REWORK

1. Добавить группу: `microstructure`, `regime`, `derivatives`
2. Снизить `corr_threshold` с `0.95` до `0.90`
3. Увеличить `mi_top_n` до `50`
4. Попробовать `use_reduced: false` (сырые фичи без PCA)

При ARCHIVE — возвращайся в Target Lab, ищи другой таргет/горизонт.

---

## Визуализации (что смотреть)

1. **`01_funnel.png`** — воронка: сколько фич выжило на каждом шаге
2. **`02_group_survival.png`** — какая группа дала больше всего финальных
3. **`03_corr_before.png` / `04_corr_after.png`** — мультиколлинеарность до/после
4. **`05_clustermap.png`** — дендрограмма групп коррелированных фич (главная картинка)
5. **`06_pca.png`** — проекция PC1×PC2 окрашена по таргету + explained variance
6. **`07_mi_top.png` / `08_perm_top.png`** — топ-30 по каждой метрике
7. **`09_mi_vs_perm.png`** — 2D ранкинг, финальные = красные точки в правом верхнем углу
8. **`10_vif.png`** — VIF с зелёно-оранжево-красной разметкой
9. **`11_features_timeseries.png`** — цена + 6 топ-фич синхронно во времени
10. **`joint_*.png`** — hexbin фича vs таргет для топ-3

---

## Что НЕ делать

- НЕ запускать Feature Lab пока таргет не прошёл Target Lab — потеря времени
- НЕ добавлять новые группы фич без обсуждения — это дизайн-решение
- НЕ снижать `corr_threshold` ниже 0.85 — теряется ортогональность набора
- НЕ менять `core/selection.py` без необходимости — это ядро воспроизводимости