"""
Многоголовая модель линии MACross — по одному XGBoost-регрессору на каждую метку.

ЗАЧЕМ. Эксперимент P-2 (журнал Части 2 §2.2, §4.7) проверяет, несёт ли РАЗДЕЛЕНИЕ исходов
дополнительную информацию: одна регрессия на R смешивает «дошло до тейка», «задело стоп» и
«вышло по времени». Головы обучаются НЕЗАВИСИМО (каждая — свой XGBRegressor), поэтому могут
иметь разные наборы признаков.

ПОЧЕМУ РЕГРЕССИЯ, А НЕ КЛАССИФИКАТОР. Замысел §2.2 предполагал `BaseClassifierModel`.
Реализовано регрессией на бинарные метки 0/1: для градиентного бустинга это оценка
вероятности события, а гейт использует РАНГ предсказания (перцентильный порог), к которому
монотонное преобразование вероятности безразлично. Так удалось оставить все четыре варианта
A/B/C/D в одном движке, не разводя классификацию и регрессию по разным классам моделей.
Отступление зафиксировано в журнале §4.7.

РАЗДЕЛЬНЫЕ ПРИЗНАКИ ПО ГОЛОВАМ. Ключ `macross_head_cols` в секции `freqai`:
    {"&-tp": ["%-ma_cross_context__natr_14", ...], "&-sl": [...]}
Если ключа нет или для головы список пуст — голова учится на всех признаках.
Порядок голов берётся из колонок `train_labels`, он же порядок `dk.label_list` — совпадение
гарантировано, потому что оба формируются из одного DataFrame стратегии.

ВЕС строк — общий для всех голов: множитель события `macross_sample_weight_multiplier`
и recency-затухание `macross_recency_half_life_days` (см. `XGBoostRegressorMACross`).
"""
import logging
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from freqtrade.freqai.base_models.BaseRegressionModel import BaseRegressionModel
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen

logger = logging.getLogger(__name__)

MARK_COL = "%-ma_cross_mark"
REGIME_W_COL = "%-regime_w"                       # множитель веса по состоянию (ветка XLM VolState)
NATR_W_COL = "%-natr_w"                           # §27.22: NATR бара — вес ∝ деньгам за R (флаг macross_natr_weight)
OPTIONAL_HEAD_COLS = {"%-regime_bad_prob"}        # признаки головы, допускающие отсутствие


class _MultiHeadModel:
    """Обёртка: на голову — СПИСОК регрессоров (ансамбль сидов), predict → среднее по K,
    массив (n, число голов). K=1 — прежнее поведение."""

    def __init__(self, models: list[list[XGBRegressor]], cols: list[list[str]],
                 names: list[str]):
        self.models = models
        self.cols = cols
        self.names = names

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        parts = []
        for ensemble, cols in zip(self.models, self.cols):
            sub = X[cols] if cols else X
            preds = [np.asarray(m.predict(sub), dtype=float).ravel() for m in ensemble]
            parts.append(np.mean(preds, axis=0))
        return np.column_stack(parts)


def _raw_column(dk: FreqaiDataKitchen, X: pd.DataFrame, col: str) -> np.ndarray:
    """
    Сырое (до MinMax) значение ОДНОЙ служебной колонки обучающего набора.

    X у модели — уже после `feature_pipeline` FreqAI: шаг `const` (VarianceThreshold) выбрасывает
    константные в окне колонки, шаг `scaler` (SKLearnWrapper(MinMaxScaler(−1, 1))) масштабирует
    оставшиеся; порядок колонок X = порядок признаков, на которых обучен scaler. Поэтому
    x_raw = (x_scaled − min_[i]) / scale_[i] по параметрам sklearn MinMaxScaler. Полный
    `pipeline.inverse_transform(X)` для этого непригоден: он сверяет колонки X со ВХОДНЫМ списком
    pipeline и падает, как только `const` что-то выбросил (батч zs 16.09.2026).
    """
    if col not in X.columns:
        raise ValueError(f"служебная колонка {col} не найдена в обучающем наборе")
    try:
        skl = dk.feature_pipeline["scaler"]._skl
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"в feature_pipeline нет шага 'scaler' (MinMax): {e}") from e
    i = list(X.columns).index(col)
    scale, mn = float(skl.scale_[i]), float(skl.min_[i])
    if not np.isfinite(scale) or scale == 0.0:
        raise ValueError(f"{col}: scale_ шага scaler = {scale}")
    raw = (np.asarray(X[col], dtype=np.float64) - mn) / scale
    lo, hi = float(skl.data_min_[i]), float(skl.data_max_[i])
    tol = 1e-6 * max(1.0, abs(hi))
    if raw.min() < lo - tol or raw.max() > hi + tol:
        raise ValueError(f"{col}: восстановленные значения [{raw.min():.6g}, {raw.max():.6g}] вне "
                         f"диапазона обучения scaler [{lo:.6g}, {hi:.6g}]")
    return raw


class XGBoostMultiMACross(BaseRegressionModel):
    """Обучает отдельный регрессор на каждую метку `&-*`, возможно на разных признаках."""

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        X = data_dictionary["train_features"]
        Y = data_dictionary["train_labels"]
        sample_weight = self._weights(data_dictionary, X, dk)

        head_cols: dict = self.freqai_info.get("macross_head_cols", {}) or {}
        params = dict(self.model_training_parameters)
        # ансамбль сидов — конвенция линии Ишимоку (XGBoostDualFamilySW): ключ живёт в
        # model_training_parameters, K моделей с сидами base..base+K-1, предсказание = среднее
        k = int(params.pop("seed_ensemble_k", 1) or 1)
        base_seed = int(params.pop("seed", 42))

        # §18: минимальный вес листа в ДОЛЯХ суммарного веса выборки (см. XGBoostRegressorMACross)
        frac = float(self.freqai_info.get("macross_mcw_frac", 0.0))
        if frac > 0.0:
            tot = float(np.sum(np.asarray(sample_weight, dtype=np.float64)))
            params["min_child_weight"] = max(1, int(round(frac * tot)))
            logger.info(f"MACross mcw_frac {frac}: min_child_weight={params['min_child_weight']} "
                        f"(Σвес {tot:.0f})")

        eval_X = eval_Y = None
        if self.freqai_info.get("data_split_parameters", {}).get("test_size", 0.1) != 0:
            eval_X, eval_Y = data_dictionary["test_features"], data_dictionary["test_labels"]

        models, cols_used, names = [], [], list(Y.columns)
        for name in names:
            want = [c for c in head_cols.get(name, []) if c in X.columns]
            missing = set(head_cols.get(name, [])) - set(X.columns)
            # признак детектора (ветка XLM VolState, L2.5-б) необязателен: в окнах без детектора
            # он константен и выброшен пайплайном FreqAI — голова учится без него (с записью в лог)
            if missing & OPTIONAL_HEAD_COLS:
                logger.info(f"MACross голова '{name}': необязательные признаки отсутствуют "
                            f"{sorted(missing & OPTIONAL_HEAD_COLS)} — обучение без них")
                missing -= OPTIONAL_HEAD_COLS
            # 16.09.2026 (фабрика fn1, BCH и др.): признак головы, КОНСТАНТНЫЙ в окне обучения,
            # выбрасывается шагом `const` пайплайна FreqAI и в X отсутствует — окно срывалось
            # («признаки не найдены»), do_predict = 0 на весь период модели. С флагом
            # `freqai.macross_head_missing_ok` голова учится без него (запись в лог с именами);
            # на предсказании пайплайн выбрасывает ту же колонку — состав X согласован.
            if missing and bool(self.freqai_info.get("macross_head_missing_ok", False)):
                logger.warning(f"MACross голова '{name}': признаки отсутствуют в окне (константны, "
                               f"выброшены пайплайном) {sorted(missing)} — обучение без них")
                missing = set()
            if head_cols.get(name) and missing:
                raise ValueError(f"голова {name}: признаки не найдены в обучающем наборе: "
                                 f"{sorted(missing)}")
            sub = X[want] if want else X
            fit_kw: dict = {"sample_weight": sample_weight}
            if eval_X is not None:
                ev = eval_X[want] if want else eval_X
                fit_kw["eval_set"] = [(ev, eval_Y[name])]
            ensemble = []
            for i in range(max(1, k)):
                p = dict(params)
                p["seed"] = base_seed + i
                model = XGBRegressor(**p)
                model.fit(X=sub, y=Y[name], **fit_kw)
                ensemble.append(model)
            models.append(ensemble)
            cols_used.append(want)
            logger.info(f"MACross голова '{name}': признаков "
                        f"{len(want) if want else X.shape[1]}, строк {len(sub)}, сидов {max(1, k)}")
        return _MultiHeadModel(models, cols_used, names)

    def _weights(self, data_dictionary: dict, X: pd.DataFrame,
                 dk: FreqaiDataKitchen | None = None) -> np.ndarray:
        """Вес строки: базовый × множитель события × recency-затухание (как в одноголовой)."""
        sw = np.asarray(data_dictionary["train_weights"], dtype=np.float32).copy()

        mult = float(self.freqai_info.get("macross_sample_weight_multiplier", 1.0))
        if mult > 1.0 and MARK_COL in X.columns:
            mask = X[MARK_COL].to_numpy() > 0.5
            if mask.any():
                sw[mask] *= mult
                logger.info(f"MACross sample weight: {int(mask.sum())}/{len(mask)} баров × {mult}")

        # §18 (стек-ветка, 2026-08-31): обучение только на событиях — вес НЕ-событийных баров
        # умножается на `macross_nonevent_weight` (0.0 = чистое events-only; по умолчанию 1.0 —
        # поведение прежнее). Основание: §11 Д1 — events-only поднимает gate-AUC обеих ветвей
        # на ~0.03; §17.9 C1 — конструкция all-bars с нулевой меткой вне маски теряет сигнал.
        nev = float(self.freqai_info.get("macross_nonevent_weight", 1.0))
        if nev < 1.0 and MARK_COL in X.columns:
            mask = X[MARK_COL].to_numpy() > 0.5
            sw[~mask] *= nev
            logger.info(f"MACross nonevent weight: {int((~mask).sum())}/{len(mask)} баров × {nev}")

        half_life = float(self.freqai_info.get("macross_recency_half_life_days", 0.0))
        if half_life > 0.0 and len(sw):
            dates = data_dictionary.get("train_dates")
            if dates is not None and len(dates) == len(sw):
                ts = np.asarray(dates, dtype="datetime64[s]").astype(np.int64)
                age_days = (ts.max() - ts) / 86400.0
            else:
                idx = np.arange(len(sw), dtype=np.float64)
                age_days = (len(sw) - 1 - idx) * 4.0 / 24.0
            sw = sw * np.power(0.5, age_days / half_life).astype(np.float32)

        # эмбарго (§4.17-ж): у последних N баров обучающего окна прямые метки построены
        # по УСЕЧЁННОМУ форвард-окну (`_build_heads` не дотягивается до исхода) — при
        # test_size=0 такие бары попадают в трейн с ложными нулевыми метками и весом ×30.
        # Зануляем их вес. Имеет смысл ТОЛЬКО в паре с test_size=0; при test_size=0.15
        # хвост и так уходит в валидацию (ранней остановки нет — она косметическая).
        emb = int(self.freqai_info.get("macross_embargo_bars", 0))
        if emb > 0 and len(sw) > emb:
            sw[-emb:] = 0.0
            logger.info(f"MACross эмбарго: вес последних {emb} баров обучения = 0")

        # вес по состоянию рынка (ветка XLM VolState, бриф §4 L2.5-б): множитель по выходу
        # детектора `regime_bad_prob` (секция `macross.regime` конфига, ключ `weight_mode`):
        #   "linear" — w = 1 − prob;  "kernel" — w = exp(−(prob/bw)²), bw = `weight_bw` (0.5);
        # оба ограничены снизу `weight_floor` (0.1). Бары без детектора (NaN) — вес 1.
        # Применяется ко ВСЕМ строкам окна (уровень режима, не события). Без флага — ничего.
        # Множитель считает стратегия (служебная колонка `%-regime_w`, см. vol_state.regime_weight);
        # здесь — только умножение. В окнах без детектора колонка константна (1.0) и выброшена
        # пайплайном FreqAI (VarianceThreshold) → множителя нет = вес 1, что и требуется.
        # (Первая реализация через data_dictionary["train_dates"] не работает: ключа нет — smoke 2026-08-25.)
        # ⚠️ X — уже после feature_pipeline (MinMax → [−1, 1]); сырой множитель восстанавливаем
        # обратным преобразованием пайплайна (smoke 2026-08-25: без этого «Weights must be positive»)
        if REGIME_W_COL in X.columns:
            if dk is None:
                raise ValueError("regime weight: нужен dk для inverse_transform")
            # 16.09.2026: не `feature_pipeline.inverse_transform(X)` — он падает («Pipeline expected …
            # but got …»), когда шаг `const` (VarianceThreshold) выбросил хоть одну константную колонку
            # окна: X у модели уже без неё, а pipeline сверяет список колонок со ВХОДНЫМ. Обратное
            # преобразование делаем для ОДНОЙ колонки по параметрам шага `scaler` (MinMax [−1, 1]).
            w = _raw_column(dk, X, REGIME_W_COL).astype(np.float32)
            # допускается 0 (режим "hard": бары плохого состояния исключены из обучения)
            if not np.all(np.isfinite(w)) or w.min() < -1e-3 or w.max() > 1.0001:
                raise ValueError(f"regime weight: множитель вне [0, 1] после inverse_transform: "
                                 f"min {w.min():.3f} max {w.max():.3f}")
            w = np.clip(w, 0.0, 1.0)
            if float((w > 0).sum()) < 100:
                raise ValueError(f"regime weight: в обучении осталось {int((w > 0).sum())} строк с весом > 0")
            sw = sw * w
            logger.info(f"REGIME вес: строк с множителем < 1: {int((w < 0.999).sum())}/{len(w)}, "
                        f"средний множитель {float(w.mean()):.3f}")

        # §27.22 (15.09.2026): вес ∝ NATR бара. Метка в R весит каждый крест одинаково, а деньги
        # за R пропорциональны NATR (ZEC: ×2 между годами, ×3 внутри года) — модель обучается там,
        # где лежат деньги. Колонку `%-natr_w` эмитит стратегия по флагу `macross_natr_weight`;
        # здесь — обратное преобразование пайплайна (как у REGIME_W_COL), нормировка на среднее
        # окна обучения (средний множитель 1 → min_child_weight и регуляризация не сдвигаются),
        # применение ко ВСЕМ строкам (отношение вес события / не-события внутри периода прежнее).
        if bool(self.freqai_info.get("macross_natr_weight", False)):
            if NATR_W_COL not in X.columns:
                raise ValueError(f"natr weight: колонка {NATR_W_COL} не найдена в обучающем наборе")
            if dk is None:
                raise ValueError("natr weight: нужен dk для обратного преобразования")
            # батч zs 16.09: полный inverse_transform падал в 60 из 317 окон (2023 — 39 из 79) →
            # обучение окна срывалось, do_predict = 0, в 2023 осталось 23 сделки из 77; см. _raw_column
            w = _raw_column(dk, X, NATR_W_COL).astype(np.float32)
            if not np.all(np.isfinite(w)) or float(w.min()) <= 0.0:
                raise ValueError(f"natr weight: NATR вне (0, ∞) после inverse_transform: "
                                 f"min {float(w.min()):.5f} max {float(w.max()):.5f}")
            w = np.clip(w / float(w.mean()), 0.1, 10.0).astype(np.float32)
            sw = sw * w
            logger.info(f"NATR вес: множитель p10/p50/p90 {float(np.quantile(w, 0.1)):.2f}/"
                        f"{float(np.median(w)):.2f}/{float(np.quantile(w, 0.9)):.2f}, строк {len(w)}")

        n_eff = float(sw.sum()) ** 2 / float((sw ** 2).sum())   # формула Киша, Ч1 §3.14
        logger.info(f"MACross N_eff = {n_eff:.0f} из {len(sw)} строк")
        return sw

    def check_if_feature_list_matches_strategy(self, dk: FreqaiDataKitchen) -> None:
        """Копия модели ТОЛЬКО для батча `mt` (25.09.2026, выход по слому быстрой EMA): варианты ВЫХОДА одного
        носителя переиспользуют сохранённые предсказания контроля (общий identifier). Штатная сверка
        списка признаков у многоголовой модели не проходит (список стратегии на tail(1) ≠ список
        метаданных обучения), поэтому расхождение пишется в лог, а корректность переиспользования
        подтверждается вариантом `chk` — он обязан совпасть с контролем посделочно бит-в-бит."""
        a = list(dk.training_features_list)
        b = list(dk.data.get("training_features_list", []))
        if a != b:
            logger.warning(f"mt: признаки стратегии ≠ метаданные обучения: длина {len(a)}/{len(b)}, "
                           f"только у стратегии {sorted(set(a) - set(b))[:8]}, "
                           f"только в метаданных {sorted(set(b) - set(a))[:8]}")
