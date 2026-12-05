"""
Модель линии MACross — XGBoost-регрессор с усилением веса баров события.

ЗАЧЕМ ОТДЕЛЬНЫЙ КЛАСС. Проектный `XGBoostRegressorMultiTarget` ищет маркеры паттерна по
захардкоженным именам чужих линий (`%-ppr_*_mark`, `%-pinbar_*`, `%-ichimoku_*`). Линия MACross
изолирована (свой `--strategy-path` и `--freqaimodel-path`), поэтому имеет свой класс с
настраиваемым именем маркера — без правки общего файла и без риска задеть работающие боты.

МЕХАНИКА ВЕСА. Метка определена на ВСЕХ барах (вне креста = 0.0) — запрет #24 соблюдён:
NaN-маска в `set_freqai_targets` разваливает обучение FreqAI. Баланс достигается множителем
`macross_sample_weight_multiplier` на барах, где `%-ma_cross_mark > 0.5`.

Замер лаборатории (журнал §3.6): множитель ×1 → IC 0.066, ×10 → 0.081, ×30 → 0.112,
×100 → 0.112, ×300 → 0.128; обучение только на событиях → 0.165. То есть вес приближает
результат к событийному режиму, но не догоняет его полностью — разрыв ~25%.

RECENCY-ВЕС (Часть 2, P-1). Ключ `macross_recency_half_life_days` (H > 0) включает
экспоненциальное затухание веса по давности: w_i *= 0.5^(возраст_дней_i / H).
Основание: серия Ч1 показала, что удлинение окна обучения ухудшает деньги (разбавление
устаревшим режимом) — свежесть важнее объёма. Затухание умножается на событийный
множитель; итоговый N_eff по Кишу пишется в лог (пре-флайт бюджета признаков, Ч2 §2.1).
"""
import logging
from typing import Any

import numpy as np
from xgboost import XGBRegressor

from freqtrade.freqai.base_models.BaseRegressionModel import BaseRegressionModel
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen

logger = logging.getLogger(__name__)

MARK_COL = "%-ma_cross_mark"          # колонка-маркер бара события


class XGBoostRegressorMACross(BaseRegressionModel):
    """Регрессор с множителем веса на барах пересечения средних."""

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        X = data_dictionary["train_features"]
        y = data_dictionary["train_labels"]
        sample_weight = data_dictionary["train_weights"]

        eval_set = eval_weights = None
        if self.freqai_info.get("data_split_parameters", {}).get("test_size", 0.1) != 0:
            eval_set = [(data_dictionary["test_features"], data_dictionary["test_labels"])]
            eval_weights = [data_dictionary["test_weights"]]

        mult = float(self.freqai_info.get("macross_sample_weight_multiplier", 1.0))
        if mult > 1.0 and MARK_COL in X.columns:
            sw = np.asarray(sample_weight, dtype=np.float32).copy()
            mask = X[MARK_COL].to_numpy() > 0.5
            if mask.any():
                sw[mask] *= mult
                sample_weight = sw
                logger.info(f"MACross sample weight: {int(mask.sum())}/{len(mask)} баров × {mult}")
            else:
                logger.warning(f"MACross: колонка {MARK_COL} есть, но ни одного бара события")
        elif mult > 1.0:
            logger.warning(f"MACross: колонка {MARK_COL} не найдена — вес не применён")

        # §18 (стек-ветка, 2026-08-31): обучение только на событиях — вес НЕ-событийных баров
        # умножается на `macross_nonevent_weight` (0.0 = чистое events-only; по умолчанию 1.0 —
        # поведение прежнее). Основание: §11 Д1 (events-only: +0.03 gate-AUC обеим ветвям)
        # и §17.9 C1 (all-bars с нулевой меткой вне маски теряет сигнал).
        nev = float(self.freqai_info.get("macross_nonevent_weight", 1.0))
        if nev < 1.0 and MARK_COL in X.columns:
            sw = np.asarray(sample_weight, dtype=np.float32).copy()
            mask = X[MARK_COL].to_numpy() > 0.5
            sw[~mask] *= nev
            sample_weight = sw
            logger.info(f"MACross nonevent weight: {int((~mask).sum())}/{len(mask)} баров × {nev}")

        sample_weight = self._apply_recency(sample_weight, data_dictionary, len(X))

        # §18: минимальный вес листа в ДОЛЯХ суммарного веса выборки — одинаковая эффективная
        # ёмкость при любом числе событий (основание: §13.2/§16 — фиксированный лист в штуках
        # даёт разную ёмкость; лучшая точка сетки — лист 20 % событий). 0.0 = выключено.
        params = dict(self.model_training_parameters)
        frac = float(self.freqai_info.get("macross_mcw_frac", 0.0))
        if frac > 0.0:
            tot = float(np.sum(np.asarray(sample_weight, dtype=np.float64)))
            params["min_child_weight"] = max(1, int(round(frac * tot)))
            logger.info(f"MACross mcw_frac {frac}: min_child_weight={params['min_child_weight']} "
                        f"(Σвес {tot:.0f})")

        model = XGBRegressor(**params)
        model.fit(X=X, y=y, sample_weight=sample_weight,
                  eval_set=eval_set, sample_weight_eval_set=eval_weights)
        return model

    def _apply_recency(self, sample_weight: Any, data_dictionary: dict, n_rows: int) -> Any:
        """Экспоненциальное затухание веса по давности строки обучения.

        Возраст строки берётся из `train_dates`; если дат нет — из позиции строки
        (хронологический порядок train-набора FreqAI, бар 4h = 1/6 суток).
        При выключенном ключе (H <= 0 или отсутствует) вес не меняется.
        """
        half_life = float(self.freqai_info.get("macross_recency_half_life_days", 0.0))
        if half_life <= 0.0 or n_rows == 0:
            return sample_weight

        dates = data_dictionary.get("train_dates")
        if dates is not None and len(dates) == n_rows:
            ts = np.asarray(dates, dtype="datetime64[s]").astype(np.int64)
            age_days = (ts.max() - ts) / 86400.0
        else:
            idx = np.arange(n_rows, dtype=np.float64)
            age_days = (n_rows - 1 - idx) * 4.0 / 24.0

        decay = np.power(0.5, age_days / half_life).astype(np.float32)
        sw = np.asarray(sample_weight, dtype=np.float32) * decay
        n_eff = float(sw.sum()) ** 2 / float((sw ** 2).sum())  # формула Киша, Ч1 §3.14
        logger.info(f"MACross recency: half-life {half_life:g}д, N_eff = {n_eff:.0f} из {n_rows}")
        return sw
