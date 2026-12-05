"""
XGBoostClassifierSW — XGBoostClassifier с pattern sample weighting и контролем классов
=======================================================================================

Расширение штатного XGBoostClassifier (freqtrade 2026.4) для классификационных
стратегий проекта (CLSFreqAI_*). Кладётся в user_data/freqaimodels/ — подхватывается
FreqaiModelResolver автоматически (user_subdir="freqaimodels"), правка docker-compose
не нужна.

Три отличия от штатной модели:

1. Pattern sample weighting (аналог патча XGBoostRegressorMultiTarget):
   конфиг freqai.cls_sample_weight_multiplier > 1.0 усиливает вес строк, где
   %-ppr_long_mark / %-ppr_short_mark > 0.5 — балансировка обучения на паттерн-барах
   ВМЕСТО NaN-маски в таргете (правило #24).

2. Контроль полноты классов (защита от GitHub #10653): если задан
   freqai.cls_expected_classes (список ожидаемых имён классов), а в train-окне
   найден другой набор — модель падает ГРОМКО с понятным сообщением. Без этой
   проверки нехватка класса в окне приводит к ТИХОЙ переклейке колонок вероятностей
   (rename в XGBoostClassifier.predict строится по labels_std, а model.classes_ —
   по факту train-окна; при расхождении наборов колонки получают чужие имена).

3. Запрет числовых меток: int/float метки ломают rename/inverse_transform в
   XGBoostClassifier.predict (аналог GitHub #9853) — падаем сразу с инструкцией.

Правила таргета для этой модели — см. agent/workflows/freqai-classification-methodology.md
и докстринг CLSFreqAI_1h_ETH.py.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from freqtrade.exceptions import OperationalException
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
from freqtrade.freqai.prediction_models.XGBoostClassifier import XGBoostClassifier

logger = logging.getLogger(__name__)

# Mark-колонки, триггерящие pattern weighting (та же конвенция, что в
# XGBoostRegressorMultiTarget: %-<pattern>_<side>_mark ∈ {0.0, 1.0})
_MARK_COLS = (
    "%-ppr_long_mark", "%-ppr_short_mark",
    "%-pinbar_long_mark", "%-pinbar_short_mark",
    "%-ichimoku_long_mark", "%-ichimoku_short_mark",
)


class XGBoostClassifierSW(XGBoostClassifier):
    """XGBoostClassifier + sample weighting на паттерн-барах + контроль классов."""

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        """Обучение с проверками. Сигнатура и общая схема — как у штатного fit."""
        X_df: pd.DataFrame = data_dictionary["train_features"]
        y_raw = data_dictionary["train_labels"].to_numpy()[:, 0]

        # ── Проверка 3: только строковые метки ─────────────────────────────
        if is_integer_dtype(y_raw) or (
            len(y_raw) and isinstance(y_raw[0], (int, float, np.integer, np.floating))
        ):
            raise OperationalException(
                "XGBoostClassifierSW: метки таргета числовые. Классификаторам FreqAI "
                "нужны СТРОКОВЫЕ метки ('up'/'down'/...): числовые ломают "
                "rename/inverse_transform в predict (GitHub #9853). "
                "Исправь set_freqai_targets."
            )

        # ── Проверка 2: полнота классов в train-окне (#10653) ──────────────
        window_classes = sorted(pd.Series(y_raw).dropna().unique().tolist())
        expected = self.freqai_info.get("cls_expected_classes", [])
        if expected:
            exp_sorted = sorted(str(c) for c in expected)
            if window_classes != exp_sorted:
                raise OperationalException(
                    f"XGBoostClassifierSW [{dk.pair}]: классы train-окна {window_classes} "
                    f"!= ожидаемым {exp_sorted}. Нехватка класса в окне ведёт к тихой "
                    f"переклейке колонок вероятностей (GitHub #10653). Увеличь "
                    f"train_period_days или переформулируй таргет так, чтобы все классы "
                    f"присутствовали в любом окне."
                )

        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y_raw), dtype="int64")

        if self.freqai_info.get("data_split_parameters", {}).get("test_size", 0.1) == 0:
            eval_set = None
        else:
            test_features = data_dictionary["test_features"].to_numpy()
            test_labels_raw = data_dictionary["test_labels"].to_numpy()[:, 0]
            try:
                test_labels = pd.Series(le.transform(test_labels_raw), dtype="int64")
            except ValueError as e:
                raise OperationalException(
                    f"XGBoostClassifierSW [{dk.pair}]: в test-срезе класс, которого нет "
                    f"в train ({e}). Увеличь train_period_days или уменьши test_size."
                ) from e
            eval_set = [(test_features, test_labels)]

        # ── Отличие 1: pattern sample weighting (правило #24) ──────────────
        sample_weight = np.asarray(
            data_dictionary["train_weights"], dtype=np.float32
        ).copy()
        multiplier = float(self.freqai_info.get("cls_sample_weight_multiplier", 1.0))
        if multiplier > 1.0:
            mask = np.zeros(len(X_df), dtype=bool)
            for col in _MARK_COLS:
                if col in X_df.columns:
                    mask |= X_df[col].to_numpy() > 0.5
            if mask.any():
                sample_weight[mask] *= multiplier
                logger.info(
                    "XGBoostClassifierSW [%s]: pattern weight %d/%d bars × %.1f",
                    dk.pair, int(mask.sum()), len(mask), multiplier,
                )

        # Лог распределения классов — диагностика балансировки
        counts = pd.Series(y_raw).value_counts().to_dict()
        logger.info("XGBoostClassifierSW [%s]: классы train-окна %s", dk.pair, counts)

        init_model = self.get_init_model(dk.pair)
        model = XGBClassifier(**self.model_training_parameters)
        model.fit(
            X=X_df.to_numpy(), y=y, eval_set=eval_set,
            sample_weight=sample_weight, xgb_model=init_model,
        )
        return model
