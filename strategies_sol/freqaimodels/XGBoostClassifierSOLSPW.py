"""
XGBoostClassifierSOLSPW — бинарный мета-классификатор P(tp) со `scale_pos_weight`
=================================================================================

Линия SOL Ишимоку, эксперимент Э5: КАНОНИЧНАЯ реализация López de Prado гл. 4.8
(class weights). Э4 переносил идею на РЕГРЕССИОННУЮ мету множителем sample_weight —
валидация показала, что там метод меняет не отбор, а уровень предсказаний (сдвиг
среднего +0.20, Spearman 0.85, пересечение топ-10% всего 47%). Здесь метод работает
по назначению: `scale_pos_weight` бинарного `binary:logistic`.

Самодостаточна (наследует штатный XGBoostClassifier, а не XGBoostClassifierSW) —
чтобы SOL-линия не зависела от монтирования общей модели. Логика SW воспроизведена
внутри: pattern weighting + контроль классов + запрет числовых меток.

Отличия от XGBoostClassifierSW:

1. `scale_pos_weight` — два режима (`freqai.cls_spw_scope`):
     "global" (деф.) — штатный параметр XGBoost: множитель градиента ВСЕХ позитивных
         строк, включая фон вне паттерна. Каноничный путь книги.
     "pattern"       — множитель применяется вручную к sample_weight и ТОЛЬКО на
         позитивных паттерн-барах. Точный аналог scope=pattern из Э2/Э4 —
         нужен для сопоставления «классификатор vs регрессия» при равной конструкции.

2. Громкая проверка кодировки классов: `scale_pos_weight` действует на класс с кодом 1
   у LabelEncoder (кодирует АЛФАВИТНО). Для {'no','tp'} это 'tp' — но предполагать
   нельзя, поэтому имя позитивного класса сверяется с `freqai.cls_pos_class` и падает
   при расхождении. Без проверки сверх-вес молча ушёл бы на класс «неуспеха».

3. Диагностика калибровки в лог: сырой баланс классов, взвешенный баланс (с учётом
   ×N паттерн-баров) и «сбалансированное» spw = n_neg/n_pos — опорная точка книги.

Правила классификаторов (5 шт.) — agent/workflows/freqai-classification-methodology.md.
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

# Mark-колонки паттерна (конвенция движка: %-<pattern>_<side>_mark ∈ {0.0, 1.0})
_MARK_COLS = (
    "%-ichimoku_long_mark", "%-ichimoku_short_mark",
    "%-ppr_long_mark", "%-ppr_short_mark",
    "%-pinbar_long_mark", "%-pinbar_short_mark",
)


class XGBoostClassifierSOLSPW(XGBoostClassifier):
    """Бинарный мета-классификатор с scale_pos_weight (global | pattern scope)."""

    def _pattern_mask(self, X_df: pd.DataFrame) -> np.ndarray:
        """Маска паттерн-баров по mark-колонкам (те же, что у weighting-слоёв Э2/Э3)."""
        mask = np.zeros(len(X_df), dtype=bool)
        for col in _MARK_COLS:
            if col in X_df.columns:
                mask |= X_df[col].to_numpy() > 0.5
        return mask

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        """Обучение бинарного классификатора. Схема — как у штатного fit, плюс spw-слой."""
        X_df: pd.DataFrame = data_dictionary["train_features"]
        y_raw = data_dictionary["train_labels"].to_numpy()[:, 0]

        # ── Правило 1: только строковые метки ──────────────────────────────
        if is_integer_dtype(y_raw) or (
            len(y_raw) and isinstance(y_raw[0], (int, float, np.integer, np.floating))
        ):
            raise OperationalException(
                "XGBoostClassifierSOLSPW: метки таргета числовые. Классификаторам FreqAI "
                "нужны СТРОКОВЫЕ метки: числовые ломают rename/inverse_transform "
                "в predict (GitHub #9853). Исправь set_freqai_targets."
            )

        # ── Правило 2: полнота классов в train-окне (#10653) ───────────────
        window_classes = sorted(pd.Series(y_raw).dropna().unique().tolist())
        expected = self.freqai_info.get("cls_expected_classes", [])
        if expected:
            exp_sorted = sorted(str(c) for c in expected)
            if window_classes != exp_sorted:
                raise OperationalException(
                    f"XGBoostClassifierSOLSPW [{dk.pair}]: классы train-окна "
                    f"{window_classes} != ожидаемым {exp_sorted}. Нехватка класса ведёт "
                    f"к тихой переклейке колонок вероятностей (GitHub #10653)."
                )

        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y_raw), dtype="int64")
        classes = list(le.classes_)

        # ── Отличие 2: проверка кодировки позитивного класса ───────────────
        # scale_pos_weight действует на класс с кодом 1. LabelEncoder кодирует
        # алфавитно, поэтому «какой класс позитивный» — вопрос факта, не допущения.
        _spw_cfg = float(self.model_training_parameters.get("scale_pos_weight", 1.0))
        _scope = str(self.freqai_info.get("cls_spw_scope", "global")).lower()
        if _scope not in ("global", "pattern"):
            raise OperationalException(
                f"freqai.cls_spw_scope='{_scope}' недопустим; 'global'|'pattern'")
        _pos_name = str(self.freqai_info.get("cls_pos_class", "tp"))
        if _spw_cfg != 1.0 or _scope == "pattern":
            if len(classes) != 2:
                raise OperationalException(
                    f"XGBoostClassifierSOLSPW [{dk.pair}]: scale_pos_weight определён только "
                    f"для БИНАРНОЙ задачи, а классов {len(classes)}: {classes}. "
                    f"Поставь dt_params.meta_class_mode='binary'."
                )
            if classes[1] != _pos_name:
                raise OperationalException(
                    f"XGBoostClassifierSOLSPW [{dk.pair}]: позитивный класс (код 1) = "
                    f"'{classes[1]}', а ожидался '{_pos_name}'. LabelEncoder кодирует "
                    f"алфавитно — сверх-вес ушёл бы не на тот класс. Переименуй классы "
                    f"или поправь freqai.cls_pos_class."
                )

        if self.freqai_info.get("data_split_parameters", {}).get("test_size", 0.1) == 0:
            eval_set = None
        else:
            test_features = data_dictionary["test_features"].to_numpy()
            test_labels_raw = data_dictionary["test_labels"].to_numpy()[:, 0]
            try:
                test_labels = pd.Series(le.transform(test_labels_raw), dtype="int64")
            except ValueError as e:
                raise OperationalException(
                    f"XGBoostClassifierSOLSPW [{dk.pair}]: в test-срезе класс, которого нет "
                    f"в train ({e}). Увеличь train_period_days или уменьши test_size."
                ) from e
            eval_set = [(test_features, test_labels)]

        # ── Отличие 1a: pattern sample weighting (правило #24) ─────────────
        sample_weight = np.asarray(
            data_dictionary["train_weights"], dtype=np.float32
        ).copy()
        pat_mask = self._pattern_mask(X_df)
        multiplier = float(self.freqai_info.get("cls_sample_weight_multiplier", 1.0))
        if multiplier > 1.0 and pat_mask.any():
            sample_weight[pat_mask] *= multiplier
            logger.info(
                "SOLSPW [%s]: pattern weight %d/%d баров × %.1f",
                dk.pair, int(pat_mask.sum()), len(pat_mask), multiplier,
            )

        # ── Отличие 3: диагностика калибровки ──────────────────────────────
        y_np = y.to_numpy()
        n_pos, n_neg = int((y_np == 1).sum()), int((y_np == 0).sum())
        w_pos = float(sample_weight[y_np == 1].sum())
        w_neg = float(sample_weight[y_np == 0].sum())
        bal_raw = n_neg / max(n_pos, 1)
        bal_w = w_neg / max(w_pos, 1e-9)
        logger.info(
            "SOLSPW [%s]: классы %s (код1='%s') | сырой баланс n_neg/n_pos=%.2f | "
            "взвешенный=%.2f | доля веса на паттерн-барах=%.1f%%",
            dk.pair, {classes[i]: int((y_np == i).sum()) for i in range(len(classes))},
            classes[1] if len(classes) > 1 else "—", bal_raw, bal_w,
            100.0 * sample_weight[pat_mask].sum() / max(sample_weight.sum(), 1e-9),
        )

        # ── Отличие 1b: scale_pos_weight, режим scope ──────────────────────
        _params = dict(self.model_training_parameters)
        if _scope == "pattern":
            # Множитель вручную и ТОЛЬКО на позитивных паттерн-барах (аналог Э2/Э4
            # scope=pattern). Штатный параметр изымаем, иначе множитель применится дважды.
            _params.pop("scale_pos_weight", None)
            if _spw_cfg != 1.0:
                sel = pat_mask & (y_np == 1)
                sample_weight[sel] *= _spw_cfg
                logger.info(
                    "SOLSPW [%s]: spw scope=pattern — ×%.2f на %d позитивных паттерн-барах "
                    "(взвешенный баланс после: %.2f)",
                    dk.pair, _spw_cfg, int(sel.sum()),
                    float(sample_weight[y_np == 0].sum())
                    / max(float(sample_weight[y_np == 1].sum()), 1e-9),
                )
        elif _spw_cfg != 1.0:
            logger.info(
                "SOLSPW [%s]: spw scope=global — scale_pos_weight=%.2f на все %d позитивных "
                "строк (сбалансированное по окну было бы %.2f)",
                dk.pair, _spw_cfg, n_pos, bal_w,
            )

        init_model = self.get_init_model(dk.pair)
        model = XGBClassifier(**_params)
        model.fit(
            X=X_df.to_numpy(), y=y, eval_set=eval_set,
            sample_weight=sample_weight, xgb_model=init_model,
        )
        return model
