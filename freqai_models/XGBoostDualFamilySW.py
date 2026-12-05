"""
XGBoostDualFamilySW — двухсемейная модель: регрессия (мета/vol/MAE) + классификатор в одном fit
================================================================================================

M6 матрицы IchimokuFreqAI (2026-07-16). Мотив: скрин комбинаций 2026-07-15 показал, что
регрессионная мета и 3-классовый классификатор ловят РАЗНЫЕ сделки (пересечение 14–19%),
и логика ИЛИ даёт максимум прибыли: (Ri>0.7 OR C>0.4) & MAE<1.0 = +31.8R/37.0R/23.7R.
Нативная реализация требует обе семьи в одной модели — FreqAI не умеет два модельных
класса в одной стратегии.

Устройство:
- Наследует BaseClassifierModel — у него НЕТ label-pipeline (метки не масштабируются),
  поэтому смешанные метки (float-головы + строковый класс) проходят без поломки
  MinMaxScaler. Регрессионные головы обучаются на СЫРЫХ значениях меток (R-единицы,
  перцентили) — пороги гейтов в стратегии остаются в тех же единицах, что у
  BaseRegressionModel (тот масштабирует и обратно-восстанавливает — итог одинаков).
- fit(): колонки train_labels делятся по dtype: object → классификатор (LabelEncoder,
  XGBClassifier, softprob), числовые → мульти-таргет XGBRegressor.
- seed_ensemble_k поддержан для ОБЕИХ семей (K регрессоров + K классификаторов,
  предсказания усредняются) — конвенция линии Ichimoku.
- Pattern sample weighting: ppr_sample_weight_multiplier — для регрессионных голов,
  cls_sample_weight_multiplier — для классификатора (fallback на ppr_, если cls_ не задан).
- predict(): возвращает регрессионные предсказания (колонки голов), класс-предсказание
  (&-cls_m3) и вероятности классов колонками с именами классов ('tp'/'sl'/'timeout') —
  стратегия гейтит по '&-trend_slope', 'tp' и '&-mae'.
- IC-кривая (validation-ic) логируется для регрессионных голов через _log_ic_curve
  из XGBoostRegressorMultiTarget (если модуль доступен) — теги те же, что у остальных
  прогонов линии.

Правила классификатора (#35) те же, что у XGBoostClassifierSW: строковые метки,
полнота классов в окне (cls_expected_classes), NaN = хвост.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas import DataFrame
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier, XGBRegressor

from freqtrade.exceptions import OperationalException
from freqtrade.freqai.base_models.BaseClassifierModel import BaseClassifierModel
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen

logger = logging.getLogger(__name__)

# Mark-колонки паттерн-взвешивания (конвенция проекта)
_MARK_COLS = (
    "%-ppr_long_mark", "%-ppr_short_mark",
    "%-pinbar_long_mark", "%-pinbar_short_mark",
    "%-ichimoku_long_mark", "%-ichimoku_short_mark",
)


class _DualFamilyEnsemble:
    """K XGBRegressor (мульти-таргет) + K XGBClassifier; предсказания = среднее по K.

    Пиклится вместе с моделью (joblib). class_names — строковые имена классов в порядке
    LabelEncoder (порядок колонок вероятностей).
    """

    def __init__(self, regs: list, clss: list, class_names: list,
                 reg_label_names: list, cls_label_name: str):
        self.regs = regs
        self.clss = clss
        self.class_names = class_names
        self.reg_label_names = reg_label_names
        self.cls_label_name = cls_label_name

    def predict_reg(self, X) -> np.ndarray:
        preds = []
        for m in self.regs:
            p = m.predict(X)
            if p.ndim == 1:
                p = p.reshape(-1, 1)
            preds.append(p)
        return np.mean(preds, axis=0)  # (n, n_reg_targets)

    def predict_proba_mean(self, X) -> np.ndarray:
        Xn = X.to_numpy() if hasattr(X, "to_numpy") else X
        return np.mean([m.predict_proba(Xn) for m in self.clss], axis=0)  # (n, n_classes)


class XGBoostDualFamilySW(BaseClassifierModel):
    """Двухсемейная модель: мульти-таргет регрессия + 3-классовый классификатор в одном fit."""

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        X: pd.DataFrame = data_dictionary["train_features"]
        y_df: pd.DataFrame = data_dictionary["train_labels"]

        # ── Разделение меток по семействам ──
        # ⚠️ dtype ненадёжен: kitchen собирает смешанные метки в object-колонки — поэтому
        # класс определяем по СОДЕРЖИМОМУ (строковые значения), с приоритетом имени &-cls_m3.
        def _is_str_col(col: str) -> bool:
            v = y_df[col].dropna()
            return len(v) > 0 and isinstance(v.iloc[0], str)

        cls_cols = (["&-cls_m3"] if "&-cls_m3" in y_df.columns
                    else [c for c in y_df.columns if _is_str_col(c)])
        reg_cols = [c for c in y_df.columns if c not in cls_cols]
        if len(cls_cols) != 1 or not reg_cols:
            raise OperationalException(
                f"XGBoostDualFamilySW: ожидаю ровно 1 строковую метку (класс) и ≥1 числовую "
                f"(головы), получено cls={cls_cols}, reg={reg_cols}. Проверь set_freqai_targets "
                f"(dt_params.use_dual_family)."
            )
        cls_col = cls_cols[0]
        y_reg = y_df[reg_cols].astype(np.float32)  # object → float (числовые головы)
        y_cls_raw = y_df[cls_col].to_numpy()

        # ── Проверки классификатора (правило #35, как в XGBoostClassifierSW) ──
        if len(y_cls_raw) and isinstance(y_cls_raw[0], (int, float, np.integer, np.floating)):
            raise OperationalException(
                "XGBoostDualFamilySW: метки класса числовые — нужны СТРОКОВЫЕ ('tp'/'sl'/...)."
            )
        window_classes = sorted(pd.Series(y_cls_raw).dropna().unique().tolist())
        expected = self.freqai_info.get("cls_expected_classes", [])
        if expected and window_classes != sorted(str(c) for c in expected):
            raise OperationalException(
                f"XGBoostDualFamilySW [{dk.pair}]: классы окна {window_classes} != ожидаемым "
                f"{sorted(expected)} (риск тихой переклейки вероятностей, GitHub #10653)."
            )
        le = LabelEncoder()
        y_cls = pd.Series(le.fit_transform(y_cls_raw), dtype="int64")
        class_names = [str(c) for c in le.classes_]

        # ── Веса: базовые + pattern weighting (регрессия и классификатор по своим ключам) ──
        base_w = np.asarray(data_dictionary["train_weights"], dtype=np.float32)
        mask = np.zeros(len(X), dtype=bool)
        for col in _MARK_COLS:
            if col in X.columns:
                mask |= X[col].to_numpy() > 0.5   # после MinMax(-1,1): единицы > 0.5
        reg_mult = float(self.freqai_info.get("ppr_sample_weight_multiplier", 1.0))
        cls_mult = float(self.freqai_info.get(
            "cls_sample_weight_multiplier",
            self.freqai_info.get("ppr_sample_weight_multiplier", 1.0)))
        w_reg, w_cls = base_w.copy(), base_w.copy()
        if mask.any():
            if reg_mult > 1.0:
                w_reg[mask] *= reg_mult
            if cls_mult > 1.0:
                w_cls[mask] *= cls_mult
            logger.info(
                "XGBoostDualFamilySW [%s]: pattern weight %d/%d bars (reg ×%.1f, cls ×%.1f)",
                dk.pair, int(mask.sum()), len(mask), reg_mult, cls_mult,
            )
        logger.info("XGBoostDualFamilySW [%s]: классы train-окна %s",
                    dk.pair, pd.Series(y_cls_raw).value_counts().to_dict())

        # ── eval-set (test_size > 0) ──
        eval_reg = None
        eval_cls = None
        if self.freqai_info.get("data_split_parameters", {}).get("test_size", 0.1) != 0:
            X_test = data_dictionary["test_features"]
            yt_df = data_dictionary["test_labels"]
            eval_reg = [(X_test, yt_df[reg_cols].astype(np.float32)), (X, y_reg)]
            try:
                yt_cls = pd.Series(le.transform(yt_df[cls_col].to_numpy()), dtype="int64")
                eval_cls = [(X_test.to_numpy(), yt_cls)]
            except ValueError as e:
                raise OperationalException(
                    f"XGBoostDualFamilySW [{dk.pair}]: в test-срезе класс, которого нет в train "
                    f"({e}). Увеличь train_period_days или уменьши test_size."
                ) from e

        # ── Параметры: общие; классификатору убираем регрессионные ключи ──
        params = dict(self.model_training_parameters)
        k = int(params.pop("seed_ensemble_k", 1) or 1)
        base_seed = int(params.pop("seed", 42))
        params.pop("early_stopping_rounds", None)
        params.pop("early_stopping_save_best", None)
        reg_params = dict(params)                      # eval_metric (rmse) остаётся регрессии
        cls_params = dict(params)
        cls_params.pop("eval_metric", None)            # rmse ломает multi-class eval

        regs, clss = [], []
        for i in range(max(1, k)):
            rp = dict(reg_params); rp["seed"] = base_seed + i
            m = XGBRegressor(**rp)
            m.fit(X=X, y=y_reg, sample_weight=w_reg, eval_set=eval_reg, verbose=False)
            regs.append(m)
            cp = dict(cls_params); cp["seed"] = base_seed + i
            c = XGBClassifier(**cp)
            c.fit(X=X.to_numpy(), y=y_cls, sample_weight=w_cls, eval_set=eval_cls, verbose=False)
            clss.append(c)
        if k > 1:
            logger.info("XGBoostDualFamilySW: seed ensemble K=%d (обе семьи)", k)

        # ── IC-кривая регрессионных голов (теги validation-ic{,-tN}, как у всей линии) ──
        if eval_reg is not None:
            try:
                import os
                from freqtrade.freqai.prediction_models.XGBoostRegressorMultiTarget import (
                    _log_ic_curve,
                )
                _n = int(reg_params.get("n_estimators", 400))
                _log_ic_curve([m.get_booster() for m in regs], eval_reg, _n,
                              os.path.join(str(dk.data_path), "tensorboard"), step=10)
            except Exception as e:  # телеметрия не должна ронять обучение
                logger.warning("XGBoostDualFamilySW: IC curve skipped: %s", e)

        return _DualFamilyEnsemble(regs, clss, class_names, list(reg_cols), cls_col)

    def predict(
        self, unfiltered_df: DataFrame, dk: FreqaiDataKitchen, **kwargs
    ) -> tuple[DataFrame, npt.NDArray[np.int_]]:
        """Регрессионные головы + класс + вероятности классов одним DataFrame."""
        dk.find_features(unfiltered_df)
        filtered_df, _ = dk.filter_features(
            unfiltered_df, dk.training_features_list, training_filter=False
        )
        dk.data_dictionary["prediction_features"] = filtered_df
        dk.data_dictionary["prediction_features"], outliers, _ = dk.feature_pipeline.transform(
            dk.data_dictionary["prediction_features"], outlier_check=True
        )
        Xp = dk.data_dictionary["prediction_features"]

        model: _DualFamilyEnsemble = self.model
        reg_preds = model.predict_reg(Xp)              # (n, n_reg)
        proba = model.predict_proba_mean(Xp)           # (n, n_classes)

        pred_df = DataFrame(index=np.arange(len(Xp)))
        for j, name in enumerate(model.reg_label_names):
            pred_df[name] = reg_preds[:, j]
        cls_idx = np.argmax(proba, axis=1)
        pred_df[model.cls_label_name] = np.asarray(model.class_names, dtype=object)[cls_idx]
        for j, name in enumerate(model.class_names):
            pred_df[name] = proba[:, j]

        if dk.feature_pipeline["di"]:
            dk.DI_values = dk.feature_pipeline["di"].di_values
        else:
            dk.DI_values = np.zeros(outliers.shape[0])
        dk.do_predict = outliers
        return (pred_df, dk.do_predict)
