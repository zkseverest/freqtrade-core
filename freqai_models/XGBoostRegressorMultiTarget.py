import logging
import os
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from xgboost import XGBRegressor

from freqtrade.freqai.base_models.BaseRegressionModel import BaseRegressionModel
from freqtrade.freqai.data_kitchen import FreqaiDataKitchen
from freqtrade.freqai.tensorboard import TBCallback


logger = logging.getLogger(__name__)


def _log_ic_curve(
    boosters: list,
    eval_set: list,
    n_estimators: int,
    tb_dir: str,
    step: int = 10,
    col_masks: list = None,
) -> None:
    """Вычисляет и логирует IC (Spearman ρ) кривую в TensorBoard после обучения.

    Использует iteration_range бустера(ов) — быстрее и надёжнее чем callback.
    Создаёт отдельный event-файл в той же папке что TBCallback.
    Принимает список бустеров: для одиночной модели — список из одного элемента,
    для seed-ансамбля (H4) — IC считается по усреднённым предсказаниям всех K бустеров.

    Как читать validation-ic:
      Растёт и плато → модель нашла устойчивый сигнал, n_estimators оптимален
      Растёт затем падает → переобучение, уменьши n_estimators до пика IC
      Всегда около 0 → нет сигнала, меняй фичи / таргет / пары
      train-ic >> val-ic (разрыв >3×) → оверфит, увеличь reg_lambda или min_child_weight
    """
    try:
        from torch.utils.tensorboard import SummaryWriter
        os.makedirs(tb_dir, exist_ok=True)

        prefixes = ["validation", "train"]
        dmats: list = []
        labels: list = []
        for X_ev, y_ev in eval_set:
            y_arr = np.asarray(y_ev)
            if y_arr.ndim == 1:
                y_arr = y_arr.reshape(-1, 1)  # → (n, 1) единый путь для single/multi
            # col_masks=None → одна общая DMatrix, реплицируем ссылку на всех бустеров.
            # col_masks задан (subspace) → своя DMatrix на колонках каждой под-модели.
            if col_masks is None:
                _dm = xgb.DMatrix(X_ev)
                dmats.append([_dm] * len(boosters))
            else:
                dmats.append([xgb.DMatrix(X_ev[_cols]) for _cols in col_masks])
            labels.append(y_arr)
        # Число таргетов: 1 (sharpe-only) или 2+ (DT double target). Логируем IC
        # ПО КАЖДОМУ таргету: t0 → "{prefix}-ic" (обратная совместимость с батареей v19),
        # t1+ → "{prefix}-ic-t{j}". Для DT t1 = ортогональный второй таргет — именно его
        # сигнал и проверяет батарея (без этого мерился бы только sharpe-t0).
        n_targets = labels[0].shape[1]

        with SummaryWriter(log_dir=tb_dir) as writer:
            for t in range(step, n_estimators + 1, step):
                for dmat_list, y_true, prefix in zip(dmats, labels, prefixes):
                    preds = []
                    for _bi, booster in enumerate(boosters):
                        y_pred = booster.predict(dmat_list[_bi], iteration_range=(0, t))
                        if y_pred.ndim == 1:
                            y_pred = y_pred.reshape(-1, 1)
                        preds.append(y_pred)
                    y_pred = np.mean(preds, axis=0)  # (n, n_targets)
                    for j in range(n_targets):
                        ic, _ = spearmanr(y_pred[:, j], y_true[:, j])
                        if np.isnan(ic):
                            continue
                        tag = f"{prefix}-ic" if j == 0 else f"{prefix}-ic-t{j}"
                        writer.add_scalar(tag, float(ic), t)
            writer.flush()

    except Exception as e:
        logger.warning(f"IC curve logging failed: {e}")


def _spearman_ic_eval_metric(y_true: np.ndarray, y_pred: np.ndarray, sample_weight=None) -> float:
    """Кастомная eval_metric для XGBoost: IC = Spearman ρ(pred, true) (H3).

    Активируется через model_training_parameters.eval_metric = "ic".
    Используется с EarlyStopping(metric_name="ic", maximize=True) — модель
    останавливается там, где ранговая корреляция предсказаний с факт. Sharpe
    максимальна, а не там, где минимальна RMSE (которая на Sharpe-таргете
    часто тянет к "среднему" предсказанию около нуля).
    sample_weight принимается, т.к. XGBoost sklearn API всегда передаёт его
    в custom eval_metric, но не используется — Spearman ρ невзвешенный.

    Возвращает только число: XGBoost sklearn API сам оборачивает результат
    в (__name__, value) через _metric_decorator — если вернуть здесь ещё и
    "ic" вторым элементом, получится вложенный кортеж и %f упадёт с TypeError.
    Имя метрики "ic" задаётся через __name__ (см. ниже).
    """
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred)
    if y_p.ndim > 1:
        y_p = y_p[:, 0]
    ic, _ = spearmanr(y_p.ravel(), y_t)
    return 0.0 if np.isnan(ic) else float(ic)


_spearman_ic_eval_metric.__name__ = "ic"


class _SeedEnsemble:
    """K независимых XGBRegressor с разными seed; predict() = среднее предсказаний (H4).

    Цель — снизить run-to-run дисперсию (σ_run), усредняя шум инициализации/
    подвыборки между K моделями. Активируется через
    model_training_parameters.seed_ensemble_k = K (K>1).
    FI-плоты для ансамбля не строятся (FreqAI не распознаёт класс) — это
    единственное известное ограничение.

    Z-16 (линия ZEC, 2026-08-10): агрегация настраивается ключом
    `seed_ensemble_agg` = "mean" (дефолт, прежнее поведение бит-в-бит) |
    "conservative". В консервативном режиме вход разрешает только СОГЛАСИЕ всех
    под-моделей: по метке, которую гейт сравнивает СНИЗУ (мета `&-trend_slope`),
    берётся минимум предсказаний; по метке-вето, сравниваемой СВЕРХУ (`&-mae`), —
    максимум. Остальные метки (например `&-vol_ratio`) остаются на среднем.
    `dirs` — список направлений по колонкам выхода: "min" | "max" | "mean".
    """

    def __init__(self, models: list, agg: str = "mean", dirs: list | None = None):
        self.models = models
        self.agg = agg
        self.dirs = dirs

    def predict(self, X):
        preds = np.stack([m.predict(X) for m in self.models], axis=0)
        if self.agg != "conservative":
            return preds.mean(axis=0)

        out = preds.mean(axis=0)
        if preds.ndim == 2:            # одна метка: (K, n)
            _dirs = self.dirs or ["mean"]
            if _dirs[0] == "min":
                out = preds.min(axis=0)
            elif _dirs[0] == "max":
                out = preds.max(axis=0)
            return out
        # multi-target: (K, n, T) — направление своё на каждую колонку
        for _j in range(preds.shape[2]):
            _d = self.dirs[_j] if self.dirs and _j < len(self.dirs) else "mean"
            if _d == "min":
                out[:, _j] = preds[:, :, _j].min(axis=0)
            elif _d == "max":
                out[:, _j] = preds[:, :, _j].max(axis=0)
        return out


class _SubspaceEnsemble:
    """K моделей, каждая на СЛУЧАЙНОМ подмножестве фич (feature-subspace, Пакет H / E3).

    Отличие от _SeedEnsemble: там K моделей на ВСЕХ фичах с разными seed; здесь —
    каждая под-модель видит только `frac` случайно выбранных колонок. Цель — «ширина
    через ансамбль подпространств» вместо одной широкой модели (тест effective-N).
    predict() = среднее предсказаний, каждая под-модель на СВОИХ колонках.
    Активация: model_training_parameters.feature_subspace_k = K (>1),
    feature_subspace_frac = доля колонок на под-модель (0<frac<=1, дефолт 0.4).
    col_masks — список списков ИМЁН колонок (пиклится вместе с моделью).
    """

    def __init__(self, models: list, col_masks: list):
        self.models = models
        self.col_masks = col_masks

    def predict(self, X):
        preds = []
        for _m, _cols in zip(self.models, self.col_masks):
            _Xs = X[_cols] if hasattr(X, "columns") else X[:, _cols]
            preds.append(_m.predict(_Xs))
        return np.stack(preds, axis=0).mean(axis=0)


class XGBoostRegressorMultiTarget(BaseRegressionModel):
    """
    User created prediction model. The class inherits IFreqaiModel, which
    means it has full access to all Frequency AI functionality. Typically,
    users would use this to override the common `fit()`, `train()`, or
    `predict()` methods to add their custom data handling tools or change
    various aspects of the training that cannot be configured via the
    top level config.json file.
    This is an exact copy of XGBoostRegressor kept for compatibility reasons.
    """

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        """
        User sets up the training and test data to fit their desired model here
        :param data_dictionary: the dictionary holding all data for train, test,
            labels, weights
        :param dk: The datakitchen object for the current coin/model
        """

        X = data_dictionary["train_features"]
        y = data_dictionary["train_labels"]

        # S4 негативный контроль (диагностическая батарея «4 сигнатуры»): перемешать
        # ТОЛЬКО train-таргет. eval_set ниже строится из test_labels (настоящих) и (X, y) —
        # шафл здесь ломает связь X↔y_train, но валидация (validation_0) остаётся честной,
        # поэтому val-IC покажет «пол шума» ≈ 0. Сид фиксирован → детерминизм при noise=0.
        if self.freqai_info.get("shuffle_target", False):
            _rng = np.random.default_rng(42)
            y = pd.DataFrame(_rng.permutation(y.values), columns=y.columns, index=y.index)
            logger.info(f"S4 shuffle_target: перемешано {len(y)} train-меток (seed=42)")

        if self.freqai_info.get("data_split_parameters", {}).get("test_size", 0.1) == 0:
            eval_set = None
            eval_weights = None
        else:
            eval_set = [(data_dictionary["test_features"], data_dictionary["test_labels"]), (X, y)]
            eval_weights = [data_dictionary["test_weights"], data_dictionary["train_weights"]]

        sample_weight = data_dictionary["train_weights"]

        # Pattern sample weighting: усилить вес паттерн-баров (PPR + PinBar) в N×.
        # Триггер — наличие %-ppr_*_mark или %-pinbar_*_mark в фичах.
        _ppr_weight_multiplier = self.freqai_info.get(
            "ppr_sample_weight_multiplier", 1.0
        )
        if _ppr_weight_multiplier > 1.0:
            _sw   = np.asarray(sample_weight, dtype=np.float32).copy()
            _mask = np.zeros(len(X), dtype=bool)

            for _col in (
                "%-ppr_long_mark", "%-ppr_short_mark",
                "%-pinbar_long_mark", "%-pinbar_short_mark",
                "%-ichimoku_long_mark", "%-ichimoku_short_mark",
            ):
                if _col in X.columns:
                    _mask |= X[_col].values > 0.5

            if _mask.any():
                _sw[_mask] *= _ppr_weight_multiplier
                logger.info(
                    f"Pattern sample weight: {int(_mask.sum())}/{len(_mask)} bars × {_ppr_weight_multiplier}"
                )
                sample_weight = _sw

        xgb_model = self.get_init_model(dk.pair)

        # Извлекаем early_stopping_rounds отдельно: в XGBoost 3.x он создаёт
        # внутренний callback, который теряется при model.set_params(callbacks=[...])
        _params = dict(self.model_training_parameters)

        # G6 (Interactions_Research §8): interaction_constraints по ИМЕНАМ признаков.
        # Конфиг: "interaction_constraint_groups": [[подстрока, ...], ...] — каждая группа
        # резолвится в индексы колонок X по вхождению подстроки. Признак вне всех групп
        # не сможет сочетаться ни с чем — группы должны покрывать все нужные колонки.
        _ic_groups = _params.pop("interaction_constraint_groups", None)
        if _ic_groups:
            _cols = list(X.columns)
            _idx_groups = []
            for _g in _ic_groups:
                _idx = sorted({_i for _i, _c in enumerate(_cols)
                               for _sub in _g if _sub in _c})
                if _idx:
                    _idx_groups.append(_idx)
            _covered = {_i for _gr in _idx_groups for _i in _gr}
            logger.info(
                f"G6 interaction_constraints: групп={len(_idx_groups)}, "
                f"покрыто {len(_covered)}/{len(_cols)} колонок"
            )
            _params["interaction_constraints"] = str(_idx_groups)

        # G5 (Interactions_Research §8): контекст-вес обучения. Конфиг:
        # "context_weight_col": подстрока имени колонки, "context_weight_w": сила (0..1).
        # Вес бара ×= 1 + w·(perc(col)−0.5)·2 — тяжелее в «хорошем» контексте.
        _cw_col = _params.pop("context_weight_col", None)
        _cw_w = float(_params.pop("context_weight_w", 0.5))
        if _cw_col:
            _matches = [c for c in X.columns if _cw_col in c]
            if len(_matches) == 1:
                _pct = X[_matches[0]].rank(pct=True).to_numpy(dtype=np.float32)
                _mult = 1.0 + _cw_w * (_pct - 0.5) * 2.0
                sample_weight = np.asarray(sample_weight, dtype=np.float32) * _mult
                logger.info(
                    f"G5 context weight: col={_matches[0]}, w={_cw_w}, "
                    f"вес [{_mult.min():.2f}..{_mult.max():.2f}]"
                )
            else:
                logger.warning(f"G5 context_weight_col='{_cw_col}': найдено {len(_matches)} колонок — пропуск")
        _early_stopping_rounds = _params.pop("early_stopping_rounds", None)
        # save_best=True (дефолт) откатывает к лучшей RMSE — на Sharpe-таргете даёт
        # нулевые предсказания (модель раунда ~12). Отключать через "early_stopping_save_best": false.
        _early_stopping_save_best = _params.pop("early_stopping_save_best", True)
        # H4: K независимых моделей с разными seed, predict() = среднее (см. _SeedEnsemble)
        _seed_ensemble_k = _params.pop("seed_ensemble_k", None)
        # Z-16: агрегация ансамбля — "mean" (дефолт) | "conservative" (согласие всех под-моделей)
        _seed_ensemble_agg = str(_params.pop("seed_ensemble_agg", "mean"))
        # Пакет H / E3: feature-subspace ансамбль (K моделей, каждая на frac случайных колонок)
        _subspace_k = _params.pop("feature_subspace_k", None)
        _subspace_frac = float(_params.pop("feature_subspace_frac", 0.4))
        _subspace = bool(_subspace_k) and int(_subspace_k) > 1

        # H3: ES по IC (Spearman ρ) вместо RMSE — eval_metric: "ic" в конфиге
        _es_metric_name = None
        _es_maximize = False
        if _params.get("eval_metric") == "ic":
            _params["eval_metric"] = _spearman_ic_eval_metric
            _es_metric_name = "ic"
            _es_maximize = True

        def _make_callbacks(with_tb: bool) -> list:
            _cb = [TBCallback(dk.data_path)] if with_tb else []
            if _early_stopping_rounds and eval_set is not None:
                from xgboost.callback import EarlyStopping as _XGBEarlyStopping
                _es_kwargs = dict(
                    rounds=_early_stopping_rounds,
                    save_best=_early_stopping_save_best,
                    # data_name='validation_0' — мониторим test set (eval_set[0]), а не train (eval_set[1])
                    data_name='validation_0',
                )
                if _es_metric_name:
                    _es_kwargs["metric_name"] = _es_metric_name
                    _es_kwargs["maximize"] = _es_maximize
                _cb.append(_XGBEarlyStopping(**_es_kwargs))
            return _cb

        if _subspace:
            _n_models = int(_subspace_k)
        else:
            _n_models = int(_seed_ensemble_k) if _seed_ensemble_k and _seed_ensemble_k > 1 else 1
        _base_seed = _params.pop("seed", 42)
        # Subspace: заранее выбрать колонки под каждую под-модель (детерминированно по seed)
        _all_cols = list(X.columns)
        _n_sub = max(1, int(round(_subspace_frac * len(_all_cols))))
        _col_masks: list = []
        _models = []
        for _i in range(_n_models):
            _p = dict(_params)
            _p["seed"] = _base_seed + _i
            if _subspace:
                _rng = np.random.default_rng(_base_seed + 1000 + _i)
                _cols = sorted(_rng.choice(_all_cols, size=_n_sub, replace=False).tolist())
                _Xi = X[_cols]
                _eval_i = [(ev[0][_cols], ev[1]) for ev in eval_set] if eval_set is not None else None
            else:
                _cols = _all_cols
                _Xi = X
                _eval_i = eval_set
            _col_masks.append(_cols)
            _m = XGBRegressor(**_p)
            _m.set_params(callbacks=_make_callbacks(with_tb=(_i == 0)))
            _m.fit(
                X=_Xi,
                y=y,
                sample_weight=sample_weight,
                eval_set=_eval_i,
                sample_weight_eval_set=eval_weights,
                xgb_model=xgb_model,
            )
            _models.append(_m)

        # IC-кривая: ПЕРЕД set_params(callbacks=[]) чтобы get_booster() работал корректно.
        # Для subspace передаём col_masks → каждая под-модель предсказывает на своих колонках.
        if eval_set is not None:
            _n = int(getattr(_models[0], "n_estimators", _params.get("n_estimators", 400)))
            _tb_dir = os.path.join(str(dk.data_path), "tensorboard")
            _log_ic_curve([m.get_booster() for m in _models], eval_set, _n, _tb_dir, step=10,
                          col_masks=(_col_masks if _subspace else None))

        # Очищаем callbacks перед сохранением на диск (после IC, чтобы booster был жив)
        for _m in _models:
            _m.set_params(callbacks=[])

        if _subspace:
            logger.info(
                f"Subspace ensemble: K={_n_models}, frac={_subspace_frac} "
                f"({_n_sub}/{len(_all_cols)} фич/под-модель)"
            )
            return _SubspaceEnsemble(_models, _col_masks)

        if _n_models > 1:
            logger.info(
                f"Seed ensemble: K={_n_models}, seeds={[_base_seed + i for i in range(_n_models)]}"
            )
            # Z-16: направление консервативной агрегации выводится из ИМЁН меток —
            # `&-mae` сравнивается сверху (вето) → max, мета сравнивается снизу → min.
            _dirs = None
            if _seed_ensemble_agg == "conservative":
                _labels = list(y.columns) if hasattr(y, "columns") else []
                _dirs = []
                for _lab in _labels:
                    _l = str(_lab).lower()
                    if "mae" in _l:
                        _dirs.append("max")
                    elif "trend_slope" in _l or "meta" in _l:
                        _dirs.append("min")
                    else:
                        _dirs.append("mean")
                logger.info(
                    f"Seed ensemble agg=conservative: {list(zip(_labels, _dirs))}"
                )
            return _SeedEnsemble(_models, agg=_seed_ensemble_agg, dirs=_dirs)

        return _models[0]
