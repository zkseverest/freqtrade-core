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
    """

    def __init__(self, models: list):
        self.models = models

    def predict(self, X):
        preds = np.stack([m.predict(X) for m in self.models], axis=0)
        return preds.mean(axis=0)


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


class XGBoostRegressorSOLUniq(BaseRegressionModel):
    """SOL-линия, Э2: XGBoostRegressorMultiTarget + веса-уникальности (López de Prado гл.4).

    Единственное отличие от общей модели — блок «Э2 UNIQ». Под флагом
    freqai.dt_params.use_uniqueness_weights: метка &-uniq (средняя уникальность события меты,
    пишется движком IchimokuSOL) ИСКЛЮЧАЕТСЯ из целей регрессии и переводится в sample_weight
    (нормировка к среднему 1.0 по train — обязательна, иначе min_child_weight в единицах суммы
    весов ужесточается ×1/ū). Общий freqai_models/XGBoostRegressorMultiTarget.py НЕ трогаем —
    он обслуживает bot23/R3 (изоляция линии SOL, как весь strategies_sol/).
    """

    UNIQ_COL = "&-uniq"
    # Э3: столбцы-веса, изымаемые из целей и переводимые в sample_weight (каждый ×, mean-1).
    # Колонки-метки, которые НЕ являются целями, а переводятся в sample_weight.
    #   &-uniq — уникальность (López de Prado гл.4.3–4.5)
    #   &-attr — return attribution (гл.4.7)
    #   &-pcw  — аналог class_weight (гл.4.8) для РЕГРЕССИОННОЙ меты: множитель на барах
    #            с прибыльным исходом (TP-first). Прямого scale_pos_weight здесь нет —
    #            он только для binary:logistic, а наша мета предсказывает исход в R.
    WEIGHT_COLS = ("&-uniq", "&-attr", "&-pcw")

    def train(self, unfiltered_df, pair: str, dk: FreqaiDataKitchen, **kwargs) -> Any:
        """Копия BaseRegressionModel.train с ОДНОЙ вставкой «Э2 UNIQ»: изъять &-uniq из меток
        СРАЗУ после make_train_test_datasets — до fit_labels и label_pipeline. Иначе:
          • MinMaxScaler масштабирует ū в [−1,1] → fit() получил бы не сырую уникальность;
          • &-uniq осталась бы в dk.label_list → predict ждал бы 3-е предсказание (форма ломается).
        Сырые значения ū кладутся на self для sample_weight в fit()."""
        import time as _time
        logger.info(f"-------------------- Starting training {pair} --------------------")
        _t0 = _time.time()

        features_filtered, labels_filtered = dk.filter_features(
            unfiltered_df, dk.training_features_list, dk.label_list, training_filter=True)
        _sd = unfiltered_df["date"].iloc[0].strftime("%Y-%m-%d")
        _ed = unfiltered_df["date"].iloc[-1].strftime("%Y-%m-%d")
        logger.info(f"-------------------- Training on data from {_sd} to {_ed} --------------------")

        dd = dk.make_train_test_datasets(features_filtered, labels_filtered)

        # ── Э2/Э3: изъять сырые метки-веса (&-uniq, &-attr) ДО конвейеров ──
        # (иначе MinMaxScaler масштабирует их и predict ждёт лишние предсказания).
        self._wtrain: dict = {}
        self._wtest: dict = {}
        for _wc in self.WEIGHT_COLS:
            if _wc in dd["train_labels"].columns:
                self._wtrain[_wc] = dd["train_labels"][_wc].to_numpy(dtype=np.float64).copy()
                dd["train_labels"] = dd["train_labels"].drop(columns=[_wc])
                if _wc in dd["test_labels"].columns:
                    self._wtest[_wc] = dd["test_labels"][_wc].to_numpy(dtype=np.float64).copy()
                    dd["test_labels"] = dd["test_labels"].drop(columns=[_wc])
                dk.label_list = [c for c in dk.label_list if c != _wc]
        if self._wtrain:
            logger.info(f"Э2/Э3: изъяты веса {list(self._wtrain)}; label_list={dk.label_list}")

        if not self.freqai_info.get("fit_live_predictions_candles", 0) or not self.live:
            dk.fit_labels()
        dk.feature_pipeline = self.define_data_pipeline(threads=dk.thread_count)
        dk.label_pipeline = self.define_label_pipeline(threads=dk.thread_count)

        (dd["train_features"], dd["train_labels"], dd["train_weights"]) = \
            dk.feature_pipeline.fit_transform(
                dd["train_features"], dd["train_labels"], dd["train_weights"])
        dd["train_labels"], _, _ = dk.label_pipeline.fit_transform(dd["train_labels"])

        if self.freqai_info.get("data_split_parameters", {}).get("test_size", 0.1) != 0:
            (dd["test_features"], dd["test_labels"], dd["test_weights"]) = \
                dk.feature_pipeline.transform(
                    dd["test_features"], dd["test_labels"], dd["test_weights"])
            dd["test_labels"], _, _ = dk.label_pipeline.transform(dd["test_labels"])

        logger.info(f"Training model on {len(dd['train_features'].columns)} features")
        logger.info(f"Training model on {len(dd['train_features'])} data points")
        model = self.fit(dd, dk)
        logger.info(f"-------------------- Done training {pair} "
                    f"({_time.time() - _t0:.2f} secs) --------------------")
        return model

    def predict(self, unfiltered_df, dk: FreqaiDataKitchen, **kwargs):
        """Изъять метки-веса из `dk.label_list` ПЕРЕД предсказанием.

        ⚠️ LIVE-критично (найдено при деплое bot24, 2026-08-03). В `train()` мы убираем
        `&-uniq`/`&-attr` из целей, поэтому модель выдаёт N предсказаний. Но в live `dk.label_list`
        пересобирается из датафрейма (`find_labels` берёт ВСЕ колонки с «&»), а стратегия под
        флагом `use_uniqueness_weights` снова эмитит `&-uniq` → список содержит N+1 имя →
        `np.reshape(predictions, (-1, len(dk.label_list)))` падает с
        `ValueError: cannot reshape array of size ... into shape (N+1)`.
        В бэктесте не проявляется: там `dk` переживает обучение и список уже усечён.
        Фильтр идемпотентен — если весов в списке нет, поведение не меняется.
        """
        dk.label_list = [c for c in dk.label_list if c not in self.WEIGHT_COLS]
        return super().predict(unfiltered_df, dk, **kwargs)

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        """
        User sets up the training and test data to fit their desired model here
        :param data_dictionary: the dictionary holding all data for train, test,
            labels, weights
        :param dk: The datakitchen object for the current coin/model
        """

        X = data_dictionary["train_features"]
        y = data_dictionary["train_labels"]

        # Э2/Э3: сырые метки-веса изъяты в train() (self._wtrain); применяются ниже.
        _wtrain = getattr(self, "_wtrain", {}) or {}
        _wtest = getattr(self, "_wtest", {}) or {}
        _use_uniq = bool(_wtrain)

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

        # ── Э2 UNIQ: домножить веса на нормированную уникальность ──────────────
        # Нормировка к среднему 1.0 ПО TRAIN обязательна (ТЗ): min_child_weight=100 считается
        # в единицах суммы весов; сырые ū≈0.13 ужесточили бы его ×7.6 и результат был бы про
        # схлопнутые деревья, а не про уникальность.
        if _use_uniq:
            # Каждый слой (ū, attribution) нормируется к среднему 1.0 и перемножается.
            # ВАЖНО: множители уже mean=1.0 — sample_weight ПОСЛЕ умножения НЕ ренормируем,
            # иначе сместился бы общий масштаб (min_child_weight в единицах суммы весов) и
            # контроль ū≡1.0 не воспроизвёл бы baseline (проверено 2026-07-28).
            #
            # A8 (uniqueness_norm_scope): область нормировки множителя.
            #   "all"     — среднее по ВСЕМ барам (дефолт). Побочно: внепаттерновые бары (ū=1.0)
            #               получают max-множитель, доля веса на паттерне падает 83%→40%.
            #   "pattern" — среднее ТОЛЬКО среди паттерн-баров, вне паттерна множитель ровно 1.0.
            #               Тогда ×3-баланс паттерн/фон сохраняется, уникальность перераспределяет
            #               вес ТОЛЬКО внутри событий (чистый López de Prado). Разводит вклад
            #               уникальности от вклада сдвига веса на фон.
            _scope = str(self.freqai_info.get("dt_params", {}).get(
                "uniqueness_norm_scope", "all")).lower()

            def _pattern_mask(feat) -> np.ndarray:
                m = np.zeros(len(feat), dtype=bool)
                for _c in ("%-ichimoku_long_mark", "%-ichimoku_short_mark"):
                    if _c in feat.columns:
                        m |= feat[_c].to_numpy() > 0.5
                return m

            def _norm(vec: np.ndarray, mask: np.ndarray) -> np.ndarray:
                v = np.asarray(vec, dtype=np.float64).copy()
                v[~np.isfinite(v)] = 1.0
                if _scope == "pattern":
                    out = np.ones_like(v)
                    if mask.any():
                        out[mask] = v[mask] / max(v[mask].mean(), 1e-9)
                    return out
                return v / max(v.mean(), 1e-9)

            _mp = _pattern_mask(X)
            _mpe = _pattern_mask(data_dictionary["test_features"]) if eval_weights is not None else None
            _sw = np.asarray(sample_weight, dtype=np.float64)
            _swe = np.asarray(eval_weights[0], dtype=np.float64) if eval_weights is not None else None
            for _wc in self.WEIGHT_COLS:
                if _wc not in _wtrain:
                    continue
                _u = _norm(_wtrain[_wc], _mp)
                logger.info(f"Э2/Э3 слой {_wc} [scope={_scope}]: множитель "
                            f"std={_u.std():.3f} min={_u.min():.3f} max={_u.max():.3f} "
                            f"(сырой mean={np.nanmean(_wtrain[_wc]):.3f})")
                _sw = _sw * _u
                if _swe is not None and _wc in _wtest:
                    _swe = _swe * _norm(_wtest[_wc], _mpe)
            sample_weight = _sw.astype(np.float32)
            _pshare = 100.0 * _sw[_mp].sum() / max(_sw.sum(), 1e-9)
            logger.info(f"Э2/Э3 итог вес [scope={_scope}]: mean={sample_weight.mean():.3f} "
                        f"std={sample_weight.std():.3f} max={sample_weight.max():.3f} "
                        f"| доля веса на паттерн-барах={_pshare:.1f}%")
            if eval_weights is not None:
                eval_weights = [_swe, sample_weight]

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
            return _SeedEnsemble(_models)

        return _models[0]
