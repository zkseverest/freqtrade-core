"""
CascadeMetaXGB — каскад из двух моделей (meta-labeling, «Путь A»).
================================================================================
Журнал исследования: strategies/PPRFreqAI_1h_ATR_MC_traj_slope.md

Идея (§2.2 журнала): первая модель (traj_slope, колонка &-fwd_sharpe) даёт направленный
сигнал; вторая (мета, колонка &-mc_outcome) учится на ИСХОДЕ входа по знаку первой и видит
её предсказание как фичу → оценивает «дойдёт ли вход до прибыли».

Против утечки (что убило апрельский C6): мета учится НЕ на train-предсказаниях первой
(смещены), а на OUT-OF-FOLD (purged K-fold с зазором). См. _purged_oof().

── Пакет «сигнал меты» (Фаза 3, 2026-06-24) ───────────────────────────────────
Фаза 2 показала: бинарная метка + все 34 фичи + сырой predict → мета слабее t0. Правки:
  • метка исхода — градуированная (rmultiple/mfe_mae), задаётся в СТРАТЕГИИ (set_freqai_targets);
  • ОТБОР фич меты (cascade_params.meta_features) — курированный контекстный набор по СТЕМАМ
    (подстрока имени; имена с пер-парным суффиксом _gen_<PAIR>). [] = все фичи;
  • клип predict (cascade_params.clip_pred_q — квантиль) + |predict| как фича (pred_abs).
Первая модель ВСЕГДА на полном наборе F0nf (идентична s4); отбор/клип — только для меты.

Конфиг (freqai.cascade_params):
  "k_folds":3, "embargo":48, "min_meta_samples":100,
  "meta_features": ["sm_vov_72","1d_atr_pct",...]  — стемы фич меты ([] = все),
  "clip_pred_q": 0.01      — клип predict к [q, 1−q] квантилям OOF (0 = без клипа),
  "pred_abs": true         — добавить |predict| (уверенность) как фичу,
  "meta_model_params": {...}.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
from xgboost import XGBRegressor

from freqtrade.freqai.data_kitchen import FreqaiDataKitchen

# Абсолютный импорт родителя: на VPS кастомные модели монтируются ОТДЕЛЬНЫМИ файлами
# в встроенный пакет freqtrade.freqai.prediction_models (см. docker-compose volume).
from freqtrade.freqai.prediction_models.XGBoostRegressorMultiTarget import (
    XGBoostRegressorMultiTarget,
)

logger = logging.getLogger(__name__)

# Имя колонки метки исхода (мета). Совпадает с set_freqai_targets стратегии.
_META_COL = "&-mc_outcome"
# Значение при отключённой мете: выше любого порога гейта → вход не блокируется.
_NEUTRAL_META = 1e3


def _match_cols(columns: list[str], stems: list[str]) -> list[str]:
    """Колонки меты по СТЕМАМ (подстрока, сохраняя порядок columns). [] стемов → все колонки.
    Стемы матчатся по подстроке, т.к. имена фич несут пер-парный суффикс _gen_<PAIR>_1h."""
    if not stems:
        return list(columns)
    return [c for c in columns if any(s in c for s in stems)]


class _ConstMeta:
    """Заглушка меты: нейтральная константа (гейт пропускает все входы)."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        n = len(X) if hasattr(X, "__len__") else X.shape[0]
        return np.full(n, _NEUTRAL_META, dtype=np.float32)


class _CascadeModel:
    """Обёртка двух моделей. predict() отдаёт колонки в порядке label_order: мета-колонка →
    meta_score, остальные → предсказание первой. Мета-вход строится из ОТОБРАННЫХ по стемам
    фич + клипнутый predict (+ |predict|). feature_importances_ делегируется первой модели."""

    def __init__(self, primary: Any, meta: Any, label_order: list[str], meta_col: str,
                 meta_stems: list[str], clip_lo: float, clip_hi: float, pred_abs: bool) -> None:
        self.primary = primary
        self.meta = meta
        self.label_order = label_order
        self.meta_col = meta_col
        self.meta_stems = meta_stems
        self.clip_lo = clip_lo
        self.clip_hi = clip_hi
        self.pred_abs = pred_abs

    @property
    def feature_importances_(self) -> Any:
        return getattr(self.primary, "feature_importances_", None)

    def _meta_input(self, X: Any, p_prim: np.ndarray) -> np.ndarray:
        p_c = np.clip(p_prim, self.clip_lo, self.clip_hi)
        if hasattr(X, "columns"):
            cols = _match_cols(list(X.columns), self.meta_stems)
            Xmeta = X[cols].values
        else:
            Xmeta = np.asarray(X)  # нет имён → все колонки (fallback)
        parts = [Xmeta, p_c.reshape(-1, 1)]
        if self.pred_abs:
            parts.append(np.abs(p_c).reshape(-1, 1))
        return np.column_stack(parts)

    def predict(self, X: Any) -> np.ndarray:
        Xv = X.values if hasattr(X, "values") else np.asarray(X)
        p_prim = np.asarray(self.primary.predict(Xv)).reshape(len(Xv), -1)[:, 0]
        p_meta = np.asarray(self.meta.predict(self._meta_input(X, p_prim))).ravel()
        cols = [p_meta if name == self.meta_col else p_prim for name in self.label_order]
        return np.column_stack(cols)


class CascadeMetaXGB(XGBoostRegressorMultiTarget):
    """Каскад traj_slope → мета(исход). Наследует sample_weight/seed-ensemble/IC от родителя."""

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        X = data_dictionary["train_features"]
        Y = data_dictionary["train_labels"]
        label_order = list(Y.columns)

        if _META_COL not in label_order:
            logger.warning("CascadeMetaXGB: нет %s в таргетах — обычный fit()", _META_COL)
            return super().fit(data_dictionary, dk, **kwargs)

        prim_cols = [c for c in label_order if c != _META_COL]
        sw = self._pattern_sample_weight(
            X, np.asarray(data_dictionary["train_weights"], dtype=np.float32)
        )

        cfg = self.freqai_info.get("cascade_params", {})
        K = int(cfg.get("k_folds", 3))
        embargo = int(cfg.get("embargo", 48))
        prim_params = self._primary_params()

        # ── 1. OOF-предсказания первой модели (purged K-fold с зазором) ──
        y_prim = Y[prim_cols[0]].values.astype(np.float32)
        oof = self._purged_oof(np.asarray(X.values), y_prim, sw, prim_params, K, embargo)

        # ── 2. Финальная первая модель — через машинерию родителя (полный набор F0nf, = s4) ──
        dd_prim = dict(data_dictionary)
        dd_prim["train_labels"] = Y[prim_cols]
        _test_y = data_dictionary.get("test_labels")
        if _test_y is not None and len(_test_y):
            dd_prim["test_labels"] = _test_y[prim_cols]
        primary = super().fit(dd_prim, dk, **kwargs)

        # ── 3. Мета: отбор фич по стемам + клип predict + |predict| → метка исхода ──
        stems = list(cfg.get("meta_features", []))
        meta_cols = _match_cols(list(X.columns), stems)
        clip_q = float(cfg.get("clip_pred_q", 0.0))
        pred_abs = bool(cfg.get("pred_abs", True))
        if clip_q > 0:
            _ok_oof = oof[np.isfinite(oof)]
            lo = float(np.quantile(_ok_oof, clip_q)) if len(_ok_oof) else -np.inf
            hi = float(np.quantile(_ok_oof, 1 - clip_q)) if len(_ok_oof) else np.inf
        else:
            lo, hi = -np.inf, np.inf

        y_meta = Y[_META_COL].values.astype(np.float32)
        oof_c = np.clip(oof, lo, hi)
        parts = [X[meta_cols].values, oof_c.reshape(-1, 1)]
        if pred_abs:
            parts.append(np.abs(oof_c).reshape(-1, 1))
        Xm = np.column_stack(parts)

        ok = np.isfinite(oof) & np.isfinite(y_meta)
        n_ok = int(ok.sum())
        if n_ok < int(cfg.get("min_meta_samples", 100)):
            logger.warning("CascadeMetaXGB: мало строк меты (%d) — мета off (passthrough)", n_ok)
            return _CascadeModel(primary, _ConstMeta(), label_order, _META_COL, stems, lo, hi, pred_abs)

        meta = XGBRegressor(**self._meta_params(cfg))
        meta.fit(Xm[ok], y_meta[ok], sample_weight=sw[ok])
        logger.info(
            "CascadeMetaXGB: мета обучена на %d строках (фич=%d+%d, K=%d, clipq=%.3g, метка mean=%.3f)",
            n_ok, len(meta_cols), 2 if pred_abs else 1, K, clip_q, float(np.nanmean(y_meta[ok])),
        )
        return _CascadeModel(primary, meta, label_order, _META_COL, stems, lo, hi, pred_abs)

    # ── helpers ───────────────────────────────────────────────────────────────
    def _pattern_sample_weight(self, X: Any, base: np.ndarray) -> np.ndarray:
        """Усиление веса паттерн-баров (PPR/PinBar) в N× — копия логики родителя."""
        mult = float(self.freqai_info.get("ppr_sample_weight_multiplier", 1.0))
        sw = np.asarray(base, dtype=np.float32).copy()
        if mult > 1.0:
            mask = np.zeros(len(X), dtype=bool)
            for col in ("%-ppr_long_mark", "%-ppr_short_mark",
                        "%-pinbar_long_mark", "%-pinbar_short_mark"):
                if col in X.columns:
                    mask |= X[col].values > 0.5
            if mask.any():
                sw[mask] *= mult
        return sw

    def _primary_params(self) -> dict:
        """Параметры XGBRegressor для OOF-моделей: model_training_parameters без спец-ключей."""
        p = dict(self.model_training_parameters)
        for k in ("early_stopping_rounds", "early_stopping_save_best", "seed_ensemble_k"):
            p.pop(k, None)
        if p.get("eval_metric") == "ic":
            p.pop("eval_metric")
        p.setdefault("n_jobs", 2)
        return p

    @staticmethod
    def _meta_params(cfg: dict) -> dict:
        """Гиперпараметры меты. Дефолт обновлён 2026-06-24: БОЛЬШЕ ёмкости / МЕНЬШЕ регуляризации
        (n_estimators 200→600, max_depth 4→5, min_child_weight 20→5, reg_lambda 1.0→0.5) +
        colsample_bytree 0.8→0.5 (≈ половина фич на дерево — мягкое сокращение без отбрасывания
        сигнала). Полностью переопределяемо через cascade_params.meta_model_params."""
        params = dict(
            n_estimators=600, max_depth=5, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.5, min_child_weight=5,
            reg_lambda=0.5, reg_alpha=0.0, n_jobs=2, verbosity=0,
        )
        params.update(cfg.get("meta_model_params", {}))
        return params

    @staticmethod
    def _purged_oof(X: np.ndarray, y: np.ndarray, sw: np.ndarray,
                    params: dict, K: int, embargo: int) -> np.ndarray:
        """Out-of-fold предсказания по непрерывным блокам с purging (зазор ±embargo)."""
        n = len(X)
        oof = np.full(n, np.nan, dtype=np.float32)
        if n < (K * (embargo + 5)):
            return oof
        fold = n // K
        for k in range(K):
            v0 = k * fold
            v1 = (k + 1) * fold if k < K - 1 else n
            train_mask = np.ones(n, dtype=bool)
            train_mask[max(0, v0 - embargo): min(n, v1 + embargo)] = False
            tr = np.where(train_mask)[0]
            if len(tr) < 50:
                continue
            m = XGBRegressor(**params)
            m.fit(X[tr], y[tr], sample_weight=sw[tr])
            oof[v0:v1] = m.predict(X[v0:v1])
        return oof
