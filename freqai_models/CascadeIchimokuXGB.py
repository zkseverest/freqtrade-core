"""
CascadeIchimokuXGB v2 — конфигурируемый двухстадийный каскад (матрица этапа 14b)
=================================================================================

v1 (K0) тестировал ОДНУ конфигурацию: обе стадии на metaRi-фичах, Stage-1 = MAE+cls.
v2 (по требованию пользователя 2026-07-16): состав обеих стадий задаётся конфигом —
разные таргеты Stage-1, РАЗДЕЛЬНЫЕ фичсеты стадий.

Схема:
  Stage-1: головы из `cascade_params.s1_heads` обучаются на СВОИХ фичах
           (`s1_features`) с purged out-of-fold (K блоков, зазор ±embargo);
  Stage-2: мета-регрессор (&-trend_slope) на [`s2_features` + OOF-предсказания Stage-1].
  Прочие метки (vol/MAE/regime вне s1_heads) — вспомогательная мульти-таргет регрессия
  на ВСЕХ фичах (их предсказания нужны стратегии: MAE-вето и т.п.).

cascade_params:
  "s1_heads":    список голов Stage-1: имена меток ("&-vol_ratio", "&-regime", "&-mae")
                 и/или "cls" (3-классовый классификатор &-cls_m3, фича = P(tp));
  "s1_features": список фич Stage-1 в формате "{group}__{col}" ([] = все);
  "s2_features": список базовых фич Stage-2 ([] = все);
  "k_folds" (3), "embargo" (48), "min_meta_samples" (300).

Инференс-модели Stage-1 обучаются на ТЕХ ЖЕ колонках, что OOF (консистентность
распределения фичи Stage-2 между train и predict). seed_ensemble_k — только Stage-2.
Наследует BaseClassifierModel (нет label-пайплайна → смешанные метки; регрессия на
сырых значениях). Метки — как у XGBoostDualFamilySW (use_dual_family=true).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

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

_MARK_COLS = (
    "%-ppr_long_mark", "%-ppr_short_mark",
    "%-pinbar_long_mark", "%-pinbar_short_mark",
    "%-ichimoku_long_mark", "%-ichimoku_short_mark",
)
_META_COL = "&-trend_slope"
_CLS_COL = "&-cls_m3"
_CLS_HEAD = "cls"


def _resolve_cols(all_cols: list, names: list) -> list:
    """'{group}__{col}' → реальные колонки '%-{group}__{col}' (пустой список = все фичи)."""
    if not names:
        return list(all_cols)
    want = set(names)
    out = [c for c in all_cols if c.startswith("%-") and c[2:] in want]
    missing = want - {c[2:] for c in out}
    if missing:
        raise OperationalException(f"CascadeIchimokuXGB: нет фич {sorted(missing)}")
    return out


class _CascadeV2:
    """Пиклимая обёртка. Интерфейс совместим со стратегией (см. predict модели)."""

    def __init__(self, head_models: list, aux_reg: Optional[Any], aux_reg_cols: list,
                 cls_model: Optional[Any], class_names: list, tp_idx: int,
                 stage2: list, s1_cols: list, s2_cols: list, reg_label_names: list,
                 meta_binary: bool = False):
        self.head_models = head_models      # [(head_name, kind, model)] kind: reg|cls
        self.aux_reg = aux_reg              # мульти-таргет для меток вне s1_heads (без меты)
        self.aux_reg_cols = aux_reg_cols
        self.cls_model = cls_model          # классификатор для выхода (&-cls_m3 + probs)
        self.class_names = class_names
        self.tp_idx = tp_idx
        self.stage2 = stage2
        self.s1_cols = s1_cols
        self.s2_cols = s2_cols
        self.reg_label_names = reg_label_names
        self.cls_label_name = _CLS_COL
        # Этап 25: бинарная мета — Stage-2 = XGBClassifier, выход = P(TP) через predict_proba
        self.meta_binary = meta_binary

    def _head_preds(self, X) -> dict:
        out = {}
        for entry in self.head_models:
            # v2: (name, kind, model) — общие s1_cols; v2.1: (name, kind, model, cols)
            name, kind, m = entry[0], entry[1], entry[2]
            cols = entry[3] if len(entry) > 3 else self.s1_cols
            Xs = X[cols]
            if kind == "cls":
                out[name] = m.predict_proba(Xs.to_numpy())[:, self.tp_idx]
            else:
                out[name] = np.asarray(m.predict(Xs)).ravel()
        return out

    def predict_all(self, X) -> tuple[np.ndarray, np.ndarray]:
        """→ (reg-предсказания в порядке reg_label_names, вероятности классов)."""
        hp = self._head_preds(X)
        Xa = np.column_stack(
            [X[self.s2_cols].to_numpy()] + [hp[e[0]].reshape(-1, 1) for e in self.head_models]
        )
        # бинарная мета → усреднённая P(TP); иначе регрессия R (getattr — совместимость
        # со старыми пиклами _CascadeV2 без атрибута meta_binary)
        if getattr(self, "meta_binary", False):
            p_meta = np.mean([m.predict_proba(Xa)[:, 1] for m in self.stage2], axis=0)
        else:
            p_meta = np.mean([m.predict(Xa) for m in self.stage2], axis=0)
        aux = None
        if self.aux_reg is not None:
            aux = np.asarray(self.aux_reg.predict(X)).reshape(len(X), -1)
        out = np.empty((len(X), len(self.reg_label_names)), dtype=float)
        for j, name in enumerate(self.reg_label_names):
            if name == _META_COL:
                out[:, j] = p_meta
            elif name in hp:                      # голова Stage-1 (reg)
                out[:, j] = hp[name]
            else:
                out[:, j] = aux[:, self.aux_reg_cols.index(name)]
        if self.cls_model is not None:
            cls_entry = next((e for e in self.head_models if e[1] == "cls"), None)
            if cls_entry is not None:
                cls_cols = cls_entry[3] if len(cls_entry) > 3 else self.s1_cols
                proba = self.cls_model.predict_proba(X[cls_cols].to_numpy())
            else:
                proba = self.cls_model.predict_proba(X.to_numpy())
        else:
            proba = np.full((len(X), len(self.class_names)), 1.0 / max(1, len(self.class_names)))
        return out, proba


class CascadeIchimokuXGB(BaseClassifierModel):
    """Каскад v2: конфигурируемые Stage-1 (таргеты×фичи, purged-OOF) → Stage-2 мета."""

    def fit(self, data_dictionary: dict, dk: FreqaiDataKitchen, **kwargs) -> Any:
        X: pd.DataFrame = data_dictionary["train_features"]
        y_df: pd.DataFrame = data_dictionary["train_labels"]
        if _META_COL not in y_df.columns:
            raise OperationalException("CascadeIchimokuXGB: нет метки &-trend_slope")

        cfg = self.freqai_info.get("cascade_params", {})
        heads: list = list(cfg.get("s1_heads", []))
        if not heads:
            raise OperationalException("CascadeIchimokuXGB: cascade_params.s1_heads пуст")
        s1_cols = _resolve_cols(list(X.columns), list(cfg.get("s1_features", [])))
        s2_cols = _resolve_cols(list(X.columns), list(cfg.get("s2_features", [])))
        K = int(cfg.get("k_folds", 3))
        embargo = int(cfg.get("embargo", 48))

        reg_cols = [c for c in y_df.columns if c != _CLS_COL]
        y_meta = y_df[_META_COL].astype(np.float32).to_numpy()

        # классы (если метка есть)
        le, class_names, tp_idx, y_cls = None, ["sl", "timeout", "tp"], 2, None
        if _CLS_COL in y_df.columns:
            y_cls_raw = y_df[_CLS_COL].to_numpy()
            expected = self.freqai_info.get("cls_expected_classes", [])
            wc = sorted(pd.Series(y_cls_raw).dropna().unique().tolist())
            if expected and wc != sorted(str(c) for c in expected):
                raise OperationalException(
                    f"CascadeIchimokuXGB [{dk.pair}]: классы окна {wc} != {sorted(expected)}")
            le = LabelEncoder()
            y_cls = le.fit_transform(y_cls_raw)
            class_names = [str(c) for c in le.classes_]
            tp_idx = class_names.index("tp")
        elif _CLS_HEAD in heads:
            raise OperationalException("CascadeIchimokuXGB: голова 'cls' без метки &-cls_m3")

        # веса
        base_w = np.asarray(data_dictionary["train_weights"], dtype=np.float32)
        mask = np.zeros(len(X), dtype=bool)
        for col in _MARK_COLS:
            if col in X.columns:
                mask |= X[col].to_numpy() > 0.5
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

        # G9 (Interactions_Research §11.3): контекст-вес Stage-2 меты — перенос канала №1
        # (G5c) на каскад. Вес бара ×= 1 + w·(perc(col)−0.5)·2; применяется ТОЛЬКО к w_reg
        # (Stage-2 мета учится на w_reg). Колонка-источник должна присутствовать в X.
        # Строго опционально: без ключей поведение модели не меняется.
        _cw_col = self.freqai_info.get("context_weight_col")
        _cw_w = float(self.freqai_info.get("context_weight_w", 0.0))
        if _cw_col and _cw_w != 0.0:
            _matches = [c for c in X.columns if _cw_col in c]
            if len(_matches) == 1:
                _pct = X[_matches[0]].rank(pct=True).to_numpy(dtype=np.float32)
                _mult = 1.0 + _cw_w * (_pct - 0.5) * 2.0
                w_reg = w_reg * _mult
                logger.info(
                    "G9 context weight: col=%s, w=%.2f, вес [%.2f..%.2f]",
                    _matches[0], _cw_w, float(_mult.min()), float(_mult.max()),
                )
            else:
                logger.warning("G9 context_weight_col='%s': найдено %d колонок — пропуск",
                               _cw_col, len(_matches))

        params = dict(self.model_training_parameters)
        k2 = int(params.pop("seed_ensemble_k", 1) or 1)
        base_seed = int(params.pop("seed", 42))
        params.pop("early_stopping_rounds", None)
        params.pop("early_stopping_save_best", None)
        reg_params = dict(params); reg_params["seed"] = base_seed
        cls_params = dict(params); cls_params.pop("eval_metric", None)
        cls_params["seed"] = base_seed

        # ── 1. OOF Stage-1 (v2.1: у каждой головы могут быть СВОИ фичи) ──
        # cascade_params.s1_head_features: {head: ["{group}__{col}", ...]} — приоритет
        # над общим s1_features (per-head фичсеты, нужно для комбо K2+K4).
        hf_cfg = dict(cfg.get("s1_head_features", {}))
        head_cols = {h: (_resolve_cols(list(X.columns), list(hf_cfg[h])) if h in hf_cfg
                         else s1_cols) for h in heads}
        head_X = {h: X[head_cols[h]].to_numpy() for h in heads}
        n = len(X)
        fold = n // K
        oof: dict = {h: np.full(n, np.nan, dtype=np.float32) for h in heads}
        head_targets = {}
        for hname in heads:
            if hname == _CLS_HEAD:
                head_targets[hname] = y_cls
            elif hname in y_df.columns:
                head_targets[hname] = y_df[hname].astype(np.float32).to_numpy()
            else:
                raise OperationalException(f"CascadeIchimokuXGB: нет метки {hname}")
        for k in range(K):
            v0, v1 = k * fold, ((k + 1) * fold if k < K - 1 else n)
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[max(0, v0 - embargo): min(n, v1 + embargo)] = False
            tr = np.where(tr_mask)[0]
            if len(tr) < 200:
                continue
            for hname in heads:
                yt = head_targets[hname]
                Xh = head_X[hname]
                if hname == _CLS_HEAD:
                    if len(np.unique(yt[tr])) == len(class_names):
                        m = XGBClassifier(**cls_params)
                        m.fit(Xh[tr], yt[tr], sample_weight=w_cls[tr])
                        oof[hname][v0:v1] = m.predict_proba(Xh[v0:v1])[:, tp_idx]
                else:
                    ok_tr = tr[np.isfinite(yt[tr])]
                    m = XGBRegressor(**reg_params)
                    m.fit(Xh[ok_tr], yt[ok_tr], sample_weight=w_reg[ok_tr])
                    oof[hname][v0:v1] = m.predict(Xh[v0:v1])

        # ── 2. Полные Stage-1 модели (инференс, ТЕ ЖЕ колонки, что у OOF головы) ──
        head_models = []
        cls_model = None
        for hname in heads:
            yt = head_targets[hname]
            Xh = head_X[hname]
            if hname == _CLS_HEAD:
                m = XGBClassifier(**cls_params)
                m.fit(Xh, yt, sample_weight=w_cls)
                head_models.append((hname, "cls", m, head_cols[hname]))
                cls_model = m
            else:
                okr = np.isfinite(yt)
                m = XGBRegressor(**reg_params)
                m.fit(Xh[okr], yt[okr], sample_weight=w_reg[okr])
                head_models.append((hname, "reg", m, head_cols[hname]))
        # классификатор для выходных колонок, если не был головой
        if cls_model is None and y_cls is not None:
            cls_model = XGBClassifier(**cls_params)
            cls_model.fit(X.to_numpy(), y_cls, sample_weight=w_cls)

        # ── 2б. Вспомогательные reg-метки вне голов (нужны стратегии: MAE-вето и т.п.) ──
        aux_cols = [c for c in reg_cols if c != _META_COL and c not in heads]
        aux_reg = None
        if aux_cols:
            y_aux = y_df[aux_cols].astype(np.float32)
            aux_reg = XGBRegressor(**reg_params)
            aux_reg.fit(X, y_aux, sample_weight=w_reg)

        # ── 3. Stage-2 мета на [s2_cols + OOF-предсказания] ──
        ok = np.isfinite(y_meta)
        for hname in heads:
            ok &= np.isfinite(oof[hname])
        n_ok = int(ok.sum())
        if n_ok < int(cfg.get("min_meta_samples", 300)):
            raise OperationalException(f"CascadeIchimokuXGB [{dk.pair}]: мало строк ({n_ok})")
        Xa = np.column_stack(
            [X[s2_cols].to_numpy()[ok]] + [oof[h][ok].reshape(-1, 1) for h in heads]
        )
        # Этап 25: бинарная мета — метка {0,1} → Stage-2 = XGBClassifier (predict_proba даёт
        # калиброванную P(TP)); иначе регрессия R. Определяем по значениям метки, без доп. конфига.
        y_meta_fit = y_meta[ok]
        meta_binary = bool(np.all(np.isin(np.unique(y_meta_fit), (0.0, 1.0))))
        stage2 = []
        for i in range(max(1, k2)):
            if meta_binary:
                p2 = dict(cls_params); p2["seed"] = base_seed + i
                m2 = XGBClassifier(**p2)
                m2.fit(Xa, y_meta_fit.astype(int), sample_weight=w_reg[ok])
            else:
                p2 = dict(reg_params); p2["seed"] = base_seed + i
                m2 = XGBRegressor(**p2)
                m2.fit(Xa, y_meta_fit, sample_weight=w_reg[ok])
            stage2.append(m2)
        logger.info(
            "CascadeIchimokuXGB v2 [%s]: heads=%s | s1=%d фич, s2=%d фич | Stage-2 %s %d/%d строк, "
            "ансамбль=%d | K=%d embargo=%d | веса %d bars (reg ×%.1f, cls ×%.1f)",
            dk.pair, heads, len(s1_cols), len(s2_cols),
            "БИНАРНАЯ(cls)" if meta_binary else "R(reg)", n_ok, n, k2, K, embargo,
            int(mask.sum()), reg_mult, cls_mult,
        )
        return _CascadeV2(head_models, aux_reg, aux_cols, cls_model, class_names, tp_idx,
                          stage2, s1_cols, s2_cols, reg_cols, meta_binary)

    def predict(
        self, unfiltered_df: DataFrame, dk: FreqaiDataKitchen, **kwargs
    ) -> tuple[DataFrame, npt.NDArray[np.int_]]:
        dk.find_features(unfiltered_df)
        filtered_df, _ = dk.filter_features(
            unfiltered_df, dk.training_features_list, training_filter=False
        )
        dk.data_dictionary["prediction_features"] = filtered_df
        dk.data_dictionary["prediction_features"], outliers, _ = dk.feature_pipeline.transform(
            dk.data_dictionary["prediction_features"], outlier_check=True
        )
        Xp = dk.data_dictionary["prediction_features"]

        model: _CascadeV2 = self.model
        reg_preds, proba = model.predict_all(Xp)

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
