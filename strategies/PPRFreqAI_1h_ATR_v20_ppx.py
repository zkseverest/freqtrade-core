"""
PPRFreqAI_1h_ATR_v20_ppx — v18_fi + группа prediction_proxy (composite proxy)
=============================================================================

Наследование: v20_ppx → v18_fi → v18 → ... → v9.

Назначение: проверить группу фич `prediction_proxy` (ppx_*) на ТЕКУЩЕЙ связке
(таргет fwd_sharpe-24h, fi-whitelist). Добавляем ВСЮ группу — 20 фич (5 стат × 4 окна:
consensus / uncertainty / bull_ratio / momentum / flip_rate), а НЕ только FL-выживших.
Причина: FL-отбор (ppx_compete) был на таргете atr_hit_21 — на fwd_sharpe полезными
могут оказаться другие ppx. VarianceThreshold FreqAI + FI на текущем таргете сами решат,
что оставить. (В FL на atr_hit топ-MI среди всех фич был ppx_uncertainty_24 = 0.0351.)

Механика: v18_fi.feature_engineering_standard считает базовые фичи и режет по
whitelist (freqai.feature_keep). Мы вызываем его (super), а ЗАТЕМ добавляем 20 ppx —
после дропа, поэтому они переживают без правки feature_keep. Считаются для own + corr
пар тем же хуком (как все standard-фичи).

Lookahead: ppx — past-only (ewm/rolling/shift/pct_change на закрытом баре t), HTF-ресэмпла
нет → ошибка #21 не применима, shift не требуется.

Composite directional signal = среднее 6 нормализованных сигналов {-1,0,+1}:
  RSI(14), цена vs EMA(20), MACD-hist знак, ROC(10) знак, CCI(20), momentum(5).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v18_fi import PPRFreqAI_1h_ATR_v18_fi


class PPRFreqAI_1h_ATR_v20_ppx(PPRFreqAI_1h_ATR_v18_fi):
    """v18_fi + 4 отобранные FL фичи группы prediction_proxy (composite proxy)."""

    @staticmethod
    def _ppx_rsi(close: pd.Series, period: int = 14) -> pd.Series:
        """EWM RSI без ta-lib (копия prediction_proxy._rsi)."""
        delta = close.diff()
        gain = delta.clip(lower=0.0).ewm(com=period - 1, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(com=period - 1, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - 100 / (1 + rs)

    @staticmethod
    def _ppx_cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
        """CCI (копия prediction_proxy._cci)."""
        tp = (high + low + close) / 3.0
        sma = tp.rolling(period).mean()
        mad = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True)
        return (tp - sma) / (0.015 * mad.replace(0, np.nan))

    # Окна composite (для 1h: 12ч, 1д, 2д, 4д) — как в prediction_proxy.WINDOWS
    PPX_WINDOWS = [12, 24, 48, 96]

    def _add_ppx_features(self, dataframe: DataFrame) -> None:
        """Считает composite proxy и добавляет ВСЮ группу prediction_proxy (20 фич) как %-ppx_*.

        Добавляем всю группу (5 стат × 4 окна), а не только FL-выживших: FL-отбор был на
        таргете atr_hit_21, на fwd_sharpe полезными могут оказаться другие ppx. VarianceThreshold
        FreqAI и FI на текущем таргете сами решат, что оставить.
        """
        c = dataframe["close"]
        h = dataframe["high"]
        l = dataframe["low"]

        # --- 6 нормализованных сигналов {-1,0,+1} ---
        rsi = self._ppx_rsi(c, 14)
        rsi_sig = pd.Series(0.0, index=dataframe.index)
        rsi_sig[rsi > 55] = 1.0
        rsi_sig[rsi < 45] = -1.0

        ema20 = c.ewm(span=20, adjust=False).mean()
        ema_sig = np.sign(c - ema20)

        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        macd_signal = macd_line.ewm(span=9, adjust=False).mean()
        macd_sig = np.sign(macd_line - macd_signal)

        roc_sig = np.sign(c.pct_change(10))

        cci = self._ppx_cci(h, l, c, 20)
        cci_sig = pd.Series(0.0, index=dataframe.index)
        cci_sig[cci > 50] = 1.0
        cci_sig[cci < -50] = -1.0

        mom_sig = np.sign(c - c.shift(5))

        composite = pd.DataFrame({
            "rsi": rsi_sig, "ema": ema_sig, "macd": macd_sig,
            "roc": roc_sig, "cci": cci_sig, "mom": mom_sig,
        }).mean(axis=1)

        sign_changes = np.sign(composite).diff().abs() / 2.0  # 0/1 за бар

        # ppx_keep (freqai.ppx_keep): базовые имена ppx-фич для добавления.
        # Пусто/нет → вся группа (20). Для теста снижения шума — подмножество
        # (напр. FI-выжившие длинные окна 48/96). Базовые имена БЕЗ "%-".
        ppx_keep = self.freqai_info.get("ppx_keep", None)

        # --- считаем всю группу (5×4=20), добавляем только те, что в ppx_keep ---
        candidates = {}
        for w in self.PPX_WINDOWS:
            short_w = max(w // 4, 3)
            candidates[f"ppx_consensus_{w}"]   = composite.rolling(w).mean()
            candidates[f"ppx_uncertainty_{w}"] = composite.rolling(w).std()
            candidates[f"ppx_bull_ratio_{w}"]  = (composite > 0).rolling(w).mean()
            candidates[f"ppx_momentum_{w}"]    = (
                composite.rolling(short_w).mean() - composite.rolling(w).mean()
            )
            candidates[f"ppx_flip_rate_{w}"]   = sign_changes.rolling(w).mean()

        for base_name, series in candidates.items():
            if ppx_keep is not None and base_name not in ppx_keep:
                continue
            dataframe[f"%-{base_name}"] = series.replace([np.inf, -np.inf], np.nan)

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        # v18_fi считает базовые фичи и режет по whitelist; ppx добавляем ПОСЛЕ дропа,
        # поэтому они переживают без правки feature_keep.
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
        if dataframe.empty:
            return dataframe
        self._add_ppx_features(dataframe)

        # prune_drop (freqai.prune_drop): универсальный пруннинг ХУДШИХ фич по FI,
        # независимо от группы. Список БАЗОВЫХ имён (без "%-" и без _gen_<pair>_<tf>).
        # Режет фичу И в own, И во ВСЕХ corr _gen_ вариантах (срезаем _gen_-суффикс) —
        # это единственный способ убрать expand-corr фичи (roc_12/ema20_dist/rsi_14),
        # которые обходят whitelist v18_fi. Работает и для ppx, и для own, и для expand.
        prune_drop = set(self.freqai_info.get("prune_drop", []))
        if prune_drop:
            drop = [
                c for c in dataframe.columns
                if c.startswith("%-") and re.sub(r"_gen_.*", "", c[2:]) in prune_drop
            ]
            if drop:
                dataframe.drop(columns=drop, inplace=True)
        return dataframe
