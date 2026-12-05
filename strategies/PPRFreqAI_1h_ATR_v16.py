"""
PPRFreqAI_1h_ATR_v16 — ДВУХТАРГЕТНАЯ архитектура (TP/SL First-Hit + Forward Sharpe)
====================================================================================

⚠️ АРХИТЕКТУРА: v16 наследует от v15 (который наследует v9):
   PPRFreqAI_1h_ATR_v16 → PPRFreqAI_1h_ATR_v15 → PPRFreqAI_1h_ATR (v9, 807 строк)

База v15 даёт: lookahead-fix (4h/1d resample+shift1) + группы фич G3/G5/G7v2.

Что добавляет v16:

1. ВТОРОЙ ТАРГЕТ `&-fwd_sharpe` (override set_freqai_targets):
   - super() даёт &-tp_long / &-tp_short (TP/SL First-Hit, как в v9)
   - добавляется &-fwd_sharpe = Шарп возвратов на следующих N барах
   - Знак = направление: >0 → long-режим, <0 → short-режим
   - Считается на ВСЕХ барах (правило #16/#24 — НИКАКИХ NaN-масок)
   - XGBoostRegressorMultiTarget обучает все таргеты на ОБЩЕМ пуле фич

2. ГРУППА ФИЧ `strategy_metrics` (флаг в freqai.feature_groups):
   Порт лучших по IC из Feature Lab strategy_metrics.py (past-only):
   vov_24/72, ret_kurt_168, ret_skew_168, sharpe_24, sortino_24,
   win_rate_168, gain_pain_72. Все %-prefixed, нормированы, без lookahead.

3. AND-ПРАВИЛО ВХОДА (override populate_entry_trend):
   Реализует победителя Target Lab (combo_trigger эксперимент):
     Long:  ppr_long  AND &-tp_long  > thr_tp AND &-fwd_sharpe > +thr_sh AND do_predict=1
     Short: ppr_short AND &-tp_short > thr_tp AND &-fwd_sharpe < −thr_sh AND do_predict=1
   Пороги Шарпа из конфига freqai.entry_params.
   Если use_sharpe_target=false ИЛИ &-fwd_sharpe отсутствует → fallback на v9-логику
   (только TP-гейт) — это контрольный single-target ран.

Конфиг (новые ключи в freqai):
   "use_sharpe_target": true,
   "entry_params": {"min_sharpe_long": 0.3, "min_sharpe_short": 0.3}
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v15 import PPRFreqAI_1h_ATR_v15


class PPRFreqAI_1h_ATR_v16(PPRFreqAI_1h_ATR_v15):
    """v16: v15 + второй таргет Forward Sharpe + группа strategy_metrics + AND-вход."""

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        _fr = self.config.get("freqai", {})
        # Включён ли Шарп-таргет. Для контрольного tp-only рана = false.
        self.use_sharpe_target: bool = bool(_fr.get("use_sharpe_target", True))
        # Метрика T1-таргета: "sharpe" (fwd_mean/fwd_std) или "sortino" (fwd_mean/fwd_downside_dev).
        # Sortino НЕ штрафует за рост вверх → отбирает более агрессивные апсайд-сетапы (поднимает
        # потолок прибыли). Имя колонки остаётся &-fwd_sharpe (легаси) — весь downstream без правок.
        self.t1_metric: str = str(_fr.get("t1_metric", "sharpe")).lower()
        if self.t1_metric not in ("sharpe", "sortino"):
            raise ValueError(f"freqai.t1_metric='{self.t1_metric}' недопустим; разрешено: 'sharpe'|'sortino'")
        # Включён ли TP/SL-таргет. Для sharpe-only рана = false (тогда обучаемся ТОЛЬКО на Шарпе).
        self.use_tp_target: bool = bool(_fr.get("use_tp_target", True))
        # Пороги Шарп-гейта во входе (config-driven, не hyperopt — фикс в матрице)
        _ep = _fr.get("entry_params", {})
        self.min_sharpe_long: float = float(_ep.get("min_sharpe_long", 0.3))
        self.min_sharpe_short: float = float(_ep.get("min_sharpe_short", 0.3))
        # Опциональный override порога TP-входа через конфиг (иначе — DecimalParameter 0.60).
        # Нужен чтобы задать порог 0.5 для ES-модификации без хардкода/хайперопта.
        _mwp = _ep.get("min_win_prob", None)
        self._thr_override: float | None = float(_mwp) if _mwp is not None else None

    # ── feature_engineering_standard: + группа strategy_metrics ───────────────

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        # Базовые фичи v15 (baseline + levels/day_levels/vol_regime_v2/spot по флагам)
        dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)

        if dataframe.empty:
            return dataframe

        # ── Группа strategy_metrics (только если включена в feature_groups) ───
        # Все фичи past-only: rolling по прошлым возвратам, без shift(-N). Lookahead-safe.
        if "strategy_metrics" in self.feature_groups:
            eps = 1e-9
            r = dataframe["close"].pct_change()
            gains = r.clip(lower=0.0)
            losses = (-r).clip(lower=0.0)
            downside_sq = np.minimum(r, 0.0) ** 2

            # Vol-of-vol (лучший универсальный предиктор по IC для обоих таргетов)
            for w in (24, 72):
                std_w = r.rolling(w).std()
                dataframe[f"%-sm_vov_{w}"] = (
                    std_w.rolling(w).std() / (std_w.rolling(w).mean() + eps)
                ).clip(0.0, 3.0).fillna(0.5)

            # Sharpe / Sortino на окне 24 (нормированы tanh для [-1,1])
            mean24 = r.rolling(24).mean()
            std24 = r.rolling(24).std().replace(0, np.nan)
            dataframe["%-sm_sharpe_24"] = np.tanh(
                (mean24 / std24 * np.sqrt(24)).fillna(0.0)
            ).clip(-1.0, 1.0)
            downside_dev24 = np.sqrt(downside_sq.rolling(24).mean()).replace(0, np.nan)
            dataframe["%-sm_sortino_24"] = np.tanh(
                (mean24 / downside_dev24 * np.sqrt(24)).fillna(0.0)
            ).clip(-1.0, 1.0)

            # Форма распределения возвратов за неделю (kurt/skew — режим хвостов)
            dataframe["%-sm_ret_kurt_168"] = (
                r.rolling(168, min_periods=60).kurt()
            ).clip(-3.0, 10.0).fillna(0.0)
            dataframe["%-sm_ret_skew_168"] = (
                r.rolling(168, min_periods=60).skew()
            ).clip(-3.0, 3.0).fillna(0.0)

            # Win rate за неделю (доля положительных баров) → [0,1]
            dataframe["%-sm_win_rate_168"] = (
                (r > 0).rolling(168, min_periods=60).mean()
            ).clip(0.0, 1.0).fillna(0.5)

            # Gain-to-Pain (Omega) за 72ч: сумма прибылей / сумма убытков
            dataframe["%-sm_gain_pain_72"] = (
                gains.rolling(72).sum() / (losses.rolling(72).sum() + eps)
            ).clip(0.0, 10.0).fillna(1.0)

        return dataframe

    # ── set_freqai_targets: + второй таргет Forward Sharpe ────────────────────

    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        # super() из v9 → &-tp_long / &-tp_short (TP/SL First-Hit на ВСЕХ барах).
        # Пропускаем при sharpe-only режиме (use_tp_target=false) — тогда единственный
        # таргет = &-fwd_sharpe, нет multi-target конфликта общих гиперпараметров.
        if self.use_tp_target:
            dataframe = super().set_freqai_targets(dataframe, metadata, **kwargs)

        if not self.use_sharpe_target:
            return dataframe

        # Горизонт N — тот же что у TP-таргета (из freqai.target_params)
        _fp = self.freqai_info.get("target_params", {})
        N = int(_fp.get("N", 24))

        # Forward Sharpe возвратов на следующих N барах.
        # ⚠️ shift(-N) — это ЗАДАЧА таргета (предсказание будущего), не lookahead-баг.
        # rolling(N).mean() в t = mean(ret[t-N+1..t]); .shift(-N) → mean(ret[t+1..t+N]).
        ret = dataframe["close"].pct_change()
        fwd_mean = ret.rolling(N).mean().shift(-N)
        if self.t1_metric == "sortino":
            # Downside deviation: σ только по отрицательным возвратам (рост вверх не штрафуем).
            downside_sq = np.minimum(ret, 0.0) ** 2
            fwd_denom = np.sqrt(downside_sq.rolling(N).mean()).shift(-N).replace(0, np.nan)
        else:
            fwd_denom = ret.rolling(N).std().shift(-N).replace(0, np.nan)
        t1 = (fwd_mean / fwd_denom) * np.sqrt(N)

        # Последние N баров → NaN (нет будущего окна) — FreqAI их дропнет (как у tp)
        dataframe["&-fwd_sharpe"] = t1.astype("float32")
        return dataframe

    # ── populate_entry_trend: AND-правило (TP-гейт И Шарп-гейт) ────────────────

    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Режимо-зависимый фильтр входа. Гейты комбинируются по AND в зависимости от
        того, какие таргеты обучались:
          • tp-only      → ppr И &-tp_* > thr
          • dual (AND)   → ppr И &-tp_* > thr И знак &-fwd_sharpe подтверждает
          • sharpe-only  → ppr И &-fwd_sharpe > +min_sharpe (long) / < −min_sharpe (short)

        Если ML-колонок нет вовсе — fallback на чистый PPR-вход.
        """
        t_long, t_short, t_sharpe = "&-tp_long", "&-tp_short", "&-fwd_sharpe"

        tp_present = all(t in dataframe.columns for t in [t_long, t_short])
        sharpe_present = self.use_sharpe_target and (t_sharpe in dataframe.columns)
        has_dp = "do_predict" in dataframe.columns

        if not has_dp or (not tp_present and not sharpe_present):
            dataframe.loc[dataframe["ppr_long"], "enter_long"] = 1
            dataframe.loc[dataframe["ppr_short"], "enter_short"] = 1
            return dataframe

        cond_long = dataframe["ppr_long"] & (dataframe["do_predict"] == 1)
        cond_short = dataframe["ppr_short"] & (dataframe["do_predict"] == 1)

        if tp_present:
            thr_long = self._thr_override if self._thr_override is not None else float(self.min_win_prob_long.value)
            thr_short = self._thr_override if self._thr_override is not None else float(self.min_win_prob_short.value)
            cond_long = cond_long & (dataframe[t_long] > thr_long)
            cond_short = cond_short & (dataframe[t_short] > thr_short)

        if sharpe_present:
            cond_long = cond_long & (dataframe[t_sharpe] > self.min_sharpe_long)
            cond_short = cond_short & (dataframe[t_sharpe] < -self.min_sharpe_short)

        dataframe.loc[cond_long, "enter_long"] = 1
        dataframe.loc[cond_short, "enter_short"] = 1
        return dataframe
