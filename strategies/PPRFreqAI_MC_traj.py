"""
PPRFreqAI_MC_traj — стратегия каскада (meta-labeling, «Путь A») поверх F0nf/traj_slope.
================================================================================
Журнал: PPRFreqAI_1h_ATR_MC_traj_slope.md

Наследует ПОЛНОСТЬЮ движок + фичи F0nf (первая модель traj_slope, конфиг s4_t05_off).
Добавляет ТОЛЬКО две вещи:
  1. Метку исхода &-mc_outcome (directional first-hit) в set_freqai_targets —
     источник истинной метки для второй (мета) модели CascadeMetaXGB.
  2. Мета-гейт в populate_entry_trend: вход разрешён, только если предсказанный
     исход (&-mc_outcome) выше порога mc_meta_thr.

Связка таргетов/модели:
  &-fwd_sharpe (traj_slope) + &-mc_outcome → CascadeMetaXGB обучает первую на traj_slope,
  мету на [фичи + OOF-предсказание traj_slope] → mc_outcome (см. модель).
Гейт входа: &-fwd_sharpe > t0  (движок DT)  И  &-mc_outcome > mc_meta_thr  (здесь).

Конфиг (freqai):
  "freqaimodel": "CascadeMetaXGB", "primary_target": "traj_slope", "dt_second_target": "none"
  "entry_params": { "entry_mode": "ppr_any", "mc_meta_thr": <порог свипа Фазы 2> }
  "mc_outcome_params": { "tp_atr": 2.0, "sl_atr": 1.0, "window": 24, "atr_period": 14 }

mc_meta_thr по умолчанию −1.0 = passthrough (мета не фильтрует) → каскад ≡ baseline s4
(для Фазы 1 «проверка механики без фильтра»). Фаза 2 свипает порог вверх.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_TC_F0nf import PPRFreqAI_TC_F0nf

logger = logging.getLogger(__name__)

# Имя колонки метки исхода — должно совпадать с _META_COL в CascadeMetaXGB.
_MC_COL = "&-mc_outcome"


class PPRFreqAI_MC_traj(PPRFreqAI_TC_F0nf):
    """Каскад: F0nf/traj_slope (первая) + мета на исходе входа (вторая)."""

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        _fr = self.config.get("freqai", {})
        _ep = _fr.get("entry_params", {})
        # Порог мета-гейта: вход только если предсказанный исход > порога. −1.0 = passthrough.
        self.mc_meta_thr: float = float(_ep.get("mc_meta_thr", -1.0))
        # Параметры метки исхода (directional first-hit). Дефолт = выход atr2 стратегии F0nf.
        _mc = _fr.get("mc_outcome_params", {})
        self.mc_tp_atr: float = float(_mc.get("tp_atr", 2.0))
        self.mc_sl_atr: float = float(_mc.get("sl_atr", 1.0))
        self.mc_window: int = int(_mc.get("window", 24))
        self.mc_atr_period: int = int(_mc.get("atr_period", 14))
        # Режим метки: binary (0/1 first-hit) | rmultiple (реализ. R, град.) | mfe_mae (favorability ∈[−1,1]).
        self.mc_mode: str = str(_mc.get("mode", "binary")).lower()
        if self.mc_mode not in ("binary", "rmultiple", "mfe_mae"):
            raise ValueError(f"mc_outcome_params.mode='{self.mc_mode}' недопустим; "
                             f"разрешено: binary | rmultiple | mfe_mae")
        # Мета-сайзинг: масштаб ставки ∝ предсказанному исходу (вместо/вместе с гейтом).
        # factor = clip(base + (meta − ref)/scale, lo, hi). ref/scale ≈ mean/std распределения predict.
        _sz = _fr.get("mc_size_params", {})
        self.mc_sizing: bool = bool(_sz.get("enabled", False))
        self.mc_size_ref: float = float(_sz.get("ref", 0.13))
        self.mc_size_scale: float = float(_sz.get("scale", 0.45))
        self.mc_size_base: float = float(_sz.get("base", 1.0))
        self.mc_size_lo: float = float(_sz.get("lo", 0.3))
        self.mc_size_hi: float = float(_sz.get("hi", 2.0))
        # Вола-режим: эдж traj_slope резко выше при низком ATR% (регимный тест +0.234 vs +0.030 R).
        # Порог — СКОЛЬЗЯЩИЙ квантиль ATR% (пар-агностично). Вход: вола ниже vol_entry_pct-квантиля;
        # выход: вола выше vol_exit_pct-квантиля. Опц. мета-выход: &-mc_outcome ниже порога.
        _rg = _fr.get("regime_params", {})
        self.vol_lookback: int = int(_rg.get("vol_lookback", 480))
        self.vol_gate_enabled: bool = bool(_rg.get("vol_gate_enabled", False))
        self.vol_entry_pct: float = float(_rg.get("vol_entry_pct", 0.5))
        self.vol_exit_enabled: bool = bool(_rg.get("vol_exit_enabled", False))
        self.vol_exit_pct: float = float(_rg.get("vol_exit_pct", 0.8))
        self.meta_exit_enabled: bool = bool(_rg.get("meta_exit_enabled", False))
        self.meta_exit_thr: float = float(_rg.get("meta_exit_thr", -0.5))

    # ── метка исхода: вторая &- колонка для меты ──────────────────────────────
    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        # super() (цепочка DT) ставит &-fwd_sharpe = traj_slope (primary_target);
        # dt_second_target="none" → других таргетов движок не добавляет.
        dataframe = super().set_freqai_targets(dataframe, metadata, **kwargs)
        if dataframe.empty or "&-fwd_sharpe" not in dataframe.columns:
            return dataframe
        dataframe[_MC_COL] = self._mc_outcome_label(dataframe).astype("float32")
        return dataframe

    def _mc_outcome_label(self, df: DataFrame) -> np.ndarray:
        """Метка исхода по знаку ИСТИННОГО traj_slope (&-fwd_sharpe = сторона входа). Режимы:
          binary    — 1.0/0.0: TP(tp_atr×ATR) раньше SL(sl_atr×ATR) в окне mc_window (исходный).
          rmultiple — реализованный R: +tp/sl при TP-first, −1 при SL-first, иначе timeout-ход/риск.
          mfe_mae   — (MFE−MAE)/(MFE+MAE) в окне ∈[−1,1]: чистота хода в сторону входа (град., гладкий).
          NaN — нет стороны (traj_slope=0), нет ATR, или хвост без будущего окна.
        Считается на ВСЕХ барах (правило #24); баланс PPR — через sample_weight в модели.
        Сторона — по ИСТИННОМУ знаку (в торговле — предсказанному); пограничные бары отсекает t0."""
        close = df["close"].values
        high = df["high"].values
        low = df["low"].values
        # ta.ATR (abstract API) при позиционных Series возвращает ndarray — приводим явно.
        atr = np.asarray(
            ta.ATR(df["high"], df["low"], df["close"], timeperiod=self.mc_atr_period), dtype=float
        )
        side = np.sign(df["&-fwd_sharpe"].values)  # знак первичного таргета = сторона входа

        n = len(close)
        w = self.mc_window
        out = np.full(n, np.nan, dtype=np.float32)
        rr = self.mc_tp_atr / max(self.mc_sl_atr, 1e-9)  # R-multiple при TP-first
        eps = 1e-9
        for i in range(n - w):
            a = atr[i]
            s = side[i]
            if s == 0 or np.isnan(s) or np.isnan(a) or a <= 0:
                continue
            fh = high[i + 1: i + 1 + w]
            fl = low[i + 1: i + 1 + w]
            entry = close[i]

            if self.mc_mode == "mfe_mae":
                # макс. благоприятная / неблагоприятная экскурсия в сторону входа
                if s > 0:
                    mfe, mae = fh.max() - entry, entry - fl.min()
                else:
                    mfe, mae = entry - fl.min(), fh.max() - entry
                mfe, mae = max(mfe, 0.0), max(mae, 0.0)
                out[i] = np.float32((mfe - mae) / (mfe + mae + eps))
                continue

            # first-hit (binary / rmultiple)
            if s > 0:  # лонг: TP вверх, SL вниз
                tp_hits = np.where(fh >= entry + self.mc_tp_atr * a)[0]
                sl_hits = np.where(fl <= entry - self.mc_sl_atr * a)[0]
            else:      # шорт: TP вниз, SL вверх
                tp_hits = np.where(fl <= entry - self.mc_tp_atr * a)[0]
                sl_hits = np.where(fh >= entry + self.mc_sl_atr * a)[0]
            tp_first = len(tp_hits) and (not len(sl_hits) or tp_hits[0] < sl_hits[0])
            sl_first = len(sl_hits) and (not len(tp_hits) or sl_hits[0] < tp_hits[0])

            if self.mc_mode == "rmultiple":
                if tp_first:
                    out[i] = np.float32(rr)
                elif sl_first:
                    out[i] = np.float32(-1.0)
                else:  # тайм-аут: реализованный ход к концу окна в единицах риска (1×ATR)
                    ret = s * (close[i + w] - entry) / (self.mc_sl_atr * a)
                    out[i] = np.float32(min(max(ret, -1.0), rr))
            else:  # binary
                out[i] = np.float32(1.0 if tp_first else 0.0)
        return out

    # ── мета-гейт входа (AND поверх traj_slope-гейта движка) ──────────────────
    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        # super() (DT) проставляет enter_long/enter_short по PPR + знаку traj_slope.
        dataframe = super().populate_entry_trend(dataframe, metadata)
        if dataframe.empty or _MC_COL not in dataframe.columns:
            return dataframe
        # AND-фильтр меты: оставляем вход только там, где предсказанный исход выше порога.
        block = dataframe[_MC_COL] <= self.mc_meta_thr
        if "enter_long" in dataframe.columns:
            dataframe.loc[block, "enter_long"] = 0
        if "enter_short" in dataframe.columns:
            dataframe.loc[block, "enter_short"] = 0

        # ── вола-режим: ATR% и скользящие квантильные пороги (для гейта входа И выхода) ──
        atr = np.asarray(ta.ATR(dataframe["high"], dataframe["low"], dataframe["close"],
                                timeperiod=self.mc_atr_period), dtype=float)
        atr_pct = pd.Series(atr / dataframe["close"].values, index=dataframe.index)
        dataframe["mc_atr_pct"] = atr_pct.values
        L = self.vol_lookback
        # порог выхода кладём в df, чтобы custom_exit читал его из analyzed-df
        dataframe["mc_vol_hi_thr"] = atr_pct.rolling(L, min_periods=L // 2).quantile(self.vol_exit_pct).values

        # AND-гейт входа по низкой воле: вход только если ATR% ниже vol_entry_pct-квантиля окна
        if self.vol_gate_enabled:
            lo_thr = atr_pct.rolling(L, min_periods=L // 2).quantile(self.vol_entry_pct)
            vol_block = atr_pct.values >= lo_thr.values  # вола НЕ достаточно низкая (или NaN на прогреве)
            vol_block = np.where(np.isnan(lo_thr.values), False, vol_block)  # на прогреве не блокируем
            if "enter_long" in dataframe.columns:
                dataframe.loc[vol_block, "enter_long"] = 0
            if "enter_short" in dataframe.columns:
                dataframe.loc[vol_block, "enter_short"] = 0
        return dataframe

    # ── выход по режиму/мете: закрыть, когда условия развернулись против позиции ──
    def custom_exit(
        self, pair: str, trade, current_time, current_rate: float,
        current_profit: float, **kwargs
    ):
        """Вола-выход: ATR% поднялся выше vol_exit_pct-квантиля (режим стал неблагоприятным).
        Мета-выход (опц.): &-mc_outcome текущего бара упал ниже meta_exit_thr. None = держим.
        СНАЧАЛА родительский выход (DT: структурный/2ATR-TP/extrema) — иначе сделки зомбируют."""
        parent = super().custom_exit(
            pair, trade, current_time, current_rate, current_profit, **kwargs
        )
        if parent:
            return parent
        if not (self.vol_exit_enabled or self.meta_exit_enabled):
            return None
        try:
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if df is None or len(df) == 0:
                return None
            last = df.iloc[-1]
            if self.vol_exit_enabled and "mc_atr_pct" in df.columns:
                ap, hi = last.get("mc_atr_pct"), last.get("mc_vol_hi_thr")
                if np.isfinite(ap) and np.isfinite(hi) and ap > hi:
                    return "vol_regime_exit"
            if self.meta_exit_enabled and _MC_COL in df.columns:
                ms = last.get(_MC_COL)
                if np.isfinite(ms) and ms < self.meta_exit_thr:
                    return "meta_exit"
        except Exception:
            return None
        return None

    # ── мета-сайзинг: масштаб ставки ∝ предсказанному исходу (НЕ выбрасывая сделки) ──
    def custom_stake_amount(
        self, pair: str, current_time, current_rate: float, proposed_stake: float,
        min_stake, max_stake: float, leverage: float, entry_tag, side: str, **kwargs
    ) -> float:
        """При mc_sizing=true ставка масштабируется по предсказанию &-mc_outcome текущего бара:
        factor = clip(base + (meta − ref)/scale, lo, hi). Высокий ожидаемый исход → крупнее ставка.
        Сделки НЕ выбрасываются (комплемент к гейту). meta NaN/ошибка → штатная ставка."""
        if not self.mc_sizing:
            return proposed_stake
        try:
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if df is None or len(df) == 0 or _MC_COL not in df.columns:
                return proposed_stake
            row = df.loc[df["date"] == current_time, _MC_COL]
            ms = float(row.iloc[-1]) if len(row) else float(df[_MC_COL].iloc[-1])
            if not np.isfinite(ms):
                return proposed_stake
            factor = self.mc_size_base + (ms - self.mc_size_ref) / max(self.mc_size_scale, 1e-9)
            factor = float(min(max(factor, self.mc_size_lo), self.mc_size_hi))
            stake = proposed_stake * factor
            if max_stake:
                stake = min(stake, max_stake)
            if min_stake:
                stake = max(stake, min_stake)
            return stake
        except Exception:
            return proposed_stake
