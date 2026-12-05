"""
PPRFreqAI_1h_ATR_DT — DOUBLE TARGET (ортогональная двухтаргетная архитектура)
==============================================================================

Наследование: DT → v18_fi → v18 → v17 → v16 → v15 → v9.
База v19 (winning-конфиг ipc15+shift1+depth6+colsample_bynode0.5) задаётся ЧЕРЕЗ
КОНФИГ — код DT её не хардкодит, чтобы DT тестировался поверх лучшей точки v19.

────────────────────────────────────────────────────────────────────────────
ПРОБЛЕМА, которую решает DT
────────────────────────────────────────────────────────────────────────────
v16 уже была «двухтаргетной» (&-tp First-Hit + &-fwd_sharpe). НО эти два таргета
из ОДНОГО направленного семейства:
    corr(atr_hit, fwd_sharpe)      = +0.42
    corr(atr_hit, triple_barrier)  = +0.89
    corr(fwd_sharpe, excursion)    = +0.84
Второй таргет ДУБЛИРОВАЛ первый («оба говорят: пойдёт ли цена вверх»), поэтому
v17 ушёл в sharpe-only — потеря второго таргета ничего не стоила.

DT-тезис: оставить проверенный направленный движок `&-fwd_sharpe` (T1) и добавить
ИСТИННО ОРТОГОНАЛЬНЫЙ второй таргет (T2), кодирующий ДРУГОЙ механизм рынка —
не «куда пойдёт», а «в каком режиме». Эмпирика BTC 1h (2025),
analyze_orthogonal_targets.py:
    corr(fwd_sharpe, atr_ratio_h12)   = −0.04   ← строго ортогональны ✅
    corr(fwd_sharpe, bb_width_h12)    = −0.02   ← строго ортогональны ✅
    corr(fwd_sharpe, extrema)         = −0.32   ← слабо анти-корр (разный механизм)
    corr(atr_hit,    bb_width_h12)    = −0.008  ← строго ортогональны ✅

XGBoostRegressorMultiTarget обучает оба таргета на ОБЩЕМ пуле фич; ортогональные
таргеты заставляют модель извлекать НЕпересекающуюся информацию.

────────────────────────────────────────────────────────────────────────────
ВАРИАНТЫ T2 (config: freqai.dt_second_target)
────────────────────────────────────────────────────────────────────────────
  "atr_ratio"  — DT-A: Направление × Расширение волатильности (РЕКОМЕНДУЕТСЯ).
                 T2 = mean((H-L)/C за t+1..t+N) / mean за последние atr_period − 1.
                 Вход: PPR + fwd_sharpe подтверждает направление И vol расширяется
                 (есть простор для движения; режет сигналы в штиле/сжатии).
  "bb_width"   — DT-D: Направление × BB-breakout (сжатие→расширение Боллинджера).
  "extrema"    — DT-B: Направление × Риск разворота (exhaustion-guard).
                 T2 ∈ [−1,+1]: +1 = у локального максимума, −1 = у минимума.
                 Вход long блокируется у вершины, short — у дна.
  "abs_return" — DT-C: |Сила движения| × (направление от PPR). ES-СОВМЕСТИМ
                 (fwd_sharpe ломает Early Stopping, abs_return — нет, см. журнал v19).
  "none"       — контрольный ран (≡ v18_fi sharpe-only).

────────────────────────────────────────────────────────────────────────────
LOOKAHEAD
────────────────────────────────────────────────────────────────────────────
Все T2 используют будущее окно ТОЛЬКО в самом таргете (это ЗАДАЧА предсказания,
не баг): shift(-N).rolling(N) либо future high/low loop. Фичи остаются past-only.
Последние N баров → NaN → FreqAI их дропает (как у &-fwd_sharpe).

Конфиг (новые ключи freqai):
   "dt_second_target": "atr_ratio",
   "dt_params": {"horizon": 12, "atr_period": 14, "bb_period": 20, "bb_std": 2.0,
                 "extrema_order": 12, "abs_clip_atr": 5.0},
   "entry_params": {"min_sharpe_long": 0.6, "min_sharpe_short": 0.6,
                    "dt_min_vol_expand": 0.0, "dt_max_extrema": 0.3,
                    "dt_extrema_mode": "guard",   # "guard" | "seek" (reversal-seek инверсия)
                    "dt_min_extrema": 0.3,        # порог для seek-режима
                    "dt_min_abs_return": 0.3}
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from PPRFreqAI_1h_ATR_v18_fi import PPRFreqAI_1h_ATR_v18_fi

EPS = 1e-9
# Трендовые таргеты TC (порт формул Target Lab) — через единый _named_target().
_NAMED = {"ema_slope_angle", "signed_abs_return", "traj_slope", "traj_mono",
          "regime_persistence", "sign_flip_rate", "excursion_mfe"}
# Допустимые значения второго таргета (защита от опечатки в конфиге).
_VALID_T2 = {"atr_ratio", "bb_width", "extrema", "abs_return", "none"} | _NAMED
# Допустимые ПЕРВИЧНЫЕ таргеты (одиночные конфиги TC). Все знаковые (вход по знаку).
_VALID_PRIMARY = {"fwd_sharpe", "ema_slope_angle", "signed_abs_return", "traj_slope", "traj_mono"}
_TRAJ_POINTS = [12, 24, 36, 48]


class PPRFreqAI_1h_ATR_DT(PPRFreqAI_1h_ATR_v18_fi):
    """DT: проверенный fwd_sharpe (T1) + ОРТОГОНАЛЬНЫЙ второй таргет (T2) по конфигу."""

    # ── FreqUI: подграфики предсказаний/сигналов для DT-линии ─────────────────
    # БАГ (исправлен): базовый plot_config (PPRFreqAI_1h_ATR) ссылался на
    # &-tp_long / &-tp_short — это таргеты v9, которых в DT-линии НЕТ (DT обучает
    # &-fwd_sharpe + &-dt_<target>). FreqUI молча пропускал отсутствующие колонки →
    # ML-подграфик был пустым ("не видно предсказаний"). Переопределяем под реальные
    # колонки DT. Перечислены ВСЕ варианты T2 — FreqUI отрисует только присутствующую.
    plot_config = {
        "main_plot": {},
        "subplots": {
            "PPR": {
                "ppr_long_mark":  {"color": "#26a69a", "type": "bar"},
                "ppr_short_mark": {"color": "#ef5350", "type": "bar"},
            },
            "ML T1 fwd_sharpe": {
                "&-fwd_sharpe": {"color": "#1e88e5"},
            },
            "ML T2 (dt_second_target)": {
                "&-dt_atr_ratio":  {"color": "#8e24aa"},
                "&-dt_bb_width":   {"color": "#6a1b9a"},
                "&-dt_abs_return": {"color": "#ab47bc"},
                "&-dt_extrema":    {"color": "#ba68c8"},
            },
            "FreqAI gate": {
                "do_predict": {"color": "#fdd835", "type": "bar"},
                "DI_values":  {"color": "#fb8c00"},
            },
        },
    }

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        _fr = self.config.get("freqai", {})

        # Какой ортогональный T2 обучаем/гейтим. "none" → контрольный sharpe-only.
        self.dt_second_target: str = str(_fr.get("dt_second_target", "atr_ratio")).lower()
        if self.dt_second_target not in _VALID_T2:
            raise ValueError(
                f"freqai.dt_second_target='{self.dt_second_target}' недопустим; "
                f"разрешено: {sorted(_VALID_T2)}"
            )

        # TC: ПЕРВИЧНЫЙ таргет (одиночные конфиги). "fwd_sharpe" (дефолт) → штатный движок v16;
        # иначе ПЕРЕЗАПИСЫВАЕМ значения колонки &-fwd_sharpe выбранным трендовым таргетом
        # (имя колонки сохраняем — downstream вход по знаку работает для знаковых таргетов).
        self.primary_target: str = str(_fr.get("primary_target", "fwd_sharpe")).lower()
        if self.primary_target not in _VALID_PRIMARY:
            raise ValueError(
                f"freqai.primary_target='{self.primary_target}' недопустим; "
                f"разрешено: {sorted(_VALID_PRIMARY)}"
            )

        # Параметры расчёта T2 (дефолты совпадают с протестированными в Target Lab).
        _dp = _fr.get("dt_params", {})
        self.dt_horizon: int = int(_dp.get("horizon", 12))
        self.dt_atr_period: int = int(_dp.get("atr_period", 14))
        # TC: периоды EMA для трендовых таргетов (ema_slope_angle / signed_abs_return / regime_persistence).
        self.dt_ema_period: int = int(_dp.get("ema_period", 50))
        self.dt_ema_fast: int = int(_dp.get("ema_fast", 50))
        self.dt_ema_slow: int = int(_dp.get("ema_slow", 200))
        self.dt_bb_period: int = int(_dp.get("bb_period", 20))
        self.dt_bb_std: float = float(_dp.get("bb_std", 2.0))
        self.dt_extrema_order: int = int(_dp.get("extrema_order", 12))
        self.dt_abs_clip_atr: float = float(_dp.get("abs_clip_atr", 5.0))
        # DT-B2: отдельный ДЛИННЫЙ extrema-таргет ТОЛЬКО для выхода (T3). 0 = выключен (выход по T2).
        # Идея: вход у среднего экстремума (o12 seek), выход у КРУПНОГО разворота (o24) → тренду дать добежать.
        self.dt_exit_extrema_order: int = int(_dp.get("exit_extrema_order", 0))

        # Пороги гейта T2 во входе (config-driven, не hyperopt — как у Шарп-порогов).
        _ep = _fr.get("entry_params", {})
        # atr_ratio / bb_width: требуем предсказанное расширение волатильности > порога.
        self.dt_min_vol_expand: float = float(_ep.get("dt_min_vol_expand", 0.0))
        # ВЕРХНЯЯ граница vol-режима (None = без ограничения). Позволяет инвертировать гейт:
        # торговать в зоне предсказанного СЖАТИЯ (t2 < dt_max_vol_expand). Phase 3 DT-A показал,
        # что прибыльные PPR-сделки сидят в режиме сжатия, а не расширения.
        _mve = _ep.get("dt_max_vol_expand", None)
        self.dt_max_vol_expand: float | None = float(_mve) if _mve is not None else None
        # extrema: |предсказание| должно быть НИЖЕ порога со стороны входа (не на истощении).
        self.dt_max_extrema: float = float(_ep.get("dt_max_extrema", 0.3))
        # extrema-режим гейта: "guard" (exhaustion-guard, по умолчанию — не входить у экстремума)
        # или "seek" (reversal-seek ИНВЕРСИЯ — входить ТОЛЬКО у предсказанного экстремума).
        # Аналог инверсии DT-A (dt_max_vol_expand): наивный guard может не платить, а seek — выстрелить,
        # т.к. PPR сам по себе разворотный паттерн (концентрация на предсказанных экстремумах).
        self.dt_extrema_mode: str = str(_ep.get("dt_extrema_mode", "guard")).lower()
        if self.dt_extrema_mode not in ("guard", "seek"):
            raise ValueError(
                f"freqai.entry_params.dt_extrema_mode='{self.dt_extrema_mode}' недопустим; "
                f"разрешено: 'guard' | 'seek'"
            )
        # Порог для seek-режима: |предсказание| должно быть ВЫШЕ него со стороны входа
        # (long требует t2 < −dt_min_extrema = у дна; short требует t2 > +dt_min_extrema = у вершины).
        self.dt_min_extrema: float = float(_ep.get("dt_min_extrema", 0.3))
        # ── DT-B2: выход по предсказанному ОБРАТНОМУ экстремуму (вместо/вместе с 2ATR-TP) ──
        # "off" — штатный 2ATR-TP (база); "replace" — выход ТОЛЬКО по extrema (SL/time остаются);
        # "both" — extrema ИЛИ 2ATR (что раньше). Long выходит у предсказанной вершины (t2>+thr),
        # short — у предсказанного дна (t2<−thr). Используется тот же предсказанный &-dt_extrema.
        self.extrema_exit_mode: str = str(_ep.get("extrema_exit_mode", "off")).lower()
        if self.extrema_exit_mode not in ("off", "replace", "both"):
            raise ValueError(
                f"freqai.entry_params.extrema_exit_mode='{self.extrema_exit_mode}' недопустим; "
                f"разрешено: 'off'|'replace'|'both'"
            )
        self.extrema_exit_thr: float = float(_ep.get("extrema_exit_thr", 0.10))
        # abs_return: предсказанная сила движения (в ATR) выше порога.
        self.dt_min_abs_return: float = float(_ep.get("dt_min_abs_return", 0.3))
        # TC: режим ВХОДА. "ppr_any" (дефолт, как DT-A) | "ppr_trend" (E1 — PPR, отфильтрованный по
        # направлению тренда EMA50/200: long только в бычьем режиме, short в медвежьем). ppr_trend
        # переиспользует структурный стоп PPR (без риска зомби). Не-PPR входы (ma_pullback/donchian/
        # pa_trend) реализуются отдельно с ATR-барьером (паттерн v25_mlrr).
        self.entry_mode: str = str(_ep.get("entry_mode", "ppr_any")).lower()
        self.dt_ema_fast2: int = int(_ep.get("entry_ema_fast", 50))
        self.dt_ema_slow2: int = int(_ep.get("entry_ema_slow", 200))

    # ── имя колонки второго таргета ───────────────────────────────────────────
    @property
    def _t2_col(self) -> str:
        return f"&-dt_{self.dt_second_target}"

    # ── имя колонки ДЛИННОГО extrema-таргета для выхода (T3, DT-B2) ─────────────
    @property
    def _t3_exit_col(self) -> str:
        return "&-dt_extrema_exit"

    # ── TC: единый расчёт трендовых таргетов (порт формул Target Lab) ──────────
    def _named_target(self, name: str, df: DataFrame, N: int) -> "DataFrame":
        """Значения трендового таргета (lookahead ТОЛЬКО через shift(-N) — это задача таргета).
        Считается на ВСЕХ барах (без mask, правило #24). Хвост (нет будущего) → NaN."""
        c, h, l = df["close"], df["high"], df["low"]
        atr = ta.ATR(h, l, c, timeperiod=self.dt_atr_period)
        atr_pct = (atr / c).clip(lower=EPS)

        if name == "ema_slope_angle":
            ema = c.ewm(span=self.dt_ema_period, adjust=False).mean()
            slope = (ema.shift(-N) - ema) / ema / N
            out = np.sin(np.arctan(slope / atr_pct))
        elif name == "signed_abs_return":
            ema = c.ewm(span=self.dt_ema_period, adjust=False).mean()
            direction = np.sign((ema - ema.shift(5)) / ema.shift(5))
            abs_log = np.abs(np.log(c.shift(-N) / c))
            out = (abs_log / atr_pct).clip(upper=self.dt_abs_clip_atr) * direction
        elif name in ("traj_slope", "traj_mono"):
            clip = self.dt_abs_clip_atr * 4
            rets = {p: ((c.shift(-p) / c - 1.0) / atr_pct).clip(-clip, clip) for p in _TRAJ_POINTS}
            if name == "traj_slope":
                hh = np.array(_TRAJ_POINTS, float); hc = hh - hh.mean()
                out = sum(hc[i] * rets[_TRAJ_POINTS[i]] for i in range(len(_TRAJ_POINTS))) / float((hc ** 2).sum())
            else:
                r48 = rets[48]
                same = sum((np.sign(rets[p]) == np.sign(r48)).astype(float) for p in _TRAJ_POINTS) / len(_TRAJ_POINTS)
                out = r48 * same
        elif name == "regime_persistence":
            ef = c.ewm(span=self.dt_ema_fast, adjust=False).mean()
            es = c.ewm(span=self.dt_ema_slow, adjust=False).mean()
            regime = np.sign(ef - es)
            out = sum((regime.shift(-k) == regime).astype(float) for k in range(1, N + 1)) / N
        elif name == "sign_flip_rate":
            s = np.sign(c.pct_change())
            out = sum((s.shift(-(j + 1)) != s.shift(-j)).astype(float) for j in range(1, N)) / (N - 1)
        elif name == "excursion_mfe":
            fwd_high = h.rolling(N).max().shift(-N)
            out = ((fwd_high - c) / atr).clip(lower=0, upper=6.0)
        else:
            raise ValueError(f"_named_target: неизвестный таргет {name!r}")

        tail = max(_TRAJ_POINTS) if name in ("traj_slope", "traj_mono") else N
        out.iloc[-tail:] = np.nan
        return out

    # ── set_freqai_targets: T1 (fwd_sharpe из v16 / primary_target) + ортогональный T2 ─
    def set_freqai_targets(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        # super() (цепочка v16) даёт &-fwd_sharpe (T1, направленный движок v19).
        dataframe = super().set_freqai_targets(dataframe, metadata, **kwargs)
        # TC: одиночный конфиг — ПЕРЕЗАПИСЫВАЕМ первичную колонку трендовым таргетом
        # (имя &-fwd_sharpe сохраняем; вход по знаку работает для знаковых таргетов).
        if (self.primary_target != "fwd_sharpe" and not dataframe.empty
                and "&-fwd_sharpe" in dataframe.columns):
            dataframe["&-fwd_sharpe"] = self._named_target(
                self.primary_target, dataframe, self.dt_horizon).astype("float32")
        if dataframe.empty or self.dt_second_target == "none":
            return dataframe

        N = self.dt_horizon
        c, h, l = dataframe["close"], dataframe["high"], dataframe["low"]

        if self.dt_second_target == "atr_ratio":
            # Расширение нормированного диапазона: future_vol / current_vol − 1.
            # >0 → волатильность вырастет, <0 → сожмётся. (Target Lab atr_ratio.py)
            hl_range = (h - l) / c
            current = hl_range.rolling(self.dt_atr_period).mean()
            current = current.where(current > EPS, np.nan)
            future = hl_range.shift(-N).rolling(N).mean()
            dataframe[self._t2_col] = (future / current - 1.0).astype("float32")

        elif self.dt_second_target == "bb_width":
            # Изменение ширины полос Боллинджера (squeeze→expansion). (bb_width_change.py)
            mid = c.rolling(self.dt_bb_period).mean()
            std = c.rolling(self.dt_bb_period).std()
            bbw = (2.0 * self.dt_bb_std * std) / mid
            bbw = bbw.where(bbw > EPS, np.nan)
            future_bbw = bbw.shift(-N).rolling(N).mean()
            dataframe[self._t2_col] = (future_bbw / bbw - 1.0).astype("float32")

        elif self.dt_second_target == "extrema":
            dataframe[self._t2_col] = self._extrema_target(
                dataframe, self.dt_extrema_order
            ).astype("float32")
            # DT-B2: дополнительный ДЛИННЫЙ extrema-таргет (T3) для выхода у крупного разворота.
            if self.dt_exit_extrema_order > 0:
                dataframe[self._t3_exit_col] = self._extrema_target(
                    dataframe, self.dt_exit_extrema_order
                ).astype("float32")

        elif self.dt_second_target == "abs_return":
            # |log(close.shift(-N)/close)| / (ATR14/close): сила движения в ATR.
            # ВСЕГДА положителен → ES не может «обнулить» модель (см. v19_estest).
            future_close = c.shift(-N)
            abs_log = np.abs(np.log(future_close / c))
            atr = ta.ATR(h, l, c, timeperiod=self.dt_atr_period)
            atr_norm = (atr / c).clip(lower=EPS)
            dataframe[self._t2_col] = (
                (abs_log / atr_norm).clip(upper=self.dt_abs_clip_atr).astype("float32")
            )

        elif self.dt_second_target in _NAMED:
            # TC: трендовый T2 через единый помощник (regime_persistence/sign_flip_rate/excursion_mfe/…).
            dataframe[self._t2_col] = self._named_target(
                self.dt_second_target, dataframe, N).astype("float32")

        return dataframe

    # ── extrema-таргет (gaussian-smoothed локальные экстремумы) ────────────────
    @staticmethod
    def _extrema_target(dataframe: DataFrame, order: int) -> "np.ndarray":
        """
        +1 у локального максимума, −1 у минимума, плавно через gaussian-smoothing.
        Lookahead присутствует ТОЛЬКО в таргете (±order будущих баров) — это норма.
        Если scipy недоступен → возвращаем нули (T2 нейтрализуется, не падаем).
        """
        try:
            from scipy.ndimage import gaussian_filter1d
            from scipy.signal import argrelextrema
        except Exception:
            return np.zeros(len(dataframe), dtype=float)

        lows = dataframe["low"].values
        highs = dataframe["high"].values
        n = len(dataframe)
        labels = np.zeros(n, dtype=float)

        min_idx = argrelextrema(lows, np.less_equal, order=order)[0]
        max_idx = argrelextrema(highs, np.greater_equal, order=order)[0]
        labels[min_idx] = -1.0
        labels[max_idx] = 1.0

        sigma = max(1.0, order / 4.0)
        sm = gaussian_filter1d(labels, sigma=sigma)
        pos = np.where(sm > 0, sm, 0.0)
        neg = np.where(sm < 0, sm, 0.0)
        if pos.max() > 0:
            pos = pos / pos.max()
        if abs(neg.min()) > 0:
            neg = neg / abs(neg.min())
        out = pos + neg
        out[:order] = np.nan
        return out

    # ── populate_entry_trend: AND-гейт T1 (sharpe) И ортогональный гейт T2 ────
    def populate_entry_trend(
        self, dataframe: DataFrame, metadata: dict
    ) -> DataFrame:
        """
        Базовый sharpe-гейт берём у v16 (ppr + do_predict + знак fwd_sharpe), затем
        накладываем ДОПОЛНИТЕЛЬНЫЙ AND-фильтр по ортогональному T2.

        Семантика T2-гейта по типу:
          atr_ratio / bb_width — режим, направление-агностичен: расширение > порога
                                  требуется и для long, и для short.
          extrema              — знаковый guard: long блокируется у максимума
                                  (T2 > +порога), short — у минимума (T2 < −порога).
          abs_return           — сила движения > порога (для обоих направлений).
        """
        # v16 проставляет enter_long/enter_short по ppr + sharpe-гейту.
        dataframe = super().populate_entry_trend(dataframe, metadata)

        # TC E1: trend-aligned PPR — оставить long только в бычьем EMA-режиме, short в медвежьем.
        if self.entry_mode == "ppr_trend" and not dataframe.empty:
            cc = dataframe["close"]
            bull = (cc.ewm(span=self.dt_ema_fast2, adjust=False).mean()
                    > cc.ewm(span=self.dt_ema_slow2, adjust=False).mean())
            dataframe.loc[~bull, "enter_long"] = 0
            dataframe.loc[bull, "enter_short"] = 0

        t2 = self._t2_col
        if self.dt_second_target == "none" or t2 not in dataframe.columns:
            return dataframe  # контрольный ран или нет предсказания T2 → только T1

        if self.dt_second_target in ("atr_ratio", "bb_width"):
            # Режимный фильтр: нижняя граница vol-режима (расширение > порога).
            keep = dataframe[t2] > self.dt_min_vol_expand
            # Опц. верхняя граница: позволяет инверсию (торговать в зоне сжатия t2 < порога).
            if self.dt_max_vol_expand is not None:
                keep &= dataframe[t2] < self.dt_max_vol_expand
            dataframe.loc[~keep, ["enter_long", "enter_short"]] = 0

        elif self.dt_second_target == "abs_return":
            keep = dataframe[t2] > self.dt_min_abs_return
            dataframe.loc[~keep, ["enter_long", "enter_short"]] = 0

        elif self.dt_second_target == "regime_persistence":
            # Режимный фильтр (направление-агностичен, как atr_ratio): regime_persistence ∈ ~[0.74,1.03].
            # ПРЯМОЙ гейт — вход только в устойчивом тренде (t2 > dt_min_vol_expand, напр. 0.93/0.98).
            # ИНВЕРСИЯ — вход у разворота режима (t2 < dt_max_vol_expand, напр. 0.86/0.78), логика DT-A.
            # gate off ⇔ dt_min_vol_expand=0.0 (regime_pers всегда >0) и dt_max_vol_expand=None.
            keep = dataframe[t2] > self.dt_min_vol_expand
            if self.dt_max_vol_expand is not None:
                keep &= dataframe[t2] < self.dt_max_vol_expand
            dataframe.loc[~keep, ["enter_long", "enter_short"]] = 0

        elif self.dt_second_target == "extrema":
            if self.dt_extrema_mode == "guard":
                # exhaustion-guard (momentum): НЕ входить у экстремума —
                # long нельзя у вершины (t2 > +порога); short нельзя у дна (t2 < −порога).
                block_long = dataframe[t2] > self.dt_max_extrema
                block_short = dataframe[t2] < -self.dt_max_extrema
                dataframe.loc[block_long, "enter_long"] = 0
                dataframe.loc[block_short, "enter_short"] = 0
            else:  # "seek"
                # reversal-seek (mean-reversion, ИНВЕРСИЯ): входить ТОЛЬКО у экстремума —
                # long требует t2 < −порога (близко к дну → отскок вверх),
                # short требует t2 > +порога (близко к вершине → отскок вниз).
                allow_long = dataframe[t2] < -self.dt_min_extrema
                allow_short = dataframe[t2] > self.dt_min_extrema
                dataframe.loc[~allow_long, "enter_long"] = 0
                dataframe.loc[~allow_short, "enter_short"] = 0

        return dataframe

    # ── DT-B2: выход по предсказанному обратному экстремуму ─────────────────────
    def custom_exit(
        self,
        pair: str,
        trade: "Any",
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:
        """
        extrema_exit_mode='off' → штатный 2ATR-TP базы (super).
        'replace' → выход ТОЛЬКО по предсказанному обратному экстремуму (SL/time из базы остаются).
        'both'    → extrema ИЛИ 2ATR-TP (что наступит раньше).
        Long закрывается у предсказанной ВЕРШИНЫ (&-dt_extrema > +thr), short — у ДНА (< −thr).
        """
        if self.extrema_exit_mode == "off" or self.dt_second_target != "extrema":
            return super().custom_exit(
                pair, trade, current_time, current_rate, current_profit, **kwargs
            )

        # time_exit (как в базе) — форс-выход по длительности
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours.value):
            return "time_exit"

        info = self.trade_data.get(trade.id)
        if info is None:
            return None
        if info.get("entry_time"):
            if 0 < (current_time - info["entry_time"]).total_seconds() < 3600:
                return None

        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return None
        # Выход по ДЛИННОМУ extrema-таргету (T3, o24), если обучен; иначе по T2 (o12).
        exit_col = self._t3_exit_col if self._t3_exit_col in df.columns else self._t2_col
        if exit_col not in df.columns:
            return None
        last = df.iloc[-1]
        ex_val = float(last[exit_col])

        # extrema-выход: long у (крупной) вершины, short у (крупного) дна
        if not trade.is_short and ex_val > self.extrema_exit_thr:
            return "extrema_top"
        if trade.is_short and ex_val < -self.extrema_exit_thr:
            return "extrema_bot"

        # 'both' — дополнительно штатный 2ATR-TP
        if self.extrema_exit_mode == "both":
            if not trade.is_short and float(last["high"]) >= info["tp_price"]:
                return "tp_long"
            if trade.is_short and float(last["low"]) <= info["tp_price"]:
                return "tp_short"

        return None
