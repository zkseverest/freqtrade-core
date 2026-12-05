"""
CLSFreqAI_1h_ETH — базовый движок КЛАССИФИКАЦИОННЫХ FreqAI-стратегий (ETH/USDT:USDT, 1h)
=========================================================================================

Написан С НУЛЯ (не наследник цепочки PPRFreqAI_1h_ATR_* — feedback_engine_from_scratch).
Назначение: РЕФЕРЕНС-реализация и проверка механики классификаторов FreqAI 2026.4
(ревизия запрета «Classifier сломан» от 2026-07-11, журнал CLSFreqAI_1h_ETH.md).

ТРИ РЕЖИМА (freqai.cls_mode в конфиге — у каждого режима СВОЙ identifier, ошибка #12/#34):

  "single" — ОДИН таргет, 3 класса (triple-barrier де Прадо, симметричный):
      &-cls3 ∈ {'up','down','flat'}: верхний барьер +k×ATR первым → 'up',
      нижний −k×ATR первым → 'down', ни один за horizon баров → 'flat'.
      Модель: XGBoostClassifierSW. Вход: pred=='up' & P(up)>thr (short зеркально).

  "dual" — ДВА таргета, по 2 класса каждый (исходы лонг- и шорт-сетапа):
      &-cls_l ∈ {'lwin','lloss'}: TP(+tp×ATR) раньше SL(−sl×ATR) за horizon → 'lwin'
      &-cls_s ∈ {'swin','sloss'}: зеркально для шорта.
      Модель: LightGBMClassifierMultiTarget (штатная). ⚠️ Имена классов ОБЯЗАНЫ быть
      глобально уникальны между таргетами (FreqaiMultiOutputClassifier:
      "Class labels must be unique across targets"). Вход: P(lwin)>thr & P(lwin)>=P(swin).

  "meta" — МЕТА-ЛЕЙБЛИНГ (де Прадо): паттерн PPR = первичный сигнал, классификатор
      предсказывает исход сетапа. Таргет на ВСЕХ барах (правило #24 — НИКАКИХ NaN-масок):
      направление сетапа = PPR-направление на паттерн-барах, иначе знак наклона EMA20
      (универсальная формула). &-cls_m ∈ {'mwin','mloss'} — TP-first-hit / нет.
      Балансировка: sample_weight × N на PPR-барах (cls_sample_weight_multiplier,
      модель XGBoostClassifierSW по %-ppr_*_mark). Вход: PPR-бар & P(mwin)>thr.

ПРАВИЛА КЛАССИФИКАТОРА (методология agent/workflows/freqai-classification-methodology.md):
  1. Метки таргета — ТОЛЬКО строки (int/float метки ломают XGBoostClassifier.predict:
     rename/inverse_transform по labels_std, ошибка #35 / GitHub #9853).
  2. Все классы обязаны присутствовать в КАЖДОМ train-окне (иначе тихая переклейка
     колонок вероятностей, GitHub #10653) — контроль: XGBoostClassifierSW проверяет
     cls_expected_classes и падает громко.
  3. NaN в таргете — только хвост без будущего окна (дропается штатно), не маска.
  4. fit_live_predictions_candles с классификаторами НЕ использовать (открытый #10828).
  5. Имена классов = имена колонок вероятностей в датафрейме стратегии — уникальные,
     без коллизий с OHLCV/фичами.

ПАТТЕРН PPR: формулы продублированы 1:1 из analytics/signals/ppr_{long,short}.py
(в FreqAI-контейнере нет analytics/ — прецедент IchimokuFreqAI_4h_ETH). При правке
сигнала — править ОБА места.

ВЫХОД: ATR-барьер (confirm_trade_entry → trade_data), те же множители что и в разметке
таргета (урок #22: метка = торгуемый исход). custom_stoploss ВСЕГДА return None когда
нет данных. bot_loop_start: чистка temp_key (86400) + восстановление после рестарта (#32).

Журнал: user-data-ai/strategies/CLSFreqAI_1h_ETH.md
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import (
    DecimalParameter,
    IntParameter,
    IStrategy,
    stoploss_from_absolute,
)

logger = logging.getLogger(__name__)

_EPS = 1e-8

# ── FL-группы (переподбор признаков 2026-07-13): prod-копии feature_lab из strategies/.
# Механизм = компактный порт _add_fl_groups из PPRFreqAI_1h_ATR_v23_dtfl (та же семантика:
# feature_mode="fl_groups" → фичсет ТОЛЬКО из запрошенных групп; иначе базовый мини-набор).
import fl_divergence, fl_ichimoku, fl_impulse, fl_levels, fl_macd_extended  # noqa: E401
import fl_microstructure, fl_momentum, fl_multi_timeframe, fl_prediction_proxy  # noqa: E401
import fl_regime, fl_returns, fl_sequence_patterns, fl_smart_money, fl_speed  # noqa: E401
import fl_strategy_metrics, fl_swing_position, fl_time_features, fl_trend  # noqa: E401
import fl_volatility, fl_volume  # noqa: E401

_FL_MODULES = [
    fl_volatility, fl_volume, fl_trend, fl_swing_position, fl_regime, fl_impulse,
    fl_levels, fl_time_features, fl_sequence_patterns, fl_prediction_proxy,
    fl_momentum, fl_ichimoku, fl_returns, fl_strategy_metrics, fl_multi_timeframe,
    fl_divergence, fl_smart_money, fl_macd_extended, fl_microstructure, fl_speed,
]
_FL_REGISTRY = {m.GROUP: m.build for m in _FL_MODULES}
_FL_SRC_COLS = ("date", "open", "high", "low", "close", "volume")
_FL_MIN_HIST = 300  # паддинг короткого df (reuse-путь FreqAI зовёт FE на tail(1))

# Имена классов по режимам — единая точка истины (стратегия + конфиг cls_expected_classes)
_CLASSES_SINGLE = ("down", "flat", "up")
_CLASSES_DUAL_L = ("lloss", "lwin")
_CLASSES_DUAL_S = ("sloss", "swin")
_CLASSES_META = ("mloss", "mwin")


class CLSFreqAI_1h_ETH(IStrategy):
    """Базовый движок классификационных FreqAI-стратегий: single / dual / meta."""

    INTERFACE_VERSION = 3
    timeframe = "1h"
    can_short = True
    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = True
    minimal_roi = {"0": 100}  # выходом управляет custom_exit — ROI не должен закрывать раньше
    stoploss = -0.10  # fallback конфига; реальный SL — custom_stoploss (ATR)
    use_custom_stoploss = True
    startup_candle_count = 200

    # ── ML-гейт: минимальная вероятность целевого класса ──
    min_proba = DecimalParameter(0.30, 0.90, default=0.50, decimals=2, space="buy")

    # ── ATR-барьер выхода (совпадает с разметкой таргета — урок #22) ──
    sl_atr_mult = DecimalParameter(0.5, 3.0, default=1.0, decimals=2, space="sell")
    tp_atr_mult = DecimalParameter(0.5, 6.0, default=2.0, decimals=2, space="sell")
    max_trade_hours = IntParameter(4, 96, default=12, space="sell")

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

        _fr = self.config.get("freqai", {})

        # Режим классификации — обязателен в конфиге, у каждого режима свой identifier
        self.cls_mode: str = str(_fr.get("cls_mode", "single")).lower()
        if self.cls_mode not in ("single", "dual", "meta"):
            raise ValueError(
                f"freqai.cls_mode='{self.cls_mode}' недопустим; разрешено: 'single'|'dual'|'meta'"
            )

        _cp = _fr.get("cls_params", {})
        # Горизонт разметки в барах; ДОЛЖЕН совпадать с label_period_candles (#4/#6)
        self.horizon: int = int(_cp.get("horizon", 12))
        self.atr_period: int = int(_cp.get("atr_period", 14))
        _lp = _fr.get("feature_parameters", {}).get("label_period_candles")
        if _lp is not None and int(_lp) != self.horizon:
            raise ValueError(
                f"cls_params.horizon={self.horizon} != label_period_candles={_lp} "
                f"(должны совпадать, ошибка #4/#6)"
            )

        _ep = _fr.get("entry_params", {})
        # Порог/барьеры переопределяемы через entry_params (свип без hyperopt, конвенция DT)
        self.min_proba_val: float = float(_ep.get("min_proba", self.min_proba.value))
        self.sl_atr_mult_val: float = float(_ep.get("sl_atr_mult", self.sl_atr_mult.value))
        self.tp_atr_mult_val: float = float(_ep.get("tp_atr_mult", self.tp_atr_mult.value))
        self.max_trade_hours_val: int = int(_ep.get("max_trade_hours", self.max_trade_hours.value))
        # Отключение стороны (диагностика long/short атрибуции)
        self.enable_long: bool = bool(_ep.get("enable_long", True))
        self.enable_short: bool = bool(_ep.get("enable_short", True))

        # ── Фичсет: "base" (мини-набор движка) | "fl_groups" (только запрошенные FL-группы) ──
        self.feature_mode: str = str(_fr.get("feature_mode", "base")).lower()
        self.fl_groups: list = list(_fr.get("fl_groups", []))
        if self.feature_mode == "fl_groups":
            unknown = [g for g in self.fl_groups if g not in _FL_REGISTRY]
            if unknown or not self.fl_groups:
                raise ValueError(
                    f"feature_mode='fl_groups': неизвестные группы {unknown}; "
                    f"доступны: {sorted(_FL_REGISTRY)}"
                )

        # single: симметричный triple-barrier требует sl == tp (иначе шорт-вход по 'down'
        # не соответствует своей метке — см. докстринг класса)
        if self.cls_mode == "single" and abs(self.sl_atr_mult_val - self.tp_atr_mult_val) > _EPS:
            raise ValueError(
                f"cls_mode='single': sl_atr_mult ({self.sl_atr_mult_val}) должен равняться "
                f"tp_atr_mult ({self.tp_atr_mult_val}) — симметричный triple-barrier"
            )

    # ─────────────────────────────────────────────────────────────────────
    # PPR-гейты (дублирование 1:1 из analytics/signals/ppr_{long,short}.py)
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _ppr_gates(df: DataFrame) -> tuple:
        """PPR long/short маски — единая формула (копия analytics/signals/ppr_*.py).

        Вызывается из populate_indicators (вход), set_freqai_targets (направление
        мета-метки) и feature_engineering_standard (mark-фичи для sample weighting) —
        гейт-колонок populate_indicators в FreqAI-датафреймах НЕТ, считаем на месте.
        """
        h, l, c, o = df["high"], df["low"], df["close"], df["open"]
        prev_h, prev_l, prev_c, prev_o = h.shift(1), l.shift(1), c.shift(1), o.shift(1)
        prev2_l, prev2_h = l.shift(2), h.shift(2)

        ppr_long = (
            (prev_c < prev_o)      # C1 медвежья
            & (prev_l < prev2_l)   # новый локальный минимум на C1
            & (c > o)              # C2 бычья
            & (c > prev_h)         # закрытие выше high C1
            & (l >= prev_l)        # low не пробил поддержку
        )
        ppr_short = (
            (prev_c > prev_o)      # C1 бычья
            & (prev_h > prev2_h)   # новый локальный максимум на C1
            & (c < o)              # C2 медвежья
            & (c < prev_l)         # закрытие ниже low C1
            & (h <= prev_h)        # high не пробил сопротивление
        )
        return ppr_long.fillna(False), ppr_short.fillna(False)

    # ─────────────────────────────────────────────────────────────────────
    # ИНДИКАТОРЫ + FreqAI
    # ─────────────────────────────────────────────────────────────────────

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe

        # Сырой ATR14 — для ATR-барьера входа/выхода (НЕ фича, без %-)
        dataframe["atr14_raw"] = ta.ATR(dataframe, timeperiod=14)

        ppr_long, ppr_short = self._ppr_gates(dataframe)
        dataframe["ppr_long_gate"] = ppr_long
        dataframe["ppr_short_gate"] = ppr_short

        # FreqAI ML-колонки — ПОСЛЕДНИМ вызовом (иначе ML-колонки недоступны)
        dataframe = self.freqai.start(dataframe, metadata, self)
        return dataframe

    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: dict, **kwargs
    ) -> DataFrame:
        """Периодные фичи (по indicator_periods_candles из конфига)."""
        if dataframe.empty or self.feature_mode == "fl_groups":
            return dataframe  # fl_groups: базовые фичи подавлены — фичсет только из групп
        c = dataframe["close"]

        dataframe["%-rsi-period"] = ta.RSI(dataframe, timeperiod=period)
        dataframe["%-adx-period"] = ta.ADX(dataframe, timeperiod=period)
        dataframe["%-atr_pct-period"] = (
            ta.ATR(dataframe, timeperiod=period) / c.replace(0, np.nan)
        ).clip(0, 0.5)

        # BB width — ручной расчёт через SMA+STDDEV (ta.BBANDS с int nbdev падает, ошибка #2)
        sma = ta.SMA(dataframe, timeperiod=period)
        std = ta.STDDEV(dataframe, timeperiod=period)
        dataframe["%-bb_width-period"] = (
            (4.0 * std) / pd.Series(sma).replace(0, np.nan)
        ).clip(0, 1)

        v = dataframe["volume"]
        v_std = v.rolling(period).std().replace(0, np.nan)
        dataframe["%-volume_z-period"] = (
            (v - v.rolling(period).mean()) / v_std
        ).clip(-5, 5)

        for col in dataframe.columns:
            if col.startswith("%-"):
                dataframe[col] = (
                    dataframe[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                )
        return dataframe

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """Свечные фичи одной свечи (не зависят от периода). metadata обязателен (#14)."""
        if dataframe.empty or self.feature_mode == "fl_groups":
            return dataframe  # fl_groups: базовые фичи подавлены
        o, h, l, c = dataframe["open"], dataframe["high"], dataframe["low"], dataframe["close"]
        rng = (h - l).replace(0, np.nan)

        dataframe["%-pct_change"] = c.pct_change().clip(-0.2, 0.2)
        dataframe["%-hl_range_pct"] = ((h - l) / c.replace(0, np.nan)).clip(0, 0.3)
        dataframe["%-close_pos"] = ((c - l) / rng).clip(0, 1)
        dataframe["%-body_pct"] = ((c - o) / c.replace(0, np.nan)).clip(-0.2, 0.2)
        dataframe["%-upper_wick"] = ((h - np.maximum(o, c)) / rng).clip(0, 1)
        dataframe["%-lower_wick"] = ((np.minimum(o, c) - l) / rng).clip(0, 1)
        dataframe["%-vol_change"] = dataframe["volume"].pct_change().clip(-5, 5)

        for col in dataframe.columns:
            if col.startswith("%-"):
                dataframe[col] = (
                    dataframe[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                )
        return dataframe

    def _add_fl_groups(self, dataframe: DataFrame) -> None:
        """Считает запрошенные FL-группы, эмитит %-{GROUP}__{col} (порт из v23_dtfl).

        FL-модули ожидают DatetimeIndex и/или колонку date — отдаём оба; эмит через
        .values (позиционно). Короткий df (reuse-путь: FreqAI зовёт FE на tail(1) ради
        схемы) паддим синтетикой назад до _FL_MIN_HIST — значения при reuse не
        используются, нужны только имена колонок."""
        src = dataframe[[c for c in _FL_SRC_COLS if c in dataframe.columns]].copy()
        if "date" in src.columns:
            src.index = pd.DatetimeIndex(src["date"])
        orig_len = len(src)
        if orig_len < _FL_MIN_HIST:
            n_pad = _FL_MIN_HIST - orig_len
            pad_idx = pd.date_range(end=src.index[0], periods=n_pad + 1, freq="1h")[:-1]
            pad = pd.DataFrame({c: src.iloc[0][c] for c in src.columns}, index=pad_idx)
            src = pd.concat([pad, src])
        for g in self.fl_groups:
            feats = _FL_REGISTRY[g](src.copy())
            for col in feats.columns:
                s = feats[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                dataframe[f"%-{g}__{col}"] = s.iloc[-orig_len:].astype("float32").values

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        """base: время + PPR-марки. fl_groups: запрошенные FL-группы + PPR-марки."""
        if dataframe.empty:
            return dataframe

        if self.feature_mode == "fl_groups":
            # фичсет = только группы (time покрывает fl_time_features, если запрошена)
            self._add_fl_groups(dataframe)
        else:
            hour = dataframe["date"].dt.hour
            dow = dataframe["date"].dt.dayofweek
            dataframe["%-hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
            dataframe["%-hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
            dataframe["%-dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
            dataframe["%-dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

        # Mark-фичи PPR (0/1): (а) легитимные признаки; (б) триггер pattern sample
        # weighting в XGBoostClassifierSW (cls_sample_weight_multiplier) — критично
        # для режима meta (веса ×N на паттерн-барах вместо NaN-маски, правило #24)
        # ЭМИТ В ОБОИХ режимах фичсета.
        ppr_long, ppr_short = self._ppr_gates(dataframe)
        dataframe["%-ppr_long_mark"] = ppr_long.astype("float32")
        dataframe["%-ppr_short_mark"] = ppr_short.astype("float32")
        return dataframe

    # ─────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ: строковые классы (обязательно для классификаторов FreqAI)
    # ─────────────────────────────────────────────────────────────────────

    def _first_hit_labels(
        self,
        df: DataFrame,
        direction: np.ndarray,
        tp_mult: float,
        sl_mult: float,
        win_label: str,
        loss_label: str,
    ) -> np.ndarray:
        """Бинарная разметка TP/SL first-hit от close[t] в заданном направлении.

        direction: +1 (лонг-сетап) / −1 (шорт-сетап) на каждый бар.
        TP = entry ± tp_mult×ATR, SL = entry ∓ sl_mult×ATR, окно horizon баров.
        TP первым → win_label; SL первым, одновременное касание (консервативно) или
        таймаут → loss_label. Хвост без полного окна → NaN (дропается штатно — это
        НЕ маска #24: NaN только на последних horizon барах).
        """
        n = len(df)
        close = df["close"].to_numpy(dtype=float)
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        atr = ta.ATR(df, timeperiod=self.atr_period).to_numpy(dtype=float)
        H = self.horizon

        labels = np.full(n, np.nan, dtype=object)
        for t in range(n - H):
            a = atr[t]
            if not np.isfinite(a) or a <= 0:
                labels[t] = loss_label  # нет ATR (прогрев) — консервативно loss
                continue
            entry = close[t]
            hi = high[t + 1: t + H + 1]
            lo = low[t + 1: t + H + 1]
            if direction[t] > 0:
                tp_hits = hi >= entry + tp_mult * a
                sl_hits = lo <= entry - sl_mult * a
            else:
                tp_hits = lo <= entry - tp_mult * a
                sl_hits = hi >= entry + sl_mult * a
            tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else H + 1
            sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else H + 1
            labels[t] = win_label if tp_i < sl_i else loss_label
        return labels

    def _triple_barrier_labels(self, df: DataFrame, k_mult: float) -> np.ndarray:
        """3-классный симметричный triple-barrier (де Прадо): 'up'/'down'/'flat'.

        Верхний барьер +k×ATR первым → 'up'; нижний −k×ATR первым → 'down';
        ни один за horizon → 'flat'; одновременное касание в одном баре → 'flat'
        (консервативно: направление не определено). Хвост → NaN.
        """
        n = len(df)
        close = df["close"].to_numpy(dtype=float)
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        atr = ta.ATR(df, timeperiod=self.atr_period).to_numpy(dtype=float)
        H = self.horizon

        labels = np.full(n, np.nan, dtype=object)
        for t in range(n - H):
            a = atr[t]
            if not np.isfinite(a) or a <= 0:
                labels[t] = "flat"  # нет ATR (прогрев) — нейтрально
                continue
            entry = close[t]
            hi = high[t + 1: t + H + 1]
            lo = low[t + 1: t + H + 1]
            up_hits = hi >= entry + k_mult * a
            dn_hits = lo <= entry - k_mult * a
            up_i = int(np.argmax(up_hits)) if up_hits.any() else H + 1
            dn_i = int(np.argmax(dn_hits)) if dn_hits.any() else H + 1
            if up_i > H and dn_i > H:
                labels[t] = "flat"
            elif up_i < dn_i:
                labels[t] = "up"
            elif dn_i < up_i:
                labels[t] = "down"
            else:
                labels[t] = "flat"  # одновременное касание — направление не определено
        return labels

    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        if dataframe.empty:
            return dataframe

        if self.cls_mode == "single":
            # Один 3-классный таргет; sl==tp==k (проверено в __init__)
            dataframe["&-cls3"] = self._triple_barrier_labels(
                dataframe, k_mult=self.tp_atr_mult_val
            )

        elif self.cls_mode == "dual":
            # Два бинарных таргета — исходы лонг- и шорт-сетапа.
            # ⚠️ Классы уникальны МЕЖДУ таргетами (lwin/lloss vs swin/sloss) —
            # требование FreqaiMultiOutputClassifier
            n = len(dataframe)
            dataframe["&-cls_l"] = self._first_hit_labels(
                dataframe, np.ones(n), self.tp_atr_mult_val, self.sl_atr_mult_val,
                "lwin", "lloss",
            )
            dataframe["&-cls_s"] = self._first_hit_labels(
                dataframe, -np.ones(n), self.tp_atr_mult_val, self.sl_atr_mult_val,
                "swin", "sloss",
            )

        else:  # meta
            # Направление сетапа на КАЖДОМ баре (универсальная формула, без NaN-маски #24):
            # PPR-направление на паттерн-барах, иначе знак наклона EMA20 (fallback-контекст)
            ppr_long, ppr_short = self._ppr_gates(dataframe)
            ema20 = ta.EMA(dataframe, timeperiod=20)
            ema_dir = np.where(ema20.diff(3).fillna(0.0).to_numpy() >= 0, 1.0, -1.0)
            direction = np.where(
                ppr_long.to_numpy(), 1.0,
                np.where(ppr_short.to_numpy(), -1.0, ema_dir),
            )
            dataframe["&-cls_m"] = self._first_hit_labels(
                dataframe, direction, self.tp_atr_mult_val, self.sl_atr_mult_val,
                "mwin", "mloss",
            )

        return dataframe

    # ─────────────────────────────────────────────────────────────────────
    # ВХОД: вероятности классов = колонки с именами классов (без &-префикса)
    # ─────────────────────────────────────────────────────────────────────

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        if "do_predict" not in dataframe.columns:
            return dataframe

        dp = dataframe["do_predict"] == 1
        thr = self.min_proba_val

        long_cond = pd.Series(False, index=dataframe.index)
        short_cond = pd.Series(False, index=dataframe.index)
        long_tag, short_tag = "cls_long", "cls_short"

        if self.cls_mode == "single":
            # Требуются: предсказанный класс (&-cls3, строка) + вероятности 'up'/'down'
            if "&-cls3" not in dataframe.columns:
                return dataframe
            p_up = dataframe.get("up")
            p_dn = dataframe.get("down")
            if p_up is None or p_dn is None:
                logger.warning(
                    "[CLS single] колонки вероятностей 'up'/'down' отсутствуют — "
                    "проверь классы train-окна (#10653)"
                )
                return dataframe
            pred = dataframe["&-cls3"].astype(str)
            long_cond = dp & (pred == "up") & (p_up.fillna(0.0) > thr)
            short_cond = dp & (pred == "down") & (p_dn.fillna(0.0) > thr)
            long_tag, short_tag = "cls3_up", "cls3_down"

        elif self.cls_mode == "dual":
            p_lwin = dataframe.get("lwin")
            p_swin = dataframe.get("swin")
            if p_lwin is None or p_swin is None:
                logger.warning(
                    "[CLS dual] колонки 'lwin'/'swin' отсутствуют — "
                    "проверь классы train-окна (#10653)"
                )
                return dataframe
            p_lwin = p_lwin.fillna(0.0)
            p_swin = p_swin.fillna(0.0)
            # Конфликт сторон: берём сторону с большей вероятностью
            long_cond = dp & (p_lwin > thr) & (p_lwin >= p_swin)
            short_cond = dp & (p_swin > thr) & (p_swin > p_lwin)
            long_tag, short_tag = "dual_lwin", "dual_swin"

        else:  # meta: вход ТОЛЬКО на PPR-барах (паттерн = первичный сигнал)
            p_mwin = dataframe.get("mwin")
            if p_mwin is None:
                logger.warning(
                    "[CLS meta] колонка 'mwin' отсутствует — проверь классы train-окна"
                )
                return dataframe
            p_mwin = p_mwin.fillna(0.0)
            gate_l = dataframe["ppr_long_gate"].astype(bool)
            gate_s = dataframe["ppr_short_gate"].astype(bool)
            long_cond = dp & gate_l & (p_mwin > thr)
            short_cond = dp & gate_s & (p_mwin > thr)
            long_tag, short_tag = "meta_ppr_long", "meta_ppr_short"

        if self.enable_long:
            dataframe.loc[long_cond, "enter_long"] = 1
            dataframe.loc[long_cond, "enter_tag"] = long_tag
        if self.enable_short:
            dataframe.loc[short_cond, "enter_short"] = 1
            dataframe.loc[short_cond, "enter_tag"] = short_tag
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        return dataframe  # выход только через custom_exit (ATR-TP + тайм-экзит)

    # ─────────────────────────────────────────────────────────────────────
    # ATR-БАРЬЕР ВХОДА/ВЫХОДА (те же множители, что в разметке таргета)
    # ─────────────────────────────────────────────────────────────────────

    def confirm_trade_entry(
        self, pair: str, order_type: str, amount: float, rate: float,
        time_in_force: str, current_time: datetime, entry_tag: Optional[str],
        side: str, **kwargs,
    ) -> bool:
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty:
            return False
        last = df.iloc[-1]
        atr = float(last["atr14_raw"]) if "atr14_raw" in df.columns else 0.0
        if atr <= 0:
            return False

        entry_price = float(rate)
        if side == "long":
            sl_price = entry_price - self.sl_atr_mult_val * atr
            tp_price = entry_price + self.tp_atr_mult_val * atr
        else:
            sl_price = entry_price + self.sl_atr_mult_val * atr
            tp_price = entry_price - self.tp_atr_mult_val * atr
        risk = abs(entry_price - sl_price)
        if risk <= 0:
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "entry_price": entry_price, "sl_price": sl_price, "tp_price": tp_price,
            "risk": risk, "side": side, "entry_time": None,
        }
        logger.info(
            "[CLSFreqAI_1h_ETH:%s] %s %s: entry=%.5f sl=%.5f tp=%.5f atr=%.5f",
            self.cls_mode, pair, side, entry_price, sl_price, tp_price, atr,
        )
        return True

    def leverage(
        self, pair: str, current_time: datetime, current_rate: float,
        proposed_leverage: float, max_leverage: float, entry_tag: Optional[str],
        side: str, **kwargs,
    ) -> float:
        """Плечо из freqai.trade_leverage (по умолчанию 1.0 = spot-like)."""
        try:
            lev = float(self.config.get("freqai", {}).get("trade_leverage", 1.0))
        except Exception:
            lev = 1.0
        return min(lev, max_leverage)

    def order_filled(
        self, pair: str, trade: "Trade", order: Any, current_time: datetime, **kwargs
    ) -> None:
        side = "long" if not trade.is_short else "short"
        for key, data in list(self.trade_data.items()):
            if isinstance(key, str) and key.startswith(f"{pair}_{side}_"):
                data["entry_time"] = trade.open_date_utc
                self.trade_data[trade.id] = data
                del self.trade_data[key]
                break

    def custom_stoploss(
        self, pair: str, trade: "Trade", current_time: datetime,
        current_rate: float, current_profit: float, after_fill: bool, **kwargs,
    ) -> Optional[float]:
        """return None => fallback stoploss из конфига (НИКОГДА return 1 — зомби)."""
        info = self.trade_data.get(trade.id)
        if info is None:
            return None
        return stoploss_from_absolute(
            info["sl_price"], current_rate=current_rate,
            is_short=trade.is_short, leverage=trade.leverage,
        )

    def custom_exit(
        self, pair: str, trade: "Trade", current_time: datetime,
        current_rate: float, current_profit: float, **kwargs,
    ) -> Optional[str]:
        duration_h = (current_time - trade.open_date_utc).total_seconds() / 3600.0
        if duration_h >= float(self.max_trade_hours_val):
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
        last = df.iloc[-1]
        if not trade.is_short and float(last["high"]) >= info["tp_price"]:
            return "tp_long"
        if trade.is_short and float(last["low"]) <= info["tp_price"]:
            return "tp_short"
        return None

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """Чистка temp_key (>24h) + восстановление trade_data после рестарта (ошибка #32)."""
        stale = [
            key for key in list(self.trade_data.keys())
            if isinstance(key, str)
            and current_time.timestamp() - float(key.rsplit("_", 1)[-1]) > 86400
        ]
        for key in stale:
            self.trade_data.pop(key, None)

        for trade in Trade.get_open_trades():
            if trade.id in self.trade_data:
                continue
            sl_price = trade.initial_stop_loss or trade.stop_loss
            if not sl_price or sl_price <= 0:
                continue
            entry_price = float(trade.open_rate)
            sl_price = float(sl_price)
            side = "short" if trade.is_short else "long"
            risk = abs(entry_price - sl_price)
            if risk <= 0:
                continue
            rr = self.tp_atr_mult_val / self.sl_atr_mult_val
            tp_price = entry_price + risk * rr if side == "long" else entry_price - risk * rr
            self.trade_data[trade.id] = {
                "entry_price": entry_price, "sl_price": sl_price, "tp_price": tp_price,
                "risk": risk, "side": side, "entry_time": trade.open_date_utc,
            }
            logger.info(
                "[CLSFreqAI_1h_ETH] trade_data ВОССТАНОВЛЕН после рестарта: %s #%s %s",
                trade.pair, trade.id, side,
            )
