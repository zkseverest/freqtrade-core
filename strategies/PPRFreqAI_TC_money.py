"""
PPRFreqAI_TC_money — база для money-стратегий TC (traj_slope) с ФИКСИРОВАННЫМ набором фич.
====================================================================================

Назначение: денежный тест отобранных наборов (свип порога входа на обученной модели).
В отличие от исследовательской v23_dtfl (feature_mode + конфиг-driven feature_keep),
здесь набор фич ЗАШИТ в подклассе (`_KEEP`) — это даёт ДЕТЕРМИНИРОВАННУЮ схему фич:
FreqAI при reuse проверяет фичи на dataframe.tail(1); итерация по `_KEEP` (а не по
выхлопу FL-модуля) гарантирует один и тот же набор колонок на любой длине df.

Фичи считаются в feature_engineering_EXPAND_BASIC (не standard) — по правилу агента 03.
Каждая фича из `_KEEP` (формат "{group}__{col}") берётся из FL-модуля fl_<group>.build();
если модуль на коротком df не отдал колонку (pandas_ta → None при нехватке истории) —
эмитим 0.0 (значения при reuse не используются, нужна только стабильная схема).

Вход/выход/таргет (traj_slope T1 + опц. regime_persistence T2-гейт) наследуются от DT.
Подкласс задаёт ТОЛЬКО `_KEEP`. dt_second_target/primary_target — из конфига.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from pandas import DataFrame

logger = logging.getLogger(__name__)

from PPRFreqAI_1h_ATR_DT import PPRFreqAI_1h_ATR_DT

# FL-модули (точные, скопированы в strategies/). Каждый: GROUP + build(df)->DataFrame.
# ВСЕ 21 группа в реестре — для конфиг-управляемых вариантов feature_keep (wide/pool из любых групп).
import fl_impulse, fl_strategy_metrics, fl_swing_position, fl_trend, fl_volume
import fl_time_features, fl_multi_timeframe, fl_ichimoku, fl_levels
import fl_macd_extended, fl_momentum, fl_prediction_proxy, fl_smart_money
import fl_regime, fl_returns, fl_sequence_patterns  # TC fwd_sharpe Фаза 1 (D1/D2 feature_keep)
import fl_divergence, fl_microstructure, fl_speed, fl_volatility  # для wide/pool вариантов
import fl_f0  # точная копия инкумбент-набора F0 с обработкой (норм/clip/fillna) — Ошибка #30

_FL_MODULES = [
    fl_impulse, fl_strategy_metrics, fl_swing_position, fl_trend, fl_volume,
    fl_time_features, fl_multi_timeframe, fl_ichimoku, fl_levels,
    fl_macd_extended, fl_momentum, fl_prediction_proxy, fl_smart_money,
    fl_regime, fl_returns, fl_sequence_patterns,
    fl_divergence, fl_microstructure, fl_speed, fl_volatility, fl_f0,
]
_REGISTRY: Dict[str, Any] = {m.GROUP: m.build for m in _FL_MODULES}
_SRC_COLS = ("date", "open", "high", "low", "close", "volume")
_FUNDING_GROUP = "funding"  # спец-группа (не fl-модуль): futures funding_rate/mark по pair
_FEPS = 1e-9


class PPRFreqAI_TC_money(PPRFreqAI_1h_ATR_DT):
    """База money-стратегий: фичсет ЗАШИТ в `_KEEP` подкласса, эмит в expand_basic."""

    # Переопределяется в подклассе: список "{group}__{col}".
    _KEEP: List[str] = []

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        # Конфиг-управляемый набор: freqai.feature_keep_list переопределяет _KEEP подкласса
        # (для матрицы вариантов через ОДИН класс TC_FSX; схема детерминирована — список фикс. на identifier).
        _cfg_keep = ((config or {}).get("freqai", {}) or {}).get("feature_keep_list")
        if _cfg_keep:
            self._KEEP = list(_cfg_keep)
        # ⚠️ НЕ падать при пустом _KEEP в __init__ — иначе FreqUI/webserver не загрузит стратегию
        # (инстанцирует БЕЗ feature_keep_list для показа backtest-результата). Жёсткая проверка —
        # лениво, в feature_engineering_expand_basic (вызывается только при реальном train/backtest).
        if not self._KEEP:
            logger.warning("%s._KEEP пуст (нет freqai.feature_keep_list) — ОК для загрузки/просмотра, "
                           "но train/backtest упадёт без набора фич.", type(self).__name__)
            self._groups = []
            return
        # "funding" — спец-группа (futures funding/mark): грузится по pair через наследованный
        # загрузчик v18 (_load_fut_aux/_merge_backward), не из OHLCV-src → вне _REGISTRY (см. _build_funding).
        unknown = {k.split("__", 1)[0] for k in self._KEEP} - (set(_REGISTRY) | {_FUNDING_GROUP})
        if unknown:
            raise ValueError(f"_KEEP: неизвестные FL-группы {unknown}; доступно: {sorted(set(_REGISTRY) | {_FUNDING_GROUP})}")
        # Группы, которые реально нужны (по составу _KEEP).
        self._groups: List[str] = sorted({k.split("__", 1)[0] for k in self._KEEP})

    # ── спец-группа funding: futures funding_rate/mark по pair (реюз загрузчика v18) ──
    def _build_funding(self, dataframe: DataFrame, pair: str) -> DataFrame:
        """Фичи группы 'funding' из funding_rate (+ mark basis). Все нормированы/clip/fillna
        (Ошибка #30). Источник: `_load_fut_aux`/`_merge_backward` (наследовано от v18).
        funding_rate.feather: значение ставки в колонке 'open'. Ставка мала → переводим в б.п. (×1e4)."""
        out = DataFrame(index=dataframe.index)
        fund = self._load_fut_aux(pair, "funding_rate")
        fr_raw = self._merge_backward(dataframe, fund, "open", "_tmp_fr", 0.0)
        fr = pd.Series(np.asarray(fr_raw, dtype="float64"), index=dataframe.index)
        ma72 = fr.rolling(72).mean()
        bps = fr * 1e4
        out["rate_bps"] = bps.clip(-50, 50).fillna(0.0)
        out["mean_24_bps"] = (fr.rolling(24).mean() * 1e4).clip(-50, 50).fillna(0.0)
        out["mean_72_bps"] = (ma72 * 1e4).clip(-50, 50).fillna(0.0)
        out["z_72"] = ((fr - ma72) / (fr.rolling(72).std() + _FEPS)).clip(-5, 5).fillna(0.0)
        out["cum_24_bps"] = (fr.rolling(24).sum() * 1e4).clip(-200, 200).fillna(0.0)
        out["roc_8_bps"] = ((fr - fr.shift(8)) * 1e4).clip(-50, 50).fillna(0.0)
        out["dev_ma72_bps"] = ((fr - ma72) * 1e4).clip(-50, 50).fillna(0.0)
        out["sign"] = np.sign(fr).fillna(0.0)
        # знаковый streak: длина серии одного знака (норм. на 48ч) × знак
        s = np.sign(fr).replace(0, np.nan).ffill().fillna(0.0)
        grp = (s != s.shift(1)).cumsum()
        streak = s.groupby(grp).cumcount() + 1.0
        out["sign_streak"] = ((streak.clip(upper=48) / 48.0) * s).fillna(0.0)
        out["extreme_200"] = fr.abs().rolling(200).rank(pct=True).fillna(0.5)
        # basis (фьючерсная премия) из mark-цены
        mark = self._load_fut_aux(pair, "mark")
        mk = self._merge_backward(dataframe, mark, "close", "_tmp_mk", float("nan"))
        c = np.asarray(dataframe["close"], dtype="float64")
        mkv = np.asarray(mk, dtype="float64")
        out["basis"] = pd.Series((c - mkv) / (mkv + _FEPS), index=dataframe.index).clip(-0.05, 0.05).fillna(0.0)
        for t in ("_tmp_fr", "_tmp_mk"):
            if t in dataframe.columns:
                dataframe.drop(columns=[t], inplace=True)
        return out

    # ── фичи: фикс-набор _KEEP, эмит в expand_basic (стабильная схема для reuse) ──
    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        if dataframe.empty:
            return dataframe
        if not self._KEEP:  # ленивая жёсткая проверка (реальный train/backtest без набора фич)
            raise ValueError(f"{type(self).__name__}._KEEP пуст — задайте freqai.feature_keep_list в конфиге")
        src = dataframe[[c for c in _SRC_COLS if c in dataframe.columns]].copy()
        if "date" in src.columns:
            src.index = pd.DatetimeIndex(src["date"])
        # Считаем нужные FL-группы один раз; короткий df → None (заполним 0.0 ниже).
        by_group: Dict[str, Any] = {}
        for g in self._groups:
            try:
                if g == _FUNDING_GROUP:
                    by_group[g] = self._build_funding(dataframe, metadata.get("pair", ""))
                else:
                    by_group[g] = _REGISTRY[g](src.copy())
            except Exception:
                by_group[g] = None
        # Итерация по _KEEP (а НЕ по выхлопу модуля) → детерминированная схема.
        for name in self._KEEP:
            g, col = name.split("__", 1)
            feats = by_group.get(g)
            if feats is not None and col in feats.columns:
                s = feats[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                dataframe[f"%-{name}"] = s.astype("float32").values
            else:
                dataframe[f"%-{name}"] = np.float32(0.0)
        # Cross-market (если _CORR_PAIRS задан в подклассе): прямое чтение feather BTC/ETH/SOL,
        # эмит 6 фич atr_pct_14/ema50_slope per-пара. БЕЗ FreqAI corr-механизма (include_corr_
        # pairlist=[]) — тот дублирует ВСЕ expand_basic фичи ×N_corr. Прямое чтение даёт ровно 6.
        if getattr(self, "_CORR_PAIRS", None):
            self._add_cross_market(dataframe)
        return dataframe

    def _add_cross_market(self, dataframe: DataFrame) -> None:
        """Эмит 6 cross-market фич (atr_pct_14, ema50_slope для каждой из _CORR_PAIRS) —
        прямое чтение <PAIR>-1h-futures.feather, выравнивание по датам main-пары (ffill)."""
        import os
        import talib.abstract as _ta
        eps = 1e-9
        datadir = self.config.get("datadir")
        if not datadir:
            ud = str(self.config.get("user_data_dir", "/freqtrade/user_data"))
            exch = self.config.get("exchange", {}).get("name", "binance").lower()
            datadir = os.path.join(ud, "data", exch)
        main_dates = pd.DatetimeIndex(pd.to_datetime(dataframe["date"], utc=True))
        for pair in self._CORR_PAIRS:
            tag = pair.split("/")[0].lower()  # BTC/USDT:USDT -> btc
            ptag = pair.replace("/", "_").replace(":", "_")
            fpath = os.path.join(datadir, "futures", f"{ptag}-1h-futures.feather")
            atr_col, ema_col = f"%-cm_atr_{tag}", f"%-cm_ema_{tag}"
            if not os.path.exists(fpath):
                dataframe[atr_col] = np.float32(0.0)
                dataframe[ema_col] = np.float32(0.0)
                continue
            cdf = pd.read_feather(fpath)
            cdf["date"] = pd.to_datetime(cdf["date"], utc=True)
            c = cdf["close"]
            atr_pct = (_ta.ATR(cdf, timeperiod=14) / (c + eps)).clip(0.0, 0.1)
            ema50 = _ta.EMA(cdf, timeperiod=50)
            ema_slope = ((ema50 - ema50.shift(20)) / (ema50 + eps)).clip(-0.05, 0.05)
            idx = cdf["date"]
            atr_s = pd.Series(atr_pct.values, index=idx).reindex(main_dates).ffill().fillna(0.0)
            ema_s = pd.Series(ema_slope.values, index=idx).reindex(main_dates).ffill().fillna(0.0)
            dataframe[atr_col] = atr_s.astype("float32").values
            dataframe[ema_col] = ema_s.astype("float32").values

    # ── standard: фичи уже эмитированы в expand_basic; ничего не добавляем ──
    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        return dataframe
