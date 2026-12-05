"""
PPRFreqAI_1h_ATR_v23_dtfl — DT (двойной таргет) + перебор ≤20-фичсетов из групп Feature Lab
===========================================================================================

Множественное наследование: v23_dtfl → (DT, v22_imp) → … → v18_fi → … → v9.
  • от DT      — двойной ортогональный таргет (set_freqai_targets/populate_entry_trend);
                 DT-C = fwd_sharpe × abs_return (freqai.dt_second_target).
  • от v22_imp — инкумбент-фичи impulse-25 (lean-19 + 6 импульсных) для feature_mode=incumbent.
MRO: set_freqai_targets → DT (super() поднимается до v16 → &-fwd_sharpe);
     feature_engineering_standard → здесь (override); populate_entry_trend → DT.

Назначение: исследование «наборы по ≤20 признаков» (валидация Fable). Каждый набор =
группа целиком ИЛИ микс из разных групп Feature Lab. Источник фич — fl_<group>.py
(точные модули FL, скопированы в strategies/; pandas_ta есть в контейнере VPS-2).

Конфиг (freqai):
  "feature_mode": "fl_groups" | "incumbent"
       fl_groups  — фичсет = ТОЛЬКО запрошенные группы (база подавлена, без corr-экспансии);
       incumbent  — фичсет = impulse-25 (через v22_imp), для якоря A0.
  "fl_groups": ["volatility","time",...]   — какие группы считать (ключ = mod.GROUP).
  "feature_keep": ["volatility__atr_7", ...]  — трим до ≤20 (имена = {GROUP}__{col},
       т.е. строки из selected_features.yaml FL). Пусто → все фичи запрошенных групп.
  "dt_second_target": "abs_return"  (DT-C, фикс для перебора).

Все FL-модули lookahead-safe (rolling backward; multi_timeframe — resample own df + shift1,
правило #20/#21). Имена эмитятся как "%-{GROUP}__{col}" (совпадает с FL-трассировкой).
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
from pandas import DataFrame

logger = logging.getLogger(__name__)

from PPRFreqAI_1h_ATR_DT import PPRFreqAI_1h_ATR_DT
from PPRFreqAI_1h_ATR_v22_imp import PPRFreqAI_1h_ATR_v22_imp

# Точные модули Feature Lab (скопированы в strategies/). Каждый: GROUP + build(df)->DataFrame.
import fl_volatility, fl_volume, fl_trend, fl_swing_position, fl_regime, fl_impulse
import fl_levels, fl_time_features, fl_sequence_patterns, fl_prediction_proxy
import fl_momentum, fl_ichimoku, fl_returns, fl_strategy_metrics, fl_multi_timeframe
import fl_divergence, fl_smart_money
import fl_macd_extended, fl_microstructure, fl_speed
import fl_orderflow, fl_orderflow_intrabar  # Пакет B: ордерфлоу aggTrades (перп+спот) + 4×15м intrabar
import fl_positioning  # Ветка FeatureSources Ф2: позиционирование деривативов (OI/LSR/taker/basis/funding)
import fl_cross_market  # Ветка FeatureSources Ф3: кросс-рыночные индексы (BTC-контекст/breadth/rel-strength)
import fl_tsmom_slow  # Ветка FeatureSources Ф4a: медленный time-series momentum (1-8 недель, чистый OHLCV)
import fl_event_calendar  # Ветка FeatureSources Ф4b: календарь событий (opex/macro/weekend, встроенный)

# Реестр групп: ключ = mod.GROUP (напр. time_features.py → "time"), значение = build().
_FL_MODULES = [
    fl_volatility, fl_volume, fl_trend, fl_swing_position, fl_regime, fl_impulse,
    fl_levels, fl_time_features, fl_sequence_patterns, fl_prediction_proxy,
    fl_momentum, fl_ichimoku, fl_returns, fl_strategy_metrics, fl_multi_timeframe,
    fl_divergence, fl_smart_money, fl_macd_extended, fl_microstructure, fl_speed,
    fl_orderflow, fl_orderflow_intrabar, fl_positioning, fl_cross_market,
    fl_tsmom_slow, fl_event_calendar,
]
_REGISTRY: Dict[str, Callable[[DataFrame], DataFrame]] = {m.GROUP: m.build for m in _FL_MODULES}
_SRC_COLS = ("date", "open", "high", "low", "close", "volume")
# Группы, которым нужны подмешанные ордерфлоу-колонки (of_*/квартили) ДО build().
_ORDERFLOW_GROUPS = {"orderflow", "orderflow_intrabar"}
# Группы, которым нужно подмешать сырьё позиционирования (pos_*) ДО build().
_POSITIONING_GROUPS = {"positioning"}
# Группы, которым нужно подмешать кросс-рыночные индексы (xm_*) ДО build().
_CROSS_MARKET_GROUPS = {"cross_market"}
# feather-колонка → имя в src (перп; спот — суффикс _spot). Паритет с OrderflowMixin.
_OF_MAP = {"taker_buy_vol": "of_taker_buy", "taker_sell_vol": "of_taker_sell",
           "delta": "of_delta", "total_vol": "of_total_vol",
           "n_trades": "of_ntrades", "vwap": "of_vwap"}


class PPRFreqAI_1h_ATR_v23_dtfl(PPRFreqAI_1h_ATR_DT, PPRFreqAI_1h_ATR_v22_imp):
    """DT-C + конфигурируемый ≤20-фичсет из групп Feature Lab (или инкумбент impulse-25)."""

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        _fr = self.config.get("freqai", {})
        self.feature_mode: str = str(_fr.get("feature_mode", "fl_groups")).lower()
        self.fl_groups: list = list(_fr.get("fl_groups", []))
        unknown = [g for g in self.fl_groups if g not in _REGISTRY]
        if unknown:
            raise ValueError(f"freqai.fl_groups: неизвестные группы {unknown}; "
                             f"доступно: {sorted(_REGISTRY)}")

    # ── expand_basic в режиме fl_groups: по умолчанию подавлен, при allow_corr_expansion=True
    #    вызываем super() ТОЛЬКО для corr-пар (не из whitelist).
    #    Механизм: include_timeframes=["1h"] запускает expand-петлю; для main-pair пар
    #    super() не вызываем (иначе %-atr_pct_14 без суффикса попадёт в модель);
    #    для corr-пар super() генерирует atr_pct_14/ema50_slope, FreqAI добавляет
    #    суффикс _gen_PAIR_TF → выживают через feature_keep в feature_engineering_standard. ──
    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        if self.feature_mode == "fl_groups":
            if self.config.get("freqai", {}).get("allow_corr_expansion", False):
                pair = metadata.get("pair", "")
                whitelist = self.config.get("exchange", {}).get("pair_whitelist", [])
                if pair not in whitelist:
                    return super().feature_engineering_expand_basic(dataframe, metadata, **kwargs)
            return dataframe  # main-pair или без corr_expansion → подавляем
        return super().feature_engineering_expand_basic(dataframe, metadata, **kwargs)

    # ── эмит FL-групп (общий для fl_groups и hybrid) ──
    _FL_MIN_HIST = 300  # минимум баров для rolling/ta в FL-модулях

    def _of_dir(self) -> str:
        """Каталог ордерфлоу: {datadir}/orderflow (datadir уже с биржей). Паритет OrderflowMixin."""
        import os
        dd = self.config.get("datadir")
        if dd:
            base = str(dd)
        else:
            ud = str(self.config.get("user_data_dir", "/freqtrade/user_data"))
            ex = self.config.get("exchange", {}).get("name", "binance").lower()
            base = os.path.join(ud, "data", ex)
        return os.path.join(base, "orderflow")

    def _enrich_orderflow(self, src: DataFrame, metadata: dict) -> None:
        """Подмешивает в src ордерфлоу-колонки (of_*/of_*_spot + квартили d/v/n) по дате.
        Нужно ДО build() групп orderflow/orderflow_intrabar. Нет файла → тихо пропускаем
        (build вернёт пустой df, группа исчезнет — как fl_* без данных)."""
        import os
        if not metadata:
            return
        sym = metadata.get("pair", "").split(":")[0].replace("/", "")  # ETH/USDT:USDT→ETHUSDT
        if not sym:
            return
        d = self._of_dir()

        def _load(fname: str) -> "DataFrame | None":
            p = os.path.join(d, fname)
            if not os.path.exists(p):
                return None
            df = pd.read_feather(p)
            df["date"] = pd.to_datetime(df["date"], utc=True)
            return df.set_index("date").sort_index()

        # aggTrades перп/спот → of_* / of_*_spot
        perp = _load(f"{sym}-um-orderflow_aggtrades-1h.feather")
        if perp is not None:
            for col, dst in _OF_MAP.items():
                if col in perp.columns:
                    src[dst] = perp[col].reindex(src.index)
        spot = _load(f"{sym}-spot-orderflow_aggtrades-1h.feather")
        if spot is not None:
            for col, dst in _OF_MAP.items():
                if col in spot.columns:
                    src[f"{dst}_spot"] = spot[col].reindex(src.index)
        # intrabar 4×15м квартили d_q*/v_q*/n_q*
        intr = _load(f"{sym}-um-intrabar15m-1h.feather")
        if intr is not None:
            for q in intr.columns:
                src[q] = intr[q].reindex(src.index)

    def _enrich_positioning(self, src: DataFrame, metadata: dict) -> None:
        """Подмешивает сырьё позиционирования (pos_*) в src ПЕРЕД build() группы positioning.
        Источники: {datadir}/external/<kind>/<SYM>-<kind>.feather (metrics/premium) +
        per-pair funding (settlement в `open`, union-ffill past-only). Availability-aligned
        на верх часа — лаг shift(1)+ffill≤2h применяет сама fl_positioning.build() (идентичность
        lab↔prod, #30). Нет metrics-файла → тихо пропускаем (группа вернёт пусто)."""
        import os
        if not metadata:
            return
        sym = metadata.get("pair", "").split(":")[0].replace("/", "")  # ETH/USDT:USDT→ETHUSDT
        if not sym:
            return
        ext = os.path.join(self._data_dir(self.config), "external")

        def _load(kind: str) -> "DataFrame | None":
            p = os.path.join(ext, kind, f"{sym}-{kind}.feather")
            if not os.path.exists(p):
                return None
            d = pd.read_feather(p)
            d["date"] = pd.to_datetime(d["date"], utc=True)
            return d.set_index("date").sort_index()

        m = _load("metrics")
        if m is None:
            return
        src["pos_oi"] = m["sum_open_interest"].reindex(src.index)
        src["pos_oi_value"] = m["sum_open_interest_value"].reindex(src.index)
        src["pos_lsr_top_cnt"] = m["count_toptrader_long_short_ratio"].reindex(src.index)
        src["pos_lsr_top"] = m["sum_toptrader_long_short_ratio"].reindex(src.index)
        src["pos_lsr_glob"] = m["count_long_short_ratio"].reindex(src.index)
        src["pos_taker"] = m["sum_taker_long_short_vol_ratio"].reindex(src.index)
        prem = _load("premium")
        if prem is not None:
            src["pos_basis_raw"] = prem["premium"].reindex(src.index)
        # funding: per-pair feather (settlement в `open`) → union-ffill на src.index (past-only)
        fr = self._read_pair_feather(metadata["pair"], "funding_rate")
        if not fr.empty:
            fr = fr.copy()
            fr["date"] = pd.to_datetime(fr["date"], utc=True)
            funding = fr.set_index("date").sort_index()["open"]
            union_idx = funding.index.union(src.index)
            src["pos_funding"] = funding.reindex(union_idx).ffill().reindex(src.index)

    def _enrich_cross_market(self, src: DataFrame, metadata: dict) -> None:
        """Подмешивает кросс-рыночные индексы (xm_*) в src ПЕРЕД build() группы cross_market.
        Источник: {datadir}/external/market_indices.feather (build_market_indices.py). Индексные
        xm_* общие; per-pair ранг xm_rank168__<SYM> → xm_rs_rank_168. BTC-пара: btc_ret=0.
        OHLCV-индексы БЕЗ доп. лага (тот же закрытый бар, что остальные группы). Нет файла → пропуск."""
        import os
        if not metadata:
            return
        sym = metadata.get("pair", "").split(":")[0].replace("/", "")  # ETH/USDT:USDT→ETHUSDT
        if not sym:
            return
        p = os.path.join(self._data_dir(self.config), "external", "market_indices.feather")
        if not os.path.exists(p):
            return
        mi = pd.read_feather(p)
        mi["date"] = pd.to_datetime(mi["date"], utc=True)
        mi = mi.set_index("date").sort_index()
        for c in [c for c in mi.columns if c.startswith("xm_") and "__" not in c]:
            src[c] = mi[c].reindex(src.index)
        if sym == "BTCUSDT":
            for c in ("xm_btc_ret_1", "xm_btc_ret_4", "xm_btc_ret_24"):
                src[c] = 0.0
        rc = f"xm_rank168__{sym}"
        if rc in mi.columns:
            src["xm_rs_rank_168"] = mi[rc].reindex(src.index)

    def _add_fl_groups(self, dataframe: DataFrame, metadata: dict = None) -> None:
        """Считает запрошенные FL-группы, эмитит %-{GROUP}__{col}. FL-модули ожидают
        DatetimeIndex (time: df.index.hour) И/ИЛИ колонку date (levels/multi_timeframe) —
        отдаём оба; эмит через .values (позиционно к RangeIndex df).

        При reuse моделей FreqAI зовёт feature_engineering на dataframe.tail(1) (нужны
        только имена колонок для схемы) — FL-модули с rolling/ta.atr на 1 строке падают.
        Защита: короткий df паддим синтетической историей назад до _FL_MIN_HIST, считаем
        FL, эмитим только последние orig_len строк (значения при reuse не используются —
        предсказания берутся из сохранённых; нужны лишь имена/схема)."""
        src = dataframe[[c for c in _SRC_COLS if c in dataframe.columns]].copy()
        if "date" in src.columns:
            src.index = pd.DatetimeIndex(src["date"])
        orig_len = len(src)
        if orig_len < self._FL_MIN_HIST:
            n_pad = self._FL_MIN_HIST - orig_len
            pad_idx = pd.date_range(end=src.index[0], periods=n_pad + 1, freq="1h")[:-1]
            pad = pd.DataFrame({c: src.iloc[0][c] for c in src.columns}, index=pad_idx)
            src = pd.concat([pad, src])
        # Пакет B: если запрошены orderflow-группы — подмешать of_*/квартили ДО build().
        if any(g in _ORDERFLOW_GROUPS for g in self.fl_groups):
            self._enrich_orderflow(src, metadata)
        # FeatureSources Ф2: если запрошена positioning — подмешать pos_* (OI/LSR/basis/funding).
        if any(g in _POSITIONING_GROUPS for g in self.fl_groups):
            self._enrich_positioning(src, metadata)
        # FeatureSources Ф3: если запрошена cross_market — подмешать xm_* (индексы корзины).
        if any(g in _CROSS_MARKET_GROUPS for g in self.fl_groups):
            self._enrich_cross_market(src, metadata)
        for g in self.fl_groups:
            feats = _REGISTRY[g](src.copy())
            for col in feats.columns:
                s = feats[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                dataframe[f"%-{g}__{col}"] = s.iloc[-orig_len:].astype("float32").values

    # ── фичсет ──
    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: dict, **kwargs
    ) -> DataFrame:
        # incumbent → фичи impulse-25 (v22_imp.super() цепочка)
        if self.feature_mode == "incumbent":
            return super().feature_engineering_standard(dataframe, metadata, **kwargs)

        # hybrid → инкумбент (трим по freqai.feature_keep ВНУТРИ super) + ДОБАВЛЕННЫЕ FL-группы.
        # FL-фичи добавляются ПОСЛЕ дропа v18_fi → переживают; трим добавки отдельным fl_keep
        # (по наличию "__" в имени отличаем FL от инкумбент-фич sm_*/mom_atr_3). Аддитивный
        # тест Phase 2: даёт ли T2-добавка прирост t1 без потери t0; gap покажет оверфит.
        if self.feature_mode == "hybrid":
            dataframe = super().feature_engineering_standard(dataframe, metadata, **kwargs)
            if dataframe.empty:
                return dataframe
            self._add_fl_groups(dataframe, metadata)
            flkeep = set(self.config.get("freqai", {}).get("fl_keep", []))
            if flkeep:
                drop = [c for c in dataframe.columns
                        if c.startswith("%-") and "__" in c[2:] and c[2:] not in flkeep]
                if drop:
                    dataframe.drop(columns=drop, inplace=True)
            return dataframe

        # fl_groups → базовые фичи подавлены, фичсет = ТОЛЬКО запрошенные FL-группы
        if dataframe.empty:
            return dataframe
        self._add_fl_groups(dataframe, metadata)
        _fr_cfg = self.config.get("freqai", {})
        _use_fr = _fr_cfg.get("use_funding_rate", False)
        _use_corr = _fr_cfg.get("allow_corr_expansion", False)
        # ── шаг 2: funding rate (per-pair, 24h rolling mean) ──
        if _use_fr:
            self._add_funding_rate(dataframe, metadata)
        # Стабильная схема для reuse: некоторые FL-модули на коротком/паддинг-df отдают
        # МЕНЬШЕ колонок (условный return при NaN-индикаторах) → schema mismatch с обученной
        # моделью. Догенерируем недостающие keep-фичи нулями (имена FL = {group}__{col}).
        _keep_fl = [k for k in _fr_cfg.get("feature_keep", []) if "__" in k]
        for _name in _keep_fl:
            _col = f"%-{_name}"
            if _col not in dataframe.columns:
                dataframe[_col] = np.float32(0.0)
        # ── шаг 1 (corr): НЕ добавляем вручную. FreqAI родной механизм уже генерит
        #    corr-фичи через expand_basic для corr-пар (5 base-признаков × 3 пары),
        #    feature_keep с CORR_FEATURES их сохраняет. Ручное добавление дублировало
        #    колонки → ValueError reindex duplicate labels. См. _add_corr_features (legacy). ──
        keep = set(_fr_cfg.get("feature_keep", []))
        if keep:
            drop = [c for c in dataframe.columns if c.startswith("%-") and c[2:] not in keep]
            if drop:
                dataframe.drop(columns=drop, inplace=True)
        return dataframe

    # ── Запрет входа на той же свече, где был выход (анти-always-on / анти-intrabar) ──
    def confirm_trade_entry(
        self, pair: str, order_type: str, amount: float, rate: float,
        time_in_force: str, current_time, entry_tag=None, side: str = "long", **kwargs
    ) -> bool:
        """Если последняя закрытая сделка по паре закрылась в ТОЙ ЖЕ 1h-свече, что и
        текущий вход — НЕ входим (даже при наличии предсказания). Форсирует разрыв между
        сделками, убирает «всегда в рынке» и часть intrabar-оптимизма. Включается флагом
        freqai.block_same_candle_reentry (по умолчанию True)."""
        if self.config.get("freqai", {}).get("block_same_candle_reentry", True):
            try:
                from freqtrade.persistence import Trade
                closed = Trade.get_trades_proxy(pair=pair, is_open=False)
                if closed:
                    lc = max((t.close_date_utc for t in closed
                              if t.close_date_utc is not None), default=None)
                    if lc is not None:
                        # одна и та же 1h-свеча = совпадает часовой бакет
                        if int(current_time.timestamp() // 3600) == int(lc.timestamp() // 3600):
                            return False
            except Exception:
                pass
        return super().confirm_trade_entry(
            pair, order_type, amount, rate, time_in_force,
            current_time, entry_tag, side, **kwargs
        )

    @staticmethod
    def _data_dir(config: dict) -> str:
        """Базовая директория данных С биржей внутри (.../data/<exchange>).
        FreqTrade устанавливает config['datadir'] = .../user_data/data/<exchange> —
        биржа уже включена, поэтому НЕ добавляем её повторно."""
        import os
        dd = config.get("datadir")
        if dd:
            return str(dd)  # уже .../data/<exchange>
        ud = str(config.get("user_data_dir", "/freqtrade/user_data"))
        exchange = config.get("exchange", {}).get("name", "binance").lower()
        return os.path.join(ud, "data", exchange)

    def _read_pair_feather(self, pair: str, suffix: str = "futures") -> pd.DataFrame:
        """Читает feather-файл для пары напрямую. suffix: 'futures' | 'funding_rate'.
        Путь: {datadir}/futures/<PAIR>-1h-<suffix>.feather (datadir уже с биржей)."""
        import os
        pair_tag = pair.replace("/", "_").replace(":", "_")
        fpath = os.path.join(
            self._data_dir(self.config), "futures",
            f"{pair_tag}-1h-{suffix}.feather"
        )
        if not os.path.exists(fpath):
            return pd.DataFrame()
        return pd.read_feather(fpath)

    def _add_funding_rate(self, dataframe: DataFrame, metadata: dict) -> None:
        """Добавляет %-strategy_metrics__funding_mean_24 из per-pair funding rate feather.

        Эталон загрузки — analytics/target_lab/targets/funding_rate_forecast.py:
        funding обновляется каждые 8h (00/08/16 UTC), хранится в колонке `open`.
        Приведение к 1h-сетке через UNION индексов (8h funding ∪ 1h df) + ffill —
        переносит «последнее известное» settlement-значение на каждый бар БЕЗ
        lookahead (ffill = past-only). Фича = rolling(24) среднее funding на 1h-сетке."""
        fr_df = self._read_pair_feather(metadata["pair"], "funding_rate")
        if fr_df.empty:
            logger.warning("v23_dtfl: funding_rate feather empty for %s — data_dir=%s",
                           metadata.get("pair"), self._data_dir(self.config))
            return
        fr_df = fr_df.copy()
        fr_df["date"] = pd.to_datetime(fr_df["date"], utc=True)
        funding = fr_df.set_index("date").sort_index()["open"]
        # 1h-сетка из dataframe["date"]; union-ffill переносит settlement past-only
        df_index = pd.DatetimeIndex(pd.to_datetime(dataframe["date"], utc=True))
        union_idx = funding.index.union(df_index)
        funding_1h = funding.reindex(union_idx).sort_index().ffill().reindex(df_index)
        # rolling(24) на 1h-сетке = среднее funding за последние 24h (past-only)
        fr_mean24 = funding_1h.rolling(24, min_periods=1).mean().fillna(0.0)
        dataframe["%-strategy_metrics__funding_mean_24"] = (
            fr_mean24.astype("float32").values
        )

    def _add_corr_features(self, dataframe: DataFrame, metadata: dict) -> None:
        """Вычисляет atr_pct_14 + ema50_slope для corr-пар через прямое чтение feather.
        Имена фич совпадают с FreqAI corr-суффиксом: _gen_{PAIR_NO_COLON}_1h."""
        import talib.abstract as _ta
        corr_pairs = (
            self.config.get("freqai", {})
            .get("feature_parameters", {})
            .get("include_corr_pairlist", [])
        )
        eps = 1e-10
        for pair in corr_pairs:
            cdf = self._read_pair_feather(pair, "futures")
            if cdf.empty:
                continue
            pair_tag = pair.replace(":", "")  # BTC/USDT:USDT → BTC/USDTUSDT
            c = cdf["close"]
            atr = _ta.ATR(cdf, timeperiod=14)
            atr_pct = (atr / (c + eps)).clip(0.0, 0.1)
            ema50 = _ta.EMA(cdf, timeperiod=50)
            ema50_slope = ((ema50 - ema50.shift(20)) / (ema50 + eps)).clip(-0.05, 0.05)
            merged_atr = dataframe[["date"]].merge(
                cdf[["date"]].assign(v=atr_pct.values), on="date", how="left"
            )
            merged_ema = dataframe[["date"]].merge(
                cdf[["date"]].assign(v=ema50_slope.values), on="date", how="left"
            )
            dataframe[f"%-atr_pct_14_gen_{pair_tag}_1h"] = (
                merged_atr["v"].fillna(0.0).astype("float32").values
            )
            dataframe[f"%-ema50_slope_gen_{pair_tag}_1h"] = (
                merged_ema["v"].fillna(0.0).astype("float32").values
            )
