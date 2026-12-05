"""
OrderflowMixin — подключение группы orderflow к ЛЮБОЙ стратегии-наследнику
PPRFreqAI_1h_ATR_DT (обе ветви: v23_dtfl fl_groups И TC F0nf/FSX feature_keep_list).

Механика: грузит per-pair ордерфлоу-feather (taker buy/sell из aggTrades),
подмешивает of_* в OHLCV-src, считает fl_orderflow.build (норм+clip+fillna),
эмитит %-orderflow__{col} ТОЛЬКО для выбранного семейства (freqai.orderflow_family).

Подкласс вызывает self._emit_orderflow(dataframe, metadata) ПОСЛЕ
super().feature_engineering_standard(...) — так orderflow-фичи добавляются уже
после keep-фильтра базовой стратегии и гарантированно переживают (FreqAI берёт
все %- колонки как фичи). Паддинг короткого df при reuse — как в v23_dtfl.

Конфиг (freqai):
  "orderflow_family": "A|B|C|X|ALL"   — какой батч признаков добавить (дефолт ALL)
  "orderflow_market": "um"            — рынок перпа (дефолт um)
Данные: {datadir}/orderflow/<SYMBOL>-<market|spot>-orderflow_aggtrades-1h.feather
Если перп-feather нет → группа тихо отсутствует (как fl_* без данных).
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd
from pandas import DataFrame

import fl_orderflow

logger = logging.getLogger(__name__)

_OF_SRC = ("date", "open", "high", "low", "close", "volume")
# feather-колонка → имя в src (с префиксом of_)
_OF_MAP = {
    "taker_buy_vol": "of_taker_buy", "taker_sell_vol": "of_taker_sell",
    "delta": "of_delta", "total_vol": "of_total_vol",
    "n_trades": "of_ntrades", "vwap": "of_vwap",
}


class OrderflowMixin:
    """Добавляет группу orderflow поверх любой DT-наследной стратегии."""

    _OF_MIN_HIST = 300  # минимум баров для rolling в fl_orderflow

    def _of_dir(self) -> str:
        """Каталог ордерфлоу: {datadir}/orderflow (datadir уже с биржей)."""
        dd = self.config.get("datadir")
        if dd:
            base = str(dd)
        else:
            ud = str(self.config.get("user_data_dir", "/freqtrade/user_data"))
            ex = self.config.get("exchange", {}).get("name", "binance").lower()
            base = os.path.join(ud, "data", ex)
        return os.path.join(base, "orderflow")

    def _load_of_feather(self, symbol: str, market: str) -> pd.DataFrame | None:
        """Грузит ордерфлоу-feather, индекс = date (UTC). None если файла нет."""
        path = os.path.join(self._of_dir(),
                            f"{symbol}-{market}-orderflow_aggtrades-1h.feather")
        if not os.path.exists(path):
            return None
        df = pd.read_feather(path)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        return df.set_index("date").sort_index()

    def _emit_orderflow(self, dataframe: DataFrame, metadata: dict) -> None:
        """Считает и эмитит %-orderflow__{col} для выбранного семейства."""
        fr = self.config.get("freqai", {})
        family = str(fr.get("orderflow_family", "ALL")).upper()
        market = fr.get("orderflow_market", "um")
        symbol = metadata["pair"].split(":")[0].replace("/", "")  # ETH/USDT:USDT→ETHUSDT

        perp = self._load_of_feather(symbol, market)
        if perp is None:
            logger.warning("orderflow: feather %s-%s не найден в %s — группа пропущена",
                           symbol, market, self._of_dir())
            return
        spot = self._load_of_feather(symbol, "spot")

        src = dataframe[[c for c in _OF_SRC if c in dataframe.columns]].copy()
        src.index = pd.DatetimeIndex(src["date"])
        orig_len = len(src)
        # reuse-защита: короткий df паддим синтетической историей назад
        if orig_len < self._OF_MIN_HIST:
            n_pad = self._OF_MIN_HIST - orig_len
            pad_idx = pd.date_range(end=src.index[0], periods=n_pad + 1, freq="1h")[:-1]
            pad = pd.DataFrame({c: src.iloc[0][c] for c in src.columns}, index=pad_idx)
            src = pd.concat([pad, src])

        # подмешиваем of_* по дате (паддинг-строки → NaN → fillna внутри build)
        for col, dst in _OF_MAP.items():
            src[dst] = perp[col].reindex(src.index)
        if spot is not None:
            for col, dst in _OF_MAP.items():
                src[f"{dst}_spot"] = spot[col].reindex(src.index)

        feats = fl_orderflow.build(src)
        if feats.empty:
            return
        cols = fl_orderflow.family_columns(family, with_spot=(spot is not None))
        for col in cols:
            if col in feats.columns:
                dataframe[f"%-orderflow__{col}"] = (
                    feats[col].iloc[-orig_len:].astype("float32").values
                )
