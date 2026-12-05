"""
GridRangePauseGH — движок `GridRangeBaseline` (без изменений) + штатная защита freqtrade `StoplossGuard` (бриф Grid_1h4h_Pairs26 §2.7 P6, блок P — пауза новых входов
после стопов портфеля). Новый файл фабрики Grid_1h4h_P1 (16.10.2026); `GridRangeBaseline` и прочие файлы strategies_grid не правятся.

Параметры — в секции `grid` конфига (движок читает её без проверки ключей):
  sg_limit (3)     — порог: число сделок со стоповым выходом и убытком (`trade_limit`);
  sg_lookback (24) — окно в свечах ТФ (`lookback_period_candles`);
  sg_stop (24)     — блокировка в свечах ТФ от последнего такого стопа (`stop_duration_candles`).
Защита глобальная (`only_per_pair: false`), обе стороны (`only_per_side: false`), убыток — `required_profit` 0. В бэктесте — флаг `--enable-protections`.
Аналог на стенде: `gh_pause.py` вариант `own:tr:K<limit>:W<lookback>:fix<L>:s` с `--stop-neg` (L — по сверке, конец блокировки freqtrade округляется до свечи).
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List

import pandas as pd
from pandas import DataFrame

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:          # движок-база лежит рядом (как у GridM2Nodes)
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from GridRangeBaseline import GridRangeBaseline  # noqa: E402


class GridRangePauseGH(GridRangeBaseline):
    """Базовый движок Grid-Range + StoplossGuard по портфелю."""

    # первый год стенда у молодых пар (`grid_stand_tf.FIRST_YEAR`: прогрев 12 мес.) — до него входы запрещены, иначе их стопы попадут в общий счёт
    # StoplossGuard и сверка со стендом разойдётся (в h·5 у freqtrade было 36 сделок молодых пар вне окна стенда)
    FIRST_YEAR: Dict[str, int] = {"ARPA": 2023, "OP": 2023, "SUI": 2024, "TAO": 2025, "POL": 2025}

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = super().populate_entry_trend(dataframe, metadata)
        y = self.FIRST_YEAR.get(metadata["pair"].split("/")[0])
        if y is not None and not dataframe.empty:
            early = dataframe["date"] < pd.Timestamp(f"{y}-01-01", tz="UTC")
            for c in ("enter_long", "enter_short"):
                if c in dataframe.columns:
                    dataframe.loc[early, c] = 0
        return dataframe

    @property
    def protections(self) -> List[Dict]:
        g = self.g
        return [{
            "method": "StoplossGuard",
            "lookback_period_candles": int(g.get("sg_lookback", 24)),
            "trade_limit": int(g.get("sg_limit", 3)),
            "stop_duration_candles": int(g.get("sg_stop", 24)),
            "only_per_pair": False,
            "only_per_side": False,
            "required_profit": 0.0,
        }]
