"""
GridRangeMultiTF — прототип «один бот, три таймфрейма» Grid-Range (фабрика Grid_1h4h_P3, бриф `agent/factory/briefs/Grid_1h4h_P3_2026-10.md` §2.4, способ G2 / G3а:
одна позиция на пару, сигналы 1h / 2h / 4h в одном боте). Новый файл; `GridRangeBaseline` (копия рядом, без изменений) — база исполнения.

Устройство:
  * основной ТФ бота — 1h (`timeframe` конфига); наборы сигналов 2h / 4h — ресэмпл свечей 1h внутри `populate_indicators` (бары [D, D + ТФ), только полные; как
    `grid_stand_tf.resample_tf`, фаза 0), индикаторы / состояние / триггеры — ядро `grid_range` с параметрами своего ТФ (#20: никаких `dp.get_pair_dataframe` для 2h / 4h);
  * сигнал бара ТФ [D, D + ТФ) ставится на 1h-свечу [D + ТФ − 1h, D + ТФ) — вход по open следующей 1h = open следующего бара ТФ (как у движка ТФ с detail 1h);
    при одновременных сигналах на одной 1h-свече — старший ТФ (4h > 2h > 1h); метка входа `GRID_<ТФ>_L|S` хранит ТФ сделки;
  * исполнение сделки (докупки, тейки, стоп, выход по закрытому бару ТФ, барьер, запрет перевхода в баре выхода) — методы базы с параметрами и барами ТФ сделки
    (переключение `_cur_tf` / `g` на время вызова); запрет перевхода — по паре И ТФ (как правило пары стенда в каждом ряду);
  * одна позиция на пару — свойство freqtrade; общий лимит — `max_open_trades` конфига (приоритет одной свечи — порядок пар белого списка);
  * плечо по ТФ: `lev_mode` fixed (`leverage`) | atr — наибольшее целое L ∈ [lev_min, lev_cap]: D(L) (функция freqtrade с буфером) ≥ sl × ATR14 / p0 + lev_reserve %;
    строка лога `LEV|пара|время|ТФ|L/S|ATR|p0|доля стопа|L|D(L)|флаг`;
  * пауза по ТФ (`grid_mt.pause`: {"tf": "1h", "limit": 3, "lookback": 24, "stop": 24}) — как StoplossGuard (свои закрытые сделки ТФ со стопом и убытком; при ≥ limit за lookback
    свечей 1h — запрет новых входов ЭТОГО ТФ на stop свечей от последнего стопа), только для входов этого ТФ;
  * `grid_mt.first_year` 1 — входы молодых пар до первого года стенда запрещены (как `GridRangePauseGH`).
Конфиг: `grid` — общие ключи (шаблон + trade_from), `grid_tf` — {"1h": {узел}, "2h": {…}, "4h": {…}} (параметры ТФ = DEFAULTS + EXEC_DEFAULTS + grid + grid_tf[ТФ] — как у
одиночного движка ТФ), `grid_mt` — {"pause": …, "first_year": 0|1}.
Регрессия (бриф §2.4): включён один ТФ → сделки = одиночный движок этого ТФ (тот же узел, пары, период).
"""
from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import Dict, Iterator, List, Optional, Tuple

import pandas as pd
from pandas import DataFrame

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:          # база — рядом
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from freqtrade.persistence import Trade  # noqa: E402

from GridRangeBaseline import OHLCV, GridRangeBaseline, gc, mc  # noqa: E402

logger = logging.getLogger(__name__)

TF_ORDER: Tuple[str, ...] = ("4h", "2h", "1h")                          # приоритет на одной 1h-свече
FIRST_YEAR: Dict[str, int] = {"ARPA": 2023, "OP": 2023, "SUI": 2024, "TAO": 2025, "POL": 2025}   # = стенд
STOP_REASONS = ("stop_loss", "trailing_stop_loss", "stoploss_on_exchange", "liquidation")


class GridRangeMultiTF(GridRangeBaseline):
    """Grid-Range: сигналы 1h / 2h / 4h в одном боте, одна позиция на пару, исполнение по ТФ сделки."""

    timeframe = "1h"

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        base = dict(config.get("grid", {}))
        self.G: Dict[str, Dict] = {}
        for tf, node in dict(config.get("grid_tf", {})).items():
            g = {**gc.DEFAULTS, **self.EXEC_DEFAULTS, **base, **dict(node)}
            if g.get("side") and g["side"] != "both":
                g["sides"] = g["side"]
            if g["add_mode"] == "edge":
                g["level_mode"] = "edge"
            if g["base_exit"] == "ema3":
                g["xf"] = 3
            self.G[tf] = g
        if not self.G:
            raise ValueError("GridRangeMultiTF: пустая секция grid_tf")
        self.TFS: List[str] = [tf for tf in TF_ORDER if tf in self.G]
        self.mt: Dict = dict(config.get("grid_mt", {}))
        self._cur_tf = "1h"
        self._frames: Dict[Tuple[str, str], DataFrame] = {}
        self._last_exit_tf: Dict[Tuple[str, str], pd.Timestamp] = {}

    # ------------------------------------------------------------------------------------------
    # ТФ сделки: переключение параметров и баров
    # ------------------------------------------------------------------------------------------
    @contextmanager
    def _tf(self, tf: str) -> Iterator[None]:
        old_tf, old_g = self._cur_tf, self.g
        self._cur_tf, self.g = tf, self.G[tf]
        try:
            yield
        finally:
            self._cur_tf, self.g = old_tf, old_g

    @staticmethod
    def _tag_tf(tag: Optional[str]) -> Optional[str]:
        """ТФ из метки входа GRID_<ТФ>_L|S."""
        if not tag:
            return None
        p = str(tag).split("_")
        return p[1] if len(p) >= 3 and p[0] == "GRID" else None

    def _trade_tf(self, trade: Trade) -> str:
        tf = self._tag_tf(getattr(trade, "enter_tag", None))
        return tf if tf in self.G else self.TFS[-1]

    def _tf_sec(self) -> int:
        return int(pd.Timedelta(self._cur_tf).total_seconds())

    def _frame(self, pair: str, tf: Optional[str] = None) -> Optional[DataFrame]:
        return self._frames.get((pair, tf or self._cur_tf))

    def _closed_df(self, pair: str, current_time: datetime) -> Optional[DataFrame]:
        df = self._frame(pair)
        if df is None or df.empty:
            return None
        cutoff = pd.Timestamp(current_time) - timedelta(seconds=self._tf_sec())
        n = int(df["date"].searchsorted(cutoff, side="right"))
        return df.iloc[:n]

    def _ctx(self, pair: str, trade: Trade) -> Optional[Dict]:
        key = (pair, pd.Timestamp(trade.open_date_utc))
        hit = self._ctx_cache.get(key)
        if hit is not None:
            return hit
        df = self._frame(pair)
        if df is None or df.empty:
            return None
        i = int(df["date"].searchsorted(key[1], side="left"))
        if i <= 0:
            return None
        row = df.iloc[i - 1]
        vals = [row.get(k) for k in ("atr14", "g_hi", "g_lo", "g_mean")]
        if any(v is None or pd.isna(v) for v in vals) or float(vals[0]) <= 0 or float(vals[1]) <= float(vals[2]):
            return None
        a, hi, lo, mean = (float(v) for v in vals)
        unit = str(self.g["unit"])
        u = a if unit == "atr" else (None if unit == "pct" else (hi - lo) / 2.0)
        ctx = {"a": a, "hi": hi, "lo": lo, "mean": mean, "u": u, "i_sig": i - 1, "levels": None}
        if len(self._ctx_cache) > 5000:
            self._ctx_cache.clear()
        self._ctx_cache[key] = ctx
        return ctx

    def _levels(self, pair: str, trade: Trade, ctx: Dict, p0: float) -> List[float]:
        if str(self.g["level_mode"]) not in ("step", "edge"):
            raise ValueError("GridRangeMultiTF: level_mode touch / swing / vp не поддерживаются прототипом")
        return super()._levels(pair, trade, ctx, p0)

    # ------------------------------------------------------------------------------------------
    # Индикаторы и сигналы по ТФ
    # ------------------------------------------------------------------------------------------
    @staticmethod
    def _ns(s: pd.Series) -> pd.Index:
        """Время как целые нс UTC (ключ сопоставления баров ТФ и 1h-свечей)."""
        return pd.Index(pd.to_datetime(s, utc=True).dt.tz_convert(None).astype("datetime64[ns]").astype("int64").values)

    @staticmethod
    def _resample(h1: DataFrame, tf: str) -> DataFrame:
        """Полные бары ТФ из 1h (как `grid_stand_tf.resample_tf`, фаза 0)."""
        g = h1.set_index("date").resample(tf, label="left", closed="left")
        out = g.agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        cnt = g["close"].count()
        out = out[cnt == int(pd.Timedelta(tf) / pd.Timedelta("1h"))].reset_index()
        return out

    def _indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Как база, но с ТФ `_cur_tf` (индикаторы ядра считаются в барах своего ТФ)."""
        tf = self._cur_tf
        ind = gc.build_indicators(dataframe, tf, self.g)
        for c in ind.columns:
            dataframe[c] = ind[c].values
        state = gc.state_mask(ind, self.g)
        long_m, short_m = gc.entry_masks(dataframe, ind, self.g)
        dataframe["g_state"] = state.values.astype(int)
        dataframe["g_long_raw"] = long_m.values
        dataframe["g_short_raw"] = short_m.values
        if int(self.g.get("xf") or 0) > 0:
            dataframe["g_fast"] = mc.ema(dataframe["close"], int(self.g["xf"])).values
        if str(self.g.get("size", "off")) != "off":
            raise ValueError("GridRangeMultiTF: size ≠ off не поддерживается прототипом")
        if int(self.g["fund"]):
            raise ValueError("GridRangeMultiTF: fund ≠ 0 не поддерживается прототипом")
        dataframe["g_fund_l"] = True
        dataframe["g_fund_s"] = True
        return dataframe

    def _tf_masks(self, fr: DataFrame, pair: str) -> Tuple[pd.Series, pd.Series]:
        """Маски входа на барах ТФ (как `populate_entry_trend` базы + молодые пары)."""
        ok = fr["g_state"].astype(bool)
        if self.g.get("trade_from"):
            ok &= fr["date"] >= pd.Timestamp(self.g["trade_from"], tz="UTC")
        if int(self.mt.get("first_year") or 0):
            y = FIRST_YEAR.get(pair.split("/")[0])
            if y is not None:
                ok &= fr["date"] >= pd.Timestamp(f"{y}-01-01", tz="UTC")
        lm = fr["g_long_raw"].astype(bool) & fr["g_fund_l"].astype(bool) & ok
        sm = fr["g_short_raw"].astype(bool) & fr["g_fund_s"].astype(bool) & ok
        both = lm & sm
        lm &= ~both
        sm &= ~both
        if self.g["sides"] not in ("both", "long"):
            lm[:] = False
        if self.g["sides"] not in ("both", "short"):
            sm[:] = False
        return lm, sm

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        pair = metadata["pair"]
        h1 = dataframe[list(OHLCV)].copy()
        for tf in self.TFS:
            with self._tf(tf):
                fr = h1.copy() if tf == "1h" else self._resample(h1, tf)
                fr = self._indicators(fr, metadata)
                lm, sm = self._tf_masks(fr, pair)
                self._frames[(pair, tf)] = fr
                # сигнал бара [D, D + ТФ) → 1h-свеча [D + ТФ − 1h, D + ТФ); время — в нс UTC (единицы колонки date бывают ms / ns)
                at = self._ns(fr["date"] + pd.Timedelta(tf) - pd.Timedelta("1h"))
                key = self._ns(dataframe["date"])
                dataframe[f"mt_l_{tf}"] = pd.Series(lm.values, index=at).reindex(key).fillna(False).astype(bool).values
                dataframe[f"mt_s_{tf}"] = pd.Series(sm.values, index=at).reindex(key).fillna(False).astype(bool).values
                if tf == "1h":                                           # для графика FreqUI — индикаторы 1h на основном кадре
                    for c in ("g_mean", "g_hi", "g_lo", "atr14", "g_state"):
                        dataframe[c] = fr[c].values
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        dataframe["enter_long"] = 0
        dataframe["enter_short"] = 0
        dataframe["enter_tag"] = None
        taken = pd.Series(False, index=dataframe.index)
        for tf in self.TFS:                                              # 4h > 2h > 1h
            lm = dataframe[f"mt_l_{tf}"].astype(bool) & ~taken
            sm = dataframe[f"mt_s_{tf}"].astype(bool) & ~taken & ~lm
            dataframe.loc[lm, "enter_long"] = 1
            dataframe.loc[lm, "enter_tag"] = f"GRID_{tf}_L"
            dataframe.loc[sm, "enter_short"] = 1
            dataframe.loc[sm, "enter_tag"] = f"GRID_{tf}_S"
            taken |= lm | sm
        return dataframe

    # ------------------------------------------------------------------------------------------
    # Вход: запрет перевхода в баре выхода (пара × ТФ), пауза ТФ, плечо по ТФ
    # ------------------------------------------------------------------------------------------
    def _pause_locked(self, tf: str, current_time: datetime) -> bool:
        """Пауза ТФ как StoplossGuard: свои закрытые сделки ТФ со стопом и убытком; блок до (стоп, после которого в окне lookback ≥ limit) + stop свечей 1h."""
        p = self.mt.get("pause") or {}
        if not p or str(p.get("tf")) != tf:
            return False
        limit, lb, st = int(p.get("limit", 3)), int(p.get("lookback", 24)), int(p.get("stop", 24))
        now = pd.Timestamp(current_time)
        since = now - pd.Timedelta(hours=lb + st)
        ts = []
        for t in Trade.get_trades_proxy(is_open=False, close_date=since.to_pydatetime()):
            if t.close_date_utc is None or self._tag_tf(t.enter_tag) != tf:
                continue
            if str(t.exit_reason) in STOP_REASONS and float(t.close_profit or 0.0) < 0:
                ts.append(pd.Timestamp(t.close_date_utc))
        ts.sort()
        for k, s in enumerate(ts):
            n = sum(1 for x in ts[: k + 1] if x > s - pd.Timedelta(hours=lb))
            if n >= limit and now < s + pd.Timedelta(hours=st):
                return True
        return False

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float, time_in_force: str,
                            current_time: datetime, entry_tag: Optional[str], side: str, **kwargs) -> bool:
        if Trade.get_trades_proxy(pair=pair, is_open=True):
            return True                                                  # докупка решётки
        tf = self._tag_tf(entry_tag)
        if tf not in self.G:
            return False
        with self._tf(tf):
            if self._day_loss_exceeded(current_time):
                return False
            if self._pause_locked(tf, current_time):
                return False
            if not self.g["no_reentry_same_bar"]:
                return True
            signal_bar = self._bar_start(current_time) - timedelta(seconds=self._tf_sec())
            last_exit = self._last_exit_tf.get((pair, tf))
            return not (last_exit is not None and signal_bar <= last_exit)

    def confirm_trade_exit(self, pair: str, trade: Trade, order_type: str, amount: float, rate: float, time_in_force: str,
                           exit_reason: str, current_time: datetime, **kwargs) -> bool:
        if exit_reason != "partial_exit":
            tf = self._trade_tf(trade)
            with self._tf(tf):
                self._last_exit_tf[(pair, tf)] = self._bar_start(current_time)
        return True

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float, proposed_stake: float, min_stake: Optional[float],
                            max_stake: float, leverage: float, entry_tag: Optional[str], side: str, **kwargs) -> float:
        return proposed_stake

    def _stop_frac(self, a: float, p0: float) -> Optional[float]:
        """Доля стопа первого входа (как `GridRangePredFile._stop_frac`)."""
        sl_mode = str(self.g["sl_mode"])
        if sl_mode == "atr":
            s = float(self.g["sl"]) * a / p0
        elif sl_mode == "pct":
            s = float(self.g["sl"]) / 100.0
        else:
            return None
        cap = float(self.g.get("sl_cap") or 0.0)
        return min(s, cap / 100.0) if cap > 0 else s

    def _price_prec(self, pair: str, current_time) -> Tuple[Optional[float], Optional[int]]:
        """Шаг цены (как `GridRangePredFile._price_prec`: в бэктесте — из истории свечей основного ТФ)."""
        ex = self.dp._exchange
        from freqtrade.enums import RunMode
        if self.dp.runmode in (RunMode.BACKTEST, RunMode.HYPEROPT):
            cache = self.__dict__.setdefault("_tick_cache", {})
            if pair not in cache:
                try:
                    from freqtrade.data.btanalysis import get_tick_size_over_time
                    cache[pair] = get_tick_size_over_time(self.dp.historic_ohlcv(pair, self.timeframe))
                except Exception:  # noqa: BLE001
                    cache[pair] = None
            ser = cache[pair]
            if ser is not None and len(ser):
                v = ser.asof(pd.Timestamp(current_time))
                if v == v:
                    from ccxt import TICK_SIZE
                    return float(v), TICK_SIZE
        return ex.get_precision_price(pair), ex.precision_mode_price

    def _liq_dist(self, pair: str, p0: float, is_short: bool, lev: float, current_time=None) -> Tuple[float, int]:
        """D(L) — функция freqtrade (`get_liquidation_price`, isolated, буфер), как `GridRangePredFile._liq_dist`; запасная закрытая форма (mmr 1 %)."""
        stake = self.config.get("stake_amount")
        stake = float(stake) if isinstance(stake, (int, float)) else 100.0
        ex = getattr(self.dp, "_exchange", None) if self.dp is not None else None
        if ex is not None:
            try:
                liq = ex.get_liquidation_price(pair=pair, open_rate=p0, is_short=is_short, amount=stake * lev / p0, stake_amount=stake, leverage=lev,
                                               wallet_balance=stake)
                if liq is not None:
                    from freqtrade.exchange.exchange_utils import price_to_precision
                    prec, mode = self._price_prec(pair, current_time)
                    liq = price_to_precision(float(liq), prec, mode)
                    return abs(p0 - float(liq)) / p0, 0
            except Exception:  # noqa: BLE001
                pass
        mmr = float(self.g.get("lev_mmr") or 0.01)
        buf = float(self.config.get("liquidation_buffer", 0.05))
        d = (1.0 + 1.0 / lev) / (1.0 + mmr) - 1.0 if is_short else 1.0 - (1.0 - 1.0 / lev) / (1.0 - mmr)
        return (1.0 - buf) * d, 1

    def leverage(self, pair: str, current_time: datetime, current_rate: float, proposed_leverage: float, max_leverage: float,
                 entry_tag: Optional[str], side: str, **kwargs) -> float:
        tf = self._tag_tf(entry_tag)
        if tf not in self.G:
            return float(min(3.0, max_leverage))
        with self._tf(tf):
            mode = str(self.g.get("lev_mode") or "fixed")
            if mode == "fixed":
                return float(min(float(self.g["leverage"]), max_leverage))
            if mode != "atr":
                raise ValueError(f"grid_tf.{tf}.lev_mode {mode}")
            lo, cap = int(self.g.get("lev_min") or 3), int(self.g.get("lev_cap") or 10)
            is_short = side == "short"
            df = self._frame(pair)
            row = None
            if df is not None and not df.empty:
                i = int(df["date"].searchsorted(pd.Timestamp(current_time), side="left"))
                row = df.iloc[i - 1] if i > 0 else None
            a = float(row["atr14"]) if row is not None and pd.notna(row.get("atr14")) else float("nan")
            p0 = float(current_rate)
            s = self._stop_frac(a, p0) if a == a and a > 0 else None
            lev, flag, d_l, fb = None, "ok", float("nan"), 0
            if s is not None:
                res = float(self.g.get("lev_reserve", 1.0)) / 100.0
                for cand in range(cap, lo - 1, -1):
                    d_l, fb = self._liq_dist(pair, p0, is_short, float(cand), current_time)
                    if d_l >= s + res:
                        lev = cand
                        break
            if lev is None:
                lev, flag = lo, ("floor" if s is not None else "nosig")
            out = float(min(float(lev), max_leverage))
            logger.info("LEV|%s|%s|%s|%s|%.10g|%.10g|%.6f|%.6g|%.6f|%s|%d", pair, pd.Timestamp(current_time).isoformat(), tf, "S" if is_short else "L", a, p0,
                        s if s is not None else float("nan"), out, d_l, flag, fb)
            return out

    # ------------------------------------------------------------------------------------------
    # Исполнение сделки — методы базы в ТФ сделки
    # ------------------------------------------------------------------------------------------
    def adjust_trade_position(self, trade: Trade, current_time: datetime, current_rate: float, current_profit: float,
                              min_stake: Optional[float], max_stake: float, current_entry_rate: float, current_exit_rate: float,
                              current_entry_profit: float, current_exit_profit: float, **kwargs):
        with self._tf(self._trade_tf(trade)):
            return super().adjust_trade_position(trade, current_time, current_rate, current_profit, min_stake, max_stake, current_entry_rate,
                                                 current_exit_rate, current_entry_profit, current_exit_profit, **kwargs)

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime, current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> Optional[float]:
        with self._tf(self._trade_tf(trade)):
            return super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float, current_profit: float, **kwargs):
        with self._tf(self._trade_tf(trade)):
            return super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
