"""
MRRangeBaseline — движок правил ветки MR-Range (возврат к среднему в состояниях без направленного хода), С НУЛЯ.

Бриф: `agent/factory/briefs/MR_Range_2026-10.md`. Журнал: `user-data-ai/strategies/MR_Range_Research.md`.
Индикаторы, состояния и входы — ТОЛЬКО из `analytics.signals.mr_core` (та же формула, что у офлайн-стенда
`analytics/runs/mr_range/mr_stand.py`); движок отвечает за исполнение: вход рынком по open следующего бара,
стоп `sl × ATR14` сигнального бара (строго `date < open_date_utc`), выход на «средней» каркаса и тайм-барьер
по ЗАКРЫТОМУ бару ТФ (при `--timeframe-detail 1h` закрытый бар = `date ≤ current_time − ТФ`), тайм-стоп hb/2,
запрет входа на баре выхода, взаимоисключение лонг/шорт на одном баре.

Конфиг, секция `mr`:
  frame: K1|K2|K3|K4 · entry: {…} (K1 k; K2 lo/hi; K3 dev/candle; K4 n) · state: off|bbw|adx|er|dw · thr · sl · hb (часы) ·
  ts: 0|1 · fund: 0|1 · sides: both|long|short · leverage (3) · trade_from: "YYYY-MM-DD" (запрет входов до даты — прогрев, #44)
  vol: ранг ATR % за 365 д ≥ vol (0 = off) · htf: off|with|against (дневной тренд EMA20/50 по закрытым дням) · adx_min: ADX14 ≥ порога (0 = off) ·
  be: брейк-ивен после хода ≥ be × ATR (0 = off) · trail: трейлинг после хода ≥ trail × ATR (0 = off) — как в стенде (`mr_stand.outcomes`)
  day_loss_limit (R5) · tp / tpa (R6/R7) · size: off | natr | natri | natri:<lo>:<hi> | conc:<порог>:<множ> (R+, `custom_stake_amount`) ·
  ik / im — интра-коридор (докупка на откате, выход докупки по цели; `adjust_trade_position`, 01.10) · xf — выход по EMA(xf) закрытий
Правила ошибок: #38 (индикаторы считаются всегда, FreqAI здесь нет), lookahead ATR (`<`), закрытый бар при detail,
никаких `hours=4` (сроки через `_tf_sec`), `custom_stoploss` → None без данных, стоп от `trade.open_rate` (без temp-ключей).
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from typing import Dict, Optional

import pandas as pd
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, stoploss_from_absolute

# Импорт ядра: в бэктестах PYTHONPATH=/home/dev/trade; во вьюере FreqUI (VPS-2) analytics смонтирован в /freqtrade/analytics (#38b)
for _p in ("/home/dev/trade", "/freqtrade"):
    if _p not in sys.path:
        sys.path.append(_p)
from analytics.signals import mr_core as mc  # noqa: E402

logger = logging.getLogger(__name__)


class MRRangeBaseline(IStrategy):
    """Правила MR-Range без ML."""

    INTERFACE_VERSION = 3
    can_short = True
    timeframe = "2h"                      # переопределяется конфигом (`timeframe`)
    startup_candle_count = 2400
    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    minimal_roi = {"0": 100.0}
    stoploss = -0.99                      # только предохранитель; рабочий стоп — custom_stoploss
    use_custom_stoploss = True
    position_adjustment_enable = False   # включать ТОЛЬКО в конфиге (флаг меняет цикл бэктеста)

    plot_config = {
        "main_plot": {"mr_mean": {"color": "#ff8c00"}, "sma20": {"color": "#e0a000"}, "ema50": {"color": "#00a0e0"},
                      "bb_up20": {"color": "#888"}, "bb_lo20": {"color": "#888"},
                      "dh20": {"color": "#c0c0c0"}, "dl20": {"color": "#c0c0c0"}, "dh40": {"color": "#e0e0e0"}, "dl40": {"color": "#e0e0e0"}},
        "subplots": {"RSI": {"rsi14": {"color": "#a040ff"}}, "ADX": {"adx14": {"color": "#ff4040"}},
                     "vol/htf": {"vol_rank_365": {"color": "#c04040"}, "htf_state": {"color": "#4040c0"}},
                     "state": {"mr_state": {"color": "#40c040"}, "bbw_rank": {"color": "#c0c040"}, "er_rank": {"color": "#40c0c0"}}},
    }

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.mr: Dict = dict(config.get("mr", {}))
        self.mr.setdefault("frame", "K1")
        self.mr.setdefault("entry", {"k": 2.0})
        self.mr.setdefault("state", "off")
        self.mr.setdefault("thr", None)
        self.mr.setdefault("sl", 2.0)
        self.mr.setdefault("hb", 48)
        self.mr.setdefault("ts", 0)
        self.mr.setdefault("fund", 0)
        self.mr.setdefault("sides", "both")
        self.mr.setdefault("leverage", 3)
        self.mr.setdefault("no_reentry_same_bar", True)
        self.mr.setdefault("trade_from", None)
        self.mr.setdefault("vol", 0.0)
        self.mr.setdefault("htf", "off")
        self.mr.setdefault("adx_min", 0.0)
        self.mr.setdefault("be", 0.0)
        self.mr.setdefault("trail", 0.0)
        # «аварийная» защита (R5, 30.09.2026): дневной бюджет убытка в USDT — при реализованном P&L закрытых с 00:00 UTC сделок
        # ≤ −лимит новые входы запрещены до 00:00 UTC следующего дня (0 = выключено; открытые позиции не трогаются)
        self.mr.setdefault("day_loss_limit", 0.0)
        # цель выхода выше/ниже средней каркаса на tp·ATR сигнального бара (R6, 30.09.2026): 0 = выход на самой средней (как в стенде)
        self.mr.setdefault("tp", 0.0)
        self.mr.setdefault("tpa", 0)          # 0 — ATR сигнального бара, 1 — ATR последнего закрытого бара в момент проверки
        # сайзинг (цикл R+, 30.09.2026; как ось size стенда): off — стейк конфига; natr — × clip(natr_ref / natr, 0.5, 2); natri — × clip(natr / natr_ref, 0.5, 2)
        # (natr = ATR14 / close сигнального бара, natr_ref — скользящая медиана natr за 365 д, min 90 д); conc:<порог>:<множ> — × множ, если УЖЕ открыто
        # ≥ порога позиций (открытых раньше текущего момента)
        self.mr.setdefault("size", "off")
        # интра-коридор (01.10.2026, как оси ik / im стенда; порт `MACrossBaseline_2h._intra_adjust`, trigger "rate"): докупка единицей стейка
        # первого входа при цене ≤ первый вход − ik·ATR сигнального бара (лонг); im > 0 — частичный выход докупки при цене ≥ её цена + im·ATR
        # (докупка снова возможна), im = 0 — держать до основного выхода; ik = 0 — выключено (бит-в-бит). Конфигу нужен
        # "position_adjustment_enable": true (в классе не включаем: флаг меняет цикл бэктеста).
        self.mr.setdefault("ik", 0.0)
        self.mr.setdefault("im", 0.0)
        # xf — выход по пересечению цели быстрой EMA(xf) закрытий вместо закрытия бара (ось xf стенда, R8); 0 — по закрытию
        self.mr.setdefault("xf", 0)
        # hist_days — dry / live: дописать слева историю ТФ с диска на столько дней (окна 365 дней полные; R10); 0 — выключено
        self.mr.setdefault("hist_days", 0)
        if self.mr.get("side") and self.mr["side"] != "both":     # синоним оси стенда
            self.mr["sides"] = self.mr["side"]
        self._last_exit_bar: Dict[str, datetime] = {}
        self._fund_cache: Dict[str, pd.Series] = {}

    # ------------------------------------------------------------------------------------------
    # Служебное
    # ------------------------------------------------------------------------------------------
    def _tf_sec(self) -> int:
        """Длина бара ТФ в секундах (никаких хардкодов часов)."""
        return int(pd.Timedelta(self.timeframe).total_seconds())

    def _htf_bars(self) -> int:
        """Тайм-барьер в барах ТФ."""
        return max(1, int(self.mr["hb"]) * 3600 // self._tf_sec())

    def _bar_start(self, t: datetime) -> pd.Timestamp:
        """Начало бара ТФ, содержащего момент t."""
        ts = pd.Timestamp(t)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.floor(f"{self._tf_sec()}s")

    def _closed_df(self, pair: str, current_time: datetime) -> DataFrame:
        """Закрытые бары ТФ на момент current_time (при detail 1h незакрытая свеча ТФ отбрасывается)."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return df
        cutoff = pd.Timestamp(current_time) - timedelta(seconds=self._tf_sec())
        return df[df["date"] <= cutoff]

    def leverage(self, pair: str, current_time: datetime, current_rate: float, proposed_leverage: float, max_leverage: float,
                 entry_tag: Optional[str], side: str, **kwargs) -> float:
        return float(min(self.mr["leverage"], max_leverage))

    # ------------------------------------------------------------------------------------------
    # Индикаторы и сигналы
    # ------------------------------------------------------------------------------------------
    def _extend_history(self, dataframe: DataFrame, pair: str) -> tuple:
        """Dry / live: дописать слева свечи ТФ с диска (`user_data/data/...`, `dp.historic_ohlcv`) на `mr.hist_days` дней.

        Зачем (R10, 01.10.2026): freqtrade на Binance даёт на старте ≤ 2494 свечей 2h (≈ 208 дней), а ранг волатильности
        (`vol_rank_365`) и медиана natr (natri) считаются по 365 дням — без истории с диска live считал бы их по другому окну,
        чем бэктест (#44). Все индикаторы причинные, поэтому расчёт на склеенном кадре и взятие хвоста = расчёт на полной истории.
        Бэктест / прочие режимы и hist_days = 0 — кадр без изменений (бит-в-бит). Возвращает (кадр, число добавленных строк)."""
        days = int(self.mr.get("hist_days") or 0)
        if days <= 0 or self.dp is None:
            return dataframe, 0
        from freqtrade.enums import RunMode
        if self.dp.runmode not in (RunMode.DRY_RUN, RunMode.LIVE):
            return dataframe, 0
        try:
            hist = self.dp.historic_ohlcv(pair, self.timeframe)
        except Exception as e:  # noqa: BLE001 — без истории бот работает, но окна короче: предупреждение в лог
            logger.warning("MR: история с диска недоступна для %s (%s) — окна 365 дней неполные", pair, e)
            return dataframe, 0
        if hist is None or hist.empty:
            logger.warning("MR: нет истории на диске для %s — окна 365 дней неполные", pair)
            return dataframe, 0
        first = dataframe["date"].min()
        hist = hist[(hist["date"] < first) & (hist["date"] >= first - pd.Timedelta(days=days))]
        if hist.empty:
            logger.warning("MR: история на диске %s не доходит до %s — окна 365 дней неполные", pair, first)
            return dataframe, 0
        gap = first - hist["date"].max()
        if gap > pd.Timedelta(seconds=self._tf_sec()):
            logger.warning("MR: разрыв между историей с диска и live у %s: %s", pair, gap)
        cols = ["date", "open", "high", "low", "close", "volume"]
        work = pd.concat([hist[cols], dataframe[cols]], ignore_index=True)
        return work, len(hist)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        work, n_add = self._extend_history(dataframe, metadata["pair"])
        if n_add == 0:
            return self._indicators(dataframe, metadata)
        work = self._indicators(work, metadata)
        new_cols = [c for c in work.columns if c not in ("date", "open", "high", "low", "close", "volume")]
        tail = work.iloc[n_add:]
        for c in new_cols:
            dataframe[c] = tail[c].values
        return dataframe

    def _indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Все колонки индикаторов и сигналов на переданном кадре (в бэктесте — сам кадр freqtrade)."""
        ind = mc.build_indicators(dataframe, self.timeframe)
        for c in ind.columns:
            dataframe[c] = ind[c].values
        long_m, short_m, mean = mc.entry_masks(dataframe, dataframe, self.mr["frame"], self.mr["entry"])
        n_donch = int(self.mr["entry"].get("n", 40))
        state = mc.state_mask(dataframe, self.mr["state"], self.mr["thr"], n_donch=n_donch)
        dataframe["mr_mean"] = mean.values
        dataframe["mr_state"] = state.values.astype(int)
        vol_days = int(self.mr.get("vol_days") or 365)
        if vol_days == 365:
            dataframe["vol_rank_365"] = mc.vol_rank_365(dataframe, ind, self.timeframe).values
        else:
            # окно ранга волатильности короче года (R10, 01.10.2026): в live freqtrade даёт ≤ 2494 свечей 2h на старте (≈ 208 дней),
            # поэтому для dry-run окно задаётся явно и тем же значением гоняется эталонный бэктест
            bpd_v = mc.bars_per_day(self.timeframe)
            dataframe["vol_rank_365"] = mc.rolling_rank(ind["atr14"] / dataframe["close"], vol_days * bpd_v, min(90, vol_days) * bpd_v).values
        htf = mc.daily_trend(dataframe.set_index("date"), self.timeframe)
        dataframe["htf_state"] = htf["htf_state"].values
        dataframe["mr_long_raw"] = long_m.values
        dataframe["mr_short_raw"] = short_m.values
        if int(self.mr.get("xf") or 0) > 0:
            dataframe["mr_fast"] = mc.ema(dataframe["close"], int(self.mr["xf"])).values
        size_spec = str(self.mr.get("size", "off"))
        if size_spec in ("natr", "natri") or size_spec.startswith("natri:"):
            bpd = mc.bars_per_day(self.timeframe)
            natr = dataframe["atr14"] / dataframe["close"]
            dataframe["natr"] = natr
            natr_days = int(self.mr.get("natr_days") or 365)     # окно медианы natr (R10: в live ≤ 2494 свечей 2h — см. vol_days)
            dataframe["natr_ref"] = natr.rolling(natr_days * bpd, min_periods=min(90, natr_days) * bpd).median()
        if int(self.mr["fund"]):
            rate = self._funding_series(metadata["pair"], dataframe)
            fl, fs = mc.funding_masks(rate)
            dataframe["mr_fund_l"] = fl.values
            dataframe["mr_fund_s"] = fs.values
        else:
            dataframe["mr_fund_l"] = True
            dataframe["mr_fund_s"] = True
        return dataframe

    def _funding_series(self, pair: str, dataframe: DataFrame) -> pd.Series:
        """Последняя известная ставка фандинга на момент бара (informative из данных funding_rate)."""
        try:
            from freqtrade.enums import CandleType
            fr = self.dp.get_pair_dataframe(pair, "8h", candle_type=CandleType.FUNDING_RATE)
        except Exception as e:  # noqa: BLE001
            logger.warning("MR: фандинг недоступен для %s (%s) — фильтр отключён", pair, e)
            return pd.Series(float("nan"), index=dataframe.index)
        if fr is None or fr.empty:
            return pd.Series(float("nan"), index=dataframe.index)
        col = "funding_rate" if "funding_rate" in fr.columns else "open"
        s = fr.set_index("date")[col].sort_index()
        return pd.Series(s.reindex(dataframe["date"].values, method="ffill").values, index=dataframe.index)

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        st = dataframe["mr_state"].astype(bool)
        ok = st & dataframe["atr14"].notna() & (dataframe["atr14"] > 0) & dataframe["mr_mean"].notna()
        if self.mr.get("trade_from"):
            ok &= dataframe["date"] >= pd.Timestamp(self.mr["trade_from"], tz="UTC")
        long_m = dataframe["mr_long_raw"].astype(bool) & dataframe["mr_fund_l"].astype(bool) & ok
        short_m = dataframe["mr_short_raw"].astype(bool) & dataframe["mr_fund_s"].astype(bool) & ok
        if float(self.mr["vol"]) > 0:
            vm = dataframe["vol_rank_365"].fillna(-1.0) >= float(self.mr["vol"])
            long_m &= vm
            short_m &= vm
        if self.mr["htf"] == "with":
            long_m &= dataframe["htf_state"] == 1.0
            short_m &= dataframe["htf_state"] == -1.0
        elif self.mr["htf"] == "against":
            long_m &= dataframe["htf_state"] == -1.0
            short_m &= dataframe["htf_state"] == 1.0
        if float(self.mr["adx_min"]) > 0:
            am = dataframe["adx14"].fillna(-1.0) >= float(self.mr["adx_min"])
            long_m &= am
            short_m &= am
        both = long_m & short_m
        long_m &= ~both
        short_m &= ~both
        sides = self.mr["sides"]
        dataframe["enter_long"] = 0
        dataframe["enter_short"] = 0
        if sides in ("both", "long"):
            dataframe.loc[long_m, "enter_long"] = 1
            dataframe.loc[long_m, "enter_tag"] = f"{self.mr['frame']}_L"
        if sides in ("both", "short"):
            dataframe.loc[short_m, "enter_short"] = 1
            dataframe.loc[short_m, "enter_tag"] = f"{self.mr['frame']}_S"
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ------------------------------------------------------------------------------------------
    # Исполнение: запрет перевхода на баре выхода
    # ------------------------------------------------------------------------------------------
    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float, time_in_force: str,
                            current_time: datetime, entry_tag: Optional[str], side: str, **kwargs) -> bool:
        if self._day_loss_exceeded(current_time):
            return False
        if not self.mr["no_reentry_same_bar"]:
            return True
        # сигнальный бар = бар перед баром входа
        signal_bar = self._bar_start(current_time) - timedelta(seconds=self._tf_sec())
        last_exit = self._last_exit_bar.get(pair)
        if last_exit is not None and signal_bar <= last_exit:
            return False
        return True

    def _day_loss_exceeded(self, current_time: datetime) -> bool:
        """Дневной бюджет убытка: реализованный P&L сделок, закрытых с 00:00 UTC текущего дня, ≤ −day_loss_limit → входы запрещены."""
        lim = float(self.mr.get("day_loss_limit") or 0.0)
        if lim <= 0:
            return False
        day0 = current_time.replace(hour=0, minute=0, second=0, microsecond=0)
        realized = 0.0
        for t in Trade.get_trades_proxy(is_open=False, close_date=day0):
            if t.close_date_utc is not None and t.close_date_utc >= day0:
                realized += float(t.close_profit_abs or 0.0)
        return realized <= -lim

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float, proposed_stake: float, min_stake: Optional[float],
                            max_stake: float, leverage: float, entry_tag: Optional[str], side: str, **kwargs) -> float:
        """Сайзинг `mr.size` (как ось size стенда); off — стейк конфига без изменений."""
        spec = str(self.mr.get("size") or "off")
        if spec == "off":
            return proposed_stake
        m = 1.0
        if spec.startswith("conc:"):
            _, thr, hi = spec.split(":")
            n_open = sum(1 for t in Trade.get_trades_proxy(is_open=True) if t.open_date_utc < current_time)
            m = float(hi) if n_open >= int(thr) else 1.0
        elif spec in ("natr", "natri") or spec.startswith("natri:"):
            lo, hi = 0.5, 2.0
            if spec.startswith("natri:"):                       # natri:<lo>:<hi> — границы множителя
                _, lo_s, hi_s = spec.split(":")
                lo, hi = float(lo_s), float(hi_s)
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if df is not None and not df.empty and "natr_ref" in df.columns:
                prev = df[df["date"] < current_time]            # сигнальный бар — последний закрытый до входа
                if not prev.empty:
                    ref, cur = prev["natr_ref"].iloc[-1], prev["natr"].iloc[-1]
                    if pd.notna(ref) and pd.notna(cur) and ref > 0 and cur > 0:
                        ratio = ref / cur if spec == "natr" else cur / ref
                        m = min(hi, max(lo, float(ratio)))
        else:
            raise ValueError(f"mr.size {spec}")
        stake = proposed_stake * m
        if min_stake is not None:
            stake = max(stake, min_stake)
        return min(stake, max_stake)

    def confirm_trade_exit(self, pair: str, trade: Trade, order_type: str, amount: float, rate: float, time_in_force: str,
                           exit_reason: str, current_time: datetime, **kwargs) -> bool:
        self._last_exit_bar[pair] = self._bar_start(current_time)
        return True

    # ------------------------------------------------------------------------------------------
    # Стоп и выходы
    # ------------------------------------------------------------------------------------------
    def _signal_atr(self, pair: str, trade: Trade) -> Optional[float]:
        """ATR14 сигнального бара — последний бар строго ДО открытия сделки (lookahead-дисциплина)."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        prev = df[df["date"] < trade.open_date_utc]
        if prev.empty:
            return None
        a = prev["atr14"].iloc[-1]
        return float(a) if pd.notna(a) and a > 0 else None

    def _base_rate(self, trade: Trade) -> float:
        """Цена ПЕРВОГО входа: докупка (ik > 0) смещает trade.open_rate на среднюю, а стоп / тайм-стоп / уровни докупки
        закреплены за первым входом. Без интра — trade.open_rate (бит-в-бит)."""
        if float(self.mr.get("ik") or 0.0) <= 0:
            return trade.open_rate
        try:
            orders = trade.select_filled_orders(trade.entry_side)
            if orders:
                return float(orders[0].safe_price)
        except Exception:  # noqa: BLE001 — расчёт уровней не должен ронять бота
            pass
        return trade.open_rate

    def adjust_trade_position(self, trade: Trade, current_time: datetime, current_rate: float, current_profit: float,
                              min_stake: Optional[float], max_stake: float, current_entry_rate: float, current_exit_rate: float,
                              current_entry_profit: float, current_exit_profit: float, **kwargs):
        """Интра-коридор (ik / im): докупка при откате ik·ATR от первого входа, выход докупки по цели im·ATR от её цены.
        В бэктесте current_rate = open свечи detail (1h), вызов ДО проверки стопа; повторная докупка запрещена в баре ТФ,
        где был последний исполненный ордер (как в стенде и в `MACrossBaseline_2h._intra_adjust`)."""
        k = float(self.mr.get("ik") or 0.0)
        if k <= 0:
            return None
        a = self._signal_atr(trade.pair, trade)
        if a is None:
            return None
        d = -1.0 if trade.is_short else 1.0
        try:
            entries = trade.select_filled_orders(trade.entry_side)
            unit = float(entries[0].safe_cost) / max(float(trade.leverage or 1.0), 1.0)
        except Exception:  # noqa: BLE001
            return None
        m = float(self.mr.get("im") or 0.0)
        aux_open = trade.nr_of_successful_entries - 1 > trade.nr_of_successful_exits
        if aux_open:
            if m <= 0:
                return None                              # докупка держится до основного выхода
            target = float(entries[-1].safe_price) + d * m * a
            hit = (current_rate <= target) if trade.is_short else (current_rate >= target)
            return (-unit, "intra_target") if hit else None
        level = float(entries[0].safe_price) - d * k * a
        hit = (current_rate >= level) if trade.is_short else (current_rate <= level)
        if not hit:
            return None
        last = getattr(trade, "date_last_filled_utc", None)
        if last is not None and pd.Timestamp(last) >= self._bar_start(current_time):
            return None                                  # в баре ТФ последнего ордера не докупаем
        return min(unit, max_stake), "intra_add"

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime, current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> Optional[float]:
        a = self._signal_atr(pair, trade)
        if a is None:
            return None
        sl = float(self.mr["sl"])
        base = self._base_rate(trade)
        stop = base + sl * a if trade.is_short else base - sl * a
        be, trail = float(self.mr["be"]), float(self.mr["trail"])
        if be > 0 or trail > 0:
            ext = trade.min_rate if trade.is_short else trade.max_rate          # экстремум в пользу сделки (ведёт freqtrade)
            if ext is not None:
                gain = (trade.open_rate - ext) if trade.is_short else (ext - trade.open_rate)
                if be > 0 and gain >= be * a:
                    stop = min(stop, trade.open_rate) if trade.is_short else max(stop, trade.open_rate)
                if trail > 0 and gain >= trail * a:
                    tl = ext + trail * a if trade.is_short else ext - trail * a
                    stop = min(stop, tl) if trade.is_short else max(stop, tl)
        ref = current_rate
        if after_fill and float(self.mr.get("ik") or 0.0) > 0:
            # freqtrade после исполнения ордера (докупка / частичный выход) вызывает стоп с after_fill, а затем
            # recalc_trade_from_orders переносит ПОСЛЕДНЕЕ отношение стопа на новую среднюю цену позиции (open_rate) — если отношение
            # посчитано от цены ордера, стоп уезжает выше «первый вход − sl·ATR» (сверка R9 01.10.2026: BTC 27.03.2024 68 485 вместо 67 897).
            # Отношение от средней цены даёт после пересчёта ровно уровень от первого входа.
            ref = trade.open_rate
        return stoploss_from_absolute(stop, ref, is_short=trade.is_short, leverage=trade.leverage)

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float, current_profit: float, **kwargs):
        closed = self._closed_df(pair, current_time)
        if closed is None or closed.empty:
            return None
        entry_bar = self._bar_start(trade.open_date_utc)
        since = closed[closed["date"] >= entry_bar]
        k = len(since)                       # число закрытых баров ТФ с бара входа включительно
        if k == 0:
            return None
        last = since.iloc[-1]
        htf = self._htf_bars()
        mean = last["mr_mean"]
        if pd.notna(mean):
            tp = float(self.mr.get("tp") or 0.0)
            if tp > 0:                                   # цель = средняя ± tp·ATR (по закрытию бара ТФ, как и «средняя»)
                if int(self.mr.get("tpa") or 0):         # ATR текущего (последнего закрытого) бара
                    atr0 = float(last["atr14"]) if pd.notna(last["atr14"]) and last["atr14"] > 0 else None
                else:                                    # ATR сигнального бара
                    atr0 = self._signal_atr(pair, trade)
                if atr0 is not None:
                    mean = mean + (-tp * atr0 if trade.is_short else tp * atr0)
            xv = last["close"]
            if int(self.mr.get("xf") or 0) > 0:          # выход по пересечению цели быстрой EMA (ось xf стенда)
                xv = last["mr_fast"] if "mr_fast" in last.index else float("nan")
            if pd.notna(xv) and ((not trade.is_short and xv >= mean) or (trade.is_short and xv <= mean)):
                return "mean"
        if int(self.mr["ts"]) and k == max(1, htf // 2):
            base = self._base_rate(trade)
            in_profit = (last["close"] > base) if not trade.is_short else (last["close"] < base)
            if not in_profit:
                return "ts"
        if k >= htf:
            return "time"
        return None
