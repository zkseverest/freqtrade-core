"""
GridRangeP5 — копия `GridRangeP4` (часть 4) для блоков G / K фабрики Grid_1h4h_P5 (бриф `agent/factory/briefs/Grid_1h4h_P5_2026-10.md` §2.1–§2.2, 26.10.2026);
ключи части 5 (умолчания = выкл., регрессия «ключи выкл. = GridRangeP4 побайтно»; те же формулы, что у стенда `analytics/runs/grid_range/gc_stand.py`):
  * gk_short_min > 0 — шорт только при волатильности Гармана — Класса сигнального бара gk_vol(gk_n) ≥ порога (`analytics.signals.grid_gk`; NaN — входа нет;
    фильтр после гашения сторон — как стенд);
  * lev_mode fixed (`leverage`) | atr — наибольшее целое L ∈ [lev_min, lev_cap], при котором дистанция ликвидации (функция freqtrade с буфером) ≥ доля стопа
    первого входа + lev_reserve % цены (как `GridRangeMultiTF` / `GridRangePredFile`); строка LEV в лог на каждое назначение.
Часть 7, цикл 2 (бриф `agent/factory/briefs/Grid_1h4h_P7_2026-10.md` §2.6 п. 3, 28.10.2026; умолчания = выкл., регрессия «ключи выкл. = часть 5 побайтно»):
  * gpos_s > 0 — шорт только при положении в канале g_pos сигнального бара ≥ gpos_s; gpos_l > 0 — лонг только при g_pos ≤ 1 − gpos_l (NaN — входа нет;
    после гашения сторон — как стенд `ge_stand.py`).
Ниже — описание GridRangeP4 без изменений.

GridRangeP4 — копия `strategies_gv/GridRangeBaseline.py` (часть 3) для блока R фабрики Grid_1h4h_P4 (бриф `agent/factory/briefs/Grid_1h4h_P4_2026-10.md` §2.6, 26.10.2026):
ключи части 4 (умолчания = выкл., регрессия «ключи выкл. = GridRangeBaseline побайтно»; те же формулы, что у стенда `analytics/runs/grid_range/gs_stand.py`):
  * va_w_min > 0 — вход только при ширине области стоимости сигнального бара (VAH − VAL) / ATR ≥ va_w_min (стенд: mfilt «va_w:<min>:»; метрика симметрична по сторонам);
  * base_tp_atr / base_tp_atr_short — цель «средняя ± k·ATR сигнального бара» (добавка к base_tp; −99 у шорта — как у лонга; стенд: те же ключи);
  * sl_short > 0 — стоп шорта в ATR отдельно (sl_mode atr; стенд: sl_short).
Ниже — описание базового движка без изменений.

GridRangeBaseline — движок правил стратегии «решётка (GRID) в боковике» на 2h, С НУЛЯ, без ML. Версия 2 (12.10.2026, расширенная программа —
бриф `agent/factory/briefs/Grid_Range_2026-10.md`; журнал `user-data-ai/strategies/Grid_Range_Research.md`).

Индикаторы, состояние, триггеры входа и ряд «средней» — ТОЛЬКО из `analytics.signals.grid_range` (единая точка истины с офлайн-стендом
`analytics/runs/grid_range/grid_stand.py`); движок отвечает за исполнение:
  * первый вход рынком по open следующего бара после сигнала триггера (`trigger`: dev / dev_x / edge / candle / rsi / bb / cusum) в состоянии
    «коридор сформирован» (ядро: возраст, ширина, протестированность краёв, волатильность и её затухание, тренд, CUSUM-вето);
  * докупки (ноги решётки) через `adjust_trade_position` на open 1h-свечи (как интра-коридор MR-Range R9): уровни по `level_mode`
    (step — шаг в единицах от первого входа; edge / touch — одна у края; swing — свинг-минимумы; vp — узлы объёма), не более одной на бар ТФ,
    условие `add_cond` (always / vdecay — толчок выдохся / cs_ok — не было CUSUM против с момента входа);
  * тейк верхней ноги (LIFO, частичный выход): `aux_exit prev` — по цене предыдущей ноги, `atr` — нога + aux_tp·единица, `hold` — держать;
  * основной выход (вся позиция) по ЗАКРЫТОМУ бару ТФ — по порядку: цель (`base_exit mean`: закрытие или EMA(xf) ≥ средняя + base_tp;
    `atr`: первый вход + base_tp), `cs_exit` (событие CUSUM против позиции — ранний структурный выход), `break_exit` (закрытие за краем
    коридора сигнального бара), `exit_adx` (режим), `ts` (тайм-стоп hb/2 не в плюсе), `hb` (тайм-барьер);
  * стоп всей позиции — за краем коридора сигнального бара с отступом `sl_off`·ATR (`sl_mode edge`), первый вход ∓ sl·ATR (`atr`) или ∓ sl % цены (`pct`);
    уровень заморожен на всю сделку (предохранитель, а не рабочий выход).
Единица отклонения/шага: `unit atr` — ATR14 сигнального бара, `width` — половина ширины канала сигнального бара.

Конфиг, секция `grid` (ключи ядра — `grid_range.DEFAULTS`; ключи исполнения — `EXEC_DEFAULTS`). Конфигу с докупками нужен
`"position_adjustment_enable": true` (в классе не включаем: флаг меняет цикл бэктеста). Значения по умолчанию = версия 1 бит-в-бит (`smoke3`).
Правила ошибок: lookahead ATR/канала (`date < open_date_utc`), закрытый бар при `--timeframe-detail 1h` (`date ≤ t − ТФ`), никаких `hours=N`
(сроки через `_tf_sec`), `custom_stoploss` → None без данных; стоп — абсолютный уровень, отношение от current_rate (в бэктесте после
исполнения ордера — от «жёсткой» из двух цен, см. `custom_stoploss`); метка `trailing_stop_loss` после докупок = тот же стоп.
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import pandas as pd
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, stoploss_from_absolute

# Импорт ядра: в бэктестах PYTHONPATH=/home/dev/trade; во вьюере FreqUI (VPS-2) analytics смонтирован в /freqtrade/analytics (#38b)
for _p in ("/home/dev/trade", "/freqtrade"):
    if _p not in sys.path:
        sys.path.append(_p)
from analytics.signals import grid_gk  # noqa: E402
from analytics.signals import grid_range as gc  # noqa: E402
from analytics.signals import mr_core as mc  # noqa: E402

logger = logging.getLogger(__name__)

OHLCV = ("date", "open", "high", "low", "close", "volume")


class GridRangeP5(IStrategy):
    """Решётка в сформированном боковике, без ML; ключи части 4 (ширина области, цель «средняя ± k·ATR», стоп шорта) и части 5 (GK-шорт, плечо от ATR)."""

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
    position_adjustment_enable = False   # включать ТОЛЬКО в конфиге
    max_entry_position_adjustment = -1   # лимит ног — в коде (`max_adds`, `max_entries`): счётчик freqtrade не знает о циклах

    # Параметры исполнения (ядро — `grid_range.DEFAULTS`; те же ключи и умолчания — `grid_stand.EXEC_DEFAULTS`)
    EXEC_DEFAULTS: Dict = {
        "step": 1.0,          # шаг решётки в единицах (`unit`) от цены ПЕРВОГО входа (level_mode step)
        "add_mode": "step",   # синоним: step — level_mode step; edge — level_mode edge
        "level_mode": "step", # step | edge | touch | swing | vp — уровни докупок (бриф §3.5)
        "add_cond": "always", # always | vdecay (ATR3/ATR14 последнего закрытого бара ≤ quiet_add) | cs_ok (не было CUSUM против с входа) |
                              # pin / ppr / ob / candle — докупка по закрытому бару ТФ с разворотным паттерном, экстремум которого (за 2 бара) коснулся уровня
        "add_vol": 0.0,       # для паттерн-докупки: объём бара ≥ k × SMA20 объёма (0 = off)
        "quiet_add": 0.8,
        "max_adds": 3,        # максимум одновременно открытых докупок (ног сверх первой)
        "add_mult": 1.0,      # множитель стейка k-й докупки: unit × add_mult^k (1.0 — равные ноги)
        "max_entries": 12,    # предохранитель: всего входов за сделку (первый + докупки, с учётом циклов)
        "base_exit": "mean",  # mean — закрытие бара ТФ (или EMA(xf)) достигло средней + base_tp; ema3 = mean с xf 3; atr — первый вход + base_tp
        "base_tp": 0.0,       # добавка к цели основного выхода (единицы)
        "mid_frozen": 0,      # 1 — средняя сигнального бара первого входа; 0 — текущая (последний закрытый бар)
        "xf": 0,              # > 0 — цель сравнивается с EMA(xf) закрытий вместо закрытия (ось xf MR-Range R8)
        "aux_exit": "prev",   # тейк верхней докупки: prev — цена предыдущей ноги; atr — её цена + aux_tp·единица; hold — до основного выхода
        "aux_tp": 1.0,
        "sl_mode": "edge",    # edge — за краем коридора сигнального бара с отступом sl_off·ATR; atr — первый вход ∓ sl·ATR; pct — первый вход ∓ sl % цены
        "sl_off": 0.5,
        "sl": 2.0,
        "sl_cap": 0.0,        # потолок стопа atr/pct в % цены первого входа (0 = off): стоп не дальше cap % при большом ATR
        "hb": 96,             # тайм-барьер всей сделки, часы (0 = off)
        "ts": 0,              # тайм-стоп: через hb/2 баров позиция не в плюсе (закрытие против первого входа) → выход
        "exit_adx": 0.0,      # выход при ADX14 закрытого бара ≥ порога (0 = off)
        "cs_exit": 0,         # ранний структурный выход: событие CUSUM против позиции на закрытом баре после входа
        "break_exit": 0,      # выход: закрытие бара ТФ за краем коридора сигнального бара
        "regime_exit": "off", # выход при старте тренда против позиции (токены gc.ONSETS через «+» или any) — указание пользователя v3
        "fund": 0,            # фандинг-фильтр первого входа: лонг только при ставке < 0, шорт — > 0
        "size": "off",        # off | natri — стейк × clip(natr / natr_ref, 0.5, 2) (ось size MR-Range R+), natr_ref — медиана natr за natr_days
        "natr_days": 365,
        "sides": "both",      # both | long | short
        "leverage": 3,
        "no_reentry_same_bar": True,
        "trade_from": None,   # запрет входов до даты (прогрев, #44)
        "day_loss_limit": 0.0,  # дневной бюджет убытка в USDT (R5 MR-Range), 0 = off; только для первых входов
        "hist_days": 0,       # dry / live: дописать слева историю ТФ с диска на столько дней (окна 365 д полные; R10 MR-Range)
        # часть 4 (умолчания = выкл.)
        "va_w_min": 0.0,      # вход при (VAH − VAL) / ATR сигнального бара ≥ порога (0 = off)
        "base_tp_atr": 0.0,   # цель «средняя ± k·ATR сигнального бара» (добавка к base_tp)
        "base_tp_atr_short": -99.0,   # то же для шорта (−99 — как у лонга)
        "sl_short": 0.0,      # стоп шорта в ATR (sl_mode atr; 0 — как sl)
        # часть 5 (умолчания = выкл.)
        "gk_n": 30,           # окно волатильности Гармана — Класса в барах ТФ
        "gk_short_min": 0.0,  # шорт только при gk_vol(gk_n) сигнального бара ≥ порога (0 = off)
        "lev_mode": "fixed",  # fixed — `leverage`; atr — от доли стопа первого входа
        "lev_min": 3,
        "lev_cap": 10,
        "lev_reserve": 1.0,   # запас дистанции ликвидации над стопом, % цены
        "lev_mmr": 0.01,      # mmr запасной закрытой формы D(L) (если функция freqtrade недоступна)
        "h_short": "",        # блок H: шорт только при «vhf28:мин:макс+htf_age:мин:макс» (`analytics.signals.grid_hrule`, тот же код у стенда); "" = off
        # часть 7, цикл 2 (бриф Grid_1h4h_P7 §2.6 п. 3; умолчания = выкл.): положение в канале g_pos (`grid_range.build_indicators`, тот же код у стенда ge_stand)
        "gpos_s": 0.0,        # шорт только при g_pos сигнального бара ≥ порога (0 = off; NaN — входа нет)
        "gpos_l": 0.0,        # лонг только при g_pos сигнального бара ≤ 1 − порога (0 = off; NaN — входа нет)
    }

    plot_config = {
        "main_plot": {"g_mean": {"color": "#ff8c00"}, "g_hi": {"color": "#c0c0c0"}, "g_lo": {"color": "#c0c0c0"},
                      "g_poc": {"color": "#c080ff"}, "g_vwap": {"color": "#80c0ff"}, "ema20": {"color": "#e0a000"}},
        "subplots": {"ADX": {"adx14": {"color": "#ff4040"}},
                     "age": {"g_age": {"color": "#40c040"}},
                     "width/ATR": {"g_w": {"color": "#c0c040"}},
                     "vol": {"vol_rank_365": {"color": "#c04040"}, "g_vdecay": {"color": "#808080"}, "g_vexp": {"color": "#404040"}},
                     "cusum": {"cs_spos": {"color": "#40c040"}, "cs_sneg": {"color": "#c04040"}},
                     "state": {"g_state": {"color": "#40c040"}, "g_tested": {"color": "#4040c0"}}},
    }

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        self.g: Dict = {**gc.DEFAULTS, **self.EXEC_DEFAULTS, **dict(config.get("grid", {}))}
        if self.g.get("side") and self.g["side"] != "both":      # синоним
            self.g["sides"] = self.g["side"]
        if self.g["add_mode"] == "edge":
            self.g["level_mode"] = "edge"
        if self.g["base_exit"] == "ema3":
            self.g["xf"] = 3
        self._last_exit_bar: Dict[str, datetime] = {}
        self._ctx_cache: Dict[Tuple[str, pd.Timestamp], Dict] = {}

    # ------------------------------------------------------------------------------------------
    # Служебное
    # ------------------------------------------------------------------------------------------
    def _tf_sec(self) -> int:
        """Длина бара ТФ в секундах (никаких хардкодов часов)."""
        return int(pd.Timedelta(self.timeframe).total_seconds())

    def _hb_bars(self) -> int:
        """Тайм-барьер в барах ТФ (0 = выключен)."""
        hb = int(self.g["hb"] or 0)
        return max(1, hb * 3600 // self._tf_sec()) if hb > 0 else 0

    def _bar_start(self, t: datetime) -> pd.Timestamp:
        """Начало бара ТФ, содержащего момент t."""
        ts = pd.Timestamp(t)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.floor(f"{self._tf_sec()}s")

    def _closed_df(self, pair: str, current_time: datetime) -> Optional[DataFrame]:
        """Закрытые бары ТФ на момент current_time (при detail 1h незакрытая свеча ТФ отбрасывается); граница через searchsorted."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        cutoff = pd.Timestamp(current_time) - timedelta(seconds=self._tf_sec())
        n = int(df["date"].searchsorted(cutoff, side="right"))
        return df.iloc[:n]

    def _unit(self, ctx: Dict, p0: float) -> float:
        """Единица отклонения/шага: ATR / половина ширины канала (из контекста) либо 1 % цены первого входа (`unit pct`)."""
        return float(ctx["u"]) if ctx["u"] is not None else float(p0) / 100.0

    def _target_price(self, base: float, dist: float, trade: Trade) -> float:
        """Цена цели/уровня по направлению сделки: лонг — base + dist, шорт — base − dist."""
        return base - dist if trade.is_short else base + dist

    def _stop_frac(self, a: float, p0: float, is_short: bool) -> Optional[float]:
        """Доля стопа первого входа (как `GridRangeMultiTF._stop_frac`; у шорта — sl_short, если задан)."""
        sl_mode = str(self.g["sl_mode"])
        sl = float(self.g["sl_short"]) if is_short and float(self.g.get("sl_short") or 0.0) > 0 else float(self.g["sl"])
        if sl_mode == "atr":
            s = sl * a / p0
        elif sl_mode == "pct":
            s = sl / 100.0
        else:
            return None
        cap = float(self.g.get("sl_cap") or 0.0)
        return min(s, cap / 100.0) if cap > 0 else s

    def _price_prec(self, pair: str, current_time) -> Tuple[Optional[float], Optional[int]]:
        """Шаг цены (как `GridRangeMultiTF._price_prec`: в бэктесте — из истории свечей основного ТФ)."""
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
        """D(L) — функция freqtrade (`get_liquidation_price`, isolated, буфер), как `GridRangeMultiTF._liq_dist`; запасная закрытая форма (lev_mmr)."""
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
        mode = str(self.g.get("lev_mode") or "fixed")
        if mode == "fixed":
            return float(min(self.g["leverage"], max_leverage))
        if mode != "atr":
            raise ValueError(f"grid.lev_mode {mode}")
        lo, cap = int(self.g.get("lev_min") or 3), int(self.g.get("lev_cap") or 10)
        is_short = side == "short"
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        row = None
        if df is not None and not df.empty:
            i = int(df["date"].searchsorted(pd.Timestamp(current_time), side="left"))
            row = df.iloc[i - 1] if i > 0 else None                  # сигнальный бар: последний бар ТФ, начавшийся раньше входа
        a = float(row["atr14"]) if row is not None and pd.notna(row.get("atr14")) else float("nan")
        p0 = float(current_rate)
        s = self._stop_frac(a, p0, is_short) if a == a and a > 0 else None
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
        logger.info("LEV|%s|%s|%s|%.10g|%.10g|%.6f|%.6g|%.6f|%s|%d", pair, pd.Timestamp(current_time).isoformat(), "S" if is_short else "L", a, p0,
                    s if s is not None else float("nan"), out, d_l, flag, fb)
        return out

    # ------------------------------------------------------------------------------------------
    # Индикаторы и сигналы
    # ------------------------------------------------------------------------------------------
    def _extend_history(self, dataframe: DataFrame, pair: str) -> Tuple[DataFrame, int]:
        """Dry / live: дописать слева свечи ТФ с диска (`dp.historic_ohlcv`) на `grid.hist_days` дней — окна 365 дней считаются как в бэктесте
        (freqtrade на Binance даёт на старте ≤ 2494 свечей 2h; R10 MR-Range). Все индикаторы причинные → расчёт на склеенном кадре и взятие
        хвоста = расчёт на полной истории. Бэктест и hist_days = 0 — кадр без изменений. Возвращает (кадр, число добавленных строк)."""
        days = int(self.g.get("hist_days") or 0)
        if days <= 0 or self.dp is None:
            return dataframe, 0
        from freqtrade.enums import RunMode
        if self.dp.runmode not in (RunMode.DRY_RUN, RunMode.LIVE):
            return dataframe, 0
        try:
            hist = self.dp.historic_ohlcv(pair, self.timeframe)
        except Exception as e:  # noqa: BLE001 — без истории бот работает, но окна короче: предупреждение в лог
            logger.warning("GRID: история с диска недоступна для %s (%s) — окна 365 дней неполные", pair, e)
            return dataframe, 0
        if hist is None or hist.empty:
            logger.warning("GRID: нет истории на диске для %s — окна 365 дней неполные", pair)
            return dataframe, 0
        first = dataframe["date"].min()
        hist = hist[(hist["date"] < first) & (hist["date"] >= first - pd.Timedelta(days=days))]
        if hist.empty:
            logger.warning("GRID: история на диске %s не доходит до %s — окна 365 дней неполные", pair, first)
            return dataframe, 0
        gap = first - hist["date"].max()
        if gap > pd.Timedelta(seconds=self._tf_sec()):
            logger.warning("GRID: разрыв между историей с диска и live у %s: %s", pair, gap)
        cols = list(OHLCV)
        work = pd.concat([hist[cols], dataframe[cols]], ignore_index=True)
        return work, len(hist)

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        work, n_add = self._extend_history(dataframe, metadata["pair"])
        if n_add == 0:
            return self._indicators(dataframe, metadata)
        work = self._indicators(work, metadata)
        tail = work.iloc[n_add:]
        for c in [c for c in work.columns if c not in OHLCV]:
            dataframe[c] = tail[c].values
        return dataframe

    def _indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Все колонки индикаторов, состояния и сырых сигналов на переданном кадре."""
        ind = gc.build_indicators(dataframe, self.timeframe, self.g)
        for c in ind.columns:
            dataframe[c] = ind[c].values
        state = gc.state_mask(ind, self.g)
        long_m, short_m = gc.entry_masks(dataframe, ind, self.g)
        dataframe["g_state"] = state.values.astype(int)
        dataframe["g_long_raw"] = long_m.values
        dataframe["g_short_raw"] = short_m.values
        if float(self.g.get("va_w_min") or 0.0) > 0:                 # часть 4: ширина области стоимости в ATR сигнального бара
            dataframe["g_vaw"] = ((dataframe["g_vah"] - dataframe["g_val"]) / dataframe["atr14"]).values
        if float(self.g.get("gk_short_min") or 0.0) > 0:             # часть 5: GK-волатильность сигнального бара (та же функция, что у стенда)
            dataframe["g_gk"] = grid_gk.gk_vol(dataframe, int(self.g.get("gk_n") or 30)).values
        if str(self.g.get("h_short") or ""):                         # блок H: признаки правила шорта (vhf28 / htf_age), та же функция, что у стенда
            from analytics.signals import grid_hrule
            hf = grid_hrule.features(dataframe[list(OHLCV)], self.timeframe)
            dataframe["h_ok_s"] = grid_hrule.short_mask(hf, str(self.g["h_short"]))
            dataframe["h_vhf28"], dataframe["h_htf_age"] = hf["vhf28"].values, hf["htf_age"].values
        if int(self.g.get("xf") or 0) > 0:
            dataframe["g_fast"] = mc.ema(dataframe["close"], int(self.g["xf"])).values
        if str(self.g.get("size", "off")) == "natri":
            bpd = mc.bars_per_day(self.timeframe)
            natr = dataframe["atr14"] / dataframe["close"]
            dataframe["natr"] = natr
            natr_days = int(self.g.get("natr_days") or 365)
            dataframe["natr_ref"] = natr.rolling(natr_days * bpd, min_periods=min(90, natr_days) * bpd).median()
        if int(self.g["fund"]):
            rate = self._funding_series(metadata["pair"], dataframe)
            fl, fs = mc.funding_masks(rate)
            dataframe["g_fund_l"] = fl.values
            dataframe["g_fund_s"] = fs.values
        else:
            dataframe["g_fund_l"] = True
            dataframe["g_fund_s"] = True
        return dataframe

    def _funding_series(self, pair: str, dataframe: DataFrame) -> pd.Series:
        """Последняя известная ставка фандинга на момент бара (informative из данных funding_rate; как у MR-Range)."""
        try:
            from freqtrade.enums import CandleType
            fr = self.dp.get_pair_dataframe(pair, "8h", candle_type=CandleType.FUNDING_RATE)
        except Exception as e:  # noqa: BLE001
            logger.warning("GRID: фандинг недоступен для %s (%s) — фильтр отключён", pair, e)
            return pd.Series(float("nan"), index=dataframe.index)
        if fr is None or fr.empty:
            return pd.Series(float("nan"), index=dataframe.index)
        col = "funding_rate" if "funding_rate" in fr.columns else "open"
        s = fr.set_index("date")[col].sort_index()
        return pd.Series(s.reindex(dataframe["date"].values, method="ffill").values, index=dataframe.index)

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe
        ok = dataframe["g_state"].astype(bool)
        if self.g.get("trade_from"):
            ok &= dataframe["date"] >= pd.Timestamp(self.g["trade_from"], tz="UTC")
        vw = float(self.g.get("va_w_min") or 0.0)
        if vw > 0:                                                   # часть 4: NaN ширины — входа нет (как стенд)
            ok &= (dataframe["g_vaw"] >= vw).fillna(False)
        long_m = dataframe["g_long_raw"].astype(bool) & dataframe["g_fund_l"].astype(bool) & ok
        short_m = dataframe["g_short_raw"].astype(bool) & dataframe["g_fund_s"].astype(bool) & ok
        both = long_m & short_m
        long_m &= ~both
        short_m &= ~both
        gks = float(self.g.get("gk_short_min") or 0.0)
        if gks > 0:                                                  # часть 5: после гашения сторон (как стенд); NaN — входа нет
            short_m &= (dataframe["g_gk"] >= gks).fillna(False)
        if str(self.g.get("h_short") or ""):                         # блок H: после гашения сторон (как стенд)
            short_m &= dataframe["h_ok_s"].astype(bool)
        gps, gpl = float(self.g.get("gpos_s") or 0.0), float(self.g.get("gpos_l") or 0.0)
        if gps > 0:                                                  # часть 7, цикл 2: шорт — из верхней части канала (после гашения, как стенд); NaN — входа нет
            short_m &= (dataframe["g_pos"] >= gps).fillna(False)
        if gpl > 0:                                                  # лонг — из нижней части канала
            long_m &= (dataframe["g_pos"] <= 1.0 - gpl).fillna(False)
        sides = self.g["sides"]
        dataframe["enter_long"] = 0
        dataframe["enter_short"] = 0
        if sides in ("both", "long"):
            dataframe.loc[long_m, "enter_long"] = 1
            dataframe.loc[long_m, "enter_tag"] = "GRID_L"
        if sides in ("both", "short"):
            dataframe.loc[short_m, "enter_short"] = 1
            dataframe.loc[short_m, "enter_tag"] = "GRID_S"
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        dataframe["exit_short"] = 0
        return dataframe

    # ------------------------------------------------------------------------------------------
    # Контекст сделки: сигнальный бар первого входа (заморожен) и ноги решётки (из исполненных ордеров)
    # ------------------------------------------------------------------------------------------
    def _ctx(self, pair: str, trade: Trade) -> Optional[Dict]:
        """ATR14, границы, средняя сигнального бара (последний бар строго ДО открытия сделки; lookahead-дисциплина), единица `u`,
        уровни докупок по `level_mode`. Заморожено на сделку → кэш по (пара, время открытия)."""
        key = (pair, pd.Timestamp(trade.open_date_utc))
        hit = self._ctx_cache.get(key)
        if hit is not None:
            return hit
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        i = int(df["date"].searchsorted(key[1], side="left"))      # первый бар с date ≥ open → сигнальный = i − 1
        if i <= 0:
            return None
        row = df.iloc[i - 1]
        vals = [row.get(k) for k in ("atr14", "g_hi", "g_lo", "g_mean")]
        if any(v is None or pd.isna(v) for v in vals) or float(vals[0]) <= 0 or float(vals[1]) <= float(vals[2]):
            return None
        a, hi, lo, mean = (float(v) for v in vals)
        unit = str(self.g["unit"])
        u = a if unit == "atr" else (None if unit == "pct" else (hi - lo) / 2.0)   # pct — 1 % цены первого входа, считается по первой ноге
        ctx = {"a": a, "hi": hi, "lo": lo, "mean": mean, "u": u, "i_sig": i - 1, "levels": None}
        if len(self._ctx_cache) > 5000:                           # предохранитель роста в долгом live
            self._ctx_cache.clear()
        self._ctx_cache[key] = ctx
        return ctx

    def _levels(self, pair: str, trade: Trade, ctx: Dict, p0: float) -> List[float]:
        """Уровни докупок сделки (от ближнего к дальнему) по `level_mode`, внутри коридора сигнального бара; считаются один раз."""
        if ctx["levels"] is not None:
            return ctx["levels"]
        side = -1 if trade.is_short else 1
        a, u = ctx["a"], self._unit(ctx, p0)
        edge = ctx["hi"] if trade.is_short else ctx["lo"]
        mode = str(self.g["level_mode"])
        k_max = int(self.g["max_adds"])
        lv: List[float] = []
        if k_max > 0:
            if mode == "step":
                lv = [p0 - side * float(self.g["step"]) * k * u for k in range(1, k_max + 1)]
            elif mode == "edge":
                lv = [edge + side * float(self.g["edge_tol"]) * a]
            elif mode in ("touch", "swing", "vp"):
                df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
                i = int(ctx["i_sig"])
                if mode == "touch":
                    touches = float(df["g_lo_touches" if side == 1 else "g_hi_touches"].iloc[i])
                    lv = [edge + side * float(self.g["edge_tol"]) * a] if touches >= 2 else []
                elif mode == "swing":
                    lv = gc.add_levels_swing(df, i, int(self.g["n"]), p0, side, 0.5 * a, k_max)
                else:
                    lv = gc.hvn_levels(df, i, int(self.g["n"]), ctx["lo"], a, float(self.g["vp_bin"]), p0, side, 0.5 * a, k_max)
            else:
                raise ValueError(f"grid.level_mode {mode}")
        ctx["levels"] = [x for x in lv if (x - edge) * side >= 0][:k_max]
        return ctx["levels"]

    def _legs(self, trade: Trade) -> List:
        """Открытые ноги решётки — стек исполненных входов за вычетом частичных выходов (LIFO: каждый частичный выход закрывает
        верхнюю докупку). Нога 0 — первый вход. Считается из ордеров сделки (без temp-ключей, устойчиво к рестарту)."""
        stack: List = []
        try:
            orders = trade.select_filled_orders()
        except Exception:  # noqa: BLE001 — расчёт ног не должен ронять бота
            return stack
        for o in orders:
            if o.ft_order_side == trade.entry_side:
                stack.append(o)
            elif o.ft_order_side == trade.exit_side and stack:
                stack.pop()
        return stack

    def _leg_stake(self, order, trade: Trade) -> float:
        """Стейк (маржа) ноги в USDT: стоимость ордера ÷ плечо."""
        return float(order.safe_cost) / max(float(trade.leverage or 1.0), 1.0)

    def _since_entry(self, pair: str, trade: Trade, current_time: datetime) -> Optional[DataFrame]:
        """Закрытые бары ТФ с бара входа включительно (для выходов по закрытию и условий «с момента входа»)."""
        closed = self._closed_df(pair, current_time)
        if closed is None or closed.empty:
            return None
        i0 = int(closed["date"].searchsorted(self._bar_start(trade.open_date_utc), side="left"))
        return closed.iloc[i0:]

    def _cs_hit(self, since: Optional[DataFrame], trade: Trade) -> bool:
        """Было ли событие CUSUM против позиции на закрытых барах с момента входа."""
        if since is None or since.empty:
            return False
        col = "cs_up" if trade.is_short else "cs_dn"
        return bool(since[col].fillna(False).astype(bool).any())

    # ------------------------------------------------------------------------------------------
    # Исполнение: запрет перевхода на баре выхода, дневной бюджет, сайзинг
    # ------------------------------------------------------------------------------------------
    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float, time_in_force: str,
                            current_time: datetime, entry_tag: Optional[str], side: str, **kwargs) -> bool:
        if Trade.get_trades_proxy(pair=pair, is_open=True):
            return True                          # докупка решётки — правила в adjust_trade_position
        if self._day_loss_exceeded(current_time):
            return False
        if not self.g["no_reentry_same_bar"]:
            return True
        signal_bar = self._bar_start(current_time) - timedelta(seconds=self._tf_sec())   # сигнальный бар = бар перед баром входа
        last_exit = self._last_exit_bar.get(pair)
        return not (last_exit is not None and signal_bar <= last_exit)

    def _day_loss_exceeded(self, current_time: datetime) -> bool:
        """Дневной бюджет убытка: реализованный P&L сделок, закрытых с 00:00 UTC текущего дня, ≤ −лимит → первые входы запрещены."""
        lim = float(self.g.get("day_loss_limit") or 0.0)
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
        """Сайзинг `grid.size natri` (ось size MR-Range R+): стейк × clip(natr / natr_ref, 0.5, 2) по сигнальному бару; off — без изменений."""
        if str(self.g.get("size") or "off") != "natri":
            return proposed_stake
        m = 1.0
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is not None and not df.empty and "natr_ref" in df.columns:
            prev = df[df["date"] < current_time]
            if not prev.empty:
                ref, cur = prev["natr_ref"].iloc[-1], prev["natr"].iloc[-1]
                if pd.notna(ref) and pd.notna(cur) and ref > 0 and cur > 0:
                    m = min(2.0, max(0.5, float(cur / ref)))
        stake = proposed_stake * m
        if min_stake is not None:
            stake = max(stake, min_stake)
        return min(stake, max_stake)

    def confirm_trade_exit(self, pair: str, trade: Trade, order_type: str, amount: float, rate: float, time_in_force: str,
                           exit_reason: str, current_time: datetime, **kwargs) -> bool:
        if exit_reason != "partial_exit":
            self._last_exit_bar[pair] = self._bar_start(current_time)
        return True

    # ------------------------------------------------------------------------------------------
    # Решётка: докупки и тейки ног (на open 1h-свечи в бэктесте, каждый цикл в live)
    # ------------------------------------------------------------------------------------------
    def adjust_trade_position(self, trade: Trade, current_time: datetime, current_rate: float, current_profit: float,
                              min_stake: Optional[float], max_stake: float, current_entry_rate: float, current_exit_rate: float,
                              current_entry_profit: float, current_exit_profit: float, **kwargs):
        """1) тейк верхней докупки (частичный выход, LIFO); 2) докупка на следующем уровне решётки (`level_mode`, `add_cond`).
        Повторная докупка запрещена в баре ТФ последнего исполненного ордера (не более одной докупки на бар ТФ)."""
        if trade.has_open_orders:
            return None
        ctx = self._ctx(trade.pair, trade)
        if ctx is None:
            return None
        legs = self._legs(trade)
        if not legs:
            return None
        p0 = float(legs[0].safe_price)
        u = self._unit(ctx, p0)
        unit0 = self._leg_stake(legs[0], trade)
        n_aux = len(legs) - 1
        # 1) тейк верхней докупки
        aux_exit = str(self.g["aux_exit"])
        if n_aux > 0 and aux_exit != "hold":
            top = legs[-1]
            if aux_exit == "prev":
                target = float(legs[-2].safe_price)
            elif aux_exit == "atr":
                target = self._target_price(float(top.safe_price), float(self.g["aux_tp"]) * u, trade)
            else:
                raise ValueError(f"grid.aux_exit {aux_exit}")
            rate = current_exit_rate if current_exit_rate else current_rate
            hit = (rate <= target) if trade.is_short else (rate >= target)
            if hit:
                stake = self._leg_stake(top, trade)
                total = float(trade.stake_amount or 0.0)
                if total > 0 and stake < total:                         # не закрывать всю позицию частичным выходом
                    remaining = total - stake
                    if min_stake is None or remaining >= float(min_stake):
                        return -stake, "grid_take"
        # 2) докупка
        levels = self._levels(trade.pair, trade, ctx, p0)
        if n_aux >= len(levels) or trade.nr_of_successful_entries >= int(self.g["max_entries"]):
            return None
        level = levels[n_aux]
        cond = str(self.g["add_cond"])
        last = getattr(trade, "date_last_filled_utc", None)
        if cond in ("pin", "ppr", "ob", "candle"):
            # подтверждение разворота на уровне решётки: последний закрытый бар ТФ с паттерном (сторона сделки), экстремум которого за 2 бара коснулся уровня;
            # исполнение — первая 1h-свеча после закрытия этого бара (как в стенде)
            closed = self._closed_df(trade.pair, current_time)
            if closed is None or len(closed) < 2:
                return None
            lastbar = closed.iloc[-1]
            if pd.Timestamp(lastbar["date"]) + timedelta(seconds=self._tf_sec()) != self._bar_start(current_time):
                return None                                              # не первая 1h-свеча после закрытия бара ТФ
            if lastbar["date"] < self._bar_start(trade.open_date_utc) + timedelta(seconds=self._tf_sec()):
                return None                                              # бар входа — ещё не докупаем
            col_l, col_s = gc.pattern_columns(cond)
            if not bool(lastbar[col_s if trade.is_short else col_l]):
                return None
            ext = float(closed["high"].iloc[-2:].max()) if trade.is_short else float(closed["low"].iloc[-2:].min())
            if (ext < level) if trade.is_short else (ext > level):
                return None                                              # уровень не касался
            av = float(self.g.get("add_vol") or 0.0)
            if av > 0 and not (pd.notna(lastbar["vol_ratio20"]) and float(lastbar["vol_ratio20"]) >= av):
                return None
            if last is not None and pd.Timestamp(last) >= self._bar_start(current_time):
                return None
            k = n_aux + 1
            stake = unit0 * float(self.g["add_mult"]) ** k
            if min_stake is not None:
                stake = max(stake, float(min_stake))
            return min(stake, max_stake), f"grid_add{k}"
        rate = current_entry_rate if current_entry_rate else current_rate
        hit = (rate >= level) if trade.is_short else (rate <= level)
        if not hit:
            return None
        if last is not None and pd.Timestamp(last) >= self._bar_start(current_time):
            return None                                                  # в баре ТФ последнего ордера не докупаем
        if cond != "always":
            since = self._since_entry(trade.pair, trade, current_time)
            if cond == "vdecay":
                closed = self._closed_df(trade.pair, current_time)
                if closed is None or closed.empty:
                    return None
                q = closed["g_quiet"].iloc[-1]
                if pd.isna(q) or float(q) > float(self.g["quiet_add"]):
                    return None
            elif cond == "cs_ok":
                if self._cs_hit(since, trade):
                    return None
            else:
                raise ValueError(f"grid.add_cond {cond}")
        k = n_aux + 1
        stake = unit0 * float(self.g["add_mult"]) ** k
        if min_stake is not None:
            stake = max(stake, float(min_stake))
        return min(stake, max_stake), f"grid_add{k}"

    # ------------------------------------------------------------------------------------------
    # Стоп и основной выход
    # ------------------------------------------------------------------------------------------
    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime, current_rate: float, current_profit: float,
                        after_fill: bool, **kwargs) -> Optional[float]:
        ctx = self._ctx(pair, trade)
        if ctx is None:
            return None
        sl_mode = str(self.g["sl_mode"])
        if sl_mode == "edge":
            off = float(self.g["sl_off"]) * ctx["a"]
            stop = ctx["hi"] + off if trade.is_short else ctx["lo"] - off
        else:
            legs = trade.select_filled_orders(trade.entry_side)
            p0 = float(legs[0].safe_price) if legs else float(trade.open_rate)
            if sl_mode == "pct":                                      # первый вход ∓ sl % цены (стенд: та же формула; указание пользователя 13.10)
                stop = self._target_price(p0, -float(self.g["sl"]) / 100.0 * p0, trade)
            elif sl_mode == "atr":
                sl_v = float(self.g["sl_short"]) if (trade.is_short and float(self.g.get("sl_short") or 0.0) > 0) else float(self.g["sl"])   # часть 4
                stop = self._target_price(p0, -sl_v * ctx["a"], trade)
            else:
                raise ValueError(f"grid.sl_mode {sl_mode}")
            cap = float(self.g.get("sl_cap") or 0.0)                  # потолок стопа в % цены первого входа (0 = off), как в стенде
            if cap > 0:
                lim = self._target_price(p0, -cap / 100.0 * p0, trade)
                stop = min(stop, lim) if trade.is_short else max(stop, lim)
        # Обычный вызов: отношение от current_rate — freqtrade применяет его к той же цене, абсолютный уровень сохраняется.
        # После исполнения ордера (after_fill) бэктестер 2026.8 применяет наше отношение ДВАЖДЫ: к цене ордера (этот вызов, allow_refresh)
        # и затем к средней цене позиции (`recalc_trade_from_orders` → `adjust_stop_loss(open_rate, pct)`, только ужесточение) — остаётся
        # более жёсткий из двух уровней (дымовой тест 12.10.2026: после докупок стоп уезжал на 0.5–1.7 ATR). Поэтому в бэктесте отношение
        # берём от «жёсткой» из двух цен (лонг — большей, шорт — меньшей): оба применения дают уровень ≤ stop, итог ровно stop.
        # В dry / live после исполнения последним словом остаётся этот вызов с текущей ценой биржи → отношение от current_rate.
        ref = current_rate
        if after_fill and self.dp is not None:
            from freqtrade.enums import RunMode
            if self.dp.runmode in (RunMode.BACKTEST, RunMode.HYPEROPT):
                avg = float(trade.open_rate)
                ref = min(current_rate, avg) if trade.is_short else max(current_rate, avg)
        return stoploss_from_absolute(stop, ref, is_short=trade.is_short, leverage=trade.leverage)

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float, current_profit: float, **kwargs):
        since = self._since_entry(pair, trade, current_time)
        if since is None or since.empty:
            return None
        k = len(since)                       # число закрытых баров ТФ с бара входа включительно
        last = since.iloc[-1]
        ctx = self._ctx(pair, trade)
        if ctx is None:
            return None
        side = -1 if trade.is_short else 1
        mode = str(self.g["base_exit"])
        legs = trade.select_filled_orders(trade.entry_side)
        p0 = float(legs[0].safe_price) if legs else float(trade.open_rate)
        tp = float(self.g["base_tp"]) * self._unit(ctx, p0)
        k_atr = float(self.g.get("base_tp_atr") or 0.0)                  # часть 4: цель «средняя ± k·ATR сигнального бара» (как стенд)
        if trade.is_short and float(self.g.get("base_tp_atr_short", -99.0)) > -90:
            k_atr = float(self.g["base_tp_atr_short"])
        if k_atr != 0.0:
            tp += k_atr * ctx["a"]
        # 1) цель
        if mode in ("mean", "ema3"):
            mean = ctx["mean"] if int(self.g["mid_frozen"]) else last["g_mean"]
            target = self._target_price(float(mean), tp, trade) if pd.notna(mean) else None
        elif mode == "atr":
            target = self._target_price(p0, tp, trade)
        else:
            raise ValueError(f"grid.base_exit {mode}")
        xv = last["g_fast"] if (int(self.g.get("xf") or 0) > 0 and "g_fast" in last.index) else last["close"]
        if target is not None and pd.notna(xv) and side * (float(xv) - target) >= 0:
            return "mean" if mode != "atr" else "tp"
        # 2) старт тренда против позиции (детекторы v3) и ранний структурный выход по CUSUM
        rex = str(self.g.get("regime_exit") or "off")
        if rex != "off":
            toks = [t for t in rex.split("+") if t]
            pref = "on_up_" if trade.is_short else "on_dn_"
            for t in toks:
                col = f"{pref}{t}"
                if col in since.columns and bool(since[col].fillna(False).astype(bool).any()):
                    return "onset"
        if int(self.g["cs_exit"]) and self._cs_hit(since, trade):
            return "cusum"
        # 3) слом края по закрытию
        if int(self.g["break_exit"]):
            edge = ctx["hi"] if trade.is_short else ctx["lo"]
            c = last["close"]
            if pd.notna(c) and side * (float(c) - edge) < 0:
                return "break"
        # 4) режим
        ex_adx = float(self.g.get("exit_adx") or 0.0)
        if ex_adx > 0 and pd.notna(last["adx14"]) and float(last["adx14"]) >= ex_adx:
            return "regime"
        hb = self._hb_bars()
        # 5) тайм-стоп
        if int(self.g["ts"]) and hb > 0 and k == max(1, hb // 2):
            c = last["close"]
            if pd.notna(c) and side * (float(c) - p0) <= 0:
                return "ts"
        # 6) барьер
        if hb > 0 and k >= hb:
            return "time"
        return None
