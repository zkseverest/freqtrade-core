"""
MACrossBaseline_2h — база линии MACross на 2h БЕЗ ML. ОТДЕЛЬНЫЙ файл (решение пользователя
05.09.2026), полная копия `strategies_macross/MACrossBaseline_4h.py` в состоянии после
ТФ-параметризации 04.09 (`_tf_sec`, журнал §2). До этого класс был наследником 4h-версии;
поведение обязано совпадать с ним бит-в-бит — проверяется регрессией (журнал §21).

Отличия от 4h: `timeframe = "2h"`, `max_bars` 48 (4 суток), `runner_cap_bars` 180 (15 суток).
Прогрев: для конструкций с `vol_state` / `dtrend_gate` / недельным сайзингом задавать
`"startup_candle_count": 2400` (потолок freqtrade для 2h — 2494; §17).
Каталог `strategies_macross2h/` самодостаточен: свои `vol_state`, `signals/`.

── оригинальный докстринг 4h-базы ──
MACrossBaseline_4h — базовая стратегия линии MACross БЕЗ машинного обучения.

Назначение: контрольная точка части B программы. Всё, что делает ML-версия сверх этого —
фильтрация сигналов. Без этих цифр сравнивать ML не с чем.

Логика (1:1 с меткой T40 `analytics/target_lab/targets/ma_cross_outcome.py`):
  вход   — пересечение EMA10 × EMA50 на закрытом баре; лонг при пересечении снизу вверх,
           шорт — сверху вниз; исполнение на открытии следующего бара
  стоп   — 1.5 × ATR14, зафиксированный на баре сигнала
  тейк   — 3.0 × ATR14 (RR 2:1)
  время  — принудительный выход через 24 бара (4 суток)

Источник истины паттерна — `signals/_ma_cross_core.py` (копия лабораторного модуля).
Формулы средних здесь не дублируются.

⚠️ Реализм исполнения: стоп в бэктесте freqtrade проверяется по low/high бара (внутрибарно),
тейк через `custom_exit` — по закрытию бара. Для внутрибарного тейка прогонять
с `--timeframe-detail 1h`. Разница между двумя режимами фиксируется в журнале.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd
import pandas_ta as ta
from pandas import DataFrame

from freqtrade.exchange import timeframe_to_prev_date, timeframe_to_seconds
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, stoploss_from_absolute

sys.path.insert(0, os.path.dirname(__file__))
from signals._ma_cross_core import (  # noqa: E402
    atr as ma_atr,
    cross_dir,
    moving_average,
    primary_params,
)
import vol_state  # noqa: E402  — флаги `macross.vol_state` / `macross.regime` (ветка XLM VolState)
import exit_maturn  # noqa: E402  — выход по слому быстрой EMA после доли тейка (`macross.maturn`, 25.09.2026)
import exit_regime  # noqa: E402  — тейк по режиму недельного тренда (`macross.exit_regime`, MLExit v3 §11.3, 26.09.2026)
import exit_cross  # noqa: E402  — выход по пересечению EMA (`macross.exit_cross`, MLExit v4 §12.2, 27.09.2026; у базы — xexit / плацебо)
import exit_supertrend  # noqa: E402  — выход по супертренду (`macross.st`, порт zst3 → pf2st 26.10.2026, фабрика ST Pairs); без секции — бит-в-бит


class MACrossBaseline_2h(IStrategy):
    """Крест скользящих средних с ATR-барьерами. Без ML."""

    INTERFACE_VERSION = 3
    timeframe = "2h"
    can_short = True

    # выходы полностью управляются кодом стратегии
    minimal_roi = {"0": 100.0}
    stoploss = -0.99                 # аварийный предохранитель, рабочий стоп — custom_stoploss
    use_custom_stoploss = True
    trailing_stop = False

    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    # 250 баров прогрева: фильтры матрицы M1b опираются на EMA200 и rolling-окна 200.
    # Единая величина для ВСЕХ прогонов линии — иначе строки матрицы считаются на разных
    # отрезках и несравнимы (стоимость: бэктест стартует ~2023-02-12 вместо 2023-01-21).
    startup_candle_count: int = 250

    # ── параметры каркаса (совпадают с параметрами метки T40) ──────────────
    sl_mult: float = 1.5             # стоп в ATR14
    tp_mult: float = 3.0             # тейк в ATR14
    max_bars: int = 48               # временной барьер, свечей 2h (48 = 4 суток; версии h8 таблицы §0 → 96)
    # ── оси фабрики v2 (07.09.2026, бриф MACross2h_v2 §7 E1); дефолты = поведение бит-в-бит прежнее ──
    sides: str = "both"              # стороны входа: both | long | short (линейка L2d)
    dir_filter_tf: str = ""          # фильтр направления старшего тренда: "" | "w" (неделя) | "d" (день) (L2c)
    dir_filter_mode: str = "along"   # along = только по тренду старшего ТФ; against = только против
    atr_period: int = 14             # период ATR барьеров (L1); 14 = как было
    time_filter_weekdays: tuple = () # разрешённые дни недели свечи сигнала (0 = пн); пусто = все (L2e)
    time_filter_hours: tuple = ()    # разрешённые часы UTC свечи сигнала; пусто = все (L2e)
    exit_on_reverse_cross: bool = False  # выход по обратному кресту на закрытой свече (L5)
    # выход по слому быстрой EMA после доли тейка (`macross.maturn`, 25.09.2026; модуль exit_maturn);
    # {} — выключено (заполняется в bot_start)
    maturn: dict = {}
    leverage_value: float = 3.0      # плечо (задано пользователем)

    # ── runner-выходы по закрытым свечам — порт из ML-движка (ETH Ч2 §4.24) ──
    # "" = выключено (родные тейк+тайм-барьер) · "th" = держать пока тренд жив ·
    # "trailc" = трейл по закрытиям · "both" = гибрид (лучший на ETH).
    # Тейк-ордер и тайм-барьер заменяются конструкцией; родной SL живёт.
    runner_mode: str = ""
    runner_trail_atr: float = 3.0    # откат закрытия от закрытого пика, ATR
    runner_cap_bars: int = 180       # потолок удержания взведённой позиции, свечей (15 суток, как 90 на 4h)

    # ── конструкции выходов (VolZone §6, 2026-08-28): все по умолчанию ВЫКЛ ──
    # Без флагов поведение движка бит-в-бит прежнее. 1R = дистанция стопа (sl_mult·ATR14 входа).
    # Триггеры — по ЗАКРЫТЫМ барам (пик closed-баров сделки), рестарт-безопасно, без внутрибарного
    # заглядывания; исполнение — на текущем баре.
    exit_be_r: float = 0.0           # брейк-ивен: пик ≥ N·R → стоп переносится на цену входа (0 = выкл)
    exit_ts_bars: int = 0            # тайм-стоп: возраст ≥ K баров И цена не в плюсе → выход (0 = выкл)
    # Трек ZEC (задание пользователя 10.09.2026): выход по N подряд ЗАКРЫТЫМ свечам против позиции
    # (для лонга close < open, для шорта close > open). 0 = выкл, поведение бит-в-бит прежнее.
    # Работает и с родными выходами, и с runner-конструкциями; выход помечается `n_against`.
    exit_n_against: int = 0
    exit_pt_frac: float = 0.0        # частичный тейк: доля позиции, закрываемая на триггере (0 = выкл)
    exit_pt_r: float = 1.0           # триггер частичного тейка, в R
    # ── интракоридор (порт из MACrossFreqAI_4h §16 SixPairs; секция `macross.intra`) ──
    # дефолт ВЫКЛ — поведение бит-в-бит; с exit_pt_frac НЕ сочетается (intra приоритетна)
    intra_enabled: bool = False
    intra_pullback_atr: float = 0.5   # откат k·ATR от ПЕРВОГО входа → доп. вход
    intra_target_atr: float = 1.5     # цель m·ATR от цены доп. входа → частичный выход
    intra_trigger: str = "closed_bar" # "closed_bar" | "rate" (1h-исполнение при timeframe_detail)
    # ⚠️ position_adjustment_enable НЕ включаем в классе: сам флаг меняет цикл бэктеста
    # (регрессия 2026-08-28: 195/+391.0 против эталона 194/+395.0 при adjust=None).
    # Для частичного тейка включать ТОЛЬКО в конфиге: "position_adjustment_enable": true

    # Отрисовка средних на графике сделок (FreqUI). Имена колонок фиксированные —
    # периоды берутся из конфига в populate_indicators, plot_config статичен.
    plot_config = {
        "main_plot": {
            "ema_short": {"color": "#f0a30a"},
            "ema_long": {"color": "#3b78e7"},
        },
    }

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: Optional[str],
                 side: str, **kwargs) -> float:
        """Фиксированное плечо линии; портфельный бот — пер-парное `macross_pairs[пара].leverage`, если задано.

        Пер-парное плечо (21.10.2026, решение пользователя: ноги OP в bot47–49 с разным плечом в одном боте) читается
        напрямую из `macross_pairs[пара]`, мимо правила «ключ общей секции выигрывает»: общее `macross.leverage` есть
        у всех портфельных ботов. Без пер-парного ключа — общее значение, поведение бит-в-бит прежнее.
        Стоп и докупка берут плечо самой сделки (`trade.leverage`), ставка — маржа, от плеча не зависит.
        """
        pp = ((self.config or {}).get("macross_pairs", {}) or {}).get(pair, {}) or {}
        return min(float(pp.get("leverage", self.leverage_value)), max_leverage)

    @property
    def _tf_sec(self) -> int:
        """Длительность бара в секундах — из `self.timeframe`.

        Введено 2026-09-04 (ветка MACross-2H): возраст сделки и тайм-барьер считались через
        хардкод `4 * 3600`, что на другом ТФ давало неверное число баров. При timeframe="4h"
        значение равно 14400 — поведение 4h-линии бит-в-бит прежнее.
        """
        return timeframe_to_seconds(self.timeframe)

    def bot_start(self, **kwargs) -> None:
        """Параметры барьеров из секции `macross` конфига (для матрицы M1)."""
        cfg = (self.config or {}).get("macross", {})
        # копия _lev (15.10.2026, решение пользователя: портфели при плече 5 / 10): плечо из `macross.leverage`, без ключа — 3.0 (бит-в-бит с исходным движком)
        self.leverage_value = float(cfg.get("leverage", self.leverage_value))
        self.sl_mult = float(cfg.get("sl_mult", self.sl_mult))
        self.tp_mult = float(cfg.get("tp_mult", self.tp_mult))
        self.max_bars = int(cfg.get("max_bars", self.max_bars))
        # §27.12 (14.09.2026): `trade_from` — запрет входов раньше даты (прогон с прогревом,
        # сделки строго годовые). Ключ конфига, иначе переменная окружения MACROSS_TRADE_FROM
        # (ставит оркестратор). Пусто — без ограничения, бит-в-бит.
        tf = cfg.get("trade_from") or os.environ.get("MACROSS_TRADE_FROM") or ""
        self.trade_from = pd.Timestamp(str(tf), tz="UTC") if tf else None
        if self.trade_from is not None:
            import logging
            logging.getLogger(__name__).info(f"MACross стенд: trade_from={self.trade_from}")
        self.runner_mode = str(cfg.get("runner_mode", self.runner_mode))
        self.runner_trail_atr = float(cfg.get("runner_trail_atr", self.runner_trail_atr))
        self.runner_cap_bars = int(cfg.get("runner_cap_bars", self.runner_cap_bars))
        self.exit_be_r = float(cfg.get("exit_be_r", self.exit_be_r))
        self.exit_ts_bars = int(cfg.get("exit_ts_bars", self.exit_ts_bars))
        self.exit_n_against = int(cfg.get("exit_n_against", self.exit_n_against))
        self.exit_pt_frac = float(cfg.get("exit_pt_frac", self.exit_pt_frac))
        self.exit_pt_r = float(cfg.get("exit_pt_r", self.exit_pt_r))
        intra = cfg.get("intra", {}) or {}
        self.intra_enabled = bool(intra.get("enabled", False))
        self.intra_pullback_atr = float(intra.get("pullback_atr", self.intra_pullback_atr))
        self.intra_target_atr = float(intra.get("target_atr", self.intra_target_atr))
        self.intra_trigger = str(intra.get("trigger", self.intra_trigger))
        # оси фабрики v2 (E1)
        self.sides = str(cfg.get("sides", self.sides))
        dfl = cfg.get("dir_filter", {}) or {}
        self.dir_filter_tf = str(dfl.get("tf", self.dir_filter_tf))
        self.dir_filter_mode = str(dfl.get("mode", self.dir_filter_mode))
        self.atr_period = int(cfg.get("atr_period", self.atr_period))
        tfl = cfg.get("time_filter", {}) or {}
        self.time_filter_weekdays = tuple(int(x) for x in (tfl.get("weekdays") or []))
        self.time_filter_hours = tuple(int(x) for x in (tfl.get("hours") or []))
        self.exit_on_reverse_cross = bool(cfg.get("exit_on_reverse_cross", self.exit_on_reverse_cross))
        # выход по слому быстрой EMA после доли тейка (`macross.maturn`, задание 25.09.2026);
        # без секции — {} и поведение бит-в-бит прежнее (глобальный ключ, пер-парных нет)
        self.maturn = exit_maturn.cfg_maturn(self.config)
        if self.maturn:
            import logging
            logging.getLogger(__name__).info(f"MACross maturn: {self.maturn}")
        # тейк по режиму недельного тренда (`macross.exit_regime`, MLExit v3 §11.3); без секции — {} (бит-в-бит)
        self.xreg = exit_regime.cfg_exit_regime(self.config)
        if self.xreg:
            import logging
            logging.getLogger(__name__).info(f"MACross exit_regime: {self.xreg}")
        # выход по пересечению EMA (`macross.exit_cross`, MLExit v4 §12.2): у базы нет ML — только xexit и плацебо-выход
        self.xcr = exit_cross.cfg_exit_cross(self.config)
        if self.xcr:
            if self.xcr["mode"] not in ("xexit", "placebo") or self.xcr["pmode"] != "exit" or self.xcr.get("resume"):
                raise ValueError(f"MACrossBaseline_2h: exit_cross поддерживает только xexit / placebo exit, получено {self.xcr}")
            import logging
            logging.getLogger(__name__).info(f"MACross exit_cross: {self.xcr}")
        # выход по супертренду (`macross.st`, фабрика ST Pairs 26.10.2026): без секции {} — модуль не вызывается
        self.st = exit_supertrend.cfg_st(self.config)
        if self.st:
            import logging
            logging.getLogger(__name__).info(f"MACross st: {self.st}")
        # пер-парный слой (S5 фабрики ST Pairs, 27.10.2026): `macross_pairs[пара].st`; общая `macross.st` выигрывает (правило pf2)
        self._st_cache: dict = {}
        for key, pp in (((self.config or {}).get("macross_pairs", {}) or {}).items()):
            if (pp or {}).get("st") and not self.st:
                import logging
                logging.getLogger(__name__).info(f"MACross st [{key}]: {self._st_of(key)}")
        if self.sides not in ("both", "long", "short"):
            raise ValueError(f"macross.sides: ожидается both|long|short, получено {self.sides!r}")
        if self.dir_filter_tf not in ("", "w", "d") or self.dir_filter_mode not in ("along", "against"):
            raise ValueError(f"macross.dir_filter: tf w|d, mode along|against, получено {dfl!r}")
        # портфельный бот (порт резолвера из MACrossBaseline_4h 08.09; 2h — 15.09.2026): кэши пер-парных параметров
        self._bp_cache: dict = {}
        self._eff_cache: dict = {}
        for key, pp in (((self.config or {}).get("macross_pairs", {}) or {}).items()):
            if str(pp.get("sides", "both")) not in ("both", "long", "short"):
                raise ValueError(f"macross_pairs[{key}].sides: ожидается both|long|short")

    def _st_of(self, pair: Optional[str]) -> dict:
        """Слой супертренда ноги (S5 фабрики ST Pairs, 27.10.2026): общая `macross.st` → `macross_pairs[пара].st` → {} (выключен).

        Приоритет как у `_bp`: секция общей `macross` выигрывает. Без пер-парных `st` — прежнее поведение pf2st бит-в-бит."""
        if getattr(self, "st", None):
            return self.st
        key = pair or ""
        cache = getattr(self, "_st_cache", None)
        if cache is None:
            self._st_cache = cache = {}
        if key not in cache:
            pp = ((self.config or {}).get("macross_pairs", {}) or {}).get(key, {}) or {}
            cache[key] = exit_supertrend.cfg_st({"macross": {"st": pp.get("st")}})
        return cache[key]

    def _bp(self, pair: Optional[str]) -> "SimpleNamespace":
        """Пер-парные параметры КОНСТРУКЦИИ (портфельный бот; порт из 4h-движка 08.09.2026).

        Приоритет как у `_ma_params`: ключ в глобальной секции `macross` → `macross_pairs[пара]` →
        значение после `bot_start` (= `macross` либо дефолт класса). Вложенные секции `intra`,
        `time_filter`, `dir_filter` разрешаются целиком на уровне секции. Без `macross_pairs`
        возвращаются глобальные значения — поведение прежних конфигов бит-в-бит.
        Новый ключ `stake_mult` (дефолт 1.0) — множитель стейка пары (риск-паритет портфеля §28)."""
        key = pair or ""
        cache = getattr(self, "_bp_cache", None)
        if cache is None:
            self._bp_cache = cache = {}
        cached = cache.get(key)
        if cached is not None:
            return cached
        cfg = (self.config or {}).get("macross", {})
        pp = ((self.config or {}).get("macross_pairs", {}) or {}).get(key, {})

        def pick(name: str, conv, glob):
            return glob if name in cfg else conv(pp.get(name, glob))

        ns = SimpleNamespace(
            sl_mult=pick("sl_mult", float, self.sl_mult),
            tp_mult=pick("tp_mult", float, self.tp_mult),
            max_bars=pick("max_bars", int, self.max_bars),
            runner_mode=pick("runner_mode", str, self.runner_mode),
            runner_trail_atr=pick("runner_trail_atr", float, self.runner_trail_atr),
            runner_cap_bars=pick("runner_cap_bars", int, self.runner_cap_bars),
            exit_be_r=pick("exit_be_r", float, self.exit_be_r),
            exit_ts_bars=pick("exit_ts_bars", int, self.exit_ts_bars),
            exit_n_against=pick("exit_n_against", int, self.exit_n_against),
            exit_pt_frac=pick("exit_pt_frac", float, self.exit_pt_frac),
            exit_pt_r=pick("exit_pt_r", float, self.exit_pt_r),
            sides=pick("sides", str, self.sides),
            atr_period=pick("atr_period", int, self.atr_period),
            exit_on_reverse_cross=pick("exit_on_reverse_cross", bool, self.exit_on_reverse_cross),
            stake_mult=pick("stake_mult", float, 1.0),
        )
        if "intra" in cfg or "intra" not in pp:
            ns.intra_enabled, ns.intra_pullback_atr = self.intra_enabled, self.intra_pullback_atr
            ns.intra_target_atr, ns.intra_trigger = self.intra_target_atr, self.intra_trigger
        else:
            ip = pp.get("intra", {}) or {}
            ns.intra_enabled = bool(ip.get("enabled", False))
            ns.intra_pullback_atr = float(ip.get("pullback_atr", self.intra_pullback_atr))
            ns.intra_target_atr = float(ip.get("target_atr", self.intra_target_atr))
            ns.intra_trigger = str(ip.get("trigger", self.intra_trigger))
        if "time_filter" in cfg or "time_filter" not in pp:
            ns.time_filter_weekdays, ns.time_filter_hours = self.time_filter_weekdays, self.time_filter_hours
        else:
            tfl = pp.get("time_filter", {}) or {}
            ns.time_filter_weekdays = tuple(int(x) for x in (tfl.get("weekdays") or []))
            ns.time_filter_hours = tuple(int(x) for x in (tfl.get("hours") or []))
        if "dir_filter" in cfg or "dir_filter" not in pp:
            ns.dir_filter_tf, ns.dir_filter_mode = self.dir_filter_tf, self.dir_filter_mode
        else:
            dfl = pp.get("dir_filter", {}) or {}
            ns.dir_filter_tf, ns.dir_filter_mode = str(dfl.get("tf", "")), str(dfl.get("mode", "along"))
        cache[key] = ns
        return ns

    def _eff_config(self, pair: Optional[str]) -> dict:
        """Эффективный конфиг для `vol_state`: секция `macross` дополняется пер-парными ключами
        `macross_pairs[пара]` (sizing / dtrend_gate / vol_state / regime и пр.) с тем же приоритетом —
        ключи глобальной секции выигрывают. Без `macross_pairs` возвращается исходный конфиг (бит-в-бит)."""
        key = pair or ""
        cache = getattr(self, "_eff_cache", None)
        if cache is None:
            self._eff_cache = cache = {}
        cached = cache.get(key)
        if cached is not None:
            return cached
        pp = ((self.config or {}).get("macross_pairs", {}) or {}).get(key, {})
        if not pp:
            eff = self.config
        else:
            cfg = (self.config or {}).get("macross", {})
            merged = {**cfg, **{k: v for k, v in pp.items() if k not in cfg and k not in ("short", "long", "kind")}}
            eff = {**(self.config or {}), "macross": merged}
        cache[key] = eff
        return eff

    @staticmethod
    def _htf_sign(dataframe: DataFrame, tf: str) -> pd.Series:
        """Знак EMA5−EMA20 старшего ТФ по закрытиям ПРЕДЫДУЩЕГО закрытого периода (неделя `w`
        или день `d`), растянутый на свечи; без заглядывания — как `vol_state.add_wtrend`.
        Значение периода P доступно свечам периода P+1 (сдвиг на один период)."""
        per = dataframe["date"].dt.to_period("W" if tf == "w" else "D")
        pclose = dataframe.groupby(per)["close"].last()
        sgn = np.sign(pclose.ewm(span=5, adjust=False).mean() - pclose.ewm(span=20, adjust=False).mean())
        return pd.Series(per.map(sgn.shift(1)).astype(float).to_numpy(), index=dataframe.index)

    def _ma_params(self, pair: Optional[str] = None) -> tuple[int, int, str]:
        """
        Параметры средних. Приоритет: секция `macross` конфига → `macross_pairs[пара]` →
        `PRIMARY`.

        `macross` — для батчей (один движок, разные конфиги, без копий стратегии).
        `macross_pairs` — для ВЬЮЕРА (2026-08-19): его конфиг один на все пары, а кресты
        у пар разные; без пер-парной карты график рисовал дефолт 10/50 при входах по 5/20.
        """
        cfg = (self.config or {}).get("macross", {})
        per_pair = ((self.config or {}).get("macross_pairs", {}) or {}).get(pair or "", {})
        short_p, long_p, kind = primary_params()
        return (int(cfg.get("short", per_pair.get("short", short_p))),
                int(cfg.get("long", per_pair.get("long", long_p))),
                str(cfg.get("kind", per_pair.get("kind", kind))))

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Средние, ATR, направление пересечения и величины для фильтров матрицы M1b."""
        if dataframe.empty:
            return dataframe
        short_p, long_p, kind = self._ma_params(metadata.get("pair"))
        bp, eff = self._bp(metadata.get("pair")), self._eff_config(metadata.get("pair"))
        c = dataframe["close"]
        atr = ma_atr(dataframe, bp.atr_period)     # v2 L1: период ATR барьеров (дефолт 14 — как было)
        dataframe["atr"] = atr
        dataframe["cross_dir"] = cross_dir(dataframe, short_p, long_p, kind)
        # сами средние — в датафрейм, иначе FreqUI нечего рисовать (plot_config выше)
        dataframe["ema_short"] = moving_average(c, short_p, kind)
        dataframe["ema_long"] = moving_average(c, long_p, kind)
        if getattr(self, "xcr", None):              # MLExit v6: EMA N / EMA a, b событий выхода (без событий v6 — no-op)
            dataframe = exit_cross.add_columns(dataframe, self.xcr)
        st_p = self._st_of(metadata.get("pair"))
        if st_p:                                    # выход по супертренду (`macross.st` / пер-парный): колонки st_dir (+ st_dir_tv / st_line_tv)
            dataframe = exit_supertrend.add_columns(dataframe, st_p)

        # ── величины для ручных фильтров (только прошлые и текущий бары) ────
        adx = ta.adx(dataframe["high"], dataframe["low"], c, length=14)
        dataframe["adx14"] = adx.iloc[:, 0] if adx is not None and not adx.empty else 0.0

        ema200 = c.ewm(span=200, adjust=False).mean()
        dataframe["ema200_slope"] = ema200 - ema200.shift(20)

        # Сила креста = СКОРОСТЬ прохождения средних друг через друга, |Δdist| в ATR.
        # ⚠️ Брать сам |dist| нельзя: на баре пересечения расхождение средних равно нулю
        # по построению, поэтому условие «|dist| выше своей медианы» не выполняется никогда
        # (проверено прогоном M1b-R3: 0 сделок). Меру силы несёт приращение, а не уровень.
        spread_ma = (moving_average(c, short_p, kind) - moving_average(c, long_p, kind))
        dataframe["dist_atr"] = (spread_ma / atr.replace(0, np.nan)).abs()
        cross_speed = (spread_ma.diff() / atr.replace(0, np.nan)).abs()
        dataframe["cross_speed"] = cross_speed
        dataframe["speed_med200"] = cross_speed.rolling(200, min_periods=100).median()

        # частота крестов = прокси пилы
        is_cross = (dataframe["cross_dir"] != 0).astype(float)
        dataframe["ncross50"] = is_cross.rolling(50).sum()
        dataframe["ncross_med"] = dataframe["ncross50"].rolling(200, min_periods=100).median()

        # Kaufman Efficiency Ratio: направленность рынка против шума
        net = (c - c.shift(20)).abs()
        path = c.diff().abs().rolling(20).sum().replace(0, np.nan)
        dataframe["eff20"] = (net / path).clip(0.0, 1.0)

        # Перцентиль волатильности — фильтр R7. Мотивация из разбора метки T40 (журнал §3.2):
        # тейк 3×ATR требует большего хода, чем стоп 1.5×ATR, поэтому в нижнем квартиле
        # волатильности кресты систематически не доходят до тейка (средний исход −0.16R
        # против +0.23…+0.41R в остальных квартилях).
        dataframe["vol_pct200"] = (atr / c).rolling(200, min_periods=100).rank(pct=True)
        # состояние рынка (ветка XLM VolState): только при включённых флагах конфига.
        # ⚠️ Окно `vol_rank` = 365 дней > прогрев 250 баров: для базы с флагом задавать в
        # конфиге `"startup_candle_count": 2300` (vol_state.STARTUP_BARS), иначе ранг NaN/усечён.
        dataframe = vol_state.add_vol_rank(dataframe, eff)
        dataframe = vol_state.add_regime(dataframe, eff)
        dataframe = vol_state.add_wtrend(dataframe, eff)
        if getattr(self, "xreg", None):                # MLExit v3: режим недельного тренда для правила тейка
            dataframe = exit_regime.ensure_wtrend(dataframe)
        dataframe = vol_state.add_dtrend(dataframe, eff)
        if bp.dir_filter_tf:                         # v2 L2c: знак старшего тренда (только при флаге)
            dataframe["htf_sign"] = self._htf_sign(dataframe, bp.dir_filter_tf)
        return dataframe

    def _entry_filter(self, dataframe: DataFrame) -> pd.Series:
        """
        Ручной фильтр входа из матрицы M1b. Задаётся ключом `macross.filter` в конфиге,
        составные фильтры — через `+` (например `adx20+ema200`).

        Все компоненты используют только закрытые бары. `none` — вход по голому кресту.
        """
        spec = str((self.config or {}).get("macross", {}).get("filter", "none")).strip()
        mask = pd.Series(True, index=dataframe.index)
        if spec in ("", "none"):
            return mask
        cd = dataframe["cross_dir"]
        for part in spec.split("+"):
            key = part.strip()
            if key == "adx20":                       # R1: тренд не мёртвый
                cond = dataframe["adx14"] > 20
            elif key == "adx25":                     # R1': более жёсткий порог
                cond = dataframe["adx14"] > 25
            elif key == "ema200":                    # R2: согласие со старшим трендом
                cond = np.sign(dataframe["ema200_slope"]) == np.sign(cd)
            elif key == "distmed":                   # R3: крест уверенный, не касательный
                cond = dataframe["cross_speed"] > dataframe["speed_med200"]
            elif key == "nochop":                    # R4: не пила
                cond = dataframe["ncross50"] <= dataframe["ncross_med"]
            elif key == "eff30":                     # R5: рынок направленный
                cond = dataframe["eff20"] > 0.30
            elif key == "vol25":                     # R7: не входить в нижнем квартиле волы
                cond = dataframe["vol_pct200"] > 0.25
            elif key == "vol40":                     # R7': более жёсткий отсев штиля
                cond = dataframe["vol_pct200"] > 0.40
            elif key == "volband":                   # R9: СРЕДНЯЯ зона волатильности
                # Гипотеза пользователя: высокая вола случайно выносит и на тейк, и на стоп;
                # низкая при направленном движении чаще доводит до тейка; максимум — в середине.
                # Границы 0.25/0.75 заданы АПРИОРИ (межквартильный размах), не подбирались.
                cond = (dataframe["vol_pct200"] > 0.25) & (dataframe["vol_pct200"] < 0.75)
            elif key == "volband2":                  # R9': более узкая середина
                cond = (dataframe["vol_pct200"] > 0.20) & (dataframe["vol_pct200"] < 0.60)
            else:
                raise ValueError(f"неизвестный фильтр M1b: {key}")
            mask &= cond.fillna(False)
        return mask

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Вход по направлению пересечения, при выполнении ручного фильтра (если задан)."""
        if dataframe.empty:
            return dataframe
        bp, eff = self._bp(metadata.get("pair")), self._eff_config(metadata.get("pair"))
        ok = dataframe["atr"].notna() & (dataframe["atr"] > 0) & self._entry_filter(dataframe)
        if getattr(self, "trade_from", None) is not None:   # §27.12: прогрев без сделок до даты
            ok &= dataframe["date"] >= self.trade_from
        # гейт по состоянию рынка (флаги `vol_state` / `regime`): без флагов маски = True
        long_ok, short_ok = vol_state.entry_gate(dataframe, eff)
        # ── оси фабрики v2 (без флагов маски не меняются — бит-в-бит) ──
        if bp.sides == "long":                       # L2d: только лонги
            short_ok = pd.Series(False, index=dataframe.index)
        elif bp.sides == "short":                    # L2d: только шорты
            long_ok = pd.Series(False, index=dataframe.index)
        if bp.dir_filter_tf:                         # L2c: направление старшего тренда
            s = dataframe["htf_sign"]
            if bp.dir_filter_mode == "along":
                long_ok, short_ok = long_ok & (s > 0), short_ok & (s < 0)
            else:
                long_ok, short_ok = long_ok & (s < 0), short_ok & (s > 0)
        if bp.time_filter_weekdays or bp.time_filter_hours:   # L2e: разрешённые дни/часы свечи сигнала
            tmask = pd.Series(True, index=dataframe.index)
            if bp.time_filter_weekdays:
                tmask &= dataframe["date"].dt.weekday.isin(bp.time_filter_weekdays)
            if bp.time_filter_hours:
                tmask &= dataframe["date"].dt.hour.isin(bp.time_filter_hours)
            ok = ok & tmask
        ev = dataframe["cross_dir"] != 0
        state_ok = np.where(dataframe["cross_dir"] > 0, long_ok, short_ok)
        vol_state.log_signals(dataframe, eff, None, ev & ~state_ok, "base")
        dataframe.loc[ok & long_ok & (dataframe["cross_dir"] > 0), ["enter_long", "enter_tag"]] = (1, "cross_up")
        dataframe.loc[ok & short_ok & (dataframe["cross_dir"] < 0), ["enter_short", "enter_tag"]] = (1, "cross_dn")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Выходов по сигналу нет — только барьеры (см. custom_exit / custom_stoploss)."""
        return dataframe

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float,
                            time_in_force: str, current_time: datetime,
                            entry_tag: Optional[str], side: str, **kwargs) -> bool:
        """
        Запрет входа на том же баре, где закрылась предыдущая сделка пары.

        Мотив (указание пользователя, 2026-08-19): в бэктесте freqtrade выход и новый
        вход исполняются в пределах одного бара по ценам этого бара — в реале успеть
        выйти и перезайти по таким ценам маловероятно. Реалистичный каркас: новый вход
        не раньше СЛЕДУЮЩЕГО бара после выхода.

        Отключается ключом `macross.no_reentry_same_bar: false` (по умолчанию ВКЛЮЧЕН —
        прогоны до 2026-08-19 шли БЕЗ запрета, при сравнении учитывать).
        """
        if not self._signal_fresh(pair, current_time):
            return False
        if not bool((self.config or {}).get("macross", {}).get("no_reentry_same_bar", True)):
            return True
        bar_start = timeframe_to_prev_date(self.timeframe, current_time)
        closed = Trade.get_trades_proxy(pair=pair, is_open=False)
        last_close = max((t.close_date_utc for t in closed if t.close_date_utc), default=None)
        return last_close is None or last_close < bar_start

    def _signal_fresh(self, pair: str, current_time: datetime) -> bool:
        """Сигнал взят со свечи, закрывшейся перед текущим баром (сверка live↔bt 23.10.2026, П2).

        В live в первые секунды нового бара новая свеча ещё не проанализирована, а запрет «не входить на баре
        выхода» уже снят — бот входил по сигналу двухбарной давности (1INCH S 16.10, XMR L 18.10, NEAR L 21.10).
        В бэктесте последняя свеча анализа — всегда сигнальная, проверка его не меняет; вход внутри бара при
        освобождении слота (сигнал прошлой свечи ещё действует) разрешён, как в бэктесте с детализацией.
        Нет данных — решение за прежними правилами."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return True
        sig_bar = timeframe_to_prev_date(self.timeframe, current_time) - timedelta(seconds=self._tf_sec)
        return pd.Timestamp(df["date"].iloc[-1]) >= sig_bar

    def _entry_bar(self, trade: Trade) -> datetime:
        """Начало бара входа (сверка live↔bt 23.10.2026, П1; порт `_entry_bar` движка ZEC 05.10).

        В live `trade.open_date_utc` = открытие бара + секунды исполнения (12:00:11), в бэктесте — ровно открытие
        бара. Сравнения дат баров с сырым `open_date_utc` в live после закрытия бара входа брали ATR бара ВХОДА
        вместо сигнального и выбрасывали бар входа из «закрытых баров сделки» (интра, пик, runner, выходы по барам).
        Округление до начала бара: бэктест со входом на открытии бара — бит-в-бит, live = исследованная конструкция."""
        return timeframe_to_prev_date(self.timeframe, trade.open_date_utc)

    def _entry_atr(self, pair: str, trade: Trade) -> Optional[float]:
        """ATR14 на баре СИГНАЛА — фиксируется один раз и не пересчитывается по ходу сделки.

        ⚠️ Строго `<` (не `<=`): вход происходит на открытии свечи, следующей за сигнальной,
        и `open_date_utc` совпадает с датой свечи входа. В бэктесте анализированный датафрейм
        содержит все свечи, поэтому `<=` вернул бы ATR свечи ВХОДА — посчитанный по её
        high/low/close, которые в момент входа ещё в будущем (однобарный lookahead в размере
        барьеров + расхождение с live, где свеча входа ещё не в датафрейме).
        Метка T40 (`ma_cross_outcome`) использует ATR сигнального бара — паритет обязателен.
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        rows = df.loc[df["date"] < self._entry_bar(trade)]
        if rows.empty:
            return None
        value = rows.iloc[-1]["atr"]
        return None if pd.isna(value) or value <= 0 else float(value)

    def _base_rate(self, trade: Trade) -> float:
        """Цена ПЕРВОГО входа: при intra доп. вход смещает trade.open_rate на среднюю,
        а все барьеры (стоп/тейк/пики) закреплены за первым входом. Без intra —
        trade.open_rate (бит-в-бит)."""
        if not self._bp(trade.pair).intra_enabled:
            return trade.open_rate
        try:
            orders = trade.select_filled_orders(trade.entry_side)
            if orders:
                return float(orders[0].safe_price)
        except Exception:  # noqa: BLE001 — расчёт барьеров не должен ронять бота
            pass
        return trade.open_rate

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: Optional[float],
                            max_stake: float, leverage: float, entry_tag: Optional[str],
                            side: str, **kwargs) -> float:
        """Сайзинг от состояния (`macross.sizing`, ветка Sizing_Intra): множитель по терцилю
        vol_rank и/или недельному режиму. Без секции — ставка не меняется (бит-в-бит).
        Портфель (§28): пер-парный множитель `macross_pairs[пара].stake_mult` (дефолт 1.0)."""
        bp, eff = self._bp(pair), self._eff_config(pair)
        if bp.stake_mult == 1.0 and not vol_state.cfg_sizing(eff):
            return proposed_stake
        stake = proposed_stake * bp.stake_mult
        if vol_state.cfg_sizing(eff):
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            stake = stake * vol_state.stake_multiplier(df, eff, current_time)
        return float(min(max(stake, min_stake or 0.0), max_stake))

    def _closed_peak_r(self, pair: str, trade: Trade, current_time: datetime,
                       atr_entry: float) -> float:
        """Благоприятный ход по ЗАКРЫТЫМ барам сделки, в R (R = sl_mult·ATR входа).

        Пик считается по high (лонг) / low (шорт) закрытых баров с момента входа —
        детерминированно и рестарт-безопасно (как во взводе runner-логики); бар входа
        закрыт к моменту первого вызова на следующем баре."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return 0.0
        closed = df[(df["date"] < current_time) & (df["date"] >= self._entry_bar(trade))]
        if closed.empty:
            return 0.0
        d = -1.0 if trade.is_short else 1.0
        peak = float(closed["low"].min() if trade.is_short else closed["high"].max())
        return (peak - self._base_rate(trade)) * d / (self._bp(pair).sl_mult * atr_entry)

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, after_fill: bool,
                        **kwargs) -> Optional[float]:
        """Стоп 1.5×ATR14 от цены входа. При отсутствии данных — None (НЕ 1: иначе зомби-позиция).

        Брейк-ивен (`macross.exit_be_r` > 0): когда пик закрытых баров ≥ N·R, стоп
        переносится на цену входа (комиссии дают около-нулевой минус — допустимо)."""
        atr_entry = self._entry_atr(pair, trade)
        if atr_entry is None:
            return None
        bp = self._bp(pair)
        offset = bp.sl_mult * atr_entry
        base = self._base_rate(trade)
        stop_price = base + offset if trade.is_short else base - offset
        if bp.exit_be_r > 0 and self._closed_peak_r(pair, trade, current_time, atr_entry) >= bp.exit_be_r:
            stop_price = base
        if getattr(self, "xcr", None) and self.xcr.get("soft"):
            # MLExit v6 (бриф §14.1): мягкий выход — подтяжка стопа на подтверждённом событии EMA (только затягивается)
            lvl = exit_cross.soft_stop(self.dp.get_analyzed_dataframe(pair, self.timeframe)[0], self._entry_bar(trade),
                                       current_time, trade.is_short, self._tf_sec, self.xcr, base, atr_entry)
            d = -1.0 if trade.is_short else 1.0
            if lvl is not None and d * (lvl - stop_price) > 0:
                stop_price = lvl
        st = self._st_of(pair)
        if st and (st["act"] == "tp" and st["floor"] == "be" or st["exit"] == "touch"):
            # супертренд (`macross.st`): вторая фаза двухфазного — стоп не хуже входа; режим «касание» — стоп по линии (только затягивается)
            d0 = -1.0 if trade.is_short else 1.0
            df_st = self.dp.get_analyzed_dataframe(pair, self.timeframe)[0]
            if self._st_state(pair, trade, current_time, atr_entry, df_st)[0]:
                if st["act"] == "tp" and st["floor"] == "be" and (base - stop_price) * d0 > 0:
                    stop_price = base
                if st["exit"] == "touch":
                    ln = exit_supertrend.touch_line(df_st, self.timeframe, self._tf_sec, current_time, trade)
                    if ln is not None and (ln - stop_price) * d0 > 0:
                        stop_price = ln
        return stoploss_from_absolute(
            stop_price, current_rate, is_short=trade.is_short, leverage=trade.leverage
        )

    def _st_state(self, pair: str, trade: Trade, current_time: datetime, atr_entry: Optional[float],
                  df: Optional[DataFrame] = None) -> tuple[bool, bool]:
        """Супертренд (`macross.st`): (слой включён, нужен выход по супертренду) по закрытым барам сделки.

        Пик хода — trade.max_rate / min_rate от цены первого входа в ATR сигнального бара; тейк двухфазного режима —
        пер-парный `tp_mult`·ATR (как родной тейк ноги). Время — через начало бара внутри модуля (ошибка #52)."""
        st = self._st_of(pair)
        if not st or atr_entry is None:
            return False, False
        if df is None:
            df = self.dp.get_analyzed_dataframe(pair, self.timeframe)[0]
        d0 = -1.0 if trade.is_short else 1.0
        base = self._base_rate(trade)
        pk = trade.min_rate if trade.is_short else trade.max_rate
        peak_atr = 0.0 if pk is None else (float(pk) - base) * d0 / atr_entry
        return exit_supertrend.state(df, self.timeframe, self._tf_sec, trade, current_time, peak_atr, st,
                                     base=base, tp_dist=self._bp(pair).tp_mult * atr_entry)

    def adjust_trade_position(self, trade: Trade, current_time: datetime,
                              current_rate: float, current_profit: float,
                              min_stake: Optional[float], max_stake: float,
                              current_entry_rate: float, current_exit_rate: float,
                              current_entry_profit: float, current_exit_profit: float,
                              **kwargs) -> Optional[float | tuple[float, str]]:
        """Частичный тейк (`macross.exit_pt_frac` > 0): один раз за сделку закрывается доля
        позиции, когда пик закрытых баров ≥ `exit_pt_r`·R. Остаток живёт на прежних выходах
        (родные тейк/тайм-барьер или runner). Докупок нет — только частичный выход."""
        bp = self._bp(trade.pair)
        if bp.intra_enabled:
            return self._intra_adjust(trade, current_time, current_rate, max_stake)
        if bp.exit_pt_frac <= 0 or trade.nr_of_successful_exits > 0:
            return None
        atr_entry = self._entry_atr(trade.pair, trade)
        if atr_entry is None:
            return None
        if self._closed_peak_r(trade.pair, trade, current_time, atr_entry) >= bp.exit_pt_r:
            return -trade.stake_amount * bp.exit_pt_frac, "partial_tp"
        return None

    def _intra_adjust(self, trade: Trade, current_time: datetime, current_rate: float,
                      max_stake: float) -> Optional[tuple[float, str]]:
        """Интракоридор — порт 1:1 из `MACrossFreqAI_4h.adjust_trade_position`: доп. вход
        при откате k·ATR от ПЕРВОГО входа, частичный выход по цели m·ATR от цены доп. входа;
        решения по закрытым барам (trigger="rate" — по текущей цене), не более одного
        вспомогательного объёма, повторный вход на баре его закрытия запрещён."""
        a = self._entry_atr(trade.pair, trade)
        if a is None:
            return None
        bp = self._bp(trade.pair)
        df, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
        if df is None or df.empty:
            return None
        closed = df[(df["date"] < current_time) & (df["date"] >= self._entry_bar(trade))]
        if closed.empty:
            return None
        b1 = closed.iloc[-1]
        d = -1.0 if trade.is_short else 1.0
        try:
            entries = trade.select_filled_orders(trade.entry_side)
            unit = float(entries[0].safe_cost) / max(float(trade.leverage or 1.0), 1.0)
        except Exception:  # noqa: BLE001
            return None
        aux_open = trade.nr_of_successful_entries - 1 > trade.nr_of_successful_exits
        if aux_open:
            aux_rate = float(entries[-1].safe_price)
            target = aux_rate + d * bp.intra_target_atr * a
            if bp.intra_trigger == "rate":
                hit = (current_rate <= target) if trade.is_short else (current_rate >= target)
            else:
                hit = (float(b1["low"]) <= target) if trade.is_short else (float(b1["high"]) >= target)
            return (-unit, "intra_target") if hit else None
        level = self._base_rate(trade) - d * bp.intra_pullback_atr * a
        if bp.intra_trigger == "rate":
            hit = (current_rate >= level) if trade.is_short else (current_rate <= level)
        else:
            hit = (float(b1["high"]) >= level) if trade.is_short else (float(b1["low"]) <= level)
        if not hit:
            return None
        bar_start = timeframe_to_prev_date(self.timeframe, current_time)
        last = getattr(trade, "date_last_filled_utc", None)
        if last is not None and last >= bar_start:
            return None               # на баре закрытия вспомогательного не перезаходим
        return min(unit, max_stake), "intra_add"

    def _runner_exit(self, pair: str, trade: Trade, current_time: datetime,
                     current_rate: float, a: float) -> Optional[str]:
        """
        Runner-выходы по ЗАКРЫТЫМ свечам — порт 1:1 из `MACrossFreqAI_4h` (ETH Ч2 §4.24).
        Состояний нет — взвод и решения пересчитываются детерминированно (рестарт-
        безопасно): взвод = закрытый пик ≥ tp_mult·ATR, либо возраст > тайм-барьера
        (пережил гейт бара max_bars: профит>0 И тренд здоров). Выход — по открытию
        текущей свечи.
        """
        d = -1.0 if trade.is_short else 1.0
        bp = self._bp(pair)
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        hist = df[df["date"] < current_time]
        closed = hist[hist["date"] >= self._entry_bar(trade)]
        if len(closed) < 1 or len(hist) < 3:
            return None
        age_bars = int((current_time - self._entry_bar(trade)).total_seconds() // self._tf_sec)
        peak = float(closed["low"].min() if trade.is_short else closed["high"].max())
        armed = (peak - self._base_rate(trade)) * d / a >= bp.tp_mult

        b1, b0, bm1 = hist.iloc[-1], hist.iloc[-2], hist.iloc[-3]

        def hlth(cur, prev) -> bool:
            """Здоровье тренда: спред на стороне сделки И оба наклона EMA в её сторону."""
            return ((cur["ema_short"] - cur["ema_long"]) * d > 0
                    and (cur["ema_short"] - prev["ema_short"]) * d > 0
                    and (cur["ema_long"] - prev["ema_long"]) * d > 0)

        if not armed:
            if age_bars < bp.max_bars:
                return None           # обычная фаза: работает родной стоп
            if age_bars == bp.max_bars:
                # гейт тайм-барьера: держим дальше только в профите и при живом тренде
                if (current_rate - self._base_rate(trade)) * d > 0 and hlth(b1, b0):
                    return None       # TB-взвод — пережил барьер
                return "time_barrier"
            # age_bars > max_bars: пережил гейт бара 24 → взведён
        if age_bars >= bp.runner_cap_bars:
            return "runner_cap"
        if bp.runner_mode in ("th", "both"):
            if (b1["ema_short"] - b1["ema_long"]) * d <= 0:
                return "th_cross"     # обратный крест — немедленно
            if not hlth(b1, b0) and not hlth(b0, bm1):
                return "th_weak"      # здоровье потеряно 2 закрытых бара подряд
            if bp.runner_mode == "th":
                return None
        # "trailc"/"both": закрытие последнего бара отступило ≥ D·ATR от закрытого пика
        if (peak - float(b1["close"])) * d / a >= bp.runner_trail_atr:
            return "trailc"
        return None

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        """Тейк 3.0×ATR14 и временной барьер 24 бара (либо runner-выходы, если включены).

        Тайм-стоп (`macross.exit_ts_bars` > 0): возраст ≥ K баров и цена не лучше входа →
        выход `time_stop` (работает и с родными выходами, и с runner).
        v2 L5 (`macross.exit_on_reverse_cross`): обратный крест на последней ЗАКРЫТОЙ свече после
        входа → выход `reverse_cross` по открытию текущей (без заглядывания: берутся только свечи с
        date < current_time, как в runner)."""
        atr_entry = self._entry_atr(pair, trade)
        bp = self._bp(pair)
        # супертренд (`macross.st`, фабрика ST Pairs): выход по развороту / закрытию за линией — ПЕРВЫМ, до прочих выходов
        # (у runner-ноги — поверх runner); `st_on` снимает тейк (tp = off) и тайм-барьер в плюсе (bar = ride) ниже
        st_on = False
        st = self._st_of(pair)
        if st and atr_entry is not None:
            st_on, st_flip = self._st_state(pair, trade, current_time, atr_entry)
            if st_flip:
                return exit_supertrend.reason(st)
        if bp.exit_on_reverse_cross:
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if df is not None and not df.empty:
                hist = df[(df["date"] < current_time) & (df["date"] > self._entry_bar(trade))]
                if len(hist) and float(hist.iloc[-1]["cross_dir"]) * (-1.0 if trade.is_short else 1.0) < 0:
                    return "reverse_cross"
        if bp.exit_ts_bars > 0:
            age_bars = int((current_time - self._entry_bar(trade)).total_seconds() // self._tf_sec)
            d = -1.0 if trade.is_short else 1.0
            if age_bars >= bp.exit_ts_bars and (current_rate - self._base_rate(trade)) * d <= 0:
                return "time_stop"
        if bp.exit_n_against > 0:
            # N подряд закрытых свечей против направления сделки (тело свечи), без заглядывания:
            # берутся только свечи с date < current_time, начиная с бара входа.
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if df is not None and not df.empty:
                hist = df[(df["date"] < current_time) & (df["date"] >= self._entry_bar(trade))]
                if len(hist) >= bp.exit_n_against:
                    tail = hist.iloc[-bp.exit_n_against:]
                    d = -1.0 if trade.is_short else 1.0
                    if bool(((tail["close"] - tail["open"]) * d < 0).all()):
                        return "n_against"
        if bp.runner_mode:
            # §4.24 ETH-ветки: тейк и тайм-барьер полностью заменены runner-логикой
            # по закрытым свечам; родной стоп sl_mult·ATR работает в custom_stoploss
            return (self._runner_exit(pair, trade, current_time, current_rate, atr_entry)
                    if atr_entry is not None else None)
        if atr_entry is not None:
            target = bp.tp_mult * atr_entry
            base = self._base_rate(trade)
            reached = (
                current_rate <= base - target if trade.is_short
                else current_rate >= base + target
            )
            # `macross.maturn` в режиме solo снимает родной тейк (выход по прибыли — только слом EMA)
            # `macross.exit_regime` снимает тейк по режиму недельного тренда (MLExit v3 §11.3)
            # `macross.st` с tp = off: при включённом супертренде тейк снят (двухфазный — вторая фаза вместо тейка)
            if reached and not exit_maturn.tp_disabled(self.maturn) and not (
                    self.xreg and exit_regime.tp_off(self.xreg, self.dp.get_analyzed_dataframe(pair, self.timeframe)[0],
                                                     self._entry_bar(trade), current_time, trade.is_short, self._tf_sec)
            ) and not (st_on and st["tp"] == "off"):
                return "take_profit"
            # MLExit v4 (`macross.exit_cross`): событие пересечения EMA на последнем закрытом баре → выход
            if self.xcr:
                xdf = self.dp.get_analyzed_dataframe(pair, self.timeframe)[0]
                tag = exit_cross.exit_signal(xdf, self._entry_bar(trade), current_time, trade.is_short, self._tf_sec, self.xcr,
                                             base, atr_entry)
                if not tag and self.xcr.get("soft"):
                    # MLExit v6: мягкий уровень уже пройден ценой открытия — выход по ней (не по уровню выше открытия)
                    tag = exit_cross.soft_gap(xdf, self._entry_bar(trade), current_time, trade.is_short, self._tf_sec, self.xcr,
                                              base, atr_entry, current_rate)
                if tag:
                    return tag
            # слом быстрой EMA после доли тейка — по закрытым барам, выход по открытию текущей свечи
            if self.maturn:
                df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
                tag = exit_maturn.maturn_signal(df, self._entry_bar(trade), current_time, trade.is_short,
                                                base, atr_entry, bp.tp_mult, self._tf_sec, self.maturn)
                if tag:
                    return tag
        held = current_time - self._entry_bar(trade)
        if held >= timedelta(seconds=self._tf_sec * bp.max_bars):
            if st_on and st["bar"] == "ride" and atr_entry is not None:
                cap = st["cap_bars"] or 3 * bp.max_bars
                d = -1.0 if trade.is_short else 1.0
                if (current_rate - self._base_rate(trade)) * d > 0 and held < timedelta(seconds=self._tf_sec * cap):
                    return None        # супертренд ведёт прибыльную сделку дальше барьера
            return "time_barrier"
        return None
