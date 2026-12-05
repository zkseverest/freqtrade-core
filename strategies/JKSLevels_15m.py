"""
JKSLevels_15m — движок ветки JKS (уровни ЖКС) на активной линии. БЕЗ ML.

Пересборка обвязки с нуля (бриф `agent/factory/briefs/JKS_brief_2026-09.md`, J2):
модуль уровней `jks_levels.py` переиспользован как есть (lookahead-проверен 12.08.2026
и повторно 02.09.2026 в этом каталоге), легаси-класс `JKSLevels_v1` НЕ наследуется.

Логика (дефолты = C#-оригинал JKSHM, таблица соответствия в `JKSLevels_v1.md`):
  вход   — свеча ЗАКРЫЛАСЬ за уровнем входа (пробой с отступом 0.02%), предыдущее
           закрытие по другую сторону уровня; заявка ЛИМИТОМ ровно по цене уровня,
           живёт одну свечу (unfilledtimeout задаётся в конфиге прогона = 1 свеча);
           цель обязана существовать; риск уровень→стоп в коридоре 1–2%;
           уровень и стоп «свежие» (не пробивались последние 3 бара)
  стоп   — max(уровень-стоп, вход×(1−2%)) с отступом 0.1% за уровень (лонг; шорт зеркально)
  трейл  — 1% от экстремума сделки, только в сторону прибыли
  тейк   — правило потенциала C#: доля 0.5 от потенциала при потенциале ≤2%, иначе фикс. 1%
  время  — форс-выход через 24 часа
  прочее — запрет входа на баре выхода (наследие MACross: −20…−43% базы без него),
           cooldown 2 свечи (аналог exitThatCandle)

Свипы J3/J4 — через секцию `jks` конфига (один движок, разные конфиги, без копий):
  timeframe        — базовый ТФ задаётся штатным ключом конфига "timeframe" (15m/30m/1h);
                     лестница старших ТФ строится автоматически СТРОГО выше базового
  jks.min_potential_pct   — минимальный разрыв до цели, % (J4в: 1.0 / 1.4 / 2.0)
  jks.risk_min_pct / jks.risk_max_pct — коридор риска входа (J4б; 0 и 999 = фильтр выключен)
  jks.tp_rule      — "csharp" (ctrl) | "frac" (J4а: тейк = tp_frac × потенциал, без порога 2%)
  jks.tp_frac      — доля потенциала для tp_rule="frac" (0.5 / 0.7 / 1.0)
  jks.use_long / jks.use_short / jks.max_trade_hours / jks.no_reentry_same_bar
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.exchange import timeframe_to_prev_date
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, stoploss_from_absolute

sys.path.insert(0, os.path.dirname(__file__))
from jks_levels import (  # noqa: E402
    RULE_MINUTES,
    JKSLevelConfig,
    add_jks_levels,
    rolling_untouched,
    take_profit_price,
)

# Базовый ТФ freqtrade → правило ресемпла pandas
TF_TO_RULE: Dict[str, str] = {"15m": "15min", "30m": "30min", "1h": "1h"}
# Лестница старших ТФ и жизнь уровней в днях — оригинал C# (LevelLife)
LADDER_LIFE_DAYS: Dict[str, int] = {"30min": 7, "1h": 14, "2h": 30, "4h": 60, "1D": 365}
# Глубина достройки истории с диска: 12 месяцев — по самому долгоживущему уровню (1d, 365д).
# Через startup_candle_count такой прогрев невозможен: freqtrade ограничивает startup
# 5× лимитом свечей биржи (2494 бара 15m) ДАЖЕ в бэктесте — поэтому startup остаётся
# 25 дней (нужды базового ТФ), а лестница уровней строится на ряде, достроенном
# чтением feather с диска в populate_indicators (см. _deep_history).
DEEP_HISTORY_DAYS: int = 365
STARTUP_DAYS: int = 25


class JKSLevels_15m(IStrategy):
    """Пробой мультитаймфреймового уровня с целью до следующего уровня. Без ML."""

    INTERFACE_VERSION = 3
    timeframe = "15m"
    can_short = True

    # выходы полностью управляются кодом стратегии
    minimal_roi: Dict[str, float] = {"0": 100.0}
    stoploss = -0.10                 # аварийный предохранитель; рабочий стоп — custom_stoploss
    use_custom_stoploss = True
    trailing_stop = False

    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    # Выходы — ТОЛЬКО market (фикс §7.5/§7.6): лимитный exit клампится к диапазону
    # свечи и на вертикальном движении не исполняется барами (гонка за ценой),
    # а открытый exit-ордер блокирует срабатывание стопа (−28% вместо тайм-выхода).
    # Тейк = сигнал по закрытой свече → исполнение рынком следующего бара
    # (каркас MACrossBaseline; внутрибарную точность решает --timeframe-detail).
    order_types = {
        "entry": "limit",
        "exit": "market",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    order_time_in_force = {"entry": "GTC", "exit": "GTC"}
    # Лимитная заявка по уровню живёт одну свечу базового ТФ. Значение в минутах
    # задаётся В КОНФИГЕ прогона (15/30/60 по ТФ) — здесь только дефолт для 15m.
    unfilledtimeout = {"entry": 15, "exit": 15, "unit": "minutes"}

    # ── параметры каркаса (дефолты = C#; переопределяются секцией `jks` конфига) ──
    fractal_period: int = 7          # PeriodFractal
    pivot_left: int = 3              # LeftPeriodUp
    pivot_right: int = 4             # RightPeriodUp
    min_potential_pct: float = 1.4   # MinPotencial
    stop_potential_pct: float = 1.0  # PotencialForstopLong/Short
    hist_extreme_margin_pct: float = 2.0
    level_offset_pct: float = 0.02   # OtstupForLevel, % от уровня
    risk_min_pct: float = 1.0        # StopCounterLevelLongMin
    risk_max_pct: float = 2.0        # StopCounterLevelLong
    level_untouched_bars: int = 3    # prevLevelUpUse / LastLevelDownStop
    risk_tolerance_mult: float = 1.5 # допуск риска от фактической цены входа
    min_tp_after_entry_pct: float = 0.15  # минимальный остаток хода до тейка, %
    max_stop_pct: float = 2.0        # Stop
    stop_offset_pct: float = 0.10    # отступ стопа за уровень
    trailing_pct: float = 1.0        # TrellingStopPercents
    profit_fixed_pct: float = 1.0    # ProfitLong/ProfitShort
    profit_fraction: float = 0.5     # ProfitLongMenee2Percent
    potential_split_pct: float = 2.0 # порог «узкого» потенциала
    tp_rule: str = "csharp"          # "csharp" (ctrl) | "frac" (J4а) | "frac_or_free" (2026-09-03)
    tp_frac: float = 0.5             # доля потенциала при tp_rule="frac"/"frac_or_free"
    # Режим цели: "chrono" = обход C# (цель обязана существовать) |
    # "nearest_alive" = решение пользователя 2026-09-03: цель — ближайший ЖИВОЙ
    # уровень (жизнь до срока ЛИБО пробоя ценой); цели нет («путь свободен») →
    # вход РАЗРЕШЁН, тейк = profit_fixed_pct. Порог входа — min_potential_pct.
    target_mode: str = "chrono"
    max_trade_hours: int = 24        # тайм-барьер
    # ── ТЗ пользователя 2026-09-04 (журнал §7.8), всё выключено по умолчанию ──
    # п.2 стоп: "level" = ближайший из уровня и max_stop_pct (как было);
    #           "atr"   = stop_atr_mult × ATR14 сигнального бара от цены входа (кап max_stop_pct)
    #           "fixed" = ровно max_stop_pct от уровня входа (ТЗ №3, 2026-09-11)
    stop_mode: str = "level"
    stop_atr_mult: float = 2.0
    # ТЗ №3 (2026-09-11): False = вход БЕЗ требования обратного уровня (стоп-уровня):
    # достаточно уровня пробоя с потенциалом; риск-коридор и свежесть стопа не проверяются
    require_stop_level: bool = True
    # Отладка §9.1: True = order_filled отключён, уровни сделки ВСЕГДА реконструируются
    # из сигнального бара (_reconstruct_info) — эталон для проверки переноса temp-ключа
    debug_reconstruct_only: bool = False
    # Серия jks9 (2026-09-11): кэш рассчитанных уровней на диске ("" = выключен).
    # Уровни зависят ТОЛЬКО от данных пары и структурных параметров модуля (не от порога
    # потенциала, стопа, фильтров) — при свипах один и тот же ряд пересчитывался бы сотни раз.
    # Ключ = пара + ТФ + режим цели + параметры уровней + диапазон/длина ряда + md5 модуля.
    levels_cache_dir: str = ""
    # Оси серии jks9, блок D (2026-09-11): верхняя граница потенциала входа (0 = без
    # ограничения; «путь свободен» = цели нет → вход разрешён при любом значении) и тип
    # входа: "limit" = лимит по уровню (как было) | "market" = рынком на открытии
    # следующего бара после сигнала (заявка не может остаться неисполненной)
    max_potential_pct: float = 0.0
    entry_mode: str = "limit"
    # п.3 фильтр тренда: "" | "m15" (цена vs EMA200 базового ТФ) | "htf" (наклон EMA50 4h)
    #     | "htf2" (наклон 4h И наклон EMA200 1h); составные через "+", напр. "m15+htf"
    trend_filter: str = ""
    # п.4 фильтр ATR: вход только при atr_rank200 ≤ значения (0 = выкл); перцентильный
    #     ранг ATR14% за 200 баров — без абсолютных порогов (методология)
    atr_max_rank: float = 0.0
    atr_min_rank: float = 0.0        # нижняя граница ранга ATR (0 = выкл); с max → «полоса»
    # п.1 выход: "tp" = тейк по касанию (как было) | "runner" = после касания tp
    #     держать: выход по откату закрытия от пика на runner_trail_atr×ATR (trailc
    #     MACross) ЛИБО по runner_opp_candles подряд свечам против позиции, потолок
    #     runner_cap_bars; до взвода — стоп + тайм-барьер как обычно
    exit_mode: str = "tp"
    runner_trail_atr: float = 2.5
    runner_opp_candles: int = 2
    runner_cap_bars: int = 192
    use_long: bool = True
    use_short: bool = True
    no_reentry_same_bar: bool = True # запрет входа на баре выхода
    leverage_value: float = 1.0      # плечо (пре-регистрация §1.1)

    @property
    def protections(self) -> list:
        """Пауза после закрытия сделки — аналог флага exitThatCandle оригинала."""
        return [{"method": "CooldownPeriod", "stop_duration_candles": 2}]

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(config)
        # Уровни сделки между колбэками. Ключ: temp-строка до открытия, затем trade.id
        self.trade_data: Dict[Any, Dict[str, Any]] = {}
        # Startup — только нужды базового ТФ (пивоты/фракталы/свежесть): 25 дней в барах.
        # Глубина для лестницы старших ТФ приходит из _deep_history, не из startup.
        tf = str((config or {}).get("timeframe", self.timeframe))
        minutes = RULE_MINUTES.get(TF_TO_RULE.get(tf, "15min"), 15)
        self.startup_candle_count = int(STARTUP_DAYS * 1440 / minutes)

    def bot_start(self, **kwargs) -> None:
        """Переопределение параметров каркаса из секции `jks` конфига (свипы J3/J4)."""
        cfg = (self.config or {}).get("jks", {})
        self.min_potential_pct = float(cfg.get("min_potential_pct", self.min_potential_pct))
        self.risk_min_pct = float(cfg.get("risk_min_pct", self.risk_min_pct))
        self.risk_max_pct = float(cfg.get("risk_max_pct", self.risk_max_pct))
        self.tp_rule = str(cfg.get("tp_rule", self.tp_rule))
        self.tp_frac = float(cfg.get("tp_frac", self.tp_frac))
        self.target_mode = str(cfg.get("target_mode", self.target_mode))
        # Свип jks5 (2026-09-03): кап стопа и трейл из конфига; trailing_pct = 0
        # полностью отключает трейлинг (стоп остаётся на уровне)
        self.max_stop_pct = float(cfg.get("max_stop_pct", self.max_stop_pct))
        self.trailing_pct = float(cfg.get("trailing_pct", self.trailing_pct))
        self.max_trade_hours = int(cfg.get("max_trade_hours", self.max_trade_hours))
        self.use_long = bool(cfg.get("use_long", self.use_long))
        self.use_short = bool(cfg.get("use_short", self.use_short))
        self.no_reentry_same_bar = bool(cfg.get("no_reentry_same_bar", self.no_reentry_same_bar))
        self.leverage_value = float(cfg.get("leverage", self.leverage_value))
        # ТЗ 2026-09-04 (§7.8)
        self.stop_mode = str(cfg.get("stop_mode", self.stop_mode))
        self.stop_atr_mult = float(cfg.get("stop_atr_mult", self.stop_atr_mult))
        self.require_stop_level = bool(cfg.get("require_stop_level", self.require_stop_level))
        self.debug_reconstruct_only = bool(cfg.get("debug_reconstruct_only",
                                                   self.debug_reconstruct_only))
        self.levels_cache_dir = str(cfg.get("levels_cache_dir", self.levels_cache_dir))
        self.max_potential_pct = float(cfg.get("max_potential_pct", self.max_potential_pct))
        self.entry_mode = str(cfg.get("entry_mode", self.entry_mode))
        if self.entry_mode == "market":
            self.order_types = {**self.order_types, "entry": "market"}
        self.trend_filter = str(cfg.get("trend_filter", self.trend_filter))
        self.atr_max_rank = float(cfg.get("atr_max_rank", self.atr_max_rank))
        self.atr_min_rank = float(cfg.get("atr_min_rank", self.atr_min_rank))
        self.exit_mode = str(cfg.get("exit_mode", self.exit_mode))
        self.runner_trail_atr = float(cfg.get("runner_trail_atr", self.runner_trail_atr))
        self.runner_opp_candles = int(cfg.get("runner_opp_candles", self.runner_opp_candles))
        self.runner_cap_bars = int(cfg.get("runner_cap_bars", self.runner_cap_bars))

    # ========== ИНДИКАТОРЫ ==========

    def _level_config(self) -> JKSLevelConfig:
        """Конфиг уровней: дефолты C#, лестница СТРОГО выше базового ТФ."""
        base_rule = TF_TO_RULE.get(self.timeframe, "15min")
        base_minutes = RULE_MINUTES.get(base_rule, 15)
        ladder = {
            rule: life
            for rule, life in LADDER_LIFE_DAYS.items()
            if RULE_MINUTES.get(rule, 0) > base_minutes
        }
        return JKSLevelConfig(
            fractal_period=self.fractal_period,
            pivot_left=self.pivot_left,
            pivot_right=self.pivot_right,
            min_potential_pct=self.min_potential_pct,
            stop_potential_pct=self.stop_potential_pct,
            hist_extreme_margin_pct=self.hist_extreme_margin_pct,
            timeframe_life_days=ladder,
            base_life_days=1,
            include_base_fractals=False,
            layered_depth=True,
            price_potential=True,
        )

    def _levels_cache_key(self, extended: DataFrame, pair: str, base_rule: str) -> str:
        """Ключ кэша уровней: пара, ТФ, режим цели, параметры модуля, диапазон ряда, md5 модуля."""
        import hashlib
        import jks_levels as _jl
        cfg = self._level_config()
        fields = {k: v for k, v in vars(cfg).items() if k != "min_potential_pct"}
        try:
            with open(_jl.__file__, "rb") as fh:
                src = hashlib.md5(fh.read()).hexdigest()[:8]
        except OSError:
            src = "nosrc"
        span = f"{int(extended['date'].iloc[0].timestamp())}_{int(extended['date'].iloc[-1].timestamp())}_{len(extended)}"
        raw = f"{pair}|{self.timeframe}|{base_rule}|{self.target_mode}|{sorted(fields.items())}|{span}|{src}"
        digest = hashlib.md5(raw.encode()).hexdigest()[:12]
        safe_pair = pair.replace("/", "_").replace(":", "_")
        return f"{safe_pair}_{self.timeframe}_{self.target_mode}_{span}_{digest}"

    def _levels_with_cache(self, extended: DataFrame, pair: str, base_rule: str) -> DataFrame:
        """Уровни из кэша на диске (если включён и ключ совпал) либо расчёт + запись в кэш."""
        if not self.levels_cache_dir:
            return add_jks_levels(extended, self._level_config(), base_rule=base_rule,
                                  target_mode=self.target_mode)
        cache_dir = Path(self.levels_cache_dir)
        key = self._levels_cache_key(extended, pair, base_rule)
        path = cache_dir / f"{key}.feather"
        if path.is_file():
            try:
                cached = pd.read_feather(path)
                cached["date"] = pd.to_datetime(cached["date"], utc=True)
                if (len(cached) == len(extended)
                        and cached["date"].iloc[0] == extended["date"].iloc[0]
                        and cached["date"].iloc[-1] == extended["date"].iloc[-1]):
                    return cached
            except Exception:              # битый файл → пересчёт
                pass
        levels = add_jks_levels(extended, self._level_config(), base_rule=base_rule,
                                target_mode=self.target_mode)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_dir / f".{key}.{os.getpid()}.tmp"
            levels.reset_index(drop=True).to_feather(tmp)
            os.replace(tmp, path)          # атомарно: параллельные воркеры не портят файл
        except Exception:
            pass
        return levels

    def _deep_history(self, dataframe: DataFrame, pair: str) -> DataFrame:
        """
        Достроить ряд историей с диска на DEEP_HISTORY_DAYS назад от начала поданного
        датафрейма. Работает и в бэктесте, и в live/dry-run (требование: данные на
        диске регулярно докачивать `download-data`).

        Lookahead-безопасность: с диска берутся ТОЛЬКО бары СТРОГО РАНЬШЕ первого бара
        поданного ряда — будущее за пределами timerange отсекается; каузальность
        самого расчёта уровней доказана префикс-тестом (§3 журнала).
        """
        try:
            from freqtrade.data.history import load_pair_history
            from freqtrade.enums import CandleType

            hist = load_pair_history(
                pair=pair,
                timeframe=self.timeframe,
                datadir=self.config["datadir"],
                candle_type=CandleType.get_default(self.config.get("trading_mode", "spot")),
            )
        except Exception:
            return dataframe
        if hist is None or hist.empty:
            return dataframe

        start = dataframe["date"].min()
        hist = hist[
            (hist["date"] >= start - timedelta(days=DEEP_HISTORY_DAYS))
            & (hist["date"] < start)
        ]
        if hist.empty:
            return dataframe

        columns = ["date", "open", "high", "low", "close", "volume"]
        merged = pd.concat([hist[columns], dataframe[columns]], ignore_index=True)
        return (
            merged.drop_duplicates(subset="date", keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Уровни входа/цели/стопа обеих сторон + флаги «свежести» уровней.

        Расчёт идёт на ряде, достроенном историей с диска (лестница 1d живёт 365 дней —
        столько прогрева через startup_candle_count freqtrade не даёт), затем
        возвращается хвост исходной длины.
        """
        if dataframe.empty:
            return dataframe

        original_len = len(dataframe)
        base_rule = TF_TO_RULE.get(self.timeframe, "15min")
        extended = self._deep_history(dataframe, metadata["pair"])
        extended = self._levels_with_cache(extended, metadata["pair"], base_rule)

        # Уровень считается отработанным, если его уже пробивали (prevLevelUpUse)
        bars = self.level_untouched_bars
        extended["long_level_fresh"] = rolling_untouched(
            extended["high"], extended["long_entry_level"], bars, above=True
        )
        extended["short_level_fresh"] = rolling_untouched(
            extended["low"], extended["short_entry_level"], bars, above=False
        )
        # Стоп-уровень тоже не должен быть пробит (LastLevelDownStop/LastLevelUpStop)
        extended["long_stop_fresh"] = rolling_untouched(
            extended["low"], extended["long_stop_level"], bars, above=False
        )
        extended["short_stop_fresh"] = rolling_untouched(
            extended["high"], extended["short_stop_level"], bars, above=True
        )
        extended = self._add_context(extended, base_rule)
        if len(extended) > original_len:
            extended = extended.tail(original_len).reset_index(drop=True)
        return extended

    def _add_context(self, df: DataFrame, base_rule: str) -> DataFrame:
        """
        Контекст сигнального бара для ТЗ 2026-09-04 (§7.8): ATR14 (абс. и %),
        перцентильный ранг ATR за 200 баров, EMA200 базового ТФ, наклоны EMA200(1h)
        и EMA50(4h).

        Lookahead-дисциплина для старших ТФ (METHODOLOGY): значение старшего бара
        доступно только с момента его ЗАКРЫТИЯ — индекс HTF-ряда сдвигается на длину
        бара, затем reindex(ffill) на бары базового ТФ.
        """
        c = df["close"]
        tr = np.maximum(
            df["high"] - df["low"],
            np.maximum((df["high"] - c.shift(1)).abs(), (df["low"] - c.shift(1)).abs()),
        )
        df["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
        df["atr14_pct"] = df["atr14"] / c * 100.0
        df["atr_rank200"] = df["atr14_pct"].rolling(200, min_periods=100).rank(pct=True)
        ema200 = c.ewm(span=200, adjust=False).mean()
        df["ema200"] = ema200
        bars_day = max(1, int(1440 / RULE_MINUTES.get(base_rule, 15)))
        df["trend15_slope"] = ema200 - ema200.shift(bars_day)

        ts = pd.Series(c.to_numpy(), index=pd.DatetimeIndex(df["date"]))
        for rule, span, shift_bars, col in (
            ("1h", 200, 24, "trend1h_slope"),
            ("4h", 50, 5, "trend4h_slope"),
        ):
            htf = ts.resample(rule, label="left", closed="left").last().dropna()
            ema = htf.ewm(span=span, adjust=False).mean()
            slope = ema - ema.shift(shift_bars)
            slope.index = slope.index + pd.Timedelta(rule)   # доступно после закрытия
            df[col] = slope.reindex(pd.DatetimeIndex(df["date"]), method="ffill").to_numpy()
        return df

    # ========== ВХОД ==========

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """
        Сигнал — ПОДТВЕРЖДЁННЫЙ пробой: свеча закрылась за уровнем (с отступом),
        подход с другой стороны, цель определена, риск уровень→стоп в коридоре.
        Заявка выставляется лимитом по цене уровня (custom_entry_price) и живёт
        одну свечу — исполнение только при возврате цены к уровню.
        """
        if dataframe.empty:
            return dataframe

        dataframe.loc[:, "enter_long"] = 0
        dataframe.loc[:, "enter_short"] = 0

        offset = self.level_offset_pct / 100.0
        risk_ok_long = (
            (dataframe["long_risk_pct"] > self.risk_min_pct)
            & (dataframe["long_risk_pct"] < self.risk_max_pct)
        )
        risk_ok_short = (
            (dataframe["short_risk_pct"] > self.risk_min_pct)
            & (dataframe["short_risk_pct"] < self.risk_max_pct)
        )

        # Условие цели по режиму (2026-09-03): в nearest_alive вход разрешён,
        # если потенциал БОЛЬШЕ порога ЛИБО цели нет («путь свободен»);
        # в chrono — как в C#: цель обязана существовать (prevUpPivot > 0)
        if self.target_mode == "nearest_alive":
            target_ok_long = (
                dataframe["long_target_level"].isna()
                | (dataframe["long_potential_pct"] > self.min_potential_pct)
            )
            target_ok_short = (
                dataframe["short_target_level"].isna()
                | (dataframe["short_potential_pct"] > self.min_potential_pct)
            )
            # Верхняя граница потенциала (jks9, блок D); «путь свободен» не ограничивается
            if self.max_potential_pct > 0:
                target_ok_long &= (
                    dataframe["long_target_level"].isna()
                    | (dataframe["long_potential_pct"] <= self.max_potential_pct)
                )
                target_ok_short &= (
                    dataframe["short_target_level"].isna()
                    | (dataframe["short_potential_pct"] <= self.max_potential_pct)
                )
        else:
            target_ok_long = (
                dataframe["long_target_level"].notna()
                & (dataframe["long_potential_pct"] > 0)
            )
            target_ok_short = (
                dataframe["short_target_level"].notna()
                & (dataframe["short_potential_pct"] > 0)
            )

        # ── фильтры ТЗ 2026-09-04: тренд (п.3) и ATR (п.4); без ключей маски = True ──
        filt_long = pd.Series(True, index=dataframe.index)
        filt_short = pd.Series(True, index=dataframe.index)
        for part in [p.strip() for p in self.trend_filter.split("+") if p.strip()]:
            if part == "m15":            # цена относительно EMA200 базового ТФ
                filt_long &= dataframe["close"] > dataframe["ema200"]
                filt_short &= dataframe["close"] < dataframe["ema200"]
            elif part == "htf":          # наклон EMA50 4h
                filt_long &= dataframe["trend4h_slope"] > 0
                filt_short &= dataframe["trend4h_slope"] < 0
            elif part == "htf2":         # наклон 4h И наклон EMA200 1h
                filt_long &= (dataframe["trend4h_slope"] > 0) & (dataframe["trend1h_slope"] > 0)
                filt_short &= (dataframe["trend4h_slope"] < 0) & (dataframe["trend1h_slope"] < 0)
            else:
                raise ValueError(f"неизвестный trend_filter: {part}")
        if self.atr_max_rank > 0:
            atr_ok = (dataframe["atr_rank200"] <= self.atr_max_rank).fillna(False)
            filt_long &= atr_ok
            filt_short &= atr_ok
        if self.atr_min_rank > 0:
            atr_ok = (dataframe["atr_rank200"] >= self.atr_min_rank).fillna(False)
            filt_long &= atr_ok
            filt_short &= atr_ok

        # ТЗ №3 (2026-09-11): без обратного уровня — стоп-уровень, риск-коридор и
        # свежесть стопа не требуются (стоп фиксированный / ATR от входа)
        if self.require_stop_level:
            stop_ok_long = dataframe["long_stop_level"].notna() & risk_ok_long \
                & dataframe["long_stop_fresh"]
            stop_ok_short = dataframe["short_stop_level"].notna() & risk_ok_short \
                & dataframe["short_stop_fresh"]
        else:
            stop_ok_long = pd.Series(True, index=dataframe.index)
            stop_ok_short = pd.Series(True, index=dataframe.index)

        dataframe["enter_tag"] = None
        if self.use_long:
            cond_long = (
                dataframe["long_entry_level"].notna()
                & stop_ok_long
                & target_ok_long
                & filt_long.fillna(False)
                # Подход снизу: предыдущее закрытие под уровнем
                & (dataframe["close"].shift(1) <= dataframe["long_entry_level"])
                # Подтверждение пробоя закрытием свечи выше уровня с отступом
                & (dataframe["close"] > dataframe["long_entry_level"] * (1.0 + offset))
                & dataframe["long_level_fresh"]
                & (dataframe["volume"] > 0)
            ).fillna(False)
            dataframe.loc[cond_long, "enter_long"] = 1
            dataframe.loc[cond_long, "enter_tag"] = self._entry_tags(dataframe, cond_long, True)

        if self.use_short:
            cond_short = (
                dataframe["short_entry_level"].notna()
                & stop_ok_short
                & target_ok_short
                & filt_short.fillna(False)
                # Подход сверху: предыдущее закрытие над уровнем
                & (dataframe["close"].shift(1) >= dataframe["short_entry_level"])
                # Подтверждение пробоя закрытием свечи ниже уровня с отступом
                & (dataframe["close"] < dataframe["short_entry_level"] * (1.0 - offset))
                & dataframe["short_level_fresh"]
                & (dataframe["volume"] > 0)
            ).fillna(False)
            dataframe.loc[cond_short, "enter_short"] = 1
            dataframe.loc[cond_short, "enter_tag"] = self._entry_tags(dataframe, cond_short, False)

        return dataframe

    def _entry_tags(self, dataframe: DataFrame, cond: pd.Series, is_long: bool) -> pd.Series:
        """
        Тег входа с признаками сетапа для пост-анализа сделок (ТЗ №3, 2026-09-11):
        сторона | потенциал, % («free» = цели нет) | ТФ уровня цели | возраст цели, ч |
        число живых уровней за входом | ранг ATR14% (200 баров) | знак наклона EMA50 4h |
        цена относительно EMA200 15m | риск до стоп-уровня, % («-» = уровня нет).
        Формат: L|pot=2.31|tf=1h|age=37|nb=4|atr=0.42|t4=+|t15=-|risk=2.8
        Freqtrade сохраняет enter_tag в каждой сделке результата бэктеста.
        """
        p = "long" if is_long else "short"
        sub = dataframe.loc[cond]
        pot = sub[f"{p}_potential_pct"]
        pot_s = pot.round(2).astype(str).where(pot.notna(), "free")
        tf = sub[f"{p}_target_tf"].fillna("").astype(str) if f"{p}_target_tf" in sub else \
            pd.Series("", index=sub.index)
        tf_s = tf.where(tf != "", "-")
        age = sub[f"{p}_target_age_h"] if f"{p}_target_age_h" in sub else \
            pd.Series(np.nan, index=sub.index)
        age_s = age.round(0).astype("Int64").astype(str).where(age.notna(), "-")
        nb = sub[f"{p}_n_beyond"].astype(int).astype(str) if f"{p}_n_beyond" in sub else \
            pd.Series("-", index=sub.index)
        atr = sub["atr_rank200"] if "atr_rank200" in sub else pd.Series(np.nan, index=sub.index)
        atr_s = atr.round(2).astype(str).where(atr.notna(), "-")
        t4 = sub["trend4h_slope"] if "trend4h_slope" in sub else pd.Series(np.nan, index=sub.index)
        t4_s = pd.Series(np.where(t4 > 0, "+", np.where(t4 < 0, "-", "0")), index=sub.index)
        t15_s = pd.Series(np.where(sub["close"] > sub["ema200"], "+", "-"), index=sub.index) \
            if "ema200" in sub else pd.Series("0", index=sub.index)
        risk = sub[f"{p}_risk_pct"]
        risk_s = risk.round(2).astype(str).where(risk.notna(), "-")
        return (("L" if is_long else "S") + "|pot=" + pot_s + "|tf=" + tf_s + "|age=" + age_s
                + "|nb=" + nb + "|atr=" + atr_s + "|t4=" + t4_s + "|t15=" + t15_s
                + "|risk=" + risk_s)

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Сигнальных выходов нет — работают custom_exit и custom_stoploss."""
        return dataframe

    def custom_entry_price(self, pair: str, trade: Optional[Trade], current_time: datetime,
                           proposed_rate: float, entry_tag: Optional[str], side: str,
                           **kwargs) -> float:
        """Лимитная заявка ровно по цене уровня — как BuyAtPrice/SellAtPrice оригинала."""
        if self.entry_mode == "market":      # jks9 блок D: вход рынком, цена от freqtrade
            return proposed_rate
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe is None or dataframe.empty:
            return proposed_rate
        last = dataframe.iloc[-1]
        level = last["long_entry_level"] if side == "long" else last["short_entry_level"]
        try:
            level = float(level)
        except (TypeError, ValueError):
            return proposed_rate
        if not (level > 0) or level != level:  # NaN
            return proposed_rate
        return level

    def _tp_pct(self, potential_pct: float) -> float:
        """Процент тейка от уровня входа по выбранному правилу (J4а / 2026-09-03)."""
        if self.tp_rule == "frac_or_free":
            # Решение пользователя 2026-09-03: цель есть → доля потенциала;
            # цели нет (потенциал NaN, «путь свободен») → фиксированный тейк
            if potential_pct != potential_pct:  # NaN
                return self.profit_fixed_pct
            return potential_pct * self.tp_frac
        if self.tp_rule == "frac":
            return potential_pct * self.tp_frac
        # ctrl: правило C# — доля потенциала при «узком» уровне, иначе фикс
        if potential_pct <= self.potential_split_pct:
            return potential_pct * self.profit_fraction
        return self.profit_fixed_pct

    def _stop_price(self, is_long: bool, level: float, level_stop: float,
                    rate: float, atr_abs: float) -> float:
        """
        Стоп-цена сделки по режиму (п.2 ТЗ 2026-09-04):
          level — ближайший из уровня-стопа и max_stop_pct от уровня входа, с отступом
                  за уровень (как было);
          atr   — stop_atr_mult × ATR14 сигнального бара от цены входа, не дальше
                  max_stop_pct (кап), без отступа.
        """
        max_stop = self.max_stop_pct / 100.0
        if self.stop_mode == "atr" and atr_abs == atr_abs and atr_abs > 0:
            dist = min(self.stop_atr_mult * atr_abs, rate * max_stop)
            return rate - dist if is_long else rate + dist
        stop_offset = self.stop_offset_pct / 100.0
        # "fixed" (ТЗ №3) или стоп-уровня нет (вход без обратного уровня) → ровно кап
        if self.stop_mode == "fixed" or not (level_stop == level_stop and level_stop > 0):
            return (level * (1.0 - max_stop) * (1.0 - stop_offset) if is_long
                    else level * (1.0 + max_stop) * (1.0 + stop_offset))
        if is_long:
            return max(level * (1.0 - max_stop), level_stop) * (1.0 - stop_offset)
        return min(level * (1.0 + max_stop), level_stop) * (1.0 + stop_offset)

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float,
                            time_in_force: str, current_time: datetime,
                            entry_tag: Optional[str], side: str, **kwargs) -> bool:
        """
        Финальные проверки + расчёт SL/TP сделки от фактической цены входа.

        Отказ: вход на баре выхода предыдущей сделки (реалистичный каркас, урок
        MACross); нет валидных уровней; фактический риск > max_stop×допуск;
        остаток хода до тейка < min_tp_after_entry_pct.
        """
        # ── запрет входа на том же баре, где закрылась предыдущая сделка пары ──
        if self.no_reentry_same_bar:
            bar_start = timeframe_to_prev_date(self.timeframe, current_time)
            closed = Trade.get_trades_proxy(pair=pair, is_open=False)
            last_close = max((t.close_date_utc for t in closed if t.close_date_utc), default=None)
            if last_close is not None and last_close >= bar_start:
                return False

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe is None or dataframe.empty:
            return False
        last = dataframe.iloc[-1]
        is_long = side == "long"

        prefix = "long" if is_long else "short"
        try:
            level = float(last[f"{prefix}_entry_level"])
            level_stop = float(last[f"{prefix}_stop_level"])
            potential = float(last[f"{prefix}_potential_pct"])
        except (TypeError, ValueError, KeyError):
            return False
        if not level > 0:
            return False
        # Стоп-уровень обязателен только в режиме с обратным уровнем (ТЗ №3)
        if self.require_stop_level and not level_stop > 0:
            return False
        # NaN-потенциал («путь свободен») допустим только в режиме 2026-09-03,
        # где тейк при этом фиксированный; в chrono цель обязана существовать
        if potential != potential and self.tp_rule != "frac_or_free":
            return False

        # Стоп по режиму (_stop_price): уровень с капом либо k×ATR
        atr_abs = float(last["atr14"]) if "atr14" in last.index else float("nan")
        stop_price = self._stop_price(is_long, level, level_stop, rate, atr_abs)
        risk_actual_pct = ((rate - stop_price) / rate * 100.0 if is_long
                           else (stop_price - rate) / rate * 100.0)
        if risk_actual_pct <= 0:
            return False
        if risk_actual_pct > self.max_stop_pct * self.risk_tolerance_mult:
            return False

        # Тейк от уровня входа по правилу потенциала
        tp_pct = self._tp_pct(potential)
        tp_price = level * (1.0 + tp_pct / 100.0) if is_long else level * (1.0 - tp_pct / 100.0)
        tp_room_pct = ((tp_price - rate) / rate * 100.0 if is_long
                       else (rate - tp_price) / rate * 100.0)
        if tp_room_pct < self.min_tp_after_entry_pct:
            return False

        temp_key = f"{pair}_{side}_{current_time.timestamp()}"
        self.trade_data[temp_key] = {
            "side": side,
            "entry_level": level,
            "entry_price": rate,
            "stop_price": stop_price,
            "stop_level": level_stop if level_stop == level_stop else None,
            "tp_price": tp_price,
            "potential_pct": potential,
            "atr_entry": atr_abs,
            "trail_extreme": rate,
            "trail_persisted": stop_price,
        }
        return True

    # ========== ДАННЫЕ СДЕЛКИ ==========

    def order_filled(self, pair: str, trade: Trade, order: Any, current_time: datetime,
                     **kwargs) -> None:
        """
        Перенос уровней из temp-ключа в trade.id + персист в БД сделки (ошибка #32).

        Фикс дефекта стопа (журнал §9, 2026-09-11): раньше брался ПЕРВЫЙ temp-ключ
        пары/стороны в порядке вставки — если предыдущая лимитная заявка не
        исполнилась (unfilledtimeout), её протухший ключ жил до 24 ч и новая сделка
        получала ЧУЖИЕ стоп/тейк (стоп «не срабатывал», 8 сделок 2024 за стопом).
        Теперь: только исполнение ВХОДА, берётся самый свежий ключ, все ключи
        пары/стороны удаляются.
        """
        if self.debug_reconstruct_only:
            return
        order_side = getattr(order, "ft_order_side", None)
        if order_side is not None and order_side != trade.entry_side:
            return
        side = "short" if trade.is_short else "long"
        prefix = f"{pair}_{side}_"
        keys = [k for k in self.trade_data if isinstance(k, str) and k.startswith(prefix)]
        if not keys:
            return

        def _stamp(key: str) -> float:
            try:
                return float(key.rsplit("_", 1)[-1])
            except ValueError:
                return 0.0

        newest = max(keys, key=_stamp)
        data = self.trade_data[newest]
        for k in keys:
            del self.trade_data[k]
        self.trade_data[trade.id] = data
        trade.set_custom_data(key="jks_levels", value=data)

    def _reconstruct_info(self, pair: str, trade: Trade) -> Optional[Dict[str, Any]]:
        """
        Реконструкция уровней сделки из СИГНАЛЬНОГО бара (последний бар до входа) —
        ремень безопасности при потере trade_data/custom_data (дефект §7.5-1:
        сделка жила на аварийном стопе −10% вместо уровневого). Подход = durable-фикс
        ошибки #32 PPR-линий.
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe is None or dataframe.empty:
            return None
        rows = dataframe.loc[dataframe["date"] < trade.open_date_utc]
        if rows.empty:
            return None
        last = rows.iloc[-1]
        is_long = not trade.is_short
        prefix = "long" if is_long else "short"
        try:
            level = float(last[f"{prefix}_entry_level"])
            level_stop = float(last[f"{prefix}_stop_level"])
            potential = float(last[f"{prefix}_potential_pct"])
        except (TypeError, ValueError, KeyError):
            return None
        if not level > 0:
            return None
        if self.require_stop_level and not level_stop > 0:
            return None
        atr_abs = float(last["atr14"]) if "atr14" in last.index else float("nan")
        stop_price = self._stop_price(is_long, level, level_stop, trade.open_rate, atr_abs)
        tp_pct = self._tp_pct(potential)
        tp_price = (level * (1.0 + tp_pct / 100.0) if is_long
                    else level * (1.0 - tp_pct / 100.0))
        info: Dict[str, Any] = {
            "side": "long" if is_long else "short",
            "entry_level": level,
            "entry_price": trade.open_rate,
            "stop_price": stop_price,
            "stop_level": level_stop if level_stop == level_stop else None,
            "tp_price": tp_price,
            "potential_pct": potential,
            "atr_entry": atr_abs,
            "trail_extreme": trade.open_rate,
            "trail_persisted": stop_price,
            "reconstructed": True,
        }
        trade.set_custom_data(key="jks_levels", value=info)
        return info

    def _get_info(self, pair: str, trade: Trade) -> Optional[Dict[str, Any]]:
        """Уровни сделки: кэш → custom_data (рестарт) → реконструкция из сигнального бара."""
        info = self.trade_data.get(trade.id)
        if info is not None:
            return info
        stored = trade.get_custom_data(key="jks_levels")
        if stored:
            info = dict(stored)
            info.setdefault("trail_extreme", trade.open_rate)
            info.setdefault("trail_persisted", info.get("stop_price", trade.open_rate))
        else:
            info = self._reconstruct_info(pair, trade)
            if info is None:
                return None
        self.trade_data[trade.id] = info
        return info

    # ========== СТОП ==========

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, after_fill: bool,
                        **kwargs) -> Optional[float]:
        """
        Стоп = дальний рубеж из уровня и трейлинга 1% от экстремума сделки; двигается
        только в сторону прибыли. Нет данных по сделке → None (НЕ 1: иначе зомби).
        """
        info = self._get_info(pair, trade)
        if info is None:
            return None

        stop_price = float(info["stop_price"])
        is_long = not trade.is_short

        # Экстремум сделки — ТОЛЬКО по закрытым свечам С МОМЕНТА ВХОДА (как
        # _closed_peak_r в MACrossBaseline). Последняя свеча датафрейма на баре
        # входа — ещё СИГНАЛЬНАЯ (до сделки): её high/low завышали бы экстремум.
        closed = self._trade_closed_bars(pair, trade, current_time)
        if closed is not None and not closed.empty:
            if is_long:
                info["trail_extreme"] = max(
                    float(info.get("trail_extreme", trade.open_rate)),
                    float(closed["high"].max()),
                )
            else:
                info["trail_extreme"] = min(
                    float(info.get("trail_extreme", trade.open_rate)),
                    float(closed["low"].min()),
                )

        if self.trailing_pct > 0:
            trail = self.trailing_pct / 100.0
            extreme = float(info.get("trail_extreme", trade.open_rate))
            new_stop = (max(stop_price, extreme * (1.0 - trail)) if is_long
                        else min(stop_price, extreme * (1.0 + trail)))
        else:
            # трейл отключён (jks.trailing_pct = 0): стоп остаётся на уровне
            new_stop = stop_price

        # Персист сдвинутого стопа — рестарт не откатывает трейлинг назад
        persisted = float(info.get("trail_persisted", stop_price))
        if persisted > 0 and abs(new_stop - persisted) / persisted > 0.002:
            info["trail_persisted"] = new_stop
            payload = dict(info)
            payload["stop_price"] = new_stop
            trade.set_custom_data(key="jks_levels", value=payload)

        # Стоп уже по ту сторону цены — отдаём управление рынку
        if (is_long and new_stop >= current_rate) or (not is_long and new_stop <= current_rate):
            return None
        return stoploss_from_absolute(
            new_stop, current_rate=current_rate, is_short=trade.is_short,
            leverage=trade.leverage,
        )

    # ========== ВЫХОД ==========

    def _trade_closed_bars(self, pair: str, trade: Trade,
                           current_time: datetime) -> Optional[DataFrame]:
        """Закрытые свечи СДЕЛКИ: от бара входа (включительно) до текущего (исключая).

        Бар входа закрыт к моменту первого вызова колбэков на следующем баре.
        На самом баре входа возвращает пустой срез — сигнальная свеча (до сделки)
        в проверках тейка/трейла участвовать не должна (дефект «мгновенного тейка»,
        найден на батче jks3: 4 сделки duration=0 с минусовым jks_take_profit).
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe is None or dataframe.empty:
            return None
        return dataframe[
            (dataframe["date"] >= trade.open_date_utc)
            & (dataframe["date"] < timeframe_to_prev_date(self.timeframe, current_time))
        ]

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        """Тейк по касанию расчётной цены закрытыми свечами СДЕЛКИ + тайм-барьер."""
        info = self._get_info(pair, trade)
        if info is None:
            return None

        is_long = not trade.is_short
        tp_price = float(info["tp_price"])

        # Страховка стопа (§7.6, сделка 08.08: вход в вертикальное движение —
        # цена за стопом уже на ПЕРВОМ баре, custom_stoploss ветку «стоп по ту
        # сторону» отдаёт None и уровневый стоп не взводится вовсе): цена
        # пересекла stop_price → немедленный выход по рынку.
        stop_price = float(info["stop_price"])
        if (is_long and current_rate <= stop_price) or \
                (not is_long and current_rate >= stop_price):
            return "jks_stop_market"

        closed = self._trade_closed_bars(pair, trade, current_time)
        touched = False
        if closed is not None and not closed.empty:
            touched = (float(closed["high"].max()) >= tp_price if is_long
                       else float(closed["low"].min()) <= tp_price)

        if self.exit_mode == "runner":
            # п.1 ТЗ 2026-09-04: после касания tp НЕ выходим — держим (порт runner
            # MACrossBaseline): взвод = закрытые бары сделки коснулись tp_price;
            # выход — откат закрытия от закрытого пика ≥ runner_trail_atr × ATR входа
            # (trailc) ЛИБО runner_opp_candles подряд свечей против позиции ЛИБО потолок
            # runner_cap_bars. До взвода — стоп + тайм-барьер как в режиме tp.
            if touched:
                if len(closed) >= self.runner_cap_bars:
                    return "runner_cap"
                d = 1.0 if is_long else -1.0
                n_opp = self.runner_opp_candles
                if n_opp > 0 and len(closed) >= n_opp:
                    tail = closed.iloc[-n_opp:]
                    if bool((((tail["close"] - tail["open"]) * d) < 0).all()):
                        return "runner_opp"
                atr_entry = float(info.get("atr_entry") or 0.0)
                if atr_entry > 0 and self.runner_trail_atr > 0:
                    peak = float(closed["high"].max() if is_long else closed["low"].min())
                    last_close = float(closed["close"].iloc[-1])
                    if (peak - last_close) * d / atr_entry >= self.runner_trail_atr:
                        return "runner_trailc"
                return None
        elif touched:
            return "jks_take_profit"

        if self.max_trade_hours > 0:
            if current_time - trade.open_date_utc >= timedelta(hours=self.max_trade_hours):
                return "jks_time_exit"
        return None

    # custom_exit_price удалён (2026-09-03): при market-выходах не вызывается.
    # История: лимитный вариант (и вариант «лимит со спред-кроссом») не работал —
    # freqtrade клампит цену к диапазону свечи, на вертикальном движении ордер
    # не исполнялся барами и блокировал стоп (журнал §7.5–§7.6).

    # ========== ПРОЧЕЕ ==========

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: Optional[str],
                 side: str, **kwargs) -> float:
        """Фиксированное плечо линии (пре-регистрация §1.1: 1)."""
        return min(self.leverage_value, max_leverage)

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        """Чистка temp-ключей старше 24h (лимитный вход мог не исполниться)."""
        stale = []
        for key in list(self.trade_data.keys()):
            if isinstance(key, str) and "_" in key:
                try:
                    if current_time.timestamp() - float(key.rsplit("_", 1)[-1]) > 86400:
                        stale.append(key)
                except (ValueError, IndexError):
                    pass
        for key in stale:
            self.trade_data.pop(key, None)

    def version(self) -> str:
        return "jks-2.0.0"

    plot_config = {
        "main_plot": {
            "long_entry_level": {"color": "#00aa00"},
            "long_target_level": {"color": "#66ff66"},
            "long_stop_level": {"color": "#aa0000"},
            "short_entry_level": {"color": "#aa6600"},
            "short_target_level": {"color": "#ffaa66"},
            "short_stop_level": {"color": "#0000aa"},
            # Лестница ЖИВЫХ уровней (режим nearest_alive): все живые
            # сопротивления/поддержки вокруг цены, не только уровни сделки
            "ema200": {"color": "#f0a30a"},
            "lvl_up_1": {"color": "#cc4444"},
            "lvl_up_2": {"color": "#995555"},
            "lvl_up_3": {"color": "#664444"},
            "lvl_dn_1": {"color": "#44cc44"},
            "lvl_dn_2": {"color": "#559955"},
            "lvl_dn_3": {"color": "#446644"},
        },
        "subplots": {
            "Потенциал / риск, %": {
                "long_potential_pct": {"color": "green"},
                "long_risk_pct": {"color": "red"},
            },
        },
    }
