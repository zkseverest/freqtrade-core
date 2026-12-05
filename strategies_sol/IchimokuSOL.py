"""
IchimokuSOL — СОБСТВЕННЫЙ движок линии SOL/USDT:USDT (perp, 1h). Ишимоку (PA-гейт) +
=====================================================================================

Написана С НУЛЯ (не наследник цепочки PPRFreqAI_1h_ATR_* — feedback_engine_from_scratch:
для новых исследований легаси-цепочка из 180+ файлов не нужна). Переиспользуются ТОЛЬКО
общие библиотеки-кирпичи: fl_*.py (Feature Lab модули, скопированы в strategies/) и модель
XGBoostRegressorMultiTarget — это общая инфраструктура проекта, а не PPR-специфичный код.

ЛОГИКА ВХОДА (Ишимоку как PA-гейт, единая точка истины — analytics/signals/ichimoku_{long,short}.py):
  Классические 3 условия одновременно (аналог PPR-гейта, но РЕЖИМ, не разовое событие):
    1. Цена НАД/ПОД облаком (Senkou A/B, спроецированным через shift(26))
    2. Tenkan(9) относительно Kijun(26) — состояние TK
    3. Chikou-подтверждение: close vs close.shift(26)
  ФОРМУЛЫ ЗДЕСЬ ПРОДУБЛИРОВАНЫ 1:1 из analytics/signals/ichimoku_long.py / ichimoku_short.py
  (в FreqAI-контейнере нет analytics/ — см. прецедент ExtremaFreqAI_S2.py). При правке
  сигнала — править ОБА места.

ДВОЙНОЙ ТАРГЕТ (double target, XGBoostRegressorMultiTarget):
  T1 &-trend_slope — знаковый наклон траектории цены (ATR-нормированный), точки
                     [N/4, N/2, 3N/4, N] баров (см. price_trajectory.py mode="slope").
                     Ишимоку — трендследящая система → нужен ЗНАКОВЫЙ направленный таргет.
  T2 &-vol_ratio    — режим волатильности (atr_ratio: future_vol/current_vol − 1), см.
                     analytics/target_lab/targets/atr_ratio.py. Направление-агностичен,
                     гейтится порогами entry_params.vol_gate_min/vol_gate_max (можно
                     инвертировать — торговать в зоне сжатия, как DT-A).
  N задаётся ОДНИМ параметром freqai.dt_params.horizon — используется И для T1
  (traj_points = [N/4,N/2,3N/4,N]), И для T2 (atr_ratio horizon=N), И должно совпадать
  с freqai.feature_parameters.label_period_candles (иначе ValueError: Length mismatch, #4/#6/#9).

ФИЧИ: config-driven fl_groups (freqai.fl_groups) — набор групп Feature Lab, опционально
  подрезанный feature_keep (имена "{group}__{col}"). Без hardcode — Feature Lab Phase 0/1
  подбирает состав без правки кода (см. PPRFreqAI_1h_ATR_v23_dtfl.py, тот же паттерн).

ВЫХОД: ATR-барьер (confirm_trade_entry → trade_data), НЕ структурный (у Ишимоку нет
  единой "предыдущей свечи" как у PPR) — SL = entry∓sl_atr_mult×ATR14, TP = entry±tp_atr_mult×ATR14.
  custom_stoploss ВСЕГДА return None когда нет данных (не return 1 — иначе зомби, ошибка).
  bot_loop_start: чистка temp_key (24h) + восстановление trade_data после рестарта (ошибка #32).

САЙЗИНГ ОТ ПРЕДСКАЗАНИЯ (модификация, 2026-07-21, по умолчанию ВЫКЛ): entry_params.use_pred_sizing
  включает custom_stake_amount — линейная интерполяция стейка между sizing_min_stake/sizing_max_stake
  в диапазоне [sizing_pred_floor, sizing_pred_cap]. Источник — entry_params.sizing_source:
    "meta" (деф.) — по предсказанию меты &-trend_slope (R-confidence), ПРЯМАЯ связь:
        выше предсказанный исход → больше стейк. Дефолты floor=meta_min_r, cap=floor+1R.
    "mae"        — по предсказанию MAE-головы &-mae (ожидаемый ход ПРОТИВ позиции в R),
        связь ИНВЕРТИРОВАНА: ниже предсказанный риск → больше стейк. Дефолты floor=0.0,
        cap=mae_veto_max (порог вето; на грани вето стейк минимален).
  Работает с регрессионными головами; при отсутствии нужной колонки/NaN — безопасный fallback
  на proposed_stake. Замер на ETH RR2.5-a@0.7 (2026-07-21): source="meta" даёт прирост на
  2024/2025 сверх контроля равной экспозиции, но проигрывает контролю на H1-2026 (ранжирование
  меты там инвертируется). source="mae" — см. журнал.

LONG-ONLY / SHORT-ONLY С ПОЛНЫМ РАЗДЕЛЕНИЕМ (модификация, 2026-07-21): entry_params.side_mode
  ("both" деф. | "long_only" | "short_only"). В отличие от enable_long/enable_short (которые режут
  только ВХОД, диагностика D1), side_mode маскирует исключённую сторону НА УРОВНЕ ГЕЙТА до всех
  потребителей — меток (meta/MAE/classifier), sample-weight mark-фич и визуализации: бары
  исключённой стороны становятся "вне паттерна" везде, включая обучение. Это даёт настоящее
  разделение "по признакам/обучению/свипам" ТОЛЬКО в комбинации с отдельными конфигами
  (свой identifier/fl_groups/feature_keep на long_only и на short_only — разделение по фичам и
  порогам возникает из независимости конфигов, а не из кода). НЕ протестировано.

Журнал: user-data-ai/strategies/IchimokuFreqAI_1h_SOL.md
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import (
    IStrategy,
    IntParameter,
    DecimalParameter,
    stoploss_from_absolute,
)

logger = logging.getLogger(__name__)

sys.path.insert(0, os.path.dirname(__file__))
# Все доступные FL-модули (кроме orderflow/orderflow_intrabar — нет feather-данных для ETH,
# и f0 — служебный инкумбент-бейзлайн, не часть FL-реестра). 20 групп для Feature Lab screening.
import fl_changepoint  # noqa: E402  (CUSUM-группа, добавлена в линию SOL 2026-07-22)
import fl_divergence, fl_ichimoku, fl_ichimoku_ext, fl_impulse, fl_interactions, fl_levels  # noqa: E402
import fl_macd_extended, fl_microstructure, fl_momentum, fl_multi_timeframe  # noqa: E402
import fl_prediction_proxy, fl_regime, fl_returns, fl_sequence_patterns, fl_smart_money  # noqa: E402
import fl_speed, fl_strategy_metrics, fl_swing_position, fl_time_features, fl_trend  # noqa: E402
import fl_volatility, fl_volume  # noqa: E402

_FL_MODULES = [
    fl_changepoint,
    fl_divergence, fl_ichimoku, fl_ichimoku_ext, fl_impulse, fl_interactions, fl_levels,
    fl_macd_extended, fl_microstructure, fl_momentum, fl_multi_timeframe, fl_prediction_proxy,
    fl_regime, fl_returns, fl_sequence_patterns, fl_smart_money, fl_speed, fl_strategy_metrics,
    fl_swing_position, fl_time_features, fl_trend, fl_volatility, fl_volume,
]
_REGISTRY: Dict[str, Any] = {m.GROUP: m.build for m in _FL_MODULES}
_SRC_COLS = ("date", "open", "high", "low", "close", "volume")
# Минимум баров для rolling/ta внутри FL-модулей.
# 1200 (а не 300) — требование группы `multi_timeframe` в LIVE (найдено при деплое bot24,
# 2026-08-03): FreqAI подаёт в feature_engineering короткое окно, и после ресэмпла
#   • 4h: нужно ≥200 свечей для ta.ema(length=200) — иначе pandas_ta возвращает None → TypeError;
#   • 1d: нужен >20 свечей, иначе блок 1д не эмитится вовсе и пропадает `1d_atr_pct` из набора
#     → FreqAI падает с "different features furnished by current strategy".
# 1200 баров 1h = 300 свечей 4h и 50 свечей 1d — оба условия выполнены с запасом.
# На БЭКТЕСТ не влияет: там orig_len — тысячи баров, паддинг не срабатывает вовсе.
_FL_MIN_HIST = 1200
_EPS = 1e-8


class IchimokuSOL(IStrategy):
    """Классический Ишимоку (PA-гейт) + FreqAI XGBoost double-target (ETH/USDT:USDT, 4h)."""

    INTERFACE_VERSION = 3
    timeframe = "1h"
    can_short = True
    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = True
    minimal_roi = {"0": 100}  # custom_exit управляет выходом — ROI не должен закрывать раньше
    stoploss = -0.10  # fallback конфига; реальный SL — custom_stoploss (ATR, ниже)
    use_custom_stoploss = True
    startup_candle_count = 400  # >= _FL_MIN_HIST с запасом под rolling(52)/rolling(200)

    # ── Визуализация FreqUI ──
    # Линии Ишимоку + заливка облака (senkou_a→senkou_b) + scatter-маркеры РЕАЛЬНЫХ точек
    # входа (onset-бар состояния — не вся state-полоса). Колонки эмитятся в populate_indicators.
    plot_config = {
        "main_plot": {
            "tenkan_line": {"color": "#2962ff"},          # Tenkan (9)
            "kijun_line": {"color": "#b71c1c"},           # Kijun (26)
            # Облако: линию senkou_a заливаем до senkou_b (действующее облако, shift(26))
            "senkou_a": {"color": "rgba(38,166,154,0.4)", "fill_to": "senkou_b"},
            "senkou_b": {"color": "rgba(239,83,80,0.4)"},
            # Точки входа базовой стратегии (цена на onset-баре, иначе NaN)
            "entry_long_marker": {
                "color": "#00e676", "type": "scatter", "scatterSymbolSize": 9,
            },
            "entry_short_marker": {
                "color": "#ff1744", "type": "scatter", "scatterSymbolSize": 9,
            },
        },
        "subplots": {
            # ML-предсказания под свечами (своя шкала). Гейт входа: meta > 0 И vol > порог.
            "ML meta (исход в R)": {
                "pred_meta": {"color": "#7e57c2"},
                "meta_threshold": {"color": "#9e9e9e"},  # порог meta_min_r (гейт)
            },
            "ML vol (перцентиль)": {
                "pred_vol": {"color": "#26a69a"},
                "vol_threshold": {"color": "#9e9e9e"},  # порог vol_gate_min
            },
        },
    }

    # ── Параметры входа (ML-гейт поверх Ишимоку PA-гейта) ──
    min_slope_long = DecimalParameter(0.0, 0.20, default=0.02, decimals=3, space="buy")
    min_slope_short = DecimalParameter(0.0, 0.20, default=0.02, decimals=3, space="buy")

    # ── ATR-барьер выхода ──
    sl_atr_mult = DecimalParameter(1.0, 3.0, default=1.5, decimals=2, space="sell")
    tp_atr_mult = DecimalParameter(2.0, 6.0, default=3.0, decimals=2, space="sell")
    max_trade_hours = IntParameter(24, 240, default=96, space="sell")

    def __init__(self, config: Dict[str, Any] = None) -> None:
        super().__init__(config)
        self.trade_data: Dict[Any, Dict[str, Any]] = {}

        _fr = self.config.get("freqai", {})
        self.fl_groups: list = list(_fr.get("fl_groups", ["ichimoku", "volatility", "time"]))
        unknown = [g for g in self.fl_groups if g not in _REGISTRY]
        if unknown:
            raise ValueError(
                f"freqai.fl_groups: неизвестные группы {unknown}; доступно: {sorted(_REGISTRY)}"
            )

        _dp = _fr.get("dt_params", {})
        self.horizon: int = int(_dp.get("horizon", 24))  # баров 4h; ДОЛЖНО = label_period_candles
        # Отдельный горизонт vol-таргета (анализ трейдов 2026-07-14: медиана жизни трейда 10ч ≪
        # общего горизонта 72 → рассинхрон. vol_horizon позволяет мерить будущую волу на окне,
        # близком к жизни сделки). По умолчанию = horizon (обратная совместимость).
        self.vol_horizon: int = int(_dp.get("vol_horizon", self.horizon))
        self.atr_period: int = int(_dp.get("atr_period", 14))
        self.traj_clip: float = float(_dp.get("traj_clip", 8.0))  # клип в ATR-единицах
        # T-D: явные точки траектории T1 (синхронизация горизонта таргета с горизонтом
        # удержания, урок traj_short §12f). Пусто → вывод из horizon как раньше
        # ([N/4,N/2,3N/4,N]). Максимальная точка обязана быть ≤ horizon (= label_period_candles),
        # иначе Length mismatch (#4/#6/#9).
        self.traj_points: list = [int(x) for x in _dp.get("traj_points", [])]
        if self.traj_points and max(self.traj_points) > self.horizon:
            raise ValueError(
                f"dt_params.traj_points={self.traj_points}: max точка "
                f"{max(self.traj_points)} > horizon={self.horizon} (label_period_candles)"
            )

        _ep = _fr.get("entry_params", {})
        # T2 vol-гейт: нижняя/верхняя граница режима волатильности (None = без ограничения).
        # Направление-агностичен: применяется симметрично к long и short.
        self.vol_gate_min: float = float(_ep.get("vol_gate_min", -999.0))
        _vmax = _ep.get("vol_gate_max", None)
        self.vol_gate_max: Optional[float] = float(_vmax) if _vmax is not None else None
        # Хардкод-коридор СЫРОГО ATR% (ATR14/close) — НЕ ML (анализ трейдов 2026-07-14: эдж в
        # коридоре [0.90-1.35%], 8/10 кварталов E>0; >1.35% стабильно убыточно). None = выкл.
        _abmin = _ep.get("atr_band_min", None)
        self.atr_band_min: Optional[float] = float(_abmin) if _abmin is not None else None
        _abmax = _ep.get("atr_band_max", None)
        self.atr_band_max: Optional[float] = float(_abmax) if _abmax is not None else None

        # Перенос стопа в безубыток (гипотеза пользователя 2026-07-19): когда сделка проходит
        # be_trigger_r × R в нашу сторону, стоп переносится на цену входа + be_offset_r × R
        # (офсет покрывает комиссии/проскальзывание). 0 = выключено. Метку модели НЕ меняет —
        # это чисто слой управления позицией, поэтому переобучение не требуется.
        self.be_trigger_r: float = float(_ep.get("be_trigger_r", 0.0))
        self.be_offset_r: float = float(_ep.get("be_offset_r", 0.0))

        # Карман-гейты (дерево решений по 599 сделкам, 2026-07-14; пороги ПРЕДЗАРЕГИСТРИРОВАНЫ
        # в fl_interactions.py, деньгами до 2026-07-16 не проверялись — НЕ ML, сырые индикаторы):
        #   "pockets"    — вход только в карманах: (chop14<=56 & ATR%>1.26) | (chop14>56 & ADX14>21)
        #   "block_dead" — вход везде, КРОМЕ «тихого болота»: chop14<=56 & ATR%<=1.26 (WR 31%)
        #   None — выключено. ATR% = ATR14/close*100 (проценты, как в дереве/fl_interactions).
        _pg = _ep.get("pocket_gate", None)
        self.pocket_gate: Optional[str] = str(_pg) if _pg is not None else None
        if self.pocket_gate not in (None, "pockets", "block_dead"):
            raise ValueError(
                f"entry_params.pocket_gate='{self.pocket_gate}' недопустим; "
                f"null|'pockets'|'block_dead'"
            )

        # G3 (Interactions_Research §8, 2026-07-18) — контекст-каналы применения интеракций
        # БЕЗ участия модели (предсказания не трогаем, переобучение не требуется):
        #   G3a ctx_dyn_k: динамический мета-порог. meta_min_r_eff(t) =
        #       meta_min_r − k·(perc200(i2_kurtcalm_cvd) − 0.5)·2 — порог МЯГЧЕ при высоком
        #       хвост-чемпионе (tail-lift +0.21..0.26R, G1), ЖЁСТЧЕ при низком. 0 = выкл.
        #   G3b ctx_veto_q: вето входа при perc200(i2_compression_adx) > q — «сжатие ×
        #       сильный тренд → взрывной ход против» (IC против MAE-8ч +0.115, G2). 0 = выкл.
        self.ctx_dyn_k: float = float(_ep.get("ctx_dyn_k", 0.0))
        self.ctx_veto_q: float = float(_ep.get("ctx_veto_q", 0.0))

        # Пороги T1/RR/тайм-экзит — переопределяемы через entry_params (свип без hyperopt-файлов,
        # конвенция DT.py); если ключа нет в конфиге — используется default соответствующего
        # IntParameter/DecimalParameter (обратная совместимость со старыми конфигами).
        self.min_slope_long_val: float = float(_ep.get("min_slope_long", self.min_slope_long.value))
        self.min_slope_short_val: float = float(_ep.get("min_slope_short", self.min_slope_short.value))
        self.sl_atr_mult_val: float = float(_ep.get("sl_atr_mult", self.sl_atr_mult.value))
        self.tp_atr_mult_val: float = float(_ep.get("tp_atr_mult", self.tp_atr_mult.value))

        # ── РАЗВЕДЕНИЕ БАРЬЕРОВ МЕТКИ И ИСПОЛНЕНИЯ (гипотеза пользователя 2026-07-31) ──
        # Идея: учить модель на БОЛЕЕ ДАЛЬНЕЙ цели («угадывай ход с запасом»), а тейк в реальной
        # торговле брать БЛИЖЕ («подстрахуюсь и возьму меньше»). Мотив — контроль te36 Блока 2:
        # деградацию контрольного периода при RR2.5 давал удлинённый тейк В ИСПОЛНЕНИИ, а не
        # удержание; здесь исполнение остаётся прежним, меняется только цель обучения.
        # dt_params.label_{sl,tp}_atr_mult — барьеры ТОЛЬКО для меток (мета/MAE/uniq/attr/класс).
        # По умолчанию равны исполнительным → полная обратная совместимость (контроль корректности).
        _dp_lab = _fr.get("dt_params", {})
        self.label_sl_atr_mult: float = float(
            _dp_lab.get("label_sl_atr_mult", self.sl_atr_mult_val))
        self.label_tp_atr_mult: float = float(
            _dp_lab.get("label_tp_atr_mult", self.tp_atr_mult_val))
        if self.label_sl_atr_mult <= 0 or self.label_tp_atr_mult <= 0:
            raise ValueError(
                f"dt_params.label_sl/tp_atr_mult должны быть >0; получено "
                f"{self.label_sl_atr_mult}/{self.label_tp_atr_mult}")
        self.max_trade_hours_val: int = int(_ep.get("max_trade_hours", self.max_trade_hours.value))
        # Отключение стороны (диагностика D1 — атрибуция long/short; по умолчанию обе включены)
        self.enable_long: bool = bool(_ep.get("enable_long", True))
        self.enable_short: bool = bool(_ep.get("enable_short", True))

        # Полное разделение long/short (модификация 2026-07-21): в отличие от enable_long/short
        # (режут только ВХОД), side_mode маскирует исключённую сторону НА УРОВНЕ ГЕЙТА до всех
        # потребителей (метки meta/MAE/classifier, sample-weight mark-фичи, визуализация) — бары
        # исключённой стороны становятся "вне паттерна" везде, в т.ч. в обучении. Полное разделение
        # по признакам/порогам/свипам достигается ТОЛЬКО в комбинации с раздельными конфигами
        # (свой identifier/fl_groups/feature_keep на long_only и на short_only).
        self.side_mode: str = str(_ep.get("side_mode", "both")).lower()
        if self.side_mode not in ("both", "long_only", "short_only"):
            raise ValueError(
                f"entry_params.side_mode='{self.side_mode}' недопустим; "
                f"разрешено: 'both'|'long_only'|'short_only'"
            )

        # Стиль входа (исследование входного слоя, журнал 2026-07-04):
        #   "state"    — дефолт: вход на ЛЮБОМ баре, где активно Ишимоку-состояние (как было);
        #   "onset"    — только на ПЕРВОМ баре включения состояния (свежий пробой/кросс);
        #   "pullback" — состояние активно И откат к Kijun с закрытием обратно
        #                (long: low<=kijun & close>kijun; short: high>=kijun & close<kijun).
        self.entry_style: str = str(_ep.get("entry_style", "state")).lower()
        if self.entry_style not in ("state", "onset", "pullback"):
            raise ValueError(
                f"entry_params.entry_style='{self.entry_style}' недопустим; "
                f"разрешено: 'state'|'onset'|'pullback'"
            )
        # Кулдаун реентри: запрет нового входа N часов после ЗАКРЫТИЯ предыдущей сделки
        # по паре (0 = выключен). Против серий стоп→реентри в пиле.
        self.reentry_cooldown_hours: float = float(_ep.get("reentry_cooldown_hours", 0.0))

        # T-A (meta-labeling): первичный таргет. "trend_slope" (дефолт, как было) |
        # "meta_outcome" — исход СЕТАПА: симуляция нашей же сделки (вход close, SL/TP по
        # sl/tp_atr_mult, окно meta_horizon баров) от КАЖДОГО бара с активным Ишимоку-
        # состоянием, в R-единицах: +tp/sl (≈+2R) при TP-first, −1R при SL-first, частичный
        # клипованный R при таймауте; вне состояния — 0. Пишется В ТУ ЖЕ колонку
        # &-trend_slope (конвенция DT-движка: имя сохраняем, downstream работает).
        self.primary_target: str = str(_fr.get("primary_target", "trend_slope")).lower()
        if self.primary_target not in ("trend_slope", "meta_outcome"):
            raise ValueError(
                f"freqai.primary_target='{self.primary_target}' недопустим; "
                f"разрешено: 'trend_slope'|'meta_outcome'"
            )
        # Окно симуляции сетапа в барах (≈ горизонт удержания; te72 = 18 баров 4h).
        # Обязано быть ≤ horizon (= label_period_candles).
        self.meta_horizon: int = int(_dp.get("meta_horizon", 18))
        if self.meta_horizon > self.horizon:
            raise ValueError(
                f"dt_params.meta_horizon={self.meta_horizon} > horizon={self.horizon}"
            )
        # Порог входа по предсказанному R (для обеих сторон: метка уже направленная).
        self.meta_min_r: float = float(_ep.get("meta_min_r", 0.0))
        # Classifier-режим (вариант 2): мета-метка = 3 класса {tp/sl/timeout} first-hit по
        # Ишимоку-направлению (модель XGBoostClassifierSW). При True set_freqai_targets пишет
        # ТОЛЬКО &-cls_m3 (single-target classifier, vol-головы нет). Гейт: P(tp) > cls_tp_min.
        self.use_classifier: bool = bool(_dp.get("use_classifier", False))
        self.cls_tp_min: float = float(_ep.get("cls_tp_min", 0.5))
        # Форма классификаторной метки (де Прадо, 2026-07-24): "m3" — 3 класса
        # {tp/sl/timeout} (как было), "binary" — ДВА класса {tp/no}: 'tp' = TP-барьер первым
        # в сторону гейта, 'no' = SL-first ИЛИ таймаут (SL+timeout слиты в один класс).
        # Мотив: при слабых признаках одна решающая граница вместо двух → меньше дисперсии,
        # калиброванная P(tp) для порога/сайзинга (каноническая мета-маркировка: сторона от
        # гейта, вторичная модель отвечает только «действовать/пропустить»). Действует и в
        # use_classifier (соло), и в use_dual_family (класс + MAE-вето регрессией).
        self.meta_class_mode: str = str(_dp.get("meta_class_mode", "m3")).lower()
        if self.meta_class_mode not in ("m3", "binary", "money"):
            raise ValueError(
                f"dt_params.meta_class_mode='{self.meta_class_mode}' недопустим; "
                f"'m3'|'binary'|'money'"
            )
        # Ручные лаги признаков (штатный include_shifted_candles НЕ работает: наши фичи в
        # feature_engineering_standard, а FreqAI шифтит фичи из expand-хуков). feature_lags=N →
        # добавляем к каждой %-фиче (кроме _mark) копии shift(1..N).
        self.feature_lags: int = int(_dp.get("feature_lags", 0))
        # MAE-veto голова (2026-07-14): предсказывает max ход ПРОТИВ позиции (в R) за первые
        # mae_horizon баров. Мотив: 73% стоп-сделок идут в минус сразу (MFE med 0.50R) —
        # снайперский фильтр немедленного удара. Вето входа: pred_mae > mae_veto_max.
        self.use_mae_target: bool = bool(_dp.get("use_mae_target", False))
        self.mae_horizon: int = int(_dp.get("mae_horizon", 8))
        _mvm = _ep.get("mae_veto_max", None)
        self.mae_veto_max: Optional[float] = float(_mvm) if _mvm is not None else None
        # Второй мета-горизонт (матрица 2026-07-15): та же triple-barrier метка, но окно
        # meta_horizon_2 баров (напр. 12 против основных 24) → голова &-meta2. Логика гейта
        # meta_gate_logic: "or" — вход если ЛЮБОЙ горизонт уверен («цель до 12ч ЛИБО до 24ч»),
        # "and" — оба. 0 = выключено.
        self.meta_horizon_2: int = int(_dp.get("meta_horizon_2", 0))
        self.meta2_min_r: float = float(_ep.get("meta2_min_r", 0.6))
        self.meta_gate_logic: str = str(_ep.get("meta_gate_logic", "or")).lower()
        if self.meta_gate_logic not in ("or", "and"):
            raise ValueError(
                f"entry_params.meta_gate_logic='{self.meta_gate_logic}' недопустим; 'or'|'and'"
            )
        # M6 (матрица 2026-07-16): двухсемейная модель — регрессионные головы (мета/vol/MAE)
        # И 3-классовая метка &-cls_m3 в ОДНОМ обучении (модель XGBoostDualFamilySW).
        # Гейт входа: (pred_meta > meta_min_r) <dual_gate_logic> (P(tp) > cls_tp_min),
        # поверх — MAE-вето как обычно. Мотив: скрин комбинаций 2026-07-15 — OR двух семейств
        # даёт максимум прибыли ((Ri>0.7 OR C>0.4) & MAE<1.0 = +31.8R/37.0R/23.7R).
        self.use_dual_family: bool = bool(_dp.get("use_dual_family", False))
        self.dual_gate_logic: str = str(_ep.get("dual_gate_logic", "or")).lower()
        if self.dual_gate_logic not in ("or", "and"):
            raise ValueError(
                f"entry_params.dual_gate_logic='{self.dual_gate_logic}' недопустим; 'or'|'and'"
            )
        if self.use_dual_family and self.use_classifier:
            raise ValueError("use_dual_family и use_classifier взаимоисключающие")
        # Имя колонки вероятности = имя позитивного класса: 'tp' для m3/binary, 'win' для money.
        # Читается и соло-классификатором, и dual-гейтом (иначе money+dual молча не нашёл бы
        # вероятность и не выставил ни одного входа).
        self.cls_pos_col: str = "win" if self.meta_class_mode == "money" else "tp"
        # MAE в соло-classifier режиме НЕ РАБОТАЕТ и раньше игнорировался МОЛЧА:
        # set_freqai_targets при use_classifier делает ранний выход (метка &-mae не
        # создаётся), а _populate_entry_classifier не содержит вето. Конфиги Э5/Э6/Э7
        # несли use_mae_target=true / mae_veto_max=0.9 и были поняты как «вето работает»
        # (журнал 2026-08-05). Падаем громко: MAE + классификатор — только use_dual_family.
        if self.use_classifier and (self.use_mae_target or self.mae_veto_max is not None):
            raise ValueError(
                "use_classifier=true несовместим с MAE: соло-классификатор не создаёт "
                "метку &-mae и не применяет вето (ключи игнорировались бы МОЛЧА). "
                "Убери dt_params.use_mae_target и entry_params.mae_veto_max, либо "
                "используй dt_params.use_dual_family=true (класс + MAE-регрессия)."
            )

        # ── Э2 (López de Prado гл.4): веса-уникальности события меты ──
        # use_uniqueness_weights: писать метку &-uniq (средняя уникальность ū_i события).
        #   Модель XGBoostRegressorSOLUniq исключает &-uniq из целей и умножает на неё
        #   sample_weight (после нормировки к среднему 1.0). Перекрытие меток ū≈0.13 →
        #   без весов модель запоминает кластеры (Э0: train-IC 0.78, test-IC ≈0).
        # uniqueness_const: контроль корректности — ū принудительно = 1.0 на всех барах;
        #   после mean-1 нормировки веса не меняются → обязан воспроизвести baseline.
        self.use_uniqueness_weights: bool = bool(_dp.get("use_uniqueness_weights", False))
        self.uniqueness_const: bool = bool(_dp.get("uniqueness_const", False))

        # ── Э3 (López de Prado гл.4.7): return attribution — отдельный слой весов ──
        # Экономический приоритет ПОВЕРХ статистической уникальности (перемножаются).
        # attr_mode: "absr" — |y_i| (приоритет крупным ходам); "absr_per_life" — |y_i|/life_i
        # (R на бар удержания, приоритет быстрому обороту капитала). Метка &-attr.
        self.use_return_attribution: bool = bool(_dp.get("use_return_attribution", False))
        self.attr_mode: str = str(_dp.get("attr_mode", "absr")).lower()

        # ── Э4 (López de Prado гл.4.8, аналог class_weight): вес прибыльного исхода ──
        # use_pos_class_weight: писать метку-вес &-pcw = pos_class_weight на барах, где мета-исход
        # TP-first, и 1.0 на остальных. Модель XGBoostRegressorSOLUniq переводит её в sample_weight
        # (нормировка к среднему 1.0, как у &-uniq/&-attr) — слои перемножаются.
        # pos_class_weight = 1.0 → слой нейтрален (контроль корректности).
        self.use_pos_class_weight: bool = bool(_dp.get("use_pos_class_weight", False))
        self.pos_class_weight: float = float(_dp.get("pos_class_weight", 1.0))
        if self.pos_class_weight <= 0:
            raise ValueError(
                f"dt_params.pos_class_weight должен быть >0; получено {self.pos_class_weight}")
        if self.attr_mode not in ("absr", "absr_per_life"):
            raise ValueError(
                f"dt_params.attr_mode='{self.attr_mode}' недопустим; 'absr'|'absr_per_life'")

        # ── T2 vol-таргет: форма (§PLAN-1H шаг 1) ──
        #   "ratio"      — V0: future_vol/current_vol − 1 (текущий дефолт, atr_ratio)
        #   "percentile" — V1: future_vol в перцентильном ранге последних vol_rank_win баров
        #                  [0,1] → предсказание сразу в перцентилях, порог гейта режим-стабилен
        #   "log"        — V2: log(future_vol/current_vol), симметризация right-skew
        self.vol_target_mode: str = str(_dp.get("vol_target_mode", "ratio")).lower()
        if self.vol_target_mode not in ("ratio", "percentile", "log"):
            raise ValueError(
                f"dt_params.vol_target_mode='{self.vol_target_mode}' недопустим; "
                f"разрешено: 'ratio'|'percentile'|'log'"
            )
        # База знаменателя current_vol (V3): 14 шумна на 1h, 24/48 стабильнее
        self.vol_denom_bars: int = int(_dp.get("vol_denom_bars", self.atr_period))
        # Окно перцентильного ранга таргета (V1)
        self.vol_rank_win: int = int(_dp.get("vol_rank_win", 200))
        # ── T2 vol-гейт: режим порога (§PLAN-1H шаг 4) ──
        #   "abs" — сравнение предсказания с абсолютным vol_gate_min/max (как было)
        #   "pct" — сравнение перцентильного ранга ПРЕДСКАЗАНИЯ за vol_gate_rank_win баров
        #           с vol_gate_min/max ∈ [0,1] → самокалибровка гейта между режимами
        self.vol_gate_mode: str = str(_ep.get("vol_gate_mode", "abs")).lower()
        if self.vol_gate_mode not in ("abs", "pct"):
            raise ValueError(
                f"entry_params.vol_gate_mode='{self.vol_gate_mode}' недопустим; "
                f"разрешено: 'abs'|'pct'"
            )
        self.vol_gate_rank_win: int = int(_ep.get("vol_gate_rank_win", 540))  # ~90д на 1h(6/д×90)

        # ── T3 режим-голова (R2): включение + параметры + гейт ──
        self.use_regime_target: bool = bool(_dp.get("use_regime_target", False))
        self.regime_ema_fast: int = int(_dp.get("regime_ema_fast", 50))
        self.regime_ema_slow: int = int(_dp.get("regime_ema_slow", 200))
        # Гейт по предсказанной персистентности режима ∈[0,1]: вход при regime_pred > min
        # (устойчивый тренд) и/или < max (можно инвертировать). None = голова обучается, но не гейтит.
        _rgmin = _ep.get("regime_gate_min", None)
        self.regime_gate_min: Optional[float] = float(_rgmin) if _rgmin is not None else None
        _rgmax = _ep.get("regime_gate_max", None)
        self.regime_gate_max: Optional[float] = float(_rgmax) if _rgmax is not None else None
        # Режим порога T3-гейта (R2b, аудит 2026-07-13): "abs" — сырое предсказание (порог 0.5
        # оказался ИНЕРТЕН: медиана pred ~0.65, 88–94% баров проходят + D3-сдвиг между
        # периодами); "pct" — rolling-ранг ПРЕДСКАЗАНИЯ → самокалибровка, зеркально vol_gate_mode.
        self.regime_gate_mode: str = str(_ep.get("regime_gate_mode", "abs")).lower()
        if self.regime_gate_mode not in ("abs", "pct"):
            raise ValueError(
                f"entry_params.regime_gate_mode='{self.regime_gate_mode}' недопустим; "
                f"разрешено: 'abs'|'pct'"
            )
        self.regime_gate_rank_win: int = int(_ep.get("regime_gate_rank_win", 540))
        # Область действия T3-гейта (R2c, п.4 аудита — направленно-зависимый гейт):
        #   "all"     — гейт на обе стороны (как R2b)
        #   "counter" — гейт ТОЛЬКО на контртрендовые входы (long при EMA-тренде вниз,
        #               short при тренде вверх); по-тренду — без условия
        #   "aligned" — гейт ТОЛЬКО на входы по тренду; контртренд — без условия
        # Тренд = знак EMA(regime_ema_fast) − EMA(regime_ema_slow), та же формула, что в метке.
        self.regime_gate_style: str = str(_ep.get("regime_gate_style", "all")).lower()
        if self.regime_gate_style not in ("all", "counter", "aligned"):
            raise ValueError(
                f"entry_params.regime_gate_style='{self.regime_gate_style}' недопустим; "
                f"разрешено: 'all'|'counter'|'aligned'"
            )
        # Источник сигнала T3-гейта (R2d — нужна ли ML-голова?):
        #   "pred" — предсказание &-regime (требует use_regime_target)
        #   "hind" — бэквард-персистентность из сырого close (доля ПОСЛЕДНИХ horizon баров
        #            с тем же знаком EMA-тренда; без lookahead, головы не требует —
        #            применимо к чистой metavol-модели)
        self.regime_gate_source: str = str(_ep.get("regime_gate_source", "pred")).lower()
        if self.regime_gate_source not in ("pred", "hind"):
            raise ValueError(
                f"entry_params.regime_gate_source='{self.regime_gate_source}' недопустим; "
                f"разрешено: 'pred'|'hind'"
            )
        # Режим выхода:
        #   "atr"         — ATR-барьер (SL/TP кратно ATR) + тайм-экзит [дефолт, meta-labeling]
        #   "ichimoku_tk" — классический Ишимоку-выход: обратный TK-крест (Tenkan×Kijun),
        #                   БЕЗ ATR-барьера и тайм-экзита; SL = fallback конфига (stoploss)
        self.exit_mode: str = str(_ep.get("exit_mode", "atr")).lower()
        if self.exit_mode not in ("atr", "ichimoku_tk"):
            raise ValueError(
                f"entry_params.exit_mode='{self.exit_mode}' недопустим; "
                f"разрешено: 'atr'|'ichimoku_tk'"
            )

        # Сайзинг от предсказания (модификация 2026-07-21, по умолчанию ВЫКЛ): custom_stake_amount
        # линейно интерполирует стейк между sizing_min_stake/sizing_max_stake по предсказанию меты
        # (&-trend_slope, R-confidence) в диапазоне [sizing_pred_floor, sizing_pred_cap]. Дефолты
        # floor=meta_min_r (порог входа — минимальный стейк на грани гейта), cap=floor+1R —
        # СТАРТОВАЯ точка для последующего свипа, не тюненное значение. Работает только с
        # регрессионной метой (primary_target=meta_outcome); classifier-режим/NaN → fallback
        # на proposed_stake (см. custom_stake_amount).
        self.use_pred_sizing: bool = bool(_ep.get("use_pred_sizing", False))
        self.sizing_min_stake: float = float(_ep.get("sizing_min_stake", 100.0))
        self.sizing_max_stake: float = float(_ep.get("sizing_max_stake", 500.0))
        # Источник сайзинга: "meta" (прямая связь с предсказанным исходом) |
        # "mae" (ИНВЕРТИРОВАННАЯ связь с предсказанным риском — меньше MAE → больше стейк)
        self.sizing_source: str = str(_ep.get("sizing_source", "meta")).lower()
        if self.sizing_source not in ("meta", "mae"):
            raise ValueError(
                f"entry_params.sizing_source='{self.sizing_source}' недопустим; 'meta'|'mae'"
            )
        # Дефолты границ зависят от источника: для меты — от порога входа вверх;
        # для MAE — от 0 (нет хода против) до порога вето (на грани вето стейк минимален)
        if self.sizing_source == "mae":
            _def_floor = 0.0
            _def_cap = self.mae_veto_max if self.mae_veto_max is not None else 1.0
        else:
            _def_floor = self.meta_min_r
            _def_cap = None  # вычислим ниже как floor+1R
        _spf = _ep.get("sizing_pred_floor", None)
        self.sizing_pred_floor: float = float(_spf) if _spf is not None else _def_floor
        _spc = _ep.get("sizing_pred_cap", None)
        if _spc is not None:
            self.sizing_pred_cap: float = float(_spc)
        elif _def_cap is not None:
            self.sizing_pred_cap = float(_def_cap)
        else:
            self.sizing_pred_cap = self.sizing_pred_floor + 1.0
        if self.use_pred_sizing and self.sizing_max_stake < self.sizing_min_stake:
            raise ValueError(
                f"entry_params.sizing_max_stake={self.sizing_max_stake} < "
                f"sizing_min_stake={self.sizing_min_stake}"
            )

    # ─────────────────────────────────────────────────────────────────────
    # ИНДИКАТОРЫ + FreqAI
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _ichimoku_gates(df: DataFrame) -> tuple:
        """Классический Ишимоку-гейт (long, short, kijun) — единая формула.

        Продублировано 1:1 из analytics/signals/ichimoku_{long,short}.py. Вызывается из
        populate_indicators (вход), set_freqai_targets (мета-метка) и
        feature_engineering_standard (mark-фичи для sample weighting) — гейт-колонок
        populate_indicators в FreqAI-датафреймах НЕТ, поэтому считаем на месте.
        """
        h, l, c = df["high"], df["low"], df["close"]
        tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
        kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
        senkou_a = (tenkan + kijun) / 2.0
        senkou_b = (h.rolling(52).max() + l.rolling(52).min()) / 2.0
        cloud_top = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).max(axis=1)
        cloud_bot = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).min(axis=1)
        gate_long = (c > cloud_top) & (tenkan > kijun) & (c > c.shift(26))
        gate_short = (c < cloud_bot) & (tenkan < kijun) & (c < c.shift(26))
        return gate_long, gate_short, kijun

    def _gates(self, df: DataFrame) -> tuple:
        """`_ichimoku_gates()` + маска side_mode (модификация 2026-07-21).

        Единая точка входа для ВСЕХ потребителей гейта (вход, метки, sample-weight mark-фичи,
        визуализация) — при side_mode="long_only"/"short_only" исключённая сторона становится
        "вне паттерна" ВЕЗДЕ, включая обучение (полное разделение, не только фильтр входа —
        для этого см. отдельные enable_long/enable_short). side_mode="both" (дефолт) — без
        изменений, эквивалентно прямому вызову _ichimoku_gates().
        """
        gate_long, gate_short, kijun = self._ichimoku_gates(df)
        if self.side_mode == "long_only":
            gate_short = gate_short & False
        elif self.side_mode == "short_only":
            gate_long = gate_long & False
        return gate_long, gate_short, kijun

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe

        # Сырой ATR14 — для ATR-барьера входа/выхода (НЕ фича, без %-)
        dataframe["atr14_raw"] = ta.ATR(dataframe, timeperiod=14)

        gate_long, gate_short, kijun = self._gates(dataframe)
        dataframe["ichimoku_long_gate"] = gate_long
        dataframe["ichimoku_short_gate"] = gate_short
        # Kijun для pullback-стиля входа (НЕ фича, без %-)
        dataframe["kijun_line"] = kijun

        # ── Визуализация: линии Ишимоку для FreqUI (НЕ фичи, без %-) ──
        # Формулы 1:1 с _ichimoku_gates. Облако — senkou со сдвигом shift(26): то самое
        # действующее облако, против которого гейт сравнивает цену (lookahead-safe).
        h, l, c = dataframe["high"], dataframe["low"], dataframe["close"]
        tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
        senkou_a_calc = (tenkan + kijun) / 2.0
        senkou_b_calc = (h.rolling(52).max() + l.rolling(52).min()) / 2.0
        dataframe["tenkan_line"] = tenkan
        dataframe["senkou_a"] = senkou_a_calc.shift(26)
        dataframe["senkou_b"] = senkou_b_calc.shift(26)

        # Маркеры РЕАЛЬНОГО входа: onset = первый бар состояния (gate & ~gate.shift(1)).
        # Именно тут открывается сделка; state-полоса дальше — сигнал вхолостую (позиция занята).
        onset_long = gate_long.fillna(False) & ~gate_long.fillna(False).shift(1, fill_value=False)
        onset_short = gate_short.fillna(False) & ~gate_short.fillna(False).shift(1, fill_value=False)
        dataframe["entry_long_marker"] = np.where(onset_long, c, np.nan)
        dataframe["entry_short_marker"] = np.where(onset_short, c, np.nan)

        # FreqAI ML-колонки — ПОСЛЕДНИМ вызовом (правило #3, иначе ML-колонки недоступны)
        dataframe = self.freqai.start(dataframe, metadata, self)

        # Визуализация ML-предсказаний в FreqUI (subplots). &-колонки после predict = сами
        # предсказания. Копии для plot + константы-пороги (НЕ фичи, без %-).
        if "&-trend_slope" in dataframe.columns:
            dataframe["pred_meta"] = dataframe["&-trend_slope"]
            dataframe["meta_threshold"] = self.meta_min_r
        if "&-vol_ratio" in dataframe.columns:
            dataframe["pred_vol"] = dataframe["&-vol_ratio"]
            dataframe["vol_threshold"] = self.vol_gate_min if self.vol_gate_min > -900 else np.nan
        return dataframe

    def feature_engineering_expand_all(self, dataframe: DataFrame, period: int, metadata: dict, **kwargs) -> DataFrame:
        return dataframe

    def feature_engineering_expand_basic(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        return dataframe

    def _add_fl_groups(self, dataframe: DataFrame) -> None:
        """Считает запрошенные FL-группы, эмитит %-{GROUP}__{col}.

        При reuse моделей FreqAI зовёт feature_engineering на dataframe.tail(1) — FL-модули
        с rolling/ta на 1 строке падают. Защита: паддинг синтетической историей назад до
        _FL_MIN_HIST, эмит только последних orig_len строк (см. PPRFreqAI_1h_ATR_v23_dtfl.py).
        """
        src = dataframe[[c for c in _SRC_COLS if c in dataframe.columns]].copy()
        if "date" in src.columns:
            src.index = pd.DatetimeIndex(src["date"])
        orig_len = len(src)
        if orig_len < _FL_MIN_HIST:
            n_pad = _FL_MIN_HIST - orig_len
            # freq = таймфрейм стратегии (конфиг может переопределить 4h → 1h; "1h"/"4h" —
            # валидные pandas-оффсеты)
            pad_idx = pd.date_range(end=src.index[0], periods=n_pad + 1, freq=self.timeframe)[:-1]
            pad = pd.DataFrame({c: src.iloc[0][c] for c in src.columns}, index=pad_idx)
            src = pd.concat([pad, src])
            # Диагностика LIVE: сколько РЕАЛЬНЫХ баров дал FreqAI. Признаки старших ТФ
            # считаются по последним реальным барам (1d ATR14 требует 336ч, 4h ADX14 — 56ч),
            # поэтому при orig_len < ~350 значения 1d-признаков будут искажены паддингом.
            if orig_len < 350:
                logger.warning(
                    "[IchimokuSOL] мало реальных баров: orig_len=%d (<350) — признаки 1d "
                    "могут считаться по синтетическому паддингу", orig_len)
            else:
                logger.info("[IchimokuSOL] паддинг FL: orig_len=%d → %d", orig_len, _FL_MIN_HIST)
        for g in self.fl_groups:
            feats = _REGISTRY[g](src.copy())
            for col in feats.columns:
                s = feats[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                dataframe[f"%-{g}__{col}"] = s.iloc[-orig_len:].astype("float32").values

    def feature_engineering_standard(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        if dataframe.empty:
            return dataframe
        self._add_fl_groups(dataframe)

        # Mark-фичи состояния (0/1): (а) легитимные признаки; (б) триггер pattern sample
        # weighting в XGBoostRegressorMultiTarget (ppr_sample_weight_multiplier) — критично
        # для meta_outcome (веса ×N на паттерн-барах вместо маски, правило #24).
        gate_long, gate_short, _ = self._gates(dataframe)
        # При side_mode != "both" mark отключённой стороны — нулевая КОНСТАНТА. Пайплайн FreqAI
        # выбрасывает её на обучении (нулевая дисперсия), но в metadata.training_features_list
        # она остаётся → при ПЕРЕИСПОЛЬЗОВАНИИ модели стратегия подаёт на 1 признак больше, чем
        # видела модель → "different features furnished by current strategy". Поэтому mark
        # отключённой стороны не эмитим вовсе (для weighting он всё равно бесполезен —
        # маска в модели строится по mark-колонкам, которые есть).
        if self.side_mode != "short_only":
            dataframe["%-ichimoku_long_mark"] = gate_long.fillna(False).astype("float32")
        if self.side_mode != "long_only":
            dataframe["%-ichimoku_short_mark"] = gate_short.fillna(False).astype("float32")

        keep = set(self.config.get("freqai", {}).get("feature_keep", []))
        if keep:
            # *_mark исключены из трима: обязаны выжить при любом feature_keep (иначе
            # weighting молча отключится)
            drop = [c for c in dataframe.columns
                    if c.startswith("%-") and c[2:] not in keep and not c.endswith("_mark")]
            if drop:
                dataframe.drop(columns=drop, inplace=True)

        # Ручные лаги: копии shift(1..N) каждой %-фичи (кроме _mark). Реализуем сами, т.к.
        # штатный include_shifted_candles не видит фичи из этого хука.
        if self.feature_lags > 0:
            feat_cols = [c for c in dataframe.columns
                         if c.startswith("%-") and not c.endswith("_mark")]
            for col in feat_cols:
                for k in range(1, self.feature_lags + 1):
                    dataframe[f"{col}_lag{k}"] = dataframe[col].shift(k).fillna(0.0).astype("float32")
        return dataframe

    # ─────────────────────────────────────────────────────────────────────
    # ТАРГЕТЫ: T1 trend_slope (знаковый) + T2 vol_ratio (режим волатильности)
    # ─────────────────────────────────────────────────────────────────────

    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        if dataframe.empty:
            return dataframe

        # Вариант 2: classifier-режим — ЕДИНСТВЕННАЯ метка &-cls_m3 {tp/sl/timeout}
        # (single-target XGBoostClassifierSW; vol/regime-голов НЕТ). Ранний выход.
        if self.use_classifier:
            dataframe["&-cls_m3"] = self._meta_class_labels(dataframe)
            return dataframe

        c, h, l = dataframe["close"], dataframe["high"], dataframe["low"]
        N = self.horizon
        atr_pct = (ta.ATR(dataframe, timeperiod=self.atr_period) / c).where(lambda x: x > _EPS, np.nan)

        # ── T1: meta_outcome (T-A) ИЛИ наклон траектории (дефолт/T-D) — одна колонка ──
        if self.primary_target == "meta_outcome":
            dataframe["&-trend_slope"] = self._meta_outcome_label(dataframe).astype("float32")
            # Второй горизонт той же метки (матрица 2026-07-15): «быстрая» голова
            if self.meta_horizon_2 > 0:
                dataframe["&-meta2"] = self._meta_outcome_label(
                    dataframe, horizon=self.meta_horizon_2).astype("float32")
        else:
            # наклон через точки traj_points (T-D) либо [N/4,N/2,3N/4,N]
            # (дефолт, price_trajectory.py mode="slope")
            points = (sorted(set(self.traj_points)) if self.traj_points
                      else sorted({max(1, round(N * f)) for f in (0.25, 0.5, 0.75, 1.0)}))
            rets = {}
            for p in points:
                r = (c.shift(-p) / c - 1.0) / atr_pct
                rets[p] = r.clip(-self.traj_clip, self.traj_clip)
            hp = np.array(points, dtype=float)
            hc = hp - hp.mean()
            denom = float((hc**2).sum())
            slope = sum(hc[i] * rets[points[i]] for i in range(len(points))) / denom
            slope.iloc[-max(points):] = np.nan
            dataframe["&-trend_slope"] = slope.astype("float32")

        # ── T2 vol-таргет (§PLAN-1H шаг 1): ratio (V0) | percentile (V1) | log (V2) ──
        # future_vol = средний нормированный range за t+1..t+Nvol; current_vol — база vol_denom_bars.
        # Nvol = vol_horizon (может отличаться от horizon: окно под жизнь трейда, 2026-07-14)
        Nvol = self.vol_horizon
        hl_range = (h - l) / c
        current_vol = hl_range.rolling(self.vol_denom_bars).mean()
        current_vol = current_vol.where(current_vol > _EPS, np.nan)
        future_vol = hl_range.shift(-Nvol).rolling(Nvol).mean()
        if self.vol_target_mode == "percentile":
            # V1: ранг future_vol в окне последних vol_rank_win значений future_vol → [0,1].
            # Lookahead ТОЛЬКО через shift(-N) (задача таргета); ранг по прошлым future_vol —
            # это метка, не фича, поэтому окно из будущих-относительно-t значений допустимо
            # (обучение видит только на train-периоде, walk-forward честен).
            fv = future_vol
            dataframe["&-vol_ratio"] = fv.rolling(self.vol_rank_win, min_periods=20).rank(
                pct=True).astype("float32")
        elif self.vol_target_mode == "log":
            dataframe["&-vol_ratio"] = np.log(
                (future_vol / current_vol).clip(lower=_EPS)).astype("float32")
        else:  # ratio (V0)
            dataframe["&-vol_ratio"] = (future_vol / current_vol - 1.0).astype("float32")

        # ── T3 (R2): режим-таргет — 3-я параллельная голова (опция) ──
        # regime_persistence: доля следующих N баров, где знак тренда (EMA fast>slow) СОХРАНЯЕТСЯ
        # = устойчивость режима вперёд ∈ [0,1]. Направление-агностичен; вход может требовать
        # высокой персистентности (тренд добежит) ИЛИ низкой (разворот). Пишется в &-regime.
        if self.use_regime_target:
            ef = c.ewm(span=self.regime_ema_fast, adjust=False).mean()
            es = c.ewm(span=self.regime_ema_slow, adjust=False).mean()
            trend_sign = np.sign(ef - es)
            cur_sign = trend_sign
            same = pd.Series(0.0, index=dataframe.index)
            for k in range(1, N + 1):
                same = same + (trend_sign.shift(-k) == cur_sign).astype(float)
            dataframe["&-regime"] = (same / N).astype("float32")
            # ФИКС (аудит R2 2026-07-13): NaN==x в сравнении выше даёт False, а не NaN →
            # последние N баров получали систематически ЗАНИЖЕННУЮ метку (самые свежие бары,
            # максимальный recency-вес). Хвост без полного окна → NaN, зеркально мета-метке.
            dataframe.iloc[-N:, dataframe.columns.get_loc("&-regime")] = np.nan

        # ── MAE-голова (опция): max ход против позиции за первые mae_horizon баров, в R ──
        if self.use_mae_target:
            dataframe["&-mae"] = self._mae_label(dataframe).astype("float32")

        # ── Э2: метка-вес уникальности события меты (López de Prado гл.4) ──
        # Пишется как &- (лейбл), а НЕ %- (фича) — правило ТЗ: не должна попасть в признаки,
        # т.к. использует будущее (срок жизни события). Модель XGBoostRegressorSOLUniq
        # исключает её из целей и переводит в sample_weight.
        if self.use_uniqueness_weights:
            dataframe["&-uniq"] = self._meta_uniqueness_label(dataframe).astype("float32")

        # ── Э3: метка-вес return attribution (|y| или |y|/life) ──
        if self.use_return_attribution:
            dataframe["&-attr"] = self._meta_attribution_label(dataframe).astype("float32")

        # ── Э4: аналог class_weight (López de Prado гл.4.8) для РЕГРЕССИОННОЙ меты ──
        # Идея книги: редкий, но важный класс нельзя давать модели «проглядеть» — ошибка на нём
        # должна стоить дороже. Каноничный scale_pos_weight здесь неприменим (он только для
        # binary:logistic), поэтому переносим механизм в веса: строки с ПРИБЫЛЬНЫМ исходом
        # (TP-first, метка = rr) получают множитель pos_class_weight, остальные — 1.0.
        # На данных SOL доля TP среди паттерн-баров ≈28% → «сбалансированное» K ≈ 72/28 ≈ 2.5.
        # Работает только с primary_target="meta_outcome" (метка в R-единицах).
        if self.use_pos_class_weight:
            if self.primary_target != "meta_outcome":
                raise ValueError(
                    "dt_params.use_pos_class_weight требует freqai.primary_target='meta_outcome'")
            _rr = self.label_tp_atr_mult / self.label_sl_atr_mult
            _lab = dataframe["&-trend_slope"]
            _pcw = np.where(_lab >= _rr - 1e-6, self.pos_class_weight, 1.0)
            _pcw = np.where(_lab.isna().to_numpy(), np.nan, _pcw)  # хвост — как у самой метки
            dataframe["&-pcw"] = _pcw.astype("float32")

        # ── M6 dual-family: класс-метка ДОПОЛНИТЕЛЬНО к регрессионным головам ──
        # (строковая колонка; модель XGBoostDualFamilySW сама разведёт семейства по dtype)
        if self.use_dual_family:
            dataframe["&-cls_m3"] = self._meta_class_labels(dataframe)

        return dataframe

    def _mae_label(self, df: DataFrame) -> "np.ndarray":
        """MAE-метка: max adverse excursion (в R, risk=sl_atr_mult×ATR14) за mae_horizon баров.

        Направление: Ишимоку-гейт на паттерн-барах, иначе знак наклона EMA20 (fallback —
        метка везде, без маски #24; паттерн-бары усилены весом ×N через mark-колонки).
        Long: (entry − min(low[t+1..t+K])) / risk; short зеркально. 0 = сразу в нашу сторону,
        1 = дошло ровно до стопа, >1 = прошило бы стоп. Хвост без окна → NaN.
        """
        n = len(df)
        close = df["close"].to_numpy(dtype=float)
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        atr = ta.ATR(df, timeperiod=14).to_numpy(dtype=float)

        gate_long, gate_short, _ = self._gates(df)
        gl = gate_long.fillna(False).to_numpy(dtype=bool)
        gs = gate_short.fillna(False).to_numpy(dtype=bool)
        ema20 = ta.EMA(df, timeperiod=20)
        ema_dir = np.where(ema20.diff(3).fillna(0.0).to_numpy() >= 0, 1.0, -1.0)

        K = self.mae_horizon
        sl_m = self.label_sl_atr_mult  # барьер МЕТКИ
        lab = np.zeros(n, dtype=float)
        for t in range(n - K):
            a = atr[t]
            if not np.isfinite(a) or a <= 0:
                lab[t] = np.nan
                continue
            is_long = gl[t] if (gl[t] or gs[t]) else (ema_dir[t] > 0)
            entry, risk = close[t], sl_m * a
            if is_long:
                adverse = entry - low[t + 1: t + K + 1].min()
            else:
                adverse = high[t + 1: t + K + 1].max() - entry
            lab[t] = max(0.0, adverse) / risk
        lab[n - K:] = np.nan
        return lab

    def _meta_outcome_label(self, df: DataFrame, horizon: Optional[int] = None) -> "np.ndarray":
        """T-A: исход сетапа в R-единицах от КАЖДОГО бара с активным Ишимоку-состоянием.

        Симуляция нашей же сделки: вход close[t], SL/TP = ∓sl_atr_mult/±tp_atr_mult × ATR14[t],
        окно horizon (дефолт meta_horizon) баров вперёд. Метка: +tp/sl R при TP-first, −1R при
        SL-first (одновременное касание в одном баре → консервативно SL), таймаут → частичный R
        по close конца окна, клип [−1, +tp/sl]. Вне состояния → 0.0 (низкий вес — веса паттерн-
        баров усилены ×N через ppr_sample_weight_multiplier, маски НЕТ — правило #24).
        Lookahead ТОЛЬКО в метке (будущее окно) — это задача таргета. Хвост без окна → NaN.
        """
        n = len(df)
        close = df["close"].to_numpy(dtype=float)
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        atr = ta.ATR(df, timeperiod=14).to_numpy(dtype=float)

        gate_long, gate_short, _ = self._gates(df)
        gl = gate_long.fillna(False).to_numpy(dtype=bool)
        gs = gate_short.fillna(False).to_numpy(dtype=bool)

        H = int(horizon) if horizon else self.meta_horizon
        sl_m, tp_m = self.label_sl_atr_mult, self.label_tp_atr_mult  # барьеры МЕТКИ
        rr = tp_m / sl_m  # R-множитель TP (напр. 3.0/1.5 = +2R)

        lab = np.zeros(n, dtype=float)
        for t in range(n - H):
            if not (gl[t] or gs[t]):
                continue
            a = atr[t]
            if not np.isfinite(a) or a <= 0:
                lab[t] = np.nan
                continue
            entry = close[t]
            risk = sl_m * a
            hi = high[t + 1: t + H + 1]
            lo = low[t + 1: t + H + 1]
            if gl[t]:
                tp_hits = hi >= entry + tp_m * a
                sl_hits = lo <= entry - risk
                end_r = (close[t + H] - entry) / risk
            else:
                tp_hits = lo <= entry - tp_m * a
                sl_hits = hi >= entry + risk
                end_r = (entry - close[t + H]) / risk
            tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else H + 1
            sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else H + 1
            if tp_i < sl_i:
                lab[t] = rr
            elif sl_i <= tp_i and sl_i <= H:
                lab[t] = -1.0  # SL-first; одновременное касание → консервативно SL
            else:
                lab[t] = float(np.clip(end_r, -1.0, rr))  # таймаут — частичный R
        lab[n - H:] = np.nan  # хвост без полного окна
        return lab

    def _meta_uniqueness_label(self, df: DataFrame) -> "np.ndarray":
        """Э2: средняя уникальность ū_i события меты (López de Prado, листинги 4.1–4.2).

        Событие — на каждом баре с активным Ишимоку-гейтом. Срок жизни события = до ПЕРВОГО
        касания барьера (те же барьеры, что в `_meta_outcome_label`: sl_atr_mult/tp_atr_mult,
        окно meta_horizon), при отсутствии касания — полное окно. c_t = число событий, чьи
        отрезки [t0,t1] покрывают бар t; ū_i = mean(1/c_t по [t0_i, t1_i]).

        Вне паттерна → 1.0 (не NaN, правило #24): такие бары не усиливаются паттерн-весом ×N,
        и единичная уникальность их не искажает. Хвост без полного окна → NaN (зеркально метке).

        uniqueness_const → все паттерн-бары получают ū=1.0 (контроль корректности Э2):
        после mean-1 нормировки в модели веса не меняются, прогон обязан = baseline.
        """
        n = len(df)
        out = np.ones(n, dtype=float)  # вне паттерна = 1.0
        close = df["close"].to_numpy(dtype=float)
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        atr = ta.ATR(df, timeperiod=14).to_numpy(dtype=float)

        gate_long, gate_short, _ = self._gates(df)
        gl = gate_long.fillna(False).to_numpy(dtype=bool)
        gs = gate_short.fillna(False).to_numpy(dtype=bool)

        H = self.meta_horizon
        sl_m, tp_m = self.label_sl_atr_mult, self.label_tp_atr_mult  # барьеры МЕТКИ

        # 1) срок жизни каждого события: t0 = бар сигнала, t1 = первое касание барьера / таймаут
        t0s: list[int] = []
        t1s: list[int] = []
        for t in range(n - H):
            if not (gl[t] or gs[t]):
                continue
            a = atr[t]
            if not np.isfinite(a) or a <= 0:
                continue
            entry, risk = close[t], sl_m * a
            hi = high[t + 1: t + H + 1]
            lo = low[t + 1: t + H + 1]
            if gl[t]:
                tp_hits = hi >= entry + tp_m * a
                sl_hits = lo <= entry - risk
            else:
                tp_hits = lo <= entry - tp_m * a
                sl_hits = hi >= entry + risk
            tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else H + 1
            sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else H + 1
            hit = min(tp_i, sl_i)
            life = (hit + 1) if hit <= H else H  # +1: касание на баре t+hit+1
            t0s.append(t)
            t1s.append(t + life)

        if not t0s:
            out[n - H:] = np.nan
            return out
        if self.uniqueness_const:  # контроль корректности: ū≡1.0 на паттерн-барах
            for t in t0s:
                out[t] = 1.0
            out[n - H:] = np.nan
            return out

        # 2) concurrency c_t по барам (López de Prado 4.1)
        c = np.zeros(n, dtype=np.int32)
        for t0, t1 in zip(t0s, t1s):
            c[t0: t1 + 1] += 1
        inv = np.where(c > 0, 1.0 / np.maximum(c, 1), 0.0)
        # 3) ū_i = среднее 1/c_t по отрезку события (López de Prado 4.2)
        for t0, t1 in zip(t0s, t1s):
            out[t0] = float(inv[t0: t1 + 1].mean())
        out[n - H:] = np.nan  # хвост без полного окна
        return out

    def _meta_attribution_label(self, df: DataFrame) -> "np.ndarray":
        """Э3: множитель return attribution (López de Prado гл.4.7).

        На паттерн-баре: y = барьерный исход в R (как `_meta_outcome_label`), life = баров до
        первого касания барьера (иначе окно). Множитель:
          attr_mode="absr"          → |y|            (приоритет крупным ходам);
          attr_mode="absr_per_life" → |y| / life     (R на бар удержания, быстрый оборот).
        Вне паттерна → 1.0 (нейтраль), хвост NaN. Нормировка к среднему 1.0 — в модели.
        """
        n = len(df)
        out = np.ones(n, dtype=float)
        close = df["close"].to_numpy(dtype=float)
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        atr = ta.ATR(df, timeperiod=14).to_numpy(dtype=float)

        gate_long, gate_short, _ = self._gates(df)
        gl = gate_long.fillna(False).to_numpy(dtype=bool)
        gs = gate_short.fillna(False).to_numpy(dtype=bool)

        H = self.meta_horizon
        sl_m, tp_m = self.label_sl_atr_mult, self.label_tp_atr_mult  # барьеры МЕТКИ
        rr = tp_m / sl_m
        per_life = self.attr_mode == "absr_per_life"

        for t in range(n - H):
            if not (gl[t] or gs[t]):
                continue
            a = atr[t]
            if not np.isfinite(a) or a <= 0:
                out[t] = np.nan  # зеркально мете (row всё равно дропнется по &-trend_slope NaN)
                continue
            entry, risk = close[t], sl_m * a
            hi = high[t + 1: t + H + 1]
            lo = low[t + 1: t + H + 1]
            if gl[t]:
                tp_hits = hi >= entry + tp_m * a
                sl_hits = lo <= entry - risk
                end_r = (close[t + H] - entry) / risk
            else:
                tp_hits = lo <= entry - tp_m * a
                sl_hits = hi >= entry + risk
                end_r = (entry - close[t + H]) / risk
            tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else H + 1
            sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else H + 1
            if tp_i < sl_i:
                y, life = rr, tp_i + 1
            elif sl_i <= tp_i and sl_i <= H:
                y, life = -1.0, sl_i + 1
            else:
                y, life = float(np.clip(end_r, -1.0, rr)), H
            m = abs(y)
            out[t] = (m / life) if per_life else m
        out[n - H:] = np.nan
        return out

    def _meta_class_labels(self, df: DataFrame) -> "np.ndarray":
        """Мета-метка классификатора (вариант 2). Форма — `meta_class_mode`.

        Тот же first-hit-исход, что `_meta_outcome_label`, но КЛАССАМИ, не R.
          "m3" (деф.):   3 класса — 'tp' (TP-барьер первым), 'sl' (SL первым / одновременное
                         касание → консервативно SL), 'timeout' (ни один за meta_horizon).
          "binary":      2 класса — 'tp' (TP первым в сторону гейта) против 'no' (SL-first
                         ИЛИ таймаут слиты). Каноническая мета-маркировка: вторичная модель
                         решает только «действовать/пропустить»; при слабых признаках одна
                         решающая граница вместо двух → меньше дисперсии, калиброванная P(tp).
          "money":       2 класса — 'win' (итог сетапа R>0) против 'loss'. Отличие от "binary"
                         только в таймаутах: там они целиком уходят в «неуспех», хотя на данных
                         SOL 2025 таймауты = 13.2% паттерн-баров и 69.4% из них закрываются с
                         R>0 — 9.2% баров размечены против денег (диагностика
                         sol_cls_decompose.py; на сделках: 26 прибыльных с меткой 'no' против
                         2 обратных). Метка выравнивается с тем, что реально приносит деньги.
        Направление: Ишимоку-гейт на паттерн-барах, иначе знак наклона EMA20 (fallback-контекст —
        метка определена ВЕЗДЕ, без NaN-маски, правило #24; паттерн-бары усилены
        cls_sample_weight_multiplier ×N). Строковые метки (правило #35). Хвост без окна → NaN.
        """
        n = len(df)
        close = df["close"].to_numpy(dtype=float)
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        atr = ta.ATR(df, timeperiod=14).to_numpy(dtype=float)

        gate_long, gate_short, _ = self._gates(df)
        gl = gate_long.fillna(False).to_numpy(dtype=bool)
        gs = gate_short.fillna(False).to_numpy(dtype=bool)
        # fallback-направление вне паттерна: знак наклона EMA20 за 3 бара
        ema20 = ta.EMA(df, timeperiod=20)
        ema_dir = np.where(ema20.diff(3).fillna(0.0).to_numpy() >= 0, 1.0, -1.0)

        H = self.meta_horizon
        sl_m, tp_m = self.label_sl_atr_mult, self.label_tp_atr_mult  # барьеры МЕТКИ
        binary = self.meta_class_mode == "binary"
        money = self.meta_class_mode == "money"
        # дефолт «неуспеха»: 'no' для binary, 'loss' для money, 'timeout' для m3
        _fail = "loss" if money else ("no" if binary else "timeout")
        lab = np.full(n, _fail, dtype=object)
        for t in range(n - H):
            a = atr[t]
            if not np.isfinite(a) or a <= 0:
                lab[t] = _fail
                continue
            is_long = gl[t] if (gl[t] or gs[t]) else (ema_dir[t] > 0)
            entry, risk = close[t], sl_m * a
            hi = high[t + 1: t + H + 1]
            lo = low[t + 1: t + H + 1]
            if is_long:
                tp_hits = hi >= entry + tp_m * a
                sl_hits = lo <= entry - risk
                end_r = (close[t + H] - entry) / risk
            else:
                tp_hits = lo <= entry - tp_m * a
                sl_hits = hi >= entry + risk
                end_r = (entry - close[t + H]) / risk
            tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else H + 1
            sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else H + 1
            is_tp = (tp_i < sl_i) and (tp_i <= H)
            if money:
                # 'win' = итог сетапа R>0. TP-first → +rr; SL-first → −1; таймаут → частичный
                # R по close конца окна (тот же расчёт, что в `_meta_outcome_label`).
                if is_tp:
                    lab[t] = "win"
                elif sl_i <= tp_i and sl_i <= H:
                    lab[t] = "loss"
                else:
                    lab[t] = "win" if end_r > 0 else "loss"
            elif binary:
                # 'tp' = TP первым в сторону гейта; 'no' = SL-first ИЛИ таймаут (слиты)
                lab[t] = "tp" if is_tp else "no"
            elif is_tp:
                lab[t] = "tp"
            elif sl_i <= tp_i and sl_i <= H:
                lab[t] = "sl"  # одновременное касание → консервативно sl
            else:
                lab[t] = "timeout"
        lab[n - H:] = np.nan  # хвост без полного окна
        return lab

    # ─────────────────────────────────────────────────────────────────────
    # ВХОД: Ишимоку PA-гейт AND ML-гейт (T1 направление + T2 vol-режим)
    # ─────────────────────────────────────────────────────────────────────

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe

        # Вариант 2: classifier-вход — гейт по вероятности класса 'tp' (P(tp) > cls_tp_min).
        # FreqAI пишет вероятности классов колонками с именами классов (без &-префикса).
        if self.use_classifier:
            return self._populate_entry_classifier(dataframe)

        required = ("&-trend_slope", "&-vol_ratio", "do_predict",
                    "ichimoku_long_gate", "ichimoku_short_gate")
        if any(col not in dataframe.columns for col in required):
            return dataframe

        dp = dataframe["do_predict"] == 1
        t1 = dataframe["&-trend_slope"]
        t2 = dataframe["&-vol_ratio"]

        # Гейт по T2: abs (сравнение предсказания) | pct (перцентильный ранг предсказания
        # за vol_gate_rank_win баров — самокалибровка между режимами, §PLAN-1H шаг 4)
        t2_gate = t2
        if self.vol_gate_mode == "pct":
            t2_gate = t2.rolling(self.vol_gate_rank_win, min_periods=20).rank(pct=True)
        vol_keep = t2_gate > self.vol_gate_min
        if self.vol_gate_max is not None:
            vol_keep &= t2_gate < self.vol_gate_max

        # MAE-veto: не входить, если модель ждёт сильный немедленный ход против
        # (pred_mae в R; порог свипуется, калибровка по распределению предсказаний)
        if self.mae_veto_max is not None and "&-mae" in dataframe.columns:
            vol_keep &= dataframe["&-mae"] < self.mae_veto_max

        # Хардкод-коридор сырого ATR% (НЕ ML) — фильтр «расширение, но не экстремум»
        if self.atr_band_min is not None or self.atr_band_max is not None:
            atr_pct = dataframe["atr14_raw"] / dataframe["close"]
            if self.atr_band_min is not None:
                vol_keep &= atr_pct >= self.atr_band_min
            if self.atr_band_max is not None:
                vol_keep &= atr_pct <= self.atr_band_max

        # Карман-гейты (сырые chop14/ADX14/ATR%, пороги дерева 56/1.26/21 — предрегистрация)
        if self.pocket_gate is not None:
            _atr_pct = dataframe["atr14_raw"] / dataframe["close"] * 100.0
            _adx = ta.ADX(dataframe, timeperiod=14)
            _tr = ta.TRANGE(dataframe)
            _hh = dataframe["high"].rolling(14).max()
            _ll = dataframe["low"].rolling(14).min()
            _chop = 100.0 * np.log10(
                _tr.rolling(14).sum() / (_hh - _ll).where(lambda x: x > 0, np.nan)
            ) / np.log10(14)
            if self.pocket_gate == "pockets":
                _pk = ((_chop <= 56.0) & (_atr_pct > 1.26)) | ((_chop > 56.0) & (_adx > 21.0))
            else:  # "block_dead"
                _pk = ~((_chop <= 56.0) & (_atr_pct <= 1.26))
            vol_keep &= _pk.fillna(False)

        # G3 (Interactions_Research §8, 2026-07-18): контекст-каналы интеракций БЕЗ модели.
        # Формулы контекстов — из fl_interactions._build_i2 (единая точка истины);
        # перцентиль rolling-200 — самокалибрующийся порог (урок R2b: не abs-шкала).
        self._ctx_meta_shift = None  # G3a: сдвиг мета-порога, применяется в meta_ok ниже
        if self.ctx_dyn_k > 0.0 or self.ctx_veto_q > 0.0:
            import fl_interactions as _fli
            _i2 = _fli._build_i2(dataframe)
            if self.ctx_dyn_k > 0.0:
                # G3a: порог мягче при высоком хвост-чемпионе (tail-lift G1), жёстче при низком
                _p = _i2["i2_kurtcalm_cvd"].rolling(200, min_periods=30).rank(pct=True)
                self._ctx_meta_shift = (-self.ctx_dyn_k * (_p - 0.5) * 2.0).fillna(0.0)
            if self.ctx_veto_q > 0.0:
                # G3b: вето «компрессионного взрыва» (IC против MAE-8ч +0.115, G2)
                _pv = _i2["i2_compression_adx"].rolling(200, min_periods=30).rank(pct=True)
                vol_keep &= ~(_pv > self.ctx_veto_q).fillna(False)

        # Гейт по T3 (режим-персистентность), если голова обучена и гейт задан.
        # pct-режим (R2b): rolling-ранг предсказания — самокалибровка между периодами
        # (abs-порог 0.5 был инертен: 88–94% баров проходили, см. аудит 2026-07-13).
        # regime_gate_style (R2c): направленно-зависимая область действия гейта.
        regime_ok_long = pd.Series(True, index=dataframe.index)
        regime_ok_short = pd.Series(True, index=dataframe.index)
        _t3_available = (
            self.regime_gate_source == "hind" or "&-regime" in dataframe.columns
        )
        if _t3_available and (
            self.regime_gate_min is not None or self.regime_gate_max is not None
        ):
            if self.regime_gate_source == "hind":
                # Бэквард-персистентность (R2d): зеркало метки в прошлое — доля последних
                # horizon баров, где знак EMA-тренда совпадал с текущим. Без lookahead.
                _efh = dataframe["close"].ewm(span=self.regime_ema_fast, adjust=False).mean()
                _esh = dataframe["close"].ewm(span=self.regime_ema_slow, adjust=False).mean()
                _sgn = np.sign(_efh - _esh)
                _same = pd.Series(0.0, index=dataframe.index)
                for _k in range(1, self.horizon + 1):
                    _same = _same + (_sgn.shift(_k) == _sgn).astype(float)
                t3 = _same / self.horizon
            else:
                t3 = dataframe["&-regime"]
            if self.regime_gate_mode == "pct":
                t3 = t3.rolling(self.regime_gate_rank_win, min_periods=20).rank(pct=True)
            regime_ok = pd.Series(True, index=dataframe.index)
            if self.regime_gate_min is not None:
                regime_ok &= t3 > self.regime_gate_min
            if self.regime_gate_max is not None:
                regime_ok &= t3 < self.regime_gate_max
            if self.regime_gate_style == "all":
                regime_ok_long = regime_ok_short = regime_ok
            else:
                # Тренд по той же формуле, что метка T3 (EMA fast/slow на close)
                _ef = dataframe["close"].ewm(span=self.regime_ema_fast, adjust=False).mean()
                _es = dataframe["close"].ewm(span=self.regime_ema_slow, adjust=False).mean()
                trend_up = _ef > _es
                if self.regime_gate_style == "counter":
                    # контртренд гейтится, по-тренду свободно
                    regime_ok_long = regime_ok | trend_up
                    regime_ok_short = regime_ok | ~trend_up
                else:  # "aligned": по-тренду гейтится, контртренд свободно
                    regime_ok_long = regime_ok | ~trend_up
                    regime_ok_short = regime_ok | trend_up

        # Стиль входа: state (весь период состояния) | onset (первый бар) | pullback (откат к Kijun)
        gate_l = dataframe["ichimoku_long_gate"].astype(bool)
        gate_s = dataframe["ichimoku_short_gate"].astype(bool)
        if self.entry_style == "onset":
            gate_l = gate_l & ~gate_l.shift(1, fill_value=False)
            gate_s = gate_s & ~gate_s.shift(1, fill_value=False)
        elif self.entry_style == "pullback":
            kij = dataframe["kijun_line"]
            gate_l = gate_l & (dataframe["low"] <= kij) & (dataframe["close"] > kij)
            gate_s = gate_s & (dataframe["high"] >= kij) & (dataframe["close"] < kij)

        if self.primary_target == "meta_outcome":
            # Мета-метка УЖЕ направленная (на long-барах = R лонга, на short-барах = R шорта):
            # обе стороны требуют pred > meta_min_r, знак не зеркалится.
            # G3a: при активном ctx_dyn_k порог динамический (meta_min_r + сдвиг контекста)
            if self._ctx_meta_shift is not None:
                meta_ok = t1 > (self.meta_min_r + self._ctx_meta_shift)
            else:
                meta_ok = t1 > self.meta_min_r
            # Двухгоризонтный гейт: «цель до H2 ЛИБО до H» (or) / «оба горизонта уверены» (and)
            if self.meta_horizon_2 > 0 and "&-meta2" in dataframe.columns:
                m2_ok = dataframe["&-meta2"] > self.meta2_min_r
                meta_ok = (meta_ok | m2_ok) if self.meta_gate_logic == "or" else (meta_ok & m2_ok)
            # M6 dual-family: комбинирование с классификатором (колонка = имя позитивного класса)
            if self.use_dual_family and self.cls_pos_col in dataframe.columns:
                c_ok = dataframe[self.cls_pos_col] > self.cls_tp_min
                meta_ok = (meta_ok | c_ok) if self.dual_gate_logic == "or" else (meta_ok & c_ok)
            long_cond = gate_l & dp & meta_ok & vol_keep & regime_ok_long
            short_cond = gate_s & dp & meta_ok & vol_keep & regime_ok_short
        else:
            long_cond = gate_l & dp & (t1 > self.min_slope_long_val) & vol_keep & regime_ok_long
            short_cond = (
                gate_s & dp & (t1 < -self.min_slope_short_val) & vol_keep & regime_ok_short
            )

        if self.enable_long:
            dataframe.loc[long_cond, "enter_long"] = 1
            dataframe.loc[long_cond, "enter_tag"] = "ichimoku_long"
        if self.enable_short:
            dataframe.loc[short_cond, "enter_short"] = 1
            dataframe.loc[short_cond, "enter_tag"] = "ichimoku_short"
        return dataframe

    def _populate_entry_classifier(self, dataframe: DataFrame) -> DataFrame:
        """Вход варианта 2: Ишимоку-гейт + P(успех) > cls_tp_min.

        FreqAI отдаёт вероятности колонками с ИМЕНАМИ классов, поэтому имя колонки зависит
        от `meta_class_mode`: 'tp' для m3/binary, 'win' для money.
        """
        pos_col = self.cls_pos_col
        required = (pos_col, "do_predict", "ichimoku_long_gate", "ichimoku_short_gate")
        if any(col not in dataframe.columns for col in required):
            return dataframe
        dp = dataframe["do_predict"] == 1
        tp_prob = dataframe[pos_col]  # вероятность позитивного класса
        keep = tp_prob > self.cls_tp_min
        # хардкод-коридор ATR (если задан) — переиспользуем ту же логику
        if self.atr_band_min is not None or self.atr_band_max is not None:
            atr_pct = dataframe["atr14_raw"] / dataframe["close"]
            if self.atr_band_min is not None:
                keep &= atr_pct >= self.atr_band_min
            if self.atr_band_max is not None:
                keep &= atr_pct <= self.atr_band_max
        gate_l = dataframe["ichimoku_long_gate"].astype(bool)
        gate_s = dataframe["ichimoku_short_gate"].astype(bool)
        if self.entry_style == "onset":
            gate_l = gate_l & ~gate_l.shift(1, fill_value=False)
            gate_s = gate_s & ~gate_s.shift(1, fill_value=False)
        long_cond = gate_l & dp & keep
        short_cond = gate_s & dp & keep
        if self.enable_long:
            dataframe.loc[long_cond, "enter_long"] = 1
            dataframe.loc[long_cond, "enter_tag"] = "ichimoku_long"
        if self.enable_short:
            dataframe.loc[short_cond, "enter_short"] = 1
            dataframe.loc[short_cond, "enter_tag"] = "ichimoku_short"
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # exit_mode="atr" (дефолт): выход только через custom_exit (ATR-TP + тайм-экзит).
        # exit_mode="ichimoku_tk": классический выход по обратному TK-кресту.
        if self.exit_mode == "ichimoku_tk" and not dataframe.empty:
            tenkan = dataframe["tenkan_line"]
            kijun = dataframe["kijun_line"]
            # LONG-выход: Tenkan пересекает Kijun ВНИЗ; SHORT-выход: ВВЕРХ
            cross_dn = (tenkan < kijun) & (tenkan.shift(1) >= kijun.shift(1))
            cross_up = (tenkan > kijun) & (tenkan.shift(1) <= kijun.shift(1))
            dataframe.loc[cross_dn, "exit_long"] = 1
            dataframe.loc[cross_up, "exit_short"] = 1
        return dataframe

    # ─────────────────────────────────────────────────────────────────────
    # ATR-БАРЬЕР ВХОДА (нет структурного уровня как у PPR — считаем от ATR14)
    # ─────────────────────────────────────────────────────────────────────

    def confirm_trade_entry(
        self, pair: str, order_type: str, amount: float, rate: float,
        time_in_force: str, current_time: datetime, entry_tag: Optional[str],
        side: str, **kwargs,
    ) -> bool:
        # Кулдаун реентри: не входить, пока с закрытия последней сделки по паре
        # не прошло reentry_cooldown_hours (против серий стоп→реентри в пиле)
        if self.reentry_cooldown_hours > 0:
            closed = Trade.get_trades_proxy(pair=pair, is_open=False)
            last_close = max(
                (t.close_date_utc for t in closed if t.close_date_utc), default=None
            )
            if last_close is not None and (
                (current_time - last_close).total_seconds()
                < self.reentry_cooldown_hours * 3600
            ):
                return False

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
            "[IchimokuSOL] %s %s: entry=%.5f sl=%.5f tp=%.5f atr=%.5f",
            pair, side, entry_price, sl_price, tp_price, atr,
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

    def custom_stake_amount(
        self, pair: str, current_time: datetime, current_rate: float,
        proposed_stake: float, min_stake: Optional[float], max_stake: float,
        leverage: float, entry_tag: Optional[str], side: str, **kwargs,
    ) -> float:
        """Сайзинг от предсказания меты (модификация 2026-07-21, ВЫКЛ по умолчанию).

        Линейная интерполяция стейка между sizing_min_stake и sizing_max_stake по предсказанию
        &-trend_slope (R-confidence) на отрезке [sizing_pred_floor, sizing_pred_cap], клип за
        пределами. use_pred_sizing=False (дефолт) → proposed_stake без изменений (обратная
        совместимость со всеми существующими конфигами). Требует regression-меты
        (primary_target=meta_outcome); при её отсутствии/NaN — безопасный fallback.
        """
        if not self.use_pred_sizing:
            return proposed_stake
        col = "&-mae" if self.sizing_source == "mae" else "&-trend_slope"
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df.empty or col not in df.columns:
            return proposed_stake
        pred = float(df.iloc[-1][col])
        if not np.isfinite(pred):
            return proposed_stake

        lo, hi = self.sizing_pred_floor, self.sizing_pred_cap
        if hi <= lo:
            frac = 0.0
        elif self.sizing_source == "mae":
            # ИНВЕРСИЯ: pred=lo (риска нет) → max стейк; pred=hi (на грани вето) → min стейк
            frac = (hi - pred) / (hi - lo)
        else:
            frac = (pred - lo) / (hi - lo)
        frac = float(np.clip(frac, 0.0, 1.0))
        stake = self.sizing_min_stake + frac * (self.sizing_max_stake - self.sizing_min_stake)

        if min_stake is not None:
            stake = max(stake, min_stake)
        stake = min(stake, max_stake)
        return stake

    def order_filled(self, pair: str, trade: "Trade", order: Any, current_time: datetime, **kwargs) -> None:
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
        """return None => применяется fallback stoploss из конфига (НИКОГДА return 1 — зомби)."""
        # Классический выход: без ATR-SL, только fallback конфига (крайняя защита)
        if self.exit_mode == "ichimoku_tk":
            return None
        info = self.trade_data.get(trade.id)
        if info is None:
            return None

        # Безубыток: если сделка проходила be_trigger_r × R в нашу сторону, стоп
        # подтягивается к entry + be_offset_r × R. Пройденный путь берём из экстремумов,
        # которые ведёт freqtrade (max_rate/min_rate) — они учитывают внутрибарные хвосты.
        sl_price = info["sl_price"]
        if self.be_trigger_r > 0 and info.get("risk", 0) > 0:
            entry, risk = info["entry_price"], info["risk"]
            if trade.is_short:
                best = trade.min_rate or entry
                reached_r = (entry - best) / risk
                be_price = entry - self.be_offset_r * risk
                if reached_r >= self.be_trigger_r and be_price < sl_price:
                    sl_price = be_price   # для шорта стоп сверху → «ниже» = ближе к безубытку
            else:
                best = trade.max_rate or entry
                reached_r = (best - entry) / risk
                be_price = entry + self.be_offset_r * risk
                if reached_r >= self.be_trigger_r and be_price > sl_price:
                    sl_price = be_price

        return stoploss_from_absolute(
            sl_price, current_rate=current_rate,
            is_short=trade.is_short, leverage=trade.leverage,
        )

    def custom_exit(
        self, pair: str, trade: "Trade", current_time: datetime,
        current_rate: float, current_profit: float, **kwargs,
    ) -> Optional[str]:
        # Классический выход: закрытие только по обратному TK-кресту (populate_exit_trend),
        # ни ATR-TP, ни тайм-экзита
        if self.exit_mode == "ichimoku_tk":
            return None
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
            if side == "long":
                tp_price = entry_price + risk * (self.tp_atr_mult_val / self.sl_atr_mult_val)
            else:
                tp_price = entry_price - risk * (self.tp_atr_mult_val / self.sl_atr_mult_val)
            self.trade_data[trade.id] = {
                "entry_price": entry_price, "sl_price": sl_price, "tp_price": tp_price,
                "risk": risk, "side": side, "entry_time": trade.open_date_utc,
            }
            logger.info(
                "[IchimokuSOL] trade_data ВОССТАНОВЛЕН после рестарта: %s #%s %s",
                trade.pair, trade.id, side,
            )
