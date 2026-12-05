"""
MACrossFreqAI_4h — крест скользящих средних + XGBoost-фильтр качества сигнала.

Движок написан С НУЛЯ (⛔ не наследник цепочки PPRFreqAI). Каркас сделки идентичен базовой
стратегии `MACrossBaseline_4h`, чтобы сравнение «ML против голого креста» было честным:
меняется ТОЛЬКО условие входа — добавляется порог по предсказанию модели.

Метка (`set_freqai_targets`): барьерный исход сделки в R-единицах, порт таргета
`analytics/target_lab/targets/ma_cross_outcome.py`. Вне баров пересечения метка = 0.0
(⛔ запрет #24: NaN-маска в метке разваливает обучение FreqAI). Баланс — множителем
`macross_sample_weight_multiplier` на барах события, применяется в модели
`XGBoostRegressorMACross`.

Порог входа — ПЕРЦЕНТИЛЬНЫЙ (скользящий квантиль предсказаний), а не абсолютный:
абсолютные пороги уплывают вместе с уровнем предсказаний (аудит 05.08, бот21 закрылся наглухо).
Параметр `macross_pred_quantile` в конфиге; окно квантиля `macross_pred_window`.

Признаки — зеркала лабораторных модулей: `fl_ma_geometry` (51), `fl_ma_geometry_ext` (22),
`fl_ma_cross_context` (56). Состав управляется ключом `macross_feature_blocks` в конфиге.
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, stoploss_from_absolute
from freqtrade.exchange import timeframe_to_prev_date  # П1 05.10.2026

sys.path.insert(0, os.path.dirname(__file__))
from signals._ma_cross_core import (  # noqa: E402
    atr as ma_atr,
    cross_dir,
    moving_average as ma_moving_average,
    primary_params,
)
import fl_ma_geometry, fl_ma_geometry_ext, fl_ma_cross_context  # noqa: E402

logger = logging.getLogger(__name__)



# ─────────────────────────────────────────────────────────────────────────────
# Именованные наборы признаков (матрица E-1, журнал §3.15)
# Наборы КАЧЕСТВЕННО разные и намеренно пересекаются: задача — увидеть, как признаки
# взаимодействуют между собой, а не просто померить эффект количества.
# Бюджет: N_eff при 365 днях и весе ×30 = 275, целевое отношение ≈20:1 → 12–15 признаков (§3.14).
# ─────────────────────────────────────────────────────────────────────────────
G, C = "ma_geometry__", "ma_cross_context__"

FEATURE_SETS: dict[str, list[str]] = {
    # S1 «оси» — максимальный охват смысловых осей, по 1–2 представителя от каждого блока
    "axes": [
        G+"cross_strength", G+"close_pos_in_bar",          # событие
        G+"slope_diff_5", G+"slope_short_r2_10",           # наклоны
        G+"dist", G+"dist_vel",                            # расстояние
        G+"px_vs_long",                                    # положение цены
        G+"bars_since_cross", G+"n_cross_50",              # история крестов
        C+"adx_14", C+"adx_x_dir",                         # сила тренда
        C+"natr_14", C+"squeeze_age",                      # волатильность
        C+"cusum_net_f",                                   # накопление сдвига
        C+"pos_in_w1",                                     # уровни
    ],
    # S2 «веса» — топ по измеренному составному баллу featscan, дедуп |corr|<0.85.
    # Дубль max_div_since_cross убран: на барах события тождественен dist_abs (§3.8).
    "weights": [
        C+"vol_rank_200", C+"rvol_20", C+"cusum_rate_96", C+"cusum_flips_96",
        C+"natr_14", G+"dist_abs", C+"bb_width_20", C+"parkinson_20",
        C+"dist_high_m1", C+"dist_low_w1", C+"dist_low_w2", C+"range_w1",
        C+"squeeze_age", C+"cusum_last_sign_f",
    ],
    # S3 «геометрия» — только ma_geometry, лучшие блоки по ablation (event + slope + history)
    "geometry": [
        G+"signal_dir", G+"state_sign", G+"cross_strength", G+"approach_gap",
        G+"body", G+"bar_range", G+"body_to_range", G+"close_pos_in_bar",
        G+"upper_wick", G+"lower_wick",
        G+"slope_diff_5", G+"slope_short_5", G+"slope_short_r2_10",
        G+"bars_since_cross", G+"n_cross_50",
    ],
    # S4 «контекст» — только ma_cross_context, поровну от четырёх семейств
    "context": [
        C+"adx_14", C+"adx_slope_5", C+"di_diff", C+"adx_x_dir",
        C+"natr_14", C+"atr_ratio_7_28", C+"bb_width_rank_200", C+"squeeze_age",
        C+"cusum_net_f", C+"cusum_rate_96", C+"cusum_flips_96", C+"cusum_dir_agree",
        C+"dist_low_w1", C+"pos_in_w1", C+"range_w1",
    ],
    # S5 «событие-ядро» — блок event целиком + 2 лучших наклона.
    # По ablation §3.12 удаление event обнуляет частную корреляцию (+0.064 → −0.002).
    "event_core": [
        G+"signal_dir", G+"state_sign", G+"cross_strength", G+"approach_gap",
        G+"body", G+"bar_range", G+"body_to_range", G+"close_pos_in_bar",
        G+"upper_wick", G+"lower_wick",
        G+"slope_diff_5", G+"slope_short_r2_10",
    ],
    # S6 «минимум» — ступень F1 лестницы M3a
    "min8": [
        G+"dist", G+"dist_vel", G+"slope_short_5", G+"slope_long_10",
        G+"slope_diff_5", G+"bars_since_cross", G+"n_cross_50", G+"signal_dir",
    ],
    # S7 «стандарт-30» — проектный бюджет из FEATURE_SETS.md, сбалансированная смесь
    "std30": [
        G+"signal_dir", G+"state_sign", G+"cross_strength", G+"approach_gap",
        G+"body", G+"body_to_range", G+"close_pos_in_bar", G+"upper_wick", G+"lower_wick",
        G+"dist", G+"dist_vel", G+"dist_acc", G+"dist_z_50",
        G+"slope_short_5", G+"slope_long_10", G+"slope_diff_5", G+"slope_short_r2_10",
        G+"bars_since_cross", G+"prev_state_len", G+"n_cross_50", G+"efficiency_20",
        C+"adx_14", C+"adx_slope_5", C+"adx_x_dir",
        C+"natr_14", C+"atr_ratio_7_28", C+"squeeze_age",
        C+"cusum_net_f", C+"cusum_rate_96",
        C+"dist_low_w1", C+"pos_in_w1",
    ],
}

# ── Часть 2 (P-1): механические объединения лучших наборов серии.
# Строятся кодом из уже измеренных weights/context/axes — нового отбора нет,
# значит нет и утечки отбора (журнал Части 2 §2.0).
FEATURE_SETS["top23"] = sorted(set(FEATURE_SETS["weights"]) | set(FEATURE_SETS["context"]))
FEATURE_SETS["top32"] = sorted(
    set(FEATURE_SETS["weights"]) | set(FEATURE_SETS["context"]) | set(FEATURE_SETS["axes"])
)

# ── P-5 (Часть 2 §2.7): малые наборы по итогам реверс-инжиниринга P-4.
# Единственные конфигурации в бюджете проекта 70:1 при N_eff = 275 (Ч1 §3.14).
# Три источника отбора дали почти непересекающиеся списки — берём каждый отдельно,
# чтобы деньги рассудили, какой источник чего стоит. Требуют блок `ext`.
E = "ma_geometry_ext__"
# `win6` — шесть признаков, у которых знак разделения одинаков во ВСЕХ четырёх годах
# И сила выше плацебо (циркулярный сдвиг метки, p95). Высокое значение = выигрыш.
# Отобран по указанию пользователя 2026-08-12 из группы 1 таблицы P-4a.
FEATURE_SETS["win6"] = [
    C+"adx_fast_slow",      # тренд разгоняется: быстрый ADX выше медленного
    C+"gap_low_w1_m1",      # недельная поддержка далеко от месячной
    E+"ribbon_order",       # лента средних выстроена по порядку
    C+"pos_in_m1",          # цена высоко в месячном диапазоне
    C+"cusum_net_f",        # накопленное смещение цены
    C+"cusum_flips_96",     # частота смены знака смещения
]

# ── P-11a: плацебо-контроль отбора win6 — 30 СЛУЧАЙНЫХ шестёрок из тех же 129
# признаков (numpy default_rng(7), выбор без возврата внутри набора). Вопрос: где
# результат win6 в распределении случайных наборов того же размера (журнал Ч2 §2.9).
FEATURE_SETS["rnd6_00"] = ['ma_cross_context__bars_since_high_w1', 'ma_cross_context__bb_width_20', 'ma_cross_context__break_w1', 'ma_cross_context__cusum_bars_since_s', 'ma_geometry__n_cross_50', 'ma_geometry__slope_short_r2_10']
FEATURE_SETS["rnd6_01"] = ['ma_cross_context__adx_fast_slow', 'ma_cross_context__atr_ratio_7_28', 'ma_cross_context__cusum_last_sign_s', 'ma_cross_context__rvol_ratio_10_50', 'ma_geometry__dist_min_20', 'ma_geometry_ext__dist_curv_10']
FEATURE_SETS["rnd6_02"] = ['ma_cross_context__adx_slope_5', 'ma_cross_context__cusum_fill_pos_f', 'ma_geometry__dist_lag3', 'ma_geometry__max_div_since_cross', 'ma_geometry__signal_dir', 'ma_geometry_ext__dist_reg_slope_10']
FEATURE_SETS["rnd6_03"] = ['ma_cross_context__bb_width_20', 'ma_cross_context__cusum_fill_neg_s', 'ma_cross_context__cusum_rate_96', 'ma_cross_context__range_m1_over_w1', 'ma_geometry__cross_strength', 'ma_geometry__lower_wick']
FEATURE_SETS["rnd6_04"] = ['ma_geometry__approach_gap', 'ma_geometry__dist', 'ma_geometry__slope_short_1', 'ma_geometry_ext__bars_to_cross_est', 'ma_geometry_ext__mid_vs_long', 'ma_geometry_ext__ribbon_order']
FEATURE_SETS["rnd6_05"] = ['ma_cross_context__bars_since_high_w1', 'ma_cross_context__dist_low_w2', 'ma_geometry__approach_gap', 'ma_geometry__cross_strength', 'ma_geometry__slope_long_r2_20', 'ma_geometry_ext__dist_reg_slope_10']
FEATURE_SETS["rnd6_06"] = ['ma_cross_context__adx_rank_200', 'ma_cross_context__di_minus', 'ma_cross_context__range_w1', 'ma_cross_context__vol_x_adx', 'ma_geometry__bar_range', 'ma_geometry__efficiency_20']
FEATURE_SETS["rnd6_07"] = ['ma_cross_context__cusum_fill_neg_f', 'ma_geometry__bar_above_short', 'ma_geometry__prev_state_len', 'ma_geometry__slope_long_r2_20', 'ma_geometry__state_sign', 'ma_geometry_ext__dist_reg_slope_10']
FEATURE_SETS["rnd6_08"] = ['ma_cross_context__dist_high_m1', 'ma_cross_context__dist_high_w2', 'ma_cross_context__vol_x_adx', 'ma_geometry__cross_strength', 'ma_geometry__upper_wick', 'ma_geometry_ext__mid_vs_long']
FEATURE_SETS["rnd6_09"] = ['ma_cross_context__adx_change_1', 'ma_geometry__body_to_range', 'ma_geometry__slope_short_1', 'ma_geometry_ext__bars_since_px_cross_short', 'ma_geometry_ext__dist_curv_10', 'ma_geometry_ext__px_vs_xlong']
FEATURE_SETS["rnd6_10"] = ['ma_cross_context__cusum_flips_96', 'ma_cross_context__pos_in_m1', 'ma_cross_context__pos_in_w2', 'ma_geometry__run_len_share', 'ma_geometry__slope_long_3', 'ma_geometry_ext__curv_long_10']
FEATURE_SETS["rnd6_11"] = ['ma_geometry__dist_lag2', 'ma_geometry__dist_vel', 'ma_geometry__lower_wick', 'ma_geometry__n_cross_50', 'ma_geometry__px_vs_long_pct', 'ma_geometry__px_vs_short']
FEATURE_SETS["rnd6_12"] = ['ma_cross_context__di_agree_dir', 'ma_cross_context__range_w1', 'ma_geometry__dist_lag1', 'ma_geometry__dist_z_50', 'ma_geometry__slope_long_3', 'ma_geometry__state_sign']
FEATURE_SETS["rnd6_13"] = ['ma_cross_context__cusum_net_s', 'ma_cross_context__dist_high_m1', 'ma_geometry__body', 'ma_geometry__px_vs_long', 'ma_geometry__px_vs_short_pct', 'ma_geometry_ext__curv_short_5']
FEATURE_SETS["rnd6_14"] = ['ma_cross_context__adx_14', 'ma_cross_context__pos_in_m1', 'ma_geometry__dist_max_20', 'ma_geometry__efficiency_20', 'ma_geometry__px_vs_short', 'ma_geometry_ext__dist_reg_r2_10']
FEATURE_SETS["rnd6_15"] = ['ma_cross_context__bars_since_high_w1', 'ma_geometry__dist_z_50', 'ma_geometry__prev_cross_dir', 'ma_geometry__px_vs_short_pct', 'ma_geometry__slope_long_10', 'ma_geometry__slope_short_5']
FEATURE_SETS["rnd6_16"] = ['ma_geometry__bar_above_long', 'ma_geometry__slope_diff_5', 'ma_geometry__slope_long_20', 'ma_geometry__slope_long_3', 'ma_geometry_ext__dist_reg_r2_10', 'ma_geometry_ext__ribbon_order']
FEATURE_SETS["rnd6_17"] = ['ma_cross_context__bars_since_low_w1', 'ma_cross_context__gap_high_w1_m1', 'ma_geometry__approach_gap', 'ma_geometry__prev_state_len', 'ma_geometry_ext__bars_since_px_cross_long', 'ma_geometry_ext__slope_rank_short_100']
FEATURE_SETS["rnd6_18"] = ['ma_cross_context__adx_rank_200', 'ma_geometry__body_to_range', 'ma_geometry__close_pos_in_bar', 'ma_geometry__efficiency_20', 'ma_geometry__px_vs_long', 'ma_geometry_ext__short_vs_mid']
FEATURE_SETS["rnd6_19"] = ['ma_cross_context__adx_change_1', 'ma_cross_context__cusum_rate_96', 'ma_cross_context__di_diff', 'ma_cross_context__gap_high_w1_m1', 'ma_geometry__px_vs_short', 'ma_geometry_ext__dist_curv_10']
FEATURE_SETS["rnd6_20"] = ['ma_cross_context__cusum_fill_neg_f', 'ma_cross_context__dist_low_w2', 'ma_cross_context__range_m1_over_w1', 'ma_cross_context__rvol_20', 'ma_cross_context__squeeze_age', 'ma_geometry__bars_since_cross']
FEATURE_SETS["rnd6_21"] = ['ma_cross_context__atr_change_10', 'ma_geometry__dist_lag5', 'ma_geometry__n_cross_100', 'ma_geometry__slope_agree', 'ma_geometry__slope_long_r2_20', 'ma_geometry_ext__bars_since_px_cross_short']
FEATURE_SETS["rnd6_22"] = ['ma_cross_context__bb_width_20', 'ma_cross_context__break_w1', 'ma_cross_context__dist_low_m1', 'ma_cross_context__vol_rank_200', 'ma_geometry__dist_pct', 'ma_geometry_ext__dist_reg_r2_10']
FEATURE_SETS["rnd6_23"] = ['ma_cross_context__bars_since_high_w1', 'ma_cross_context__di_agree_dir', 'ma_cross_context__di_minus', 'ma_geometry__body_to_range', 'ma_geometry__slope_short_5', 'ma_geometry_ext__px_vs_xlong']
FEATURE_SETS["rnd6_24"] = ['ma_cross_context__adx_rank_200', 'ma_cross_context__dist_high_m1', 'ma_geometry__dist_lag3', 'ma_geometry__dist_lag5', 'ma_geometry__run_len_share', 'ma_geometry_ext__dist_reg_slope_10']
FEATURE_SETS["rnd6_25"] = ['ma_cross_context__atr_ratio_7_28', 'ma_cross_context__dist_low_w2', 'ma_cross_context__range_m1_over_w1', 'ma_geometry__bars_since_cross', 'ma_geometry__dist_min_20', 'ma_geometry_ext__ma_long_env_pos']
FEATURE_SETS["rnd6_26"] = ['ma_cross_context__atr_change_10', 'ma_cross_context__expansion_age', 'ma_geometry__bar_above_long', 'ma_geometry__close_pos_in_bar', 'ma_geometry__slope_long_10', 'ma_geometry__slope_short_r2_10']
FEATURE_SETS["rnd6_27"] = ['ma_cross_context__cusum_bars_since_f', 'ma_cross_context__cusum_fill_pos_s', 'ma_cross_context__expansion_age', 'ma_geometry__max_div_since_cross', 'ma_geometry__prev_state_len', 'ma_geometry__upper_wick']
FEATURE_SETS["rnd6_28"] = ['ma_cross_context__break_w1', 'ma_cross_context__cusum_last_sign_s', 'ma_geometry__dist_lag3', 'ma_geometry__dist_std_20', 'ma_geometry__lower_wick', 'ma_geometry__slope_short_10']
FEATURE_SETS["rnd6_29"] = ['ma_cross_context__rvol_ratio_10_50', 'ma_geometry__dist_z_50', 'ma_geometry__slope_diff_5', 'ma_geometry__slope_short_10', 'ma_geometry__slope_short_r2_10', 'ma_geometry_ext__px_vs_mid']

# ── P-7: объединения для раздельных голов ансамбля с win6 (Ч2 §2.9)
FEATURE_SETS["win6_weights"] = sorted(set(FEATURE_SETS["win6"]) | set(FEATURE_SETS["weights"]))
FEATURE_SETS["win6_context"] = sorted(set(FEATURE_SETS["win6"]) | set(FEATURE_SETS["context"]))
# ── КОНЕЦ FEATURE_SETS ──

class MACrossFreqAI_4h(IStrategy):
    """Крест EMA10/50 с ATR-барьерами + ML-фильтр качества сигнала."""

    INTERFACE_VERSION = 3
    timeframe = "4h"
    can_short = True

    minimal_roi = {"0": 100.0}
    stoploss = -0.99
    use_custom_stoploss = True
    trailing_stop = False

    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    startup_candle_count: int = 250

    # ── каркас сделки: 1:1 с MACrossBaseline_4h ────────────────────────────
    sl_mult: float = 1.5
    tp_mult: float = 3.0
    max_bars: int = 24
    leverage_value: float = 3.0

    # ── ML-фильтр ──────────────────────────────────────────────────────────
    pred_quantile: float = 0.50      # порог: доля сигналов, которую отбрасываем
    pred_window: int = 50            # окно квантиля, измеряется в СОБЫТИЯХ (~1 год на 4h)
    pred_min_events: int = 15        # минимум событий для расчёта порога

    def bot_start(self, **kwargs) -> None:
        """Параметры каркаса и фильтра из секции `macross` конфига."""
        cfg = (self.config or {}).get("macross", {})
        self.sl_mult = float(cfg.get("sl_mult", self.sl_mult))
        self.tp_mult = float(cfg.get("tp_mult", self.tp_mult))
        self.max_bars = int(cfg.get("max_bars", self.max_bars))
        self.pred_quantile = float(cfg.get("pred_quantile", self.pred_quantile))
        self.pred_window = int(cfg.get("pred_window", self.pred_window))
        self.pred_min_events = int(cfg.get("pred_min_events", self.pred_min_events))

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: Optional[str],
                 side: str, **kwargs) -> float:
        """Фиксированное плечо линии."""
        return min(self.leverage_value, max_leverage)

    def _ma_params(self) -> tuple[int, int, str]:
        """Параметры средних: секция `macross` конфига перекрывает `PRIMARY`."""
        cfg = (self.config or {}).get("macross", {})
        s, l, k = primary_params()
        return int(cfg.get("short", s)), int(cfg.get("long", l)), str(cfg.get("kind", k))

    # ─────────────────────────────────────────────────────────────────────
    # FreqAI: признаки и метка
    # ─────────────────────────────────────────────────────────────────────
    def feature_engineering_standard(self, dataframe: DataFrame, metadata: dict,
                                     **kwargs) -> DataFrame:
        """
        Признаки линии. Состав блоков управляется `macross_feature_blocks` в конфиге:
        список из {geometry, ext, context}. По умолчанию — geometry + context
        (лучшая точка матрицы M3c: без блока `ribbon`, журнал §3.12).
        """
        blocks = (self.config or {}).get("freqai", {}).get(
            "macross_feature_blocks", ["geometry", "context"])
        logger.info(f"MACross blocks из конфига: {blocks}")
        parts = []
        if "geometry" in blocks:
            parts.append(("ma_geometry", fl_ma_geometry.build(dataframe)))
        if "ext" in blocks:
            parts.append(("ma_geometry_ext", fl_ma_geometry_ext.build(dataframe)))
        if "context" in blocks:
            parts.append(("ma_cross_context", fl_ma_cross_context.build(dataframe)))
        # именованный набор (ключ `macross_feature_set`) перекрывает выбор блоков
        fset = (self.config or {}).get("freqai", {}).get("macross_feature_set", "")
        keep = set(FEATURE_SETS[fset]) if fset else None
        if fset:
            logger.info(f"MACross набор признаков: '{fset}' ({len(FEATURE_SETS[fset])} штук)")
        added = 0
        for grp, block in parts:
            for col in block.columns:
                name = f"{grp}__{col}"
                if keep is not None and name not in keep:
                    continue
                dataframe[f"%-{name}"] = block[col]
                added += 1
        if keep is not None and added != len(keep):
            missing = keep - {f"{g}__{c}" for g, b in parts for c in b.columns}
            raise ValueError(f"набор '{fset}': не найдены признаки {sorted(missing)}")

        # маркер бара события — по нему модель усиливает вес обучающих строк
        short_p, long_p, kind = self._ma_params()
        dataframe["%-ma_cross_mark"] = (cross_dir(dataframe, short_p, long_p, kind) != 0).astype(float)
        logger.info(f"MACross признаков: {len([c for c in dataframe.columns if c.startswith('%-')])}")
        return dataframe

    def set_freqai_targets(self, dataframe: DataFrame, metadata: dict, **kwargs) -> DataFrame:
        """
        Барьерный исход сделки в R. Порт `ma_cross_outcome.compute` 1:1.

        ⛔ Маску НЕ применяем: метка определена на всех барах, вне события = 0.0 (запрет #24).
        """
        short_p, long_p, kind = self._ma_params()
        horizon, sl_m, tp_m = self.max_bars, self.sl_mult, self.tp_mult
        cost_frac = float((self.config or {}).get("macross", {}).get("cost_frac", 0.0012))

        n = len(dataframe)
        op = dataframe["open"].to_numpy(float)
        close = dataframe["close"].to_numpy(float)
        high = dataframe["high"].to_numpy(float)
        low = dataframe["low"].to_numpy(float)
        a = ma_atr(dataframe).to_numpy(float)
        cd = cross_dir(dataframe, short_p, long_p, kind).to_numpy(float)
        rr = tp_m / sl_m

        lab = np.zeros(n, dtype=float)
        for t in range(n - horizon - 1):
            d = cd[t]
            if d == 0.0:
                continue
            risk = sl_m * a[t]
            if not np.isfinite(risk) or risk <= 0:
                continue
            entry = op[t + 1]
            cost_r = cost_frac * entry / risk
            hi = high[t + 1: t + 1 + horizon]
            lo = low[t + 1: t + 1 + horizon]
            if d > 0:
                tp_hits = hi >= entry + tp_m * a[t]
                sl_hits = lo <= entry - risk
                end_r = (close[t + horizon] - entry) / risk
            else:
                tp_hits = lo <= entry - tp_m * a[t]
                sl_hits = hi >= entry + risk
                end_r = (entry - close[t + horizon]) / risk
            tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else horizon + 1
            sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else horizon + 1
            if tp_i < sl_i:
                lab[t] = rr - cost_r
            elif sl_i <= horizon:
                lab[t] = -1.0 - cost_r
            else:
                lab[t] = float(np.clip(end_r, -1.0, rr)) - cost_r
        heads = list((self.config or {}).get("freqai", {}).get("macross_heads", []))
        if heads:
            # P-2: многоголовый режим — вместо одной метки R несколько раздельных исходов.
            # Порядок колонок здесь задаёт порядок `dk.label_list` и голов модели.
            parts = self._build_heads(dataframe)
            for h in heads:
                if h not in parts:
                    raise ValueError(f"неизвестная голова '{h}', доступны: {sorted(parts)}")
                dataframe[f"&-{h}"] = parts[h]
            return dataframe

        dataframe["&-outcome"] = self._build_label(dataframe, lab)
        return dataframe

    def _build_heads(self, df: DataFrame) -> dict[str, np.ndarray]:
        """
        Раздельные исходы сетапа для многоголовых конструкций P-2 (журнал Ч2 §4.7).

        Все метки определены на ВСЕХ барах, вне креста = 0.0 (запрет #24); баланс — весом.
        Каркас 1:1 с `set_freqai_targets`: вход по `open[t+1]`, барьеры от ATR бара сигнала.

        tp  — 1.0, если тейк достигнут РАНЬШЕ стопа (иначе 0.0)
        sl  — 1.0, если стоп задет раньше тейка
        to  — 1.0, если за горизонт не сработал ни один барьер (выход по времени)
        mfe — ход в свою сторону в ATR (положительный)
        mae — ход против позиции в ATR, со знаком минус (чем ближе к нулю, тем лучше)
        """
        sp, lp, k = self._ma_params()
        H, sl_m, tp_m = self.max_bars, self.sl_mult, self.tp_mult
        n = len(df)
        op = df["open"].to_numpy(float)
        hi_a, lo_a = df["high"].to_numpy(float), df["low"].to_numpy(float)
        a = ma_atr(df).to_numpy(float)
        cd = cross_dir(df, sp, lp, k).to_numpy(float)

        out = {name: np.zeros(n, dtype=float) for name in ("tp", "sl", "to", "mfe", "mae")}
        for t in range(n - H - 1):
            d = cd[t]
            if d == 0.0:
                continue
            atr_t, entry = a[t], op[t + 1]
            if not np.isfinite(atr_t) or atr_t <= 0 or not np.isfinite(entry):
                continue
            hh = hi_a[t + 1: t + 1 + H]
            ll = lo_a[t + 1: t + 1 + H]
            if d > 0:
                tp_hits, sl_hits = hh >= entry + tp_m * atr_t, ll <= entry - sl_m * atr_t
                mfe, mae = (hh.max() - entry) / atr_t, (entry - ll.min()) / atr_t
            else:
                tp_hits, sl_hits = ll <= entry - tp_m * atr_t, hh >= entry + sl_m * atr_t
                mfe, mae = (entry - ll.min()) / atr_t, (hh.max() - entry) / atr_t
            tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else H + 1
            sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else H + 1
            if tp_i < sl_i:
                out["tp"][t] = 1.0
            elif sl_i <= H:
                out["sl"][t] = 1.0
            else:
                out["to"][t] = 1.0
            out["mfe"][t] = float(np.clip(max(mfe, 0.0), 0.0, 8.0))
            out["mae"][t] = float(np.clip(-max(mae, 0.0), -8.0, 0.0))
        return out

    def _build_label(self, df: DataFrame, outcome: np.ndarray) -> np.ndarray:
        """
        Альтернативные метки для матрицы T-1. Ключ `macross_target` в секции `macross`.
        Все определены на ВСЕХ барах, вне креста = 0.0 (запрет #24).

        outcome        — барьерный исход в R (базовый, уже посчитан вызывающей стороной)
        stopsurv       — запас до стопа в ATR: sl_mult − MAE (порт ma_cross_stop_survival)
        quality_mfe    — ход в свою сторону в ATR (голова 1 двойного барьера)
        quality_mae    — ход против позиции в ATR со знаком минус (голова 2)
        regime_persist — доля следующих H баров, где знак расхождения средних сохранился
        fwd_eff        — Kaufman efficiency вперёд: |нетто| / путь за H баров
        """
        kind = str((self.config or {}).get("macross", {}).get("target", "outcome"))
        if kind == "outcome":
            return outcome
        sp, lp, k = self._ma_params()
        H, sl_m = self.max_bars, self.sl_mult
        n = len(df)
        op, hi_a, lo_a, cl = (df["open"].to_numpy(float), df["high"].to_numpy(float),
                              df["low"].to_numpy(float), df["close"].to_numpy(float))
        a = ma_atr(df).to_numpy(float)
        cd = cross_dir(df, sp, lp, k).to_numpy(float)
        from signals._ma_cross_core import spread as _spread
        sprd = np.sign(_spread(df, sp, lp, k).to_numpy(float))
        out = np.zeros(n, dtype=float)
        for i in range(n - H - 1):
            d = cd[i]
            if d == 0.0:
                continue
            atr_i, entry = a[i], op[i + 1]
            if not np.isfinite(atr_i) or atr_i <= 0 or not np.isfinite(entry):
                continue
            hh = hi_a[i + 1: i + 1 + H]; ll = lo_a[i + 1: i + 1 + H]
            if d > 0:
                mfe, mae = (hh.max() - entry) / atr_i, (entry - ll.min()) / atr_i
            else:
                mfe, mae = (entry - ll.min()) / atr_i, (hh.max() - entry) / atr_i
            mfe, mae = max(mfe, 0.0), max(mae, 0.0)
            if kind == "stopsurv":
                out[i] = float(np.clip(sl_m - mae, -6.0, 6.0))
            elif kind == "quality_mfe":
                out[i] = float(np.clip(mfe, 0.0, 8.0))
            elif kind == "quality_mae":
                out[i] = float(np.clip(-mae, -8.0, 0.0))
            elif kind == "regime_persist":
                seg = sprd[i + 1: i + 1 + H]
                out[i] = float(np.mean(seg == d))
            elif kind == "fwd_eff":
                seg = cl[i: i + 1 + H]
                path = np.abs(np.diff(seg)).sum()
                out[i] = float(abs(seg[-1] - seg[0]) / path) if path > 0 else 0.0
            else:
                raise ValueError(f"неизвестный macross_target: {kind}")
        return out

    # ─────────────────────────────────────────────────────────────────────
    # Торговая логика
    # ─────────────────────────────────────────────────────────────────────
    @property
    def plot_config(self) -> dict:
        """Отображение в FreqUI (ошибка #38: индикаторы — по именам колонок, эмит ДО FreqAI)."""
        return {
            "main_plot": {
                "ema_short": {"color": "#26a69a"},
                "ema_long": {"color": "#ef5350"},
            },
            "subplots": {
                "Score": {"pred_score": {"color": "#42a5f5"}, "pred_thr": {"color": "#ab47bc"}},
            },
        }

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Каркас + запуск FreqAI."""
        if dataframe.empty:
            return dataframe
        short_p, long_p, kind = self._ma_params()
        dataframe["atr"] = ma_atr(dataframe)
        dataframe["cross_dir"] = cross_dir(dataframe, short_p, long_p, kind)
        # линии креста для графика — ДО FreqAI (ошибка #38)
        dataframe["ema_short"] = ma_moving_average(dataframe["close"], short_p, kind)
        dataframe["ema_long"] = ma_moving_average(dataframe["close"], long_p, kind)

        # в webserver-режиме (просмотр бэктеста в FreqUI) тяжёлый ML не звать — иначе
        # переобучение на каждый показ графика и таймаут `pair_history` (ошибка #38);
        # pred_*-колонки эмитим NaN-safe, торговой логики этот режим не касается
        from freqtrade.enums import RunMode
        if self.dp and self.dp.runmode == RunMode.WEBSERVER:
            for col in ("pred_score", "pred_thr"):
                if col not in dataframe.columns:
                    dataframe[col] = np.nan
            return dataframe          # без do_predict — по нему populate_entry_trend видит режим

        dataframe = self.freqai.start(dataframe, metadata, self)

        # Перцентильный порог по ПРОШЛЫМ СОБЫТИЯМ.
        # ⚠️ Считать rolling прямо по колонке нельзя: кресты — это ~2.5% баров, и окно в барах
        # никогда не набирает min_periods (проверено: 0 сделок). Квантиль берём по ряду,
        # состоящему ТОЛЬКО из событий, окно измеряется в СОБЫТИЯХ, затем результат
        # раскладывается обратно на все бары через ffill.
        # `.shift(1)` — порог строится по предыдущим событиям, текущее в свой порог не входит.
        heads = list((self.config or {}).get("freqai", {}).get("macross_heads", []))
        if heads:
            return self._multi_head_thresholds(dataframe, heads)

        ev = dataframe.loc[dataframe["cross_dir"] != 0, "&-outcome"]
        thr_ev = (ev.rolling(self.pred_window, min_periods=self.pred_min_events)
                  .quantile(self.pred_quantile).shift(1))
        dataframe["pred_thr"] = thr_ev.reindex(dataframe.index).ffill()
        return dataframe

    def _event_quantile(self, dataframe: DataFrame, col: str, q: float) -> pd.Series:
        """Скользящий перцентиль колонки ПО СОБЫТИЯМ (окно в событиях), разложенный на бары."""
        ev = dataframe.loc[dataframe["cross_dir"] != 0, col]
        thr = (ev.rolling(self.pred_window, min_periods=self.pred_min_events)
               .quantile(q).shift(1))
        return thr.reindex(dataframe.index).ffill()

    def _multi_head_thresholds(self, dataframe: DataFrame, heads: list[str]) -> DataFrame:
        """
        Пороги многоголовых схем P-2 (журнал Ч2 §4.7). Ключи секции `macross`:

        gate = "and2"   — вход, если голова 1 выше своего перцентиля И голова 2 ниже своего
                          (варианты A и B). Пороги: `pred_quantile` для первой головы,
                          `pred_quantile_2` для второй.
        gate = "score"  — комбинированный балл `голова1 − lam × голова2`, один перцентильный
                          порог `pred_quantile` (вариант C). Коэффициент `score_lam`.
        gate = "argmax" — вход по первой голове, но только если она максимальная из трёх
                          (вариант D, три класса исхода).
        """
        cfg = (self.config or {}).get("macross", {})
        gate = str(cfg.get("gate", "and2"))
        cols = [f"&-{h}" for h in heads]
        if gate == "score":
            lam = float(cfg.get("score_lam", 1.0))
            dataframe["pred_score"] = dataframe[cols[0]] - lam * dataframe[cols[1]]
            dataframe["pred_thr"] = self._event_quantile(dataframe, "pred_score",
                                                         self.pred_quantile)
        elif gate == "argmax":
            dataframe["pred_thr"] = self._event_quantile(dataframe, cols[0], self.pred_quantile)
            dataframe["pred_best"] = dataframe[cols].to_numpy().argmax(axis=1)
        else:                                     # and2 — двумерный гейт
            q2 = float(cfg.get("pred_quantile_2", 0.5))
            dataframe["pred_thr"] = self._event_quantile(dataframe, cols[0], self.pred_quantile)
            dataframe["pred_thr_2"] = self._event_quantile(dataframe, cols[1], q2)
        return dataframe

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Вход по кресту, если предсказание модели выше скользящего перцентиля."""
        if dataframe.empty:
            return dataframe
        if "do_predict" not in dataframe.columns:
            return dataframe          # webserver-просмотр (#38): ML не гонялся, входы не считаем
        base_ok = (dataframe["atr"].notna() & (dataframe["atr"] > 0)
                   & dataframe["do_predict"].astype(bool))
        heads = list((self.config or {}).get("freqai", {}).get("macross_heads", []))
        if heads:
            cfg = (self.config or {}).get("macross", {})
            gate = str(cfg.get("gate", "and2"))
            cols = [f"&-{h}" for h in heads]
            if gate == "score":
                ok = base_ok & (dataframe["pred_score"] > dataframe["pred_thr"])
            elif gate == "argmax":
                # вход по первой голове: она должна быть и выше порога, и максимальной из трёх
                ok = (base_ok & (dataframe[cols[0]] > dataframe["pred_thr"])
                      & (dataframe["pred_best"] == 0))
            else:
                ok = (base_ok & (dataframe[cols[0]] > dataframe["pred_thr"])
                      & (dataframe[cols[1]] < dataframe["pred_thr_2"]))
        else:
            ok = base_ok & (dataframe["&-outcome"] > dataframe["pred_thr"])
        dataframe.loc[ok & (dataframe["cross_dir"] > 0), ["enter_long", "enter_tag"]] = (1, "ml_up")
        dataframe.loc[ok & (dataframe["cross_dir"] < 0), ["enter_short", "enter_tag"]] = (1, "ml_dn")
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Выходов по сигналу нет — только барьеры."""
        return dataframe

    def _entry_bar(self, trade: Trade) -> datetime:
        """Начало бара входа (сверка live↔bt 05.10.2026, П1).

        В live `trade.open_date_utc` = открытие бара + секунды исполнения (12:00:09), в бэктесте — ровно открытие
        бара. Сравнения дат баров с сырым `open_date_utc` в live после закрытия бара входа брали ATR бара ВХОДА
        вместо сигнального и выбрасывали бар входа из «закрытых баров сделки» (интра, пик, runner, безубыток).
        Округление до начала бара: бэктест бит-в-бит, live = исследованная конструкция.
        """
        return timeframe_to_prev_date(self.timeframe, trade.open_date_utc)

    def _entry_atr(self, pair: str, trade: Trade) -> Optional[float]:
        """ATR14 на баре СИГНАЛА. Строго `<`: `<=` вернул бы ATR бара входа (lookahead)."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        rows = df.loc[df["date"] < self._entry_bar(trade)]
        if rows.empty:
            return None
        v = rows.iloc[-1]["atr"]
        return None if pd.isna(v) or v <= 0 else float(v)

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, after_fill: bool,
                        **kwargs) -> Optional[float]:
        """Стоп 1.5×ATR14 от входа. Нет данных → None (не 1: иначе зомби-позиция)."""
        a = self._entry_atr(pair, trade)
        if a is None:
            return None
        off = self.sl_mult * a
        stop = trade.open_rate + off if trade.is_short else trade.open_rate - off
        return stoploss_from_absolute(stop, current_rate, is_short=trade.is_short,
                                      leverage=trade.leverage)

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        """Тейк 3.0×ATR14 и временной барьер."""
        a = self._entry_atr(pair, trade)
        if a is not None:
            target = self.tp_mult * a
            reached = (current_rate <= trade.open_rate - target if trade.is_short
                       else current_rate >= trade.open_rate + target)
            if reached:
                return "take_profit"
        if current_time - self._entry_bar(trade) >= timedelta(hours=4 * self.max_bars):
            return "time_barrier"
        return None
