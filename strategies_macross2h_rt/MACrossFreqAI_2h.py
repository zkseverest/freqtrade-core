"""
MACrossFreqAI_2h — ML-движок линии MACross на 2h. ОТДЕЛЬНЫЙ файл (решение пользователя
05.09.2026: «сделай отдельный движок на 2-часовиках, вероятно будут и другие изменения»).

Происхождение: полная копия `strategies_macross/MACrossFreqAI_4h.py` на 05.09.2026, без
наследования. Каталог `strategies_macross2h/` самодостаточен (свои `vol_state`, `fl_ma_*`,
`signals/`) — правки 2h-линии не касаются 4h-ботов.

Отличия от 4h-оригинала (журнал MACross_2h_Research.md §20, задание MACross2h_ML_retest):
  1. `timeframe = "2h"`; дефолты в свечах пересчитаны на тот же срок: `max_bars` 48
     (4 суток), `runner_cap_bars` 180 (15 суток).
  2. Шесть мест, где длительность бара была зашита как `timedelta(hours=4 * …)`
     (защита свечи входа, брейк-ивен be12, потолок runner, ТАЙМ-БАРЬЕР, эпизод сигнала,
     возраст сделки), считаются через `self._tf_sec`. В 4h-версии на 2h тайм-барьер был
     16 суток вместо 8 — из-за этого все ML-прогоны 04–05.09 признаны невалидными (§20).
  3. Крест ПАРЫ в модулях признаков: `fl_ma_*.build(df, cross)` получает крест из
     `macross.short/long` (флаг `macross.features_use_pair_cross`, дефолт True). На 4h
     геометрия считалась по PRIMARY 10/50 независимо от пары.
  4. Гейт `"none"`: модель обучается, но не фильтрует — контроль паритета стенда против
     `MACrossBaseline_2h` (обязателен до ML-точек).
Остальное — 1:1 с 4h-оригиналом; его докстринг ниже сохранён как история линии.

── оригинальный докстринг 4h-движка ──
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
import threading
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.exchange import timeframe_to_prev_date, timeframe_to_seconds
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy, stoploss_from_absolute

sys.path.insert(0, os.path.dirname(__file__))
from signals._ma_cross_core import (  # noqa: E402
    atr as ma_atr,
    cross_dir,
    moving_average as ma_moving_average,
    primary_params,
)
import fl_ma_geometry, fl_ma_geometry_ext, fl_ma_cross_context  # noqa: E402
import vol_state  # noqa: E402  — флаги `macross.vol_state` / `macross.regime` (ветка XLM VolState)
import exit_maturn  # noqa: E402  — выход по слому быстрой EMA после доли тейка (`macross.maturn`, 25.09.2026)
import fl_ma_trade_state  # noqa: E402  — состояние сделки сегмента: блок признаков `trade` и метки голов выхода (MLExit)
import exit_ml  # noqa: E402  — ML-выход H1 «держать» / H2 «резать» (`macross.exit_ml`, бриф MLExit 25.09.2026)
import exit_regime  # noqa: E402  — тейк по режиму недельного тренда (`macross.exit_regime`, MLExit v3 §11.3, 26.09.2026)
import exit_cross  # noqa: E402  — выход / переворот по пересечению EMA (`macross.exit_cross`, MLExit v4 §12.2, 27.09.2026)
import regime_dcbb  # noqa: E402  — фильтр тренд / флэт «Дончиан + Боллинджер» (`macross.regime_dcbb`, фабрика ZEC_Regime 06.10.2026)
import exit_ratchet  # noqa: E402  — скользящий тейк «храповик» (`macross.ratchet`, гипотеза пользователя 27.10.2026); без секции — бит-в-бит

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

# ── портфельный бот (08.10.2026): пер-парные параметры конструкции ────────────────────────────────────────────────
# Значения каркаса / слоёв читаются как свойства: глобальное значение (секция `macross` → `bot_start`, иначе дефолт
# `_PP_DEFAULTS`) либо, если выставлен контекст пары (`_use(pair)`, thread-local) и у пары есть ключ в `macross_pairs`,
# пер-парное. Ключ в общей секции `macross` выигрывает (как `MACrossBaseline_2h._bp`); без `macross_pairs` — бит-в-бит прежнее.
_PP_DEFAULTS: dict = {"sl_mult": 1.5, "tp_mult": 3.0, "max_bars": 48, "label_bars": 0, "pred_quantile": 0.50,
                      "no_exit_first_bar": False, "intra_enabled": False, "intra_pullback_atr": 0.5, "intra_target_atr": 1.5,
                      "intra_trigger": "closed_bar", "sl_floor_pct": None, "tp_trail_atr": 0.0, "be12_bars": 0,
                      "be12_min_peak_atr": 1.0, "runner_cap_bars": 180, "runner_mode": "", "runner_trail_atr": 3.0}
_PP_KEYS: dict = {"sl_mult": float, "tp_mult": float, "max_bars": int, "label_bars": int, "pred_quantile": float,
                  "no_exit_first_bar": bool, "sl_floor_pct": (lambda v: None if v is None else float(v)), "tp_trail_atr": float,
                  "be12_bars": int, "be12_min_peak_atr": float, "runner_cap_bars": int, "runner_mode": str, "runner_trail_atr": float}


def _pp_property(name: str) -> property:
    """Свойство параметра конструкции: чтение — через `_pp_value`, запись (из `bot_start`) — глобальное значение."""
    def get(self):
        return self._pp_value(name)

    def set_(self, value):
        self.__dict__["_g_" + name] = value
    return property(get, set_)


def _ppx_property(name: str) -> property:
    """Пер-парная СЕКЦИЯ слоя (копия pf2, 16.10.2026): `maturn` / `mlx` / `xreg` / `xcr` / `rgf` текущей пары из её эффективного конфига
    (`macross_pairs[пара]`, ключ общей секции выигрывает); без `macross_pairs` или вне контекста пары — глобальное значение из `bot_start` (бит-в-бит)."""
    def get(self):
        g = self.__dict__.get("_gx_" + name)
        pair = self._cur_pair()
        if not pair or not self._pp_section(pair):
            return g
        cache = self.__dict__.setdefault("_ppx_cache", {})
        key = (name, pair)
        if key not in cache:
            cache[key] = _PPX_PARSERS[name](self._eff_config())
        return cache[key]

    def set_(self, value):
        self.__dict__["_gx_" + name] = value
    return property(get, set_)


_PPX_PARSERS: dict = {"maturn": exit_maturn.cfg_maturn, "mlx": exit_ml.cfg_exit_ml, "xreg": exit_regime.cfg_exit_regime,
                      "xcr": exit_cross.cfg_exit_cross, "rgf": regime_dcbb.cfg_regime_dcbb,
                      "rch": exit_ratchet.cfg_ratchet}   # храповик тейка (27.10.2026): пер-парная секция `ratchet`


class MACrossFreqAI_2h(IStrategy):
    """Крест EMA10/50 с ATR-барьерами + ML-фильтр качества сигнала."""

    INTERFACE_VERSION = 3
    timeframe = "2h"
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
    sl_mult = _pp_property("sl_mult")  # портфельный бот: пер-парное значение через контекст пары
    tp_mult = _pp_property("tp_mult")  # портфельный бот: пер-парное значение через контекст пары
    max_bars = _pp_property("max_bars")  # портфельный бот: пер-парное значение через контекст пары
    leverage_value: float = 3.0
    # Горизонт МЕТКИ голов (`macross.label_bars`). 0 = как было: метка на горизонте сделки `max_bars`.
    # Трек ZEC, шаг 2 (задание пользователя 09.09.2026): метка головы может быть КОРОЧЕ тайм-барьера
    # сделки — модель учится на ближнем исходе, сделка живёт дольше. На выход/раннер не влияет.
    label_bars = _pp_property("label_bars")  # портфельный бот: пер-парное значение через контекст пары

    # ── ML-фильтр ──────────────────────────────────────────────────────────
    pred_quantile = _pp_property("pred_quantile")  # портфельный бот: пер-парное значение через контекст пары
    pred_window: int = 50            # окно квантиля, в СОБЫТИЯХ (на 4h ≈ год; на 2h у частых крестов ≈ 4 месяца — задавать конфигом)
    pred_min_events: int = 15        # минимум событий для расчёта порога

    # ── модификации входа/выхода (задание 2026-08-18, журнал Ч2 §4.15) ─────
    entry_signal_bars: int = 1       # свечей действия сигнала: 1 = только бар креста (как было)
    no_exit_first_bar = _pp_property("no_exit_first_bar")  # портфельный бот: пер-парное значение через контекст пары
    # ── intra-corridor (ветка MACross_XLM_IntraCorridor, порт в движок 2026-08-31) ──
    # Вспомогательные входы ВНУТРИ живой сделки: при откате на k·ATR от цены ПЕРВОГО входа
    # добавляем объём, равный исходному; при ходе на m·ATR от цены доп. входа — частично
    # закрываем его. Барьеры основной сделки привязаны к первому входу и не смещаются.
    # Ключи `macross.intra`; конфигу нужен "position_adjustment_enable": true.
    intra_enabled = _pp_property("intra_enabled")  # портфельный бот: пер-парное значение через контекст пары
    intra_pullback_atr = _pp_property("intra_pullback_atr")  # портфельный бот: пер-парное значение через контекст пары
    intra_target_atr = _pp_property("intra_target_atr")  # портфельный бот: пер-парное значение через контекст пары
    intra_trigger = _pp_property("intra_trigger")  # портфельный бот: пер-парное значение через контекст пары
    #                                   "rate" — по текущей цене (1h-исполнение при timeframe_detail)
    # входные фильтры (секция `macross.entry_filter`, дефолт ВЫКЛ — None):
    ef_atr_min_pct: Optional[float] = None   # не входить, если ATR ≤ X % от close сигнального бара
    ef_stop_min_pct: Optional[float] = None  # а1 (§7.4): не входить, если дистанция стопа
    #                                          sl_mult·ATR меньше X % от close сигнального бара
    ef_dist_max_pct: Optional[float] = None  # не входить, если close ушёл дальше X % от ema_short
    #                                          в сторону входа (растяжение после резкого хода)
    ef_dist_z: Optional[float] = None        # то же, но порог плавающий: mean + z·std |dist|
    ef_dist_z_window: int = 2190             # окно rolling-статистики дистанции (365д на 4h)
    sl_floor_pct = _pp_property("sl_floor_pct")  # портфельный бот: пер-парное значение через контекст пары
    #                                          X % от цены первого входа, стоп ставится на X %
    #                                          (метка обучения НЕ меняется — исполнительный слой)
    loss_streak_n: int = 0           # серия убытков подряд для срабатывания правила (0 = выкл)
    loss_streak_action: str = "half" # "half" — вход 0.5 ставки; "skip" — пропуск одного входа

    # ── выходные конструкции §4.17-в: тейк→трейлинг-замок + брейк-ивен ──────
    tp_trail_atr = _pp_property("tp_trail_atr")  # портфельный бот: пер-парное значение через контекст пары
                                     # трейлинг стоп = пик − D·ATR (замок 6−D гарантирован);
                                     # тайм-барьер на взведённых не действует. 0 = как было
                                     # ⚠️ §4.21: внутрисвечная механика, money-тест провален
    be12_bars = _pp_property("be12_bars")  # портфельный бот: пер-парное значение через контекст пары
                                     # если пик хода достигал be12_min_peak_atr (до взвода)
    be12_min_peak_atr = _pp_property("be12_min_peak_atr")  # портфельный бот: пер-парное значение через контекст пары
    runner_cap_bars = _pp_property("runner_cap_bars")  # портфельный бот: пер-парное значение через контекст пары

    # ── runner-выходы ПО ЗАКРЫТЫМ СВЕЧАМ (задание 2026-08-20, §4.24) ────────
    # Взвод: закрытый пик ≥ tp_mult·ATR, ИЛИ тайм-барьер пройден в профите со здоровым
    # трендом. Выход всегда ПО ОТКРЫТИЮ следующей свечи — внутрисвечных стопов нет
    # (кроме родного SL 2·ATR, он живёт всегда).
    runner_mode = _pp_property("runner_mode")  # портфельный бот: пер-парное значение через контекст пары
                                     #            (спред + наклоны обеих EMA по закрытым барам;
                                     #            выход при потере здоровья 2 бара подряд —
                                     #            тег th_weak, обратный крест — th_cross)
                                     # "trailc" — трейл по закрытиям: закрытие отступило
                                     #            ≥ runner_trail_atr·ATR от закрытого пика
                                     #            (тег trailc). "" = выключено
    runner_trail_atr = _pp_property("runner_trail_atr")  # портфельный бот: пер-парное значение через контекст пары
    # выход по слому быстрой EMA после доли тейка (`macross.maturn`, 25.09.2026; модуль exit_maturn);
    # {} — выключено (заполняется в bot_start)
    maturn = _ppx_property("maturn")   # копия pf2: пер-парная секция
    # ML-выход (`macross.exit_ml`, ветка MLExit 25.09.2026; модуль exit_ml); {} — выключено (заполняется в bot_start)
    mlx = _ppx_property("mlx")
    xreg = _ppx_property("xreg")
    xcr = _ppx_property("xcr")
    rgf = _ppx_property("rgf")
    rch = _ppx_property("rch")         # скользящий тейк «храповик» (`macross.ratchet`, 27.10.2026): пер-парная секция; {} — выключено

    # Крест ПАРЫ в модулях признаков (`fl_ma_*`): True — геометрия считается по кресту из
    # `macross.short/long` (тот же, что у сделок и меток; так же отбирались «свои» ядра в
    # Feature Lab с MA_CROSS_PRIMARY); False — по PRIMARY 10/50, как на 4h-линии (там это
    # осознанное решение: «геометрия 10/50 как контекст»). Ключ `macross.features_use_pair_cross`.
    features_use_pair_cross: bool = True

    @property
    def _tf_sec(self) -> int:
        """Длительность бара в секундах из `self.timeframe` (2h = 7200).

        В 4h-движке возраст сделки, защита свечи входа, брейк-ивен, потолок runner, тайм-барьер
        и эпизод сигнала были записаны как `timedelta(hours=4 * …)`. На 2h это давало вдвое
        длинные сроки (тайм-барьер 16 суток вместо 8) — журнал §20. Здесь все шесть мест
        считаются через это свойство.
        """
        return timeframe_to_seconds(self.timeframe)

    # ── портфельный бот: контекст пары и пер-парные значения ──────────────────────────────────────────────────
    def _use(self, pair: Optional[str]) -> None:
        """Выставить текущую пару для чтения пер-парных параметров (thread-local: обучение FreqAI в live идёт в своём потоке)."""
        tl = self.__dict__.get("_tl")
        if tl is None:
            tl = self.__dict__["_tl"] = threading.local()
        tl.pair = pair or ""

    def _cur_pair(self) -> str:
        tl = self.__dict__.get("_tl")
        return getattr(tl, "pair", "") if tl is not None else ""

    def _pp_section(self, pair: str) -> dict:
        return ((self.config or {}).get("macross_pairs", {}) or {}).get(pair, {}) or {}

    def _pp_overrides(self, pair: str) -> dict:
        """Пер-парные значения свойств для пары (кэш): ключи `macross_pairs[пара]`, которых НЕТ в общей секции `macross`."""
        cache = self.__dict__.setdefault("_pp_cache", {})
        if pair in cache:
            return cache[pair]
        cfg = (self.config or {}).get("macross", {}) or {}
        pp = self._pp_section(pair)
        out: dict = {}
        for k, conv in _PP_KEYS.items():
            if k in pp and k not in cfg:
                out[k] = conv(pp[k])
        if "intra" in pp and "intra" not in cfg:
            ip = pp.get("intra") or {}
            out["intra_enabled"] = bool(ip.get("enabled", False))
            out["intra_pullback_atr"] = float(ip.get("pullback_atr", _PP_DEFAULTS["intra_pullback_atr"]))
            out["intra_target_atr"] = float(ip.get("target_atr", _PP_DEFAULTS["intra_target_atr"]))
            out["intra_trigger"] = str(ip.get("trigger", _PP_DEFAULTS["intra_trigger"]))
        cache[pair] = out
        return out

    def _pp_value(self, name: str):
        g = self.__dict__.get("_g_" + name, _PP_DEFAULTS[name])
        pair = self._cur_pair()
        if not pair:
            return g
        ov = self._pp_overrides(pair)
        return ov[name] if name in ov else g

    def _mcfg(self) -> dict:
        """Эффективная секция `macross` текущей пары: общая секция + пер-парные ключи, которых в ней нет (кэш по паре)."""
        pair = self._cur_pair()
        cfg = (self.config or {}).get("macross", {}) or {}
        if not pair:
            return cfg
        cache = self.__dict__.setdefault("_mcfg_cache", {})
        if pair not in cache:
            pp = self._pp_section(pair)
            cache[pair] = {**cfg, **{k: v for k, v in pp.items() if k not in cfg and k != "heads"}} if pp else cfg
        return cache[pair]

    def _eff_config(self) -> dict:
        """Конфиг с эффективной секцией `macross` текущей пары — для `vol_state` (сайзинг, фильтры); без пер-парных ключей — исходный объект."""
        pair = self._cur_pair()
        if not pair or not self._pp_section(pair):
            return self.config
        cache = self.__dict__.setdefault("_eff_cache", {})
        if pair not in cache:
            cache[pair] = {**(self.config or {}), "macross": self._mcfg()}
        return cache[pair]

    def _heads(self) -> list[str]:
        """Головы модели текущей пары: `freqai.macross_heads` (общий список выигрывает), иначе `macross_pairs[пара].heads`."""
        glob = list((self.config or {}).get("freqai", {}).get("macross_heads", []) or [])
        if glob:
            return glob
        return list(self._pp_section(self._cur_pair()).get("heads", []) or [])

    def bot_start(self, **kwargs) -> None:
        """Параметры каркаса и фильтра из секции `macross` конфига."""
        cfg = (self.config or {}).get("macross", {})
        # копия _lev (15.10.2026, решение пользователя: портфели при плече 5 / 10): плечо из `macross.leverage`, без ключа — 3.0 (бит-в-бит с исходным движком)
        self.leverage_value = float(cfg.get("leverage", self.leverage_value))
        self.sl_mult = float(cfg.get("sl_mult", self.sl_mult))
        self.tp_mult = float(cfg.get("tp_mult", self.tp_mult))
        self.max_bars = int(cfg.get("max_bars", self.max_bars))
        self.label_bars = int(cfg.get("label_bars", self.label_bars))   # 0 = метка на горизонте сделки
        self.pred_quantile = float(cfg.get("pred_quantile", self.pred_quantile))
        self.pred_window = int(cfg.get("pred_window", self.pred_window))
        # E2 фабрики v2 (07.09.2026): масштаб окон признаков в барах под ТФ — на 2h тот же срок,
        # что на 4h, = ×2 (`macross.feature_bars_scale: 2`); дефолт 1 = окна как на 4h, бит-в-бит прежнее
        self.feature_bars_scale = int(cfg.get("feature_bars_scale", 1))
        for mod in (fl_ma_geometry, fl_ma_geometry_ext, fl_ma_cross_context):
            mod.set_scale(self.feature_bars_scale)
        self.features_use_pair_cross = bool(cfg.get("features_use_pair_cross", self.features_use_pair_cross))
        self.pred_min_events = int(cfg.get("pred_min_events", self.pred_min_events))
        self.entry_signal_bars = int(cfg.get("entry_signal_bars", self.entry_signal_bars))
        # §27.12 (14.09.2026, дефект стенда): FreqAI заполняет предсказания прогрева до начала
        # `--timerange` НУЛЯМИ (`fill_predictions`), и без маски они входят в окно порога — 1 января
        # окно полно нулями, квантиль = 0, slveto молчит первые (1−q)·window крестов. Флаг
        # `thr_mask_do_predict` берёт в окно только события с do_predict == 1. Дефолт False —
        # прежнее поведение бит-в-бит (для регрессии); в новых конфигах ставить True.
        self.thr_mask_do_predict = bool(cfg.get("thr_mask_do_predict", False))
        # `trade_from` (ISO-дата) — запрет входов раньше даты: прогон стартует с прогревом
        # предсказаний/порога (WARMUP оркестратора), а сделки остаются строго годовыми.
        # Источник: ключ конфига, иначе переменная окружения MACROSS_TRADE_FROM (её ставит
        # оркестратор на каждый год). Пусто — без ограничения (бит-в-бит).
        tf = cfg.get("trade_from") or os.environ.get("MACROSS_TRADE_FROM") or ""
        self.trade_from = pd.Timestamp(str(tf), tz="UTC") if tf else None
        if self.trade_from is not None or self.thr_mask_do_predict:
            logger.info(f"MACross стенд: thr_mask_do_predict={self.thr_mask_do_predict}, "
                        f"trade_from={self.trade_from}")
        self.no_exit_first_bar = bool(cfg.get("no_exit_first_bar", self.no_exit_first_bar))
        intra = cfg.get("intra", {}) or {}
        self.intra_enabled = bool(intra.get("enabled", False))
        self.intra_pullback_atr = float(intra.get("pullback_atr", self.intra_pullback_atr))
        self.intra_target_atr = float(intra.get("target_atr", self.intra_target_atr))
        self.intra_trigger = str(intra.get("trigger", self.intra_trigger))
        ef = cfg.get("entry_filter", {}) or {}
        self.ef_atr_min_pct = None if ef.get("atr_min_pct") is None else float(ef["atr_min_pct"])
        self.ef_stop_min_pct = None if ef.get("stop_min_pct") is None else float(ef["stop_min_pct"])
        self.ef_dist_max_pct = None if ef.get("dist_max_pct") is None else float(ef["dist_max_pct"])
        self.ef_dist_z = None if ef.get("dist_z") is None else float(ef["dist_z"])
        self.ef_dist_z_window = int(ef.get("dist_z_window", self.ef_dist_z_window))
        self.sl_floor_pct = None if cfg.get("sl_floor_pct") is None else float(cfg["sl_floor_pct"])
        self.loss_streak_n = int(cfg.get("loss_streak_n", self.loss_streak_n))
        self.loss_streak_action = str(cfg.get("loss_streak_action", self.loss_streak_action))
        self.tp_trail_atr = float(cfg.get("tp_trail_atr", self.tp_trail_atr))
        self.be12_bars = int(cfg.get("be12_bars", self.be12_bars))
        self.be12_min_peak_atr = float(cfg.get("be12_min_peak_atr", self.be12_min_peak_atr))
        self.runner_cap_bars = int(cfg.get("runner_cap_bars", self.runner_cap_bars))
        self.runner_mode = str(cfg.get("runner_mode", self.runner_mode))
        self.runner_trail_atr = float(cfg.get("runner_trail_atr", self.runner_trail_atr))
        # выход по слому быстрой EMA после доли тейка (`macross.maturn`, задание 25.09.2026);
        # без секции — {} и поведение бит-в-бит прежнее
        self.maturn = exit_maturn.cfg_maturn(self.config)
        if self.maturn:
            logger.info(f"MACross maturn: {self.maturn}")
        # ML-выход (`macross.exit_ml`, бриф MLExit): без секции — {} и поведение бит-в-бит прежнее
        self.mlx = exit_ml.cfg_exit_ml(self.config)
        if self.mlx:
            logger.info(f"MACross exit_ml: {self.mlx}")
        # тейк по режиму недельного тренда (`macross.exit_regime`, MLExit v3 §11.3): без секции — {} (бит-в-бит)
        self.xreg = exit_regime.cfg_exit_regime(self.config)
        if self.xreg:
            logger.info(f"MACross exit_regime: {self.xreg}")
        # выход / переворот по пересечению EMA (`macross.exit_cross`, MLExit v4 §12.2): без секции — {} (бит-в-бит)
        self.xcr = exit_cross.cfg_exit_cross(self.config)
        if self.xcr:
            logger.info(f"MACross exit_cross: {self.xcr}")
        # скользящий тейк «храповик» (`macross.ratchet`, гипотеза пользователя 27.10.2026): без секции — {} (бит-в-бит)
        self.rch = exit_ratchet.cfg_ratchet(self.config)
        if self.rch:
            logger.info(f"MACross ratchet: {self.rch}")
        # фильтр тренд / флэт «Дончиан + Боллинджер» (`macross.regime_dcbb`, бриф ZEC_Regime §2): без секции — [] (бит-в-бит)
        self.rgf = regime_dcbb.cfg_regime_dcbb(self.config)
        if self.rgf:
            logger.info(f"MACross regime_dcbb: {self.rgf}")
        # состояние skip-правила: pair → время пропущенного входа (in-memory, рестарт сбрасывает)
        self._streak_skipped_at: dict[str, Optional[datetime]] = {}

    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: Optional[str],
                 side: str, **kwargs) -> float:
        """Фиксированное плечо линии; портфельный бот — пер-парное `macross_pairs[пара].leverage`, если задано.

        Пер-парное плечо (21.10.2026, решение пользователя: ноги OP в bot47–49 с разным плечом в одном боте) читается
        напрямую из `macross_pairs[пара]`, мимо правила «ключ общей секции выигрывает»: общее `macross.leverage` есть
        у всех портфельных ботов. Без пер-парного ключа — общее значение, поведение бит-в-бит прежнее.
        Стоп и докупка берут плечо самой сделки (`trade.leverage`), ставка — маржа, от плеча не зависит.
        """
        self._use(pair)
        pp = ((self.config or {}).get("macross_pairs", {}) or {}).get(pair, {}) or {}
        return min(float(pp.get("leverage", self.leverage_value)), max_leverage)

    def _ma_params(self, pair: Optional[str] = None) -> tuple[int, int, str]:
        """Параметры средних. Приоритет: секция `macross` конфига → `macross_pairs[пара]` → `PRIMARY`.

        `macross` — батчи (конфиг всегда задаёт short/long → поведение прежнее).
        `macross_pairs` — ВЬЮЕР FreqUI (2026-09-01): его конфиг один на все пары, кресты у пар
        разные; без пер-парной карты график рисовал PRIMARY 10/50 при сделках по 5/20 (OP/XLM)."""
        cfg = (self.config or {}).get("macross", {})
        if pair is None:
            pair = self._cur_pair()           # портфельный бот: пара контекста колбэка
        per_pair = ((self.config or {}).get("macross_pairs", {}) or {}).get(pair or "", {})
        s, l, k = primary_params()
        return (int(cfg.get("short", per_pair.get("short", s))),
                int(cfg.get("long", per_pair.get("long", l))),
                str(cfg.get("kind", per_pair.get("kind", k))))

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
        self._use(metadata.get("pair"))
        blocks = (self.config or {}).get("freqai", {}).get(
            "macross_feature_blocks", ["geometry", "context"])
        logger.info(f"MACross blocks из конфига: {blocks}")
        # крест для геометрии признаков: пары (дефолт 2h-линии) либо PRIMARY 10/50 (как на 4h)
        cross = self._ma_params() if self.features_use_pair_cross else None
        logger.info(f"MACross крест признаков: {cross if cross else 'PRIMARY 10/50'}")
        parts = []
        if "geometry" in blocks:
            parts.append(("ma_geometry", fl_ma_geometry.build(dataframe, cross)))
        if "ext" in blocks:
            parts.append(("ma_geometry_ext", fl_ma_geometry_ext.build(dataframe, cross)))
        if "context" in blocks:
            parts.append(("ma_cross_context", fl_ma_cross_context.build(dataframe, cross)))
        if "trade" in blocks:
            # MLExit (25.09.2026): состояние сделки последнего креста — крест ТОРГОВЛИ (не PRIMARY), барьеры каркаса;
            # один файл с лабораторией (`fl_ma_trade_state`, группа Feature Lab `ma_trade_state`)
            parts.append(("ma_trade_state", fl_ma_trade_state.build(dataframe, self._ma_params(), self.sl_mult,
                                                                    self.tp_mult, self.max_bars)))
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

        # флаг `macross.regime.feature` (бриф XLM VolState §4 L2.5-б): выход детектора
        # провального состояния как `%-`признак основной модели; там, где детектора нет
        # (годы до walk-forward), заполняется `feature_fill` — NaN-строки FreqAI выбрасывает
        rg = vol_state.cfg_regime(self.config)
        if rg and (bool(rg.get("feature", False)) or str(rg.get("weight_mode", "") or "")):
            prob = vol_state.load_regime(dataframe, self.config)
            if bool(rg.get("feature", False)):
                fill = float(rg.get("feature_fill", 0.5))
                dataframe[f"%-{vol_state.REGIME_COL}"] = prob.fillna(fill).to_numpy()
                logger.info(f"REGIME признак %-{vol_state.REGIME_COL}: заполнено {fill} на "
                            f"{int(prob.isna().sum())} барах")
                # ⚠️ в окнах без детектора признак константен → пайплайн FreqAI (VarianceThreshold)
                # его выбрасывает; модель трактует этот признак головы как необязательный
            if str(rg.get("weight_mode", "") or ""):
                # вес обучения по состоянию — служебная `%-`колонка (в этой версии FreqAI
                # data_dictionary не содержит train_dates; в голову колонка не входит —
                # состав головы задаётся `macross_head_cols` явно)
                w = vol_state.regime_weight(prob, rg)
                dataframe[vol_state.WEIGHT_COL] = w
                logger.info(f"REGIME вес ({rg.get('weight_mode')}): средний множитель {float(w.mean()):.3f}, "
                            f"баров с весом < 1: {int((w < 1).sum())}")

        # флаг `macross.vol_state.feature` (бриф XLM Feature Cycle 2 §2): ранг волатильности
        # `vol_rank` (определение vol_state.vol_rank — 1:1 с гейтом) как `%-`признак основной
        # модели. NaN в начале загруженной истории (окно ранга не набрано) → `feature_fill`,
        # иначе FreqAI выбросит эти строки обучения; без флага датафрейм не меняется (бит-в-бит)
        vs = vol_state.cfg_vol_state(self.config)
        if vs and bool(vs.get("feature", False)):
            fill = float(vs.get("feature_fill", 0.5))
            vr = vol_state.vol_rank(dataframe)
            dataframe[f"%-{vol_state.VOL_COL}"] = vr.fillna(fill).to_numpy()
            logger.info(f"VOLSTATE признак %-{vol_state.VOL_COL}: заполнено {fill} на "
                        f"{int(vr.isna().sum())} барах из {len(vr)}")

        # §27.22: вес обучения ∝ NATR бара — служебная `%-`колонка (в головы не входит: состав
        # голов задаётся `macross_head_cols` явно); модель нормирует её на среднее окна обучения
        # и умножает веса строк. Без флага `freqai.macross_natr_weight` колонки нет (бит-в-бит).
        if bool((self.config or {}).get("freqai", {}).get("macross_natr_weight", False)):
            natr = (ma_atr(dataframe) / dataframe["close"]).clip(lower=0.0)
            natr = natr.fillna(float(natr.median()))
            dataframe[vol_state.NATR_W_COL] = natr.to_numpy(float)
            logger.info(f"NATR вес {vol_state.NATR_W_COL}: медиана {float(natr.median()) * 100:.2f} %, "
                        f"p10/p90 {float(natr.quantile(0.1)) * 100:.2f}/{float(natr.quantile(0.9)) * 100:.2f} %")

        # MLExit: маркеры баров живой сделки сегмента — вес обучения голов выхода в режиме `in_trade` / `in_trade_notp`
        # (ключ `freqai.macross_head_weight_mode`); без режимов колонок нет (бит-в-бит)
        # MLExit v3 (бриф §11.2, фаза 9, 26.09.2026): режимы `in_trade_notp_pt` — те же бары без тейка, вес бара = 1 / число
        # баров популяции этой гипотетической сделки («одна сделка = один голос», колонка `%-ma_in_trade_notp_ptw`), и `h1` —
        # только бары решения H1 (без тейка жива, лучший ход ≥ `freqai.macross_exit_h1_act` (0.9) тейка; = маска
        # `ma_cross_in_trade_h1` лаборатории), колонка `%-ma_h1_mark`. Без этих режимов колонок нет (бит-в-бит).
        fq_cfg = (self.config or {}).get("freqai", {}) or {}
        wmodes = set((fq_cfg.get("macross_head_weight_mode", {}) or {}).values())
        if wmodes & {"in_trade", "in_trade_notp", "in_trade_notp_pt", "h1"}:
            st = fl_ma_trade_state.segment_state(dataframe, self._ma_params(), self.sl_mult, self.tp_mult,
                                                 self.max_bars)
            if "in_trade" in wmodes:
                dataframe["%-ma_in_trade_mark"] = st["alive_tp"].astype(float)
            if wmodes & {"in_trade_notp", "in_trade_notp_pt"}:
                dataframe["%-ma_in_trade_notp_mark"] = st["alive_notp"].astype(float)
            if "in_trade_notp_pt" in wmodes:
                alive = np.asarray(st["alive_notp"], dtype=bool)
                seg = np.asarray(st["c"], dtype=np.int64)
                cnt = np.bincount(seg[alive], minlength=len(dataframe)) if alive.any() else np.zeros(len(dataframe))
                ptw = np.zeros(len(dataframe), dtype=float)
                ptw[alive] = 1.0 / cnt[seg[alive]]
                dataframe["%-ma_in_trade_notp_ptw"] = ptw
                logger.info(f"MLExit вес pt: сделок {int((cnt > 0).sum())}, баров {int(alive.sum())}, "
                            f"баров на сделку медиана {float(np.median(cnt[cnt > 0])) if (cnt > 0).any() else 0:.0f}")
            if "h1" in wmodes:
                act = float(fq_cfg.get("macross_exit_h1_act", 0.9))
                mfe = np.nan_to_num(np.asarray(st["mfe"], dtype=float), nan=-1.0)
                dataframe["%-ma_h1_mark"] = (np.asarray(st["alive_notp"], dtype=bool)
                                             & (mfe >= act * self.tp_mult)).astype(float)
                logger.info(f"MLExit вес h1: баров {int(dataframe['%-ma_h1_mark'].sum())} (act {act})")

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
        self._use(metadata.get("pair"))
        lab = self._outcome_r(dataframe, self._label_horizon())
        heads = self._heads()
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

    def _outcome_r(self, dataframe: DataFrame, horizon: int) -> np.ndarray:
        """
        Исход тройного барьера в R на горизонте `horizon` (тело вынесено из `set_freqai_targets` 18.09.2026
        без изменений — бит-в-бит): +rr тейк раньше стопа / −1 стоп / клип исхода по времени, минус издержки.
        Используется базовой меткой `&-outcome` и головой `r` (блок D, схема Ишимоку — §29.10).
        """
        short_p, long_p, kind = self._ma_params()
        sl_m, tp_m = self.sl_mult, self.tp_mult
        cost_frac = float(self._mcfg().get("cost_frac", 0.0012))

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
        return lab

    def _head_horizon(self, head: str) -> int:
        """
        Горизонт метки ОТДЕЛЬНОЙ головы: `macross.head_bars[<голова>]`, иначе общий `_label_horizon()`.

        Введено 18.09.2026 (блок D, схема Ишимоку — §29.10): MAE-голова на коротком горизонте (6–12 баров,
        стоп чаще всего выбивает в первые часы), голова тройного барьера — на длинном (24). Без ключа
        `head_bars` все головы считаются на общем горизонте — поведение прежнее, бит-в-бит.
        """
        hb = self._mcfg().get("head_bars") or {}
        h = int(hb.get(head, 0) or 0)
        return h if h > 0 else self._label_horizon()

    def _label_horizon(self) -> int:
        """Горизонт МЕТКИ в свечах: `macross.label_bars` (если задан) иначе тайм-барьер сделки `max_bars`.

        Введено 09.09.2026 (трек ZEC, шаг 2). Дефолт `label_bars = 0` → значение прежнее, бит-в-бит.
        Влияет ТОЛЬКО на метки (`set_freqai_targets`, `_build_heads`, `_build_label`); выход сделки,
        раннер и тайм-барьер по-прежнему считаются от `max_bars`.
        """
        return int(self.label_bars) if int(self.label_bars) > 0 else int(self.max_bars)

    def _build_heads(self, df: DataFrame, horizon: Optional[int] = None) -> dict[str, np.ndarray]:
        """
        Раздельные исходы сетапа для многоголовых конструкций P-2 (журнал Ч2 §4.7).

        Все метки определены на ВСЕХ барах, вне креста = 0.0 (запрет #24); баланс — весом.
        Каркас 1:1 с `set_freqai_targets`: вход по `open[t+1]`, барьеры от ATR бара сигнала.

        tp  — 1.0, если тейк достигнут РАНЬШЕ стопа (иначе 0.0)
        sl  — 1.0, если стоп задет раньше тейка
        to  — 1.0, если за горизонт не сработал ни один барьер (выход по времени)
        mfe — ход в свою сторону в ATR (положительный)
        mae — ход против позиции в ATR, со знаком минус (чем ближе к нулю, тем лучше)
        r   — исход тройного барьера в R с издержками (`_outcome_r`), 18.09.2026

        `horizon` — явный горизонт (внутренний вызов). Без него горизонт общий (`_label_horizon`), а головы
        из `macross.head_bars` пересчитываются каждая на своём (блок D, §29.10); без ключа — как раньше.
        """
        sp, lp, k = self._ma_params()
        H, sl_m, tp_m = (int(horizon) if horizon else self._label_horizon()), self.sl_mult, self.tp_mult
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
        if horizon is not None:
            return out                            # внутренний вызов: только головы общего цикла
        out["r"] = self._outcome_r(df, self._head_horizon("r"))
        by_h: dict[int, dict[str, np.ndarray]] = {}
        for name in ("tp", "sl", "to", "mfe", "mae"):
            hh_ = self._head_horizon(name)
            if hh_ != H:                          # своя голова на своём горизонте (`macross.head_bars`)
                if hh_ not in by_h:
                    by_h[hh_] = self._build_heads(df, horizon=hh_)
                out[name] = by_h[hh_][name]
        if by_h:
            logger.info(f"MACross горизонты голов: общий {H}, свои "
                        f"{ {n_: self._head_horizon(n_) for n_ in ('tp', 'sl', 'to', 'mfe', 'mae', 'r')} }")
        # MLExit (25.09.2026): головы выхода — метка на КАЖДОМ баре (`macross.exit_heads`), код меток — единый файл
        # с лабораторией (`fl_ma_trade_state`); NaN хвоста → 0.0 (запрет #24). Без секции голов нет (бит-в-бит).
        xh = exit_ml.cfg_exit_heads(self.config)
        if "hold" in xh:
            h_ = xh["hold"] or {}
            out["hold"] = np.nan_to_num(fl_ma_trade_state.hold_label(
                df, (sp, lp, k), str(h_.get("mode", "barrier")), int(h_.get("horizon", 1)), float(h_.get("k", 2.0))),
                nan=0.0)
        if "cut" in xh:
            c_ = xh["cut"] or {}
            cost_frac = float(self._mcfg().get("cost_frac", 0.0012))
            # MLExit v2 (фаза 7): режимы cut_now / mae_fwd; `horizon` нужен только mae_fwd (дефолт 0 — прежние режимы)
            # MLExit v7 (бриф §15.2): режимы ext (полуокно `order`) / top_ahead (`horizon` = m); NaN краёв → 0.0
            out["cut"] = np.nan_to_num(fl_ma_trade_state.cut_label(
                df, (sp, lp, k), str(c_.get("mode", "cut")), sl_m, tp_m, int(self.max_bars), cost_frac,
                int(c_.get("order", c_.get("horizon", 0)))), nan=0.0)
        for name in exit_ratchet.ML_HEADS:
            if name in xh:
                # головы храповика тейка (27–28.10.2026): `ratchet` (+step раньше −lock за H, формы clip / tb3 / bin), `rmae`
                # (MAE-вето: −forward-MAE), `rmfe` (mfe_net), `rret` (доходность за H), `reff` (эффективность), `rcvar` (хвост);
                # код меток — единый модуль `fl_ma_trade_state` (паритет с Target Lab); NaN краёв → 0.0 (запрет #24)
                out[name] = np.nan_to_num(exit_ratchet.head_label(name, df, (sp, lp, k), xh[name]), nan=0.0)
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
        if kind == "outcome_pct":
            # §27.22 (15.09.2026): та же метка, но в ДОЛЯХ ЦЕНЫ ×100 — R × sl_mult × ATR[t] / open[t+1].
            # Один R стоит в USDT пропорционально NATR креста (ZEC: 4.4 в 2023, 8.6 в 2021), поэтому
            # ранг по R и ранг по деньгам расходятся; здесь модель ранжирует кресты по ожидаемым деньгам.
            a_ = ma_atr(df).to_numpy(float)
            nxt = np.r_[df["open"].to_numpy(float)[1:], np.nan]
            cd_ = cross_dir(df, sp, lp, k).to_numpy(float)
            m = (cd_ != 0.0) & np.isfinite(a_) & (a_ > 0) & np.isfinite(nxt) & (nxt > 0)
            out = np.zeros(len(df), dtype=float)
            out[m] = outcome[m] * self.sl_mult * a_[m] / nxt[m] * 100.0
            return out
        H, sl_m = self._label_horizon(), self.sl_mult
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
        self._use(metadata.get("pair"))
        short_p, long_p, kind = self._ma_params(metadata.get("pair"))
        dataframe["atr"] = ma_atr(dataframe)
        dataframe["cross_dir"] = cross_dir(dataframe, short_p, long_p, kind)
        # линии креста для графика — ДО FreqAI (ошибка #38)
        dataframe["ema_short"] = ma_moving_average(dataframe["close"], short_p, kind)
        dataframe["ema_long"] = ma_moving_average(dataframe["close"], long_p, kind)
        if getattr(self, "xcr", None):              # MLExit v6: EMA N / EMA a, b событий выхода (без событий v6 — no-op)
            dataframe = exit_cross.add_columns(dataframe, self.xcr)
        if getattr(self, "rch", None):              # храповик тейка (27.10.2026): RSI гейта — не признак модели (без префикса %)
            self._rch_guard()
            dataframe = exit_ratchet.add_columns(dataframe, self.rch)
        # состояние рынка (ветка XLM VolState): колонки `vol_rank` / `regime_bad_prob`
        # появляются ТОЛЬКО при включённых флагах; без них датафрейм не меняется
        eff = self._eff_config()                       # портфельный бот: сайзинг / фильтры пары
        dataframe = vol_state.add_vol_rank(dataframe, eff)
        dataframe = vol_state.add_regime(dataframe, eff)
        dataframe = vol_state.add_wtrend(dataframe, eff)
        if getattr(self, "xreg", None):                # MLExit v3: режим недельного тренда для правила тейка
            dataframe = exit_regime.ensure_wtrend(dataframe)
        dataframe = vol_state.add_dtrend(dataframe, eff)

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
        if getattr(self, "rgf", None):
            # ZEC_Regime: флаг флэта `rg_flat` / `rg_flat_recent` — ПОСЛЕ FreqAI (не признак модели); без секции — не вызывается
            # (v2: карман `pocket` — дневной / недельный ресэмпл ТФ стратегии, момент решения = закрытие бара)
            dataframe = regime_dcbb.add_columns(dataframe, self.rgf, self._tf_sec)

        # Перцентильный порог по ПРОШЛЫМ СОБЫТИЯМ.
        # ⚠️ Считать rolling прямо по колонке нельзя: кресты — это ~2.5% баров, и окно в барах
        # никогда не набирает min_periods (проверено: 0 сделок). Квантиль берём по ряду,
        # состоящему ТОЛЬКО из событий, окно измеряется в СОБЫТИЯХ, затем результат
        # раскладывается обратно на все бары через ffill.
        # `.shift(1)` — порог строится по предыдущим событиям, текущее в свой порог не входит.
        heads = self._heads()
        if heads:
            dataframe = self._multi_head_thresholds(dataframe, heads)
            if self.mlx:
                # MLExit: сегмент, предсказания и пороги голов выхода (колонки mx_*); без `exit_ml` — не вызывается
                dataframe = exit_ml.add_columns(dataframe, self.mlx, self._ma_params(), self.sl_mult, self.tp_mult,
                                                self.max_bars, self.thr_mask_do_predict)
            if self.rch and exit_ratchet.uses(self.rch, "ml"):
                # храповик тейка с ML-гейтом (27.10.2026): предсказание головы и скользящий порог по барам решения (rt_ml_*)
                dataframe = exit_ratchet.add_ml_columns(dataframe, self.rch, self._ma_params(), self.sl_mult, self.tp_mult,
                                                        self.max_bars, self.thr_mask_do_predict)
            if self.xcr and self.xcr["mode"] in ("fc_exit", "fc_hold"):
                # MLExit v4: сила сигнала на крестах (относительная уверенность переворота); без `exit_cross` — не вызывается
                dataframe = exit_cross.add_strength(dataframe, self.config,
                                                    [h for h in heads if h not in ("hold", "cut") and h not in exit_ratchet.ML_HEADS],
                                                    self.thr_mask_do_predict, self.pred_window, self.pred_min_events)
            return dataframe

        # §27.22: одноголовый путь — через `_event_quantile`, чтобы `thr_mask_do_predict` (§27.12,
        # нули прогрева в окне порога) действовал и здесь; при флаге False формула прежняя бит-в-бит
        dataframe["pred_thr"] = self._event_quantile(dataframe, "&-outcome", self.pred_quantile)
        return dataframe

    def _event_quantile(self, dataframe: DataFrame, col: str, q: float) -> pd.Series:
        """Скользящий перцентиль колонки ПО СОБЫТИЯМ (окно в событиях), разложенный на бары."""
        is_ev = dataframe["cross_dir"] != 0
        if self.thr_mask_do_predict and "do_predict" in dataframe.columns:
            # §27.12: нули прогрева FreqAI (do_predict == 0) в окно порога не берём
            is_ev &= dataframe["do_predict"].astype(bool)
        ev = dataframe.loc[is_ev, col]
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
        gate = "and_up" — вход, если голова 1 ВЫШЕ своего перцентиля И голова 2 ВЫШЕ своего (18.09.2026,
                          схема Ишимоку §29.10: обе головы «чем больше, тем лучше» — `tp`/`r` + `mae`
                          (= −MAE). ⚠️ `and2` для `mae` во втором слоте инвертирован — ошибка #48).
                          Пороги: `pred_quantile` и `pred_quantile_2` = доли ОТСЕКАЕМЫХ крестов.
        gate = "slveto" — «лайт»-режим одной стоп-головы (пул пар, §5.0f): вход по кресту,
                          если ПЕРВАЯ голова НИЖЕ своего перцентиля `pred_quantile`
                          (чистое вето худших сигналов; q90 режет ~10% объёма, q40 — ~60%).
                          Ожидает `macross_heads: ["sl"]`.
        """
        cfg = self._mcfg()
        gate = str(cfg.get("gate", "and2"))
        cols = [f"&-{h}" for h in heads]
        if gate == "none":
            # контроль паритета (журнал §20 / задание ML-retest): модель обучается и
            # предсказывает, порог не строится, вход — по голому кресту
            return dataframe
        if gate == "slveto":
            dataframe["pred_thr"] = self._event_quantile(dataframe, cols[0],
                                                         self.pred_quantile)
            # L3 (ветка XLM VolState, бриф §4): порог вето зависит от состояния рынка —
            # `vol_state.veto_q_low` для состояния «низкое» и `veto_q_high` для «высокое»;
            # состояние: `veto_state` = "vol_rank" (низкое = vol_rank < veto_split, 0.5) либо
            # "regime" (низкое = regime_bad_prob > veto_p, т.е. «провальное»). Без ключей —
            # прежний единый порог `pred_quantile` (бит-в-бит).
            vs = vol_state.cfg_vol_state(self.config)
            if vs and vs.get("veto_q_low") is not None and vs.get("veto_q_high") is not None:
                thr_low = self._event_quantile(dataframe, cols[0], float(vs["veto_q_low"]))
                thr_high = self._event_quantile(dataframe, cols[0], float(vs["veto_q_high"]))
                mode = str(vs.get("veto_state", "vol_rank"))
                if mode == "regime":
                    state_low = dataframe[vol_state.REGIME_COL] > float(vs.get("veto_p", 0.6))
                else:
                    state_low = dataframe[vol_state.VOL_COL] < float(vs.get("veto_split", 0.5))
                state_low = state_low.fillna(False)
                dataframe["pred_thr"] = np.where(state_low, thr_low, thr_high)
                logger.info(f"VOLSTATE L3 вето: {mode}, q_low {vs['veto_q_low']} / q_high "
                            f"{vs['veto_q_high']}, баров в «низком» состоянии "
                            f"{int(state_low.sum())}/{len(state_low)}")
        elif gate == "score":
            lam = float(cfg.get("score_lam", 1.0))
            dataframe["pred_score"] = dataframe[cols[0]] - lam * dataframe[cols[1]]
            dataframe["pred_thr"] = self._event_quantile(dataframe, "pred_score",
                                                         self.pred_quantile)
        elif gate == "argmax":
            dataframe["pred_thr"] = self._event_quantile(dataframe, cols[0], self.pred_quantile)
            dataframe["pred_best"] = dataframe[cols].to_numpy().argmax(axis=1)
        else:                                     # and2 / and_up — двумерный гейт (пороги общие, знак — на входе)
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
        self._use(metadata.get("pair"))
        base_ok = (dataframe["atr"].notna() & (dataframe["atr"] > 0)
                   & dataframe["do_predict"].astype(bool))
        if self.trade_from is not None:                    # §27.12: прогрев без сделок до даты
            base_ok &= dataframe["date"] >= self.trade_from
        heads = self._heads()
        if heads:
            cfg = self._mcfg()
            gate = str(cfg.get("gate", "and2"))
            cols = [f"&-{h}" for h in heads]
            if gate == "none":
                ok = base_ok                      # без фильтра модели (контроль паритета)
            elif gate == "slveto":
                # вето: вход, пока предсказанная вероятность стопа ниже перцентиля
                ok = base_ok & (dataframe[cols[0]] < dataframe["pred_thr"])
            elif gate == "score":
                ok = base_ok & (dataframe["pred_score"] > dataframe["pred_thr"])
            elif gate == "argmax":
                # вход по первой голове: она должна быть и выше порога, и максимальной из трёх
                ok = (base_ok & (dataframe[cols[0]] > dataframe["pred_thr"])
                      & (dataframe["pred_best"] == 0))
            elif gate == "and_up":
                # схема Ишимоку: обе головы выше своих порогов (мета > порога И −MAE > порога)
                ok = (base_ok & (dataframe[cols[0]] > dataframe["pred_thr"])
                      & (dataframe[cols[1]] > dataframe["pred_thr_2"]))
            else:
                ok = (base_ok & (dataframe[cols[0]] > dataframe["pred_thr"])
                      & (dataframe[cols[1]] < dataframe["pred_thr_2"]))
        else:
            ok = base_ok & (dataframe["&-outcome"] > dataframe["pred_thr"])
        # Решение гейта принимается НА БАРЕ КРЕСТА. При entry_signal_bars > 1 решение
        # переносится на следующие бары (вторая попытка входа, если первая не исполнилась
        # или позиция была занята). Новый крест — даже не прошедший гейт — перекрывает
        # старый сигнал: нести лонг через свежий обратный крест нельзя.
        ev = dataframe["cross_dir"] != 0
        # гейт по состоянию рынка (флаги `vol_state` / `regime`): без флагов маски = True,
        # и выражение ниже совпадает с прежним `ev & ok` бит-в-бит
        long_ok, short_ok = vol_state.entry_gate(dataframe, self._eff_config())
        state_ok = np.where(dataframe["cross_dir"] > 0, long_ok, short_ok)
        vol_state.log_signals(dataframe, self._eff_config(), ok, ev & ~state_ok, "ml")
        gate_ok = ev & ok & state_ok
        if getattr(self, "rgf", None):
            # ZEC_Regime (бриф §2.3): вето / требование флэта на баре сигнала c (или на c−L … c); exit / size — маска True
            rg_ok = regime_dcbb.entry_ok(dataframe, self.rgf)
            win = (np.asarray(dataframe["date"] >= self.trade_from, dtype=bool) if self.trade_from is not None
                   else np.ones(len(dataframe), dtype=bool))
            passed = np.asarray(gate_ok, dtype=bool) & win
            for r in self.rgf:
                flat = dataframe[regime_dcbb.flat_col(r["i"])].to_numpy(dtype=bool)
                logger.info(f"RG dcbb [{r['i']}] {regime_dcbb.label(r)}: флэт баров {int(flat[win].sum())}/{int(win.sum())}"
                            f" · кресты {int((np.asarray(ev, dtype=bool) & win).sum())} · прошли гейт {int(passed.sum())}"
                            f" · флэт на баре креста {int((passed & flat).sum())}")
            logger.info(f"RG dcbb вход: прошли гейт {int(passed.sum())} · снято фильтром {int((passed & ~rg_ok).sum())}")
            gate_ok = gate_ok & rg_ok
        val = pd.Series(
            np.where(gate_ok, dataframe["cross_dir"], np.where(ev, 0.0, np.nan)),
            index=dataframe.index,
        )
        if self.entry_signal_bars > 1:
            val = val.ffill(limit=self.entry_signal_bars - 1)
        # ATR нужен на баре сигнала для расчёта барьеров (перенесённый бар — тоже сигнальный)
        atr_ok = dataframe["atr"].notna() & (dataframe["atr"] > 0)
        # входные фильтры (ветка Sizing_Intra §7): проверяются на КАЖДОМ сигнальном баре,
        # т.к. цена входа = открытие следующего бара, а условия у перенесённого бара свои
        long_f, short_f = self._entry_filter_masks(dataframe)
        dataframe.loc[atr_ok & long_f & (val > 0), ["enter_long", "enter_tag"]] = (1, "ml_up")
        dataframe.loc[atr_ok & short_f & (val < 0), ["enter_short", "enter_tag"]] = (1, "ml_dn")
        if self.xcr:
            # MLExit v4: сигналы переворота flip_next / placebo flip (вне переворота их вход запрещает confirm_trade_entry)
            dataframe = exit_cross.add_entry_signals(dataframe, self.xcr)
            if self.xcr.get("resume"):
                # MLExit v5 (бриф §13.1): сигналы возобновления `xc_resume` на крестах без сигнала гейта — все фильтры входа,
                # кроме предсказания (do_predict не требуется); вход по ним разрешает только confirm_trade_entry после выхода по кресту
                r_ok = np.asarray(atr_ok, dtype=bool)
                if self.trade_from is not None:
                    r_ok = r_ok & np.asarray(dataframe["date"] >= self.trade_from, dtype=bool)
                dataframe = exit_cross.add_resume_signals(
                    dataframe, self.xcr,
                    r_ok & np.asarray(long_f, dtype=bool) & np.asarray(long_ok, dtype=bool),
                    r_ok & np.asarray(short_f, dtype=bool) & np.asarray(short_ok, dtype=bool))
        return dataframe

    def _entry_filter_masks(self, dataframe: DataFrame) -> tuple[pd.Series, pd.Series]:
        """Маски входных фильтров (лонг, шорт). Все фильтры None → обе маски True (бит-в-бит).

        atr_min_pct — не входить при ATR ≤ X % от close (стоп слишком близко к цене);
        dist_max_pct — не входить, если close растянут дальше X % от `ema_short` в сторону
        входа (после резкого хода вероятнее возврат к средней → стоп);
        dist_z — тот же фильтр, но порог плавающий: rolling mean + z·std модуля дистанции.
        """
        long_f = pd.Series(True, index=dataframe.index)
        short_f = pd.Series(True, index=dataframe.index)
        if self.ef_atr_min_pct is not None:
            ok = (dataframe["atr"] / dataframe["close"] * 100.0) > self.ef_atr_min_pct
            long_f &= ok
            short_f &= ok
        if self.ef_stop_min_pct is not None:
            # а1: дистанция стопа sl_mult·ATR меньше порога в % цены → не входить
            ok = (self.sl_mult * dataframe["atr"] / dataframe["close"] * 100.0
                  >= self.ef_stop_min_pct)
            long_f &= ok
            short_f &= ok
        if self.ef_dist_max_pct is not None or self.ef_dist_z is not None:
            dist = (dataframe["close"] - dataframe["ema_short"]) / dataframe["ema_short"] * 100.0
            if self.ef_dist_max_pct is not None:
                long_f &= dist <= self.ef_dist_max_pct
                short_f &= dist >= -self.ef_dist_max_pct
            if self.ef_dist_z is not None:
                roll = dist.abs().rolling(self.ef_dist_z_window, min_periods=200)
                thr = roll.mean() + self.ef_dist_z * roll.std()
                long_f &= dist <= thr
                short_f &= dist >= -thr
        return long_f, short_f

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Выходов по сигналу нет — только барьеры."""
        self._use(metadata.get("pair"))
        return dataframe

    def _entry_bar(self, trade: Trade) -> datetime:
        """Начало бара входа (сверка live↔bt 23.10.2026, П1; порт `_entry_bar` движка ZEC 05.10).

        В live `trade.open_date_utc` = открытие бара + секунды исполнения (12:00:30), в бэктесте — ровно открытие
        бара. Сравнения дат баров с сырым `open_date_utc` в live после закрытия бара входа брали ATR бара ВХОДА
        вместо сигнального и выбрасывали бар входа из «закрытых баров сделки» (интра, пик, runner, выходы по барам).
        Округление до начала бара: бэктест со входом на открытии бара — бит-в-бит, live = исследованная конструкция."""
        return timeframe_to_prev_date(self.timeframe, trade.open_date_utc)

    def _signal_fresh(self, pair: str, current_time: datetime) -> bool:
        """Сигнал взят со свечи, закрывшейся перед текущим баром (сверка live↔bt 23.10.2026, П2).

        В live в первые секунды нового бара новая свеча ещё не проанализирована, а запрет «не входить на баре
        выхода» уже снят — бот входил по сигналу двухбарной давности (XMR L 18.10 у bot48 / bot49).
        В бэктесте последняя свеча анализа — всегда сигнальная, проверка его не меняет; вход внутри бара при
        освобождении слота (сигнал прошлой свечи ещё действует) разрешён, как в бэктесте с детализацией.
        Нет данных — решение за прежними правилами."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return True
        sig_bar = timeframe_to_prev_date(self.timeframe, current_time) - timedelta(seconds=self._tf_sec)
        return pd.Timestamp(df["date"].iloc[-1]) >= sig_bar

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

    def _first_bar_protected(self, trade: Trade, current_time: datetime) -> bool:
        """True, пока идёт свеча входа и включён запрет выхода на ней (§4.15 мод-1)."""
        return (self.no_exit_first_bar
                and current_time - self._entry_bar(trade) < timedelta(seconds=self._tf_sec))

    def _peak_atr(self, trade: Trade, a: float) -> float:
        """Пик хода в пользу позиции за время сделки, в ATR (freqtrade ведёт max/min_rate)."""
        peak = trade.min_rate if trade.is_short else trade.max_rate
        if peak is None:
            return 0.0
        d = -1.0 if trade.is_short else 1.0
        return (float(peak) - self._base_rate(trade)) * d / a

    def _base_rate(self, trade: Trade) -> float:
        """Цена ПЕРВОГО входа сделки.

        После `position_adjustment` (intra-контур) `trade.open_rate` становится средней ценой,
        поэтому барьеры основной сделки (стоп/тейк/трейл/runner) считаются от первого входа —
        так вспомогательные входы не смещают конструкцию. При выключенном intra возвращается
        `trade.open_rate` без обращения к ордерам (поведение бит-в-бит прежнее)."""
        if not self.intra_enabled:
            return trade.open_rate
        try:
            orders = trade.select_filled_orders(trade.entry_side)
            if orders:
                return float(orders[0].safe_price)
        except Exception:  # noqa: BLE001 — расчёт барьеров не должен ронять бота
            pass
        return trade.open_rate

    def adjust_trade_position(self, trade: Trade, current_time: datetime,
                              current_rate: float, current_profit: float,
                              min_stake: Optional[float], max_stake: float,
                              current_entry_rate: float, current_exit_rate: float,
                              current_entry_profit: float, current_exit_profit: float,
                              **kwargs):
        """Intra-corridor: доп. вход при откате и частичный выход по цели (ключи `macross.intra`).

        Решения — по ЗАКРЫТЫМ барам (касание уровня последним закрытым баром), исполнение —
        по текущей цене следующего бара; одновременно не более одного вспомогательного объёма;
        повторный вход на баре его закрытия запрещён (порт `no_reentry_same_bar`). Объём
        вспомогательного равен объёму первого входа. Стоп у вспомогательного — общий стоп
        сделки (уровень основного), т.к. позиция в freqtrade одна.

        Режим `intra.trigger: "rate"` (ветка 1h-исполнения, §16 журнала intra): касание уровня
        проверяется по ТЕКУЩЕЙ цене, а не по закрытому 4h-бару — в бэктесте с
        `timeframe_detail: 1h` решения идут по 1h-свечам (чаще и ближе к live, где
        adjust_trade_position и так вызывается каждый цикл). Каркас прежний: уровни от
        первого входа, докупка не раньше первого закрытого 4h-бара после входа,
        запрет перезахода на баре закрытия вспомогательного — рестарт-безопасно."""
        self._use(trade.pair)
        if not self.intra_enabled:
            return None
        pb, tg = self.intra_pullback_atr, self.intra_target_atr
        if getattr(self, "rgf", None) and regime_dcbb.has_use(self.rgf, "intra_pocket"):
            # ZEC_Regime v2 `intra_pocket` (бриф §9.2): у сделки из кармана свои откат / цель или интра выключена
            on, pb, tg = regime_dcbb.intra_for(trade, lambda: self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)[0],
                                               self.rgf, pb, tg, self._tf_sec)
            if not on:
                return None
        rgi = None
        if getattr(self, "rgf", None) and regime_dcbb.has_use(self.rgf, "intra_dflat"):
            # ZEC_Regime v5 `intra_dflat` (бриф §12.3): в режиме «дневной флэт» — свои откат / цель или интра выключена;
            # at_entry — на всю сделку, dynamic — с момента включения режима (новые доливы; цель — у долива, открытого после него)
            rgi = regime_dcbb.intra_dflat(trade, lambda: self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)[0],
                                          self.rgf, current_time, self._tf_sec)
        a = self._entry_atr(trade.pair, trade)
        if a is None:
            return None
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
            tg_aux = tg
            if rgi is not None and not rgi[1]:
                filled = getattr(entries[-1], "order_filled_utc", None)
                if filled is not None and filled >= rgi[0]:
                    tg_aux = rgi[3]       # v5: долив открыт после включения режима — цель режима
            target = aux_rate + d * tg_aux * a
            if self.intra_trigger == "rate":
                hit = (current_rate <= target) if trade.is_short else (current_rate >= target)
            else:
                hit = (float(b1["low"]) <= target) if trade.is_short else (float(b1["high"]) >= target)
            return (-unit, "intra_target") if hit else None
        if rgi is not None:
            if rgi[1]:
                return None               # v5: в режиме интра выключена — новых доливов нет
            pb = rgi[2]
        level = self._base_rate(trade) - d * pb * a
        if self.intra_trigger == "rate":
            hit = (current_rate >= level) if trade.is_short else (current_rate <= level)
        else:
            hit = (float(b1["high"]) >= level) if trade.is_short else (float(b1["low"]) <= level)
        if not hit:
            return None
        bar_start = timeframe_to_prev_date(self.timeframe, current_time)
        last = getattr(trade, "date_last_filled_utc", None)
        if last is not None and last >= bar_start:
            return None               # на баре закрытия вспомогательного не перезаходим
        # тег ордера виден в FreqUI и в trades: `intra_add` — доп. вход, `intra_target` — его выход
        return min(unit, max_stake), "intra_add"

    def _tp_of(self, pair: str, trade: Trade, current_time: Optional[datetime] = None) -> float:
        """Тейк сделки в ATR. ZEC_Regime v2 `tp_pocket` (бриф §9.2): сделка, открытая в кармане, — T ATR (признак кармана по бару
        сигнала, фиксируется в `trade.custom_data`); v5 `tp_dflat` (бриф §12.3): в режиме «дневной флэт» на входе или с момента его
        включения по ходу сделки (по закрытым барам на current_time) — T ATR; без правила — `tp_mult` (бит-в-бит прежнее)."""
        if not getattr(self, "rgf", None) or not regime_dcbb.has_any(self.rgf, regime_dcbb.TP_USES):
            return self.tp_mult
        return regime_dcbb.tp_for(trade, lambda: self.dp.get_analyzed_dataframe(pair, self.timeframe)[0], self.rgf,
                                  self.tp_mult, current_time, self._tf_sec)

    def _rch_guard(self) -> None:
        """Храповик тейка (27.10.2026) несовместим с другими хозяевами тейка той же пары: `tp_trail_atr` > 0, `runner_mode`,
        `exit_ml` с H1 «держать» — ошибка конфига (контекст пары выставлен `_use`)."""
        if not self.rch:
            return
        if self.tp_trail_atr > 0 or self.runner_mode or (self.mlx and self.mlx.get("hold")):
            raise ValueError(f"MACrossFreqAI_2h: ratchet вместе с tp_trail_atr / runner_mode / exit_ml.hold у {self._cur_pair()!r}"
                             " — два хозяина тейка")

    def _sl_dist(self, base: float, a: float) -> float:
        """Дистанция стопа от цены первого входа: sl_mult·ATR, но не уже пола `sl_floor_pct`
        (а2 §7.4: слишком близкий стоп сносится шумом — расширяем до X % цены).
        Тейк/тайм-барьер не меняются; метка обучения тоже — это исполнительный слой."""
        dist = self.sl_mult * a
        if self.sl_floor_pct is not None:
            dist = max(dist, self.sl_floor_pct / 100.0 * base)
        return dist

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime,
                        current_rate: float, current_profit: float, after_fill: bool,
                        **kwargs) -> Optional[float]:
        """Стоп 1.5×ATR14 от входа. Нет данных → None (не 1: иначе зомби-позиция)."""
        self._use(pair)
        if self._first_bar_protected(trade, current_time):
            return None               # свеча входа: стоп не выставляем (мод-1)
        a = self._entry_atr(pair, trade)
        if a is None:
            return None
        d = -1.0 if trade.is_short else 1.0
        base = self._base_rate(trade)
        stop = base - d * self._sl_dist(base, a)
        peak_atr = self._peak_atr(trade, a)
        if self.tp_trail_atr > 0 and peak_atr >= self._tp_of(pair, trade, current_time):
            # §4.17-в: тейк-уровень достигнут → трейлинг-замок стоп = пик − D·ATR
            peak = float(trade.min_rate if trade.is_short else trade.max_rate)
            trail = peak - d * self.tp_trail_atr * a
            stop = trail if (trail - stop) * d > 0 else stop
        elif (self.be12_bars > 0 and peak_atr >= self.be12_min_peak_atr
              and current_time - self._entry_bar(trade) >= timedelta(seconds=self._tf_sec * self.be12_bars)):
            # §4.17: брейк-ивен с be12_bars-го бара, если пик достигал порога
            stop = base if (base - stop) * d > 0 else stop
        if getattr(self, "xcr", None) and self.xcr.get("soft"):
            # MLExit v6 (бриф §14.1): мягкий выход — подтяжка стопа на подтверждённом событии EMA (только затягивается)
            lvl = exit_cross.soft_stop(self.dp.get_analyzed_dataframe(pair, self.timeframe)[0], self._entry_bar(trade),
                                       current_time, trade.is_short, self._tf_sec, self.xcr, base, a)
            stop = lvl if lvl is not None and (lvl - stop) * d > 0 else stop
        if self.rch:
            # храповик тейка (27.10.2026): стоп-замок lock·ATR от достигнутого тейка — только затягивается
            st = exit_ratchet.state(self.dp.get_analyzed_dataframe(pair, self.timeframe)[0], self._entry_bar(trade), current_time,
                                    trade.is_short, base, a, self._tp_of(pair, trade, current_time), self._tf_sec, self.rch,
                                    current_rate)
            stop = exit_ratchet.stop_lock(st, stop, trade.is_short)
        return stoploss_from_absolute(stop, current_rate, is_short=trade.is_short,
                                      leverage=trade.leverage)

    def _runner_exit(self, pair: str, trade: Trade, current_time: datetime,
                     current_rate: float, a: float) -> Optional[str]:
        """
        Runner-выходы по ЗАКРЫТЫМ свечам (§4.24). Состояний нет — взвод и решения
        каждый раз пересчитываются детерминированно (рестарт-безопасно):
          взвод = закрытый пик ≥ tp_mult·ATR, либо возраст > тайм-барьера (пережил
          гейт бара 24: профит>0 И тренд здоров). Выход — по открытию текущей свечи.
        """
        d = -1.0 if trade.is_short else 1.0
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        hist = df[df["date"] < current_time]
        closed = hist[hist["date"] >= self._entry_bar(trade)]
        if len(closed) < 1 or len(hist) < 3:
            return None
        # длительность бара из timeframe (ТФ-параметризация ветки 2h, 04.09.2026;
        # на 4h значение прежнее 14400 — поведение 4h-линии не меняется)
        age_bars = int((current_time - self._entry_bar(trade)).total_seconds()
                       // timeframe_to_seconds(self.timeframe))
        peak = float(closed["low"].min() if trade.is_short else closed["high"].max())
        armed = (peak - self._base_rate(trade)) * d / a >= self.tp_mult

        b1, b0, bm1 = hist.iloc[-1], hist.iloc[-2], hist.iloc[-3]

        def hlth(cur, prev) -> bool:
            """Здоровье тренда: спред на стороне сделки И оба наклона EMA в её сторону."""
            return ((cur["ema_short"] - cur["ema_long"]) * d > 0
                    and (cur["ema_short"] - prev["ema_short"]) * d > 0
                    and (cur["ema_long"] - prev["ema_long"]) * d > 0)

        if not armed:
            if age_bars < self.max_bars:
                return None           # обычная фаза: работает родной стоп
            if age_bars == self.max_bars:
                # гейт тайм-барьера: держим дальше только в профите и при живом тренде
                if (current_rate - self._base_rate(trade)) * d > 0 and hlth(b1, b0):
                    return None       # TB-взвод — пережил барьер
                return "time_barrier"
            # age_bars > max_bars: пережил гейт бара 24 → взведён
        if age_bars >= self.runner_cap_bars:
            return "runner_cap"
        if self.runner_mode in ("th", "both"):
            if (b1["ema_short"] - b1["ema_long"]) * d <= 0:
                return "th_cross"     # обратный крест — немедленно
            if not hlth(b1, b0) and not hlth(b0, bm1):
                return "th_weak"      # здоровье потеряно 2 закрытых бара подряд
            if self.runner_mode == "th":
                return None
        # "trailc"/"both": закрытие последнего бара отступило ≥ D·ATR от закрытого пика
        if (peak - float(b1["close"])) * d / a >= self.runner_trail_atr:
            return "trailc"
        return None

    def custom_exit(self, pair: str, trade: Trade, current_time: datetime,
                    current_rate: float, current_profit: float, **kwargs) -> Optional[str]:
        """Тейк 3.0×ATR14 и временной барьер."""
        self._use(pair)
        if self._first_bar_protected(trade, current_time):
            return None               # свеча входа: выходов нет (мод-1)
        a = self._entry_atr(pair, trade)
        if self.runner_mode:
            # §4.24: тейк и тайм-барьер полностью заменены runner-логикой по закрытым
            # свечам; родной стоп 2·ATR продолжает работать в custom_stoploss
            return self._runner_exit(pair, trade, current_time, current_rate, a) \
                if a is not None else None
        armed = False
        rch_tb_off = False                            # храповик tb=off: тайм-барьер снят после первой ступени
        if a is not None:
            # §4.17-в: при включённом трейлинге касание тейк-уровня ВЗВОДИТ замок
            # (выход делает custom_stoploss), тейк-ордером не выходим
            tp = self._tp_of(pair, trade, current_time)  # ZEC_Regime v2 `tp_pocket` / v5 `tp_dflat`: тейк T ATR; без правила — tp_mult
            armed = self.tp_trail_atr > 0 and self._peak_atr(trade, a) >= tp
            target = tp * a
            base = self._base_rate(trade)
            reached = (current_rate <= base - target if trade.is_short
                       else current_rate >= base + target)
            if self.rch:
                # храповик тейка (27.10.2026): уровнем тейка распоряжается модуль — касание ступени, гейт по закрытому бару,
                # перенос тейка / заморозка; родной take_profit ниже не срабатывает (reached = False)
                st = exit_ratchet.state(self.dp.get_analyzed_dataframe(pair, self.timeframe)[0], self._entry_bar(trade), current_time,
                                        trade.is_short, base, a, tp, self._tf_sec, self.rch, current_rate)
                if st.exit_tag:
                    return st.exit_tag
                reached = False
                rch_tb_off = exit_ratchet.time_barrier_off(self.rch, st)
            # MLExit (`macross.exit_ml`): H1 «держать за тейком» / H2 «резать» — решения по закрытым барам
            if self.mlx and self.tp_trail_atr <= 0:
                tag = self._mlx_exit(pair, trade, current_time, current_rate, base, a, reached)
                if tag == "__hold__":
                    reached = False           # удержание: тейк не исполняется (стоп и тайм-барьер остаются)
                elif tag:
                    return tag
            # `macross.maturn` в режиме solo снимает родной тейк (выход по прибыли — только слом EMA)
            # `macross.exit_regime` снимает тейк по режиму недельного тренда (MLExit v3 §11.3)
            if reached and self.tp_trail_atr <= 0 and not exit_maturn.tp_disabled(self.maturn) and not (
                    self.xreg and exit_regime.tp_off(self.xreg, self.dp.get_analyzed_dataframe(pair, self.timeframe)[0],
                                                     self._entry_bar(trade), current_time, trade.is_short, self._tf_sec)):
                return "take_profit"
            # MLExit v4 (`macross.exit_cross`): событие пересечения EMA на последнем закрытом баре → выход / переворот
            if self.xcr:
                xdf = self.dp.get_analyzed_dataframe(pair, self.timeframe)[0]
                tag = exit_cross.exit_signal(xdf, self._entry_bar(trade), current_time, trade.is_short, self._tf_sec, self.xcr,
                                             base, a)
                if not tag and self.xcr.get("soft"):
                    # MLExit v6: мягкий уровень уже пройден ценой открытия — выход по ней (не по уровню выше открытия)
                    tag = exit_cross.soft_gap(xdf, self._entry_bar(trade), current_time, trade.is_short, self._tf_sec, self.xcr,
                                              base, a, current_rate)
                if tag:
                    return tag
            # слом быстрой EMA после доли тейка — по закрытым барам, выход по открытию текущей свечи
            if self.maturn:
                df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
                tag = exit_maturn.maturn_signal(df, self._entry_bar(trade), current_time, trade.is_short,
                                                base, a, self.tp_mult, self._tf_sec, self.maturn)
                if tag:
                    return tag
            # ZEC_Regime `exit_flat` (бриф §2.3): флэт k закрытых баров подряд после бара входа → выход по открытию следующего бара
            if getattr(self, "rgf", None) and regime_dcbb.has_use(self.rgf, "exit_flat"):
                tag = regime_dcbb.exit_signal(self.dp.get_analyzed_dataframe(pair, self.timeframe)[0], self._entry_bar(trade),
                                              current_time, self._tf_sec, self.rgf)
                if tag:
                    return tag
            # мод-1: если за «защищённую» свечу цена ушла ЗА уровень стопа, обычный стоп
            # уже не сработает (он выше/ниже текущей цены) — выходим рынком немедленно
            if self.no_exit_first_bar and not armed:
                off = self._sl_dist(base, a)
                stop = base + off if trade.is_short else base - off
                beyond = current_rate >= stop if trade.is_short else current_rate <= stop
                if beyond:
                    return "stop_gap"
        if armed or rch_tb_off:
            # взведённая позиция (тейк-трейл) либо храповик tb=off после первой ступени: тайм-барьера нет, только потолок удержания
            if current_time - self._entry_bar(trade) >= timedelta(seconds=self._tf_sec * self.runner_cap_bars):
                return "runner_cap"
            return None
        if current_time - self._entry_bar(trade) >= timedelta(seconds=self._tf_sec * self.max_bars):
            return "time_barrier"
        return None

    def _mlx_exit(self, pair: str, trade: Trade, current_time: datetime, current_rate: float, base: float,
                  a: float, reached: bool) -> Optional[str]:
        """
        ML-выход (ветка MLExit, модуль exit_ml). Возвращает тег выхода, "__hold__" (удерживать, тейк не исполнять)
        или None (правило молчит — дальше обычная логика).

        H1: цена дошла до hold_act × тейка (или удержание уже включено флагом сделки `mx_hold`) → по последнему
        закрытому бару: `&-hold` ≥ порога — держать (флаг ставится при первом решении «держать»); иначе при
        включённом удержании — «ml_hold_exit», без него — «take_profit» (касание тейка) или «ml_take_act»
        (hold_act < 1). Сегмент сменился (обратный крест) при удержании: flip_exit — выход, иначе держать без ML.
        H2: удержания нет, тейк не достигнут, ход ≥ cut_act × тейка и `&-cut` ≤ порога → «ml_cut».
        """
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if self.mlx["hold"]:
            engaged = bool(trade.get_custom_data(exit_ml.HOLD_KEY, default=False))
            lvl = self.mlx["hold_act"] * self.tp_mult * a
            reach_act = (current_rate <= base - lvl) if trade.is_short else (current_rate >= base + lvl)
            if engaged or reach_act:
                ok, same_seg = exit_ml.hold_ok(df, self._entry_bar(trade), current_time, trade.is_short,
                                               self._tf_sec, self.mlx)
                if engaged and not same_seg and not self.mlx["flip_exit"]:
                    return "__hold__"
                if ok:
                    if not engaged:
                        trade.set_custom_data(exit_ml.HOLD_KEY, True)
                    return "__hold__"
                if engaged:
                    return "ml_hold_exit"
                return "take_profit" if reached else "ml_take_act"
        # v7 `cut_notp` («только модель», тейк снят): срез действует и за уровнем тейка
        if self.mlx["cut"] and (not reached or self.mlx.get("cut_notp")):
            return exit_ml.cut_signal(df, self._entry_bar(trade), current_time, trade.is_short, base, a,
                                      self.tp_mult, self._tf_sec, self.mlx)
        return None

    # ─────────────────────────────────────────────────────────────────────
    # Правило серий убытков (§4.15 мод-2): состояние — по РЕАЛЬНЫМ закрытым сделкам
    # ─────────────────────────────────────────────────────────────────────
    def _recent_loss_streak(self, pair: str) -> int:
        """Число подряд идущих убыточных закрытых сделок пары (сброс при первом плюсе)."""
        closed = Trade.get_trades_proxy(pair=pair, is_open=False)
        closed = sorted(closed, key=lambda t: t.close_date_utc or t.open_date_utc)
        streak = 0
        for tr in reversed(closed):
            profit = tr.close_profit_abs
            if profit is None or profit > 0:
                break
            streak += 1
        return streak

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float,
                            time_in_force: str, current_time: datetime,
                            entry_tag: Optional[str], side: str, **kwargs) -> bool:
        """
        Два независимых правила (оба применяются здесь, т.к. метод в классе один):

        1. Запрет входа на баре выхода предыдущей сделки — порт фикса §5.0i из
           `MACrossBaseline_4h` (2026-08-19): в бэктесте выход и перезаход в пределах
           одного бара идут по ценам этого бара, в реале маловероятно. Ключ
           `macross.no_reentry_same_bar`, по умолчанию ВКЛ. ⚠️ mp1/mp2 шли без запрета.
           🔴 Урок 2026-08-19: первая попытка порта добавила ВТОРОЙ confirm_trade_entry
           в класс — Python молча взял поздний (этот), фикс не действовал (mp3 совпал
           с mp2 в 6 общих точках до цифры). Симптом: «фикс без эффекта» = grep -c def.

        2. action="skip": после серии из ≥N убытков пропускаем ОДИН сигнальный эпизод,
           следующий берём (пропущенные сделки не дают исхода — «ждать выигрыша» на одних
           пропусках нельзя, иначе правило запирается навсегда). Серия считается по
           реальным закрытым сделкам, первый плюс сбрасывает её естественным образом.

        MLExit v4 (`macross.exit_cross`): при открытой сделке пары (режимы переворота со стекингом) вход разрешён только как
        переворот этой сделки на этом шаге; входы `xc_flipn` / `xc_flip_p` — только в контексте переворота. Без секции — не вызывается.
        """
        self._use(pair)
        if not self._signal_fresh(pair, current_time):
            return False
        if getattr(self, "xcr", None):
            v = exit_cross.confirm_entry(self.dp.get_analyzed_dataframe(pair, self.timeframe)[0],
                                         Trade.get_trades_proxy(pair=pair, is_open=True),
                                         Trade.get_trades_proxy(pair=pair, is_open=False), current_time, side, entry_tag,
                                         self._tf_sec, self.xcr)
            if v is not None:
                return v
        if bool((self.config or {}).get("macross", {}).get("no_reentry_same_bar", True)):
            bar_start = timeframe_to_prev_date(self.timeframe, current_time)
            closed = Trade.get_trades_proxy(pair=pair, is_open=False)
            last_close = max((t.close_date_utc for t in closed if t.close_date_utc),
                             default=None)
            if last_close is not None and last_close >= bar_start:
                return False
        if self.loss_streak_n <= 0 or self.loss_streak_action != "skip":
            return True
        if self._recent_loss_streak(pair) < self.loss_streak_n:
            self._streak_skipped_at[pair] = None
            return True
        skipped_at = self._streak_skipped_at.get(pair)
        episode = timedelta(seconds=self._tf_sec * max(self.entry_signal_bars, 1))
        if skipped_at is not None and current_time - skipped_at < episode:
            return False              # тот же сигнальный эпизод — не «вторая попытка»
        if skipped_at is None:
            self._streak_skipped_at[pair] = current_time
            return False              # пропускаем этот эпизод
        self._streak_skipped_at[pair] = None
        return True                   # эпизод после пропуска — берём

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: Optional[float],
                            max_stake: float, leverage: float, entry_tag: Optional[str],
                            side: str, **kwargs) -> float:
        """action="half": после серии из ≥N убытков входим половиной ставки до первого плюса."""
        self._use(pair)
        stake = proposed_stake
        if (self.loss_streak_n > 0 and self.loss_streak_action == "half"
                and self._recent_loss_streak(pair) >= self.loss_streak_n):
            stake = max(stake * 0.5, min_stake or 0.0)
        # сайзинг от состояния (`macross.sizing`, ветка Sizing_Intra 2026-08-31):
        # множители по терцилю vol_rank / недельному режиму; без секции — без изменений
        if vol_state.cfg_sizing(self._eff_config()):
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            stake = stake * vol_state.stake_multiplier(df, self._eff_config(), current_time)
            stake = float(min(max(stake, min_stake or 0.0), max_stake))
        # ZEC_Regime `size_flat` (бриф §2.3): стейк × m при флэте на баре сигнала — поверх «нед. тренда», вне его клипа;
        # v2 (бриф §9.2): `size_pocket` — × m в кармане, `size_move` — × m при ходе ≥ θ ATR за 5 дней (обратный контроль)
        if getattr(self, "rgf", None) and regime_dcbb.has_any(self.rgf, regime_dcbb.SIZE_USES):
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            stake = stake * regime_dcbb.stake_mult(df, self.rgf, current_time, self._tf_sec)
            stake = float(min(max(stake, min_stake or 0.0), max_stake))
        return stake
