"""
Grid-Range m2 (бриф `agent/factory/briefs/Grid_Range_ML_2026-10.md` §9.1): 15 узлов сводки пользователя — классы поверх `GridRangePredFile`
с параметрами узла по умолчанию (`NODE`; у вьюера FreqUI секции `grid` нет, в бэктесте секция `grid` конфига — те же значения).
Файл сгенерирован `analytics/runs/grid_range/gl_m2_nodes.py ft` на ВПС3 (ключи файлов событий порога — `grid_stand.pf_key`); вручную не править.
"""
from __future__ import annotations

import os
import sys

if os.path.dirname(os.path.abspath(__file__)) not in sys.path:
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.modules.pop("GridRangePredFile", None)   # вьюер FreqUI: свежий код движка при каждой загрузке узла (без рестарта вьюера)

from GridRangePredFile import GridRangePredFile, plot_with  # noqa: E402


class GridM2_01(GridRangePredFile):
    """№ 1 · К1 + ATR % выше 40 % недавних сигналов портфеля [k1 · veto:ref_mae:0.4]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "pin", "confirm_win": 2, "vol_min": 0.65, "vp_n": 50, "unit": "pct", "step": 0.75, "max_adds": 3, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "ml": "veto:ref_mae:0.4", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/20a3b9dea8a8.feather"}
    plot_config = plot_with(["ref_mae"])


class GridM2_02(GridRangePredFile):
    """№ 2 · К3 + ATR % выше 40 % сигналов портфеля [k3 · veto:ref_mae:0.4]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "pin", "confirm_win": 2, "vol_min": 0.65, "vp_n": 50, "unit": "pct", "step": 1.25, "max_adds": 2, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "ml": "veto:ref_mae:0.4", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/20a3b9dea8a8.feather"}
    plot_config = plot_with(["ref_mae"])


class GridM2_03(GridRangePredFile):
    """№ 3 · G + ATR % выше 50 % сигналов портфеля [g · veto:ref_mae:0.5]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "pin", "confirm_win": 2, "vol_min": 0.5, "vp_n": 50, "unit": "pct", "step": 0.75, "max_adds": 3, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "ml": "veto:ref_mae:0.5", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/906570beb2d6.feather"}
    plot_config = plot_with(["ref_mae"])


class GridM2_04(GridRangePredFile):
    """№ 4 · G8 (ранг ≥ 0.8) + ATR % выше 30 % [g8 · veto:ref_mae:0.3]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "pin", "confirm_win": 2, "vol_min": 0.8, "vp_n": 50, "unit": "pct", "step": 0.75, "max_adds": 3, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "ml": "veto:ref_mae:0.3", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/5baf48c9e88c.feather"}
    plot_config = plot_with(["ref_mae"])


class GridM2_05(GridRangePredFile):
    """№ 5 · К1 + ATR % 30 % + ранг волатильности 30 % [k1 · veto:ref_mae:0.3+veto:ref_volrank:0.3]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "pin", "confirm_win": 2, "vol_min": 0.65, "vp_n": 50, "unit": "pct", "step": 0.75, "max_adds": 3, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "ml": "veto:ref_mae:0.3+veto:ref_volrank:0.3", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/20a3b9dea8a8.feather"}
    plot_config = plot_with(["ref_mae", "ref_volrank"])


class GridM2_06(GridRangePredFile):
    """№ 6 · К6 + глубина сетапа 30 % + вето по прогнозу просадки 13 баров 30 % [k6 · veto:ref_rg_k6:0.3+veto:mae_13:0.3]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "off", "confirm_win": 0, "vol_min": 0.65, "vp_n": 50, "unit": "pct", "step": 0.75, "max_adds": 3, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "sides": "long", "ml": "veto:ref_rg_k6:0.3+veto:mae_13:0.3", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/1361e9cd5608.feather"}
    plot_config = plot_with(["&-mae_13", "ref_rg_k6"])


class GridM2_07(GridRangePredFile):
    """№ 7 · К6_8 (ранг ≥ 0.8) + прогноз просадки 13 баров ≤ 1.5 ATR [k6_8 · abs:mae_13:1.5]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "off", "confirm_win": 0, "vol_min": 0.8, "vp_n": 50, "unit": "pct", "step": 0.75, "max_adds": 3, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "sides": "long", "ml": "abs:mae_13:1.5", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": ""}
    plot_config = plot_with(["&-mae_13"])


class GridM2_08(GridRangePredFile):
    """№ 8 · К6 + ранг 30 % + вето по прогнозу просадки 30 % [k6 · veto:ref_volrank:0.3+veto:mae_13:0.3]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "off", "confirm_win": 0, "vol_min": 0.65, "vp_n": 50, "unit": "pct", "step": 0.75, "max_adds": 3, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "sides": "long", "ml": "veto:ref_volrank:0.3+veto:mae_13:0.3", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/1361e9cd5608.feather"}
    plot_config = plot_with(["&-mae_13", "ref_volrank"])


class GridM2_09(GridRangePredFile):
    """№ 9 · GW8 (обе стороны, ранг ≥ 0.8) + прогноз просадки ≤ 1.5 ATR [gw8 · abs:mae_13:1.5]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "off", "confirm_win": 0, "vol_min": 0.8, "vp_n": 50, "unit": "pct", "step": 0.75, "max_adds": 3, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "ml": "abs:mae_13:1.5", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": ""}
    plot_config = plot_with(["&-mae_13"])


class GridM2_10(GridRangePredFile):
    """№ 10 · К6_8 + ранг 30 % + вето по прогнозу просадки 40 % [k6_8 · veto:ref_volrank:0.3+veto:mae_13:0.4]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "off", "confirm_win": 0, "vol_min": 0.8, "vp_n": 50, "unit": "pct", "step": 0.75, "max_adds": 3, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "sides": "long", "ml": "veto:ref_volrank:0.3+veto:mae_13:0.4", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/3270c0be387b.feather"}
    plot_config = plot_with(["&-mae_13", "ref_volrank"])


class GridM2_11(GridRangePredFile):
    """№ 11 · К3 + экстремум 12 (30 %) + «дно держится» 13 баров (40 %) [k3 · seek:ext_12:0.3+veto:hold_13:0.4]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "pin", "confirm_win": 2, "vol_min": 0.65, "vp_n": 50, "unit": "pct", "step": 1.25, "max_adds": 2, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "ml": "seek:ext_12:0.3+veto:hold_13:0.4", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/20a3b9dea8a8.feather"}
    plot_config = plot_with(["&-ext_12", "&-hold_13"])


class GridM2_12(GridRangePredFile):
    """№ 12 · К1 + экстремум 12 (30 %) + «дно держится» 13 баров (40 %) [k1 · seek:ext_12:0.3+veto:hold_13:0.4]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "pin", "confirm_win": 2, "vol_min": 0.65, "vp_n": 50, "unit": "pct", "step": 0.75, "max_adds": 3, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "ml": "seek:ext_12:0.3+veto:hold_13:0.4", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/20a3b9dea8a8.feather"}
    plot_config = plot_with(["&-ext_12", "&-hold_13"])


class GridM2_13(GridRangePredFile):
    """№ 13 · К3 + экстремум 12 (30 %) [k3 · seek:ext_12:0.3]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "pin", "confirm_win": 2, "vol_min": 0.65, "vp_n": 50, "unit": "pct", "step": 1.25, "max_adds": 2, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "ml": "seek:ext_12:0.3", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/20a3b9dea8a8.feather"}
    plot_config = plot_with(["&-ext_12"])


class GridM2_14(GridRangePredFile):
    """№ 14 · К1 + экстремум 12 (30 %) [k1 · seek:ext_12:0.3]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "pin", "confirm_win": 2, "vol_min": 0.65, "vp_n": 50, "unit": "pct", "step": 0.75, "max_adds": 3, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "ml": "seek:ext_12:0.3", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/20a3b9dea8a8.feather"}
    plot_config = plot_with(["&-ext_12"])


class GridM2_15(GridRangePredFile):
    """№ 15 · К3 + экстремум 3 (30 %) [k3 · seek:ext_3:0.3]"""
    NODE = {"trigger": "bb", "regime": "va", "mean_mode": "sma20", "confirm": "pin", "confirm_win": 2, "vol_min": 0.65, "vp_n": 50, "unit": "pct", "step": 1.25, "max_adds": 2, "aux_exit": "hold", "add_cond": "always", "level_mode": "step", "sl_mode": "atr", "sl": 3.5, "hb": 96, "ml": "seek:ext_3:0.3", "ml_pred_dir": "/home/dev/trade/analytics/runs/grid_range/pred/m2_top15", "ml_pf_events": "/home/dev/trade/analytics/runs/grid_range/out/_pf/20a3b9dea8a8.feather"}
    plot_config = plot_with(["&-ext_3"])
