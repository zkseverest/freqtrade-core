"""
Группа orderflow_intrabar: внутричасовая СТРУКТУРА потока из 4 квартилей по 15m.

Отвечает на вопрос «КАК сформировался этот час», а не «какая цена закрытия».
Источник — сырые квартили из binance_aggtrades_intrabar.py (per hour):
    d_q0..d_q3 — тейкер-дельта 15m; v_q0..v_q3 — объём 15m; n_q0..n_q3 — сделок 15m
Колонки подмешиваются upstream (cli.py / strategy mixin). Нет d_q0 → группа пуста.

Все признаки нормированы (ratio/доля/нормировка на объём часа) + clip + fillna
(паритет обработки, Ошибка #30). Семейства:
  SHAPE  — форма потока внутри часа: разброс, размах, согласованность, пилёж
  TIMING — КОГДА шёл поток/объём: ускорение к концу часа, поздний всплеск, argmax
  VOLPROF— профиль объёма/участия по часу: концентрация, неравномерность
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUP = "orderflow_intrabar"
EPS = 1e-9
_CLIP = 8.0


def _q(df: pd.DataFrame, m: str) -> np.ndarray:
    """Матрица (n,4) квартилей метрики m (d|v|n)."""
    return np.column_stack([df[f"{m}_q{i}"].to_numpy(dtype="float64") for i in range(4)])


def build(df: pd.DataFrame) -> pd.DataFrame:
    if "d_q0" not in df.columns:
        return pd.DataFrame(index=df.index)
    out = pd.DataFrame(index=df.index)
    d = _q(df, "d")                      # знаковая дельта по квартилям
    v = _q(df, "v")                      # объём
    n = _q(df, "n")                      # сделки
    V = v.sum(axis=1)                    # объём часа
    absd = np.abs(d).sum(axis=1)         # суммарный |поток|
    dsum = d.sum(axis=1)                 # дельта часа

    # ── SHAPE: форма потока внутри часа ──
    # согласованность: 1 = весь час в одну сторону, ~0 = пилёж покупок/продаж
    out["ib_consistency"] = np.abs(dsum) / (absd + EPS)
    # разброс дельты по квартилям, нормированный на средний квартальный объём.
    # 🔑 ЕДИНСТВЕННЫЙ инкрементальный сигнал (partial IC ≈ −0.10 к vol сверх часового
    # объёма, 2026-06-29): рваный внутричасовой поток → ниже будущая волатильность.
    # ib_delta_range (max-min/V) давал идентичные IC → убран как дубль.
    out["ib_delta_std"] = d.std(axis=1) / (V / 4 + EPS)
    # число смен знака дельты между соседними квартилями (0..3) → пилёж направления
    flips = (np.sign(d[:, :-1]) != np.sign(d[:, 1:])).sum(axis=1)
    out["ib_sign_flips"] = flips / 3.0

    # ── TIMING: когда шёл поток ──
    # ускорение потока: вторая половина часа минус первая (на объём)
    out["ib_delta_accel"] = ((d[:, 2] + d[:, 3]) - (d[:, 0] + d[:, 1])) / (V + EPS)
    # доля потока в последнем квартале (поздний всплеск направления)
    out["ib_delta_late"] = d[:, 3] / (absd + EPS)
    # квартал максимального |потока| (0..3) → тайминг главного движения
    out["ib_delta_argmax"] = np.abs(d).argmax(axis=1) / 3.0

    # ── VOLPROF: профиль объёма/участия ──
    # концентрация объёма: доля самого объёмного квартала (0.25 равномерно … 1 пик)
    out["ib_vol_concentration"] = v.max(axis=1) / (V + EPS)
    # неравномерность объёма по часу
    out["ib_vol_disp"] = v.std(axis=1) / (v.mean(axis=1) + EPS)
    # объём смещён к концу часа (поздняя активность)
    out["ib_vol_late"] = (v[:, 2] + v[:, 3]) / (V + EPS)
    # квартал объёмного пика
    out["ib_vol_argmax"] = v.argmax(axis=1) / 3.0
    # участие: концентрация числа сделок (мелкая дробь vs всплеск)
    N = n.sum(axis=1)
    out["ib_ntr_concentration"] = n.max(axis=1) / (N + EPS)
    # средний размер сделки смещён к концу (крупный игрок в конце часа)
    avg_sz = v / (n + EPS)
    out["ib_avgsz_accel"] = ((avg_sz[:, 2] + avg_sz[:, 3]) - (avg_sz[:, 0] + avg_sz[:, 1])) \
        / (avg_sz.mean(axis=1) + EPS)

    return out.replace([np.inf, -np.inf], np.nan).clip(-_CLIP, _CLIP).fillna(0.0)


def family_columns(family: str = "ALL") -> list[str]:
    """Разбивка для абляции. family: SHAPE|TIMING|VOLPROF|ALL."""
    SHAPE = ["ib_consistency", "ib_delta_std", "ib_sign_flips"]
    TIMING = ["ib_delta_accel", "ib_delta_late", "ib_delta_argmax"]
    VOLPROF = ["ib_vol_concentration", "ib_vol_disp", "ib_vol_late", "ib_vol_argmax",
               "ib_ntr_concentration", "ib_avgsz_accel"]
    fam = {"SHAPE": SHAPE, "TIMING": TIMING, "VOLPROF": VOLPROF}
    return SHAPE + TIMING + VOLPROF if family == "ALL" else fam[family]
