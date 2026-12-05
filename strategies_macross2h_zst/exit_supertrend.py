"""Выход по супертренду для MACross 2h (`macross.st`, запрос пользователя 22.10.2026, ZEC).

Цель слоя: дать прибыльным сделкам дойти дальше тейка / тайм-барьера и раньше закрывать сделки, которые были в плюсе и
развернулись. Без секции `macross.st` модуль не вызывается — движок работает бит-в-бит как прежде.

Ключи `macross.st`:
    period: int      — период ATR супертренда (RMA, как в классическом индикаторе), по умолчанию 10;
    mult: float      — отступ линии от середины бара hl2 в ATR, по умолчанию 3.0;
    act: str         — момент включения: "align" — с первого закрытого бара сделки, где направление супертренда совпало
                       с направлением сделки; "mfe:X" — то же И пик хода в пользу сделки ≥ X ATR входа;
                       "tp" — двухфазный (23.10.2026, по образцу PinBar v0_1 / JKS): при касании тейка — если супертренд последнего
                       закрытого бара смотрит в сторону сделки, тейк не исполняется и сделка переходит во вторую фазу (выход по
                       развороту супертренда, стоп не хуже цены входа при floor = "be"); если против — обычный тейк;
    floor: str       — только для act = "tp": "be" — во второй фазе стоп не ниже цены первого входа; "none" — без пола;
    tp: str          — "keep" — тейк сделки работает как раньше; "off" — после включения супертренда тейк снят;
    bar: str         — "keep" — тайм-барьер работает как раньше; "ride" — после включения супертренда и в плюсе тайм-барьер
                       не закрывает сделку (потолок удержания `cap_bars`, по умолчанию 3 × max_bars);
    cap_bars: int    — потолок удержания для bar = "ride".
Выход `st_flip`: последний ЗАКРЫТЫЙ бар ТФ стратегии имеет направление супертренда против сделки и слой включён.
Закрытые бары — date ≤ начало текущего бара − ТФ (ошибка #52: время live округляется до начала бара; в бэктесте с
detail 1h незакрытый бар ТФ не берётся).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.exchange import timeframe_to_prev_date

ST_DIR = "st_dir"


def cfg_st(config: dict) -> dict:
    """Нормализованная секция `macross.st`; {} — слой выключен."""
    s = (config or {}).get("macross", {}).get("st")
    if not s:
        return {}
    act = str(s.get("act", "align"))
    act_mfe = float(act.split(":", 1)[1]) if act.startswith("mfe:") else 0.0
    return {"period": int(s.get("period", 10)), "mult": float(s.get("mult", 3.0)), "act": act, "act_mfe": act_mfe,
            "tp": str(s.get("tp", "keep")), "bar": str(s.get("bar", "keep")), "cap_bars": int(s.get("cap_bars", 0)),
            "floor": str(s.get("floor", "be"))}


def add_columns(df: DataFrame, st: dict) -> DataFrame:
    """Колонка `st_dir` (+1 / −1) — направление классического супертренда на барах ТФ стратегии."""
    h, l, c = df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    n = len(df)
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    atr = pd.Series(tr).ewm(alpha=1.0 / st["period"], adjust=False).mean().to_numpy()
    mid = (h + l) / 2.0
    up, dn = mid - st["mult"] * atr, mid + st["mult"] * atr
    fu, fd = np.empty(n), np.empty(n)
    dr = np.ones(n)
    for i in range(n):
        if i == 0 or not np.isfinite(atr[i - 1]):
            fu[i], fd[i], dr[i] = up[i], dn[i], 1.0
            continue
        fu[i] = up[i] if (up[i] > fu[i - 1] or c[i - 1] < fu[i - 1]) else fu[i - 1]
        fd[i] = dn[i] if (dn[i] < fd[i - 1] or c[i - 1] > fd[i - 1]) else fd[i - 1]
        if dr[i - 1] > 0:
            dr[i] = -1.0 if c[i] < fu[i] else 1.0
        else:
            dr[i] = 1.0 if c[i] > fd[i] else -1.0
    df[ST_DIR] = dr
    return df


def state(df: Optional[DataFrame], timeframe: str, tf_sec: int, trade, current_time: datetime, peak_atr: float, st: dict,
          base: Optional[float] = None, tp_dist: Optional[float] = None) -> tuple[bool, bool]:
    """(включён ли слой, нужен ли выход `st_flip`) на момент current_time по закрытым барам сделки."""
    if df is None or df.empty or ST_DIR not in df.columns:
        return False, False
    if st["act"] == "tp":
        return _state_tp(df, timeframe, tf_sec, trade, current_time, base, tp_dist)
    d = -1.0 if trade.is_short else 1.0
    last_closed = timeframe_to_prev_date(timeframe, current_time) - timedelta(seconds=tf_sec)
    entry_bar = timeframe_to_prev_date(timeframe, trade.open_date_utc)
    rows = df.loc[(df["date"] >= entry_bar) & (df["date"] <= last_closed), ST_DIR]
    if rows.empty:
        return False, False
    active = bool((rows.to_numpy() * d > 0).any()) and peak_atr >= st["act_mfe"]
    return active, bool(active and float(rows.iloc[-1]) * d < 0)


def _state_tp(df: DataFrame, timeframe: str, tf_sec: int, trade, current_time: datetime, base: Optional[float],
              tp_dist: Optional[float]) -> tuple[bool, bool]:
    """Двухфазный режим: вторая фаза включена, если тейк (base ± tp_dist) коснулся и супертренд последнего закрытого бара
    ДО касания смотрел в сторону сделки; выход — разворот супертренда на закрытом баре после касания. Без состояний:
    касание ищется по закрытым барам сделки, касание внутри текущего (незакрытого) бара — по пику сделки (max / min_rate)."""
    if base is None or tp_dist is None or tp_dist <= 0:
        return False, False
    d = -1.0 if trade.is_short else 1.0
    last_closed = timeframe_to_prev_date(timeframe, current_time) - timedelta(seconds=tf_sec)
    entry_bar = timeframe_to_prev_date(timeframe, trade.open_date_utc)
    level = base + d * tp_dist
    rows = df.loc[(df["date"] >= entry_bar) & (df["date"] <= last_closed)]
    hit = (rows["high"] >= level) if d > 0 else (rows["low"] <= level)
    if len(rows) and bool(hit.any()):
        t_hit = rows.loc[hit.to_numpy(), "date"].iloc[0]
        before = df.loc[df["date"] < t_hit, ST_DIR]
        if before.empty or float(before.iloc[-1]) * d <= 0:
            return False, False                      # при касании супертренд был против — сделку закрыл обычный тейк
        return True, bool(float(rows[ST_DIR].iloc[-1]) * d < 0)
    pk = trade.min_rate if trade.is_short else trade.max_rate
    if pk is None or (float(pk) - base) * d < tp_dist:
        return False, False                          # тейк не коснулся
    prev = df.loc[df["date"] <= last_closed, ST_DIR]
    if prev.empty or float(prev.iloc[-1]) * d <= 0:
        return False, False
    return True, False                               # касание в текущем баре, супертренд в сторону сделки — вторая фаза
