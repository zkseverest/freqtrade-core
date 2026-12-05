"""
Тейк по режиму недельного тренда (ветка MLExit v3, бриф `MACross2h_ZEC_ML_exit_2026-09.md` §11.3, фаза 10, 26.09.2026).

Гипотеза пользователя: платит не выбор эпизода удержания, а «тейк есть / тейка нет» по режиму рынка. Правило без ML:
тейк снят, пока недельный тренд совпадает с направлением сделки; иначе тейк стоит (стоп и тайм-барьер — всегда).
Сигнал недельного тренда — тот же, что в слое сайзинга «нед. тренд» (`vol_state.add_wtrend`: знак EMA5 − EMA20 по недельным
закрытиям ПРЕДЫДУЩЕЙ закрытой недели, колонка `wtrend`).

Режимы (`macross.exit_regime.mode`):
  "entry"   — режим фиксируется на входе: по последнему закрытому бару перед открытием сделки (бар сигнала);
  "dyn"     — переоценка на каждом баре: по последнему ЗАКРЫТОМУ бару (`date ≤ current_time − ТФ`); при смене режима внутри
              сделки тейк возвращается / снимается (вернувшийся тейк при цене за уровнем — выход по текущей цене);
  "inv"     — инверсия «entry»: тейк снят при НЕсовпадении режима на входе с направлением сделки;
  "inv_dyn" — инверсия «dyn»;
  "placebo" — случайное снятие тейка у доли `share` сделок, детерминированно по (`seed`, время открытия сделки).
Режим NaN (нет истории недель) — тейк стоит. Без секции (или `mode` пустой) правило выключено — движки бит-в-бит прежние.

⚠️ Закрытые бары: в бэктесте с `--timeframe-detail` датафрейм ТФ стратегии содержит незакрытую свечу — закрытыми считаются
только бары с `date ≤ current_time − ТФ` (урок `exit_maturn.py`).
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
from pandas import DataFrame

import vol_state

MODES = ("entry", "dyn", "inv", "inv_dyn", "placebo")


def cfg_exit_regime(config: Optional[dict]) -> dict:
    """Нормализованная секция `macross.exit_regime`; пустой словарь — правило выключено."""
    c = ((config or {}).get("macross", {}) or {}).get("exit_regime", {}) or {}
    mode = str(c.get("mode", "") or "")
    if not mode:
        return {}
    if mode not in MODES:
        raise ValueError(f"macross.exit_regime.mode: ожидается {'|'.join(MODES)}, получено {mode!r}")
    return dict(mode=mode, seed=int(c.get("seed", 0)), share=float(c.get("share", 0.5)))


def ensure_wtrend(df: DataFrame) -> DataFrame:
    """Колонка `wtrend` (код слоя сайзинга `vol_state.add_wtrend`), если её нет (сайзинг без `wtrend`)."""
    if vol_state.WTREND_COL in df.columns:
        return df
    return vol_state.add_wtrend(df, {"macross": {"sizing": {"wtrend": {"up": 1.0, "down": 1.0}}}})


def _regime(df: Optional[DataFrame], until: datetime) -> float:
    """`wtrend` последнего бара с date ≤ until (NaN — нет данных)."""
    if df is None or df.empty or vol_state.WTREND_COL not in df.columns:
        return float("nan")
    rows = df.loc[df["date"] <= until, vol_state.WTREND_COL]
    return float(rows.iloc[-1]) if len(rows) else float("nan")


def _u(seed: int, open_date: datetime) -> float:
    """Детерминированное равномерное число [0, 1) по (сид, время открытия сделки)."""
    h = hashlib.md5(f"{seed}|{open_date.isoformat()}".encode()).hexdigest()
    return int(h[:15], 16) / float(16 ** 15)


def tp_off(cfg: dict, df: Optional[DataFrame], open_date: datetime, current_time: datetime, is_short: bool,
           tf_sec: int) -> bool:
    """True — родной тейк снят на этом шаге (сделка живёт до стопа / тайм-барьера или до возврата тейка в `dyn`)."""
    if not cfg:
        return False
    mode = cfg["mode"]
    if mode == "placebo":
        return _u(cfg["seed"], open_date) < cfg["share"]
    tf = timedelta(seconds=tf_sec)
    until = (open_date - tf) if mode in ("entry", "inv") else (current_time - tf)
    w = _regime(df, until)
    if not np.isfinite(w) or w == 0:
        return False
    aligned = (w < 0) if is_short else (w > 0)
    return (not aligned) if mode in ("inv", "inv_dyn") else aligned
