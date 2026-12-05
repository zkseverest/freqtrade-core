"""
ML-выход MACross 2h (ветка MLExit, бриф `MACross2h_ZEC_ML_exit_2026-09.md` §4 фаза 3, 25.09.2026).

Две головы выхода обучаются моделью вместе с головами входа (метки — `fl_ma_trade_state.hold_label/cut_label`,
секция конфига `macross.exit_heads`); правило выхода — секция `macross.exit_ml`:

  H1 «держать» (`mode` hold|both): когда цена дошла до `hold_act` × тейка (1.0 — касание тейка), решение по
     последнему ЗАКРЫТОМУ бару: предсказание `&-hold` ≥ порога → тейк не исполняется, позиция удерживается
     (флаг сделки `mx_hold`); далее на каждом закрытом баре — выход «ml_hold_exit», как только предсказание
     упало ниже порога. Стоп и тайм-барьер 72 остаются. Касание без удержания: при `hold_act` = 1.0 — обычный
     «take_profit», при `hold_act` < 1.0 — ранний выход «ml_take_act» по доле тейка.
  H2 «резать» (`mode` cut|both): лучший ход с входа по закрытым барам ≥ `cut_act` × тейка, тейк не достигнут,
     предсказание `&-cut` ≤ порога → выход «ml_cut».

Порог — скользящий квантиль предсказания (`hold_q` / `cut_q`) по барам решения своей популяции за последние
`window` таких баров (минимум `min_events`), со сдвигом на один бар популяции (текущий бар в свой порог не входит),
маска `do_predict` при `thr_mask_do_predict`. Популяция порога: H1 — бары живой сделки сегмента без тейка с ходом
≥ `hold_act` × тейка; H2 — бары живой базовой сделки с ходом ≥ `cut_act` × тейка (ядро `fl_ma_trade_state`).

Сделка должна принадлежать ТЕКУЩЕМУ сегменту состояния (вход по кресту этого сегмента): иначе признаки и метка
описывают другой сегмент. Для H1 при потере сегмента (обратный крест) — выход «ml_hold_exit» при `flip_exit`
(по умолчанию), иначе удержание без ML до стопа/барьера. Для H2 — правило не срабатывает.
Для H1 с рыночным набором головы (без признаков состояния сделки) — `hold_align: dir`: достаточно совпадения
направления состояния EMA со сделкой (см. `hold_ok`).

Плацебо (`placebo_seed`): предсказание головы заменяется равномерным шумом U(0,1), детерминированным по
(сид, время бара) — пороги считаются тем же квантилем по шуму (честный слот той же доли срабатываний).

⚠️ Закрытые бары: в бэктесте с `--timeframe-detail` датафрейм ТФ содержит незакрытую свечу — закрытыми
считаются бары с `date ≤ current_time − ТФ` (урок `exit_maturn.py`).
Без секции (`mode` пустой) правило выключено, датафрейм и поведение движка — бит-в-бит прежние.

MLExit v7 (бриф §15.4, 03.10.2026) — одна голова на три семейства:
  `src_head: "cut"` — правило H1 «держать» читает предсказание `&-cut` (голова «экстремум»: высокое — вершины нет), а не `&-hold`;
                      без ключа — каждое правило читает свою голову (прежнее поведение).
  `cut_notp: true`  — семейство «только модель» (тейк снят шаблоном notp): H2 действует и после уровня тейка (нет отсечки «тейк
                      уже задет»), популяция порога — бары живой сделки сегмента БЕЗ тейка с ходом ≥ `cut_act` × тейка. Без ключа —
                      прежняя популяция (с тейком) и отсечка.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

import fl_ma_trade_state

HOLD_KEY = "mx_hold"          # флаг сделки: H1-удержание за тейком включено


def cfg_exit_ml(config: dict) -> dict:
    """Нормализованная секция `macross.exit_ml`; пустой словарь — правило выключено."""
    c = ((config or {}).get("macross", {}) or {}).get("exit_ml", {}) or {}
    mode = str(c.get("mode", "") or "")
    if mode not in ("", "hold", "cut", "both"):
        raise ValueError(f"macross.exit_ml.mode: ожидается hold|cut|both, получено {mode!r}")
    if not mode:
        return {}
    ps = c.get("placebo_seed")
    return dict(
        mode=mode,
        hold=mode in ("hold", "both"),
        cut=mode in ("cut", "both"),
        hold_act=float(c.get("hold_act", 1.0)),
        hold_q=float(c.get("hold_q", 0.5)),
        flip_exit=bool(c.get("flip_exit", True)),
        hold_align=str(c.get("hold_align", "segment")),
        cut_act=float(c.get("cut_act", 0.5)),
        cut_q=float(c.get("cut_q", 0.5)),
        # MLExit v2 (фаза 7): "segment" (дефолт, прежнее поведение) | "dir" — для рыночной головы `mae_fwd`
        cut_align=str(c.get("cut_align", "segment")),
        window=int(c.get("window", 100)),
        min_events=int(c.get("min_events", 15)),
        placebo_seed=None if ps is None else int(ps),
        # MLExit v7: источник предсказания правила H1 и режим H2 «только модель»; дефолты — прежнее поведение
        src_head=str(c.get("src_head", "") or ""),
        cut_notp=bool(c.get("cut_notp", False)),
    )


def cfg_exit_heads(config: dict) -> dict:
    """Секция `macross.exit_heads` (метки голов выхода): {"hold": {mode, horizon, k}, "cut": {mode}}; пусто — голов нет."""
    return dict(((config or {}).get("macross", {}) or {}).get("exit_heads", {}) or {})


def _rolling_pop_quantile(pred: pd.Series, pop: np.ndarray, q: float, window: int, min_events: int) -> pd.Series:
    """Квантиль предсказания по барам популяции (окно в барах популяции), сдвиг на один бар популяции, ffill на все бары."""
    ev = pred[pop]
    thr = ev.rolling(window, min_periods=min_events).quantile(q).shift(1)
    return thr.reindex(pred.index).ffill()


def add_columns(df: DataFrame, cfg: dict, cross: tuple[int, int, str], sl_mult: float, tp_mult: float,
                max_bars: int, thr_mask_do_predict: bool) -> DataFrame:
    """Колонки правила: сегмент (`mx_seg_open` — дата свечи входа сегмента, `mx_seg_dir`), предсказания и пороги
    голов (`mx_hold_pred/thr`, `mx_cut_pred/thr`)."""
    st = fl_ma_trade_state.segment_state(df, cross, sl_mult, tp_mult, max_bars)
    dates = pd.to_datetime(df["date"], utc=True)
    c = st["c"]
    ok = (c >= 0) & (np.arange(len(df)) >= c + 1)            # вход сегмента уже состоялся (бар c+1 и далее)
    seg_open = dates.iloc[np.where(ok, c + 1, 0)].reset_index(drop=True)
    seg_open.index = df.index
    df["mx_seg_open"] = seg_open.where(ok)
    df["mx_seg_dir"] = st["d"]
    dp = df["do_predict"].astype(bool).to_numpy() if (thr_mask_do_predict and "do_predict" in df.columns) \
        else np.ones(len(df), dtype=bool)
    mfe = np.nan_to_num(st["mfe"], nan=-1.0)
    for head, on, act, q, salt in (("hold", cfg["hold"], cfg["hold_act"], cfg["hold_q"], 0),
                                   ("cut", cfg["cut"], cfg["cut_act"], cfg["cut_q"], 7919)):
        if not on:
            continue
        if cfg["placebo_seed"] is not None:
            pred = pd.Series(fl_ma_trade_state.placebo_uniform(df["date"], cfg["placebo_seed"] + salt), index=df.index)
        else:
            col = f"&-{cfg.get('src_head') or head}"          # v7: `src_head` — оба правила читают одну голову
            if col not in df.columns:
                raise ValueError(f"exit_ml: нет предсказаний головы {col} — добавь голову в macross_heads/exit_heads")
            pred = df[col].astype(float)
        alive = st["alive_notp"] if (head == "hold" or cfg.get("cut_notp")) else st["alive_tp"]
        pop = alive & (mfe >= act * tp_mult) & dp
        df[f"mx_{head}_pred"] = pred.to_numpy()
        df[f"mx_{head}_thr"] = _rolling_pop_quantile(pred, pop, q, cfg["window"], cfg["min_events"]).to_numpy()
    return df


def _last_closed(df: DataFrame, current_time: datetime, tf_sec: int) -> Optional[pd.Series]:
    """Последний ЗАКРЫТЫЙ бар ТФ стратегии (date ≤ current_time − ТФ) или None."""
    if df is None or df.empty:
        return None
    hist = df[df["date"] <= current_time - timedelta(seconds=tf_sec)]
    return None if hist.empty else hist.iloc[-1]


def _aligned(row: pd.Series, open_date: datetime, is_short: bool) -> bool:
    """Сделка принадлежит текущему сегменту состояния (вход по его кресту) и предсказание валидно."""
    so = row.get("mx_seg_open")
    if so is None or pd.isna(so):
        return False
    d = -1.0 if is_short else 1.0
    if float(row.get("mx_seg_dir", 0.0)) != d:
        return False
    if pd.Timestamp(so) != pd.Timestamp(open_date):
        return False
    return bool(row.get("do_predict", 1) == 1)


def _dir_aligned(row: pd.Series, is_short: bool) -> bool:
    """Направление состояния EMA на баре совпадает со сделкой и предсказание валидно (без требования «тот же сегмент»)."""
    d = -1.0 if is_short else 1.0
    return float(row.get("mx_seg_dir", 0.0)) == d and bool(row.get("do_predict", 1) == 1)


def hold_ok(df: DataFrame, open_date: datetime, current_time: datetime, is_short: bool, tf_sec: int,
            cfg: dict) -> tuple[bool, bool]:
    """(держать?, совпадение?) по последнему закрытому бару: предсказание `&-hold` ≥ порога.

    `hold_align`: "segment" (дефолт) — сделка обязана быть из текущего сегмента (нужно, если в наборе головы есть признаки
    состояния сделки `ma_trade_state__*`); "dir" — достаточно совпадения направления состояния EMA со сделкой (набор головы
    только рыночный: предсказание не зависит от того, по какому кресту открыта сделка). Итерация 3 (25.09.2026): при
    "segment" сегмент совпал лишь у 27–28 из 61–69 касаний тейка — за время сделки EMA пересекались туда-обратно."""
    row = _last_closed(df, current_time, tf_sec)
    if row is None:
        return False, False
    ok_align = _dir_aligned(row, is_short) if cfg.get("hold_align") == "dir" else _aligned(row, open_date, is_short)
    if not ok_align:
        return False, False
    p, thr = float(row.get("mx_hold_pred", np.nan)), float(row.get("mx_hold_thr", np.nan))
    return bool(np.isfinite(p) and np.isfinite(thr) and p >= thr), True


def cut_signal(df: DataFrame, open_date: datetime, current_time: datetime, is_short: bool, base: float, a: float,
               tp_mult: float, tf_sec: int, cfg: dict) -> Optional[str]:
    """Тег «ml_cut», если по закрытым барам ход ≥ cut_act × тейка, тейк не достигнут и `&-cut` ≤ порога."""
    if df is None or df.empty or a is None or a <= 0:
        return None
    hist = df[df["date"] <= current_time - timedelta(seconds=tf_sec)]
    closed = hist[hist["date"] >= open_date]
    if closed.empty:
        return None
    d = -1.0 if is_short else 1.0
    ext = float(closed["low"].min() if is_short else closed["high"].max())
    peak = (ext - base) * d / a
    if peak < cfg["cut_act"] * tp_mult or (peak >= tp_mult and not cfg.get("cut_notp")):
        return None                                   # не взведено или тейк уже задет закрытым баром (v7 `cut_notp` — тейка нет)
    row = hist.iloc[-1]
    ok_align = _dir_aligned(row, is_short) if cfg.get("cut_align") == "dir" else _aligned(row, open_date, is_short)
    if not ok_align:
        return None
    p, thr = float(row.get("mx_cut_pred", np.nan)), float(row.get("mx_cut_thr", np.nan))
    if np.isfinite(p) and np.isfinite(thr) and p <= thr:
        return "ml_cut"
    return None
