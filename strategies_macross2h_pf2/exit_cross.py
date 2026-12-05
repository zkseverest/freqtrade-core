"""
Пересечения EMA как событие выхода и переворот по предсказанию ML (ветка MLExit v4, бриф `MACross2h_ZEC_ML_exit_2026-09.md` §12.2,
фаза 12в, 27.09.2026).

Гипотеза пользователя: в открытой сделке (тейк не достигнут) быстрая EMA пересекает медленную; если на этом кресте модель входа
даёт сигнал в обратную сторону (предсказание выше своего порога входа) и он «сильнее» сигнала входа текущей сделки — выйти и
перевернуться.

Событие (`macross.exit_cross.event`) — на последнем ЗАКРЫТОМ баре t (`date ≤ current_time − ТФ`), не раньше бара входа
(date[t] ≥ open_date, т.е. t ≥ c+1):
  ema_rev — обратный крест EMA short / long (cross_dir[t] = −d);
  px_slow — close пересёк EMA long против сделки (на t−1 по сторону сделки, на t — нет);
  px_fast — то же для EMA short.
Режимы (`mode`):
  xexit      — выход всегда (контроль события), тег `xc_exit`;
  xexit_ml   — выход, если на баре события есть сигнал входа движка в обратную сторону (enter_short у лонга / enter_long у шорта —
               та же логика, что у свежего входа: порог по окну событий, гейт носителя), тег `xc_exit_ml`;
  flip       — то же условие → выход и вход в обратную сторону на ТОМ ЖЕ баре (открытие t+1), тег `xc_flip`;
  flip_next  — то же условие → выход на открытии t+1, вход в обратную сторону на открытии t+2 (сигнал бара t переносится на t+1
               с тегом `xc_flipn`), тег `xc_flipn`;
  fc_exit    — сигнал в обратную сторону И сила на кресте > силы на кресте входа текущей сделки → переворот (`xc_flip`); сигнал есть,
               но не сильнее → выход (`xc_exit_ml`);
  fc_hold    — как fc_exit, но «не сильнее» → держать;
  placebo    — случайное действие у доли `share` событий, детерминированно по (`seed`, время бара события): `pmode` exit → `xc_exit_p`,
               flip → `xc_flip_p` (для переворота на всех крестах без сигнала добавляется сигнал с тегом `xc_flip_p`, вне переворота
               такой вход запрещён).
ML-режимы определены только для `ema_rev` (сигнал входа движка существует лишь на кресте); для px-событий — xexit и placebo exit.

MLExit v5 (бриф §13.1, 28.09.2026), оба ключа по умолчанию выключены — прежнее поведение бит-в-бит:
  confirm_bars k (режимы xexit / xexit_ml) — событие на закрытом баре c, выход — на закрытом баре c + k, только если на всех барах
               c … c + k спред против сделки (ema_rev: (ema_short − ema_long)·d ≤ 0; px_*: (close − EMA)·d ≤ 0); цена вернулась раньше —
               выхода нет («ложный» крест пропущен), следующее событие взводит подтверждение заново. xexit_ml: сигнал гейта в обратную
               сторону — на баре события c. Теги `xc_exit_conf` / `xc_exit_ml_conf` (при k = 0 — прежние `xc_exit` / `xc_exit_ml`);
  resume       "any" | N — после выхода по правилу креста (теги RESUME_FROM) ПЕРВЫЙ крест EMA после бара выхода, если он в сторону
               закрытой сделки, открывает сделку без проверки предсказания (тег `xc_resume`, вход open[c+1]; стоп / тейк / барьер —
               от нового креста, слои как обычно). N — только если крест ≤ N баров после бара выхода (бар креста < бар выхода + N·ТФ).
               Возобновление сгорает, если раньше открылась обычная сделка (на этом кресте был сигнал гейта — входит обычная сделка),
               прошёл лимит или крест не прошёл фильтры входа. Одно возобновление на один выход;
  mode "none"  — правило выхода молчит (только для регрессии `resume`: без выходов по кресту возобновлений нет → = ctl бит-в-бит).
Сила сигнала на кресте (`xc_strength`) = min по головам гейта (перцентиль значения среди окна прошлых событий − доля отсечения q)
— та же форма, что в анализе 12б (`_mx_p12b_preds.py`), > 0 ⇔ гейт пройден (с точностью до интерполяции квантиля).

MLExit v6 (бриф §14.1, 28.09.2026) — новые события с ОТДЕЛЬНЫМ путём кода (прежние ema_rev / px_* не меняются; регрессия: px_ema 20 =
px_slow, x_ema 5/20 = ema_rev бит-в-бит на ZEC e5/20). Средние — EMA(close, N) с фиксированным периодом в барах (не MA каркаса),
колонки `xc_ema_<N>` и `xc_xdir` (`add_columns`, только при событиях v6):
  px_ema N     — close пересёк EMA N против сделки (d·(close − EMA_N): на c−1 > 0, на c ≤ 0);
  x_ema a / b  — крест EMA a с EMA b против сделки (формула `cross_dir` каркаса по паре (a, b); a = 5 по брифу);
  confirm_bars k — как в v5: на всех закрытых барах c … c + k положение против сделки (спред ≤ 0), выход по открытию c + k + 1;
  confirm "slope" (только px_ema) — выход на первом закрытом баре t ≥ c, где цена всё ещё за EMA N с бара события c и
               d·(EMA_N[t] − EMA_N[t−3]) < 0; вернулась раньше — выхода нет, ждать следующего события;
  mfe_max_atr m — правило действует, только пока лучший ход с первого входа по закрытым барам сделки (high / low, в ATR сигнального
               бара входа) < m;
  soft "atr" | "be" (режим xexit) — на подтверждённом событии не выход, а подтяжка стопа через custom_stoploss (только затягивается):
               atr — стоп = close[t] − d·soft_atr·ATR[t] (t — бар подтверждения); be — стоп = цена первого входа, если close[t] лучше
               неё, иначе как atr; действует максимально защитный уровень по всем подтверждённым событиям сделки (без состояния);
  xexit_ml     — «сигнал модели» на событии v6: последний крест КАРКАСА (cross_dir) на барах [бар входа, c] — в обратную сторону
               и на нём сигнал гейта носителя (модель говорит только на крестах каркаса; «липкое» мнение до следующего креста).
               На x_ema = крест каркаса (ZEC 5/20) это ровно гейт на баре события c, как в v4–v5;
  placebo (К3 v6) — выход по открытию следующего бара у доли `share` закрытых баров сделки, где положение против сделки (цена за EMA N /
               спред a − b против), без подтверждения, детерминированно по (`seed`, время бара); тег `xc_exit_p`.
Теги v6: `xc_exit` (k = 0) / `xc_exit_conf` / `xc_exit_slope`; `xc_exit_ml` / `xc_exit_ml_conf` / `xc_exit_ml_slope`.

Проверка пользователя 02.10.2026 «подтверждение входа» (только прежние события, по умолчанию выключено — бит-в-бит):
  max_age W    — событие засчитывается, только если его бар c — один из первых W баров сделки: date[c] − open_date < W·ТФ (бар входа
               = бар 0). Смысл: обратный крест в первые W баров после входа — «обманное движение», сделку закрыть. Без confirm_bars;
  event tstop  — тайм-стоп без пересечений (контроль к max_age): на закрытии W-го бара сделки (date[c] = open_date + (W−1)·ТФ) цена
               не в плюсе к первому входу (d·(close − base) ≤ 0) → выход, тег `xc_tstop`; только mode xexit и max_age W ≥ 1.

⚠️ Механика бэктеста freqtrade 2026.8 (`backtesting.backtest_loop`): внутри свечи вход проверяется РАНЬШЕ выхода, а после закрытия
сделки пара до конца основной свечи пропускается — штатно перевернуться «на том же баре» нельзя. Переворот `flip` / `fc_*` / placebo
flip требует в конфиге `position_stacking: true` и `max_open_trades: 2`: на открытии t+1 вход в обратную сторону разрешается
(`confirm_entry`) ТОЛЬКО если у открытой сделки пары на этом шаге правило даёт переворот, затем `custom_exit` закрывает её на том же
открытии. Любой другой вход при открытой сделке запрещён — поведение контроля (один слот) сохраняется. Ставка фиксированная
(`stake_amount` 100) — второй слот на размер не влияет.
Без секции (или `mode` пустой) правило выключено — движки бит-в-бит прежние.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

EVENTS = ("ema_rev", "px_slow", "px_fast", "px_ema", "x_ema", "tstop")
EVENTS_V6 = ("px_ema", "x_ema")                 # MLExit v6: отдельный путь кода (`_v6_*`)
MODES = ("xexit", "xexit_ml", "flip", "flip_next", "fc_exit", "fc_hold", "placebo", "none")
ML_MODES = ("xexit_ml", "flip", "flip_next", "fc_exit", "fc_hold")
FLIP_TAGS = ("xc_flip", "xc_flip_p")
STRENGTH_COL = "xc_strength"
# MLExit v5: возобновление после выхода по кресту (тег входа) и теги выходов, после которых оно разрешено
RESUME_TAG = "xc_resume"
RESUME_FROM = ("xc_exit", "xc_exit_ml", "xc_exit_conf", "xc_exit_ml_conf")


def cfg_exit_cross(config: Optional[dict]) -> dict:
    """Нормализованная секция `macross.exit_cross`; пустой словарь — правило выключено."""
    c = ((config or {}).get("macross", {}) or {}).get("exit_cross", {}) or {}
    mode = str(c.get("mode", "") or "")
    if not mode:
        return {}
    if mode not in MODES:
        raise ValueError(f"macross.exit_cross.mode: ожидается {'|'.join(MODES)}, получено {mode!r}")
    event = str(c.get("event", "ema_rev"))
    if event not in EVENTS:
        raise ValueError(f"macross.exit_cross.event: ожидается {'|'.join(EVENTS)}, получено {event!r}")
    v6 = event in EVENTS_V6
    if mode in ML_MODES and event != "ema_rev" and not (v6 and mode == "xexit_ml"):
        raise ValueError(f"macross.exit_cross: режим {mode} определён только для event=ema_rev (v6 — только xexit_ml)")
    if v6 and mode not in ("xexit", "xexit_ml", "placebo"):
        raise ValueError(f"macross.exit_cross: события v6 — только xexit / xexit_ml / placebo, получено {mode}")
    pmode = str(c.get("pmode", "exit"))
    if mode == "placebo" and pmode not in ("exit", "flip"):
        raise ValueError(f"macross.exit_cross.pmode: exit|flip, получено {pmode!r}")
    if mode == "placebo" and pmode == "flip" and event != "ema_rev":
        raise ValueError("macross.exit_cross: placebo flip определён только для event=ema_rev")
    stacking = mode in ("flip", "fc_exit", "fc_hold") or (mode == "placebo" and pmode == "flip")
    if stacking and not (bool((config or {}).get("position_stacking")) and int((config or {}).get("max_open_trades", 1)) >= 2):
        raise ValueError(f"macross.exit_cross: режим {mode} требует position_stacking: true и max_open_trades: 2")
    # MLExit v5: подтверждение события k закрытыми барами и возобновление без гейта (docstring модуля)
    k = int(c.get("confirm_bars", 0) or 0)
    if k < 0 or (k > 0 and mode not in ("xexit", "xexit_ml")):
        raise ValueError(f"macross.exit_cross.confirm_bars: k ≥ 0, k > 0 только для xexit / xexit_ml, получено {k} при {mode}")
    rs = c.get("resume", "") or ""
    resume = -1 if str(rs) == "any" else int(rs or 0)
    if resume < -1 or (resume != 0 and (mode not in ("xexit", "xexit_ml", "none") or stacking)):
        raise ValueError(f"macross.exit_cross.resume: any|N>0 только для xexit / xexit_ml / none, получено {rs!r} при {mode}")
    if mode == "none" and resume == 0:
        raise ValueError("macross.exit_cross: mode none — только вместе с resume (регрессия)")
    # skip_entry_bar (проверка стенда, 27.09): событие только на барах ПОСЛЕ бара входа (date[t] > open_date) — как у L5
    # `exit_on_reverse_cross` базы; по умолчанию выкл. (событие допускается и на баре входа c+1)
    # проверка 02.10: окно первых W баров сделки и тайм-стоп (docstring модуля)
    w = int(c.get("max_age", 0) or 0)
    if w < 0 or (w and (k > 0 or v6)):
        raise ValueError(f"macross.exit_cross.max_age: W ≥ 0, только прежние события и без confirm_bars, получено {w}")
    if event == "tstop" and (w < 1 or mode != "xexit"):
        raise ValueError("macross.exit_cross: event tstop — только mode xexit и max_age ≥ 1")
    out = dict(event=event, mode=mode, pmode=pmode, seed=int(c.get("seed", 0)), share=float(c.get("share", 0.5)),
               skip_entry_bar=bool(c.get("skip_entry_bar", False)), confirm_bars=k, resume=resume, max_age=w)
    # MLExit v6 (бриф §14.1): ключи только для событий v6; для прежних событий — запрет (прежний путь кода не меняется)
    v6keys = ("n", "a", "b", "confirm", "mfe_max_atr", "soft", "soft_atr")
    if not v6:
        if any(c.get(x) not in (None, "", 0) for x in v6keys):
            raise ValueError(f"macross.exit_cross: ключи {v6keys} — только для событий {EVENTS_V6}")
        return out
    if resume:
        raise ValueError("macross.exit_cross: resume не определён для событий v6")
    n = int(c.get("n", 0) or 0)
    a, b = int(c.get("a", 5) or 5), int(c.get("b", 0) or 0)
    if event == "px_ema" and n < 2:
        raise ValueError(f"macross.exit_cross: px_ema требует n ≥ 2, получено {n}")
    if event == "x_ema" and not (2 <= a < b):
        raise ValueError(f"macross.exit_cross: x_ema требует 2 ≤ a < b, получено a={a} b={b}")
    confirm = str(c.get("confirm", "bars") or "bars")
    if confirm not in ("bars", "slope"):
        raise ValueError(f"macross.exit_cross.confirm: bars|slope, получено {confirm!r}")
    if confirm == "slope" and (event != "px_ema" or k > 0 or mode == "placebo"):
        raise ValueError("macross.exit_cross: confirm slope — только px_ema, без confirm_bars, не placebo")
    soft = str(c.get("soft", "") or "")
    if soft not in ("", "atr", "be") or (soft and mode != "xexit"):
        raise ValueError(f"macross.exit_cross.soft: atr|be только при mode xexit, получено {soft!r} при {mode}")
    if mode == "placebo" and (k > 0 or pmode != "exit"):
        raise ValueError("macross.exit_cross: placebo v6 — без подтверждения, pmode exit")
    out.update(v6=True, n=n, a=a, b=b, confirm=confirm, mfe_max_atr=float(c.get("mfe_max_atr", 0.0) or 0.0),
               soft=soft, soft_atr=float(c.get("soft_atr", 1.0) or 1.0))
    return out


def _u(seed: int, when: datetime) -> float:
    """Детерминированное равномерное число [0, 1) по (сид, время бара события)."""
    h = hashlib.md5(f"{seed}|{pd.Timestamp(when).isoformat()}".encode()).hexdigest()
    return int(h[:15], 16) / float(16 ** 15)


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def add_strength(df: DataFrame, config: dict, heads: list[str], mask_do_predict: bool, window: int,
                 min_events: int) -> DataFrame:
    """Колонка `xc_strength` на барах крестов: min по головам гейта (перцентиль среди окна прошлых событий − q)."""
    mc = (config or {}).get("macross", {}) or {}
    gate = str(mc.get("gate", "and2"))
    q1, q2 = float(mc.get("pred_quantile", 0.5)), float(mc.get("pred_quantile_2", 0.5))
    cols = [f"&-{h}" for h in heads]
    if gate == "score" and "pred_score" in df.columns:
        spec = [("pred_score", q1)]
    elif gate in ("and_up", "and2") and len(cols) >= 2:
        spec = [(cols[0], q1), (cols[1], q2)]
    else:
        spec = [(cols[0], q1)]
    is_ev = df["cross_dir"] != 0
    if mask_do_predict and "do_predict" in df.columns:
        is_ev &= df["do_predict"].astype(bool)
    idx = df.index[is_ev]
    out = np.full(len(idx), np.inf)
    for col, q in spec:
        v = df.loc[idx, col].to_numpy(float)
        rk = np.full(len(v), np.nan)
        for k in range(len(v)):
            w = v[max(0, k - window):k]
            w = w[np.isfinite(w)]
            if len(w) >= min_events and np.isfinite(v[k]):
                rk[k] = float(np.mean(w < v[k]))
        out = np.minimum(out, rk - q)
    df[STRENGTH_COL] = np.nan
    df.loc[idx, STRENGTH_COL] = np.where(np.isfinite(out), out, np.nan)
    return df


def add_entry_signals(df: DataFrame, cfg: dict) -> DataFrame:
    """Дополнительные сигналы входа для переворота (вне переворота их вход запрещает `confirm_entry`):
    flip_next — сигнал креста t переносится на t+1 (тег `xc_flipn`), placebo flip — сигнал на крестах без сигнала (`xc_flip_p`)."""
    if not cfg or cfg["mode"] not in ("flip_next", "placebo") or (cfg["mode"] == "placebo" and cfg["pmode"] != "flip"):
        return df
    for c in ("enter_long", "enter_short"):
        if c not in df.columns:
            df[c] = 0
    if "enter_tag" not in df.columns:
        df["enter_tag"] = None
    el, es = df["enter_long"].fillna(0).to_numpy(float), df["enter_short"].fillna(0).to_numpy(float)
    free = (el != 1) & (es != 1)
    ok = df["atr"].notna().to_numpy() & (df["atr"].fillna(0).to_numpy(float) > 0)
    if "do_predict" in df.columns:
        ok &= df["do_predict"].fillna(0).astype(bool).to_numpy()
    if cfg["mode"] == "flip_next":
        prev_l = np.r_[False, el[:-1] == 1]
        prev_s = np.r_[False, es[:-1] == 1]
        cd_prev = np.r_[0.0, df["cross_dir"].to_numpy(float)[:-1]]
        lm = free & prev_l & (cd_prev > 0)
        sm = free & prev_s & (cd_prev < 0)
        df.loc[lm, ["enter_long", "enter_tag"]] = (1, "xc_flipn")
        df.loc[sm, ["enter_short", "enter_tag"]] = (1, "xc_flipn")
    else:
        cd = df["cross_dir"].to_numpy(float)
        df.loc[free & ok & (cd > 0), ["enter_long", "enter_tag"]] = (1, "xc_flip_p")
        df.loc[free & ok & (cd < 0), ["enter_short", "enter_tag"]] = (1, "xc_flip_p")
    return df


def add_resume_signals(df: DataFrame, cfg: dict, long_ok: pd.Series, short_ok: pd.Series) -> DataFrame:
    """MLExit v5: сигнал `xc_resume` на КАЖДОМ кресте без сигнала гейта (направление = крест), если крест проходит фильтры
    входа (маски long_ok / short_ok — всё, кроме предсказания). Вне возобновления вход по нему запрещает `confirm_entry`."""
    if not cfg or not cfg.get("resume"):
        return df
    for c in ("enter_long", "enter_short"):
        if c not in df.columns:
            df[c] = 0
    if "enter_tag" not in df.columns:
        df["enter_tag"] = None
    el, es = df["enter_long"].fillna(0).to_numpy(float), df["enter_short"].fillna(0).to_numpy(float)
    free = (el != 1) & (es != 1)
    cd = df["cross_dir"].to_numpy(float)
    lo = np.asarray(long_ok, dtype=bool)
    so = np.asarray(short_ok, dtype=bool)
    df.loc[free & lo & (cd > 0), ["enter_long", "enter_tag"]] = (1, RESUME_TAG)
    df.loc[free & so & (cd < 0), ["enter_short", "enter_tag"]] = (1, RESUME_TAG)
    return df


def _opp_signal(b: pd.Series, d: float) -> bool:
    """Сигнал гейта носителя в обратную сторону на баре (сигналы возобновления `xc_resume` — не сигнал гейта)."""
    return _num(b.get("enter_short" if d > 0 else "enter_long")) == 1.0 and b.get("enter_tag") != RESUME_TAG


def _event(b1: pd.Series, b0: pd.Series, d: float, event: str) -> bool:
    if event == "ema_rev":
        return _num(b1["cross_dir"]) == -d
    col = "ema_short" if event == "px_fast" else "ema_long"
    p0 = d * (_num(b0["close"]) - _num(b0[col]))
    p1 = d * (_num(b1["close"]) - _num(b1[col]))
    return bool(np.isfinite(p0) and np.isfinite(p1) and p0 > 0 and p1 <= 0)


def _entry_strength(df: DataFrame, open_date: datetime, d: float, tf: timedelta) -> float:
    """Сила на кресте входа текущей сделки: последний крест в сторону d с date ≤ open_date − ТФ."""
    if STRENGTH_COL not in df.columns:
        return float("nan")
    rows = df[(df["date"] <= open_date - tf) & (df["cross_dir"] == d)]
    return _num(rows[STRENGTH_COL].iloc[-1]) if len(rows) else float("nan")


def ema_col(n: int) -> str:
    """Колонка EMA(close, n) события v6."""
    return f"xc_ema_{int(n)}"


def add_columns(df: DataFrame, cfg: dict) -> DataFrame:
    """MLExit v6: колонки EMA N (px_ema) / EMA a, EMA b и направление их креста `xc_xdir` (x_ema) — те же функции, что у каркаса
    (`signals._ma_cross_core`), поэтому на ZEC e5/20 значения совпадают с `ema_short` / `ema_long` / `cross_dir` бит-в-бит.
    Без событий v6 датафрейм не меняется."""
    if not cfg or not cfg.get("v6") or df is None or df.empty:
        return df
    from signals._ma_cross_core import cross_dir as _cross_dir, moving_average as _ma
    if cfg["event"] == "px_ema":
        df[ema_col(cfg["n"])] = _ma(df["close"], cfg["n"], "ema")
    else:
        df[ema_col(cfg["a"])] = _ma(df["close"], cfg["a"], "ema")
        df[ema_col(cfg["b"])] = _ma(df["close"], cfg["b"], "ema")
        df["xc_xdir"] = _cross_dir(df, cfg["a"], cfg["b"], "ema")
    return df


def _v6_bounds(df: DataFrame, open_date: datetime, current_time: datetime, tf: timedelta, cfg: dict) -> tuple[int, int]:
    """(i0, i): i0 — первый бар, на котором допустимо событие (date ≥ open_date; > при skip_entry_bar), i — последний закрытый бар
    (date ≤ current_time − ТФ). Датафрейм отсортирован по date."""
    dates = df["date"]
    i = int(dates.searchsorted(pd.Timestamp(current_time - tf), side="right")) - 1
    i0 = int(dates.searchsorted(pd.Timestamp(open_date), side="right" if cfg.get("skip_entry_bar") else "left"))
    return i0, i


def _v6_spread(df: DataFrame, lo: int, hi: int, d: float, cfg: dict) -> np.ndarray:
    """d·(close − EMA_N) (px_ema) или d·(EMA_a − EMA_b) (x_ema) на барах lo … hi; ≤ 0 — положение против сделки."""
    s = slice(lo, hi + 1)
    if cfg["event"] == "px_ema":
        return d * (df["close"].to_numpy(float)[s] - df[ema_col(cfg["n"])].to_numpy(float)[s])
    return d * (df[ema_col(cfg["a"])].to_numpy(float)[s] - df[ema_col(cfg["b"])].to_numpy(float)[s])


def _v6_event(df: DataFrame, c: int, d: float, cfg: dict) -> bool:
    """Событие v6 на баре c (c ≥ 1)."""
    if c < 1:
        return False
    if cfg["event"] == "x_ema":
        return _num(df["xc_xdir"].iat[c]) == -d
    p0, p1 = _v6_spread(df, c - 1, c, d, cfg)
    return bool(np.isfinite(p0) and np.isfinite(p1) and p0 > 0 and p1 <= 0)


def _v6_fire(df: DataFrame, i: int, i0: int, d: float, cfg: dict) -> int:
    """Бар события c, если правило (событие + подтверждение) срабатывает решением по close[i] (выход — открытие i + 1); иначе −1."""
    if i < i0 or i < 1:
        return -1
    if cfg["confirm"] == "slope":
        sp = _v6_spread(df, i0 - 1 if i0 >= 1 else 0, i, d, cfg)
        off = (i0 - 1) if i0 >= 1 else 0
        if not (np.isfinite(sp[i - off]) and sp[i - off] <= 0):
            return -1
        c = i
        while c - 1 >= i0 and np.isfinite(sp[c - 1 - off]) and sp[c - 1 - off] <= 0:
            c -= 1
        if not _v6_event(df, c, d, cfg) or i < 3:
            return -1
        e = df[ema_col(cfg["n"])].to_numpy(float)
        slope = d * (e[i] - e[i - 3])
        return c if (np.isfinite(slope) and slope < 0) else -1
    k = int(cfg.get("confirm_bars", 0))
    c = i - k
    if c < i0 or not _v6_event(df, c, d, cfg):
        return -1
    sp = _v6_spread(df, c, i, d, cfg)
    return c if (np.all(np.isfinite(sp)) and np.all(sp <= 0)) else -1


def _v6_phase_ok(df: DataFrame, i0: int, i: int, d: float, cfg: dict, base: float, atr_entry: float) -> bool:
    """Фаза сделки: лучший ход с первого входа по закрытым барам i0 … i (в ATR сигнального бара) < mfe_max_atr; без ключа — True."""
    m = float(cfg.get("mfe_max_atr", 0.0))
    if m <= 0:
        return True
    if not (np.isfinite(_num(base)) and np.isfinite(_num(atr_entry)) and atr_entry > 0) or i < i0:
        return False
    s = slice(i0, i + 1)
    peak = np.nanmax(df["high"].to_numpy(float)[s]) if d > 0 else np.nanmin(df["low"].to_numpy(float)[s])
    return bool(d * (peak - base) / atr_entry < m)


def _v6_model_signal(df: DataFrame, c: int, i0: int, d: float) -> bool:
    """Сигнал модели на событии v6: последний крест каркаса на барах [i0, c] — против сделки и с сигналом гейта (docstring модуля)."""
    cd = df["cross_dir"].to_numpy(float)
    for j in range(c, i0 - 1, -1):
        if cd[j] != 0:
            return bool(cd[j] == -d and _opp_signal(df.iloc[j], d))
    return False


def _v6_exit(df: DataFrame, open_date: datetime, current_time: datetime, is_short: bool, tf: timedelta, cfg: dict,
             base: float, atr_entry: float) -> Optional[str]:
    """Тег выхода по правилу v6 на этом шаге (решение по последнему закрытому бару)."""
    if cfg.get("soft"):
        return None                                  # мягкий режим: выход делает стоп (custom_stoploss → soft_stop)
    i0, i = _v6_bounds(df, open_date, current_time, tf, cfg)
    d = -1.0 if is_short else 1.0
    if i < max(i0, 1):
        return None
    if cfg["mode"] == "placebo":
        sp = _v6_spread(df, i, i, d, cfg)[0]
        if np.isfinite(sp) and sp <= 0 and _v6_phase_ok(df, i0, i, d, cfg, base, atr_entry) \
                and _u(cfg["seed"], df["date"].iat[i]) < cfg["share"]:
            return "xc_exit_p"
        return None
    c = _v6_fire(df, i, i0, d, cfg)
    if c < 0 or not _v6_phase_ok(df, i0, i, d, cfg, base, atr_entry):
        return None
    sfx = "_slope" if cfg["confirm"] == "slope" else ("_conf" if int(cfg.get("confirm_bars", 0)) > 0 else "")
    if cfg["mode"] == "xexit":
        return "xc_exit" + sfx
    return ("xc_exit_ml" + sfx) if _v6_model_signal(df, c, i0, d) else None


def soft_stop(df: Optional[DataFrame], open_date: datetime, current_time: datetime, is_short: bool, tf_sec: int, cfg: dict,
              base: float, atr_entry: float) -> Optional[float]:
    """MLExit v6, мягкий выход: самый защитный уровень стопа по всем подтверждённым событиям сделки на закрытых барах (None — нет).
    Движок берёт более тесный из (свой стоп, этот уровень); без `soft` — None."""
    if not cfg or not cfg.get("soft") or df is None or df.empty:
        return None
    tf = timedelta(seconds=tf_sec)
    i0, i = _v6_bounds(df, open_date, current_time, tf, cfg)
    d = -1.0 if is_short else 1.0
    close, atr = df["close"].to_numpy(float), df["atr"].to_numpy(float)
    best = None
    for t in range(max(i0, 1), i + 1):
        if _v6_fire(df, t, i0, d, cfg) < 0 or not _v6_phase_ok(df, i0, t, d, cfg, base, atr_entry):
            continue
        if not (np.isfinite(close[t]) and np.isfinite(atr[t]) and atr[t] > 0):
            continue
        lvl = close[t] - d * cfg["soft_atr"] * atr[t]
        if cfg["soft"] == "be" and np.isfinite(_num(base)) and d * (close[t] - base) > 0:
            lvl = float(base)
        best = lvl if best is None or d * (lvl - best) > 0 else best
    return best


def soft_gap(df: Optional[DataFrame], open_date: datetime, current_time: datetime, is_short: bool, tf_sec: int, cfg: dict,
             base: float, atr_entry: float, current_rate: float) -> Optional[str]:
    """Мягкий уровень уже пройден текущей ценой (в бэктесте — открытие свечи): выход по ней (тег `xc_soft_gap`), а не по уровню —
    иначе бэктест исполнил бы стоп выше открытия (оптимистично). None — уровня нет или цена по сторону сделки."""
    lvl = soft_stop(df, open_date, current_time, is_short, tf_sec, cfg, base, atr_entry)
    if lvl is None:
        return None
    d = -1.0 if is_short else 1.0
    return "xc_soft_gap" if d * (float(current_rate) - lvl) <= 0 else None


def exit_signal(df: Optional[DataFrame], open_date: datetime, current_time: datetime, is_short: bool, tf_sec: int,
                cfg: dict, base: float = float("nan"), atr_entry: float = float("nan")) -> Optional[str]:
    """Тег выхода по правилу на этом шаге (None — правило молчит). Тейк проверяется движком раньше.
    base / atr_entry (цена первого входа, ATR сигнального бара) нужны только событиям v6 (фаза сделки)."""
    if not cfg or df is None or df.empty or cfg["mode"] == "none":
        return None
    if cfg.get("v6"):
        return _v6_exit(df, open_date, current_time, is_short, timedelta(seconds=tf_sec), cfg, base, atr_entry)
    tf = timedelta(seconds=tf_sec)
    closed = df[df["date"] <= current_time - tf]
    k = int(cfg.get("confirm_bars", 0))
    if len(closed) < 2 + k:
        return None
    # b1 — бар события c (при k = 0 — последний закрытый бар, как прежде); подтверждение — бары c … c + k
    b1, b0 = closed.iloc[-1 - k], closed.iloc[-2 - k]
    if b1["date"] < open_date or (cfg.get("skip_entry_bar") and b1["date"] <= open_date):
        return None
    d = -1.0 if is_short else 1.0
    w = int(cfg.get("max_age", 0) or 0)
    if w and pd.Timestamp(b1["date"]) - pd.Timestamp(open_date) >= w * tf:
        return None                                  # проверка 02.10: событие вне первых W баров сделки
    if cfg["event"] == "tstop":
        if pd.Timestamp(b1["date"]) != pd.Timestamp(open_date) + (w - 1) * tf:
            return None
        ref = _num(base)
        if not np.isfinite(ref):
            row = df[df["date"] == open_date]
            ref = _num(row["open"].iloc[0]) if len(row) else float("nan")
        return "xc_tstop" if np.isfinite(ref) and d * (_num(b1["close"]) - ref) <= 0 else None
    if not _event(b1, b0, d, cfg["event"]):
        return None
    if k > 0:
        # MLExit v5: спред против сделки на всех барах c … c + k (цена не вернулась за EMA)
        ev = cfg["event"]
        a, b = ("ema_short", "ema_long") if ev == "ema_rev" else ("close", "ema_short" if ev == "px_fast" else "ema_long")
        seg = closed.iloc[-1 - k:]
        sp = d * (seg[a].to_numpy(float) - seg[b].to_numpy(float))
        if not (np.all(np.isfinite(sp)) and np.all(sp <= 0)):
            return None
    sfx = "_conf" if k > 0 else ""
    mode = cfg["mode"]
    if mode == "xexit":
        return "xc_exit" + sfx
    if mode == "placebo":
        if _u(cfg["seed"], b1["date"]) >= cfg["share"]:
            return None
        return "xc_flip_p" if cfg["pmode"] == "flip" else "xc_exit_p"
    opp = _opp_signal(b1, d)
    if not opp:
        return None
    if mode == "xexit_ml":
        return "xc_exit_ml" + sfx
    if mode == "flip":
        return "xc_flip"
    if mode == "flip_next":
        return "xc_flipn"
    s_rev, s_ent = _num(b1.get(STRENGTH_COL)), _entry_strength(df, open_date, d, tf)
    if np.isfinite(s_rev) and np.isfinite(s_ent) and s_rev > s_ent:
        return "xc_flip"
    return "xc_exit_ml" if mode == "fc_exit" else None


def confirm_entry(df: Optional[DataFrame], open_trades: list, closed_trades: list, current_time: datetime, side: str,
                  entry_tag: Optional[str], tf_sec: int, cfg: dict) -> Optional[bool]:
    """Решение по входу: True / False — окончательно (переворот), None — обычные проверки движка.
    open_trades / closed_trades — сделки пары (freqtrade Trade), side — "long" | "short"."""
    if not cfg:
        return None
    tf = timedelta(seconds=tf_sec)
    if open_trades:
        # вход при открытой сделке возможен только в режимах со стекингом и только как переворот этой сделки
        t = open_trades[0]
        want_short = side == "short"
        if len(open_trades) != 1 or bool(t.is_short) == want_short:
            return False
        # начало бара входа, не сырое время исполнения (сверка live↔bt 23.10.2026, П1)
        tag = exit_signal(df, pd.Timestamp(t.open_date_utc).floor(pd.Timedelta(tf)), current_time, bool(t.is_short), tf_sec, cfg)
        return tag in FLIP_TAGS
    if entry_tag == "xc_flipn":
        last = max(closed_trades, key=lambda x: x.close_date_utc or x.open_date_utc, default=None)
        return bool(last is not None and getattr(last, "exit_reason", None) == "xc_flipn"
                    and last.close_date_utc is not None and last.close_date_utc >= current_time - tf
                    and bool(last.is_short) != (side == "short"))
    if entry_tag == "xc_flip_p":
        return False
    if entry_tag == RESUME_TAG:
        return _resume_ok(df, closed_trades, current_time, side, tf, cfg)
    return None


def _resume_ok(df: Optional[DataFrame], closed_trades: list, current_time: datetime, side: str, tf: timedelta,
               cfg: dict) -> Optional[bool]:
    """MLExit v5: вход `xc_resume` — False (запрет) или None (разрешён, дальше обычные проверки движка: запрет входа на баре
    выхода и т.д.). Условия: последняя закрытая сделка пары вышла по правилу креста (RESUME_FROM) в ту же сторону; бар сигнала —
    ПЕРВЫЙ крест с даты бара выхода и он в сторону закрытой сделки; при лимите N — бар креста < бар выхода + N·ТФ."""
    if not cfg.get("resume") or df is None or df.empty:
        return False
    last = max(closed_trades, key=lambda x: x.close_date_utc or x.open_date_utc, default=None)
    if last is None or last.close_date_utc is None or getattr(last, "exit_reason", None) not in RESUME_FROM:
        return False
    if bool(last.is_short) != (side == "short"):
        return False
    d = -1.0 if side == "short" else 1.0
    exit_bar = pd.Timestamp(last.close_date_utc).floor(pd.Timedelta(tf))
    sig_bar = pd.Timestamp(current_time).floor(pd.Timedelta(tf)) - tf
    if sig_bar < exit_bar or (cfg["resume"] > 0 and sig_bar >= exit_bar + cfg["resume"] * tf):
        return False
    w = df[(df["date"] >= exit_bar) & (df["date"] <= sig_bar) & (df["cross_dir"] != 0)]
    if len(w) == 0 or w["date"].iloc[0] != sig_bar or _num(w["cross_dir"].iloc[0]) != d:
        return False
    return None
