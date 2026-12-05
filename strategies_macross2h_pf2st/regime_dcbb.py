"""
Фильтр тренд / флэт «Дончиан + Боллинджер» (фабрика ZEC_Regime, бриф `MACross2h_ZEC_RegimeFilter_2026-10.md` §2, 06.10.2026).

Гипотеза пользователя (дословно): «Самый точный способ определить флэт — объединить Дончиан и Боллинджер с одинаковым периодом
(например, 20). Признак железного флэта: полосы Боллинджера полностью заходят внутрь канала Дончиана, а обе средние линии практически
сливаются в одну горизонтальную линию (сжатие волатильности); торговать внутри такого канала опасно».

Определения (один период N для обоих индикаторов; все величины — по бару t включительно, только прошлое):
  Боллинджер: bb_mid = SMA(close, N), bb_up / bb_lo = bb_mid ± 2.0·std(close, N) (ddof 0);
  Дончиан:    dc_up = max(high, N), dc_lo = min(low, N) (последние N баров, включая t), dc_mid = (dc_up + dc_lo) / 2;
  (a) полосы внутри канала: bb_up ≤ dc_up И bb_lo ≥ dc_lo;
  (b) средние сливаются:   |bb_mid − dc_mid| ≤ τ·ATR14[t];
  (c) линия горизонтальна: |bb_mid[t] − bb_mid[t−5]| ≤ τ·ATR14[t] И |dc_mid[t] − dc_mid[t−5]| ≤ τ·ATR14[t].
  `iron`   = (a) И (b) И (c) — дословная форма;  `inside` = только (a) — мягкая форма;
  `ratio`  = (bb_up − bb_lo) / (dc_up − dc_lo) ≤ ρ — аналог «степень сжатия» (отдельный вариант, не вместо);
  `placebo` — случайный флаг доли `share` баров, детерминированно по (`seed`, дата бара) — контроль фазы 4 (К3).
  NaN (нет истории окна / ATR) — не флэт. Тренд = не флэт.

Применения (`use`):
  entry_veto           — нет входа, если флэт на баре сигнала c;
  entry_veto_recent    — нет входа, если флэт был на любом из баров c−L … c (L = 6);
  entry_require_recent — обратная гипотеза (контроль): вход только если флэт был на c−L … c («пробой из сжатия»);
  exit_flat            — в открытой сделке флэт k закрытых баров подряд после бара входа → выход по открытию следующего бара
                         (тег `rg_exit`); стоп / тейк / тайм-барьер на месте;
  size_flat            — стейк × m, если флэт на баре сигнала (после сайзинга «нед. тренд», вне его клипа [0.25, 2.0]).

Ключи — секция `macross.regime_dcbb` конфига: одно правило {"def": iron|inside|ratio|placebo, "n": N, "tau": τ, "rho": ρ,
"use": …, "L": 6, "k": 1, "m": 0.5, "seed": 0, "share": p} либо СПИСОК правил (сочетание «вето + выход», фаза 3: входные маски
перемножаются, выход — по первому сработавшему, множители стейка перемножаются). Без секции (или `def` пустой) — фильтр
выключен, движок бит-в-бит прежний.

⚠️ Закрытые бары: в бэктесте с `--timeframe-detail` датафрейм ТФ стратегии содержит незакрытую свечу — в выходе и сайзинге
закрытыми считаются только бары с `date ≤ current_time − ТФ` (урок `exit_maturn.py`). Вход — стандартный путь freqtrade:
сигнал на закрытом баре c, исполнение по открытию c+1.

Поправка v2 (бриф §9, 07.10.2026) — определение `pocket` («неделя нейтральна ∧ дневное топтание») и его применения:
  дневное топтание: |close_1d[d] − close_1d[d−5]| < θ·ATR14_1d[d] на последнем закрытом дне d (дневной ряд — ресэмпл ТФ стратегии
    в 1D, метка = начало дня, день закрыт в 00:00 следующего; #20 — без `get_pair_dataframe`); возраст — дней топтания подряд;
  неделя (`weekly`): `stake_neutral` — слой сайзинга «нед. тренд» ×1 (колонка `wtrend` NaN; дословно бриф §9.1),
    `ema` — |close_1w − EMA20_1w| ≤ 0.5·ATR14_1w последней закрытой недели (пн–вс), `down` — слой ×0.5 (wtrend ≤ 0),
    `none` — без недельного условия;
  карман на баре t = возраст топтания ≥ age ∧ неделя; момент решения — закрытие бара t (date + ТФ).
  Применения: size_pocket (стейк × m на баре сигнала в кармане), tp_pocket (тейк сделки из кармана = T ATR вместо tp_mult;
  стоп / барьер на месте), intra_pocket (интра сделки из кармана: откат pb / цель tg либо выключена `off`), size_move
  (обратный контроль: стейк × m, если на последнем закрытом дне ход за 5 дней ≥ θ ATR — вне кармана). Признак кармана
  сделки фиксируется по бару сигнала в `trade.custom_data` (`rg_pk_<i>`) при первом обращении после входа.
  Ключи: {"def": "pocket", "theta": θ, "age": a, "weekly": …, "use": …, "m": …, "T": …, "pb": …, "tg": …, "off": bool}.

Поправка v5 (бриф §12.1, §12.3, 07.10.2026) — режим «дневной флэт» `dflat` и модификации конструкции по режиму:
  rngN = (max high_1d − min low_1d за N дней, включая день d) / ATR14_1d[d] (дневной ряд — ресэмпл ТФ стратегии, #20); флэт — rngN ≤ r
    на последнем закрытом дне (момент решения — закрытие бара t);
  `region`: `flat` — флэт; `after_short` — фаза «после короткого» (флэт короче 14 дней закончился ≤ 7 дней назад; фаза 0d, бриф §12.1);
  `mode`: `in` — в режиме, `out` — вне режима (обратный контроль), `always` — всегда (безусловный контроль);
  `trigger`: `at_entry` — режим на баре сигнала, модификация на всю сделку (признак — `trade.custom_data` `rg_pk_<i>`);
    `dynamic` — режим по каждому закрытому бару от бара сигнала: включился → модификация с закрытия этого бара и до конца сделки
    (момент — `rg_dy_<i>`); тейк пересчитывается от цены первого входа, интра — для доливов после включения (цель — у долива,
    открытого после включения), стейк — только `at_entry`.
  Применения: tp_dflat (тейк T ATR вместо tp_mult; стоп / барьер на месте), intra_dflat (откат pb / цель tg либо выключена `off`),
  size_dflat (стейк × m на баре сигнала).
  Ключи: {"def": "dflat", "n": N, "r": r, "region": flat|after_short, "mode": in|out|always, "trigger": at_entry|dynamic,
  "use": …, "T": …, "pb": …, "tg": …, "off": bool, "m": …, "lag": d}.
  Плацебо К3 (бриф §12.3): `lag` d > 0 — флаг режима берётся с дня на d дней раньше последнего закрытого (тот же режим, сдвинутый в прошлое:
  доля баров и длины участков сохраняются, связь с текущим рынком разрушена; только прошлое). lag 0 — режим без сдвига.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

DEFS = ("iron", "inside", "ratio", "placebo", "pocket", "dflat")
POCKET_USES = ("size_pocket", "tp_pocket", "intra_pocket", "size_move")
DFLAT_USES = ("tp_dflat", "intra_dflat", "size_dflat")          # v5 (бриф §12.3)
USES = ("entry_veto", "entry_veto_recent", "entry_require_recent", "exit_flat", "size_flat") + POCKET_USES + DFLAT_USES
ENTRY_USES = ("entry_veto", "entry_veto_recent", "entry_require_recent")
SIZE_USES = ("size_flat", "size_pocket", "size_move", "size_dflat")
TP_USES = ("tp_pocket", "tp_dflat")
WEEKLY = ("stake_neutral", "ema", "down", "none")
REGIONS = ("flat", "after_short")
MODES = ("in", "out", "always")
TRIGGERS = ("at_entry", "dynamic")
FLAT_LONG = 14                 # v5: флэт ≥ 14 дней — «длинный» (фаза «пробой из длинного»; короче — «после короткого»)
FLAT_AFTER = 7                 # v5: «после …» — конец флэта не далее 7 дней назад
PH_AFTER_SHORT = 4             # v5: код фазы «после короткого» (0 глубоко ≥ 14, 1 флэт 7–13, 2 вход 1–6, 3 пробой, 4, 5 давно вне)
EXIT_TAG = "rg_exit"
SLOPE_LAG = 5                  # (c): горизонтальность средних — сдвиг 5 баров (бриф §2.1)
BB_K = 2.0                     # ширина полос Боллинджера, σ
CHOP_LAG = 5                   # v2: ход дневного close за 5 дней (бриф §9.1)
ATR_N = 14                     # v2: ATR14 дневной / недельный (Уайлдер, как в диагностике §8)
EMA_W = 20                     # v2: EMA20 недельных закрытий (неделя `ema`)
EMA_TOL = 0.5                  # v2: |close_1w − EMA20_1w| ≤ 0.5·ATR_1w
WTREND_COL = "wtrend"          # колонка слоя «нед. тренд» (`vol_state.add_wtrend`)


def flat_col(i: int) -> str:
    """Колонка флага флэта правила i на баре t (bool)."""
    return f"rg_flat_{i}"


def recent_col(i: int) -> str:
    """Колонка «флэт был на любом из баров t−L … t» правила i (bool)."""
    return f"rg_flat_recent_{i}"


def _norm(c: dict, i: int) -> dict:
    """Нормализация одного правила секции."""
    d = str(c.get("def", "") or "")
    if d not in DEFS:
        raise ValueError(f"macross.regime_dcbb[{i}].def: ожидается {'|'.join(DEFS)}, получено {d!r}")
    use = str(c.get("use", "") or "")
    if use not in USES:
        raise ValueError(f"macross.regime_dcbb[{i}].use: ожидается {'|'.join(USES)}, получено {use!r}")
    out = dict(i=i, def_=d, n=int(c.get("n", 20)), tau=float(c.get("tau", 0.5)), rho=float(c.get("rho", 0.7)), use=use,
               L=int(c.get("L", 6)), k=int(c.get("k", 1)), m=float(c.get("m", 0.5)), seed=int(c.get("seed", 0)),
               share=float(c.get("share", 0.0)),
               # v2 (бриф §9): карман
               theta=float(c.get("theta", 1.0)), age=int(c.get("age", 3)), weekly=str(c.get("weekly", "stake_neutral")),
               T=float(c.get("T", 0.0)), pb=float(c.get("pb", 0.0)), tg=float(c.get("tg", 0.0)), off=bool(c.get("off", False)),
               # v5 (бриф §12): дневной флэт
               r=float(c.get("r", 3.5)), region=str(c.get("region", "flat")), mode=str(c.get("mode", "in")),
               trigger=str(c.get("trigger", "at_entry")), lag=int(c.get("lag", 0)))
    if out["n"] < 2 or out["L"] < 0 or out["k"] < 1 or out["m"] <= 0:
        raise ValueError(f"macross.regime_dcbb[{i}]: недопустимые параметры {out}")
    if (d == "pocket") != (use in POCKET_USES):
        raise ValueError(f"macross.regime_dcbb[{i}]: применения {POCKET_USES} — только с def pocket, и наоборот (получено {d} / {use})")
    if (d == "dflat") != (use in DFLAT_USES):
        raise ValueError(f"macross.regime_dcbb[{i}]: применения {DFLAT_USES} — только с def dflat, и наоборот (получено {d} / {use})")
    if d == "dflat":
        if (out["region"] not in REGIONS or out["mode"] not in MODES or out["trigger"] not in TRIGGERS or out["r"] <= 0
                or out["lag"] < 0):
            raise ValueError(f"macross.regime_dcbb[{i}]: dflat — region {'|'.join(REGIONS)}, mode {'|'.join(MODES)}, "
                             f"trigger {'|'.join(TRIGGERS)}, r > 0 (получено {out})")
        if use == "size_dflat" and out["trigger"] != "at_entry":
            raise ValueError(f"macross.regime_dcbb[{i}]: size_dflat — только trigger at_entry (стейк по ходу сделки не меняется)")
        if use == "tp_dflat" and out["T"] <= 0:
            raise ValueError(f"macross.regime_dcbb[{i}]: tp_dflat требует T > 0")
        if use == "intra_dflat" and not out["off"] and (out["pb"] <= 0 or out["tg"] <= 0):
            raise ValueError(f"macross.regime_dcbb[{i}]: intra_dflat требует pb > 0 и tg > 0 либо off")
    if d == "pocket":
        if out["weekly"] not in WEEKLY or out["theta"] <= 0 or out["age"] < 1:
            raise ValueError(f"macross.regime_dcbb[{i}]: карман — weekly {'|'.join(WEEKLY)}, theta > 0, age ≥ 1 (получено {out})")
        if use == "tp_pocket" and out["T"] <= 0:
            raise ValueError(f"macross.regime_dcbb[{i}]: tp_pocket требует T > 0")
        if use == "intra_pocket" and not out["off"] and (out["pb"] <= 0 or out["tg"] <= 0):
            raise ValueError(f"macross.regime_dcbb[{i}]: intra_pocket требует pb > 0 и tg > 0 либо off")
    return out


def label(r: dict) -> str:
    """Краткая подпись правила для лога."""
    if r["def_"] == "pocket":
        return f"pocket θ{r['theta']} age{r['age']} {r['weekly']} {r['use']}"
    if r["def_"] == "dflat":
        return (f"dflat n{r['n']} r{r['r']} {r['region']} {r['mode']} {r['trigger']} {r['use']}"
                + (f" lag{r['lag']}" if r.get("lag") else ""))
    return f"{r['def_']} n{r['n']} {r['use']}"


def cfg_regime_dcbb(config: Optional[dict]) -> list[dict]:
    """Нормализованные правила секции `macross.regime_dcbb`; пустой список — фильтр выключен."""
    c = ((config or {}).get("macross", {}) or {}).get("regime_dcbb", {}) or {}
    items = c if isinstance(c, list) else [c]
    items = [x for x in items if x and str(x.get("def", "") or "")]
    return [_norm(x, i) for i, x in enumerate(items)]


def has_use(rules: list[dict], use: str) -> bool:
    """Есть ли среди правил применение use."""
    return any(r["use"] == use for r in rules or [])


def has_any(rules: list[dict], uses: tuple) -> bool:
    """Есть ли среди правил хотя бы одно из применений uses."""
    return any(r["use"] in uses for r in rules or [])


def components(df: DataFrame, n: int) -> DataFrame:
    """Полосы Боллинджера и канал Дончиана периода n (по бару t включительно)."""
    close = df["close"].astype(float)
    bb_mid = close.rolling(n, min_periods=n).mean()
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    dc_up = df["high"].astype(float).rolling(n, min_periods=n).max()
    dc_lo = df["low"].astype(float).rolling(n, min_periods=n).min()
    return DataFrame({"bb_mid": bb_mid, "bb_up": bb_mid + BB_K * sd, "bb_lo": bb_mid - BB_K * sd,
                      "dc_up": dc_up, "dc_lo": dc_lo, "dc_mid": (dc_up + dc_lo) / 2.0}, index=df.index)


def _u_dates(seed: int, dates: pd.Series) -> np.ndarray:
    """Детерминированные равномерные числа [0, 1) по (сид, дата бара)."""
    out = np.empty(len(dates), dtype=float)
    for j, d in enumerate(pd.to_datetime(dates, utc=True)):
        h = hashlib.md5(f"{seed}|{d.isoformat()}".encode()).hexdigest()
        out[j] = int(h[:15], 16) / float(16 ** 15)
    return out


def flat_series(df: DataFrame, rule: dict, atr: Optional[pd.Series] = None) -> pd.Series:
    """Флаг флэта на каждом баре (bool; NaN-входы → False). atr — ATR14 (по умолчанию колонка `atr`)."""
    d = rule["def_"]
    if d == "placebo":
        return pd.Series(_u_dates(rule["seed"], df["date"]) < rule["share"], index=df.index)
    c = components(df, rule["n"])
    if d == "ratio":
        width_dc = (c["dc_up"] - c["dc_lo"]).replace(0, np.nan)
        flat = (c["bb_up"] - c["bb_lo"]) / width_dc <= rule["rho"]
        return flat.fillna(False).astype(bool)
    inside = (c["bb_up"] <= c["dc_up"]) & (c["bb_lo"] >= c["dc_lo"])
    if d == "inside":
        return inside.fillna(False).astype(bool)
    a = (df["atr"] if atr is None else atr).astype(float)
    tol = rule["tau"] * a
    merge = (c["bb_mid"] - c["dc_mid"]).abs() <= tol
    horiz = (((c["bb_mid"] - c["bb_mid"].shift(SLOPE_LAG)).abs() <= tol)
             & ((c["dc_mid"] - c["dc_mid"].shift(SLOPE_LAG)).abs() <= tol))
    # сравнения с NaN дают False — бары без истории окна / ATR флэтом не считаются
    return (inside & merge & horiz).fillna(False).astype(bool)


def recent(flat: pd.Series, L: int) -> pd.Series:
    """Флэт был на любом из баров t−L … t."""
    return flat.astype(float).rolling(L + 1, min_periods=1).max().astype(bool)


def _atr_wilder(x: DataFrame, n: int = ATR_N) -> pd.Series:
    """ATR Уайлдера (EWM alpha 1/n) старшего ТФ."""
    tr = pd.concat([x["high"] - x["low"], (x["high"] - x["close"].shift()).abs(),
                    (x["low"] - x["close"].shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def _resample(df: DataFrame, rule: str) -> DataFrame:
    """OHLC старшего ТФ из ТФ стратегии; метка — начало периода (бар закрыт в начало + период)."""
    x = df[["date", "open", "high", "low", "close"]].set_index("date").resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return x


def _decision_time(df: DataFrame, tf_sec: int) -> pd.Series:
    """Момент решения по бару t — его закрытие (date + ТФ)."""
    return pd.to_datetime(df["date"], utc=True) + pd.Timedelta(seconds=tf_sec)


def daily_state(df: DataFrame, theta: float, tf_sec: int) -> DataFrame:
    """По каждому бару ТФ стратегии — состояние ПОСЛЕДНЕГО ЗАКРЫТОГО дня: `move5` (ход close за 5 дней в дневных ATR14),
    `chop` (move5 < θ), `move` (move5 ≥ θ), `age` (дней топтания подряд; 0 — не топтание). NaN истории — ни топтание, ни ход."""
    d1 = _resample(df, "1D")
    a = _atr_wilder(d1)
    mv = (d1["close"] - d1["close"].shift(CHOP_LAG)).abs() / a.replace(0, np.nan)
    chop = (mv < theta).fillna(False)
    g = (chop != chop.shift()).cumsum()
    age = pd.Series(np.where(chop, chop.groupby(g).cumcount() + 1, 0), index=d1.index)
    day = _decision_time(df, tf_sec).dt.floor("D") - pd.Timedelta(days=1)
    out = DataFrame({"move5": day.map(mv).to_numpy(dtype=float), "age": day.map(age).fillna(0).to_numpy(dtype=int)},
                    index=df.index)
    out["chop"] = out["move5"] < theta
    out["move"] = out["move5"] >= theta
    return out


def weekly_ema_neutral(df: DataFrame, tf_sec: int) -> pd.Series:
    """|close_1w − EMA20_1w| ≤ 0.5·ATR14_1w ПОСЛЕДНЕЙ ЗАКРЫТОЙ недели (пн–вс) на момент решения по бару."""
    w1 = _resample(df, "W-MON")
    a = _atr_wilder(w1)
    ema = w1["close"].ewm(span=EMA_W, adjust=False).mean()
    neutral = (w1["close"] - ema).abs() <= EMA_TOL * a
    T = _decision_time(df, tf_sec)
    wk = (T.dt.floor("D") - pd.to_timedelta(T.dt.weekday, unit="D")) - pd.Timedelta(days=7)
    return pd.Series(wk.map(neutral).fillna(False).to_numpy(dtype=bool), index=df.index)


def weekly_mask(df: DataFrame, weekly: str, tf_sec: int) -> pd.Series:
    """Недельное условие кармана на баре (bool)."""
    if weekly == "none":
        return pd.Series(True, index=df.index)
    if weekly == "ema":
        return weekly_ema_neutral(df, tf_sec)
    if WTREND_COL not in df.columns:
        # слоя «нед. тренд» нет — множитель ×1 на всех барах
        return pd.Series(weekly == "stake_neutral", index=df.index)
    w = df[WTREND_COL].astype(float)
    if weekly == "stake_neutral":
        return w.isna()                                 # vol_state.stake_multiplier: NaN → ×1
    return (w.notna() & ~(w > 0))                      # down: «up» только при wtrend > 0, иначе ×0.5


def pocket_series(df: DataFrame, rule: dict, tf_sec: int) -> pd.Series:
    """Флаг правила v2 на баре: для size_move — «ход ≥ θ ATR за 5 дней» (вне кармана), иначе — карман."""
    ds = daily_state(df, rule["theta"], tf_sec)
    if rule["use"] == "size_move":
        return ds["move"].astype(bool)
    return ((ds["age"] >= rule["age"]) & weekly_mask(df, rule["weekly"], tf_sec)).astype(bool)


def dflat_daily(df: DataFrame, n: int, r: float) -> DataFrame:
    """v5: дневной режим по дням (метка = начало дня): `rng` (размах n дней / ATR14_1d), `flat` (rng ≤ r), `age` (дней флэта подряд),
    `last` (длина последнего завершённого флэта), `since` (дней с его конца; inf — не было), `ph` — код фазы (PH_* / бриф §12.1)."""
    d1 = _resample(df, "1D")
    a = _atr_wilder(d1)
    rng = (d1["high"].rolling(n, min_periods=n).max() - d1["low"].rolling(n, min_periods=n).min()) / a.replace(0, np.nan)
    f = (rng <= r).fillna(False).to_numpy(bool)
    m = len(f)
    age, last, since = np.zeros(m, int), np.zeros(m, int), np.full(m, np.inf)
    cur, L, s = 0, 0, np.inf
    for i in range(m):
        if f[i]:
            cur += 1
            age[i], last[i] = cur, L
        else:
            if cur > 0:
                L, s = cur, 0.0
            cur = 0
            s = s + 1
            since[i], last[i] = s, L
    ph = np.where(age >= FLAT_LONG, 0, np.where(age >= 7, 1, np.where(age >= 1, 2, np.where(
        (since <= FLAT_AFTER) & (last >= FLAT_LONG), 3, np.where(since <= FLAT_AFTER, PH_AFTER_SHORT, 5)))))
    return DataFrame({"rng": rng.to_numpy(float), "flat": f, "age": age, "last": last, "since": since, "ph": ph}, index=d1.index)


def dflat_series(df: DataFrame, rule: dict, tf_sec: int) -> pd.Series:
    """v5: флаг правила dflat на баре — состояние ПОСЛЕДНЕГО ЗАКРЫТОГО дня на момент решения (закрытие бара) с учётом region / mode."""
    if rule["mode"] == "always":
        return pd.Series(True, index=df.index)
    dd = dflat_daily(df, rule["n"], rule["r"])
    day = _decision_time(df, tf_sec).dt.floor("D") - pd.Timedelta(days=1 + rule.get("lag", 0))
    if rule["region"] == "flat":
        base = day.map(dd["flat"]).fillna(False).to_numpy(dtype=bool)
    else:
        base = (day.map(dd["ph"]).fillna(5).to_numpy(dtype=int) == PH_AFTER_SHORT)
    return pd.Series(~base if rule["mode"] == "out" else base, index=df.index)


def add_columns(df: DataFrame, rules: list[dict], tf_sec: int = 7200) -> DataFrame:
    """Колонки `rg_flat_<i>` и `rg_flat_recent_<i>` для каждого правила; без секции не вызывается."""
    for r in rules:
        if r["def_"] == "dflat":
            flat = dflat_series(df, r, tf_sec)
        else:
            flat = pocket_series(df, r, tf_sec) if r["def_"] == "pocket" else flat_series(df, r)
        df[flat_col(r["i"])] = flat
        df[recent_col(r["i"])] = recent(flat, r["L"])
    return df


def entry_ok(df: DataFrame, rules: list[dict]) -> np.ndarray:
    """Маска разрешения входа на баре сигнала (True — вход разрешён); правила exit / size маску не меняют."""
    ok = np.ones(len(df), dtype=bool)
    for r in rules:
        if r["use"] == "entry_veto":
            ok &= ~df[flat_col(r["i"])].to_numpy(dtype=bool)
        elif r["use"] == "entry_veto_recent":
            ok &= ~df[recent_col(r["i"])].to_numpy(dtype=bool)
        elif r["use"] == "entry_require_recent":
            ok &= df[recent_col(r["i"])].to_numpy(dtype=bool)
    return ok


def _closed(df: Optional[DataFrame], current_time: datetime, tf_sec: int) -> Optional[DataFrame]:
    """Закрытые бары (`date ≤ current_time − ТФ`)."""
    if df is None or df.empty:
        return None
    return df[df["date"] <= current_time - timedelta(seconds=tf_sec)]


def exit_signal(df: Optional[DataFrame], open_date: datetime, current_time: datetime, tf_sec: int,
                rules: list[dict]) -> Optional[str]:
    """Тег `rg_exit`, если у какого-либо правила exit_flat последние k закрытых баров после бара входа — все во флэте.

    Бар входа — бар с date == open_date (вход по его открытию); считаются только бары строго после него."""
    ex = [r for r in rules or [] if r["use"] == "exit_flat"]
    if not ex:
        return None
    hist = _closed(df, current_time, tf_sec)
    if hist is None:
        return None
    tb = hist[hist["date"] > open_date]
    for r in ex:
        k, col = r["k"], flat_col(r["i"])
        if col in tb.columns and len(tb) >= k and bool(tb[col].iloc[-k:].all()):
            return EXIT_TAG
    return None


def _entry_bar(trade, tf_sec: int) -> pd.Timestamp:
    """Начало бара входа (сверка live↔bt 23.10.2026, П1): в live `open_date_utc` = открытие бара + секунды исполнения,
    в бэктесте — ровно открытие бара; сравнения с датами баров — только по началу бара."""
    return pd.Timestamp(trade.open_date_utc).floor(pd.Timedelta(seconds=tf_sec))


def entry_flag(trade, get_df, rule: dict, tf_sec: int = 7200) -> bool:
    """Флаг правила на баре сигнала сделки (последний бар с date < бара входа), фиксируется в `trade.custom_data` (`rg_pk_<i>`)
    при первом обращении после входа; get_df — функция без аргументов, возвращающая анализированный датафрейм пары."""
    key = f"rg_pk_{rule['i']}"
    v = trade.get_custom_data(key, default=None)
    if v is None:
        df = get_df()
        col = flat_col(rule["i"])
        if df is None or df.empty or col not in df.columns:
            return False                                 # данных нет — не фиксируем, спросим на следующем шаге
        rows = df[df["date"] < _entry_bar(trade, tf_sec)]
        if rows.empty:
            return False
        v = bool(rows[col].iloc[-1])
        trade.set_custom_data(key, v)
    return bool(v)


def dyn_since(trade, get_df, rule: dict, current_time: Optional[datetime], tf_sec: int) -> Optional[datetime]:
    """v5 `dynamic`: момент включения режима в сделке — закрытие первого бара ≥ бара сигнала с флагом правила (только закрытые
    бары `date ≤ current_time − ТФ`); None — режим в сделке ещё не включался. Однажды найденный момент фиксируется в
    `trade.custom_data` (`rg_dy_<i>`) и не снимается."""
    key = f"rg_dy_{rule['i']}"
    v = trade.get_custom_data(key, default=None)
    if v:
        return pd.Timestamp(v).to_pydatetime()
    if current_time is None:
        return None
    hist = _closed(get_df(), current_time, tf_sec)
    col = flat_col(rule["i"])
    if hist is None or hist.empty or col not in hist.columns:
        return None
    sig = hist[hist["date"] < _entry_bar(trade, tf_sec)]
    if sig.empty:
        return None
    w = hist[hist["date"] >= sig["date"].iloc[-1]]
    on = w[w[col].to_numpy(dtype=bool)]
    if on.empty:
        return None
    t_on = (pd.Timestamp(on["date"].iloc[0]) + pd.Timedelta(seconds=tf_sec)).to_pydatetime()
    trade.set_custom_data(key, t_on.isoformat())
    return t_on


def dflat_on(trade, get_df, rule: dict, current_time: Optional[datetime], tf_sec: int) -> Optional[datetime]:
    """v5: момент, с которого у сделки действует модификация правила dflat (at_entry — момент входа, если режим на баре сигнала;
    dynamic — момент включения по ходу), None — не действует."""
    if rule["trigger"] == "at_entry":
        return _entry_bar(trade, tf_sec).to_pydatetime() if entry_flag(trade, get_df, rule, tf_sec) else None
    return dyn_since(trade, get_df, rule, current_time, tf_sec)


def tp_for(trade, get_df, rules: list[dict], tp_default: float, current_time: Optional[datetime] = None,
           tf_sec: int = 7200) -> float:
    """Тейк сделки, ATR: T первого правила tp_pocket, если сделка открыта в кармане; v5 — T первого правила tp_dflat, у которого
    модификация действует (at_entry / dynamic); иначе tp_default."""
    for r in rules or []:
        if r["use"] == "tp_pocket" and entry_flag(trade, get_df, r, tf_sec):
            return r["T"]
        if r["use"] == "tp_dflat" and dflat_on(trade, get_df, r, current_time, tf_sec) is not None:
            return r["T"]
    return tp_default


def intra_dflat(trade, get_df, rules: list[dict], current_time: Optional[datetime],
                tf_sec: int) -> Optional[tuple[datetime, bool, float, float]]:
    """v5 `intra_dflat`: (момент включения, интра выключена, откат, цель) первого правила, у которого модификация действует; иначе None."""
    for r in rules or []:
        if r["use"] == "intra_dflat":
            t_on = dflat_on(trade, get_df, r, current_time, tf_sec)
            if t_on is not None:
                return t_on, r["off"], r["pb"], r["tg"]
    return None


def intra_for(trade, get_df, rules: list[dict], pb: float, tg: float, tf_sec: int = 7200) -> tuple[bool, float, float]:
    """Параметры интра сделки (включено, откат, цель): по первому правилу intra_pocket, если сделка открыта в кармане."""
    for r in rules or []:
        if r["use"] == "intra_pocket" and entry_flag(trade, get_df, r, tf_sec):
            return (not r["off"]), r["pb"], r["tg"]
    return True, pb, tg


def stake_mult(df: Optional[DataFrame], rules: list[dict], current_time: datetime, tf_sec: int) -> float:
    """Произведение множителей `m` правил size_flat / size_pocket / size_move, у которых флаг на баре сигнала
    (последний закрытый бар перед входом)."""
    sz = [r for r in rules or [] if r["use"] in SIZE_USES]
    if not sz:
        return 1.0
    hist = _closed(df, current_time, tf_sec)
    if hist is None or hist.empty:
        return 1.0
    mult = 1.0
    for r in sz:
        col = flat_col(r["i"])
        if col in hist.columns and bool(hist[col].iloc[-1]):
            mult *= r["m"]
    return mult
