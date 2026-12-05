"""
Скользящий тейк («храповик», ratchet) — гипотеза пользователя 27.10.2026 для MACross 2h (носитель в первую очередь —
портфель П1 bot47, движок `MACrossBaseline_2h`; с ML — `MACrossFreqAI_2h`).

Механизм (словами пользователя). Цена доходит до ранее заданного тейка T0 = tp_mult·ATR входа, но сделка не закрывается:
если совокупность индикаторов говорит «тренд жив» (MA повёрнуты по сделке, нет перекупленности / перепроданности, нет
сигналов разворота) — тейк переносится на `step` ATR дальше (T1 = T0 + step), а стоп переносится на `lock` ATR от
достигнутого тейка (S1 = T0 − lock). При достижении T1 операция повторяется (T2 = T1 + step, S2 = T1 − lock) и т.д.
Если сигналы разворота есть — закрытие по тейку.

Реализация без состояния (рестарт-безопасно, как runner / maturn): ступень k, текущий уровень тейка и стоп-замок
пересчитываются детерминированно по ЗАКРЫТЫМ барам сделки (`date ≤ current_time − ТФ`, урок exit_maturn — при
`--timeframe-detail` датафрейм содержит незакрытую свечу):
  касание ступени   — high (лонг) / low (шорт) закрытого бара дошёл до уровня ступени (несколько ступеней в одном баре —
                      по очереди, гейт один и тот же);
  гейт              — `eval: "prev"`  — по бару ПЕРЕД баром касания (то, что известно в момент касания; дефолт);
                      `eval: "touch"` — по самому бару касания на его закрытии (решение позже на ≤ 1 бар, выход по
                      открытию следующего бара тегом `ratchet_take`);
  касание «сейчас»  — current_rate на уровне внутри текущего бара (как родной `reached` движка): при `eval: "prev"`
                      решение по последнему закрытому бару сразу — «продолжать» → замок стопа выставляется немедленно
                      (подтвердится закрытием бара), «разворот» → тег `take_profit` (выход по текущей цене);
  заморозка         — гейт отказал на ступени k → уровень T_k заморожен, выход при цене на уровне (`take_profit`),
                      повторной оценки нет (семантика лимитного тейка).

Гейт — список условий `gate`; пустой список = механический храповик (контроль). Условия-правила (все по гейт-бару i,
лонг; шорт зеркально) — расширение 27.10.2026 (указание пользователя: «2 сигнала достаточно или нужен 4-й»):
  "ma"      — спред MA на стороне сделки И обе MA (ema_short / ema_long каркаса) наклонены по сделке (формула `hlth` runner);
  "ob"      — нет перекупленности (лонг: RSI < rsi_hi) / перепроданности (шорт: RSI > rsi_lo); RSI Уайлдера `rsi_period`;
  "rev"     — нет сигналов разворота на гейт-баре, набор `rev_set`: "cross" — обратный крест каркаса; "fast" — закрытие
              за быстрой MA против сделки; "body" — свеча против с телом ≥ rev_body·ATR; "pin" — пин-бар против
              (тень на стороне сделки ≥ pin_ratio·тела и ≥ pin_min·ATR); "two" — два закрытия против подряд;
  "adx"     — сила тренда: ADX(adx_period) ≥ adx_min И (при adx_di) DI по сделке выше DI против (+DI > −DI у лонга);
  "mom"     — импульс: close[i] − close[i − mom_n] по сделке > 0 (ход последних mom_n баров ещё по сделке);
  "str"     — нет растяжки: d·(close − ema_long) / ATR ≤ stretch_max (цена не оторвалась от медленной MA);
  "hh"      — структура: бар i выше бара i−1 и по high, и по low (лонг: higher high И higher low; шорт — lower low / lower high);
  "vol"     — участие: volume[i] ≥ vol_mult × медианы объёма предыдущих vol_n баров (бар i в медиану не входит);
  "placebo" — случайное «продолжать» с долей `placebo_share`, детерминированно по (`placebo_seed`, время гейт-бара) —
              контроль К3 той же частоты продолжений.
Сочетание правил: `min_votes` = 0 — все условия И (дефолт); k ≥ 1 — достаточно k выполненных из перечисленных
(голосование «k из n»; "ml" в голосовании не участвует — см. ниже).
  "ml"      — предсказание головы `&-<ml_head>` на гейт-баре ≥ порога: `ml_thr: "quantile"` — скользящий квантиль
              `ml_q` по барам решения (колонки rt_ml_pred / rt_ml_thr, `add_ml_columns`; только FreqAI-движок);
              `ml_thr: "abs"` — фиксированный порог `ml_abs` в единицах метки (например −lock для головы `rmae`:
              «предсказанный откат меньше замка» — барьер порога = барьеру исполнения). Нет валидного предсказания
              (do_predict = 0, NaN, направление состояния MA против сделки) → `ml_fallback`: "stop" (= разворот, тейк)
              либо "rules" (решают остальные условия списка). Итог = ml ∧ правила (правила — по `min_votes`).

Головы ML храповика (`macross.exit_heads.<имя>: {horizon, step, lock, form, alpha}`, метки — единый модуль
`fl_ma_trade_state`, лаборатория Target Lab `ma_state_continuation` считает тем же кодом; все — на каждом баре состояния
по направлению d, «чем больше, тем лучше»):
  ratchet — +step раньше −lock за H → +step / −lock / клип остатка; rtb — то же тройным барьером +1 / −1 / 0 («метка трипл
            барьер», указание пользователя 27.10.2026); rbin — 1 / 0 (окупился ли перенос); у всех трёх ключи step / lock / horizon;
  rpath   — деньги механического храповика отсюда: несколько ступеней step с замком lock и отдача (форма "path", порт идеи
            `trailing_stop_2rr`); ноль = «закрыться по тейку сейчас»; H длиннее (12 / 24);
  rmae    — MAE-вето как при входе: −forward-MAE от close[t] за H баров в ATR (`mae_fwd_label`);
  rmfe    — mfe_net за H (`hold_label` mfe_net): нетто продолжения за вычетом отдачи;
  rmfx    — лучший ход вперёд за H без учёта отдачи (`fwd_mfe_label`, порт `excursion_atr` mfe);
  rret    — d·(close[t+H] − close[t]) / ATR (`fwd_ret_label`, без барьеров);
  reff    — эффективность хода вперёд за H (`fwd_eff_label`, Кауфман, [−1, 1]);
  rshp    — Шарп барных доходностей вперёд за H (`fwd_sharpe_label`, порт `forward_sharpe`);
  rcvar   — хвостовой риск вперёд (`fwd_cvar_label`, средняя худших alpha·H барных доходностей в ATR);
  rper    — устойчивость режима вперёд: доля баров t+1…t+H со знаком спреда MA = d (`fwd_persist_label`, порт `regime_persistence`);
  rtop    — «вершины впереди нет»: 1 − top_ahead за m = H баров (`top_ahead_label`, MLExit v7; fav / adv в ATR);
  rdst    — будущее расстояние до медленной MA по d через H баров в ATR (`fwd_dist_label`, порт `ema_distance_atr`).

Ключи секции `macross.ratchet` (пер-парно — `macross_pairs[пара].ratchet`): mode "on" | "" ; step ; lock ; gate ;
min_votes ; eval ; max_rungs (0 — без потолка) ; tb "keep" | "off" (тайм-барьер после первой ступени: оставить / снять —
тогда только потолок runner_cap_bars) ; atr_ref "entry" | "bar" (ATR для step/lock: ATR входа, как все барьеры движка,
или ATR гейт-бара — как метка ML) ; rsi_period, rsi_hi, rsi_lo ; rev_set, rev_body, pin_ratio, pin_min ;
adx_period, adx_min, adx_di ; mom_n ; stretch_max ; vol_n, vol_mult ; ml_head, ml_thr, ml_q, ml_abs, ml_window,
ml_min_events, ml_fallback ; placebo_share, placebo_seed.
Без секции (или mode пустой) слой выключен — поведение движков бит-в-бит прежнее.
Несовместимо с `tp_trail_atr` > 0, `runner_mode`, `exit_ml.hold` той же пары (два хозяина тейка) — ошибка конфига.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

import fl_ma_trade_state

RULE_TOKENS = ("ma", "ob", "rev", "adx", "mom", "str", "hh", "vol", "placebo")
GATE_TOKENS = RULE_TOKENS + ("ml",)
REV_TOKENS = ("cross", "fast", "body", "pin", "two")
RSI_COL, ADX_COL, DIP_COL, DIM_COL, VMED_COL = "rt_rsi", "rt_adx", "rt_dip", "rt_dim", "rt_vmed"
ML_PRED_COL, ML_THR_COL = "rt_ml_pred", "rt_ml_thr"

# набор признаков «продолжение движения» (cont14) — выбор на основе ядер Feature Lab прежних голов выхода
# (mfe_net H3, barrier, mae_fwd H6/H12, якоря ext/top — журнал MLExit §7.2, Итерации 9 / 13 / 35) и логики гейта;
# колонки движка `%-<группа>__<признак>`; группа ma_trade_state требует блок `trade` в `macross_feature_blocks`
CONT14 = [
    "%-ma_cross_context__adx_14",               # сила тренда сейчас
    "%-ma_cross_context__adx_slope_5",          # сила растёт или гаснет
    "%-ma_cross_context__di_diff",              # перевес направления (+DI − −DI)
    "%-ma_geometry__efficiency_20",             # качество хода: нетто / путь за 20 баров
    "%-ma_geometry__slope_short_r2_10",         # линейность быстрой MA (чистый тренд)
    "%-ma_geometry_ext__px_above_short_frac_20",  # доля баров над быстрой MA (устойчивость; ядра mfe_net / barrier)
    "%-ma_geometry_ext__dist_reg_slope_10",     # спред MA расширяется или сужается (3 ядра)
    "%-ma_cross_context__atr_ratio_7_28",       # расширение волатильности (4 ядра)
    "%-ma_cross_context__pos_in_w1",            # место в недельном диапазоне (сопротивление впереди)
    "%-ma_cross_context__rvol_ratio_10_50",     # участие: относительный объём
    "%-ma_geometry__close_pos_in_bar",          # закрытие бара у края (отторжение уровня)
    "%-ma_trade_state__ts_peak_age_frac",       # давность пика хода (якорь ext / top)
    "%-ma_trade_state__ts_pull_atr",            # откат от пика в ATR (якорь ext / top)
    "%-ma_trade_state__ts_mfe_atr",             # сколько сделка уже прошла (растянутость хода)
]


def cfg_ratchet(config: Optional[dict]) -> dict:
    """Нормализованная секция `macross.ratchet`; пустой словарь — слой выключен."""
    c = ((config or {}).get("macross", {}) or {}).get("ratchet", {}) or {}
    mode = str(c.get("mode", "") or "")
    if mode not in ("", "on"):
        raise ValueError(f"macross.ratchet.mode: ожидается on|'', получено {mode!r}")
    if not mode:
        return {}
    gate = list(c.get("gate", ["ma", "ob", "rev"]) or [])
    bad = [g for g in gate if g not in GATE_TOKENS]
    if bad:
        raise ValueError(f"macross.ratchet.gate: неизвестные условия {bad}, допустимы {GATE_TOKENS}")
    rev_set = list(c.get("rev_set", ["cross", "fast", "body", "pin"]) or [])
    bad = [r for r in rev_set if r not in REV_TOKENS]
    if bad:
        raise ValueError(f"macross.ratchet.rev_set: неизвестные сигналы {bad}, допустимы {REV_TOKENS}")
    ev = str(c.get("eval", "prev"))
    if ev not in ("prev", "touch"):
        raise ValueError(f"macross.ratchet.eval: ожидается prev|touch, получено {ev!r}")
    tb = str(c.get("tb", "keep"))
    if tb not in ("keep", "off"):
        raise ValueError(f"macross.ratchet.tb: ожидается keep|off, получено {tb!r}")
    atr_ref = str(c.get("atr_ref", "entry"))
    if atr_ref not in ("entry", "bar"):
        raise ValueError(f"macross.ratchet.atr_ref: ожидается entry|bar, получено {atr_ref!r}")
    fb = str(c.get("ml_fallback", "stop"))
    if fb not in ("stop", "rules"):
        raise ValueError(f"macross.ratchet.ml_fallback: ожидается stop|rules, получено {fb!r}")
    mt = str(c.get("ml_thr", "quantile"))
    if mt not in ("quantile", "abs"):
        raise ValueError(f"macross.ratchet.ml_thr: ожидается quantile|abs, получено {mt!r}")
    step, lock = float(c.get("step", 1.0)), float(c.get("lock", 1.5))
    if step <= 0 or lock <= 0:
        raise ValueError(f"macross.ratchet: step и lock должны быть > 0 (step={step}, lock={lock})")
    mv = int(c.get("min_votes", 0))
    n_rules = len([g for g in gate if g != "ml"])
    if mv < 0 or mv > n_rules:
        raise ValueError(f"macross.ratchet.min_votes: {mv} вне [0, {n_rules}] (число условий-правил в gate)")
    ps = c.get("placebo_seed")
    return dict(
        mode=mode, step=step, lock=lock, gate=gate, min_votes=mv, eval=ev, max_rungs=int(c.get("max_rungs", 0)), tb=tb,
        atr_ref=atr_ref,
        rsi_period=int(c.get("rsi_period", 14)), rsi_hi=float(c.get("rsi_hi", 70.0)), rsi_lo=float(c.get("rsi_lo", 30.0)),
        rev_set=rev_set, rev_body=float(c.get("rev_body", 0.5)), pin_ratio=float(c.get("pin_ratio", 2.0)),
        pin_min=float(c.get("pin_min", 0.5)),
        adx_period=int(c.get("adx_period", 14)), adx_min=float(c.get("adx_min", 20.0)), adx_di=bool(c.get("adx_di", True)),
        mom_n=int(c.get("mom_n", 3)), stretch_max=float(c.get("stretch_max", 3.0)),
        vol_n=int(c.get("vol_n", 20)), vol_mult=float(c.get("vol_mult", 1.0)),
        ml_head=str(c.get("ml_head", "ratchet")), ml_thr=mt, ml_q=float(c.get("ml_q", 0.5)),
        ml_abs=float(c.get("ml_abs", 0.0)), ml_window=int(c.get("ml_window", 100)),
        ml_min_events=int(c.get("ml_min_events", 15)), ml_fallback=fb,
        placebo_share=float(c.get("placebo_share", 0.5)), placebo_seed=None if ps is None else int(ps),
    )


def uses(cfg: dict, token: str) -> bool:
    """Есть ли условие `token` в гейте."""
    return bool(cfg) and token in cfg["gate"]


def tp_disabled(cfg: dict) -> bool:
    """True — родной тейк движка снят: уровнем тейка распоряжается храповик."""
    return bool(cfg)


# ─────────────────────────────────────────────────────────────────────────────
# Индикаторы гейта (по закрытиям; до прогрева NaN → условие не выполнено)
# ─────────────────────────────────────────────────────────────────────────────
def _rsi(close: pd.Series, n: int) -> pd.Series:
    """RSI Уайлдера по закрытиям (сглаживание alpha = 1/n); до прогрева NaN."""
    delta = close.diff()
    up = delta.clip(lower=0.0)
    dn = (-delta).clip(lower=0.0)
    ru = up.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rd = dn.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rsi = 100.0 - 100.0 / (1.0 + ru / rd.replace(0.0, np.nan))
    # без падений в окне: рост был → 100; ни роста, ни падений (плоские бары) → 50 (не перекупленность)
    return rsi.where(rd != 0.0, np.where(ru > 0.0, 100.0, 50.0))


def _adx(df: DataFrame, n: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """ADX, +DI, −DI Уайлдера (сглаживание alpha = 1/n по TR и DM, затем по DX); до прогрева NaN."""
    hi, lo, cl = df["high"].astype(float), df["low"].astype(float), df["close"].astype(float)
    up, dn = hi.diff(), -lo.diff()
    dm_p = up.where((up > dn) & (up > 0), 0.0)
    dm_m = dn.where((dn > up) & (dn > 0), 0.0)
    tr = pd.concat([hi - lo, (hi - cl.shift(1)).abs(), (lo - cl.shift(1)).abs()], axis=1).max(axis=1)
    sm = lambda s: s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()  # noqa: E731
    atr = sm(tr).replace(0.0, np.nan)
    di_p, di_m = 100.0 * sm(dm_p) / atr, 100.0 * sm(dm_m) / atr
    den = di_p + di_m
    dx = (100.0 * (di_p - di_m).abs() / den.replace(0.0, np.nan)).where(den != 0.0, 0.0)   # нет направленного хода → DX 0
    return sm(dx), di_p, di_m


def add_columns(df: DataFrame, cfg: dict) -> DataFrame:
    """Колонки гейта по закрытиям: RSI (`rt_rsi`) при "ob", ADX / DI (`rt_adx`, `rt_dip`, `rt_dim`) при "adx", медиана
    объёма предыдущих vol_n баров (`rt_vmed`) при "vol"; без секции датафрейм не меняется."""
    if not cfg:
        return df
    if uses(cfg, "ob"):
        df[RSI_COL] = _rsi(df["close"].astype(float), cfg["rsi_period"]).to_numpy()
    if uses(cfg, "adx"):
        adx, dip, dim = _adx(df, cfg["adx_period"])
        df[ADX_COL], df[DIP_COL], df[DIM_COL] = adx.to_numpy(), dip.to_numpy(), dim.to_numpy()
    if uses(cfg, "vol"):
        if "volume" not in df.columns:
            raise ValueError("exit_ratchet: условие 'vol' требует колонку volume")
        n = cfg["vol_n"]
        df[VMED_COL] = df["volume"].astype(float).shift(1).rolling(n, min_periods=n).median().to_numpy()
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Головы ML храповика (метки — единый модуль fl_ma_trade_state; имя головы → функция)
# ─────────────────────────────────────────────────────────────────────────────
def _lab_ratchet(form: str) -> Callable[[DataFrame, tuple[int, int, str], dict], np.ndarray]:
    """Метка храповика заданной формы (clip / tb3 / bin) по параметрам step / lock / horizon секции головы."""
    def fn(df: DataFrame, cross: tuple[int, int, str], p: dict) -> np.ndarray:
        return fl_ma_trade_state.ratchet_label(df, cross, float(p.get("step", 1.0)), float(p.get("lock", 1.5)),
                                               int(p.get("horizon", 3)), form)
    return fn


ML_HEADS: dict[str, Callable[[DataFrame, tuple[int, int, str], dict], np.ndarray]] = {
    "ratchet": _lab_ratchet("clip"),
    "rtb": _lab_ratchet("tb3"),      # тройной барьер +1 / −1 / 0 с барьерами исполнения
    "rbin": _lab_ratchet("bin"),     # окупился ли перенос: 1 / 0
    "rpath": _lab_ratchet("path"),   # деньги механического храповика отсюда (несколько ступеней + отдача), H длиннее (12 / 24)
    "rper": lambda df, cross, p: fl_ma_trade_state.fwd_persist_label(df, cross, int(p.get("horizon", 6))),
    "rtop": lambda df, cross, p: fl_ma_trade_state.top_ahead_label(
        df, cross, int(p.get("horizon", 6)), float(p.get("fav", fl_ma_trade_state.TOP_FAV_ATR)),
        float(p.get("adv", fl_ma_trade_state.TOP_ADV_ATR))),
    "rmfx": lambda df, cross, p: fl_ma_trade_state.fwd_mfe_label(df, cross, int(p.get("horizon", 3))),
    "rdst": lambda df, cross, p: fl_ma_trade_state.fwd_dist_label(df, cross, int(p.get("horizon", 3))),
    "rshp": lambda df, cross, p: fl_ma_trade_state.fwd_sharpe_label(df, cross, int(p.get("horizon", 6))),
    "rmae": lambda df, cross, p: fl_ma_trade_state.mae_fwd_label(df, cross, int(p.get("horizon", 3))),
    "rmfe": lambda df, cross, p: fl_ma_trade_state.hold_label(df, cross, "mfe_net", int(p.get("horizon", 3))),
    "rret": lambda df, cross, p: fl_ma_trade_state.fwd_ret_label(df, cross, int(p.get("horizon", 3))),
    "reff": lambda df, cross, p: fl_ma_trade_state.fwd_eff_label(df, cross, int(p.get("horizon", 3))),
    "rcvar": lambda df, cross, p: fl_ma_trade_state.fwd_cvar_label(df, cross, int(p.get("horizon", 3)),
                                                                   float(p.get("alpha", 0.5))),
}


def head_label(name: str, df: DataFrame, cross: tuple[int, int, str], params: Optional[dict]) -> np.ndarray:
    """Метка головы храповика `name` по параметрам секции `exit_heads.<name>`; NaN краёв остаётся (движок → 0.0)."""
    if name not in ML_HEADS:
        raise ValueError(f"exit_ratchet: неизвестная голова {name!r}, доступны {sorted(ML_HEADS)}")
    return ML_HEADS[name](df, cross, params or {})


def add_ml_columns(df: DataFrame, cfg: dict, cross: tuple[int, int, str], sl_mult: float, tp_mult: float,
                   max_bars: int, thr_mask_do_predict: bool) -> DataFrame:
    """Предсказание головы храповика и его порог (`rt_ml_pred` / `rt_ml_thr`) — только FreqAI-движок при "ml".

    Порог `quantile`: популяция — бары решения (сделка сегмента без тейка жива и ход с входа ≥ tp_mult ATR — цена у тейка
    и дальше, как у H1 `exit_ml`); квантиль `ml_q` по окну `ml_window` таких баров (минимум `ml_min_events`), сдвиг на бар
    популяции. Порог `abs`: константа `ml_abs`. Плацебо (`placebo_seed` при "ml") — равномерный шум вместо предсказания,
    порог тем же правилом."""
    if not cfg or not uses(cfg, "ml"):
        return df
    import exit_ml  # тот же каталог движка: скользящий квантиль по популяции
    if cfg["placebo_seed"] is not None:
        pred = pd.Series(fl_ma_trade_state.placebo_uniform(df["date"], cfg["placebo_seed"] + 3301), index=df.index)
    else:
        col = f"&-{cfg['ml_head']}"
        if col not in df.columns:
            raise ValueError(f"exit_ratchet: нет предсказаний головы {col} — добавь голову в heads / exit_heads")
        pred = df[col].astype(float)
    df[ML_PRED_COL] = pred.to_numpy()
    if cfg["ml_thr"] == "abs":
        df[ML_THR_COL] = float(cfg["ml_abs"])
        return df
    st = fl_ma_trade_state.segment_state(df, cross, sl_mult, tp_mult, max_bars)
    dp = df["do_predict"].astype(bool).to_numpy() if (thr_mask_do_predict and "do_predict" in df.columns) \
        else np.ones(len(df), dtype=bool)
    mfe = np.nan_to_num(st["mfe"], nan=-1.0)
    pop = st["alive_notp"] & (mfe >= tp_mult) & dp
    df[ML_THR_COL] = exit_ml._rolling_pop_quantile(pred, pop, cfg["ml_q"], cfg["ml_window"], cfg["ml_min_events"]).to_numpy()
    return df


@dataclass
class RatchetState:
    """Состояние храповика, пересчитанное по закрытым барам (+ решение «сейчас»)."""
    k: int                         # ступеней пройдено (переносов тейка)
    tp_price: float                # текущий уровень тейка (цена)
    lock_price: Optional[float]    # стоп-замок (цена) или None — замка ещё нет
    frozen: bool                   # гейт отказал: уровень tp_price заморожен (выход по нему)
    exit_tag: Optional[str]        # решение «сейчас»: "take_profit" / "ratchet_take" / None
    pending: bool                  # касание «сейчас» с гейтом «продолжать» (замок выставлен до закрытия бара)
    gate_bar: Optional[pd.Timestamp] = None   # дата бара последнего решения гейта (диагностика)


class _Bars:
    """Массивы закрытых баров для быстрых проверок гейта (один раз на вызов)."""

    def __init__(self, hist: DataFrame, cfg: dict) -> None:
        self.n = len(hist)
        f = lambda c: hist[c].to_numpy(dtype=float) if c in hist.columns else None  # noqa: E731
        self.op, self.hi, self.lo, self.cl = f("open"), f("high"), f("low"), f("close")
        self.atr, self.es, self.el, self.cd = f("atr"), f("ema_short"), f("ema_long"), f("cross_dir")
        self.vol = f("volume")
        self.rsi = f(RSI_COL) if uses(cfg, "ob") else None
        self.adx, self.dip, self.dim = (f(ADX_COL), f(DIP_COL), f(DIM_COL)) if uses(cfg, "adx") else (None, None, None)
        self.vmed = f(VMED_COL) if uses(cfg, "vol") else None
        self.pred = f(ML_PRED_COL) if uses(cfg, "ml") else None
        self.thr = f(ML_THR_COL) if uses(cfg, "ml") else None
        self.dp = f("do_predict") if uses(cfg, "ml") else None
        self.dates = hist["date"]
        if uses(cfg, "ob") and self.rsi is None:
            raise ValueError("exit_ratchet: условие 'ob' требует колонку rt_rsi (add_columns не вызван)")
        if uses(cfg, "adx") and (self.adx is None or self.dip is None or self.dim is None):
            raise ValueError("exit_ratchet: условие 'adx' требует колонки rt_adx / rt_dip / rt_dim (add_columns не вызван)")
        if uses(cfg, "vol") and (self.vmed is None or self.vol is None):
            raise ValueError("exit_ratchet: условие 'vol' требует колонки volume / rt_vmed (add_columns не вызван)")
        if uses(cfg, "ml") and (self.pred is None or self.thr is None):
            raise ValueError("exit_ratchet: условие 'ml' требует колонки rt_ml_pred / rt_ml_thr (add_ml_columns не вызван)")


def _fin(*xs: float) -> bool:
    return all(np.isfinite(x) for x in xs)


def _gate_ma(b: _Bars, i: int, d: float) -> bool:
    """Спред на стороне сделки и обе MA наклонены по сделке (закрытые бары i, i−1)."""
    if not _fin(b.es[i], b.el[i], b.es[i - 1], b.el[i - 1]):
        return False
    return bool((b.es[i] - b.el[i]) * d > 0 and (b.es[i] - b.es[i - 1]) * d > 0 and (b.el[i] - b.el[i - 1]) * d > 0)


def _gate_ob(b: _Bars, i: int, d: float, cfg: dict) -> bool:
    """Нет перекупленности (лонг: RSI < rsi_hi) / перепроданности (шорт: RSI > rsi_lo)."""
    r = b.rsi[i]
    if not np.isfinite(r):
        return False
    return bool(r < cfg["rsi_hi"]) if d > 0 else bool(r > cfg["rsi_lo"])


def _gate_rev(b: _Bars, i: int, d: float, cfg: dict) -> bool:
    """Нет сигналов разворота на гейт-баре (любой из набора rev_set → гейт не пройден)."""
    if not _fin(b.op[i], b.hi[i], b.lo[i], b.cl[i], b.atr[i]) or b.atr[i] <= 0:
        return False
    rs, A = cfg["rev_set"], b.atr[i]
    body = abs(b.cl[i] - b.op[i])
    if "cross" in rs and b.cd is not None and np.isfinite(b.cd[i]) and b.cd[i] * d < 0:
        return False
    if "fast" in rs and (not np.isfinite(b.es[i]) or d * (b.cl[i] - b.es[i]) < 0):
        return False
    if "body" in rs and d * (b.cl[i] - b.op[i]) <= -cfg["rev_body"] * A:
        return False
    if "pin" in rs:
        wick = (b.hi[i] - max(b.op[i], b.cl[i])) if d > 0 else (min(b.op[i], b.cl[i]) - b.lo[i])
        if wick >= cfg["pin_ratio"] * body and wick >= cfg["pin_min"] * A:
            return False
    if "two" in rs and d * (b.cl[i] - b.op[i]) < 0 and d * (b.cl[i - 1] - b.op[i - 1]) < 0:
        return False
    return True


def _gate_adx(b: _Bars, i: int, d: float, cfg: dict) -> bool:
    """Сила тренда: ADX ≥ adx_min и (при adx_di) DI по сделке выше DI против."""
    if not _fin(b.adx[i], b.dip[i], b.dim[i]) or b.adx[i] < cfg["adx_min"]:
        return False
    if cfg["adx_di"] and not ((b.dip[i] - b.dim[i]) * d > 0):
        return False
    return True


def _gate_mom(b: _Bars, i: int, d: float, cfg: dict) -> bool:
    """Импульс: ход последних mom_n баров по закрытиям ещё по сделке."""
    j = i - cfg["mom_n"]
    if j < 0 or not _fin(b.cl[i], b.cl[j]):
        return False
    return bool(d * (b.cl[i] - b.cl[j]) > 0)


def _gate_str(b: _Bars, i: int, d: float, cfg: dict) -> bool:
    """Нет растяжки: цена не дальше stretch_max ATR от медленной MA по сделке."""
    if not _fin(b.cl[i], b.el[i], b.atr[i]) or b.atr[i] <= 0:
        return False
    return bool(d * (b.cl[i] - b.el[i]) / b.atr[i] <= cfg["stretch_max"])


def _gate_hh(b: _Bars, i: int, d: float) -> bool:
    """Структура: бар i выше бара i−1 и по high, и по low (лонг); шорт — ниже по обоим."""
    if not _fin(b.hi[i], b.lo[i], b.hi[i - 1], b.lo[i - 1]):
        return False
    return bool(d * (b.hi[i] - b.hi[i - 1]) > 0 and d * (b.lo[i] - b.lo[i - 1]) > 0)


def _gate_vol(b: _Bars, i: int, cfg: dict) -> bool:
    """Участие: объём гейт-бара не ниже vol_mult × медианы предыдущих vol_n баров."""
    if not _fin(b.vol[i], b.vmed[i]) or b.vmed[i] <= 0:
        return False
    return bool(b.vol[i] >= cfg["vol_mult"] * b.vmed[i])


def _gate_ml(b: _Bars, i: int, d: float) -> Optional[bool]:
    """Предсказание ≥ порога; None — валидного предсказания нет (do_predict 0, NaN, состояние MA против сделки)."""
    if b.dp is not None and not (np.isfinite(b.dp[i]) and b.dp[i] == 1):
        return None
    if not _fin(b.es[i], b.el[i]) or (b.es[i] - b.el[i]) * d <= 0:
        return None
    p, t = b.pred[i], b.thr[i]
    if not _fin(p, t):
        return None
    return bool(p >= t)


def _gate_placebo(b: _Bars, i: int, cfg: dict) -> bool:
    """Случайное «продолжать» с долей placebo_share, детерминированно по (сид, время гейт-бара)."""
    seed = cfg["placebo_seed"] if cfg["placebo_seed"] is not None else 0
    u = float(fl_ma_trade_state.placebo_uniform(pd.Series([b.dates.iloc[i]]), seed + 4409)[0])
    return u < cfg["placebo_share"]


def _rule(b: _Bars, i: int, d: float, cfg: dict, g: str) -> bool:
    """Одно условие-правило на закрытом баре i."""
    if g == "ma":
        return _gate_ma(b, i, d)
    if g == "ob":
        return _gate_ob(b, i, d, cfg)
    if g == "rev":
        return _gate_rev(b, i, d, cfg)
    if g == "adx":
        return _gate_adx(b, i, d, cfg)
    if g == "mom":
        return _gate_mom(b, i, d, cfg)
    if g == "str":
        return _gate_str(b, i, d, cfg)
    if g == "hh":
        return _gate_hh(b, i, d)
    if g == "vol":
        return _gate_vol(b, i, cfg)
    if g == "placebo":
        return _gate_placebo(b, i, cfg)
    raise ValueError(f"exit_ratchet: неизвестное условие {g!r}")


def rules_ok(b: _Bars, i: int, d: float, cfg: dict) -> bool:
    """Условия-правила списка `gate` (без "ml"): все И (`min_votes` 0) либо не меньше `min_votes` выполненных."""
    rules = [g for g in cfg["gate"] if g != "ml"]
    if not rules:
        return True
    mv = cfg["min_votes"]
    if mv <= 0:
        return all(_rule(b, i, d, cfg, g) for g in rules)
    votes = 0
    for g in rules:
        votes += int(_rule(b, i, d, cfg, g))
        if votes >= mv:
            return True
    return False


def gate_ok(b: _Bars, i: int, d: float, cfg: dict) -> bool:
    """Гейт на закрытом баре i (нужен и бар i−1): правила (по `min_votes`) ∧ ml (если есть, с fallback)."""
    if i < 1 or i >= b.n:
        return False
    ok = rules_ok(b, i, d, cfg)
    if "ml" in cfg["gate"]:
        m = _gate_ml(b, i, d)
        if m is None:
            return False if cfg["ml_fallback"] == "stop" else ok
        return bool(m) and ok
    return ok


def state(df: Optional[DataFrame], open_date: datetime, current_time: datetime, is_short: bool, base: float,
          a: Optional[float], tp_mult: float, tf_sec: int, cfg: dict,
          current_rate: Optional[float] = None) -> RatchetState:
    """Состояние храповика по закрытым барам сделки (+ решение по current_rate, если передан).

    df — анализированный датафрейм ТФ стратегии (date/open/high/low/close/atr/ema_short/ema_long/cross_dir [+ rt_*]);
    open_date — начало бара входа; base — цена первого входа; a — ATR сигнального бара; tp_mult — тейк в ATR."""
    d = -1.0 if is_short else 1.0
    st = RatchetState(0, float("nan"), None, False, None, False)
    if not cfg or df is None or df.empty or a is None or not np.isfinite(a) or a <= 0:
        return st
    st.tp_price = base + d * tp_mult * a
    hist = df[df["date"] <= current_time - timedelta(seconds=tf_sec)]
    n = len(hist)
    if n < 2:
        return st
    b = _Bars(hist, cfg)
    since = (hist["date"] >= open_date).to_numpy()
    i0 = int(since.argmax()) if since.any() else n
    cap = cfg["max_rungs"]

    def advance(gi: int) -> None:
        """Ступень пройдена: замок от достигнутого тейка, тейк дальше на step (ATR входа либо гейт-бара)."""
        A = a if cfg["atr_ref"] == "entry" or not np.isfinite(b.atr[gi]) or b.atr[gi] <= 0 else float(b.atr[gi])
        lock = st.tp_price - d * cfg["lock"] * A
        if st.lock_price is None or d * (lock - st.lock_price) > 0:
            st.lock_price = lock
        st.tp_price = st.tp_price + d * cfg["step"] * A
        st.k += 1
        st.gate_bar = pd.Timestamp(b.dates.iloc[gi])

    for i in range(i0, n):
        if st.frozen:
            break
        ext = b.hi[i] if d > 0 else b.lo[i]
        while not st.frozen and np.isfinite(ext) and d * (ext - st.tp_price) >= 0:
            gi = i - 1 if cfg["eval"] == "prev" else i
            if (cap == 0 or st.k < cap) and gate_ok(b, gi, d, cfg):
                advance(gi)
            else:
                st.frozen = True
                st.gate_bar = pd.Timestamp(b.dates.iloc[gi]) if 0 <= gi < n else None
                if cfg["eval"] == "touch":
                    st.exit_tag = "ratchet_take"      # решение по закрытию бара касания → выход по открытию следующего
    if current_rate is None or st.exit_tag is not None:
        return st
    reached = d * (current_rate - st.tp_price) >= 0
    if not reached:
        return st
    if st.frozen:
        st.exit_tag = "take_profit"                   # замороженный уровень достигнут ценой — выход как по родному тейку
        return st
    if cfg["eval"] == "prev":
        gi = n - 1
        if (cap == 0 or st.k < cap) and gate_ok(b, gi, d, cfg):
            advance(gi)                               # «продолжать»: замок сразу; закрытие бара подтвердит ступень
            st.pending = True
        else:
            st.exit_tag = "take_profit"
            st.gate_bar = pd.Timestamp(b.dates.iloc[gi])
    return st


def stop_lock(st: RatchetState, stop_price: float, is_short: bool) -> float:
    """Стоп с учётом замка храповика: только затягивается (замок не хуже родного стопа)."""
    if st.lock_price is None:
        return stop_price
    d = -1.0 if is_short else 1.0
    return st.lock_price if d * (st.lock_price - stop_price) > 0 else stop_price


def time_barrier_off(cfg: dict, st: RatchetState) -> bool:
    """True — тайм-барьер снят (режим tb=off после первой пройденной ступени)."""
    return bool(cfg) and cfg["tb"] == "off" and st.k >= 1
