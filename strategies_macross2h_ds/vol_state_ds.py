"""
vol_state_ds — КОПИЯ vol_state.py (VPS-2, md5 668bc803…) для MACrossFreqAI_2h_ds: + ось `sizing.dtrend` (29.09.2026). Без ключа `sizing.dtrend` поведение идентично исходному модулю.

vol_state — состояние рынка как условие входа (ветка фабрики XLM VolState, бриф
`agent/factory/briefs/XLM_vol_state_2026-08.md`, §2 / §4).

Общий модуль для `MACrossFreqAI_4h` и `MACrossBaseline_4h`: одно определение `vol_rank`,
один разбор конфига, одна логика гейтов. Правки стратегий — только за флагами конфига:

    "macross": {
        "vol_state": {                   # L1 — гейт по волатильности (детерминированный)
            "enabled": true,
            "gate_long": 0.80,           # не открывать ЛОНГ при vol_rank > T (null = нет гейта)
            "gate_short": null,          # то же для ШОРТА (контроль)
            "log_entries": true,         # строки VOLSTATE в лог: дата, направление, vol_rank, решения
            "feature": false,            # `%-vol_rank` как признак основной модели (Feature Cycle 2)
            "feature_fill": 0.5          # заполнение NaN признака (окно ранга не набрано)
        },
        "regime": {                      # L2 — внешняя колонка детектора провального состояния
            "enabled": true,
            "file": "/freqtrade/user_data/configs/regime/<name>.csv",   # колонки date, regime_bad_prob
            "gate_p": 0.6,               # (а) гейт: не входить при regime_bad_prob > p (null = нет)
            "feature": false,            # (б) признак `%-regime_bad_prob` основной модели
            "feature_fill": 0.5,         # чем заполнять признак там, где детектора нет (NaN)
            "weight_mode": "",           # (б) вес обучения: "" | "linear" | "kernel" (читает модель)
            "weight_floor": 0.1          # нижняя граница веса (linear: 1 − prob, не ниже floor)
        }
    }

При отсутствии секций (или `enabled: false`) стратегии ведут себя бит-в-бит как до правок
(регрессия — бриф §5.A1).

Определение `vol_rank` (бриф §2, единственное; менять — только эскалация):
    ATR%-14 = mean_14(TR) / close × 100; ранг (pct) в trailing-окне 365 дней (6·365 баров 4h),
    min_periods 6·90; значение бара t известно на закрытии t — это «бар ДО входа»
    (вход исполняется на открытии t+1), что совпадает с `vol_rank_prev` в
    `user-data-ai/analysis/xlm_regime_map/vol_at_entry.py`.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

logger = logging.getLogger(__name__)

# ── константы определения (бриф §2) ───────────────────────────────────────────
ATR_LEN: int = 14
BARS_PER_DAY: int = 6            # 4h — ДЕФОЛТ линии (см. bars_per_day() для других ТФ)
WINDOW_BARS: int = BARS_PER_DAY * 365
MIN_BARS: int = BARS_PER_DAY * 90
# прогрев, которого хватает на полное окно ранга + ATR (для базы без FreqAI)
STARTUP_BARS: int = WINDOW_BARS + ATR_LEN + 50

VOL_COL: str = "vol_rank"
REGIME_COL: str = "regime_bad_prob"

# ── ТФ-зависимость окон (ветка MACross-2H, 2026-09-04) ────────────────────────
# Определение `vol_rank` задано в ДНЯХ (365/90) — на другом ТФ то же определение требует
# другого числа баров. Раньше число баров было зашито под 4h: на 2h окно 2190 баров
# означало бы 182 дня вместо 365. Дефолт остаётся 6 бар/день → 4h-прогоны бит-в-бит.
_SEC_PER_DAY: int = 86400
_TF_SEC: dict[str, int] = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800,
                           "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600,
                           "8h": 28800, "12h": 43200, "1d": 86400}


def bars_per_day(config: Optional[dict]) -> int:
    """Баров в сутках для окон `vol_rank`.

    Приоритет: `macross.bars_per_day` (явное переопределение) → `config["timeframe"]`
    (freqtrade переносит его из стратегии при загрузке) → дефолт линии 6 (4h).
    """
    sec = ((config or {}).get("macross", {}) or {}).get("bars_per_day")
    if sec:
        return int(sec)
    tf_sec = _TF_SEC.get(str((config or {}).get("timeframe", "") or ""))
    return _SEC_PER_DAY // tf_sec if tf_sec else BARS_PER_DAY


def startup_bars(config: Optional[dict]) -> int:
    """Прогрев под полное окно ранга на ТФ конфига (для базы без FreqAI)."""
    return bars_per_day(config) * 365 + ATR_LEN + 50


def vol_rank(df: DataFrame, bpd: int = BARS_PER_DAY) -> pd.Series:
    """Ранг ATR%-14 за trailing 365 дней (pct), по формуле `vol_at_entry.py` 1:1.

    `bpd` — баров в сутках (окно 365 дней = bpd·365 баров); дефолт 6 = 4h.
    """
    tr_ = pd.concat(
        [df["high"] - df["low"],
         (df["high"] - df["close"].shift()).abs(),
         (df["low"] - df["close"].shift()).abs()],
        axis=1,
    ).max(axis=1)
    atr_pct = tr_.rolling(ATR_LEN).mean() / df["close"] * 100
    return atr_pct.rolling(bpd * 365, min_periods=bpd * 90).rank(pct=True)


def cfg_vol_state(config: Optional[dict]) -> dict:
    """Секция `macross.vol_state` (пустой dict = выключено)."""
    sec = ((config or {}).get("macross", {}) or {}).get("vol_state", {}) or {}
    return sec if bool(sec.get("enabled", False)) else {}


def cfg_regime(config: Optional[dict]) -> dict:
    """Секция `macross.regime` (пустой dict = выключено)."""
    sec = ((config or {}).get("macross", {}) or {}).get("regime", {}) or {}
    return sec if bool(sec.get("enabled", False)) else {}


def _thr(sec: dict, key: str) -> Optional[float]:
    """Порог из секции: None/отсутствие = гейта нет."""
    v = sec.get(key, None)
    return None if v is None else float(v)


def add_vol_rank(df: DataFrame, config: Optional[dict]) -> DataFrame:
    """Добавляет колонку `vol_rank`, если флаг включён (иначе датафрейм не трогается)."""
    sec = cfg_vol_state(config)
    if not sec:
        return df
    bpd = bars_per_day(config)
    df[VOL_COL] = vol_rank(df, bpd)
    n_nan = int(df[VOL_COL].isna().sum())
    first = df.loc[df[VOL_COL].notna(), "date"].iloc[0] if n_nan < len(df) else None
    logger.info(f"VOLSTATE vol_rank: баров {len(df)}, NaN {n_nan}, первый ранг {first}, "
                f"окно {bpd * 365}/{bpd * 90} баров ({bpd} бар/сутки), df с {df['date'].iloc[0]}")
    return df


def load_regime(df: DataFrame, config: Optional[dict]) -> Optional[pd.Series]:
    """
    Внешняя колонка детектора `regime_bad_prob` по датам баров (merge_asof backward, чтобы
    единичные пропуски баров не рвали ряд). Возвращает None, если флаг выключен.
    """
    sec = cfg_regime(config)
    if not sec:
        return None
    path = str(sec.get("file", ""))
    ext = pd.read_csv(path)
    # единый dtype ключа: feather отдаёт datetime64[ms], csv — [us]/[ns] → merge_asof падает
    ext["date"] = pd.to_datetime(ext["date"], utc=True).astype("datetime64[ns, UTC]")
    ext = ext.sort_values("date")[["date", REGIME_COL]]
    left = pd.DataFrame({"date": pd.to_datetime(df["date"], utc=True).astype("datetime64[ns, UTC]")})
    # допуск = длительность бара ТФ (на 4h — прежние 4 часа, бит-в-бит)
    merged = pd.merge_asof(left, ext, on="date", direction="backward",
                           tolerance=pd.Timedelta(seconds=_SEC_PER_DAY // bars_per_day(config)))
    out = pd.Series(merged[REGIME_COL].to_numpy(float), index=df.index)
    n_csv = int(out.notna().sum())
    # ── live-продление (2026-08-27): бары ПОСЛЕ конца CSV считаются моделью детектора по vol_rank
    # бара (детектор — 1 признак; `<stem>_model.json` пишет scripts/factory/emv_update.py вместе с CSV).
    # Внутри покрытия CSV значения никогда не меняются → бэктесты бит-в-бит как раньше; NaN внутри
    # CSV (годы без детектора) моделью НЕ заполняются.
    n_model = 0
    model_path = str(sec.get("model", "") or "") or str(path).rsplit(".", 1)[0] + "_model.json"
    csv_last = ext["date"].max()
    # ВСЕ бары после конца CSV — моделью (в т.ч. первый, которому merge_asof подставил бы значение
    # предыдущего бара через допуск длиной в бар: это не его p, а соседнего)
    beyond = (left["date"] > csv_last).to_numpy()
    if beyond.any() and VOL_COL in df.columns:
        try:
            import os
            if os.path.exists(model_path):
                from xgboost import XGBClassifier
                mdl = XGBClassifier()
                mdl.load_model(model_path)
                vr = df.loc[beyond, VOL_COL].to_numpy(float)
                have = np.isfinite(vr)
                if have.any():
                    p = mdl.predict_proba(vr[have].reshape(-1, 1))[:, 1]
                    idx = np.flatnonzero(beyond)[have]
                    out.iloc[idx] = p
                    n_model = int(have.sum())
            else:
                logger.warning(f"REGIME: {int(beyond.sum())} баров после конца CSV ({csv_last}), модели {model_path} нет — "
                               f"гейт на них молчит")
        except Exception as e:  # noqa: BLE001 — гейт не должен ронять бота
            logger.error(f"REGIME: ошибка модели {model_path}: {e}")
    logger.info(f"REGIME колонка из {path}: строк {len(ext)}, покрыто баров {int(out.notna().sum())}/{len(out)} "
                f"(CSV {n_csv}, модель {n_model}; конец CSV {csv_last})")
    return out


WTREND_COL: str = "wtrend"


def cfg_sizing(config: Optional[dict]) -> dict:
    """Секция `macross.sizing` (сайзинг ставки от состояния; пустой dict = выключено).

    Ключи: "vol" {"lo","mid","hi"} — множители по терцилям vol_rank (нужен включённый
    `vol_state`); "wtrend" {"up","down"} — по недельному режиму EMA5/20 (колонка добавляется
    `add_wtrend`); "floor"/"cap" — границы итогового множителя. Ветка Sizing_Intra (2026-08-31).
    "natr_target" (§27.22, 15.09.2026) — сайзинг ∝ 1/NATR: множитель natr_target / NATR последнего
    закрытого бара (NATR = atr/close по колонке `atr` движка); значение — доля (0.02) либо строка
    "median365" (медиана NATR за trailing 365 дней). Выравнивает стоимость одного R в USDT."""
    return ((config or {}).get("macross", {}) or {}).get("sizing", {}) or {}


def add_wtrend(df: DataFrame, config: Optional[dict]) -> DataFrame:
    """Колонка `wtrend`: знак EMA5−EMA20 по НЕДЕЛЬНЫМ закрытиям ПРЕДЫДУЩЕЙ (закрытой) недели.

    Считается из 4h-датафрейма (группировка по календарной неделе), сдвиг на неделю —
    без заглядывания. Добавляется только при заданном `sizing.wtrend`; иначе df не трогается."""
    if not cfg_sizing(config).get("wtrend"):
        return df
    wk = df["date"].dt.to_period("W")
    wclose = df.groupby(wk)["close"].last()
    sgn = np.sign(wclose.ewm(span=5, adjust=False).mean() - wclose.ewm(span=20, adjust=False).mean())
    df[WTREND_COL] = wk.map(sgn.shift(1)).astype(float).to_numpy()
    n_nan = int(df[WTREND_COL].isna().sum())
    logger.info(f"SIZING wtrend: баров {len(df)}, NaN {n_nan} (первая неделя истории)")
    return df


DTREND_SZ_COL: str = "dtrend_sz"


def add_dtrend_sizing(df: DataFrame, config: Optional[dict]) -> DataFrame:
    """Колонка `dtrend_sz` (копия 29.09.2026): знак EMA5−EMA20 по ДНЕВНЫМ закрытиям ПРЕДЫДУЩЕГО (закрытого) дня.

    По образцу `add_wtrend`: группировка по календарному дню UTC, закрытие дня = close последнего бара дня, сдвиг на
    день — значение дня D применяется к барам дня D+1 (без заглядывания). Добавляется только при заданном
    `sizing.dtrend`; иначе df не трогается (ось выключена по умолчанию)."""
    if not cfg_sizing(config).get("dtrend"):
        return df
    dd = df["date"].dt.to_period("D")
    dclose = df.groupby(dd)["close"].last()
    sgn = np.sign(dclose.ewm(span=5, adjust=False).mean() - dclose.ewm(span=20, adjust=False).mean())
    df[DTREND_SZ_COL] = dd.map(sgn.shift(1)).astype(float).to_numpy()
    n_nan = int(df[DTREND_SZ_COL].isna().sum())
    logger.info(f"SIZING dtrend: баров {len(df)}, NaN {n_nan} (первый день истории)")
    return df


def stake_multiplier(df: Optional[DataFrame], config: Optional[dict], current_time) -> float:
    """Множитель ставки по состоянию ПОСЛЕДНЕГО ЗАКРЫТОГО бара перед входом.

    NaN состояния → множитель 1 по этой оси. Итог ограничен [floor, cap] (дефолт 0.25/2.0)."""
    sec = cfg_sizing(config)
    if not sec or df is None or df.empty:
        return 1.0
    rows = df[df["date"] < current_time]
    if rows.empty:
        return 1.0
    r = rows.iloc[-1]
    mult = 1.0
    vol = sec.get("vol")
    if vol and VOL_COL in df.columns and pd.notna(r.get(VOL_COL)):
        v = float(r[VOL_COL])
        key = "lo" if v < 1.0 / 3 else ("hi" if v >= 2.0 / 3 else "mid")
        mult *= float(vol.get(key, 1.0))
    wt = sec.get("wtrend")
    if wt and WTREND_COL in df.columns and pd.notna(r.get(WTREND_COL)):
        mult *= float(wt.get("up" if float(r[WTREND_COL]) > 0 else "down", 1.0))
    dt = sec.get("dtrend")   # копия 29.09: множитель по дневному режиму (EMA5/20 закрытых дней)
    if dt and DTREND_SZ_COL in df.columns and pd.notna(r.get(DTREND_SZ_COL)):
        mult *= float(dt.get("up" if float(r[DTREND_SZ_COL]) > 0 else "down", 1.0))
    # §27.22: стейк ∝ 1/NATR — один R (sl_mult·ATR) стоит в USDT одинаково во все годы
    nt = sec.get("natr_target")
    if nt is not None and "atr" in df.columns and pd.notna(r.get("atr")) and float(r["close"]) > 0:
        natr_now = float(r["atr"]) / float(r["close"])
        if np.isfinite(natr_now) and natr_now > 0:
            if isinstance(nt, str) and nt.startswith("median"):
                days = int(nt[len("median"):] or 365)
                tail = rows.tail(bars_per_day(config) * days)
                ref = float((tail["atr"] / tail["close"]).median())
            else:
                ref = float(nt)
            if np.isfinite(ref) and ref > 0:
                mult *= ref / natr_now
    return float(np.clip(mult, float(sec.get("floor", 0.25)), float(sec.get("cap", 2.0))))


def regime_weight(prob: pd.Series, sec: dict) -> np.ndarray:
    """
    Множитель веса обучения по состоянию (бриф §4 L2.5-б): "linear" w = 1 − prob;
    "kernel" w = exp(−(prob/bw)²); оба не ниже `weight_floor`; бары без детектора (NaN) — 1.0.
    Считается в стратегии (служебная колонка `%-regime_w`), применяется в модели.
    """
    mode = str(sec.get("weight_mode", "") or "")
    p = prob.to_numpy(float)
    floor = float(sec.get("weight_floor", 0.1))
    if mode == "linear":
        w = 1.0 - p
    elif mode == "kernel":
        bw = float(sec.get("weight_bw", 0.5))
        w = np.exp(-(p / bw) ** 2)
    elif mode == "hard":
        # L2.5-в: жёсткий синтетический набор — бары «плохого» состояния (prob > weight_p)
        # из обучения исключаются (вес 0); в паре с `gate_p` = торговля только в «хорошем»
        p_hard = float(sec.get("weight_p", 0.6))
        w = np.where(p > p_hard, 0.0, 1.0)
        floor = 0.0
    else:
        raise ValueError(f"regime weight_mode неизвестен: {mode}")
    return np.where(np.isnan(p), 1.0, np.clip(w, floor, 1.0)).astype(float)


WEIGHT_COL: str = "%-regime_w"
NATR_W_COL: str = "%-natr_w"      # §27.22: вес обучения ∝ NATR бара (эмитит стратегия по флагу `macross_natr_weight`)


def add_regime(df: DataFrame, config: Optional[dict]) -> DataFrame:
    """Колонка `regime_bad_prob` в датафрейм стратегии (для гейта и лога)."""
    s = load_regime(df, config)
    if s is not None:
        df[REGIME_COL] = s
    return df


DTREND_COL: str = "dtrend_abs"        # растянутость дневного тренда |EMA5d−EMA20d|/close, %
DTREND_THR_COL: str = "dtrend_thr"    # плавающий порог: rolling-квантиль по прошлым дням


def cfg_dtrend(config: Optional[dict]) -> dict:
    """Секция `macross.dtrend_gate` (карта состояний §14: вход при растянутом дневном
    тренде хуже — ρ −0.138). Ключи: max_q (квантиль порога, напр. 0.67 = не входить в
    верхнем терциле растянутости), window_days (окно квантиля, дефолт 365), min_days (90)."""
    sec = ((config or {}).get("macross", {}) or {}).get("dtrend_gate") or {}
    return sec if sec.get("max_q") is not None else {}


def add_dtrend(df: DataFrame, config: Optional[dict]) -> DataFrame:
    """Колонки DTREND_COL/DTREND_THR_COL по ЗАКРЫТЫМ дням (без lookahead).

    День D (UTC) закрыт в D+1 00:00 → его значение доступно 4h-барам с date ≥ D+1.
    Порог — rolling-квантиль max_q растянутости за window_days прошлых дней,
    сдвинутый на 1 день (порог дня известен до его начала)."""
    sec = cfg_dtrend(config)
    if not sec or df.empty:
        return df
    day = (df.set_index("date").resample("1D", label="left", closed="left")
           .agg({"close": "last"}).dropna())
    e5 = day["close"].ewm(span=5, adjust=False).mean()
    e20 = day["close"].ewm(span=20, adjust=False).mean()
    d_abs = ((e5 - e20).abs() / day["close"] * 100.0)
    window = int(sec.get("window_days", 365))
    thr = d_abs.rolling(window, min_periods=int(sec.get("min_days", 90))).quantile(
        float(sec["max_q"]))
    # значения дня D доступны со следующего дня; порог считается по дням ДО D включительно,
    # но применяется со дня D+1 → оба ряда сдвигаем на сутки вперёд по времени доступности
    avail = d_abs.index + pd.Timedelta(days=1)
    m = pd.DataFrame({"avail": avail, DTREND_COL: d_abs.values, DTREND_THR_COL: thr.values})
    # dtype ключей выравниваем: feather-даты бывают ms, ресэмпл даёт us (MergeError)
    left = df[["date"]].copy()
    left["date"] = left["date"].astype("datetime64[us, UTC]")
    m["avail"] = m["avail"].astype("datetime64[us, UTC]")
    out = pd.merge_asof(left, m, left_on="date", right_on="avail", direction="backward")
    df[DTREND_COL] = out[DTREND_COL].values
    df[DTREND_THR_COL] = out[DTREND_THR_COL].values
    return df


def entry_gate(df: DataFrame, config: Optional[dict]) -> tuple[pd.Series, pd.Series]:
    """
    Маски «лонг разрешён» / «шорт разрешён» по состоянию на баре сигнала.

    NaN `vol_rank` (окно не набрано) и NaN `regime_bad_prob` (детектора на этих датах нет)
    гейт НЕ срабатывает — вход разрешён, как без флага (иначе гейт незаметно режет старт года).
    """
    idx = df.index
    long_ok = pd.Series(True, index=idx)
    short_ok = pd.Series(True, index=idx)
    vs = cfg_vol_state(config)
    if vs and VOL_COL in df.columns:
        t_long, t_short = _thr(vs, "gate_long"), _thr(vs, "gate_short")
        if t_long is not None:
            long_ok &= ~(df[VOL_COL] > t_long)
        if t_short is not None:
            short_ok &= ~(df[VOL_COL] > t_short)
    dt = cfg_dtrend(config)
    if dt and DTREND_COL in df.columns:
        # NaN (окно не набрано) — вход разрешён, как у остальных гейтов
        stretched = df[DTREND_COL] > df[DTREND_THR_COL]
        long_ok &= ~stretched.fillna(False)
        short_ok &= ~stretched.fillna(False)
    rg = cfg_regime(config)
    if rg and REGIME_COL in df.columns:
        p = _thr(rg, "gate_p")
        if p is not None:
            bad = df[REGIME_COL] > p
            long_ok &= ~bad
            short_ok &= ~bad
    return long_ok, short_ok


def log_signals(df: DataFrame, config: Optional[dict], ml_ok: Optional[pd.Series],
                gated: pd.Series, tag: str) -> None:
    """
    Строки `VOLSTATE <tag> <дата> dir=<±1> vr=<ранг> rb=<prob|na> ml=<0/1|-> gate=<0/1>`
    для каждого бара креста — паритет с `vol_at_entry.py` и квинтили для bt-analyst.
    gate=1 означает «вход ЗАПРЕЩЁН состоянием».
    """
    vs = cfg_vol_state(config)
    if not vs or not bool(vs.get("log_entries", True)) or VOL_COL not in df.columns:
        return
    ev = df.index[df["cross_dir"] != 0]
    if "do_predict" in df.columns:
        ev = ev[df.loc[ev, "do_predict"].astype(bool).to_numpy()]
    rb = df[REGIME_COL] if REGIME_COL in df.columns else None
    for i in ev:
        d = df.at[i, "date"]
        vr = df.at[i, VOL_COL]
        line = (f"VOLSTATE {tag} {pd.Timestamp(d).strftime('%Y-%m-%dT%H:%M')} "
                f"dir={int(df.at[i, 'cross_dir']):+d} vr={vr:.4f}" if pd.notna(vr) else
                f"VOLSTATE {tag} {pd.Timestamp(d).strftime('%Y-%m-%dT%H:%M')} "
                f"dir={int(df.at[i, 'cross_dir']):+d} vr=nan")
        if rb is not None:
            v = rb.at[i]
            line += f" rb={v:.4f}" if pd.notna(v) else " rb=na"
        line += f" ml={int(bool(ml_ok.at[i]))}" if ml_ok is not None else " ml=-"
        line += f" gate={int(bool(gated.at[i]))}"
        logger.info(line)
    logger.info(f"VOLSTATE {tag} итого крестов {len(ev)}, запрещено состоянием "
                f"{int(gated.loc[ev].sum())}")
