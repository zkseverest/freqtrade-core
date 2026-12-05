"""
Extrema → Extrema — единая точка истины детекторов экстремумов, ног свинга и событий P3
(бриф `agent/factory/briefs/Extrema_Swing_2026-10.md` §1–§3; журнал `user-data-ai/strategies/Extrema_Swing_Research.md`).

Правила модуля (как `ici_core`):
  * формулы индикаторов — только `mr_core` / `ici_core` (ATR14 Уайлдера, EMA, RSI, ранг волы, дневной режим); новых окон нет;
  * экстремумы — только ПОДТВЕРЖДЁННЫЕ: ZigZag `analytics/waves/zigzag.py` (бар подтверждения `conf_idx`) и метка `ext_O`
    (`mr_labels.ext_smoothed`: argrelextrema порядка O) с причинным подтверждением на баре i + O (`ici_core.ext_confirmed`);
  * вход — по open бара, следующего за баром подтверждения (c + 1); выход ноги — по open бара c_{i+1} + 1;
  * издержки — `ici_core.COST_RT` (0.12 % за круг, 0.06 % / сторона).

Два детектора экстремумов (решение пользователя 21.10 — обе оси):
  zz<thr><src> — ZigZag по порогу thr × ATR14(t−1), источник hl (high / low) или close; пивоты чередуются по построению;
  ext<O>       — подтверждённые локальные минимумы low / максимумы high порядка O. Чередование: в порядке подтверждения;
                 экстремум того же вида, что последний принятый, не переключает ногу — он лишь обновляет цену / бар пивота,
                 если глубже (как ZigZag: пивот = крайняя точка между переключениями, переключение = первое подтверждение
                 противоположного вида). Бар, подтверждённый одновременно и как минимум, и как максимум (outside-бар), даёт
                 только вид, противоположный последнему принятому.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from analytics.signals import ici_core as ic
from analytics.signals import mr_core as mc
from analytics.waves.zigzag import zigzag_atr

COST_RT: float = ic.COST_RT
ZZ_VARIANTS: Dict[str, Tuple[float, str]] = {          # опорный zz20hl; соседи по одной оси (редкая сетка)
    "zz20hl": (2.0, "hl"), "zz15hl": (1.5, "hl"), "zz30hl": (3.0, "hl"), "zz20cl": (2.0, "close"),
}
EXT_VARIANTS: Dict[str, int] = {"ext6": 6, "ext12": 12}  # опорный ext6
DETECTORS: Tuple[str, ...] = tuple(ZZ_VARIANTS) + tuple(EXT_VARIANTS)
# первый год теста пар с поздним листингом — те же значения, что `analytics/runs/mr_range/mr_stand.py` FIRST_YEAR
FIRST_YEAR: Dict[str, int] = {"ARPA": 2023, "OP": 2023, "SUI": 2024, "TAO": 2025, "POL": 2025}
PIV_COLS = ["idx", "price", "kind", "conf_idx"]


# ----------------------------------------------------------------------------------------------
# Детекторы экстремумов
# ----------------------------------------------------------------------------------------------
def pivots_zigzag(df: pd.DataFrame, thr: float, source: str = "hl", atr14: np.ndarray | None = None) -> pd.DataFrame:
    """Подтверждённые пивоты ZigZag (idx, price, kind +1 max / −1 min, conf_idx). Тот же вызов, что
    `ici_core.build_context(df, +1)["zz"]` (кадр из numpy-рядов high / low / close / ATR14) — регрессия S4 бит-в-бит."""
    a = mc.atr(df, 14).to_numpy(float) if atr14 is None else atr14
    zz_df = pd.DataFrame({"high": df["high"].to_numpy(float), "low": df["low"].to_numpy(float),
                          "close": df["close"].to_numpy(float), "atr": a})
    return zigzag_atr(zz_df, thr, source).reset_index(drop=True)


def ext_raw(df: pd.DataFrame, O: int) -> Tuple[np.ndarray, np.ndarray]:
    """Бары подтверждения t (= i + O) локальных минимумов low и максимумов high порядка O (`ici_core.ext_confirmed`)."""
    hi, lo = df["high"].to_numpy(float), df["low"].to_numpy(float)
    return np.flatnonzero(ic.ext_confirmed(lo, O, False)), np.flatnonzero(ic.ext_confirmed(hi, O, True))


def ext_label_from_confirmed(df: pd.DataFrame, O: int) -> np.ndarray:
    """Метка `ext_O`, собранная из ПРИЧИННО подтверждённых экстремумов (для регрессии с `mr_labels.ext_smoothed`):
    −1 на барах минимумов, +1 на барах максимумов (максимум перекрывает минимум, как в `ext_smoothed`), то же
    гауссово сглаживание и NaN-края 2·O."""
    from scipy.ndimage import gaussian_filter1d
    from analytics.signals import mr_labels
    n = len(df)
    tmin, tmax = ext_raw(df, O)
    lab = np.zeros(n, dtype=float)
    lab[tmin - O] = -1.0
    lab[tmax - O] = 1.0
    sigma = max(1.0, O / 4.0)
    sm = np.clip(gaussian_filter1d(lab, sigma=sigma) / mr_labels._impulse_peak(sigma), -1.0, 1.0)
    sm[: 2 * O] = np.nan
    sm[max(0, n - 2 * O):] = np.nan
    return sm


def pivots_ext(df: pd.DataFrame, O: int) -> pd.DataFrame:
    """Чередующаяся последовательность подтверждённых экстремумов `ext_O` (см. правило чередования в шапке модуля)."""
    hi, lo = df["high"].to_numpy(float), df["low"].to_numpy(float)
    tmin, tmax = ext_raw(df, O)
    ev = sorted([(int(t), -1) for t in tmin] + [(int(t), 1) for t in tmax])
    piv: list[list] = []
    i = 0
    while i < len(ev):
        t = ev[i][0]
        kinds = [k for tt, k in ev[i:i + 2] if tt == t]
        i += len(kinds)
        if len(kinds) == 2:                                # outside-бар: оба вида на одном баре
            kinds = [-piv[-1][2]] if piv else []
        for k in kinds:
            b = t - O
            p = lo[b] if k < 0 else hi[b]
            if piv and piv[-1][2] == k:
                if (k < 0 and p < piv[-1][1]) or (k > 0 and p > piv[-1][1]):
                    piv[-1][0], piv[-1][1] = b, p          # глубже — обновить пивот, бар подтверждения (переключения) прежний
                continue
            piv.append([b, p, k, t])
    return pd.DataFrame(piv, columns=PIV_COLS)


def pivots(df: pd.DataFrame, det: str, atr14: np.ndarray | None = None) -> pd.DataFrame:
    """Пивоты детектора по имени (`DETECTORS`)."""
    if det in ZZ_VARIANTS:
        thr, src = ZZ_VARIANTS[det]
        return pivots_zigzag(df, thr, src, atr14)
    return pivots_ext(df, EXT_VARIANTS[det])


# ----------------------------------------------------------------------------------------------
# Ноги свинга и их «торговля» (P1; бриф §3 P1)
# ----------------------------------------------------------------------------------------------
def legs(df: pd.DataFrame, piv: pd.DataFrame, atr14: np.ndarray, full: bool = True) -> pd.DataFrame:
    """Нога i: P_i → P_{i+1}. Сторона s = +1 от минимума (лонг), −1 от максимума. «Торговля ноги»: вход open[c_i + 1],
    выход open[c_{i+1} + 1] (сделки идут встык — система «переворот на подтверждении»).

    Колонки: c (бар подтверждения P_i), e / x (бары входа / выхода), s, L (|p_{i+1} − p_i| / ATR14[idx_i]),
    dur (idx_{i+1} − idx_i, бары), hold (x − e), gross / cost / net (в ATR14[c_i]), cr (net / L — дословно брифа),
    cr_px (то же в цене: (s·(выход − вход) − 0.0012·вход) / |p_{i+1} − p_i|), mae (ход против от входа по low / high
    баров e … x−1, ATR14[c_i]), rem (s·(p_{i+1} − вход) / ATR14[c_i] — ход, оставшийся до следующего пивота после
    подтверждения), lag (s·(вход − p_i) / ATR14[c_i] — съедено лагом), net_pct (s·(выход − вход)/вход − 0.0012).
    full=False — без mae (плацебо: нужен только cr / net)."""
    n = len(df)
    o, h, l = df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float)
    idx, price, kind, conf = (piv[c].to_numpy() for c in PIV_COLS)
    m = len(piv)
    if m < 2:
        return pd.DataFrame()
    e = conf[:-1].astype(int) + 1
    x = conf[1:].astype(int) + 1
    ok = (x < n) & (e < x)
    i0 = np.flatnonzero(ok)
    if len(i0) == 0:
        return pd.DataFrame()
    e, x = e[ok], x[ok]
    s = -kind[:-1][ok].astype(float)
    c = conf[:-1][ok].astype(int)
    p0, p1 = price[:-1][ok].astype(float), price[1:][ok].astype(float)
    ia, ib = idx[:-1][ok].astype(int), idx[1:][ok].astype(int)
    ac, ai = atr14[c], atr14[ia]
    en, ex = o[e], o[x]
    gross = s * (ex - en) / ac
    cost = COST_RT * en / ac
    net = gross - cost
    L = np.abs(p1 - p0) / ai
    if full:                                           # MAE по барам e … x−1
        lo_min = np.array([l[a:b].min() for a, b in zip(e, x)])
        hi_max = np.array([h[a:b].max() for a, b in zip(e, x)])
        mae = np.where(s > 0, en - lo_min, hi_max - en) / ac
    else:
        mae = np.full(len(e), np.nan)
    out = pd.DataFrame({
        "leg": i0, "c": c, "e": e, "x": x, "idx0": ia, "idx1": ib, "s": s.astype(int), "p0": p0, "p1": p1,
        "L": L, "dur": ib - ia, "hold": x - e, "gross": gross, "cost": cost, "net": net,
        "cr": net / L, "cr_px": (s * (ex - en) - COST_RT * en) / np.abs(p1 - p0),
        "mae": np.where(np.isfinite(mae), np.maximum(mae, 0.0), np.nan), "rem": s * (p1 - en) / ac, "lag": s * (en - p0) / ac,
        "net_pct": s * (ex - en) / en - COST_RT,
    })
    return out[np.isfinite(out["net"]) & np.isfinite(out["L"]) & (out["L"] > 0)].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Плацебо (1) P1: перемешивание лог-доходностей блоками по 5 дней внутри года
# ----------------------------------------------------------------------------------------------
def block_shuffle(df: pd.DataFrame, rng: np.random.Generator, tf: str, block_days: int = 5) -> pd.DataFrame:
    """Синтетический ряд: бары описаны относительно предыдущего закрытия (log o/c₋₁, h/c₋₁, l/c₋₁, c/c₋₁ и объём),
    внутри каждого календарного года порядок блоков по block_days дней случайно переставлен, цены восстановлены
    накоплением от первого закрытия. Сохраняет внутрибарную форму и кластеры волатильности внутри блока, рушит
    структуру свинга между блоками. Индекс (даты) не меняется."""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = df["volume"].to_numpy(float)
    pc = np.empty_like(c)
    pc[0] = o[0]
    pc[1:] = c[:-1]
    rel = np.log(np.vstack([o / pc, h / pc, l / pc, c / pc]))       # 4 × n
    B = block_days * mc.bars_per_day(tf)
    years = df.index.year.to_numpy()
    perm = np.arange(len(c))
    for y in np.unique(years):
        pos = np.flatnonzero(years == y)
        blocks = [pos[k:k + B] for k in range(0, len(pos), B)]
        order = rng.permutation(len(blocks))
        perm[pos] = np.concatenate([blocks[j] for j in order])
    rel = rel[:, perm]
    cc = c[0] * np.exp(np.cumsum(rel[3]) - rel[3][0])             # первое закрытие сохраняется
    pcs = np.empty_like(cc)
    pcs[0] = cc[0] / np.exp(rel[3][0])
    pcs[1:] = cc[:-1]
    out = pd.DataFrame({"open": pcs * np.exp(rel[0]), "high": pcs * np.exp(rel[1]), "low": pcs * np.exp(rel[2]),
                        "close": cc, "volume": v[perm]}, index=df.index)
    return out


# ----------------------------------------------------------------------------------------------
# P3: события лонга от экстремума отклонения и условия
# ----------------------------------------------------------------------------------------------
P3_GAP: int = 24                                         # зазор между событиями, бары 2h (как ETH-претест и ICI)
SESSION_H: Tuple[int, int] = (3, 11)                     # вход (open бара входа) в [3, 11) UTC


def p3_triggers(df: pd.DataFrame, tf: str = "2h") -> Dict[str, np.ndarray]:
    """Триггеры P3 (лонг): dev — первый бар состояния close ≤ EMA50 − 1·ATR14; k2 — сигнал K2 узла 388 (RSI14 вверх
    через 25, `mr_core.entry_masks`). Прореживание (зазор P3_GAP) — снаружи (`ici_core.select_events`)."""
    ind = mc.build_indicators(df, tf)
    st = (df["close"] <= ind["ema50"] - 1.0 * ind["atr14"]).fillna(False).to_numpy(bool)
    dev = st & ~np.concatenate([[False], st[:-1]])
    k2, _, _ = mc.entry_masks(df, ind, "K2", {"lo": 25.0, "hi": 75.0})
    return {"dev": dev, "k2": k2.to_numpy(bool)}


def funding_on_bars(rate: pd.DataFrame, index: pd.DatetimeIndex) -> np.ndarray:
    """Последняя известная ставка фандинга на баре: ставка с меткой ≤ времени открытия бара (ffill) — как стенд MR
    (`mr_stand.load_pair`: reindex на сетку ТФ, method=ffill); решение на закрытии бара, ставка известна заранее."""
    col = "funding_rate" if "funding_rate" in rate.columns else "open"
    r = rate[["date", col]].copy()
    r["date"] = pd.to_datetime(r["date"], utc=True)
    r = r.drop_duplicates("date").sort_values("date").set_index("date")[col]
    return r.reindex(index, method="ffill").to_numpy(float)


def run_ids(mask: np.ndarray) -> np.ndarray:
    """Номер серии подряд идущих True (эпизод); −1 вне серии."""
    m = np.asarray(mask, dtype=bool)
    start = m & ~np.concatenate([[False], m[:-1]])
    ids = np.cumsum(start) - 1
    return np.where(m, ids, -1)


# ----------------------------------------------------------------------------------------------
# Цикл 2 (бриф `Extrema_Swing_v2_2026-10.md` §2): сигналы входа у подтверждённого экстремума и признаки фильтров D1–D8
# ----------------------------------------------------------------------------------------------
FB_BODY: float = 0.6                                     # «полнотелый» бар: тело ≥ 60 % диапазона (как p1_filters H1)
SIG_COLS = ["c", "s", "a_bar", "a_px", "p1_px", "p2_px", "nxt_c", "atr_c",
            "str20", "vrank", "hl", "corr", "rngA", "lag", "ax", "rg", "volc", "fb", "hour_e", "fund"]


def _run_len(m: np.ndarray) -> np.ndarray:
    """Длина серии подряд идущих True, заканчивающейся на баре (0 вне серии)."""
    idx = np.arange(len(m))
    last_false = np.maximum.accumulate(np.where(~m, idx, -1))
    return np.where(m, idx - last_false, 0)


def bar_features(df: pd.DataFrame, tf: str, fund: np.ndarray | None = None) -> Dict[str, np.ndarray]:
    """Ряды по барам для признаков сигналов (один расчёт на пару × ТФ; формулы — `mr_core` / `ici_core`):
    ATR14 и ATR3 Уайлдера, EMA20, ранг ATR % за 365 дней (как p1_swing), дневной режим EMA50/200 по закрытым дням,
    объём к MA20 и серии полнотелых баров (как p1_filters H1 / H2), час UTC бара, ставка фандинга на баре."""
    o, h, l, cl, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    atr14 = mc.atr(df, 14).to_numpy(float)
    bpd = mc.bars_per_day(tf)
    rng = np.maximum(h - l, 1e-12)
    body = cl - o
    return {
        "o": o, "h": h, "l": l, "cl": cl, "atr14": atr14,
        "atr3": mc.atr(df, 3).to_numpy(float),
        "ema20": mc.ema(df["close"], 20).to_numpy(float),
        "vrank": mc.rolling_rank(pd.Series(atr14 / cl, index=df.index), 365 * bpd, 90 * bpd).to_numpy(float),
        "reg": ic.project_daily(ic.daily_regime_states(df), df.index)["ema50_200"].to_numpy(float),
        "volr": v / pd.Series(v).rolling(20, min_periods=20).mean().to_numpy(),
        "run_up": _run_len((body > 0) & (body / rng >= FB_BODY)),
        "run_dn": _run_len((body < 0) & (-body / rng >= FB_BODY)),
        "hour": df.index.hour.to_numpy(),
        "fund": fund if fund is not None else np.full(len(df), np.nan),
    }


def signal_table(df: pd.DataFrame, det: str, bf: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Сигналы входа: по одному на каждый пивот детектора (переключение ноги), бар сигнала c = conf_idx, сторона
    s = −kind (лонг от минимума, шорт от максимума), вход open[c + 1] — снаружи. bf — `bar_features` этой пары × ТФ.

    Все признаки — ТОЛЬКО по барам ≤ c (урок про заглядывание, журнал §6 «анализ фильтров»):
      a_bar / a_px — экстремум A, каким он известен на c: у ZigZag пивот окончателен на баре подтверждения; у `ext_O`
                     A = первое подтверждение (бар c − O, цена low / high этого бара) — последующее углубление того же
                     вида (правило чередования `pivots_ext`) в признаки не попадает;
      p1_px / p2_px — предыдущий пивот (противоположного вида) и пивот перед ним (того же вида, что A); к бару c оба
                     окончательны (пивот меняется, только пока он последний принятый);
      nxt_c        — бар подтверждения следующего пивота (выход «переворот»); −1 — нет в данных;
      str20  D1 растянутость: s · (close[c] − EMA20[c]) / ATR14[c];
      vrank  D2 ранг ATR % за 365 дней (как p1_swing);
      hl     D3 s · (a_px − p2_px): > 0 — HL (лонг) / LH (шорт), < 0 — LL / HH;
      corr   D4 коррекция |a_px − p1_px| / |p1_px − p2_px| (предыдущая нога к ноге перед ней, в цене);
      rngA   D5 диапазон бара A в ATR14 того же бара;
      lag    D6 съедено подтверждением: s · (close[c] − a_px) / ATR14[c] (close сигнального бара, не open входа);
      ax     D7 ATR3 / ATR14 на c;
      rg     D8 s · дневной режим EMA50/200 (`ici_core.daily_regime_states`, закрытые дни): +1 по режиму, −1 против;
      volc   контроль: объём c / MA20 объёма; fb — контроль: серия полнотелых баров в сторону ноги, заканчивающаяся на c;
      hour_e контроль: час UTC бара входа c + 1; fund — ставка фандинга на c (лонг «в сторону» при f < 0, шорт при f > 0).
    """
    h, l, cl, atr14 = bf["h"], bf["l"], bf["cl"], bf["atr14"]
    n = len(cl)
    piv = pivots(df, det, atr14)
    if len(piv) == 0:
        return pd.DataFrame(columns=SIG_COLS)
    kind = piv["kind"].to_numpy(int)
    c = piv["conf_idx"].to_numpy(int)
    price = piv["price"].to_numpy(float)
    s = -kind
    if det in EXT_VARIANTS:
        a_bar = c - EXT_VARIANTS[det]
        a_px = np.where(kind < 0, l[a_bar], h[a_bar])
    else:
        a_bar = piv["idx"].to_numpy(int)
        a_px = price.copy()
    p1_px = np.concatenate([[np.nan], price[:-1]])
    p2_px = np.concatenate([[np.nan, np.nan], price])[:len(price)]
    ac = atr14[c]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({
            "c": c, "s": s, "a_bar": a_bar, "a_px": a_px, "p1_px": p1_px, "p2_px": p2_px,
            "nxt_c": np.concatenate([c[1:], [-1]]), "atr_c": ac,
            "str20": s * (cl[c] - bf["ema20"][c]) / ac,
            "vrank": bf["vrank"][c],
            "hl": s * (a_px - p2_px),
            "corr": np.abs(a_px - p1_px) / np.abs(p1_px - p2_px),
            "rngA": (h[a_bar] - l[a_bar]) / atr14[a_bar],
            "lag": s * (cl[c] - a_px) / ac,
            "ax": bf["atr3"][c] / ac,
            "rg": s * bf["reg"][c],
            "volc": bf["volr"][c],
            "fb": np.where(s > 0, bf["run_up"][c], bf["run_dn"][c]),
            "hour_e": np.where(c + 1 < n, bf["hour"][np.minimum(c + 1, n - 1)], -1),
            "fund": bf["fund"][c],
        })
    return out


# фильтры D1–D8 и контрольные строки цикла 2 (бриф `Extrema_Swing_v2_2026-10.md` §2): имя → (колонка `signal_table`, оператор,
# порог); одна точка истины для стенда `analytics/runs/extrema/extrema_stand.py` и движка `strategies_extrema/ExtremaSwingBaseline.py`
FILTERS: Dict[str, Tuple[str, str, object]] = {
    "str1": ("str20", ">=", 1.0), "str2": ("str20", ">=", 2.0), "str3": ("str20", ">=", 3.0),        # D1
    "vr33": ("vrank", ">=", 0.33), "vr67": ("vrank", ">=", 0.67), "vr90": ("vrank", ">=", 0.9),     # D2
    "hl": ("hl", ">", 0.0), "ll": ("hl", "<", 0.0),                                                  # D3
    "cr38": ("corr", "in", (0.3, 0.8)), "cr51": ("corr", "in", (0.5, 1.0)),                          # D4
    "ra15": ("rngA", ">=", 1.5), "ra25": ("rngA", ">=", 2.5),                                        # D5
    "lag1": ("lag", "<=", 1.0), "lag2": ("lag", "<=", 2.0), "lag4": ("lag", "<=", 4.0),              # D6
    "ax08": ("ax", "<=", 0.8), "ax13": ("ax", ">=", 1.3),                                            # D7
    "rgw": ("rg", ">", 0.0), "rga": ("rg", "<", 0.0),                                                # D8 по режиму / против
    "vol15": ("volc", ">=", 1.5), "fb2": ("fb", ">=", 2), "sess": ("hour_e", "hin", (3, 11)),        # контрольные строки
    "fund": ("fund", "with", 0.0),
}


def filter_mask(sig: pd.DataFrame, f: str) -> np.ndarray:
    """Маска сигналов `signal_table` по фильтрам узла: «off» или имена `FILTERS` через «+» (NaN признака → сигнал отброшен)."""
    m = np.ones(len(sig), dtype=bool)
    if f == "off":
        return m
    for fn in f.split("+"):
        col, op, thr = FILTERS[fn]
        x = sig[col].to_numpy(float)
        with np.errstate(invalid="ignore"):
            if op == ">=":
                m &= x >= thr
            elif op == "<=":
                m &= x <= thr
            elif op == ">":
                m &= x > thr
            elif op == "<":
                m &= x < thr
            elif op == "in":
                m &= (x >= thr[0]) & (x <= thr[1])
            elif op == "hin":
                m &= (x >= thr[0]) & (x < thr[1])
            elif op == "with":                                         # фандинг в сторону сделки
                s = sig["s"].to_numpy(float)
                m &= np.where(s > 0, x < 0, x > 0) & np.isfinite(x)
            else:
                raise ValueError(op)
    return m


# ==============================================================================================
# Цикл 3 (бриф `agent/factory/briefs/Extrema_Swing_v3_2026-10.md` §1; журнал §1a.4): семь медвежьих сетапов Z1–Z7.
# Добавлено 23.10 директором factory-extrema3; функции циклов 1–2 выше не менялись.
#
# Соглашения:
#   * Z1 описан в знаковом пространстве `ici_core` (лонг-описание; sgn = −1 — зеркальные ряды hi = −low, lo = −high,
#     close = −close, open = −open): «режим в сторону сделки, ретест средней со стороны сделки, свеча / пробой в сторону
#     сделки». sgn = −1 — шорт пользователя (Death Cross, ретест снизу); sgn = +1 — контрольное зеркало (Golden Cross,
#     ретест сверху). Средние линейны: EMA(−close) = −EMA(close).
#   * Z2–Z7 — только шорт, записаны в обычных ценах (как текст пользователя); уровни на выходе переводятся в знаковое
#     пространство стенда (stop_s = −стоп, sup_s = −опора).
#   * все условия — по закрытым барам ТФ входа; старшие ТФ (день, 4h, неделя) — закрытые периоды со сдвигом на период
#     (`htf_project`, как `ici_core.daily_regime_states`); экстремумы ZigZag 2 ATR — только подтверждённые к бару t − 1;
#     фандинг — последняя известная ставка (`funding_on_bars`), серия расчётов подряд — по строкам расчётов;
#   * триггер — бар t, по закрытию которого принимается решение; вход open[t + 1] (снаружи);
#   * стоп структурный = экстремум окна сетапа (от бара структуры до бара триггера) + 0.5 ATR14[t]
#     (в знаковом пространстве — минимум lo окна − 0.5 ATR14[t]).
# Выход `z_detect` — массивы длины n: trig — бары триггера; armed — окно сетапа (популяция плацебо (б) «случайный бар окна
# сетапа»); regime — режим (популяция плацебо (а) «тот же режим»; None — режима нет: все бары); stop_s / sup_s — структурный
# стоп и «следующая опора» (min low 20 дней) в знаковом пространстве на барах триггера; imp — высота импульса в цене (Z5).
# ==============================================================================================
Z_SETUPS: Tuple[str, ...] = ("Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7")
# опорные значения (бриф v3 §1, жирным) и допустимые значения осей — только из брифа («не мельчить»)
Z_DEFAULTS: Dict[str, Dict[str, object]] = {
    "Z1": {"M": "e50d", "rg": "auto", "rl": "since", "rt": "first", "tr": "a", "vol": 0, "fw": 3},
    "Z2": {"f": 0.0005, "k": 2, "w": "rsi", "rsi": 70.0, "tr": "brk"},
    "Z3": {"L": "h20d", "brk": "high", "vol": 0, "asia": 0, "tr": "close", "rg": "off"},
    "Z4": {"L": "zz", "cand": 0},
    "Z5": {"imp": 0.10, "fund": 0, "tr": "brk"},
    "Z6": {"L": "w1", "rsi": "2h"},
    "Z7": {"rise": 0.20, "f": 0.0005, "body": 1.5, "tr": "close"},
}
Z_ALLOWED: Dict[str, Dict[str, Tuple]] = {
    # M — какая средняя; rg — ТФ режима (auto = ТФ средней) или off (контроль «без креста»); rl — правило «закрытие ниже обеих
    # средних»: since — было закрытие ТФ режима ниже обеих средних с начала эпизода креста, lit — последнее закрытое
    # ниже обеих (дословное чтение, контрольная строка); rt — тип ретеста; tr — триггер (а / б / в); vol — объём ≥ 1.5 × MA20;
    # fw — окно «ложного пробоя» в барах ТФ входа (цикл 4, бриф v4 §2: 6 — сосед только на ТФ входа 4h); e100_4h — цикл 4 (бриф v4 §2)
    "Z1": {"M": ("e50d", "e200d", "e50_4h", "e200_4h", "e100_4h"), "rg": ("auto", "1d", "4h", "off"), "rl": ("since", "lit"),
           "rt": ("first", "any", "fake"), "tr": ("a", "b", "c"), "vol": (0, 1), "fw": (3, 6)},
    "Z2": {"f": (0.0005, 0.0003, 0.001), "k": (2, 1, 3), "w": ("rsi", "lh"), "rsi": (70.0, 75.0), "tr": ("brk", "eng")},
    "Z3": {"L": ("h20d", "zz", "h60d"), "brk": ("high", "close"), "vol": (0, 1), "asia": (0, 1), "tr": ("close", "retest"),
           "rg": ("off", "dc")},
    "Z4": {"L": ("zz", "m48"), "cand": (0, 1)},
    "Z5": {"imp": (0.10, 0.07, 0.15), "fund": (0, 1), "tr": ("brk", "retest")},
    "Z6": {"L": ("w1", "h20d", "h60d"), "rsi": ("2h", "4h")},
    "Z7": {"rise": (0.20, 0.15, 0.25), "f": (0.0005, 0.0003, 0.001), "body": (1.5, 1.0, 2.0), "tr": ("close", "retest")},
}
Z_TOUCH_ATR_D: float = 0.25          # Z1 касание: high ≥ M − 0.25 ATR_d
Z_RETEST_ATR: float = 0.25           # Z3 / Z4 / Z5 / Z7 ретест уровня: high ≥ L − 0.25 ATR
Z_SUP_DAYS: int = 20                 # «до следующей опоры»: min low 20 дней
Z_FUND_NEUTRAL: float = 0.0001       # Z2 выход «до нейтрального фандинга»: последняя ставка ≤ 0.01 %
STRUCT_PAD_Z: float = 0.5            # стоп структурный: экстремум окна + 0.5 ATR14 (как стенд цикла 2 STRUCT_PAD)
Z1_M: Dict[str, Tuple[str, int]] = {"e50d": ("1D", 50), "e200d": ("1D", 200), "e50_4h": ("4h", 50), "e200_4h": ("4h", 200),
                                     "e100_4h": ("4h", 100)}      # e100_4h — цикл 4 (бриф v4 §2), одно место для стенда и движка (#43)


def z_params(setup: str, var: str | Dict | None = None) -> Dict[str, object]:
    """Параметры варианта сетапа: опорные значения + переопределения «ключ:значение,…» (или dict); «ref» / None — опорный.
    Значения проверяются по `Z_ALLOWED` (только значения брифа)."""
    p = dict(Z_DEFAULTS[setup])
    if isinstance(var, dict):
        over = var
    elif var in (None, "", "ref"):
        over = {}
    else:
        over = dict(x.split(":", 1) for x in str(var).split(","))
    for k, v in over.items():
        assert k in Z_ALLOWED[setup], f"{setup}: ось {k}"
        d = Z_DEFAULTS[setup][k]
        if isinstance(d, float):
            val: object = float(v)
        elif isinstance(d, int):
            val = int(float(v))
        else:
            val = str(v)
        assert val in Z_ALLOWED[setup][k], f"{setup}: {k}={v} вне брифа"
        p[k] = val
    if setup == "Z1":
        assert not (p["rg"] == "off" and p["rt"] == "first"), "Z1 rg=off: «первый ретест после креста» не определён"
    return p


def z_var_key(setup: str, var: str | Dict | None) -> str:
    """Каноническая строка варианта: только отличия от опорного, ключи в порядке `Z_DEFAULTS`; «ref» — опорный."""
    p = z_params(setup, var)
    d = Z_DEFAULTS[setup]
    diff = [f"{k}:{p[k]}" for k in d if p[k] != d[k]]
    return ",".join(diff) if diff else "ref"


def htf_bars(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Бары старшего ТФ из баров ТФ входа: 1D / 4h — `resample` (метка слева, как `ici_core._daily`); 1W — календарная
    неделя с понедельника 00:00 UTC."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    x = df[["open", "high", "low", "close"]].dropna()
    if rule == "1W":
        wk = x.index.normalize() - pd.to_timedelta(x.index.dayofweek, unit="D")
        return x.groupby(wk).agg(agg).dropna()
    return x.resample(rule).agg(agg).dropna()


def htf_project(s: pd.Series, index: pd.DatetimeIndex) -> np.ndarray:
    """Значение последнего ЗАКРЫТОГО периода старшего ТФ на барах ТФ входа: сдвиг на период + ffill (как `project_daily`)."""
    return s.shift(1).reindex(index, method="ffill").to_numpy(float)


def funding_run(rate: pd.DataFrame | None, index: pd.DatetimeIndex, thr: float) -> np.ndarray:
    """Число расчётов фандинга подряд со ставкой ≥ thr, заканчивающихся последним известным на баре расчётом (0 — нет)."""
    if rate is None or len(rate) == 0:
        return np.zeros(len(index))
    col = "funding_rate" if "funding_rate" in rate.columns else "open"
    r = rate[["date", col]].copy()
    r["date"] = pd.to_datetime(r["date"], utc=True)
    r = r.drop_duplicates("date").sort_values("date").set_index("date")[col]
    run = _run_len((r >= thr).to_numpy(bool))
    return pd.Series(run.astype(float), index=r.index).reindex(index, method="ffill").fillna(0.0).to_numpy(float)


def z_context(df: pd.DataFrame, tf: str, fund_raw: pd.DataFrame | None = None, htf_df: pd.DataFrame | None = None) -> Dict:
    """Общие ряды пары × ТФ для детекторов Z (ленивый кэш `_c`): OHLCV, ATR14, дневной ATR14 (закрытые дни), MA20 объёма,
    час UTC, фандинг на баре; старшие ТФ, ZigZag, свечи — по запросу.
    htf_df — источник баров старших ТФ (день / 4h / неделя) и дневного режима, если история ТФ входа короче (15m / 30m — с 2021-06,
    прогрев EMA200 дневной к 2022 не набирается, #44): тот же ряд пары на 2h с 2020 года; None — бары самого ТФ входа."""
    o, h, l, c, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    src = df if htf_df is None else htf_df
    atr_d = (ic.daily_atr(df).to_numpy(float) if htf_df is None
             else htf_project(mc.atr(htf_bars(src, "1D"), 14), df.index))
    return {"df": df, "tf": tf, "n": len(df), "index": df.index, "bpd": mc.bars_per_day(tf), "htf_src": src,
            "o": o, "h": h, "l": l, "c": c, "v": v,
            "atr": mc.atr(df, 14).to_numpy(float), "atr_d": atr_d,
            "vma20": pd.Series(v).rolling(20, min_periods=20).mean().to_numpy(float),
            "hour": df.index.hour.to_numpy(), "fund_raw": fund_raw,
            "fund": funding_on_bars(fund_raw, df.index) if fund_raw is not None else np.full(len(df), np.nan), "_c": {}}


def _zc(zc: Dict, key: Tuple, fn):
    """Ленивый кэш контекста."""
    if key not in zc["_c"]:
        zc["_c"][key] = fn()
    return zc["_c"][key]


def _htf(zc: Dict, rule: str, what: str) -> np.ndarray:
    """Ряд старшего ТФ (rule 1D / 4h / 1W) на барах ТФ входа: e<N> — EMA N закрытий, close, high, rsi14."""
    def f() -> np.ndarray:
        b = _zc(zc, ("htfbars", rule), lambda: htf_bars(zc["htf_src"], rule))
        if what.startswith("e"):
            s = mc.ema(b["close"], int(what[1:]))
        elif what == "rsi14":
            s = mc.rsi(b["close"], 14)
        else:
            s = b[what]
        return htf_project(s, zc["index"])
    return _zc(zc, ("htf", rule, what), f)


def _zz_last(zc: Dict, kind: int) -> Tuple[np.ndarray, np.ndarray]:
    """Последний подтверждённый (conf_idx ≤ t − 1) пивот ZigZag 2 ATR (hl) вида kind (+1 максимум / −1 минимум) в обычных
    ценах: (цена, бар пивота) на каждом баре; NaN / −1 до первого."""
    def f() -> Tuple[np.ndarray, np.ndarray]:
        n = zc["n"]
        piv = pivots_zigzag(zc["df"], 2.0, "hl", zc["atr"])
        pk = piv[piv["kind"] == kind].sort_values("conf_idx")
        conf, price, idx = pk["conf_idx"].to_numpy(int), pk["price"].to_numpy(float), pk["idx"].to_numpy(int)
        pos = np.searchsorted(conf, np.arange(n) - 1, side="right") - 1
        ok = pos >= 0
        p_, i_ = np.full(n, np.nan), np.full(n, -1, dtype=int)
        p_[ok], i_[ok] = price[pos[ok]], idx[pos[ok]]
        return p_, i_
    return _zc(zc, ("zzlast", kind), f)


def _bear_engulf(o: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Медвежье поглощение: предыдущий бар бычий, текущий медвежий, тело текущего накрывает тело предыдущего."""
    o1, c1 = ic._shift(o, 1), ic._shift(c, 1)
    with np.errstate(invalid="ignore"):
        return (c1 > o1) & (c < o) & (o >= c1) & (c <= o1)


def _first_in_window(cond: np.ndarray, start: int, width: int) -> int:
    """Первый бар j ∈ [start, start + width] с cond[j]; −1 — нет."""
    if start >= len(cond):
        return -1
    k = np.flatnonzero(cond[start:min(len(cond), start + width + 1)])
    return int(start + k[0]) if len(k) else -1


def _out(zc: Dict, trig: np.ndarray, armed: np.ndarray, regime: np.ndarray | None, stop_s: np.ndarray,
         sup_s: np.ndarray, imp: np.ndarray | None = None) -> Dict[str, np.ndarray]:
    """Выход детектора: триггер только при конечных стопе и ATR; уровни — только на барах триггера."""
    n = zc["n"]
    trig = trig & np.isfinite(stop_s) & np.isfinite(zc["atr"])
    return {"trig": trig, "armed": armed, "regime": regime,
            "stop_s": np.where(trig, stop_s, np.nan), "sup_s": np.where(trig, sup_s, np.nan),
            "imp": np.where(trig, imp, np.nan) if imp is not None else np.full(n, np.nan)}


def _short_out(zc: Dict, trig: np.ndarray, armed: np.ndarray, regime: np.ndarray | None, stop: np.ndarray,
               imp: np.ndarray | None = None) -> Dict[str, np.ndarray]:
    """Выход шорт-детекторов Z2–Z7 (обычные цены) в знаковое пространство стенда."""
    sup = ic._roll_min(zc["l"], Z_SUP_DAYS * zc["bpd"])
    return _out(zc, trig, armed, regime, -stop, -sup, imp)


def _z1(zc: Dict, p: Dict, sgn: int) -> Dict[str, np.ndarray]:
    """Z1 «отскок от длинной средней при тренде вниз» в знаковом пространстве (sgn = −1 шорт, +1 зеркало-лонг).
    Режим: EMA50 > EMA200 ТФ режима (знаковые; для шорта — Death Cross), правило rl «закрытие ТФ режима ниже обеих
    средних» (since — было с начала эпизода креста; lit — последнее закрытое). Касание M (знаковые): lo ≤ M + 0.25 ATR_d и
    cl > M; тип first / any — при cl[t − 1] > M (подход со стороны сделки; first — первое касание в эпизоде креста), fake —
    cl < M на одном из fw предыдущих баров (опорное 3; цикл 4 — сосед 6 на 4h). Триггеры: (а) свеча отбоя на касании (PPR / пин / outside в сторону сделки или бар
    в сторону сделки с закрытием в крайней трети); (б) cl > max hi трёх баров до касания в окне ≤ 6 баров; (в) cl > M после
    cl < M в окне ≤ 6 баров. vol = 1 — фильтр «объём бара триггера ≥ 1.5 × MA20». Стоп — min lo [касание … триггер] − 0.5 ATR."""
    n, df = zc["n"], zc["df"]
    o, h, l, c, v = zc["o"], zc["h"], zc["l"], zc["c"], zc["v"]
    hi, lo, cl, op = (h, l, c, o) if sgn > 0 else (-l, -h, -c, -o)
    mtf, mper = Z1_M[str(p["M"])]
    M = sgn * _htf(zc, mtf, f"e{mper}")
    atr, tol = zc["atr"], Z_TOUCH_ATR_D * zc["atr_d"]
    if p["rg"] == "off":
        regime = np.isfinite(M)
        armed_r = regime.copy()
    else:
        rtf = mtf if p["rg"] == "auto" else {"1d": "1D", "4h": "4h"}[str(p["rg"])]
        e50, e200 = sgn * _htf(zc, rtf, "e50"), sgn * _htf(zc, rtf, "e200")
        cR = sgn * _htf(zc, rtf, "close")
        with np.errstate(invalid="ignore"):
            regime = (e50 > e200) & np.isfinite(e50) & np.isfinite(e200)
            beyond = regime & (cR > np.maximum(e50, e200))       # знаковое «выше обеих» = шорт «закрытие ниже обеих»
        if p["rl"] == "since":
            armed_r = regime & pd.Series(beyond).groupby(run_ids(regime)).cummax().to_numpy(bool)
        else:
            armed_r = beyond
    epi = run_ids(regime)
    cl1, M1 = ic._shift(cl, 1), ic._shift(M, 1)
    with np.errstate(invalid="ignore"):
        near = armed_r & (lo <= M + tol) & (cl > M) & np.isfinite(tol)
        if p["rt"] == "fake":
            back = np.zeros(n, dtype=bool)
            for k in range(1, int(p["fw"]) + 1):                  # окно ложного пробоя fw баров (опорное 3)
                back |= ic._shift(cl, k) < ic._shift(M, k)
            touch = near & back
        else:
            touch = near & (cl1 > M1)
    if p["rt"] == "first":
        touch = touch & (epi >= 0) & (pd.Series(touch.astype(int)).groupby(epi).cumsum().to_numpy() == 1)
    rng_ = hi - lo
    with np.errstate(invalid="ignore"):
        cand_a = ic.candle_any(df, sgn) | ((cl > op) & (cl >= hi - rng_ / 3.0))
        cond_c = (cl > M) & (cl1 < M1) & armed_r
        volok = v >= 1.5 * zc["vma20"]
    trig = np.zeros(n, dtype=bool)
    stop_s = np.full(n, np.nan)
    armed = np.zeros(n, dtype=bool)
    for t in np.flatnonzero(touch):
        if p["tr"] == "a":
            armed[t] = True
            j = t if cand_a[t] else -1
        elif p["tr"] == "b":
            armed[t:t + 7] |= armed_r[t:t + 7]
            if t < 3:
                continue
            ref = hi[t - 3:t].max()
            with np.errstate(invalid="ignore"):
                j = _first_in_window((cl > ref) & armed_r, t, 6)
        else:
            armed[t:t + 7] |= armed_r[t:t + 7]
            j = _first_in_window(cond_c, t, 6)
        if j < 0 or (p["vol"] and not volok[j]) or trig[j]:
            continue
        trig[j] = True
        stop_s[j] = lo[t:j + 1].min() - STRUCT_PAD_Z * atr[j]
    sup_s = ic._roll_max(hi, Z_SUP_DAYS * zc["bpd"])
    out = _out(zc, trig, armed, armed_r, stop_s, sup_s)
    out["touch"] = touch                                  # цикл 5 (интра-вход e4): бары касания и режим «закрытие ниже обеих»
    out["armed_r"] = armed_r
    return out


def _z2(zc: Dict, p: Dict) -> Dict[str, np.ndarray]:
    """Z2 «экстремальный положительный фандинг + слабость цены» (шорт): ставка ≥ f в ≥ k расчётах подряд; слабость —
    RSI14 4h (последний закрытый) ≥ rsi или lower high (max high 24 баров < max high 24 баров до них); триггер на том же
    баре — пробой локального лоу (close < min low 6 предыдущих баров) или медвежье поглощение; стоп max high 12 баров + 0.5 ATR."""
    h, l, c, o, atr = zc["h"], zc["l"], zc["c"], zc["o"], zc["atr"]
    run = _zc(zc, ("frun", float(p["f"])), lambda: funding_run(zc["fund_raw"], zc["index"], float(p["f"])))
    with np.errstate(invalid="ignore"):
        if p["w"] == "rsi":
            W = _htf(zc, "4h", "rsi14") >= float(p["rsi"])
        else:
            mh = ic._roll_max(h, 24)
            W = mh < ic._shift(mh, 24)
        armed = (run >= int(p["k"])) & W
        tg = (c < ic._shift(ic._roll_min(l, 6), 1)) if p["tr"] == "brk" else _bear_engulf(o, c)
    return _short_out(zc, armed & tg, armed, None, ic._roll_max(h, 12) + STRUCT_PAD_Z * atr)


def _z3(zc: Dict, p: Dict) -> Dict[str, np.ndarray]:
    """Z3 «ложный пробой сопротивления» (шорт): уровень L (max high 20 / 60 дней без текущего бара или последний
    подтверждённый максимум ZigZag 2 ATR); пробой на баре b (high > L или close > L), фильтры «объём ≤ MA20» и «час b в
    0–8 UTC»; следующий бар close[b + 1] < L. Триггер: close[b + 1] < L (бар b + 1) или ретест снизу в окне ≤ 6 баров
    (high ≥ L − 0.25 ATR, close < L). Режим off / Death Cross (дневной, на баре триггера). Стоп max high [b … триггер] + 0.5 ATR."""
    n, h, c, v, atr, bpd = zc["n"], zc["h"], zc["c"], zc["v"], zc["atr"], zc["bpd"]
    if p["L"] == "zz":
        L = _zz_last(zc, 1)[0]
    else:
        L = ic._shift(ic._roll_max(h, (20 if p["L"] == "h20d" else 60) * bpd), 1)
    with np.errstate(invalid="ignore"):
        brk = (h > L) if p["brk"] == "high" else (c > L)
        if p["vol"]:
            brk &= v <= zc["vma20"]
        if p["asia"]:
            brk &= zc["hour"] < 8
    regime = None
    if p["rg"] == "dc":
        regime = (ic.project_daily(ic.daily_regime_states(zc["htf_src"]), zc["index"])["ema50_200"].to_numpy(float) == -1.0)
    trig = np.zeros(n, dtype=bool)
    stop = np.full(n, np.nan)
    armed = np.zeros(n, dtype=bool)
    for b in np.flatnonzero(brk):
        if b + 1 >= n:
            continue
        armed[b + 1:b + 8] = True
        Lb = L[b]
        if not c[b + 1] < Lb:
            continue
        if p["tr"] == "close":
            j = b + 1
        else:
            with np.errstate(invalid="ignore"):
                j = _first_in_window((h >= Lb - Z_RETEST_ATR * atr) & (c < Lb), b + 2, 5)
        if j < 0 or trig[j] or (regime is not None and not regime[j]):
            continue
        trig[j] = True
        stop[j] = h[b:j + 1].max() + STRUCT_PAD_Z * atr[j]
    if regime is not None:
        armed &= regime
    return _short_out(zc, trig, armed, regime, stop)


def _z4(zc: Dict, p: Dict) -> Dict[str, np.ndarray]:
    """Z4 «BOS + ретест» (шорт, ТФ входа 1h / 2h): уровень L — последний подтверждённый минимум ZigZag 2 ATR того же ТФ или
    min low 48 предыдущих баров; BOS на баре b — close < L при close[b − 1] ≥ L; ретест в окне ≤ 12 баров: high ≥ L − 0.25 ATR
    и бар слабости (close < open и close < L; cand = 1 — ещё пин / outside шорт). Триггер — закрытие бара ретеста; стоп
    high ретеста + 0.5 ATR."""
    n, o, h, l, c, atr = zc["n"], zc["o"], zc["h"], zc["l"], zc["c"], zc["atr"]
    L = _zz_last(zc, -1)[0] if p["L"] == "zz" else ic._shift(ic._roll_min(l, 48), 1)
    with np.errstate(invalid="ignore"):
        bos = (c < L) & (ic._shift(c, 1) >= ic._shift(L, 1))
        weak = c < o
    if p["cand"]:
        from analytics.signals import outside_bar_short, pinbar_short
        weak &= (pinbar_short.compute(zc["df"]).fillna(False).to_numpy(bool)
                 | outside_bar_short.compute(zc["df"]).fillna(False).to_numpy(bool))
    trig = np.zeros(n, dtype=bool)
    stop = np.full(n, np.nan)
    armed = np.zeros(n, dtype=bool)
    for b in np.flatnonzero(bos):
        armed[b + 1:b + 13] = True
        Lb = L[b]
        with np.errstate(invalid="ignore"):
            j = _first_in_window((h >= Lb - Z_RETEST_ATR * atr) & weak & (c < Lb), b + 1, 11)
        if j < 0 or trig[j]:
            continue
        trig[j] = True
        stop[j] = h[j] + STRUCT_PAD_Z * atr[j]
    return _short_out(zc, trig, armed, None, stop)


def _z5(zc: Dict, p: Dict) -> Dict[str, np.ndarray]:
    """Z5 «медвежий флаг после импульсного падения» (шорт): импульс на баре s — (max high 24 баров по s − close[s]) / max high
    ≥ imp; флаг — бары s + 1 … t − 1 длиной 6–24: размах ≤ 50 % высоты импульса, min low последних 3 баров > min low первых 3,
    средний объём второй половины < первой; fund = 1 — фандинг ≥ 0 на баре. Длина флага — наименьшая подходящая.
    Триггер: close[t] < min low флага (brk) или ретест границы снизу в окне ≤ 6 баров после пробоя (retest).
    Стоп: max high флага + 0.5 ATR; imp — высота импульса в цене (тейк «высота импульса» от цены входа)."""
    n, h, l, c, v, atr = zc["n"], zc["h"], zc["l"], zc["c"], zc["v"], zc["atr"]
    mh24 = ic._roll_max(h, 24)
    impH = mh24 - c
    with np.errstate(invalid="ignore", divide="ignore"):
        impR = impH / mh24
    best = np.full(n, -1, dtype=int)
    HHs, LLs, IHs = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    mn3 = ic._roll_min(l, 3)
    vs = pd.Series(v)
    for F in range(6, 25):
        half = F // 2
        HH = ic._shift(ic._roll_max(h, F), 1)
        LL = ic._shift(ic._roll_min(l, F), 1)
        first3 = ic._shift(mn3, F - 2)
        last3 = ic._shift(mn3, 1)
        v1 = ic._shift(vs.rolling(half, min_periods=half).sum().to_numpy(), F - half + 1) / half
        v2 = ic._shift(vs.rolling(F - half, min_periods=F - half).sum().to_numpy(), 1) / (F - half)
        iR, iH = ic._shift(impR, F + 1), ic._shift(impH, F + 1)
        with np.errstate(invalid="ignore"):
            ok = (iR >= float(p["imp"])) & (HH - LL <= 0.5 * iH) & (last3 > first3) & (v2 < v1)
        new = ok & (best < 0)
        best[new] = F
        HHs[new], LLs[new], IHs[new] = HH[new], LL[new], iH[new]
    flag = best >= 0
    if p["fund"]:
        with np.errstate(invalid="ignore"):
            flag &= zc["fund"] >= 0.0
    with np.errstate(invalid="ignore"):
        brk = flag & (c < LLs)
    if p["tr"] == "brk":
        return _short_out(zc, brk, flag, None, HHs + STRUCT_PAD_Z * atr, IHs)
    trig = np.zeros(n, dtype=bool)
    stop, imp = np.full(n, np.nan), np.full(n, np.nan)
    for t in np.flatnonzero(brk):
        FL = LLs[t]
        with np.errstate(invalid="ignore"):
            j = _first_in_window((h >= FL - Z_RETEST_ATR * atr) & (c < FL), t + 1, 5)
        if j < 0 or trig[j]:
            continue
        trig[j] = True
        stop[j], imp[j] = HHs[t] + STRUCT_PAD_Z * atr[j], IHs[t]
    return _short_out(zc, trig, flag, None, stop, imp)


def _z6(zc: Dict, p: Dict) -> Dict[str, np.ndarray]:
    """Z6 «дивергенция RSI + отказ от сопротивления» (шорт): уровень L — max high предыдущей календарной недели или 20 / 60
    дней (без текущего бара); на баре t: high ≥ L − 0.5 ATR, high > цены последнего подтверждённого максимума ZigZag 2 ATR и
    RSI14 (2h или 4h — последний закрытый) на t ниже RSI на баре того пивота; свеча отбоя — close < open на t или t + 1 (первая);
    триггер — close < low свечи отбоя в окне ≤ 6 баров после неё. Стоп max high [t … триггер] + 0.5 ATR."""
    n, o, h, l, c, atr, bpd = zc["n"], zc["o"], zc["h"], zc["l"], zc["c"], zc["atr"], zc["bpd"]
    if p["L"] == "w1":
        L = _htf(zc, "1W", "high")
    else:
        L = ic._shift(ic._roll_max(h, (20 if p["L"] == "h20d" else 60) * bpd), 1)
    Pp, Ip = _zz_last(zc, 1)
    R = mc.rsi(zc["df"]["close"], 14).to_numpy(float) if p["rsi"] == "2h" else _htf(zc, "4h", "rsi14")
    Rp = np.where(Ip >= 0, R[np.maximum(Ip, 0)], np.nan)
    with np.errstate(invalid="ignore"):
        setup = (h >= L - 0.5 * atr) & (h > Pp) & (R < Rp)
    bear = c < o
    trig = np.zeros(n, dtype=bool)
    stop = np.full(n, np.nan)
    armed = np.zeros(n, dtype=bool)
    for t in np.flatnonzero(setup):
        armed[t:t + 8] = True
        r = t if bear[t] else (t + 1 if t + 1 < n and bear[t + 1] else -1)
        if r < 0:
            continue
        j = _first_in_window(c < l[r], r + 1, 5)
        if j < 0 or trig[j]:
            continue
        trig[j] = True
        stop[j] = h[t:j + 1].max() + STRUCT_PAD_Z * atr[j]
    return _short_out(zc, trig, armed, None, stop)


def _z7(zc: Dict, p: Dict) -> Dict[str, np.ndarray]:
    """Z7 «перегретый long squeeze» (шорт): на баре t − 1 close / min close 10 дней − 1 ≥ rise; фандинг ≥ f в ≥ 3 расчётах
    подряд; на t — первая (нет такой в 12 предыдущих барах) сильная медвежья свеча: тело ≥ body ATR, объём ≥ 2 × MA20, и
    (close < min low 12 предыдущих баров или медвежье поглощение). Триггер: закрытие этой свечи (close) или ретест пробитой
    поддержки снизу в окне ≤ 6 баров (retest; только если close < min low 12). Стоп max high [t … триггер] + 0.5 ATR."""
    n, o, h, l, c, v, atr, bpd = zc["n"], zc["o"], zc["h"], zc["l"], zc["c"], zc["v"], zc["atr"], zc["bpd"]
    with np.errstate(invalid="ignore", divide="ignore"):
        rise = ic._shift(c / ic._roll_min(c, 10 * bpd) - 1.0, 1)
    run = _zc(zc, ("frun", float(p["f"])), lambda: funding_run(zc["fund_raw"], zc["index"], float(p["f"])))
    with np.errstate(invalid="ignore"):
        state = (rise >= float(p["rise"])) & (run >= 3)
        strong = ((o - c) >= float(p["body"]) * atr) & (v >= 2.0 * zc["vma20"])
        first = ic._shift(pd.Series(strong.astype(float)).rolling(12, min_periods=1).max().to_numpy(), 1) == 0
        S = ic._shift(ic._roll_min(l, 12), 1)
        below = c < S
        cand = state & strong & first & (below | _bear_engulf(o, c))
    if p["tr"] == "close":
        return _short_out(zc, cand, state, None, h + STRUCT_PAD_Z * atr)
    trig = np.zeros(n, dtype=bool)
    stop = np.full(n, np.nan)
    for t in np.flatnonzero(cand & below):
        St = S[t]
        with np.errstate(invalid="ignore"):
            j = _first_in_window((h >= St - Z_RETEST_ATR * atr) & (c < St), t + 1, 5)
        if j < 0 or trig[j]:
            continue
        trig[j] = True
        stop[j] = h[t:j + 1].max() + STRUCT_PAD_Z * atr[j]
    return _short_out(zc, trig, state, None, stop)


def z_detect(zc: Dict, setup: str, var: str | Dict | None = None, sgn: int = -1) -> Dict[str, np.ndarray]:
    """Детектор сетапа Z1–Z7 на контексте `z_context` (кэш по варианту). sgn = +1 — только Z1 (контрольное зеркало-лонг)."""
    key = ("det", setup, z_var_key(setup, var), sgn)
    if key in zc["_c"]:
        return zc["_c"][key]
    p = z_params(setup, var)
    if setup == "Z1":
        out = _z1(zc, p, sgn)
    else:
        assert sgn == -1, f"{setup}: только шорт"
        out = {"Z2": _z2, "Z3": _z3, "Z4": _z4, "Z5": _z5, "Z6": _z6, "Z7": _z7}[setup](zc, p)
    zc["_c"][key] = out
    return out


# ==============================================================================================
# Цикл 5 (бриф `agent/factory/briefs/Extrema_Swing_v5_2026-10.md` §2): правила выхода семейства Z1 — одно место формул для стенда
# и движка (#43). Условие выхода `z_exit_cond` — булев ряд на барах ТФ входа: True на баре t = решение на закрытии t, исполнение —
# open[t + 1]. Условия старшего ТФ (4h: пересечение средних, супертренд 4h, зеркальный сигнал 4h) считаются на ЗАКРЫТЫХ 4h-барах
# и ставятся на бар ТФ входа, который закрывается вместе с 4h-баром (выход — open следующего бара; без заглядывания: незакрытый
# 4h-бар на конце ряда не ставится никуда). Уровень цели `z_exit_level` (E2) — значение последнего закрытого 4h-бара на баре
# (как средняя M сетапа, `htf_project`). Знаковое пространство как у `_z1`: sgn = −1 шорт (выход по росту цены).
#   e1 / e1t   — «возврат над среднюю»: close > M сетапа (без допуска / + 0.25 ATR_d);
#   e2_50 / e2_100 — цель: low ≤ EMA50 / EMA100 4h (уровень; действует, если на баре входа средняя ниже входа — решает стенд);
#   e3         — EMA50 4h пересекает EMA200 4h снизу вверх (конец медвежьего режима), по закрытым 4h;
#   e3f        — EMA20 пересекает EMA50 ТФ входа снизу вверх;
#   st10_3 / st20_5 — супертренд (10, 3) / (20, 5) ТФ входа переворачивается вверх (close > линии; первый бар с переворотом);
#   st4h       — супертренд (10, 3) 4h переворачивается вверх (2h-узлы);
#   rev / revh — обратный сигнал: зеркальный лонг-триггер Z1 (та же средняя и тип ретеста, свеча отбоя, `rg:off`) на ТФ входа / на 4h.
# ==============================================================================================
def z1_intra_b(zc: Dict, low_df: pd.DataFrame, p: Dict, sgn: int) -> Dict[str, np.ndarray]:
    """Интра-вход e4 (в) (бриф v5 §2): триггер (б) «пробой лоу» Z1 по закрытиям младшего ТФ внутри баров ТФ входа. Касание t, режим и
    опорный уровень ref = max знакового high трёх баров ТФ входа до касания — как `_z1` с tr:b (p["tr"] == "b"). На баре касания решение —
    по его закрытию (вход — open первого младшего бара следующего бара ТФ входа, как у `_z1`); на барах j ∈ [t + 1, t + 6] — по закрытию
    каждого младшего бара b внутри j (знаковое close > ref при режиме armed_r[j], известном на открытии j) → вход open[b + 1] младшего ТФ.
    Стоп — min знакового low от касания до младшего бара триггера − 0.5 ATR14 последнего закрытого бара ТФ входа (j − 1; на баре касания —
    ATR14[t], как `_z1`). Одно касание — один сигнал; повтор того же младшего бара — пропуск. Возврат: b (вход open[b + 1]), стоп, ATR."""
    assert p["tr"] == "b", "интра-вход — только триггер (б)"
    d = z_detect(zc, "Z1", p, sgn)
    touch, armed_r = d["touch"], d["armed_r"]
    h, l, c = zc["h"], zc["l"], zc["c"]
    hi, lo, cl = (h, l, c) if sgn > 0 else (-l, -h, -c)
    lh, ll, lc = (low_df[k].to_numpy(float) for k in ("high", "low", "close"))
    lhi, llo, lcl = (lh, ll, lc) if sgn > 0 else (-ll, -lh, -lc)
    idx, lidx = zc["index"], low_df.index
    start = np.searchsorted(lidx.values, idx.values)                     # первый младший бар каждого бара ТФ входа
    n, nl, atr = zc["n"], len(low_df), zc["atr"]
    out_b, out_s, out_a = [], [], []
    seen = set()
    for t in np.flatnonzero(touch):
        if t < 3:
            continue
        ref = hi[t - 3:t].max()
        b, stop, a_ = -1, np.nan, np.nan
        if armed_r[t] and cl[t] > ref:                                    # решение на закрытии бара касания
            b = (start[t + 1] - 1) if t + 1 < n else -1
            stop, a_ = lo[t:t + 1].min() - STRUCT_PAD_Z * atr[t], atr[t]
        else:
            for j in range(t + 1, min(n, t + 7)):
                if not armed_r[j]:
                    continue
                b0, b1 = start[j], (start[j + 1] if j + 1 < n else nl)
                hit = np.flatnonzero(lcl[b0:b1] > ref)
                if len(hit):
                    b = b0 + int(hit[0])
                    stop = min(lo[t:j].min(), llo[b0:b + 1].min()) - STRUCT_PAD_Z * atr[j - 1]
                    a_ = atr[j - 1]
                    break
        if b < 0 or b + 1 > nl - 1 or b in seen or not np.isfinite(stop):
            continue
        seen.add(b)
        out_b.append(b)
        out_s.append(stop)
        out_a.append(a_)
    return {"b": np.asarray(out_b, dtype=np.int64), "stop_s": np.asarray(out_s, float), "atr": np.asarray(out_a, float)}


def weekly_trend(df: pd.DataFrame) -> np.ndarray:
    """Недельный тренд для сайзинга S3 (бриф v5 §2; формула `strategies_macross/vol_state.add_wtrend`, #43): знак EMA5 − EMA20 по
    недельным закрытиям (календарная неделя pandas «W») ПРЕДЫДУЩЕЙ закрытой недели на барах ряда; NaN — первая неделя истории."""
    wk = df.index.tz_convert(None).to_period("W")
    wclose = df["close"].groupby(wk).last()
    sgn = np.sign(wclose.ewm(span=5, adjust=False).mean() - wclose.ewm(span=20, adjust=False).mean())
    return pd.Series(wk).map(sgn.shift(1)).astype(float).to_numpy()


X_E1_TOL_ATR_D: float = 0.25
X_E2_MA: Dict[str, int] = {"e2_50": 50, "e2_100": 100}
X_ST: Dict[str, Tuple[int, float, str]] = {"st10_3": (10, 3.0, "tf"), "st20_5": (20, 5.0, "tf"), "st4h": (10, 3.0, "4h")}
X_RULES: Tuple[str, ...] = ("e1", "e1t", "e3", "e3f", "st10_3", "st20_5", "st4h", "rev", "revh")
_TF_TD: Dict[str, pd.Timedelta] = {"15m": pd.Timedelta("15min"), "30m": pd.Timedelta("30min"), "1h": pd.Timedelta("1h"),
                                   "2h": pd.Timedelta("2h"), "4h": pd.Timedelta("4h")}


def htf_close_align(cond: np.ndarray, htf_index: pd.DatetimeIndex, rule: str, index: pd.DatetimeIndex, tf: str) -> np.ndarray:
    """Булев ряд закрытых баров старшего ТФ → бары ТФ входа: событие 4h-бара с меткой T ставится на первый бар ТФ входа, который
    закрывается не раньше T + 4h (метка ≥ T + 4h − ТФ входа); событие, которому такого бара нет, отбрасывается."""
    out = np.zeros(len(index), dtype=bool)
    lab = htf_index[np.flatnonzero(cond)]
    if len(lab) == 0:
        return out
    pos = np.searchsorted(index.values, (lab + pd.Timedelta(rule) - _TF_TD[tf]).values, side="left")
    out[pos[pos < len(index)]] = True
    return out


def _cross_up_s(fast_s: np.ndarray, slow_s: np.ndarray) -> np.ndarray:
    """Пересечение в знаковом пространстве «быстрая уходит под медленную» (шорт: быстрая средняя пересекает медленную снизу вверх)."""
    with np.errstate(invalid="ignore"):
        now = fast_s < slow_s
        was = ic._shift(fast_s, 1) >= ic._shift(slow_s, 1)
    return now & was & np.isfinite(fast_s) & np.isfinite(slow_s)


def _flip_s(dirn: np.ndarray, sgn: int) -> np.ndarray:
    """Переворот направления супертренда против сделки: sgn · dir было > 0, стало < 0 (шорт: вниз → вверх)."""
    d = sgn * dirn
    with np.errstate(invalid="ignore"):
        return (d < 0) & (ic._shift(d, 1) > 0)


def _htf4_df(zc: Dict) -> pd.DataFrame:
    """4h-бары пары из источника старших ТФ контекста (OHLC + объём суммой; как `htf_bars`, метка слева)."""
    def f() -> pd.DataFrame:
        x = zc["htf_src"][["open", "high", "low", "close", "volume"]].dropna()
        return x.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return _zc(zc, ("htf4df",), f)


def z_exit_level(zc: Dict, kind: str, sgn: int) -> np.ndarray:
    """Уровень цели E2 в знаковом пространстве на барах ТФ входа: EMA N 4h последнего закрытого 4h-бара."""
    return sgn * _htf(zc, "4h", f"e{X_E2_MA[kind]}")


def z_exit_cond(zc: Dict, kind: str, p: Dict, sgn: int) -> np.ndarray:
    """Условие выхода `kind` (`X_RULES`) на закрытии бара ТФ входа для сделки сетапа Z1 с параметрами p (знак sgn)."""
    def f() -> np.ndarray:
        tf, index = zc["tf"], zc["index"]
        if kind in ("e1", "e1t"):
            mtf, mper = Z1_M[str(p["M"])]
            M = sgn * _htf(zc, mtf, f"e{mper}")
            tol = X_E1_TOL_ATR_D * zc["atr_d"] if kind == "e1t" else 0.0
            with np.errstate(invalid="ignore"):
                return (sgn * zc["c"] < M - tol) & np.isfinite(M) & np.isfinite(zc["atr_d"])
        if kind == "e3":
            b = _htf4_df(zc)
            ev = _cross_up_s(sgn * mc.ema(b["close"], 50).to_numpy(float), sgn * mc.ema(b["close"], 200).to_numpy(float))
            return htf_close_align(ev, b.index, "4h", index, tf)
        if kind == "e3f":
            c = pd.Series(zc["c"])
            return _cross_up_s(sgn * mc.ema(c, 20).to_numpy(float), sgn * mc.ema(c, 50).to_numpy(float))
        if kind in X_ST:
            per, mult, src = X_ST[kind]
            if src == "tf":
                return _flip_s(mc.supertrend(zc["df"], per, mult)[1].to_numpy(float), sgn)
            b = _htf4_df(zc)
            return htf_close_align(_flip_s(mc.supertrend(b, per, mult)[1].to_numpy(float), sgn), b.index, "4h", index, tf)
        if kind in ("rev", "revh"):
            pm = dict(p, rg="off", tr="a")
            if kind == "rev":
                return z_detect(zc, "Z1", pm, -sgn)["trig"].copy()
            b = _htf4_df(zc)
            z4 = _zc(zc, ("zc4",), lambda: z_context(b, "4h", zc["fund_raw"], None))
            return htf_close_align(z_detect(z4, "Z1", pm, -sgn)["trig"], b.index, "4h", index, tf)
        raise ValueError(kind)
    return _zc(zc, ("xcond", kind, z_var_key("Z1", p), sgn), f)
