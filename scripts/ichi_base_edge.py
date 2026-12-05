"""Базовый эдж Ишимоку БЕЗ ML, НЕТТО издержек — пропущенный гейт (План, Фаза 1, 2026-07-28).

Замысел (стратегический разбор пользователя): прежде чем строить мета/каскад, измерить эдж
ПЕРВИЧНОГО сигнала (Ишимоку-гейт) на occupancy-симуляции (одна позиция за раз, как max_open_trades=1),
ПОСЛЕ комиссии и funding. Управляющее правило: база должна давать PF≥1.15 на 3/3 периодах, иначе
ML-слой не строить. Поднимаем эдж СМЕНОЙ ПОПУЛЯЦИИ (пре-гейты), а не фильтром-над-фильтром.

Самодостаточный: только numpy/pandas + 15m-feather. Формулы Ишимоку и multi-TF atr_pct — 1:1 с
движком (fl_multi_timeframe: ATR14 на ресэмпле 4h/1D, /close, align_back со shift(1) — без lookahead).

Варианты популяции:
  V0_state    — сырой гейт, state (любой бар режима)         [референс]
  V0_onset    — сырой гейт, onset (первый бар режима)        [свежий пробой]
  V1_leaf4    — state + пре-гейт «Лист 4» (низкая мультиТФ-вол: 1d_atr_pct≤0.05 & 4h_atr_pct≤0.02)
  V1_leaf4_on — onset + «Лист 4»
  V3_tenkan   — state + close по нужную сторону tenkan (структурное подтверждение)
  V4_htf      — state + выравнивание 4h-тренда (long: 4h_trend>0)
  Vcombo      — onset + «Лист 4» + tenkan + htf (комбо лучших)

Издержки: комиссия round-trip FEE_RT (env, деф. 0.001 = 0.05%×2 taker; maker 0.0004),
funding-прокси (опц.). В R: cost_R = FEE_RT/(SL_MULT·atr_pct_15m). Вход close[t], барьеры t+1..t+H.

Запуск (в контейнере с pandas):
  DATA=/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-15m-futures.feather \
  python3 ichi_base_edge.py
Env: TP_MULT(7.5) SL_MULT(1.5) MAX_BARS(96) FEE_RT(0.001) FUNDING(0=off) PAIR(тег для вывода).
"""
from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

DATA = os.environ.get(
    "DATA", "/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-15m-futures.feather")
TP_MULT = float(os.environ.get("TP_MULT", "7.5"))
SL_MULT = float(os.environ.get("SL_MULT", "1.5"))
MAX_BARS = int(os.environ.get("MAX_BARS", "96"))          # 24ч на 15m
FEE_RT = float(os.environ.get("FEE_RT", "0.001"))          # round-trip доля цены (0.05%×2)
FUNDING = float(os.environ.get("FUNDING", "0"))            # 0=off; иначе доля/8ч (напр. 0.0001)
PAIR = os.environ.get("PAIR", "ETH")
RR = TP_MULT / SL_MULT
PERIODS = [("2024", "2024-01-01", "2025-01-01"),
           ("2025", "2025-01-01", "2026-01-01"),
           ("2026H1", "2026-01-01", "2026-07-01")]
if os.environ.get("QUARTERLY"):                            # поквартальный разрез (env QUARTERLY=1)
    CAP = pd.Timestamp("2026-07-01")
    _qs = []
    for y in (2024, 2025, 2026):
        for q, (m1, m2) in enumerate([(1, 4), (4, 7), (7, 10), (10, 13)], 1):
            a = pd.Timestamp(f"{y}-{m1:02d}-01")
            b = pd.Timestamp(f"{y + 1}-01-01") if m2 == 13 else pd.Timestamp(f"{y}-{m2:02d}-01")
            if a >= CAP:
                continue
            _qs.append((f"{y}Q{q}", str(a.date()), str(b.date())))
    PERIODS = _qs


def _wilder_atr(high, low, close, n=14):
    """ATR по Уайлдеру (как ta.ATR)."""
    h, l, c = high.values, low.values, close.values
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = np.full(len(c), np.nan)
    if len(c) >= n:
        atr[n - 1] = tr[:n].mean()
        for i in range(n, len(c)):
            atr[i] = (atr[i - 1] * (n - 1) + tr[i]) / n
    return pd.Series(atr, index=close.index)


def _resample_atr_pct(df, rule, n=14):
    """ATR14/close на ресэмпле rule, выровнено назад на 15m со shift(1) (без lookahead)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    r = df[["open", "high", "low", "close", "volume"]].resample(rule).agg(agg).dropna()
    atr = _wilder_atr(r["high"], r["low"], r["close"], n)
    pct = (atr / r["close"]).shift(1)                     # предыдущая завершённая свеча
    return pct.reindex(df.index, method="ffill")


def _htf_trend(df, rule):
    """Знак наклона EMA50 на ресэмпле (как fl_multi_timeframe 4h_trend), align shift(1)."""
    r = df["close"].resample(rule).last().dropna()
    ema = r.ewm(span=50, adjust=False).mean()
    slope = (ema - ema.shift(3)) / ema.shift(3)
    return np.sign(slope).shift(1).reindex(df.index, method="ffill")


def build(df):
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(26)
    senkou_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    cloud_top = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
    cloud_bot = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
    gate_long = (c > cloud_top) & (tenkan > kijun) & (c > c.shift(26))
    gate_short = (c < cloud_bot) & (tenkan < kijun) & (c < c.shift(26))
    atr15 = _wilder_atr(h, l, c, 14)
    out = pd.DataFrame(index=df.index)
    out["gate_long"] = gate_long.fillna(False)
    out["gate_short"] = gate_short.fillna(False)
    out["tenkan"] = tenkan
    out["atr15"] = atr15
    out["atr_pct15"] = atr15 / c
    out["atr_pct_4h"] = _resample_atr_pct(df, "4h")
    out["atr_pct_1d"] = _resample_atr_pct(df, "1D")
    out["htf4"] = _htf_trend(df, "4h")
    out["leaf4"] = (out["atr_pct_1d"] <= 0.05) & (out["atr_pct_4h"] <= 0.02)
    # фичи для дерева-карманов (POCKETS): choppiness14, час, день недели
    pc = c.shift(1)
    tr_ = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    hh = h.rolling(14).max(); ll = l.rolling(14).min()
    out["chop14"] = 100.0 * np.log10(tr_.rolling(14).sum() /
                                     (hh - ll).where(lambda x: x > 0, np.nan)) / np.log10(14)
    out["hour"] = df.index.hour
    out["dow"] = df.index.dayofweek
    return out


def masks(f):
    """Возвращает dict вариант → (long_mask, short_mask) допустимости входа."""
    gl, gs = f["gate_long"].values, f["gate_short"].values
    onset_l = gl & ~np.roll(gl, 1); onset_l[0] = gl[0]
    onset_s = gs & ~np.roll(gs, 1); onset_s[0] = gs[0]
    leaf4 = f["leaf4"].fillna(False).values
    above_t_l = (f["close_"] > f["tenkan"]).values if "close_" in f else None
    tk = f["tenkan"].values
    return gl, gs, onset_l, onset_s, leaf4, tk


def simulate(df, f, long_ok, short_ok, tp_mult=TP_MULT):
    """Occupancy-sim: одна позиция за раз. Возврат R НЕТТО по каждой сделке + бар входа.
    tp_mult — множитель тейка (свип RR: rr = tp_mult/SL_MULT)."""
    rr = tp_mult / SL_MULT
    c = df["close"].values; hi = df["high"].values; lo = df["low"].values
    atr = f["atr15"].values; atr_pct = f["atr_pct15"].values
    n = len(c); i = 0; trades = []
    while i < n - 1:
        is_l = long_ok[i]; is_s = short_ok[i]
        if not (is_l or is_s) or not np.isfinite(atr[i]) or atr[i] <= 0 or not np.isfinite(atr_pct[i]) or atr_pct[i] <= 0:
            i += 1; continue
        entry = c[i]; a = atr[i]; risk = SL_MULT * a
        end = min(i + MAX_BARS, n - 1)
        r_out = None; exit_bar = end
        for j in range(i + 1, end + 1):
            if is_l:
                tp_hit = hi[j] >= entry + tp_mult * a
                sl_hit = lo[j] <= entry - risk
            else:
                tp_hit = lo[j] <= entry - tp_mult * a
                sl_hit = hi[j] >= entry + risk
            if tp_hit and sl_hit:
                r_out = -1.0; exit_bar = j; break       # консервативно: стоп первым при двойном
            if sl_hit:
                r_out = -1.0; exit_bar = j; break
            if tp_hit:
                r_out = rr; exit_bar = j; break
        if r_out is None:                                # таймаут
            fin = (c[end] - entry) if is_l else (entry - c[end])
            r_out = float(np.clip(fin / risk, -1.0, rr)); exit_bar = end
        # издержки в R
        cost_r = FEE_RT / (SL_MULT * atr_pct[i])
        if FUNDING > 0:
            hold_h = (exit_bar - i) * 0.25
            cost_r += (FUNDING * hold_h / 8.0) / (SL_MULT * atr_pct[i])
        trades.append((df.index[i], r_out, r_out - cost_r, exit_bar - i))
        i = exit_bar + 1                                 # следующий вход после закрытия
    return pd.DataFrame(trades, columns=["date", "R_gross", "R_net", "bars"])


def stats(tr, a, b):
    s = tr[(tr["date"] >= a) & (tr["date"] < b)]
    if len(s) == 0:
        return None
    g = s["R_gross"]; nt = s["R_net"]
    def pf(x):
        pos = x[x > 0].sum(); neg = -x[x < 0].sum()
        return pos / neg if neg > 1e-9 else float("inf")
    return dict(n=len(s), wr=(g > 0).mean() * 100,
                er_g=g.mean(), er_n=nt.mean(), pf_g=pf(g), pf_n=pf(nt))


def load_df(path):
    """Загрузка 15m-feather → naive-индекс, колонки OHLCV+date."""
    df = pd.read_feather(path)
    idx = pd.DatetimeIndex(df["date"])
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx
    df = df[["open", "high", "low", "close", "volume"]].copy()
    df["date"] = idx
    return df


def build_variants(df):
    """f (индикаторы/гейты) + dict вариантов популяции (long_mask, short_mask)."""
    f = build(df)
    f["close_"] = df["close"]
    gl = f["gate_long"].values; gs = f["gate_short"].values
    onl = gl & ~np.roll(gl, 1); onl[0] = gl[0]
    ons = gs & ~np.roll(gs, 1); ons[0] = gs[0]
    leaf4 = f["leaf4"].fillna(False).values
    tk = f["tenkan"].values; cl = df["close"].values
    above_l = cl > tk; above_s = cl < tk
    htf = f["htf4"].values
    VAR = {
        "V0_state":     (gl,                      gs),
        "V2_onset":     (onl,                     ons),
        "V1_leaf4":     (gl & leaf4,              gs & leaf4),
        "V1_leaf4_on":  (onl & leaf4,             ons & leaf4),
        "V3_tenkan":    (gl & above_l,            gs & above_s),
        "V4_htf":       (gl & (htf > 0),          gs & (htf < 0)),
        "Vcombo":       (onl & leaf4 & above_l & (htf > 0),
                         ons & leaf4 & above_s & (htf < 0)),
    }
    return f, VAR


def run_multipair():
    """MULTIPAIR: base-edge по всем парам в data-каталоге, фильтр покрытия, агрегат."""
    import glob
    ddir = os.path.dirname(DATA)
    cov_start = pd.Timestamp(os.environ.get("COV_START", "2024-01-02"))
    cov_end = pd.Timestamp(os.environ.get("COV_END", "2026-06-15"))
    # Общая таблица по умолчанию БЕЗ V1_leaf4 (фикс-порог ETH-специфичен → per-pair, Шаг 3/4).
    # Env MP_VARIANTS переопределяет список (напр. для анализа «V1/V4 vs V0» — все 6).
    variants = os.environ.get(
        "MP_VARIANTS", "V0_state,V2_onset,V3_tenkan,V4_htf,Vcombo").split(",")
    paths = sorted(glob.glob(os.path.join(ddir, "*-15m-futures.feather")))
    rows = {}; excluded = []
    for p in paths:
        pair = os.path.basename(p).replace("-15m-futures.feather", "").replace("_USDT_USDT", "")
        try:
            df = load_df(p)
        except Exception as e:
            excluded.append((pair, "ERR", str(e)[:20])); continue
        first, last = df.index.min(), df.index.max()
        if first > cov_start or last < cov_end:
            excluded.append((pair, str(first.date()), str(last.date()))); continue
        f, VAR = build_variants(df)
        rows[pair] = {}
        for v in variants:
            lm, sm = VAR[v]
            tr = simulate(df, f, lm, sm, tp_mult=TP_MULT)
            per = []; pfs = []; ntot = 0; detail = {}
            for tag, a, b in PERIODS:
                r = stats(tr, pd.Timestamp(a), pd.Timestamp(b))
                per.append(r["pf_n"] if r else float("nan"))
                detail[tag] = r                                   # полная детализация периода
                if r: pfs.append(r["pf_n"]); ntot += r["n"]
            rows[pair][v] = (per, min(pfs) if pfs else float("nan"), ntot, detail)
    rr = TP_MULT / SL_MULT
    print(f"=== MULTIPAIR base-edge (БЕЗ интеракций, {rr:.1f}R, FEE {FEE_RT*100:.2f}%) ===")
    print(f"ИСКЛЮЧЕНО по покрытию ({len(excluded)}): " +
          ", ".join(f"{pr}[{a}→{b}]" for pr, a, b in excluded))
    print(f"ВКЛЮЧЕНО: {len(rows)} пар\n")
    print(f"min-PF (net, худший из 3 периодов) по парам × вариантам:")
    print(f"{'пара':9} " + " ".join(f"{v:>9}" for v in variants) + f" {'ΣnT_Vc':>7}")
    for pair in sorted(rows):
        line = f"{pair:9} " + " ".join(f"{rows[pair][v][1]:>9.2f}" for v in variants)
        print(line + f" {rows[pair]['Vcombo'][2]:>7}")
    print(f"\n--- Vcombo по парам (3 периода net PF, {rr:.1f}R) ---")
    print(f"{'пара':9} {'2024':>7} {'2025':>7} {'2026H1':>7} {'min':>6} {'ΣnT':>6}")
    for pair in sorted(rows):
        per, mn, nt, _ = rows[pair]["Vcombo"]
        print(f"{pair:9} " + " ".join(f"{x:>7.2f}" for x in per) + f" {mn:>6.2f} {nt:>6}")
    print("\n=== АГРЕГАТ по вариантам (медиана/доля пар) ===")
    for v in variants:
        mins = [rows[pr][v][1] for pr in rows if np.isfinite(rows[pr][v][1])]
        if not mins:
            continue
        g1 = sum(1 for m in mins if m >= 1.0); g115 = sum(1 for m in mins if m >= 1.15)
        print(f"  {v:12} медиана min-PF {np.median(mins):.2f} | пар min-PF≥1.0: {g1}/{len(mins)} | "
              f"≥1.15: {g115}/{len(mins)}")
    # CSV
    out = os.environ.get("MP_OUT", "/tmp/multipair_base_edge.csv")
    recs = []
    for pair in sorted(rows):
        for v in variants:
            per, mn, nt, detail = rows[pair][v]
            for tag, _, _ in PERIODS:
                d = detail[tag]
                recs.append(dict(
                    pair=pair, variant=v, rr=rr, period=tag,
                    n=(d["n"] if d else 0),
                    wr=(round(d["wr"], 1) if d else None),
                    er_gross=(round(d["er_g"], 4) if d else None),
                    er_net=(round(d["er_n"], 4) if d else None),
                    pf_gross=(round(d["pf_g"], 3) if d else None),
                    pf_net=(round(d["pf_n"], 3) if d else None)))
    pd.DataFrame(recs).to_csv(out, index=False)
    print(f"\nCSV (long: pair×variant×period, n/WR/E[R]/PF gross+net) → {out}")


def _sim_with_feats(df, f, gl, gs, feats, tp_mult):
    """V0 occupancy-sim с записью фич входа + R_net. Возврат DataFrame."""
    rr = tp_mult / SL_MULT
    c = df["close"].values; hi = df["high"].values; lo = df["low"].values
    atr = f["atr15"].values; ap = f["atr_pct15"].values
    Fv = {k: f[k].values for k in feats}
    n = len(c); i = 0; rows = []
    while i < n - 1:
        is_l = gl[i]; is_s = gs[i]
        if not (is_l or is_s) or not np.isfinite(atr[i]) or atr[i] <= 0 or not np.isfinite(ap[i]) or ap[i] <= 0:
            i += 1; continue
        entry = c[i]; a = atr[i]; risk = SL_MULT * a; end = min(i + MAX_BARS, n - 1)
        r = None; xb = end
        for j in range(i + 1, end + 1):
            if is_l:
                tph = hi[j] >= entry + tp_mult * a; slh = lo[j] <= entry - risk
            else:
                tph = lo[j] <= entry - tp_mult * a; slh = hi[j] >= entry + risk
            if slh:
                r = -1.0; xb = j; break
            if tph:
                r = rr; xb = j; break
        if r is None:
            fin = (c[end] - entry) if is_l else (entry - c[end])
            r = float(np.clip(fin / risk, -1.0, rr)); xb = end
        row = {"date": df.index[i], "Rnet": r - FEE_RT / (SL_MULT * ap[i])}
        for k in feats:
            row[k] = Fv[k][i]
        rows.append(row); i = xb + 1
    return pd.DataFrame(rows).dropna()


def _leaf_rule(clf, x, names):
    """Правило пути до листа (компактно) по представителю x."""
    tree = clf.tree_; path = clf.decision_path(x.reshape(1, -1)).indices; conds = []
    for nd in path:
        if tree.children_left[nd] == tree.children_right[nd]:
            continue
        fn = names[tree.feature[nd]]; th = tree.threshold[nd]
        conds.append(f"{fn}<={th:.3g}" if x[tree.feature[nd]] <= th else f"{fn}>{th:.3g}")
    return " & ".join(conds) or "(корень)"


def run_pockets():
    """POCKETS: дерево depth-3 на R_net по каждой паре, holdout 2026H1."""
    from sklearn.tree import DecisionTreeRegressor
    import glob
    ddir = os.path.dirname(DATA)
    cov_start = pd.Timestamp("2024-01-02"); cov_end = pd.Timestamp("2026-06-15")
    FEATS = ["atr_pct_1d", "atr_pct_4h", "atr_pct15", "htf4", "chop14", "hour", "dow"]
    base = os.environ.get("PK_BASE", "V0").upper()          # V0 (сырой гейт) | V4 (гейт + htf-выравнивание)
    rr = TP_MULT / SL_MULT
    print(f"=== POCKETS: дерево depth-3 по паре ({base}-популяция, R_net, {rr:.1f}R, FEE {FEE_RT*100:.2f}%) ===")
    print(f"обучение 2024+2025, holdout 2026H1; карман = E[R]net>0 в ОБА года (in-sample), OOS = знак 2026H1\n")
    print(f"{'пара':9} {'baseER':>7} {'ER24':>6} {'ER25':>6} {'ER26*':>6} {'nT':>5} {'OOS':>4}  правило кармана")
    recs = []
    for p in sorted(glob.glob(os.path.join(ddir, "*-15m-futures.feather"))):
        pair = os.path.basename(p).replace("-15m-futures.feather", "").replace("_USDT_USDT", "")
        df = load_df(p)
        if df.index.min() > cov_start or df.index.max() < cov_end:
            continue
        f = build(df)
        gl = f["gate_long"].values; gs = f["gate_short"].values
        if base == "V4":                                    # карманы поверх лучшей базы V4_htf
            htf = f["htf4"].values
            gl = gl & (htf > 0); gs = gs & (htf < 0)
        tr = _sim_with_feats(df, f, gl, gs, FEATS, TP_MULT)
        if len(tr) < 200:
            print(f"{pair:9} {'мало сделок':>7} ({len(tr)})"); continue
        base = tr["Rnet"].mean()
        ins = tr[tr["date"] < pd.Timestamp("2026-01-01")]
        X = ins[FEATS].values; y = ins["Rnet"].values
        clf = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(50, int(0.05 * len(X))),
                                    random_state=42).fit(X, y)
        tr = tr.assign(leaf=clf.apply(tr[FEATS].values))
        best = None
        for lf in np.unique(clf.apply(X)):
            s = tr[tr["leaf"] == lf]
            e24 = s[(s.date >= "2024-01-01") & (s.date < "2025-01-01")]["Rnet"]
            e25 = s[(s.date >= "2025-01-01") & (s.date < "2026-01-01")]["Rnet"]
            e26 = s[s.date >= "2026-01-01"]["Rnet"]
            if len(e24) < 30 or len(e25) < 30:
                continue
            if e24.mean() > 0 and e25.mean() > 0 and (best is None or min(e24.mean(), e25.mean()) > best[0]):
                rep = s[FEATS].iloc[0].values
                best = (min(e24.mean(), e25.mean()), e24.mean(), e25.mean(),
                        e26.mean() if len(e26) >= 20 else np.nan, len(s), _leaf_rule(clf, rep, FEATS))
        if best:
            _, m24, m25, m26, ns, rule = best
            oos = "+" if (np.isfinite(m26) and m26 > 0) else ("−" if np.isfinite(m26) and m26 < 0 else "?")
            print(f"{pair:9} {base:>+7.3f} {m24:>+6.3f} {m25:>+6.3f} {m26:>+6.3f} {ns:>5} {oos:>4}  {rule}")
            recs.append(dict(pair=pair, base_er=base, er24=m24, er25=m25, er26=m26, n=ns, oos=oos, rule=rule))
        else:
            print(f"{pair:9} {base:>+7.3f} {'—  нет робастного кармана (E>0 в 24&25)':>40}")
            recs.append(dict(pair=pair, base_er=base, er24=None, er25=None, er26=None, n=0, oos="none", rule=""))
    out = os.environ.get("PK_OUT", "/tmp/pockets.csv")
    pd.DataFrame(recs).to_csv(out, index=False)
    n_pk = sum(1 for r in recs if r["n"]); n_oos = sum(1 for r in recs if r.get("oos") == "+")
    print(f"\nитог: карман (in-sample E>0 в 24&25) найден в {n_pk}/{len(recs)} пар; из них OOS+ (2026H1>0): {n_oos}")
    print(f"CSV → {out}")


def run_pockets_q():
    """POCKETS-Q: квартальный отбор карманов по ЧИСЛУ плюсовых кварталов (не по пику) + top-K.

    Мотив (гипотеза пользователя): пиковый in-sample карман регрессирует OOS. Отбираем по
    КОНСИСТЕНТНОСТИ: сколько из 8 кварталов 2024-2025 карман плюсовой. holdout = 2026Q1+Q2.
    Выводим top-K карманов на пару + диагностику corr(IS_Emed, OOS_E).
    """
    from sklearn.tree import DecisionTreeRegressor
    import glob
    ddir = os.path.dirname(DATA)
    cov_start = pd.Timestamp("2024-01-02"); cov_end = pd.Timestamp("2026-06-15")
    FEATS = ["atr_pct_1d", "atr_pct_4h", "atr_pct15", "htf4", "chop14", "hour", "dow"]
    base = os.environ.get("PK_BASE", "V4").upper()
    TOPK = int(os.environ.get("PK_TOPK", "3"))
    MINQ = int(os.environ.get("PK_MINQN", "15"))            # мин. сделок в квартале, чтобы он считался
    rr = TP_MULT / SL_MULT
    IS_Q = [(y, q) for y in (2024, 2025) for q in (1, 2, 3, 4)]
    OOS_Q = [(2026, 1), (2026, 2)]

    def qb(y, q):
        m1 = (q - 1) * 3 + 1; a = pd.Timestamp(f"{y}-{m1:02d}-01")
        b = pd.Timestamp(f"{y + 1}-01-01") if q == 4 else pd.Timestamp(f"{y}-{m1 + 3:02d}-01")
        return a, b

    print(f"=== POCKETS-Q: квартальный отбор ({base}-база, {rr:.1f}R, maker {FEE_RT*100:.2f}%) ===")
    print(f"карман=E[R]net>0 в квартале; отбор по ЧИСЛУ плюсовых из 8 IS-кварталов; holdout 2026Q1+Q2;")
    print(f"top-{TOPK} карманов/пара (мин. {MINQ} сделок/квартал).\n")
    print(f"{'пара':8} {'rank':>4} {'ISq+':>6} {'IS_Emed':>8} {'OOSq+':>6} {'OOS_E':>7} {'nT':>5}  правило")
    diag = []; summ = {"pairs": 0, "consist": 0, "consist_oos": 0}; recs = []
    for p in sorted(glob.glob(os.path.join(ddir, "*-15m-futures.feather"))):
        pair = os.path.basename(p).replace("-15m-futures.feather", "").replace("_USDT_USDT", "")
        df = load_df(p)
        if df.index.min() > cov_start or df.index.max() < cov_end:
            continue
        f = build(df)
        gl = f["gate_long"].values; gs = f["gate_short"].values
        if base == "V4":
            htf = f["htf4"].values; gl = gl & (htf > 0); gs = gs & (htf < 0)
        tr = _sim_with_feats(df, f, gl, gs, FEATS, TP_MULT)
        if len(tr) < 300:
            continue
        ins = tr[tr["date"] < pd.Timestamp("2026-01-01")]
        clf = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(50, int(0.05 * len(ins))),
                                    random_state=42).fit(ins[FEATS].values, ins["Rnet"].values)
        tr = tr.assign(leaf=clf.apply(tr[FEATS].values))
        leaves = []
        for lf in np.unique(clf.apply(ins[FEATS].values)):
            s = tr[tr["leaf"] == lf]
            es = []; npos = 0
            for (y, q) in IS_Q:
                a, b = qb(y, q); qs = s[(s["date"] >= a) & (s["date"] < b)]["Rnet"]
                if len(qs) >= MINQ:
                    es.append(qs.mean()); npos += int(qs.mean() > 0)
            if len(es) < 5:
                continue
            oes = []; opos = 0
            for (y, q) in OOS_Q:
                a, b = qb(y, q); qs = s[(s["date"] >= a) & (s["date"] < b)]["Rnet"]
                if len(qs) >= MINQ:
                    oes.append(qs.mean()); opos += int(qs.mean() > 0)
            er_oos = s[s["date"] >= pd.Timestamp("2026-01-01")]["Rnet"]
            er_oos = er_oos.mean() if len(er_oos) >= 20 else np.nan
            leaves.append(dict(npos=npos, neval=len(es), med=float(np.median(es)), opos=opos,
                               er_oos=er_oos, n=len(s), rule=_leaf_rule(clf, s[FEATS].iloc[0].values, FEATS)))
        if not leaves:
            continue
        leaves.sort(key=lambda x: (-x["npos"], -x["med"]))
        summ["pairs"] += 1
        if leaves[0]["npos"] >= 6:                          # консистентный: плюс в ≥6/8 кварталов
            summ["consist"] += 1
            if np.isfinite(leaves[0]["er_oos"]) and leaves[0]["er_oos"] > 0:
                summ["consist_oos"] += 1
        for k, L in enumerate(leaves[:TOPK]):
            diag.append((L["med"], L["er_oos"]))
            oe = f"{L['er_oos']:+.3f}" if np.isfinite(L["er_oos"]) else "  —  "
            print(f"{(pair if k==0 else ''):8} {k+1:>4} {L['npos']}/{L['neval']:<4} {L['med']:>+8.3f} "
                  f"{L['opos']}/2   {oe:>7} {L['n']:>5}  {L['rule']}")
            recs.append(dict(pair=pair, rank=k + 1, is_qpos=L["npos"], is_qeval=L["neval"],
                             is_emed=round(L["med"], 4), oos_qpos=L["opos"],
                             oos_e=(round(L["er_oos"], 4) if np.isfinite(L["er_oos"]) else None),
                             n=L["n"], rule=L["rule"]))
        print()
    da = pd.DataFrame(diag, columns=["is", "oos"]).dropna()
    c = np.corrcoef(da["is"], da["oos"])[0, 1] if len(da) > 2 else float("nan")
    print(f"СВОДКА: пар {summ['pairs']}; консистентный карман (лучший плюс в ≥6/8 IS-кварталов): "
          f"{summ['consist']}/{summ['pairs']}; из них OOS+ (2026H1>0): {summ['consist_oos']}.")
    print(f"corr(IS_Emed, OOS_E) по top-{TOPK}: {c:+.2f} (peak-метод давал ~0 → сравнить)")
    pd.DataFrame(recs).to_csv(os.environ.get("PK_OUT", "/tmp/pockets_q.csv"), index=False)
    print(f"CSV → {os.environ.get('PK_OUT', '/tmp/pockets_q.csv')}")


def run_monthly():
    """MONTHLY: месячная эволюция эджа базы и low-vol-кармана — есть ли ДРЕЙФ/переход, а не обрыв.

    Мотив (пользователь): эдж не исчезает за день по всем парам; ищем период смещения. Для каждой
    пары порог low-vol = LV_Q-перцентиль atr_pct_1d на 2024-2025 (per-pair, не фикс). По каждому
    календарному месяцу — E[R]net базы и low-vol-подмножества; агрегируем по парам (медиана + доля
    плюсовых пар). Виден дрейф: плавный спад / резкий слом / цикличность.
    """
    import glob
    ddir = os.path.dirname(DATA)
    cov_start = pd.Timestamp("2024-01-02"); cov_end = pd.Timestamp("2026-06-15")
    FEATS = ["atr_pct_1d", "atr_pct_4h", "atr_pct15", "htf4", "chop14", "hour", "dow"]
    base = os.environ.get("PK_BASE", "V4").upper()
    LVQ = float(os.environ.get("LV_Q", "0.40"))
    rr = TP_MULT / SL_MULT
    months = [str(m) for m in pd.period_range("2024-01", "2026-06", freq="M")]
    agg = {m: {"base": [], "lv": []} for m in months}
    npairs = 0
    for p in sorted(glob.glob(os.path.join(ddir, "*-15m-futures.feather"))):
        df = load_df(p)
        if df.index.min() > cov_start or df.index.max() < cov_end:
            continue
        f = build(df)
        gl = f["gate_long"].values; gs = f["gate_short"].values
        if base == "V4":
            htf = f["htf4"].values; gl = gl & (htf > 0); gs = gs & (htf < 0)
        tr = _sim_with_feats(df, f, gl, gs, FEATS, TP_MULT)
        if len(tr) < 300:
            continue
        npairs += 1
        thr = tr[tr["date"] < pd.Timestamp("2026-01-01")]["atr_pct_1d"].quantile(LVQ)
        tr = tr.assign(m=tr["date"].dt.to_period("M").astype(str), lv=tr["atr_pct_1d"] <= thr)
        for m in months:
            mm = tr[tr["m"] == m]
            if len(mm) >= 10:
                agg[m]["base"].append(mm["Rnet"].mean())
            lv = mm[mm["lv"]]
            if len(lv) >= 8:
                agg[m]["lv"].append(lv["Rnet"].mean())
    print(f"=== MONTHLY: эволюция эджа ({base}-база, {rr:.1f}R, maker, low-vol = нижние {LVQ:.0%} atr_1d/пара) ===")
    print(f"пар {npairs}. По месяцу: медиана E[R]net по парам (base / low-vol) + доля пар с low-vol плюсом.\n")
    print(f"{'месяц':8} {'base_med':>9} {'lv_med':>8} {'lv%+пар':>8} {'nпар':>5}")
    recs = []
    for m in months:
        b = agg[m]["base"]; l = agg[m]["lv"]
        bm = float(np.median(b)) if b else np.nan
        lm = float(np.median(l)) if l else np.nan
        lp = float((np.array(l) > 0).mean() * 100) if l else np.nan
        print(f"{m:8} {bm:>+9.3f} {lm:>+8.3f} {lp:>7.0f}% {len(l):>5}")
        recs.append(dict(month=m, base_med=round(bm, 4) if b else None,
                         lv_med=round(lm, 4) if l else None,
                         lv_pct_pos=round(lp, 1) if l else None, n_pairs=len(l)))
    pd.DataFrame(recs).to_csv(os.environ.get("MO_OUT", "/tmp/monthly.csv"), index=False)
    print(f"\nCSV → {os.environ.get('MO_OUT', '/tmp/monthly.csv')}")


def main():
    if os.environ.get("MONTHLY"):
        run_monthly()
        return
    if os.environ.get("POCKETS_Q"):
        run_pockets_q()
        return
    if os.environ.get("POCKETS"):
        run_pockets()
        return
    if os.environ.get("MULTIPAIR"):
        run_multipair()
        return
    df = load_df(DATA)
    f, VAR = build_variants(df)
    gl = f["gate_long"].values; gs = f["gate_short"].values

    print(f"=== БАЗОВЫЙ ЭДЖ Ишимоку {PAIR} (occupancy-sim, БЕЗ ML) ===")
    print(f"барьеры TP {TP_MULT}(={RR:.1f}R)/SL {SL_MULT}/max {MAX_BARS}бар | "
          f"FEE_RT {FEE_RT*100:.2f}% funding {FUNDING} | гейт-баров long {int(gl.sum())} short {int(gs.sum())}\n")

    # DIAG: eligible-бары (до occupancy) vs сделки + средн. удержание — «баг ли малое n»
    if os.environ.get("DIAG"):
        print(f"{'вариант':14} {'период':8} {'elig_bars':>9} {'сделок':>7} {'avg_hold_ч':>10}")
        for name, (lm, sm) in VAR.items():
            elig = (lm | sm); tr = simulate(df, f, lm, sm)
            for tag, a, b in PERIODS:
                a_, b_ = pd.Timestamp(a), pd.Timestamp(b)
                eb = int((elig & ((df["date"] >= a_) & (df["date"] < b_)).values).sum())
                s = tr[(tr["date"] >= a_) & (tr["date"] < b_)]
                ah = s["bars"].mean() * 0.25 if len(s) else 0.0
                print(f"{name:14} {tag:8} {eb:>9} {len(s):>7} {ah:>10.1f}")
            print()
        return

    # RR_SWEEP: свип тейка (rr = tp/SL) — «выгоднее ли много мелких профитов»
    if os.environ.get("RR_SWEEP"):
        tps = [2.25, 3.0, 3.75, 4.5, 6.0, 7.5]     # 1.5R,2R,2.5R,3R,4R,5R при SL 1.5
        for name, (lm, sm) in VAR.items():
            print(f"--- {name} (net PF по периодам, FEE {FEE_RT*100:.2f}%) ---")
            print(f"{'RR':>5} " + " ".join(f"{t:>8}" for t, _, _ in PERIODS) + f" {'min':>6} {'ΣnT':>6}")
            for tp in tps:
                tr = simulate(df, f, lm, sm, tp_mult=tp)
                cells = []; pfs = []; ntot = 0
                for tag, a, b in PERIODS:
                    r = stats(tr, pd.Timestamp(a), pd.Timestamp(b))
                    if r:
                        cells.append(f"{r['pf_n']:>8.2f}"); pfs.append(r["pf_n"]); ntot += r["n"]
                    else:
                        cells.append(f"{'—':>8}")
                mn = min(pfs) if pfs else float("nan")
                flag = " GATE" if (pfs and mn >= 1.15) else ""
                print(f"{tp/SL_MULT:>4.1f}R " + " ".join(cells) + f" {mn:>6.2f} {ntot:>6}{flag}")
            print()
        return

    print(f"правило: база PF_net≥1.15 на 3/3 → строить ML; иначе нет\n")
    hdr = f"{'вариант':14} {'период':7} {'n':>5} {'WR%':>5} {'E[R]g':>6} {'E[R]net':>7} {'PFg':>5} {'PFnet':>6}"
    for name, (lm, sm) in VAR.items():
        tr = simulate(df, f, lm, sm)
        print(hdr if name == "V0_state" else "")
        pfs = []
        for tag, a, b in PERIODS:
            r = stats(tr, pd.Timestamp(a), pd.Timestamp(b))
            if r is None:
                print(f"{name:14} {tag:7} {'—':>5}"); continue
            flag = " ✅" if r["pf_n"] >= 1.15 else ""
            pfs.append(r["pf_n"])
            print(f"{name:14} {tag:7} {r['n']:>5} {r['wr']:>5.1f} {r['er_g']:>+6.3f} "
                  f"{r['er_n']:>+7.3f} {r['pf_g']:>5.2f} {r['pf_n']:>6.2f}{flag}")
        if pfs:
            print(f"{'':14} {'min':7} {'':>5} {'':>5} {'':>6} {'':>7} {'':>5} {min(pfs):>6.2f}"
                  f"{'  <-- 3/3 gate' if min(pfs)>=1.15 else ''}")
    print("\n✅ = PF_net≥1.15 в периоде. Итог по варианту — строка min (худший период).")


if __name__ == "__main__":
    main()
