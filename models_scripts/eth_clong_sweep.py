"""Шаг 5 каскадной long-ветки: офлайн-свип порога меты × MAE-вето (переобучение НЕ нужно).

Порог и вето не входят в метку — модели переиспользуются, свип идёт по сохранённым
предсказаниям (`backtesting_predictions/*.feather`). Симуляция честная по занятости:
`max_open_trades = 1`, вход только когда слот свободен, выход по первому касанию барьера
или по тайм-экзиту `max_trade_hours`.

⚠️ Это СКРИН. По журналу (правило, подтверждено трижды) он систематически оптимистичнее
money-прогона примерно на 0.2–0.3 PF. Вердикт — только money-прогоном лучших ячеек.

Запуск: CLONG_VAR=c1|c2 python3 /freqtrade/user_data/models/eth_clong_sweep.py
"""
from __future__ import annotations

import glob
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eth_clong_tree as T  # noqa: E402

VAR = os.environ.get("CLONG_VAR", "c1")
SIDE = T.SIDE
PREFIX = T.PREFIX
MAX_HOURS = 36           # entry_params.max_trade_hours ветки
SL_MULT, TP_MULT = 1.5, 3.75
THRS = [-1.0, -0.5, -0.3, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
MAES = [None, 1.2, 1.0, 0.9, 0.8, 0.7]
PERIODS = (("2024", "2024-01-01", "2025-01-01"),
           ("2025", "2025-01-01", "2026-01-01"),
           ("2026H1", "2026-01-01", "2026-07-01"))


def load_preds_var(var: str) -> pd.DataFrame:
    frames = []
    for tag in ("2024", "solo", "oos26"):
        files = sorted(glob.glob(
            f"{T.MODELS}/{PREFIX}_{var}_{tag}/backtesting_predictions/*.feather"))
        if files:
            frames.append(pd.concat([pd.read_feather(f) for f in files], ignore_index=True))
    if not frames:
        raise SystemExit(f"нет предсказаний для варианта {var}")
    p = pd.concat(frames, ignore_index=True).drop_duplicates(subset="date", keep="last")
    p["date"] = pd.to_datetime(p["date"], utc=True)
    return p.set_index("date").sort_index()


def simulate(close, high, low, atr, gate, pred, mae, thr, mae_max, lo, hi,
             gate_long=None) -> tuple:
    """Проход по барам [lo, hi) с занятостью слота. Возврат: список R сделок.

    SIDE='both' — направление сделки определяется тем, КАКОЙ гейт активен на баре
    (гейты Ишимоку взаимно исключающие, пересечение 0 баров), поэтому `gate_long[t]`
    однозначно задаёт сторону. Для 'long'/'short' сторона фиксирована.
    """
    rr = TP_MULT / SL_MULT
    fixed_long = SIDE == "long"
    both = SIDE == "both"
    out, t, n = [], lo, hi
    while t < n:
        if not gate[t] or not np.isfinite(pred[t]) or pred[t] < thr:
            t += 1
            continue
        if mae_max is not None and (not np.isfinite(mae[t]) or mae[t] > mae_max):
            t += 1
            continue
        a = atr[t]
        if not np.isfinite(a) or a <= 0:
            t += 1
            continue
        is_long = bool(gate_long[t]) if both else fixed_long
        entry, risk = close[t], SL_MULT * a
        end = min(t + MAX_HOURS, len(close) - 1)
        r, exit_i = None, end
        for k in range(t + 1, end + 1):
            sl_hit = (low[k] <= entry - risk) if is_long else (high[k] >= entry + risk)
            tp_hit = (high[k] >= entry + TP_MULT * a) if is_long else (low[k] <= entry - TP_MULT * a)
            if sl_hit:
                r, exit_i = -1.0, k
                break
            if tp_hit:
                r, exit_i = rr, k
                break
        if r is None:
            end_r = (close[end] - entry) / risk if is_long else (entry - close[end]) / risk
            r = float(np.clip(end_r, -1.0, rr))
        out.append(r)
        t = exit_i + 1
    return out


def main() -> None:
    preds = load_preds_var(VAR)
    df = pd.read_feather(T.DATA)
    df.index = pd.DatetimeIndex(df["date"])
    # гейт оценки: для 'both' — объединение (long ∨ short), сторона сделки берётся по gl
    from eth_long_s1_regime_select import ichimoku_gate_long as _gl, ichimoku_gate_short as _gs
    gl_s = _gl(df).fillna(False)
    gate_s = (gl_s | _gs(df).fillna(False)) if SIDE == "both" else T.ichimoku_gate_long(df).fillna(False)
    atr_s = T.atr_wilder(df)

    j = df.join(preds[["&-trend_slope", "&-mae"]])
    close = j["close"].to_numpy(float)
    high = j["high"].to_numpy(float)
    low = j["low"].to_numpy(float)
    atr = atr_s.to_numpy(float)
    gate = gate_s.to_numpy(bool)
    gate_long_arr = gl_s.to_numpy(bool)
    pred = j["&-trend_slope"].to_numpy(float)
    mae = j["&-mae"].to_numpy(float)

    bounds = {}
    for tag, a, b in PERIODS:
        idx = np.where((j.index >= a) & (j.index < b) & j["&-trend_slope"].notna().to_numpy())[0]
        bounds[tag] = (int(idx.min()), int(idx.max()) + 1) if len(idx) else (0, 0)
        print(f"{tag}: баров с предсказанием {len(idx)}")

    rows = []
    for thr in THRS:
        for mm in MAES:
            rec = {"thr": thr, "mae": mm if mm is not None else np.nan}
            ok = True
            for tag, _, _ in PERIODS:
                lo, hi = bounds[tag]
                rs = np.array(simulate(close, high, low, atr, gate, pred, mae, thr, mm,
                                       lo, hi, gate_long_arr))
                if len(rs) < 10:
                    ok = False
                w, l = rs[rs > 0].sum(), -rs[rs < 0].sum()
                rec[f"n_{tag}"] = len(rs)
                rec[f"R_{tag}"] = float(rs.sum())
                rec[f"PF_{tag}"] = float(w / l) if l > 0 else np.inf
            rec["min_PF"] = min(rec[f"PF_{t}"] for t, _, _ in PERIODS)
            rec["enough"] = ok
            rows.append(rec)
    res = pd.DataFrame(rows).sort_values("min_PF", ascending=False)
    out_dir = T.OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    res.to_csv(f"{out_dir}/c{SIDE}_{VAR}_sweep.csv", index=False)

    print(f"\n=== СКРИН {VAR}: ТОП-15 ячеек по min_PF (≥10 сделок на каждом периоде) ===")
    show = res[res["enough"]].head(15)
    cols = ["thr", "mae", "n_2024", "PF_2024", "n_2025", "PF_2025",
            "n_2026H1", "PF_2026H1", "min_PF"]
    print(show[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    n15 = int((res["enough"] & (res["min_PF"] >= 1.5)).sum())
    print(f"\nячеек с min_PF ≥ 1.5 (скрин): {n15} из {int(res['enough'].sum())}")


if __name__ == "__main__":
    main()
