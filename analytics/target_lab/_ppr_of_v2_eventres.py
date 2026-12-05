"""
PPR × Orderflow — пилот v2 (Ф3): подпись потока на СОБЫТИЙНОМ разрешении (volbar) внутри C1→C2.

Ветка: user-data-ai/strategies/PPR_Orderflow_MetaLabeling_Research_2026-07.md (спецификация — §5.1).
Вопрос (H2): отличает ли внутрибаровая ордерфлоу-подпись успешные PPR от ложных,
хотя часовой агрегат (v1) не отличил (AUC≈0.5).

Дизайн (пре-регистрация §5.1):
  - meta-label: triple-barrier k=1·ATR(14 Wilder), Hmax=24, вход close[C2], SL-first, timeout исключён;
  - окна volbar: C1, C2 (до входа), C1_late/C2_late, low-zone (у экстремума C1), break (после пробоя);
  - short зеркально: направленные колонки ×(−1), absorb_buy↔absorb_sell, зоны/пробой по high/low;
  - 24 фичи (§5.1), AUC Mann–Whitney per ячейка {ETH,SOL}×{IS 2025, OOS 2026H1};
  - гейт: |AUC−0.5|≥0.05 + знак во всех 4 ячейках + N≥100/группа; затем контроль остатка (|ret_C2|/ATR, ATR/close).

Запуск: python3 analytics/target_lab/_ppr_of_v2_eventres.py
Выход: analytics/target_lab/runs/ppr_of_v2_auc.csv + ppr_of_v2_events_<PAIR>_<SIDE>.csv + stdout-сводка.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path("/home/dev/trade")
sys.path.insert(0, str(ROOT / "analytics" / "signals"))

from ppr_long import compute as ppr_long  # noqa: E402
from ppr_short import compute as ppr_short  # noqa: E402

OF_DIR = ROOT / "user-data-ai" / "data" / "binance" / "orderflow"
OHLCV_DIR = ROOT / "user_data" / "data" / "binance" / "futures"
RUNS_DIR = ROOT / "analytics" / "target_lab" / "runs"

PAIRS = ["ETH", "SOL"]
K_ATR = 1.0          # барьер k·ATR (самый чистый по v1 — минимум timeout)
HMAX = 24            # горизонт барьера, баров 1h
MIN_VOLBARS = 3      # минимум volbar в C1 и в C2, иначе событие пропускаем
LOWZONE_FRAC = 0.25  # зона «у экстремума C1»: 25% диапазона C1
IS_LO, IS_HI = "2025-01-01", "2026-01-01"    # in-sample
OOS_LO, OOS_HI = "2026-01-01", "2026-07-01"  # out-of-sample

# направленные колонки volbar — для short зеркалим знаком
DIR_COLS = ["delta", "ofi", "large_ofi", "ofi_count", "poc_delta", "run_len_signed", "aggr_size_asym"]


def atr_wilder(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """ATR по Уайлдеру (RMA) на 1h OHLCV."""
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean()


def triple_barrier(df: pd.DataFrame, idx: np.ndarray, side: str, atr: pd.Series) -> np.ndarray:
    """Meta-label исхода: 1=TP раньше SL, 0=SL раньше (SL-first при конфликте), -1=timeout."""
    high, low, close = df["high"].values, df["low"].values, df["close"].values
    out = np.full(len(idx), -1, dtype=int)
    for j, t in enumerate(idx):
        entry = close[t]
        a = atr.iloc[t]
        if not np.isfinite(a) or a <= 0:
            continue
        if side == "long":
            tp, sl = entry + K_ATR * a, entry - K_ATR * a
        else:
            tp, sl = entry - K_ATR * a, entry + K_ATR * a
        for t2 in range(t + 1, min(t + 1 + HMAX, len(df))):
            hit_tp = high[t2] >= tp if side == "long" else low[t2] <= tp
            hit_sl = low[t2] <= sl if side == "long" else high[t2] >= sl
            if hit_sl:            # консервативно: SL первым при конфликте в одном баре
                out[j] = 0
                break
            if hit_tp:
                out[j] = 1
                break
    return out


def vw(x: np.ndarray, v: np.ndarray) -> float:
    """Объёмно-взвешенное среднее; NaN если объёма нет."""
    sv = v.sum()
    return float((x * v).sum() / sv) if sv > 0 else np.nan


def event_features(vb: pd.DataFrame, i0: int, i1: int, i2: int,
                   c1_low: float, c1_high: float, side: str) -> dict[str, float]:
    """Фичи подписи по volbar-последовательности события (C1=[i0,i1), C2=[i1,i2)).

    vb — уже зеркалированный для short df (направленные колонки в терминах направления сделки,
    absorb_* переставлены). Ценовая логика (зоны, пробой) ветвится по side здесь.
    """
    c1, c2 = vb.iloc[i0:i1], vb.iloc[i1:i2]
    n1, n2 = len(c1), len(c2)
    if n1 < MIN_VOLBARS or n2 < MIN_VOLBARS:
        return {}
    both = vb.iloc[i0:i2]
    v1, v2 = c1["total_vol"].values, c2["total_vol"].values
    c1_late = c1.iloc[n1 // 2:]
    c2_early, c2_late = c2.iloc[: n2 // 2], c2.iloc[n2 // 2:]

    # зона у экстремума C1 (long: у минимума; short: у максимума) — бары C1∪C2
    rng = max(c1_high - c1_low, 1e-12)
    if side == "long":
        zone = both[both["low"].values <= c1_low + LOWZONE_FRAC * rng]
    else:
        zone = both[both["high"].values >= c1_high - LOWZONE_FRAC * rng]

    # бары C2 после первого пробоя уровня C1
    if side == "long":
        brk_mask = c2["high"].values > c1_high
    else:
        brk_mask = c2["low"].values < c1_low
    brk = c2.iloc[int(np.argmax(brk_mask)):] if brk_mask.any() else c2.iloc[0:0]

    # траектория CVD по C1→C2 (delta уже в терминах направления сделки: минимум = пик контр-агрессии)
    cum = both["delta"].values.cumsum()
    imin = int(np.argmin(cum))
    abs_sum = float(np.abs(both["delta"].values).sum())

    f: dict[str, float] = {}
    # C1 «продавили» (в терминах сделки: контр-агрессия)
    f["c1_ofi"] = vw(c1["ofi"].values, v1)
    f["c1_late_ofi"] = vw(c1_late["ofi"].values, c1_late["total_vol"].values)
    f["c1_sell_climax"] = float(c1["ofi"].min())
    # «выкупили у минимума» — low-zone
    zv = zone["total_vol"].values
    f["lowzone_delta_norm"] = float(zone["delta"].sum() / zv.sum()) if zv.sum() > 0 else np.nan
    f["lowzone_absorb_sell"] = vw(zone["absorb_sell"].values, zv) if len(zone) else np.nan
    f["lowzone_large_ofi"] = vw(zone["large_ofi"].values, zv) if len(zone) else np.nan
    # разворот потока (CVD)
    f["cvd_flip_pos"] = imin / max(len(both) - 1, 1)
    f["cvd_recovery"] = (cum[-1] - cum[imin]) / abs_sum if abs_sum > 0 else np.nan
    # C2 «пробили»
    f["c2_ofi"] = vw(c2["ofi"].values, v2)
    f["c2_late_ofi"] = vw(c2_late["ofi"].values, c2_late["total_vol"].values)
    f["c2_large_ofi_late_minus_early"] = (
        vw(c2_late["large_ofi"].values, c2_late["total_vol"].values)
        - vw(c2_early["large_ofi"].values, c2_early["total_vol"].values)
    )
    f["break_ofi"] = vw(brk["ofi"].values, brk["total_vol"].values) if len(brk) else np.nan
    f["break_large_ofi"] = vw(brk["large_ofi"].values, brk["total_vol"].values) if len(brk) else np.nan
    f["c2_poc_delta"] = vw(c2["poc_delta"].values, v2)
    f["c2_run_late"] = float(c2_late["run_len_signed"].max())
    # абсорбция (зацепка v1)
    f["c2_absorb_sell"] = vw(c2["absorb_sell"].values, v2)
    f["c1_late_absorb_sell"] = vw(c1_late["absorb_sell"].values, c1_late["total_vol"].values)
    # крупный игрок / размер
    f["c2_aggr_size_asym"] = vw(c2["aggr_size_asym"].values, v2)
    sizes = both["avg_trade_size"].values
    slope = np.polyfit(np.arange(len(sizes)), sizes, 1)[0] / max(sizes.mean(), 1e-12)
    f["size_dir_slope"] = float(slope * np.sign(both["delta"].sum()))
    # интенсивность/токсичность [vola-контроль]
    f["nbars_ratio"] = n2 / n1
    f["c2_vpin"] = vw(c2["vpin_bucket"].values, v2)
    f["c2_size_kurtosis"] = vw(c2["size_kurtosis"].values, v2)
    f["c2_block_cluster"] = vw(c2["block_cluster"].values, v2)
    f["c2_large_frac"] = vw(c2["large_frac"].values, v2)
    return f


def build_events(pair: str, side: str) -> pd.DataFrame:
    """События PPR пары/стороны: meta-label + фичи подписи + контрольные переменные."""
    ohlcv = pd.read_feather(OHLCV_DIR / f"{pair}_USDT_USDT-1h-futures.feather")
    ohlcv = ohlcv.sort_values("date").reset_index(drop=True)
    atr = atr_wilder(ohlcv)

    mask = (ppr_long if side == "long" else ppr_short)(ohlcv)
    idx = np.where(mask.values)[0]
    idx = idx[(idx >= 1) & (idx + HMAX < len(ohlcv))]  # нужен C1 и полный горизонт
    labels = triple_barrier(ohlcv, idx, side, atr)

    vb = pd.read_feather(OF_DIR / f"{pair}USDT-um-volbar.feather").sort_values("date").reset_index(drop=True)
    if side == "short":  # зеркало: поток в терминах направления сделки
        vb = vb.copy()
        vb[DIR_COLS] = -vb[DIR_COLS]
        vb[["absorb_buy", "absorb_sell"]] = vb[["absorb_sell", "absorb_buy"]].values
    ts = vb["date"].values.astype("datetime64[ns]")

    dates = ohlcv["date"].values.astype("datetime64[ns]")
    hour = np.timedelta64(1, "h")
    rows = []
    for t, lab in zip(idx, labels):
        c1_open, c2_open = dates[t - 1], dates[t]
        i0 = int(np.searchsorted(ts, c1_open, side="right"))
        i1 = int(np.searchsorted(ts, c2_open, side="right"))
        i2 = int(np.searchsorted(ts, c2_open + hour, side="right"))
        f = event_features(vb, i0, i1, i2,
                           float(ohlcv["low"].iloc[t - 1]), float(ohlcv["high"].iloc[t - 1]), side)
        if not f:
            continue
        c2o, c2c = ohlcv["open"].iloc[t], ohlcv["close"].iloc[t]
        f.update({
            "date": ohlcv["date"].iloc[t], "label": lab,
            # контрольные переменные (§2 п.5): сила C2 и вола
            "abs_ret_c2_atr": abs(c2c - c2o) / atr.iloc[t] if atr.iloc[t] > 0 else np.nan,
            "atr_pct": atr.iloc[t] / c2c,
        })
        rows.append(f)
    return pd.DataFrame(rows)


def auc_mw(x: np.ndarray, y: np.ndarray) -> float:
    """AUC(фича; success vs fail) через Mann–Whitney U."""
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 < 10 or n0 < 10:
        return np.nan
    u = mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided").statistic
    return float(u / (n1 * n0))


def residualize(x: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """Остаток OLS-регрессии фичи на контрольные переменные (с константой)."""
    ok = np.isfinite(x) & np.isfinite(controls).all(axis=1)
    out = np.full_like(x, np.nan, dtype=float)
    if ok.sum() < 30:
        return out
    a = np.column_stack([np.ones(ok.sum()), controls[ok]])
    beta, *_ = np.linalg.lstsq(a, x[ok], rcond=None)
    out[ok] = x[ok] - a @ beta
    return out


def main() -> None:
    RUNS_DIR.mkdir(exist_ok=True)
    feat_cols: list[str] | None = None
    events: dict[tuple[str, str], pd.DataFrame] = {}
    for pair in PAIRS:
        for side in ["long", "short"]:
            ev = build_events(pair, side)
            events[(pair, side)] = ev
            ev.to_csv(RUNS_DIR / f"ppr_of_v2_events_{pair}_{side}.csv", index=False)
            n1, n0, nt = (ev["label"] == 1).sum(), (ev["label"] == 0).sum(), (ev["label"] == -1).sum()
            print(f"{pair} {side}: событий {len(ev)} | success {n1} / fail {n0} / timeout {nt} "
                  f"| WR(без timeout) {n1 / max(n1 + n0, 1):.1%}")
            if feat_cols is None:
                feat_cols = [c for c in ev.columns if c not in
                             ("date", "label", "abs_ret_c2_atr", "atr_pct")]

    results = []
    assert feat_cols is not None
    for side in ["long", "short"]:
        for pair in PAIRS:
            ev = events[(pair, side)]
            ev = ev[ev["label"] >= 0]  # timeout исключён
            cells = {
                "IS": ev[(ev["date"] >= IS_LO) & (ev["date"] < IS_HI)],
                "OOS": ev[(ev["date"] >= OOS_LO) & (ev["date"] < OOS_HI)],
            }
            for period, sub in cells.items():
                y = sub["label"].values
                ctrl = sub[["abs_ret_c2_atr", "atr_pct"]].values
                for fc in feat_cols:
                    x = sub[fc].values.astype(float)
                    a = auc_mw(x, y)
                    ar = auc_mw(residualize(x, ctrl), y)
                    rho_ret = spearmanr(x, sub["abs_ret_c2_atr"].values, nan_policy="omit").statistic
                    results.append({"side": side, "pair": pair, "period": period, "feature": fc,
                                    "n_succ": int((y == 1).sum()), "n_fail": int((y == 0).sum()),
                                    "auc": a, "auc_resid": ar, "rho_absret": rho_ret})

    res = pd.DataFrame(results)
    res.to_csv(RUNS_DIR / "ppr_of_v2_auc.csv", index=False)

    # сводка: знак-согласованность по 4 ячейкам стороны
    print("\n=== Сводка per сторона: AUC по 4 ячейкам (гейт: |AUC-0.5|>=0.05 и один знак во всех) ===")
    for side in ["long", "short"]:
        r = res[res["side"] == side].pivot_table(index="feature", columns=["pair", "period"], values="auc")
        r.columns = [f"{p}_{q}" for p, q in r.columns]
        dev = r - 0.5
        r["min_abs_dev"] = dev.abs().min(axis=1)
        r["sign_agree"] = (np.sign(dev).nunique(axis=1) == 1)
        r["PASS"] = r["sign_agree"] & (r["min_abs_dev"] >= 0.05)
        print(f"\n--- {side.upper()} ---")
        print(r.sort_values("min_abs_dev", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
