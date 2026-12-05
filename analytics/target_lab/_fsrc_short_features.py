"""
Ветка FeatureSources: КОРОТКО-ОКОННЫЕ варианты признаков под импульсный горизонт H=1..6h.

Запрос: переориентировать фичи на короткие движения — oi_z окно не 100, а 2..10; аналогично по ВСЕМ
сырьевым входам positioning+cross_market (короткие z-score/изменения/rel-strength). Смотрим влияние на
fwd_ret_H, H∈{1..6}.

Дисциплина (уроки Ф5 + ANCHOR): кандидат считается живым ТОЛЬКО если проходит ДВОЙНОЙ гейт —
(1) перенос: RAW IC знак-стабилен и |IC|≥THR на ≥4/6 пар (ETH+DOT/BCH/SOL/SUI/XRP);
(2) собственная инфо: PARTIAL IC (⊥ own ret_{3,6,12,24}) сохранён на ≥4/6 пар.
Плюс placebo-ориентир: сколько «стабильных на ETH» ожидается по шуму.

Lookahead: сырьё сдвигается shift(1)+ffill(2) как в проде. Запуск:
  cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_short_features
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.cli import _mix_positioning, _mix_cross_market

U = "/home/dev/trade/user-data-ai"
EXT = f"{U}/data/binance/external"
MI = f"{EXT}/market_indices.feather"
HS = [1, 2, 3, 4, 5, 6]
THR = 0.03
IS = ("2025-01-01", "2026-01-01")
OOS = ("2026-01-01", "2026-05-28")
PAIRS = ["ETH", "DOT", "BCH", "SOL", "SUI", "XRP"]
EPS = 1e-9


def _z(s: pd.Series, w: int) -> pd.Series:
    mp = max(2, w // 2)
    return (s - s.rolling(w, min_periods=mp).mean()) / (s.rolling(w, min_periods=mp).std() + EPS)


def _atr_pct(df, period=14):
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period // 2).mean() / (c + EPS)


def short_feats(df: pd.DataFrame) -> pd.DataFrame:
    """Короткооконное семейство из сырья positioning+cross_market (shift(1)+ffill(2))."""
    def sh(c):
        return df[c].ffill(limit=2).shift(1) if c in df.columns else pd.Series(np.nan, index=df.index)
    oi, oiv = sh("pos_oi"), sh("pos_oi_value")
    lg, lt = sh("pos_lsr_glob"), sh("pos_lsr_top")
    tk, bz, fn = sh("pos_taker"), sh("pos_basis_raw"), sh("pos_funding")
    close = df["close"]
    atrp = _atr_pct(df)
    o = {}
    # OI: короткие z-score (2..10) + изменения (1..6) + ускорение
    for w in (2, 3, 5, 8, 10):
        o[f"oi_z_{w}"] = _z(oi, w).clip(-4, 4)
    for w in (1, 2, 3, 6):
        o[f"oi_chg_{w}"] = oi.pct_change(w).clip(-0.2, 0.2)
    o["oi_accel"] = oi.pct_change(1).diff().clip(-0.1, 0.1)
    o["oiv_z_6"] = _z(oiv, 6).clip(-4, 4)
    # LSR (толпа/топы): короткие z + изменения + спред
    for w in (3, 6, 12):
        o[f"lsrg_z_{w}"] = _z(lg, w).clip(-4, 4)
    for w in (1, 3, 6):
        o[f"lsrg_chg_{w}"] = lg.pct_change(w).clip(-1, 1)
    o["lsrt_z_6"] = _z(lt, 6).clip(-4, 4)
    o["lsr_spread_z6"] = _z(lt - lg, 6).clip(-4, 4)
    # taker (агрессия)
    for w in (3, 6):
        o[f"taker_z_{w}"] = _z(np.log(tk.clip(lower=EPS)), w).clip(-4, 4)
    o["taker_chg3"] = tk.pct_change(3).clip(-1, 1)
    # basis (премия)
    for w in (3, 6, 12):
        o[f"basis_z_{w}"] = _z(bz, w).clip(-4, 4)
    for w in (1, 3, 6):
        o[f"basis_chg_{w}"] = (bz - bz.shift(w)).mul(1e4).clip(-50, 50)
    # funding
    o["fund_z_12"] = _z(fn, 12).clip(-4, 4)
    o["fund_chg6"] = (fn - fn.shift(6)).clip(-0.005, 0.005)
    # cross-market: короткий rel-strength к корзине и к BTC (импульсный)
    for w in (2, 3, 6):
        if f"xm_basket_ret_{w}" in df.columns:
            o[f"rel_str_{w}"] = ((close.pct_change(w) - df[f"xm_basket_ret_{w}"])
                                 / (atrp * np.sqrt(w) + EPS)).clip(-6, 6)
        if f"xm_btc_ret_s{w}" in df.columns:
            o[f"rel_btc_{w}"] = ((close.pct_change(w) - df[f"xm_btc_ret_s{w}"])
                                 / (atrp * np.sqrt(w) + EPS)).clip(-6, 6)
    if "xm_breadth_ema50" in df.columns:
        o["breadth"] = df["xm_breadth_ema50"]
        o["breadth_chg6"] = df["xm_breadth_ema50"].diff(6)
    if "xm_disp_24" in df.columns:
        o["disp_z48"] = _z(df["xm_disp_24"], 48).clip(-4, 4)
    return pd.DataFrame(o, index=df.index).replace([np.inf, -np.inf], np.nan)


def _load(base):
    pair = f"{base}/USDT:USDT"
    df = load_feather(U, "binance", pair, "1h", "futures", "20240101-20260630")
    cfg = {"pair": pair, "userdata_dir": U, "exchange": "binance"}
    _mix_positioning(df, EXT, cfg)
    _mix_cross_market(df, MI, cfg)
    return df, short_feats(df)


def _ic(feat, fwd, m):
    d = pd.concat([feat, fwd], axis=1)[m].dropna()
    return float(d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank())) if len(d) >= 100 else np.nan


def _partial(feat, anch, fwd, m):
    d = pd.concat([feat, anch, fwd], axis=1)[m].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) < 100:
        return np.nan
    fr = d.iloc[:, 0].rank().values
    Ar = d.iloc[:, 1:1 + anch.shape[1]].rank().values
    tr = d.iloc[:, -1].rank().values
    Xm = np.column_stack([np.ones(len(d)), Ar])
    b, *_ = np.linalg.lstsq(Xm, fr, rcond=None)
    return float(np.corrcoef(fr - Xm @ b, tr)[0, 1])


def main():
    data = {}
    for base in PAIRS:
        df, F = _load(base)
        close = df["close"]
        anch = pd.DataFrame({f"r{w}": close.pct_change(w) for w in (3, 6, 12, 24)}, index=df.index)
        fwds = {H: np.log(close.shift(-H) / close) for H in HS}
        idx = df.index

        def msk(a, b):
            return (idx >= pd.Timestamp(a, tz="UTC")) & (idx < pd.Timestamp(b, tz="UTC"))
        data[base] = (F, anch, fwds, msk(*IS), msk(*OOS))

    Feth, _, fwe, is_e, oos_e = data["ETH"]
    feats = list(Feth.columns)
    print(f"\n{'='*96}\nКОРОТКИЕ признаки (всего {len(feats)}): ETH-скрин × H=1..6, затем ДВОЙНОЙ гейт "
          f"(перенос+ANCHOR ≥4/6)\n{'='*96}")

    # ETH: лучший H по |OOS IC| и стабильность
    rows = []
    for c in feats:
        best_h, best = 0, 0.0
        stable = False
        for H in HS:
            i_is = _ic(Feth[c], fwe[H], is_e)
            i_oo = _ic(Feth[c], fwe[H], oos_e)
            if abs(i_oo) > best and not np.isnan(i_oo):
                best, best_h = abs(i_oo), H
            if (not np.isnan(i_is) and not np.isnan(i_oo) and np.sign(i_is) == np.sign(i_oo)
                    and abs(i_is) >= THR and abs(i_oo) >= THR):
                stable = True
        rows.append((c, best_h, _ic(Feth[c], fwe[best_h], oos_e), stable))
    R = pd.DataFrame(rows, columns=["feat", "H", "eth_oos", "stable"]).sort_values(
        "eth_oos", key=lambda s: s.abs(), ascending=False)
    n_stable = int(R["stable"].sum())
    print(f"стабильных на ETH (знак IS==OOS, |IC|≥{THR}): {n_stable}/{len(feats)} "
          f"(placebo-ожидание ~{0.11*len(feats):.0f} по шуму) → нужен двойной гейт\n")

    # Двойной гейт по кандидатам (стабильные ETH ∪ топ-10 по |IC|)
    cand = list(dict.fromkeys(R[R["stable"]]["feat"].tolist() + R.head(10)["feat"].tolist()))
    print(f"{'feat':16} {'H':>2} {'ETH':>7} | перенос RAW  | ANCHOR partial | вердикт")
    survivors = []
    for c in cand:
        H = int(R[R["feat"] == c]["H"].iloc[0])
        eth = R[R["feat"] == c]["eth_oos"].iloc[0]
        sign = np.sign(eth)
        raw_ok = part_ok = nav = 0
        for base in PAIRS:
            F, anch, fwds, _, oos = data[base]
            if c not in F.columns:
                continue
            nav += 1
            r = _ic(F[c], fwds[H], oos)
            p = _partial(F[c], anch, fwds[H], oos)
            if not np.isnan(r) and abs(r) >= THR and np.sign(r) == sign:
                raw_ok += 1
            if not np.isnan(p) and abs(p) >= THR and np.sign(p) == sign:
                part_ok += 1
        ok = raw_ok >= 4 and part_ok >= 4
        if ok:
            survivors.append((c, H, eth, raw_ok, part_ok))
        v = "✅ ЖИВ" if ok else ""
        print(f"{c:16} {H:>2} {eth:>+7.3f} | {raw_ok}/{nav} знак-согл | {part_ok}/{nav} ⊥реверсал | {v}")

    print(f"\n{'='*96}\nВЫЖИЛИ ДВОЙНОЙ ГЕЙТ (перенос≥4/6 И ANCHOR≥4/6): {len(survivors)}")
    for c, H, eth, r, p in survivors:
        print(f"  {c} (H={H}, ETH IC={eth:+.3f}, перенос {r}/6, ⊥реверсал {p}/6)")
    if not survivors:
        print("  — ни один короткий признак не прошёл двойной гейт —")


if __name__ == "__main__":
    main()
