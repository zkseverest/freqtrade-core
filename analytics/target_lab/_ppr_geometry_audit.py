"""
Аудит геометрии-конфаундера ppr_native_structural (Пакет B).

Вопрос: OOS-IC 0.42 (impulse) и деньги +12–19% — это ЭДЖ или тривиальный перенос
детерминированной геометрии пробоя (~43% лейбла, реестр §6)?

Метод (локально, ETH 1h 2024-07→2026-06):
 1) IC(reference_feature=структурная позиция close в C1, label) — «геометрический потолок»
    (что даёт ОДНА current-bar структура без обучения). Если ≈ IC ML-групп → геометрия доминирует.
 2) Доля лейблов, РЕШЁННЫХ баром i+1 (мгновенный хит) — механическая часть.
 3) Доля лейблов, где close[i] УЖЕ за барьером на входе (пробойная свеча) — чистая геометрия.
 4) IC на «неоднозначном» подмножестве (убрать механические бары) — выживает ли сигнал.
 5) Placebo: shuffle label → IC должен упасть к 0 (санитар).
 Раздельно IN(<2026-01)/OOS(>=2026-01).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._ppr_geometry_audit
"""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from target_lab.targets import ppr_native_structural as pns

OHLCV = "../user-data-ai/data/binance/futures/ETH_USDT_USDT-1h-futures.feather"
H = 24
OOS = pd.Timestamp("2026-01-01", tz="UTC")


def _ic(a, b):
    m = a.notna() & b.notna()
    return spearmanr(a[m], b[m]).correlation if m.sum() > 200 else np.nan


def label_with_resolve(df, horizon=24, tp_mult=2.0):
    """label + бар разрешения (сколько баров до first-hit) + close-за-барьером-на-входе."""
    c, h, l = df["close"].values, df["high"].values, df["low"].values
    n = len(c)
    lab = np.zeros(n); res = np.full(n, np.nan); preb = np.zeros(n, bool)
    for i in range(1, n - horizon):
        c1 = h[i-1] - l[i-1]
        if c1 <= 0:
            continue
        e = c[i]
        tpL, slL, tpS, slS = e + tp_mult*c1, l[i-1], e - tp_mult*c1, h[i-1]
        # close уже за структурным барьером на входе (пробойная свеча)
        if e >= h[i-1] or e <= l[i-1]:
            preb[i] = True
        fh, fl = h[i+1:i+1+horizon], l[i+1:i+1+horizon]
        lt = np.where(fh >= tpL)[0]; ls = np.where(fl <= slL)[0]
        st = np.where(fl <= tpS)[0]; ss = np.where(fh >= slS)[0]
        lti = lt[0] if len(lt) else horizon; lsi = ls[0] if len(ls) else horizon
        sti = st[0] if len(st) else horizon; ssi = ss[0] if len(ss) else horizon
        lh, sh = lti < lsi, sti < ssi
        if lh and (not sh or lti <= sti):
            lab[i] = 1.0; res[i] = lti
        elif sh:
            lab[i] = -1.0; res[i] = sti
    lab[0] = np.nan; lab[-horizon:] = np.nan
    return pd.Series(lab, index=df.index), pd.Series(res, index=df.index), pd.Series(preb, index=df.index)


def main():
    df = pd.read_feather(OHLCV); df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date")
    lab, res, preb = label_with_resolve(df, H)
    ref = pns.reference_feature(df, H)          # структурная позиция close в C1
    ret1 = np.sign(df["close"].pct_change())     # знак текущего бара (моментум-прокси)
    rng_pos = (df["close"] - df["low"]) / (df["high"] - df["low"] + 1e-9)  # позиция close в текущем баре

    is_in = df.index < OOS
    for tag, msk in [("IN(2024H2-2025)", is_in & lab.notna()), ("OOS(2026)", (~is_in) & lab.notna())]:
        L = lab[msk]
        nz = L[L != 0]
        print(f"\n══════ {tag} | баров={msk.sum()} | не-ноль={len(nz)} ({len(nz)/max(msk.sum(),1):.1%}) ══════")
        # 1) геометрический потолок
        print(f"  IC(ref_structural_pos, label) = {_ic(ref[msk], L):+.3f}   ← «геометрия одной структурой»")
        print(f"  IC(sign(cur_return), label)    = {_ic(ret1[msk], L):+.3f}")
        print(f"  IC(range_pos_in_bar, label)    = {_ic(rng_pos[msk], L):+.3f}")
        # 2) механическая часть
        r = res[msk]; rnz = r[L != 0]
        if len(rnz):
            imm = (rnz <= 0).mean()      # решено баром i+1 (индекс 0 в окне)
            imm2 = (rnz <= 1).mean()
            print(f"  доля не-ноль решена баром i+1: {imm:.1%} | ≤i+2: {imm2:.1%}   ← механический хит")
        # 3) close уже за барьером на входе
        pb = preb[msk]
        print(f"  доля баров close УЖЕ за C1-барьером (пробойная свеча): {pb.mean():.1%}")
        # 4) IC ref на НЕ-пробойном подмножестве (снять чистую геометрию)
        sub = msk & (~preb)
        print(f"  IC(ref, label) на НЕ-пробойных барах: {_ic(ref[sub], lab[sub]):+.3f}  (n={sub.sum()})")
        # 5) placebo shuffle
        rng = np.random.default_rng(42)
        Lsh = pd.Series(rng.permutation(L.values), index=L.index)
        print(f"  placebo IC(ref, SHUFFLED label) = {_ic(ref[msk], Lsh):+.3f}  ← должно ≈0")


if __name__ == "__main__":
    main()
