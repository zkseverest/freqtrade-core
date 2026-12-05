"""
Tautology-аудит triple_barrier (Пакет B, шаг 0).

Вопрос: barrier-таргет triple_barrier (симметричные ATR-барьеры ±K×ATR вокруг close)
свободен от геометрии-тавтологии? В ppr_native_structural метка была ~на 43%
детерминирована (close уже за структурным барьером) → IC переносился тривиально.
У triple_barrier барьеры СИММЕТРИЧНЫ и отстоят от close на ±K×ATR ⇒ close НИКОГДА
не за барьером на входе ⇒ ожидаем: геометрия НЕ доминирует, ref-feature НЕ предскажет.

Метод (локально, ETH 1h 2024-07→2026-06), раздельно IN(<2026)/OOS(>=2026):
 1) IC(reference_feature = dist(close,EMA)/ATR, label) — «моментум/mean-rev потолок».
    Если ≈ IC ML-групп → таргет предсказуем тривиальной фичой (плохо).
    Если ≈ 0 → сигнал (если будет) реальный, не геометрия (хорошо, то что ищем).
 2) IC(sign(cur_return), label) и IC(range_pos_in_bar, label) — прочие тривиальные прокси.
 3) доля не-ноль решена баром i+1 (механический хит) и доля close-за-барьером (=0 ожидаемо).
 4) баланс классов (+1/0/-1) IN vs OOS — стабильность распределения.
 5) placebo shuffle — санитар (IC→0).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._triple_barrier_audit
"""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from target_lab.targets import triple_barrier as tb

OHLCV = "../user-data-ai/data/binance/futures/ETH_USDT_USDT-1h-futures.feather"
H = 24
TP_K = 2.0
ATR_P = 14
OOS = pd.Timestamp("2026-01-01", tz="UTC")


def _ic(a, b):
    m = a.notna() & b.notna()
    return spearmanr(a[m], b[m]).correlation if m.sum() > 200 else np.nan


def label_with_resolve(df, horizon=H, tp_k=TP_K, atr_period=ATR_P):
    """triple_barrier label + бар разрешения + close-за-барьером-на-входе (ожидаем 0%)."""
    import pandas_ta as ta
    c = df["close"].values; h = df["high"].values; l = df["low"].values
    atr = ta.atr(df["high"], df["low"], df["close"], length=atr_period).values
    n = len(c)
    lab = np.zeros(n); res = np.full(n, np.nan); preb = np.zeros(n, bool)
    for i in range(n - horizon):
        a = atr[i]
        if np.isnan(a) or a <= 0:
            continue
        e = c[i]
        tp_up, tp_dn = e + tp_k*a, e - tp_k*a
        # close за симметричным барьером на входе — по построению невозможно (санитар)
        if e >= tp_up or e <= tp_dn:
            preb[i] = True
        fh = h[i+1:i+1+horizon]; fl = l[i+1:i+1+horizon]
        up = np.where(fh >= tp_up)[0]; dn = np.where(fl <= tp_dn)[0]
        hu, hd = len(up) > 0, len(dn) > 0
        if hu and (not hd or up[0] < dn[0]):
            lab[i] = 1.0; res[i] = up[0]
        elif hd:
            lab[i] = -1.0; res[i] = dn[0]
    lab[:atr_period] = np.nan; lab[-horizon:] = np.nan
    return pd.Series(lab, index=df.index), pd.Series(res, index=df.index), pd.Series(preb, index=df.index)


def main():
    df = pd.read_feather(OHLCV); df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date")
    lab, res, preb = label_with_resolve(df)
    ref = tb.reference_feature(df, H, ATR_P)                 # dist(close,EMA)/ATR
    ret1 = np.sign(df["close"].pct_change())
    rng_pos = (df["close"] - df["low"]) / (df["high"] - df["low"] + 1e-9)

    is_in = df.index < OOS
    for tag, msk in [("IN(2024H2-2025)", is_in & lab.notna()), ("OOS(2026)", (~is_in) & lab.notna())]:
        L = lab[msk]
        nz = L[L != 0]
        up = (L == 1).sum(); dn = (L == -1).sum(); fl = (L == 0).sum()
        print(f"\n══════ {tag} | баров={msk.sum()} | не-ноль={len(nz)} ({len(nz)/max(msk.sum(),1):.1%}) ══════")
        print(f"  классы: +1={up} ({up/max(len(L),1):.1%})  0={fl} ({fl/max(len(L),1):.1%})  -1={dn} ({dn/max(len(L),1):.1%})")
        # 1) моментум/mean-rev потолок
        print(f"  IC(dist_ema/atr, label)        = {_ic(ref[msk], L):+.3f}   ← «одна past-only фича»")
        print(f"  IC(sign(cur_return), label)    = {_ic(ret1[msk], L):+.3f}")
        print(f"  IC(range_pos_in_bar, label)    = {_ic(rng_pos[msk], L):+.3f}")
        # 3) механика
        r = res[msk]; rnz = r[L != 0]
        if len(rnz):
            print(f"  доля не-ноль решена баром i+1: {(rnz<=0).mean():.1%} | ≤i+2: {(rnz<=1).mean():.1%}   ← механический хит")
        print(f"  доля close УЖЕ за барьером на входе: {preb[msk].mean():.1%}  (ожидаем 0% — симметрия)")
        # 5) placebo
        rng = np.random.default_rng(42)
        Lsh = pd.Series(rng.permutation(L.values), index=L.index)
        print(f"  placebo IC(ref, SHUFFLED label) = {_ic(ref[msk], Lsh):+.3f}  ← должно ≈0")


if __name__ == "__main__":
    main()
