"""
Ветка FeatureSources: валидация НЕТРИВИАЛЬНОСТИ режим-условного money-результата.

Вопрос: даёт ли positioning-фича эдж СВЕРХ простой эксплуатации тренда (режим-детектор — ценовой!)
и сверх buy&hold? Контрфакты (те же H=6, косты 12бп round-trip, пулинг 6 пар, IS/OOS):

  1. B&H: доходность периода per pair + средняя по 6 парам; и «лонг каждый бар» per-trade масштаб.
  2. Régime-follow бейслайн: шорт КАЖДОГО DOWN-бара / лонг каждого UP-бара (без фичи).
     Если signal-правило ≈ бейслайну → фича тривиальна (эдж = ценовой режим).
  3. Декомпозиция стороны signal-правила: dir=−sign(z) в DOWN — z>0(шорт толпы-лонга) vs z<0(лонг).
  4. Плацебо: циркулярный сдвиг z-ряда (≥168h) ×200 внутри того же режима — рандомизирует
     тайминг/сторону фичи, сохраняя режим и автокорреляции. P(placebo ≥ observed).
  5. Non-overlap эквити-прокси: greedy-отбор сигналов с шагом ≥H → последовательные сделки,
     сумма net@12 per pair → средняя по парам. Сравнимо с B&H периода напрямую.

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_regime_money_baselines
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.cli import _mix_positioning, _mix_cross_market
from feature_lab.features.positioning import build as pos_build

U = "/home/dev/trade/user-data-ai"
EXT = f"{U}/data/binance/external"
MI = f"{EXT}/market_indices.feather"
PAIRS = ["ETH", "DOT", "BCH", "SOL", "SUI", "XRP"]
H, THR, ER_W, ER_THR, COST = 6, 1.0, 48, 0.30, 12.0
N_TRIALS = 200
IS = ("2025-01-01", "2026-01-01")
OOS = ("2026-01-01", "2026-05-28")
EPS = 1e-9
CANDS = [("lsr_global", "DOWN", -1), ("oi_z_100", "DOWN", -1), ("oi_chg_24", "DOWN", -1),
         ("fund_x_oi", "DOWN", -1), ("fund_cum_72", "UP", +1), ("oi_price_div_6", "UP", +1)]


def _regime(close):
    net = (close - close.shift(ER_W)).abs()
    path = close.diff().abs().rolling(ER_W).sum()
    er = net / (path + EPS)
    d = np.sign(close - close.shift(ER_W))
    reg = np.where(er < ER_THR, "SIDE", np.where(d > 0, "UP", "DOWN"))
    reg = pd.Series(reg, index=close.index, dtype=object)
    reg[er.isna() | d.isna()] = None
    return reg


def _tz(s, w=168):
    return (s - s.rolling(w, min_periods=w // 2).mean()) / (s.rolling(w, min_periods=w // 2).std() + EPS)


def _load(base):
    pair = f"{base}/USDT:USDT"
    df = load_feather(U, "binance", pair, "1h", "futures", "20240101-20260630")
    cfg = {"pair": pair, "userdata_dir": U, "exchange": "binance"}
    _mix_positioning(df, EXT, cfg)
    _mix_cross_market(df, MI, cfg)
    F = pos_build(df)
    close = df["close"]
    out = pd.DataFrame(index=df.index)
    for feat, _, _ in CANDS:
        out[f"z_{feat}"] = _tz(F[feat])
    out["reg"] = _regime(close).values
    out["fwd"] = (close.shift(-H) / close - 1.0).values
    out["close"] = close.values
    idx = df.index
    out["per"] = np.where((idx >= pd.Timestamp(IS[0], tz="UTC")) & (idx < pd.Timestamp(IS[1], tz="UTC")), "IS",
                          np.where((idx >= pd.Timestamp(OOS[0], tz="UTC")) & (idx < pd.Timestamp(OOS[1], tz="UTC")),
                                   "OOS", None))
    return out


def _st(rets: np.ndarray) -> str:
    if len(rets) == 0:
        return "n=0"
    net = rets - COST
    return (f"N={len(rets):5d} WR={100*(rets>0).mean():5.1f}% gross={rets.mean():+7.2f} "
            f"net@12={net.mean():+7.2f}")


def _nonoverlap_sum(pos_idx: np.ndarray, rets: np.ndarray) -> tuple[float, int]:
    """Greedy non-overlap (шаг ≥H): сумма net@12 последовательных сделок."""
    tot, n, last = 0.0, 0, -10**9
    for p, r in zip(pos_idx, rets):
        if p >= last + H:
            tot += r - COST
            n += 1
            last = p
    return tot, n


def main():
    data = {b: _load(b) for b in PAIRS}
    rng = np.random.default_rng(42)

    # ── 1. B&H ────────────────────────────────────────────────────────────────
    print(f"\n{'='*88}\n1. BUY & HOLD (справка масштаба)\n{'='*88}")
    for per, (a, b) in [("IS", IS), ("OOS", OOS)]:
        tot = []
        row = []
        for base in PAIRS:
            F = data[base]
            sub = F[F["per"] == per]
            r = (sub["close"].iloc[-1] / sub["close"].iloc[0] - 1) * 1e4
            tot.append(r)
            row.append(f"{base}:{r:+.0f}")
        print(f"  {per:3}:총 бп: " + " ".join(row) + f"  | ср.6пар={np.mean(tot):+.0f} бп")

    # ── 2. Régime-follow бейслайн ────────────────────────────────────────────
    print(f"\n{'='*88}\n2. RÉGIME-FOLLOW бейслайн (шорт каждый DOWN-бар / лонг каждый UP-бар, H=6)\n{'='*88}")
    base_stats = {}
    for per in ("IS", "OOS"):
        for reg, side in [("DOWN", -1), ("UP", +1)]:
            rets = []
            for b in PAIRS:
                F = data[b]
                m = (F["per"] == per) & (F["reg"] == reg) & F["fwd"].notna()
                rets.append(side * F.loc[m, "fwd"].values * 1e4)
            rr = np.concatenate(rets)
            base_stats[(per, reg)] = rr.mean() - COST if len(rr) else np.nan
            print(f"  {per:3} {reg:4}({'short' if side<0 else 'long '}): {_st(rr)}")

    # ── 3. Signal-правила + декомпозиция стороны + lift vs бейслайн ─────────
    print(f"\n{'='*88}\n3. SIGNAL-правила: side-декомпозиция и lift vs régime-follow\n{'='*88}")
    for feat, reg, sgn in CANDS:
        for per in ("IS", "OOS"):
            parts = {}
            for b in PAIRS:
                F = data[b]
                m = (F["per"] == per) & (F["reg"] == reg) & (F[f"z_{feat}"].abs() >= THR) & F["fwd"].notna()
                z = F.loc[m, f"z_{feat}"]
                ret = (sgn * np.sign(z) * F.loc[m, "fwd"] * 1e4)
                parts.setdefault("all", []).append(ret.values)
                parts.setdefault("z>0", []).append(ret[z > 0].values)
                parts.setdefault("z<0", []).append(ret[z < 0].values)
            allr = np.concatenate(parts["all"])
            zp = np.concatenate(parts["z>0"]); zn = np.concatenate(parts["z<0"])
            lift = (allr.mean() - COST) - base_stats[(per, reg)] if len(allr) else np.nan
            print(f"  {feat:16} {reg:4} {per:3}: {_st(allr)}  | z>0: n={len(zp)},g={zp.mean() if len(zp) else 0:+.1f}"
                  f" | z<0: n={len(zn)},g={zn.mean() if len(zn) else 0:+.1f} | LIFT vs бейслайн={lift:+.2f} бп")

    # ── 4. Плацебо (сдвиг z, режим сохранён) ─────────────────────────────────
    print(f"\n{'='*88}\n4. ПЛАЦЕБО (циркулярный сдвиг z ×{N_TRIALS}, режим сохранён) — mean net@12\n{'='*88}")
    for label, rules in [("lsr_global@DOWN", [("lsr_global", "DOWN", -1)]), ("COMBINED-6", CANDS)]:
        obs = {}
        for per in ("IS", "OOS"):
            rr = []
            for feat, reg, sgn in rules:
                for b in PAIRS:
                    F = data[b]
                    m = (F["per"] == per) & (F["reg"] == reg) & (F[f"z_{feat}"].abs() >= THR) & F["fwd"].notna()
                    z = F.loc[m, f"z_{feat}"]
                    rr.append((sgn * np.sign(z) * F.loc[m, "fwd"] * 1e4).values)
            obs[per] = np.concatenate(rr).mean() - COST
        null = {"IS": [], "OOS": []}
        for _ in range(N_TRIALS):
            sums = {"IS": [0.0, 0], "OOS": [0.0, 0]}
            for feat, reg, sgn in rules:
                for b in PAIRS:
                    F = data[b]
                    zv = F[f"z_{feat}"].values
                    o = int(rng.integers(168, len(zv) - 168))
                    zs = np.roll(zv, o)
                    for per in ("IS", "OOS"):
                        m = ((F["per"] == per) & (F["reg"] == reg) & F["fwd"].notna()).values
                        mm = m & (np.abs(zs) >= THR) & np.isfinite(zs)
                        r = sgn * np.sign(zs[mm]) * F["fwd"].values[mm] * 1e4
                        sums[per][0] += r.sum(); sums[per][1] += len(r)
            for per in ("IS", "OOS"):
                null[per].append(sums[per][0] / max(sums[per][1], 1) - COST)
        for per in ("IS", "OOS"):
            na = np.array(null[per])
            p = float((na >= obs[per]).mean())
            print(f"  {label:16} {per:3}: observed={obs[per]:+7.2f} | placebo mean={na.mean():+7.2f} "
                  f"(σ={na.std():.2f}) | P(placebo≥obs)={p:.3f}")

    # ── 5. Non-overlap эквити-прокси vs B&H ──────────────────────────────────
    print(f"\n{'='*88}\n5. NON-OVERLAP эквити-прокси (шаг ≥{H}h, net@12, сумма за период; ср. по 6 парам)\n{'='*88}")
    for per in ("IS", "OOS"):
        rows = []
        for label, mode in [("lsr_global@DOWN", "sig"), ("short-all-DOWN", "base")]:
            tots, ns = [], []
            for b in PAIRS:
                F = data[b].reset_index(drop=True)
                if mode == "sig":
                    m = (F["per"] == per) & (F["reg"] == "DOWN") & (F["z_lsr_global"].abs() >= THR) & F["fwd"].notna()
                    z = F.loc[m, "z_lsr_global"]
                    rets = (-np.sign(z) * F.loc[m, "fwd"] * 1e4).values
                else:
                    m = (F["per"] == per) & (F["reg"] == "DOWN") & F["fwd"].notna()
                    rets = (-F.loc[m, "fwd"] * 1e4).values
                tot, n = _nonoverlap_sum(F.index[m].values, rets)
                tots.append(tot); ns.append(n)
            rows.append(f"  {label:18} {per:3}: total_net={np.mean(tots):+8.0f} бп (ср. {np.mean(ns):.0f} сделок/пару)")
        print("\n".join(rows))


if __name__ == "__main__":
    main()
