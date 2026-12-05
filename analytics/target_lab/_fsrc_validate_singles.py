"""
Валидация находки per-feature скрина (ветка FeatureSources): 3 «устойчивых» направленных
признака (oi_z_100, rel_strength_72, ethbtc_trend_24) получены ПОСТ-ХОК отбором из 32 фич —
проверяем, отличима ли находка от ложных срабатываний множественного тестирования.

Три проверки:
  1. ПЛАЦЕБО (skill-gate 06): циркулярный сдвиг fwd-таргета (≥168h) × N_TRIALS. Тот же фильтр
     «стабильности» (знак IS==OOS, |IC|≥0.03 на обоих). Считаем null-распределение: сколько фич
     проходит фильтр на шуме; как часто max|OOS IC| прохожих ≥ наблюдаемого 0.168.
  2. ANCHOR/тавтология (§3.2): IC «голых» прошлых ретёрнов ret_{24,72,168} (реверсал-якорь) на тех
     же периодах; corr кандидатов с якорями; ПАРТИАЛЬНЫЙ IC кандидата после вычета якорей (rank-OLS).
  3. Помесячная разбивка OOS-IC oi_z_100 (не тянет ли один месяц).

Метод IC: Spearman ≈ Pearson на рангах (ранги фич пре-компьютед по периоду; для плацебо ранги
таргета пересчитываются на сдвиге — pairwise-NaN приближение, документировано).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_validate_singles
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.cli import _mix_positioning, _mix_cross_market
from feature_lab.features.positioning import build as pos_build
from feature_lab.features.cross_market import build as xm_build

U = "/home/dev/trade/user-data-ai"
PAIR = "ETH/USDT:USDT"
H = 24
THR = 0.03
N_TRIALS = 200
CANDS = ["pos__oi_z_100", "xm__rel_strength_72", "xm__ethbtc_trend_24"]


def main() -> None:
    df = load_feather(U, "binance", PAIR, "1h", "futures", "20240101-20260630")
    cfg = {"pair": PAIR, "userdata_dir": U, "exchange": "binance"}
    _mix_positioning(df, f"{U}/data/binance/external", cfg)
    _mix_cross_market(df, f"{U}/data/binance/external/market_indices.feather", cfg)
    P = pos_build(df).add_prefix("pos__")
    X = xm_build(df).add_prefix("xm__")
    F = pd.concat([P, X], axis=1).replace([np.inf, -np.inf], np.nan)

    close = df["close"]
    fwd = np.log(close.shift(-H) / close)
    idx = df.index

    def m(a: str, b: str) -> pd.Series:
        return (idx >= pd.Timestamp(a, tz="UTC")) & (idx < pd.Timestamp(b, tz="UTC"))

    IS, OOS = m("2025-01-01", "2026-01-01"), m("2026-01-01", "2026-05-28")
    P24 = m("2024-09-20", "2025-01-01")

    # Пре-компьютед ранги фич по периодам (не зависят от таргета)
    FR = {"IS": F[IS].rank(), "OOS": F[OOS].rank()}

    def ic_all(tgt: pd.Series, key: str, mask: pd.Series) -> pd.Series:
        """Spearman IC всех фич с таргетом на периоде (Pearson на рангах, pairwise-NaN)."""
        return FR[key].corrwith(tgt[mask].rank())

    obs_is = ic_all(fwd, "IS", IS)
    obs_oos = ic_all(fwd, "OOS", OOS)
    obs_pass = (np.sign(obs_is) == np.sign(obs_oos)) & \
               (obs_is.abs() >= THR) & (obs_oos.abs() >= THR)
    obs_max = float(obs_oos[obs_pass].abs().max()) if obs_pass.any() else 0.0
    print(f"=== НАБЛЮДЕНИЕ (метод рангов, сверка): прошедших фильтр = {int(obs_pass.sum())}, "
          f"max|OOS IC| = {obs_max:.3f} ===")
    print(pd.DataFrame({"dir_IS": obs_is[obs_pass].round(3),
                        "dir_OOS": obs_oos[obs_pass].round(3)}).to_string())

    # ── 1. ПЛАЦЕБО: циркулярный сдвиг таргета ────────────────────────────────
    rng = np.random.default_rng(42)
    vals = fwd.values
    counts, maxoos = [], []
    for _ in range(N_TRIALS):
        o = int(rng.integers(168, len(vals) - 168))
        sh = pd.Series(np.roll(vals, o), index=idx)
        i1 = ic_all(sh, "IS", IS)
        i2 = ic_all(sh, "OOS", OOS)
        p = (np.sign(i1) == np.sign(i2)) & (i1.abs() >= THR) & (i2.abs() >= THR)
        counts.append(int(p.sum()))
        maxoos.append(float(i2[p].abs().max()) if p.any() else 0.0)
    counts_a, maxoos_a = np.array(counts), np.array(maxoos)
    print(f"\n=== ПЛАЦЕБО ({N_TRIALS} циркулярных сдвигов ≥168h) ===")
    print(f"  null-прохожих фильтра: mean={counts_a.mean():.2f}, "
          f"медиана={np.median(counts_a):.0f}, max={counts_a.max()}")
    print(f"  P(прохожих ≥ 3)          = {np.mean(counts_a >= 3):.3f}")
    print(f"  P(max|OOS IC| ≥ {obs_max:.3f})  = {np.mean(maxoos_a >= obs_max):.3f}")
    print(f"  P(max|OOS IC| ≥ 0.10)    = {np.mean(maxoos_a >= 0.10):.3f}")

    # ── 2. ANCHOR: голый реверсал прошлых ретёрнов ───────────────────────────
    A = pd.DataFrame({"ret_24": close.pct_change(24),
                      "ret_72": close.pct_change(72),
                      "ret_168": close.pct_change(168)}, index=idx)
    print("\n=== ANCHOR: naive IC голых past-return (реверсал-якорь), H=24 ===")
    print(f"  {'anchor':10} {'2024H2':>8} {'IS2025':>8} {'OOS2026':>8}")
    for c in A.columns:
        row = []
        for mask in (P24, IS, OOS):
            d = pd.concat([A[c], fwd], axis=1)[mask].dropna()
            row.append(d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank()))
        print(f"  {c:10} {row[0]:>+8.3f} {row[1]:>+8.3f} {row[2]:>+8.3f}")

    both = m("2025-01-01", "2026-05-28")
    CA = pd.concat([F[CANDS], A], axis=1)[both]
    print("\n  corr(кандидат, якорь) Spearman (2025+2026H1):")
    print(CA.corr(method="spearman").loc[CANDS, A.columns].round(3).to_string())

    def partial_ic(fname: str, mask: pd.Series) -> tuple[float, int]:
        """IC кандидата после вычета якорей (rank-OLS резидуализация)."""
        d = pd.concat([F[fname], A, fwd], axis=1)[mask].dropna()
        if len(d) < 100:
            return float("nan"), len(d)
        fr = d.iloc[:, 0].rank().values
        Ar = d.iloc[:, 1:4].rank().values
        tr = d.iloc[:, 4].rank().values
        Xm = np.column_stack([np.ones(len(d)), Ar])
        beta, *_ = np.linalg.lstsq(Xm, fr, rcond=None)
        resid = fr - Xm @ beta
        return float(np.corrcoef(resid, tr)[0, 1]), len(d)

    print("\n  ПАРТИАЛЬНЫЙ IC (кандидат ⊥ якоря) vs fwd24:")
    print(f"  {'feature':22} {'IS2025':>8} {'OOS2026':>8}")
    for c in CANDS:
        p1, _ = partial_ic(c, IS)
        p2, _ = partial_ic(c, OOS)
        print(f"  {c:22} {p1:>+8.3f} {p2:>+8.3f}")

    # ── 3. Помесячная разбивка OOS для oi_z_100 ──────────────────────────────
    print("\n=== oi_z_100: помесячный IC в OOS 2026 ===")
    for mo in range(1, 6):
        a = f"2026-{mo:02d}-01"
        b = "2026-05-28" if mo == 5 else f"2026-{mo+1:02d}-01"
        mm = m(a, b)
        d = pd.concat([F["pos__oi_z_100"], fwd], axis=1)[mm].dropna()
        ic = d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank())
        print(f"  2026-{mo:02d}: IC={ic:+.3f} (n={len(d)})")


if __name__ == "__main__":
    main()
