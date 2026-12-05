"""
Претест крит. B (§2) ветки FeatureSources: condition-DA «сетап × условие» из группы positioning.

Крит. A (модельный, направление) НЕ выполнен (traj_slope IC≈0 на обоих периодах). Крит. B проверяет
форму «условный эдж» (§1 форма 1): подсказывает ли positioning, КОГДА известный направленный сетап точнее.

Пре-регистрированные претесты (§4):
  B1: PPR-long × crowded_short (шорт-сквиз) — сетап=PPR-long, условие=crowded_short;
  B2: фейд экстремума × lsr_spread<q25 (толпа лонгует, топы нет) — сетап=реверс на 24h-экстремуме;
  B3: basis-нормализация — самодостаточен, dir=−sign(basis_z) при |basis_z|>2;
  B4: funding-репликация — самодостаточен, fund_cum<0 → long (санити источника: воспроизводит известный эдж).

SUCCESS(B): condition-DA ≥ 0.55 на 3/3 периодах (2024/2025/2026H1) при ≥100 событий/период.
<100 событий → UNDERPOWERED (НЕ FAILURE, §7). DA = доля совпадений знака входа с знаком fwd_ret(H).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_positioning_da
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from target_lab.core.data import load_feather
from feature_lab.cli import _mix_positioning
from feature_lab.features.positioning import build as pos_build
from signals.ppr_long import compute as ppr_long

USERDATA = "/home/dev/trade/user-data-ai"
PAIR = "ETH/USDT:USDT"
EXTERNAL = f"{USERDATA}/data/binance/external"
PERIODS = [("2024", "2024-01-01", "2025-01-01"),
           ("2025", "2025-01-01", "2026-01-01"),
           ("2026H1", "2026-01-01", "2026-07-01")]
H = 24  # горизонт исхода (медленный positioning-сигнал; целевой трейд-горизонт)


def _da(direction: pd.Series, fwd: pd.Series, mask: pd.Series) -> tuple[float, int]:
    """DA = доля совпадений знака direction со знаком fwd на активных (dir≠0) mask-барах."""
    m = mask & direction.ne(0) & fwd.notna()
    n = int(m.sum())
    if n == 0:
        return float("nan"), 0
    hit = (direction[m] * fwd[m] > 0)
    return float(hit.mean()), n


def main() -> None:
    df = load_feather(USERDATA, "binance", PAIR, "1h", "futures", "20240101-20260630")
    cfg = {"pair": PAIR, "userdata_dir": USERDATA, "exchange": "binance"}
    _mix_positioning(df, EXTERNAL, cfg)
    F = pos_build(df)  # обёрнутые фичи positioning (shift(1)+ffill внутри build)
    close = df["close"]
    fwd = np.sign(close.shift(-H) - close)

    # ── сетапы и направления ──────────────────────────────────────────────────
    # B1: PPR-long (dir=+1 на паттерн-барах) × crowded_short
    ppr = ppr_long(df).reindex(df.index).fillna(False).astype(bool)
    b1_dir = pd.Series(np.where(ppr, 1, 0), index=df.index)
    b1_cond = F["crowded_short"] == 1
    # B2: фейд 24h-экстремума (dir=−1 на хае, +1 на лое) × lsr_spread<q25
    at_high = df["high"] >= df["high"].rolling(24, min_periods=12).max()
    at_low = df["low"] <= df["low"].rolling(24, min_periods=12).min()
    b2_dir = pd.Series(0, index=df.index)
    b2_dir[at_high] = -1
    b2_dir[at_low] = 1
    q25 = F["lsr_spread"].rolling(720, min_periods=100).quantile(0.25)
    b2_cond = F["lsr_spread"] < q25
    # B3: basis-нормализация (самодостаточен): dir=−sign(basis_z) при |z|>2
    bz = F["basis_z_168"]
    b3_dir = -np.sign(bz)
    b3_cond = bz.abs() > 2
    # B4: funding-репликация (самодостаточен): fund_cum<0 → long (dir=+1 везде)
    b4_dir = pd.Series(1, index=df.index)
    b4_cond = F["fund_cum_72"] < 0

    tests = [
        ("B1 PPR-long × crowded_short", b1_dir, b1_cond, "сетап=PPR-long"),
        ("B2 fade-extremum × lsr_spread<q25", b2_dir, b2_cond, "сетап=фейд 24h-экстр"),
        ("B3 basis-норм (−sign z, |z|>2)", b3_dir, b3_cond, "самодостаточен"),
        ("B4 funding-репл (fund_cum<0 → long)", b4_dir, b4_cond, "самодостаточен / санити"),
    ]

    print(f"\n{'='*72}\nПретесты крит. B — condition-DA (H={H}, порог DA≥0.55 на 3/3, ≥100 соб.)\n{'='*72}")
    for name, dirn, cond, note in tests:
        base_da, base_n = _da(dirn, fwd, dirn.ne(0))
        print(f"\n=== {name}  [{note}] ===")
        print(f"  безусловно (сетап, весь диапазон): DA={base_da:.3f} n={base_n}")
        rows = []
        for pn, a, b in PERIODS:
            pm = (df.index >= pd.Timestamp(a, tz="UTC")) & (df.index < pd.Timestamp(b, tz="UTC"))
            da, n = _da(dirn, fwd, cond & pm)
            base_p, _ = _da(dirn, fwd, dirn.ne(0) & pm)
            flag = "✅" if (da >= 0.55 and n >= 100) else ("⚠underpow" if n < 100 else "✗<0.55")
            print(f"  {pn:7} условная DA={da:.3f} (n={n:4d})  vs безусл {base_p:.3f}   {flag}")
            rows.append((da, n))
        ok = all((da >= 0.55 and n >= 100) for da, n in rows)
        under = any(n < 100 for da, n in rows)
        verdict = ("SUCCESS(B)" if ok else
                   "UNDERPOWERED (событий <100)" if under else
                   "не проходит (DA<0.55 на ≥1 периоде)")
        print(f"  → ВЕРДИКТ: {verdict}")


if __name__ == "__main__":
    main()
