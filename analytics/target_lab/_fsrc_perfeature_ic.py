"""
Диагностика per-feature IC (ветка FeatureSources): есть ли ОТДЕЛЬНЫЕ признаки внутри групп
positioning/cross_market с устойчивым эджем — направленным ИЛИ волатильным.

⚠️ Это ДИАГНОСТИКА-СКРИН (не гейт §3.6): naive Spearman(признак, fwd) на IS 2025 и OOS 2026.
«Устойчивый»: знак IC совпал IS↔OOS И |IC|≥порога на ОБОИХ. Направление сравнивается с волой
(та же метрика на |fwd|) — чтобы видеть, что признак несёт: знак или амплитуду.

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._fsrc_perfeature_ic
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
DIR_THR = 0.03   # порог |IC| для «эджа» направления (выше шума ~0.01–0.02)
VOL_THR = 0.10   # порог для волатильности (там сигнал заведомо сильный)

IS = ("2025-01-01", "2026-01-01")
OOS = ("2026-01-01", "2026-05-28")


def _ic(feat: pd.Series, tgt: pd.Series, m: pd.Series) -> float:
    s = feat[m].replace([np.inf, -np.inf], np.nan)
    t = tgt[m]
    ok = s.notna() & t.notna()
    if ok.sum() < 100:
        return float("nan")
    return float(s[ok].corr(t[ok], method="spearman"))


def main() -> None:
    df = load_feather(U, "binance", PAIR, "1h", "futures", "20240101-20260630")
    cfg = {"pair": PAIR, "userdata_dir": U, "exchange": "binance"}
    _mix_positioning(df, f"{U}/data/binance/external", cfg)
    _mix_cross_market(df, f"{U}/data/binance/external/market_indices.feather", cfg)
    P = pos_build(df)
    X = xm_build(df)
    P.columns = [f"positioning__{c}" for c in P.columns]
    X.columns = [f"cross_market__{c}" for c in X.columns]
    F = pd.concat([P, X], axis=1)

    close = df["close"]
    fwd = np.log(close.shift(-H) / close)
    dir_t = fwd                    # знаковый forward-return (направление)
    vol_t = fwd.abs()              # амплитуда (волатильность)
    idx = df.index
    is_m = (idx >= pd.Timestamp(IS[0], tz="UTC")) & (idx < pd.Timestamp(IS[1], tz="UTC"))
    oos_m = (idx >= pd.Timestamp(OOS[0], tz="UTC")) & (idx < pd.Timestamp(OOS[1], tz="UTC"))

    rows = []
    for c in F.columns:
        f = F[c]
        d_is, d_oos = _ic(f, dir_t, is_m), _ic(f, dir_t, oos_m)
        v_is, v_oos = _ic(f, vol_t, is_m), _ic(f, vol_t, oos_m)
        dir_stable = (np.sign(d_is) == np.sign(d_oos)) and \
                     (abs(d_is) >= DIR_THR) and (abs(d_oos) >= DIR_THR)
        vol_stable = (np.sign(v_is) == np.sign(v_oos)) and \
                     (abs(v_is) >= VOL_THR) and (abs(v_oos) >= VOL_THR)
        rows.append((c, d_is, d_oos, dir_stable, v_is, v_oos, vol_stable))
    R = pd.DataFrame(rows, columns=["feature", "dir_IS", "dir_OOS", "dir_stable",
                                    "vol_IS", "vol_OOS", "vol_stable"])

    print(f"\n{'='*90}\nПер-фичевый IC (Spearman, H={H}) — ДИАГНОСТИКА, не гейт. "
          f"порог dir≥{DIR_THR}, vol≥{VOL_THR}\n{'='*90}")
    print("\n### НАПРАВЛЕНИЕ — устойчивые (знак IS==OOS и |IC|≥порога на обоих):")
    ds = R[R["dir_stable"]].reindex(R[R["dir_stable"]]["dir_OOS"].abs().sort_values(ascending=False).index)
    print(ds[["feature", "dir_IS", "dir_OOS"]].to_string(index=False) if len(ds) else "  — НЕТ ни одного —")
    print("\n### ТОП-8 по |dir_OOS| (даже если неустойчивы) — контекст:")
    top = R.reindex(R["dir_OOS"].abs().sort_values(ascending=False).index).head(8)
    print(top[["feature", "dir_IS", "dir_OOS", "dir_stable"]].to_string(index=False))
    print("\n### ВОЛАТИЛЬНОСТЬ — устойчивые (для контраста, топ-12 по |vol_OOS|):")
    vs = R[R["vol_stable"]].reindex(R[R["vol_stable"]]["vol_OOS"].abs().sort_values(ascending=False).index).head(12)
    print(vs[["feature", "vol_IS", "vol_OOS"]].to_string(index=False) if len(vs) else "  — НЕТ —")
    print(f"\nИтог: устойчивых НАПРАВЛЕННЫХ фич = {int(R['dir_stable'].sum())} / {len(R)}; "
          f"устойчивых ВОЛАТИЛЬНЫХ = {int(R['vol_stable'].sum())} / {len(R)}")


if __name__ == "__main__":
    main()
