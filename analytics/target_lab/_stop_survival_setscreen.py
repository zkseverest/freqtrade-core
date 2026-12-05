"""
Гейт V4: screen_v2 model-IC КУРИРОВАННЫХ наборов (пара×направление) против вола-якоря.

Для каждой (пара, направление):
  • курированный набор = фичи с min(|IC25|,|IC26|) > shuffle-p95 (как в FeatureInfluence.md)
  • модель-IC (XGBoost) набора: forward IC на test2025 (P1) и test26H1 (P2)
  • shuffle-пол набора + тривиальный якорь (stop_risk_atr + vol_pct_200 + past_ret_H + c1_pos + atr_pct)
  • вердикт screen_v2: CANDIDATE = перенос + model > trivial+0.05; ANCHOR = model≈якорь; и т.д.
  • строка FULL — модель-IC на всех 539 фичах (контекст: помогает ли курирование).

⚠️ ЛЕНИВЫЙ ВЕРХНИЙ ГЕЙТ: набор отобран по IC на 2025+2026 → model-IC здесь оптимистично смещён
   (утечка отбора). Если набор НЕ бьёт якорь даже так — ячейку в архив. Если бьёт — честный тест
   = walk-forward с переотбором внутри фолда (шаг денег). Гейт лишь отсекает заведомо пустое.

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._stop_survival_setscreen
"""
from __future__ import annotations

import pkgutil
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import feature_lab.features as FLF
from feature_lab.core.pipeline import build_all_groups
from target_lab.core.data import load_feather
from target_lab.screen_v2 import (
    GROUPS, P1_TRAIN, P1_TEST, P2_TRAIN, P2_TEST,
    _fit_ic, _anchors, _slice, _trivial_ic, _verdict,
)
from target_lab.targets import stop_survival as mod

USERDATA = "/home/dev/trade/user-data-ai"
TR = "20240101-20260701"
PAIRS = ["ETH/USDT:USDT", "AAVE/USDT:USDT", "XMR/USDT:USDT",
         "XRP/USDT:USDT", "SUI/USDT:USDT", "BCH/USDT:USDT"]
CPARAMS = {"offset_k": 0.1, "horizon": 48}
DIRECTIONS = ["long", "short"]
H = 48
ALL_GROUPS = sorted(m.name for m in pkgutil.iter_modules(FLF.__path__)
                    if not m.name.startswith("_"))


def _ic(col, y, mask) -> float:
    d = pd.concat([col.where(mask), y.where(mask)], axis=1).dropna()
    if len(d) < 100:
        return float("nan")
    r = spearmanr(d.iloc[:, 0], d.iloc[:, 1]).correlation
    return float(r) if r == r else float("nan")


def _curated(X, y, p1_te, p2_te) -> list[str]:
    """Набор >p95 по min(|IC25|,|IC26|) (та же логика, что в FeatureInfluence.md)."""
    rows = []
    for c in X.columns:
        a, b = _ic(X[c], y, p1_te), _ic(X[c], y, p2_te)
        if a == a and b == b:
            rows.append((c, min(abs(a), abs(b))))
    ysh = y.copy(); v = ysh.dropna().values.copy()
    np.random.default_rng(7).shuffle(v); ysh.loc[ysh.notna()] = v
    sh = [abs(_ic(X[c], ysh, p2_te)) for c in X.columns]
    sh = [s for s in sh if s == s]
    f95 = float(np.percentile(sh, 95)) if sh else 1.0
    return [c for c, r in rows if r > f95]


def main() -> None:
    print(f"\n### STOP-SURVIVAL · ГЕЙТ V4 · model-IC курированных наборов vs якорь · {TR}")
    print("### ⚠️ лениво-оптимистично (отбор на 2025+26); FULL=все 539 фич | CANDIDATE=перенос+model>triv+0.05")
    hdr = (f"{'пара':<6}{'напр':<6}{'набор':<7}{'nф':>4}{'IC25':>8}{'IC26':>8}"
           f"{'floor':>7}{'triv25':>8}{'triv26':>8}{'якорь':>12}  вердикт")
    print(hdr); print("-" * len(hdr))

    for pair in PAIRS:
        plabel = pair.split("/")[0]
        df = load_feather(USERDATA, "binance", pair, "1h", "futures", TR)
        idx = df.index
        p1_tr, p1_te = _slice(idx, *P1_TRAIN), _slice(idx, *P1_TEST)
        p2_tr, p2_te = _slice(idx, *P2_TRAIN), _slice(idx, *P2_TEST)
        raw, _ = build_all_groups(df, list(dict.fromkeys(ALL_GROUPS)))
        Xfull = raw.replace([np.inf, -np.inf], np.nan)

        for d in DIRECTIONS:
            y = mod.compute(df, direction=d, mode="margin", **CPARAMS)
            anchors = _anchors(df, mod, H)
            try:
                anchors["ref"] = mod.reference_feature(df, direction=d, offset_k=0.1)
            except Exception:
                pass
            triv1, a1 = _trivial_ic(anchors, y, p1_te)
            triv2, a2 = _trivial_ic(anchors, y, p2_te)
            anchor = a1 if triv1 >= triv2 else a2

            cols = _curated(Xfull, y, p1_te, p2_te)
            Xs = Xfull[cols] if cols else Xfull.iloc[:, :1]
            ic1 = _fit_ic(Xs, y, p1_tr, p1_te, H)
            ic2 = _fit_ic(Xs, y, p2_tr, p2_te, H)
            floor = float(np.percentile(
                [_fit_ic(Xs, y, p2_tr, p2_te, H, shuffle_seed=s) for s in (11, 22, 33)], 95))
            verd = _verdict(ic1, ic2, floor, triv1, triv2)
            print(f"{plabel:<6}{d:<6}{'cur':<7}{len(cols):>4}{ic1:>8.3f}{ic2:>8.3f}"
                  f"{floor:>7.3f}{triv1:>8.3f}{triv2:>8.3f}{anchor:>12}  {verd}")

            fic1 = _fit_ic(Xfull, y, p1_tr, p1_te, H)
            fic2 = _fit_ic(Xfull, y, p2_tr, p2_te, H)
            print(f"{plabel:<6}{d:<6}{'FULL':<7}{Xfull.shape[1]:>4}{fic1:>8.3f}{fic2:>8.3f}"
                  f"{'':>7}{triv1:>8.3f}{triv2:>8.3f}{anchor:>12}")
        print("-" * len(hdr))
    print("SCREEN_COMPLETE")


if __name__ == "__main__":
    main()
