"""
Per-group диагностика stop_survival: forward MODEL-IC ПО КАЖДОЙ ГРУППЕ ПРИЗНАКОВ отдельно.
Авто-обход ВСЕХ групп feature_lab (без ручного отбора). Раскладывает сигнал на вклад групп.

Только числа, без вердиктов. Обе стороны (long/short) в одной таблице.
  IC_L25/IC_L26 — лонг, forward-IC на test 2025 / 2026-H1;  IC_S25/IC_S26 — шорт.
  ALL — все успешно построенные группы вместе; floor — p95 shuffle (репер шума) по направлению.
  skip — группа требует внешних данных (orderflow/cross-market/calendar) или пуста на этой паре.

Группы обнаруживаются авто-обходом feature_lab/features/*.py. Каждая строится независимо
(build_all_groups(df,[g])); ошибка/пустая группа не роняет пару — печатается 'skip'.
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._stop_survival_bygroup
"""
from __future__ import annotations

import pkgutil
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import feature_lab.features as FLF
from feature_lab.core.pipeline import build_all_groups
from target_lab.core.data import load_feather
from target_lab.screen_v2 import P1_TRAIN, P1_TEST, P2_TRAIN, P2_TEST, _fit_ic, _slice
from target_lab.targets import stop_survival as mod

USERDATA = "/home/dev/trade/user-data-ai"
TR = "20240101-20260701"
PAIRS = ["ETH/USDT:USDT", "AAVE/USDT:USDT", "XMR/USDT:USDT",
         "XRP/USDT:USDT", "SUI/USDT:USDT", "BCH/USDT:USDT"]
CPARAMS = {"offset_k": 0.1, "horizon": 48}  # адаптивный до 2R/таймаута, cap 48
ALL_GROUPS = sorted(m.name for m in pkgutil.iter_modules(FLF.__path__)
                    if not m.name.startswith("_"))


def main() -> None:
    print(f"\n### STOP-SURVIVAL · PER-GROUP forward MODEL-IC · ВСЕ {len(ALL_GROUPS)} групп · 6 пар · {TR}")
    print(f"### окно до 2R/таймаута(cap48) off0.1 | IC_L=лонг IC_S=шорт | 25=test2025 26=test26H1 "
          f"| floor=shuffle p95")
    hdr = f"{'пара':<6}{'группа':<17}{'nф':>4}{'IC_L25':>8}{'IC_L26':>8}{'IC_S25':>8}{'IC_S26':>8}"
    print(hdr)
    print("-" * len(hdr))
    h = int(CPARAMS["horizon"])

    for pair in PAIRS:
        plabel = pair.split("/")[0]
        try:
            df = load_feather(USERDATA, "binance", pair, "1h", "futures", TR)
        except Exception as ex:
            print(f"{plabel:<6} LOAD ERR {type(ex).__name__}: {str(ex)[:60]}")
            print("-" * len(hdr)); continue
        idx = df.index
        p1_tr, p1_te = _slice(idx, *P1_TRAIN), _slice(idx, *P1_TEST)
        p2_tr, p2_te = _slice(idx, *P2_TRAIN), _slice(idx, *P2_TEST)
        yL = mod.compute(df, direction="long", mode="margin", **CPARAMS)
        yS = mod.compute(df, direction="short", mode="margin", **CPARAMS)

        built: dict = {}
        for g in ALL_GROUPS:
            try:
                raw, _ = build_all_groups(df, [g])
                X = raw.replace([np.inf, -np.inf], np.nan)
                if X.shape[1] == 0:
                    print(f"{plabel:<6}{g:<17}{'—':>4}  skip (пусто)"); continue
                built[g] = X
                icL25 = _fit_ic(X, yL, p1_tr, p1_te, h)
                icL26 = _fit_ic(X, yL, p2_tr, p2_te, h)
                icS25 = _fit_ic(X, yS, p1_tr, p1_te, h)
                icS26 = _fit_ic(X, yS, p2_tr, p2_te, h)
                print(f"{plabel:<6}{g:<17}{X.shape[1]:>4}{icL25:>8.3f}{icL26:>8.3f}"
                      f"{icS25:>8.3f}{icS26:>8.3f}")
            except Exception as ex:
                print(f"{plabel:<6}{g:<17}{'—':>4}  skip ({type(ex).__name__})")

        if built:
            Xall = pd.concat(built.values(), axis=1)
            aL25 = _fit_ic(Xall, yL, p1_tr, p1_te, h); aL26 = _fit_ic(Xall, yL, p2_tr, p2_te, h)
            aS25 = _fit_ic(Xall, yS, p1_tr, p1_te, h); aS26 = _fit_ic(Xall, yS, p2_tr, p2_te, h)
            flL = float(np.percentile([_fit_ic(Xall, yL, p2_tr, p2_te, h, shuffle_seed=s)
                                       for s in (11, 22, 33)], 95))
            flS = float(np.percentile([_fit_ic(Xall, yS, p2_tr, p2_te, h, shuffle_seed=s)
                                       for s in (11, 22, 33)], 95))
            print(f"{plabel:<6}{'ALL(' + str(len(built)) + ')':<17}{Xall.shape[1]:>4}"
                  f"{aL25:>8.3f}{aL26:>8.3f}{aS25:>8.3f}{aS26:>8.3f}")
            print(f"{plabel:<6}{'floor(shuffle)':<17}{'':>4}{'':>8}{flL:>8.3f}{'':>8}{flS:>8.3f}")
        print("-" * len(hdr))


if __name__ == "__main__":
    main()
