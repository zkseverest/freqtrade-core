"""
Драйвер скрина V2 на 6 парах (per-pair, БЕЗ «средней температуры») для сравнения таргетов:
  • stop_survival  LONG   (адаптивный горизонт до 2R/таймаута, cap 48)
  • stop_survival  SHORT  (зеркально)
  • trend_scanning (T28)   companion, horizon-free, НАПРАВЛЕНИЕ — перекрёстная проверка

Причина драйвера: `screen_v2` захардкожен на PAIR=ETH. Переиспользуем его честные примитивы
(_fit_ic — forward MODEL-IC без median фолдов; _anchors — тавтология-батарея; _verdict).
Единая таблица (пара × таргет) — «общий результат для сравнения» лонга/шорта/направления.

Схема (идентична screen_v2):
  P1: train2024→test2025 (IC25);  P2: train2024+25→test2026-H1 (IC26)
  floor = p95 shuffle (seed 11/22/33);  trivial = max|IC| батареи якорей (вкл. модульный ref, vol, c1, past_ret)
  CANDIDATE = перенос на ОБА периода И model > trivial + 0.05 на обоих.

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._stop_survival_screen
"""
from __future__ import annotations

import importlib
import warnings

warnings.filterwarnings("ignore")
import numpy as np

from feature_lab.core.pipeline import build_all_groups
from target_lab.core.data import load_feather
from target_lab.screen_v2 import (
    GROUPS, P1_TRAIN, P1_TEST, P2_TRAIN, P2_TEST, TRIVIAL_MARGIN,
    _fit_ic, _anchors, _slice, _trivial_ic, _verdict,
)

USERDATA = "/home/dev/trade/user-data-ai"
TR = "20240101-20260701"
PAIRS = ["ETH/USDT:USDT", "AAVE/USDT:USDT", "XMR/USDT:USDT",
         "XRP/USDT:USDT", "SUI/USDT:USDT", "BCH/USDT:USDT"]

# Спеки таргетов: (метка, модуль, params compute, params reference, показывать base-rate).
# 1-й проход. Расширение (свип cap/offset, маска ppr_long) — при признаках жизни.
SPECS = [
    ("survL_off0.1_h48", "stop_survival",
     {"direction": "long",  "mode": "margin", "offset_k": 0.1, "horizon": 48},
     {"direction": "long",  "offset_k": 0.1}, True),
    ("survS_off0.1_h48", "stop_survival",
     {"direction": "short", "mode": "margin", "offset_k": 0.1, "horizon": 48},
     {"direction": "short", "offset_k": 0.1}, True),
    ("trendscan_8_48",   "trend_scanning",
     {"horizon": 48, "hmin": 8, "step": 8}, {}, False),
]


def screen_pair(pair: str, df, X, idx, spec: tuple) -> str:
    label, mod_name, cparams, rparams, show_base = spec
    mod = importlib.import_module(f"target_lab.targets.{mod_name}")
    horizon = int(cparams.get("horizon", 48))

    y = mod.compute(df, **cparams)
    n = int(y.notna().sum())
    base = float((y > 0).sum() / n) if (show_base and n) else float("nan")

    anchors = _anchors(df, mod, horizon)
    # модульный ref пересобираем под ТОЧНЫЕ параметры спека (напр. direction=short)
    if hasattr(mod, "reference_feature") and rparams:
        try:
            anchors["ref"] = mod.reference_feature(df, **rparams)
        except Exception:
            pass

    p1_tr, p1_te = _slice(idx, *P1_TRAIN), _slice(idx, *P1_TEST)
    p2_tr, p2_te = _slice(idx, *P2_TRAIN), _slice(idx, *P2_TEST)
    ic1 = _fit_ic(X, y, p1_tr, p1_te, horizon)
    ic2 = _fit_ic(X, y, p2_tr, p2_te, horizon)
    floor = float(np.percentile(
        [_fit_ic(X, y, p2_tr, p2_te, horizon, shuffle_seed=s) for s in (11, 22, 33)], 95))
    triv1, a1 = _trivial_ic(anchors, y, p1_te)
    triv2, a2 = _trivial_ic(anchors, y, p2_te)
    verd = _verdict(ic1, ic2, floor, triv1, triv2)
    anchor = a1 if triv1 >= triv2 else a2

    base_s = f"{base:>6.2f}" if base == base else "     -"
    return (f"{pair.split('/')[0]:<6}{label:<18}{n:>7}{base_s}{ic1:>8.3f}{ic2:>8.3f}"
            f"{floor:>7.3f}{triv1:>8.3f}{triv2:>8.3f}{anchor:>12}  {verd}")


def main() -> None:
    print(f"\n### STOP-SURVIVAL vs TREND-SCANNING · V2 скрин · 6 пар · {TR}")
    print(f"### окно survival = до 2R/таймаута(cap) | P1 train24→test25 | P2 train24+25→test26H1 "
          f"| floor=shuffle p95 | CANDIDATE = перенос+model>triv+{TRIVIAL_MARGIN}")
    hdr = (f"{'пара':<6}{'таргет':<18}{'n':>7}{'base':>6}{'IC25':>8}{'IC26':>8}"
           f"{'floor':>7}{'triv25':>8}{'triv26':>8}{'якорь':>12}  вердикт")
    print(hdr)
    print("-" * len(hdr))
    for pair in PAIRS:
        try:
            df = load_feather(USERDATA, "binance", pair, "1h", "futures", TR)
            raw, _ = build_all_groups(df, list(GROUPS))
            X = raw.replace([np.inf, -np.inf], np.nan)
            idx = df.index
            for spec in SPECS:
                print(screen_pair(pair, df, X, idx, spec))
        except Exception as ex:
            print(f"{pair.split('/')[0]:<6} ERR {type(ex).__name__}: {str(ex)[:70]}")
        print("-" * len(hdr))
    print("Гейт: CANDIDATE на ОБОИХ периодах у большинства пар (по направлению) → свип cap {24,96}"
          " + маска ppr_long → V3. Сплошь ANCHOR/NOISE → survival=вола/размер стопа, ARCHIVE.")


if __name__ == "__main__":
    main()
