"""
⛔ DEPRECATED КАК ГЕЙТ (2026-07-03) → использовать `target_lab.screen_v2`.

Аудит против PROD-фактов ETH_Solo: naive-IC систематически нерепрезентативен —
ложноположителен на артефактах (signed_abs_return 0.725, ema_slope 0.638, funding 0.59),
ложноотрицателен на мультивариативных метках (forward_sharpe −0.04→PROD 0.109,
excursion −0.07→0.118 IS≈OOS). Работает ТОЛЬКО при доминировании одного якоря
(vol/геометрия). screen_v2 = честный forward MODEL-IC (без median фолдов) + shuffle-пол
+ тавтология-батарея (reference здесь — одна из колонок) + OOS-перенос + вердикт.
Валидация screen_v2 против PROD-правды: ppr→ANCHOR, fwd_sharpe→NOISE,
triple_barrier→NO-TRANSFER, atr_ratio→CANDIDATE — 4/4 совпали.
Файл сохранён для истории Фазы 1а и как источник DEF (импорт в screen_v2/_eth_model_ic).

ETH-solo широкий naive-IC скрин ВСЕХ таргетов на ОДНОЙ паре (ETH/USDT:USDT).
Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._eth_solo_screen [tf] [timerange]

naive IC = Spearman(reference_feature[past-only] → compute[future]) — ГЕНЕРАТОР ГИПОТЕЗ,
НЕ вердикт (агент 05: naive врёт для trend/regime — фин. отбор по MODEL IC).
Делит таргеты на SIGNED (направленные → primary) и UNSIGNED (волатильность/режим → T2-гейт).
Перебирает по horizon для ключевых направленных. Интроспектит сигнатуру compute().
"""
from __future__ import annotations
import inspect, importlib, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from target_lab.core.data import load_feather
from target_lab.core.tests import information_coefficient

USERDATA = "/home/dev/trade/user-data-ai"
PAIR = "ETH/USDT:USDT"

# дефолты параметров по ИМЕНИ (эвристика для интроспекции сигнатур)
DEF = {
    "horizon": 24, "atr_period": 14, "ema_period": 50, "rv_period": 20,
    "lookback": 20, "bb_period": 20, "bb_std": 2.0, "sma_period": 20,
    "atr_periods": 14, "mode": "slope", "normalize": True,
    "TP_K": 2.0, "SL_K": 1.0, "tp_atr": 2.0, "sl_atr": 1.0, "rr": 2.0,
    "threshold": 0.0, "smooth": 5, "n_smooth": 5, "k": 2.0, "window": 20,
    "fast": 50, "slow": 200, "ef": 50, "es": 200, "adx_period": 14,
    "vol_period": 20, "ref_period": 50, "clip": 3.0, "benchmark": "BTC/USDT:USDT",
    "order": 12,
}

# направленные (знак = направление сделки) → кандидаты в primary
SIGNED = {
    "price_trajectory", "multi_trajectory", "signed_abs_return", "log_return",
    "ema_distance", "ema_distance_atr", "ema_slope_angle", "ema_combined_atr_slope",
    "forward_sharpe", "forward_sortino", "forward_efficiency", "bb_zscore",
    "cross_pair_alpha", "atr_hit_21", "triple_barrier", "ppr_native_adx",
    "ppr_native_structural", "dual_barrier", "dual_barrier_atr_norm",
    "trailing_stop_2rr", "excursion_atr", "extrema_smoothed", "time_to_tp",
}


def build_params(fn, horizon: int) -> dict:
    """Собрать params из сигнатуры: known-by-name из DEF, иначе оставить дефолт функции."""
    params = {}
    for name, p in inspect.signature(fn).parameters.items():
        if name in ("df", "kwargs", "args") or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if name == "horizon":
            params[name] = horizon
        elif name in DEF:
            params[name] = DEF[name]
        elif p.default is inspect._empty:
            params[name] = DEF.get(name, None)  # обязательный, но неизвестный → None (может упасть)
    return params


def naive_ic(mod, df: pd.DataFrame, horizon: int) -> tuple[float, int]:
    cp = build_params(mod.compute, horizon)
    tgt = mod.compute(df, **cp)
    rp = {k: v for k, v in cp.items() if k in inspect.signature(mod.reference_feature).parameters}
    ref = mod.reference_feature(df, **rp)
    pair = pd.concat([ref, tgt], axis=1).dropna()
    ic = information_coefficient(ref, tgt)
    return ic, len(pair)


def main() -> None:
    tf = sys.argv[1] if len(sys.argv) > 1 else "1h"
    timerange = sys.argv[2] if len(sys.argv) > 2 else "20250101-20260101"
    df = load_feather(USERDATA, "binance", PAIR, tf, "futures", timerange)
    mods = sorted(p.stem for p in (Path(__file__).parent / "targets").glob("*.py")
                  if not p.stem.startswith("_") and p.stem != "__init__")

    print(f"\n### ETH {tf}  {timerange}  rows={len(df)}  (naive IC reference→target, H=24)")
    print(f"{'target':<24}{'class':>9}{'naive_IC':>10}{'|IC|':>8}{'n':>8}  note")
    rows = []
    for m in mods:
        cls = "SIGNED" if m in SIGNED else "unsigned"
        try:
            mod = importlib.import_module(f"target_lab.targets.{m}")
            ic, n = naive_ic(mod, df, 24)
            rows.append((m, cls, ic, n))
            print(f"{m:<24}{cls:>9}{ic:>10.4f}{abs(ic):>8.3f}{n:>8}")
        except Exception as ex:
            print(f"{m:<24}{cls:>9}{'—':>10}{'':>8}{'':>8}  SKIP: {type(ex).__name__}: {str(ex)[:45]}")

    # ранжирование по |IC| внутри классов
    for cls in ("SIGNED", "unsigned"):
        sub = sorted([r for r in rows if r[1] == cls], key=lambda r: -abs(r[2]))
        print(f"\n--- TOP по |naive_IC|  [{cls}] ---")
        for m, _, ic, n in sub[:10]:
            print(f"  {m:<24}{ic:>9.4f}  (n={n})")

    # horizon-свип для ключевых направленных
    print("\n### horizon-свип ключевых SIGNED (price_trajectory mode=slope, signed_abs_return, log_return, ema_distance)")
    print(f"{'target/H':<28}" + "".join(f"{h:>9}" for h in (8, 12, 16, 24, 36, 48)))
    import target_lab.targets.price_trajectory as ptr
    for label, fn_ic in [
        ("traj_slope", lambda h: information_coefficient(ptr.reference_feature(df, mode="slope"), ptr.compute(df, mode="slope", horizon=h))),
    ]:
        vals = []
        for h in (8, 12, 16, 24, 36, 48):
            try:
                vals.append(f"{fn_ic(h):>9.4f}")
            except Exception:
                vals.append(f"{'—':>9}")
        print(f"{label:<28}" + "".join(vals))
    for m in ("signed_abs_return", "log_return", "ema_distance"):
        mod = importlib.import_module(f"target_lab.targets.{m}")
        vals = []
        for h in (8, 12, 16, 24, 36, 48):
            try:
                ic, _ = naive_ic(mod, df, h)
                vals.append(f"{ic:>9.4f}")
            except Exception:
                vals.append(f"{'—':>9}")
        print(f"{m:<28}" + "".join(vals))


if __name__ == "__main__":
    main()
