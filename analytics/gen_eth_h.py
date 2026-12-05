"""
Генератор конфигов ПАКЕТА H (effective-N: широкий пул × длинное окно × 15m × subspace).
План — ETH_Solo_Research.md §7. Уровень воронки V2 (только IC, деньги НЕ мерим).

Запуск: cd /home/dev/trade && python3 analytics/gen_eth_h.py <exp> [targets...]
  exp ∈ {e1, e1c, e2, e3, all}; targets по умолчанию — свои для каждого эксперимента.
Выход: user-data-ai/configs/eth_h/eth_H_<exp>_<tgt>_<is|oos>.json (+ e2 shuffle-пол).

Базовый репер (сравнимость с §6.1 — ЖЁСТКО): eth_ablation/eth_A_atr_ra_*.
Меняем ТОЛЬКО исследуемые факторы (окно/пул/регуляризация/ТФ/ансамбль).
"""
import copy
import json
import sys
from pathlib import Path

BASE = json.load(open("user-data-ai/configs/eth_ablation/eth_A_atr_ra_solo_volatility.json"))
OUTDIR = Path("user-data-ai/configs/eth_h")
OUTDIR.mkdir(parents=True, exist_ok=True)

IS_TR = "20250101-20260101"
OOS_TR = "20260101-20260623"

# ── Таргеты Пакета H (2 живых + 2 direction-lottery). Горизонты — в ЧАСАХ одинаковы
#    между 1h и 15m (12h base для ar/fs/rp; traj — многоточечный). ─────────────────
TARGETS = {
    # tag: (primary_target, h_1h, h_15m, atr_1h, atr_15m, traj_1h, traj_15m, is_sharpe)
    "ar": ("atr_ratio",          12, 48, 14, 56, None,         None,         False),  # живой, база §6.1 полная
    "rp": ("regime_persistence", 24, 96, 14, 56, None,         None,         False),  # живой-режим, база=screen_v2 0.46/0.44 (ANCHOR)
    "ts": ("traj_slope",         48, 96, 14, 56, [24, 36, 48], [32, 48, 96], False),  # direction-lottery, база §6.1
    "fs": ("fwd_sharpe",         12, 48, 14, 56, None,         None,         True),   # direction-lottery (v19-нативный), база §6.1 IS
}

# Пулы фич
E1_POOL = ["volatility", "time", "impulse", "momentum", "microstructure",
           "swing_position", "smart_money", "volume"]                       # целевой коридор 75–100ф
E2_POOL = ["volatility", "time", "impulse", "momentum", "microstructure",
           "swing_position", "smart_money", "volume", "returns", "trend",
           "levels", "macd_extended", "sequence_patterns", "speed",
           "divergence", "regime", "prediction_proxy"]                       # ~250–350ф, БЕЗ внешних данных


def _base_mtp():
    """Копия model_training_parameters базы (v19)."""
    return dict(BASE["freqai"]["model_training_parameters"])


def make(exp, tag, label, timerange, tf="1h"):
    prim, h1, h15, a1, a15, tj1, tj15, sharpe = TARGETS[tag]
    hz = h1 if tf == "1h" else h15
    atrp = a1 if tf == "1h" else a15
    traj = tj1 if tf == "1h" else tj15

    c = copy.deepcopy(BASE)
    c["timerange"] = timerange
    c["timeframe"] = tf
    c["exchange"]["pair_whitelist"] = ["ETH/USDT:USDT"]
    fa = c["freqai"]
    ident = f"eth_H_{exp}_{tag}_{label}"
    fa["identifier"] = ident
    fa["primary_target"] = prim
    fa["dt_second_target"] = "none"
    fa["use_sharpe_target"] = True          # v19-флаг базы (для fs = несущий; для others super() перезапишет)
    fa["use_ppr_gate"] = False
    fa["feature_mode"] = "fl_groups"
    fa["feature_groups"] = []
    fa["feature_keep"] = []                 # пул фиксирован группами (НЕ отбирать по FI — урок combo3k)
    fa["save_backtest_models"] = True
    fa["activate_tensorboard"] = True
    fa["purge_old_models"] = True
    fa["backtest_period_days"] = 14
    fa["dt_params"] = {"horizon": hz, "atr_period": atrp}
    if traj is not None:
        fa["dt_params"]["traj_points"] = traj
    fa["target_params"] = {"N": hz, "TP_K": 2.0, "SL_K": 1.0}
    fa["entry_params"] = {"min_sharpe_long": 0.05, "min_sharpe_short": 0.05}
    fp = fa["feature_parameters"]
    fp["label_period_candles"] = hz
    fp["include_timeframes"] = [tf]
    fp["include_corr_pairlist"] = []        # одна пара (#28)

    mtp = _base_mtp()
    # ── параметры по эксперименту ──────────────────────────────────────────
    if exp == "e1":
        fa["train_period_days"] = 365
        fa["fl_groups"] = E1_POOL
        mtp.update(n_estimators=600, min_child_weight=200, colsample_bytree=0.5)
    elif exp == "e1c":                       # контроль-атрибуция: пул E1 при БАЗОВЫХ параметрах/окне
        fa["train_period_days"] = 120
        fa["fl_groups"] = E1_POOL
        mtp.update(n_estimators=400, min_child_weight=100, colsample_bytree=0.7)
    elif exp == "e2":
        fa["train_period_days"] = 270
        fa["fl_groups"] = E2_POOL
        mtp.update(n_estimators=800, learning_rate=0.015, max_depth=6,
                   min_child_weight=400, subsample=0.9, colsample_bytree=0.4,
                   reg_alpha=0.5, reg_lambda=5.0, n_jobs=3)
        fp["indicator_periods_candles"] = [1]
    elif exp == "e3":                        # subspace-ансамбль поверх пула E1 (365д)
        fa["train_period_days"] = 365
        fa["fl_groups"] = E1_POOL
        mtp.update(n_estimators=600, min_child_weight=150, colsample_bytree=0.5,
                   feature_subspace_k=7, feature_subspace_frac=0.4)
    else:
        raise ValueError(f"неизвестный exp {exp}")
    fa["model_training_parameters"] = mtp
    return ident, c


def write(exp, tags, is_oos=("is", "oos"), tf="1h", extra_floor=False):
    written = []
    for tag in tags:
        for label in is_oos:
            tr = IS_TR if label == "is" else OOS_TR
            ident, cfg = make(exp, tag, label, tr, tf=tf)
            p = OUTDIR / f"{ident}.json"
            json.dump(cfg, open(p, "w"), indent=2, ensure_ascii=False)
            written.append(ident)
    if extra_floor:  # E2: shuffle-пол (S4) — свой пол волатильности на 15m, ar-IS
        ident, cfg = make("e2", "ar", "s4floor", IS_TR, tf="15m")
        cfg["freqai"]["shuffle_target"] = True
        p = OUTDIR / f"{ident}.json"
        json.dump(cfg, open(p, "w"), indent=2, ensure_ascii=False)
        written.append(ident)
    return written


def main():
    exp = sys.argv[1] if len(sys.argv) > 1 else "all"
    user_tags = sys.argv[2:] or None
    plans = {
        # exp: (tags, tf, extra_floor)
        "e1":  (user_tags or ["ar", "rp", "ts", "fs"], "1h", False),
        "e1c": (user_tags or ["ar", "rp"],             "1h", False),
        "e2":  (user_tags or ["ar", "rp", "ts", "fs"], "15m", True),
        "e3":  (user_tags or ["ar", "rp"],             "1h", False),
    }
    todo = plans.keys() if exp == "all" else [exp]
    total = []
    for e in todo:
        tags, tf, floor = plans[e]
        w = write(e, tags, tf=tf, extra_floor=floor)
        total += w
        print(f"{e}: {len(w)} конфигов {w}")
    print(f"\nИТОГО {len(total)} конфигов в {OUTDIR}")


if __name__ == "__main__":
    main()
