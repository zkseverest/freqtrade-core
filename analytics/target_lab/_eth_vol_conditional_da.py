"""
Претест Пакета C→F (ETH_Solo, 2026-07-03): vol-conditional DA правила C1∧EMA.

Вопрос: в каком режиме ПРЕДСКАЗАННОЙ волатильности (atr_ratio-модель на C8=volatility+time)
направленное правило C1∧EMA (DA 0.70 безусловно) точнее? Решает архитектуру гейта Пакета F:
  - DA выше при предсказанном СЖАТИИ  → инверсный гейт (механизм DT-A);
  - DA выше при предсказанном РАСШИРЕНИИ → прямой гейт;
  - разницы нет → vol-гейт для этого правила не нужен (только сайзинг).

Метод: honest forward (как screen_v2) — модель atr_ratio (hz=12) обучается train2024→
предсказывает 2025, train24+25→2026H1; предсказания на test делятся на терцили;
на барах сигнала C1∧EMA считаем DA = доля совпадений знака правила со знаком fwd_ret(H=8)
по терцилям, отдельно 2025 и 2026 (перенос вывода обязателен).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._eth_vol_conditional_da
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from feature_lab.core.pipeline import build_all_groups
from signals.c1_ema_any import direction as rule_direction
from target_lab.core.data import load_feather
from target_lab.screen_v2 import (P1_TEST, P1_TRAIN, P2_TEST, P2_TRAIN, PAIR,
                                  TR, USERDATA, _slice)
from xgboost import XGBRegressor

H_RULE = 8  # горизонт исхода правила (целевой горизонт трейда 8-12h)


def main() -> None:
    df = load_feather(USERDATA, "binance", PAIR, "1h", "futures", TR)
    idx = df.index
    raw, _ = build_all_groups(df, ["volatility", "time_features"])  # гейт-набор C8
    X = raw.replace([np.inf, -np.inf], np.nan)

    # таргет atr_ratio hz=12 (ядро Пакета D)
    from target_lab.targets.atr_ratio import compute as atr_ratio
    y = atr_ratio(df, atr_period=14, horizon=12)

    # правило и его исход
    rdir = rule_direction(df)                       # ±1 на сигнальных барах
    fwd = np.sign(df["close"].shift(-H_RULE) - df["close"])
    hit = (rdir * fwd > 0)                          # правило угадало знак

    for pname, (tr_a, tr_b), (te_a, te_b) in [
        ("2025 (train2024)", P1_TRAIN, P1_TEST),
        ("2026H1 (train24+25)", P2_TRAIN, P2_TEST),
    ]:
        trm, tem = _slice(idx, tr_a, tr_b), _slice(idx, te_a, te_b)
        ok = y.notna()
        tr_idx = X.index[trm & ok][:-12]
        mdl = XGBRegressor(n_estimators=200, max_depth=4, subsample=0.8,
                           colsample_bytree=0.8, learning_rate=0.05,
                           tree_method="hist", random_state=42, n_jobs=4, verbosity=0)
        mdl.fit(X.loc[tr_idx], y.loc[tr_idx])
        te_idx = X.index[tem]
        pred = pd.Series(mdl.predict(X.loc[te_idx]), index=te_idx)

        sig = (rdir != 0) & tem & fwd.notna()
        p_sig = pred.reindex(idx)[sig]
        q1, q2 = p_sig.quantile([1 / 3, 2 / 3])
        buckets = {
            "СЖАТИЕ (низк. терциль pred)": p_sig <= q1,
            "СРЕДНИЙ": (p_sig > q1) & (p_sig <= q2),
            "РАСШИРЕНИЕ (верх. терциль)": p_sig > q2,
        }
        base_da = hit[sig].mean()
        print(f"\n=== {pname}: сигналов C1∧EMA {int(sig.sum())}, "
              f"безусловная DA(H={H_RULE}) = {base_da:.3f} ===")
        for bn, bm in buckets.items():
            bars = p_sig.index[bm]
            da = hit.loc[bars].mean() if len(bars) else float("nan")
            # разбить по стороне правила (лонг/шорт асимметрия)
            dl = hit.loc[[b for b in bars if rdir.loc[b] > 0]].mean() if len(bars) else np.nan
            ds = hit.loc[[b for b in bars if rdir.loc[b] < 0]].mean() if len(bars) else np.nan
            print(f"  {bn:32} n={len(bars):4d}  DA={da:.3f}  (long {dl:.3f} / short {ds:.3f})")


if __name__ == "__main__":
    main()
