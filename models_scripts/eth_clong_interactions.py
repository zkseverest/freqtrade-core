"""Шаг 4 каскадной long-ветки: интеракции из порогов дерева → фильтр IC по годам.

Механика 1:1 с `fl_interactions.py` (Этап 10): каждая пара переменных, встретившаяся на ОДНОМ
пути «корень→лист» дерева шага 3, переводится в непрерывный признак — произведение
перцентильных рангов (rolling 200, min_periods 30), во всех четырёх ориентациях
(r·r, r·(1−r), (1−r)·r, (1−r)·(1−r)), чтобы знак не подгонялся вручную.

Критерий допуска — тот же, что у базового отбора, и СТРОЖЕ, чем в Этапе 10:
знак IC совпадает на 2024 и 2025, `min|IC| ≥ shuffle-пол`, **2026H1 не участвует**
(в Этапе 10 интеракции валидировались на трёх годах, включая 2026 — это и есть загрязнение
типа [B], снятое в Этапе 19).

Дерево пересобирается детерминированно (те же данные, seed 42), поэтому пути берутся из кода,
а не переписываются руками из текста правил.

Запуск (в контейнере VPS-2): python3 /freqtrade/user_data/models/eth_clong_interactions.py
"""
from __future__ import annotations

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eth_clong_tree as T  # noqa: E402
from eth_long_s1_regime_select import ic, shuffle_floor  # noqa: E402

OUT_DIR = T.OUT_DIR
SIDE = T.SIDE  # суффикс артефактов, чтобы шорт не затирал результаты лонга
RANK_WIN = 200      # окно перцентильного ранга — как в fl_interactions._WIN
RANK_MINP = 30
CORR_MAX = 0.9      # интеракция не должна дублировать свои же компоненты


def rank_pct(s: pd.Series) -> pd.Series:
    """Перцентильный ранг — 1:1 с `fl_interactions._rank`."""
    return s.rolling(RANK_WIN, min_periods=RANK_MINP).rank(pct=True)


def path_pairs(tree: DecisionTreeRegressor, names: list) -> list:
    """Все пары переменных, лежащие на одном пути «корень→лист» (источник интеракций)."""
    t = tree.tree_
    pairs, stack = set(), [(0, [])]
    while stack:
        node, chain = stack.pop()
        if t.children_left[node] == -1:
            for i in range(len(chain)):
                for j in range(i + 1, len(chain)):
                    a, b = sorted((chain[i], chain[j]))
                    if a != b:
                        pairs.add((a, b))
            continue
        f = names[t.feature[node]]
        stack.append((t.children_left[node], chain + [f]))
        stack.append((t.children_right[node], chain + [f]))
    return sorted(pairs)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    preds = T.load_preds()
    df = pd.read_feather(T.DATA)
    df.index = pd.DatetimeIndex(df["date"])
    gate = T.ichimoku_gate_long(df).fillna(False)
    y_all = pd.Series(T.meta_outcome_label(df, gate), index=df.index)
    X_ctx = T.build_features(df[["date", "open", "high", "low", "close", "volume"]].copy())
    X = X_ctx.join(preds[["&-regime", "&-trend_slope", "&-mae"]].rename(columns={
        "&-regime": "pred_regime", "&-trend_slope": "pred_meta", "&-mae": "pred_mae"}))

    m_base = gate & y_all.notna() & X["pred_regime"].notna()
    parts = {}
    for tag, a, b in (("2024", "2024-01-01", "2025-01-01"),
                      ("2025", "2025-01-01", "2026-01-01"),
                      ("2026H1", "2026-01-01", "2026-07-01")):
        m = m_base & (X.index >= a) & (X.index < b)
        parts[tag] = m

    Xtr = X[parts["2024"] | parts["2025"]]
    ytr = y_all[parts["2024"] | parts["2025"]]
    names = [c for c in Xtr.columns if Xtr[c].notna().all()]
    tree = DecisionTreeRegressor(max_depth=T.MAX_DEPTH, min_samples_leaf=T.MIN_LEAF,
                                 random_state=42).fit(Xtr[names], ytr)

    pairs = path_pairs(tree, names)
    print(f"пар переменных на общих путях дерева: {len(pairs)}")
    for a, b in pairs:
        print(f"  {a} × {b}")

    # ── построение кандидатов ──
    ranks = {}
    for f in {x for p in pairs for x in p}:
        ranks[f] = rank_pct(X[f])
    cand = {}
    for a, b in pairs:
        ra, rb = ranks[a], ranks[b]
        cand[f"ix__{a}__X__{b}"] = ra * rb
        cand[f"ix__{a}__X__inv_{b}"] = ra * (1.0 - rb)
        cand[f"ix__inv_{a}__X__{b}"] = (1.0 - ra) * rb
        cand[f"ix__inv_{a}__X__inv_{b}"] = (1.0 - ra) * (1.0 - rb)
    C = pd.DataFrame(cand, index=X.index)
    print(f"кандидатов-интеракций: {C.shape[1]}")

    # ── IC по годам под long-мета-метку ──
    rows = []
    for col in C.columns:
        r = {"feature": col}
        for tag in ("2024", "2025", "2026H1"):
            m = parts[tag]
            r[f"ic_{tag}"] = ic(C.loc[m, col], y_all[m])
            r[f"n_{tag}"] = int(m.sum())
        rows.append(r)
    res = pd.DataFrame(rows).dropna(subset=["ic_2024", "ic_2025"])
    res["sign_stable"] = np.sign(res["ic_2024"]) == np.sign(res["ic_2025"])
    res["min_abs"] = res[["ic_2024", "ic_2025"]].abs().min(axis=1)
    res = res.sort_values("min_abs", ascending=False)

    floor = max(shuffle_floor(C.loc[parts[t]].dropna(axis=1, how="all"), y_all[parts[t]])
                for t in ("2024", "2025"))
    print(f"shuffle-пол интеракций: {floor:.4f}")
    res["passed"] = res["sign_stable"] & (res["min_abs"] >= floor)
    res.to_csv(f"{OUT_DIR}/c{SIDE}_interactions_ic.csv", index=False)

    print("\n=== ТОП-15 КАНДИДАТОВ (2026H1 показан только для контроля, в отборе НЕ участвует) ===")
    cols = ["feature", "ic_2024", "ic_2025", "ic_2026H1", "sign_stable", "min_abs", "passed"]
    print(res[cols].head(15).to_string(index=False,
                                       float_format=lambda v: f"{v:+.4f}"))

    ok = res[res["passed"]]["feature"].tolist()
    # интеракция не должна дублировать уже отобранный признак/другую интеракцию
    keep: list = []
    for f in ok:
        if any(abs(C[f].corr(C[k], method="spearman") or 0) > CORR_MAX for k in keep):
            continue
        keep.append(f)
    with open(f"{OUT_DIR}/c{SIDE}_interactions_passed.json", "w") as fh:
        json.dump(keep, fh, indent=1, ensure_ascii=False)
    print(f"\nпрошли критерий и не дублируют друг друга: {len(keep)}")
    for f in keep:
        print("  ", f)
    if not keep:
        print("  (ни одна интеракция не прошла — s2_features остаётся без изменений)")


if __name__ == "__main__":
    main()
