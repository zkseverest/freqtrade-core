"""Этап 24, шаг 1 (A3): офлайн-скрин РАСШИРЕНИЯ ПАТТЕРНА — какое из трёх условий Ишимоку
можно снять с гейта и отдать модели признаком.

Замысел. Классический long-гейт = жёсткое И трёх условий:
    (1) cloud  : close > верх облака
    (2) tk     : Tenkan > Kijun
    (3) chikou : close > close[−26]
Чистый паттерн убыточен (−1.2…−1.8%/год, Этап 8) — эдж делает мета-голова. Значит жёсткое И
ограничивает СЫРЬЁ, не создавая эджа. Непрерывные формы всех трёх условий уже есть в группе
`ichimoku` (chikou_dist / tk_spread / price_to_cloud_top), поэтому «отдать признаком» = снять
условие с гейта и внести соответствующую колонку в feature_keep.

Скрин отвечает на три вопроса ДО всякого обучения:
  1) насколько вырастает популяция (бары и эпизоды — эпизод определяет число сделок при
     max_open_trades=1);
  2) чем ДОБАВЛЕННЫЕ бары отличаются по МЕТКЕ от базовых (среднее R, доли tp/sl/timeout) —
     если добавленное сырьё систематически хуже, расширять нечего;
  3) несёт ли отпущенное условие информацию в НЕПРЕРЫВНОМ виде — IC признака к мета-метке на
     расширенной популяции, отдельно 2024 и 2025, против shuffle-пола. Если IC не проходит,
     модель бинарный гейт не восстановит и расширение — чистая потеря качества.

⚠️ 2026H1 — holdout, в отборе НЕ участвует (печатается справочно, отдельным блоком, и в
решающее правило не входит).

ПРЕДЗАРЕГИСТРИРОВАННОЕ РЕШАЮЩЕЕ ПРАВИЛО (журнал, Этап 24):
  • обязательное: IC отпущенного признака к мета-метке проходит стандартный критерий линии —
    знак совпадает в 2024 и 2025 И min(|IC|) ≥ shuffle-пол;
  • при выполнении обязательного ранжируем по приросту ЭПИЗОДОВ, при условии, что средний R
    добавленных баров не ниже среднего R базовых более чем на 0.10R (оба года отбора);
  • если обязательное не выполняет ни один вариант — расширение не делаем, это результат.

Запуск: S1_DATA=<feather> python3 eth_relax_screen.py
Выход:  <S1_OUT>/relax_screen.csv + таблицы в stdout
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eth_long_s1_regime_select import DATA, OUT_DIR, ic, shuffle_floor  # noqa: E402
from eth_clong_tree import META_H, SL_MULT, TP_MULT, atr_wilder, meta_outcome_label  # noqa: E402

# Периоды: 2024+2025 — окно отбора, 2026H1 — holdout (в решающее правило не входит)
SEL_PER = (("2024", "2024-01-01", "2025-01-01"), ("2025", "2025-01-01", "2026-01-01"))
HOLD_PER = (("2026H1", "2026-01-01", "2026-07-01"),)
# Отпущенное условие → его непрерывная форма в группе `ichimoku` (единая точка истины —
# fl_ichimoku.py; формулы: (close−close[−26])/ATR14, (tenkan−kijun)/ATR14, (close−верх)/ATR14)
RELEASED = {"chikou": "ichimoku__chikou_dist",
            "tk": "ichimoku__tk_spread",
            "cloud": "ichimoku__price_to_cloud_top"}
TOL_R = 0.10  # допустимое проседание среднего R добавленных баров против базовых


def ichimoku_conditions(df: pd.DataFrame) -> dict:
    """Три условия long-гейта по отдельности + непрерывные формы — порт `_ichimoku_gates`."""
    h, l, c = df["high"], df["low"], df["close"]
    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2.0
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2.0
    senkou_a = (tenkan + kijun) / 2.0
    senkou_b = (h.rolling(52).max() + l.rolling(52).min()) / 2.0
    cloud_top = pd.concat([senkou_a.shift(26), senkou_b.shift(26)], axis=1).max(axis=1)
    atr14 = atr_wilder(df).replace(0.0, np.nan)
    return {
        "cond": {"cloud": c > cloud_top, "tk": tenkan > kijun, "chikou": c > c.shift(26)},
        "cont": {"ichimoku__price_to_cloud_top": (c - cloud_top) / atr14,
                 "ichimoku__tk_spread": (tenkan - kijun) / atr14,
                 "ichimoku__chikou_dist": (c - c.shift(26)) / atr14},
    }


def gate_variants(df: pd.DataFrame) -> dict:
    """base + три варианта расширения (снято одно условие)."""
    cond = ichimoku_conditions(df)["cond"]
    base = cond["cloud"] & cond["tk"] & cond["chikou"]
    out = {"base": base}
    for name in ("chikou", "tk", "cloud"):
        rest = [v for k, v in cond.items() if k != name]
        out[name] = rest[0] & rest[1]
    return {k: v.fillna(False) for k, v in out.items()}


def episodes(gate: pd.Series) -> pd.Series:
    """Первый бар каждого непрерывного состояния — прокси числа сделок при max_open_trades=1."""
    return gate & ~gate.shift(1, fill_value=False)


def label_stats(y: pd.Series, m: pd.Series) -> dict:
    """Сводка по метке на подмножестве баров m: n, средний/медианный R, доли исходов."""
    v = y[m & y.notna()]
    rr = TP_MULT / SL_MULT
    if not len(v):
        return {"n": 0, "meanR": np.nan, "medR": np.nan, "tp%": np.nan, "sl%": np.nan}
    return {"n": int(len(v)), "meanR": float(v.mean()), "medR": float(v.median()),
            "tp%": float((v >= rr - 1e-6).mean() * 100), "sl%": float((v <= -1 + 1e-6).mean() * 100)}


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_feather(DATA)
    df.index = pd.DatetimeIndex(df["date"])
    gates = gate_variants(df)
    cont = ichimoku_conditions(df)["cont"]
    feats = pd.DataFrame(cont, index=df.index)

    # Метка считается СВОЯ на каждой популяции: барьеры те же (sl 1.5 / tp 3.75 × ATR14,
    # окно 24ч), меняется только множество баров, на которых она определена.
    labels = {k: pd.Series(meta_outcome_label(df, g, side="long"), index=df.index)
              for k, g in gates.items()}

    rows = []
    for tag, s, e in SEL_PER + HOLD_PER:
        per = (df.index >= s) & (df.index < e)
        base_g, base_y = gates["base"], labels["base"]
        b_bars, b_eps = int((base_g & per).sum()), int((episodes(base_g) & per).sum())
        b_st = label_stats(base_y, base_g & per)
        rows.append({"период": tag, "вариант": "base", "бары": b_bars, "эпизоды": b_eps,
                     "Δбары%": 0.0, "Δэпизоды%": 0.0, **b_st,
                     "доб_n": 0, "доб_meanR": np.nan, "IC_released": np.nan})
        for name in ("chikou", "tk", "cloud"):
            g, y = gates[name], labels[name]
            bars, eps = int((g & per).sum()), int((episodes(g) & per).sum())
            st = label_stats(y, g & per)
            added = g & ~base_g & per                       # бары, которых в базе не было
            ad = label_stats(y, added)
            rows.append({
                "период": tag, "вариант": name, "бары": bars, "эпизоды": eps,
                "Δбары%": (bars / b_bars - 1) * 100 if b_bars else np.nan,
                "Δэпизоды%": (eps / b_eps - 1) * 100 if b_eps else np.nan, **st,
                "доб_n": ad["n"], "доб_meanR": ad["meanR"],
                "IC_released": ic(feats.loc[g & per, RELEASED[name]], y[g & per]),
            })
    t = pd.DataFrame(rows)
    t.to_csv(f"{OUT_DIR}/relax_screen.csv", index=False)

    print("=" * 108)
    print("ПОПУЛЯЦИЯ И МЕТКА (long; барьеры sl1.5/tp3.75×ATR14, окно 24ч)")
    print("=" * 108)
    print(t.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

    # ── shuffle-пол: считается на окне отбора, на той же схеме и тех же барах ──
    print("\n" + "=" * 108)
    print("КРИТЕРИЙ ОТПУЩЕННОГО ПРИЗНАКА (знак совпадает 2024/2025 И min|IC| ≥ shuffle-пол)")
    print("=" * 108)
    verdict = {}
    for name in ("chikou", "tk", "cloud"):
        g, y, col = gates[name], labels[name], RELEASED[name]
        ics, floors = [], []
        for tag, s, e in SEL_PER:
            m = g & (df.index >= s) & (df.index < e) & y.notna()
            ics.append(ic(feats.loc[m, col], y[m]))
            floors.append(shuffle_floor(feats.loc[m, [col]], y[m]))
        floor = max(floors)
        same_sign = np.isfinite(ics).all() and (np.sign(ics[0]) == np.sign(ics[1]))
        passed = bool(same_sign and min(abs(np.array(ics))) >= floor)
        verdict[name] = passed
        print(f"  {name:7s} ({col:32s}) IC 2024 {ics[0]:+.4f} | 2025 {ics[1]:+.4f} | "
              f"пол {floor:.4f} | знак {'совпал' if same_sign else 'РАЗОШЁЛСЯ'} → "
              f"{'ПРОШЁЛ' if passed else 'не прошёл'}")

    # ── может ли модель восстановить снятое условие: R по децилям признака на ДОБАВЛЕННЫХ барах ──
    print("\n" + "=" * 108)
    print("СРЕДНИЙ R ПО ДЕЦИЛЯМ ОТПУЩЕННОГО ПРИЗНАКА, только ДОБАВЛЕННЫЕ бары (2024+2025)")
    print("=" * 108)
    sel = (df.index >= SEL_PER[0][1]) & (df.index < SEL_PER[1][2])
    for name in ("chikou", "tk", "cloud"):
        g, y, col = gates[name], labels[name], RELEASED[name]
        m = g & ~gates["base"] & sel & y.notna()
        if m.sum() < 100:
            print(f"  {name:7s}: добавленных баров {int(m.sum())} — мало для децилей")
            continue
        q = pd.qcut(feats.loc[m, col], 10, labels=False, duplicates="drop")
        gr = y[m].groupby(q).agg(["count", "mean"])
        print(f"  {name:7s}: " + " ".join(f"d{int(i)}:{r['mean']:+.2f}(n{int(r['count'])})"
                                          for i, r in gr.iterrows()))

    print("\n" + "=" * 108)
    print("РЕШАЮЩЕЕ ПРАВИЛО (предзарегистрировано)")
    print("=" * 108)
    ok = []
    for name in ("chikou", "tk", "cloud"):
        if not verdict[name]:
            print(f"  {name:7s}: отклонён — IC отпущенного признака не прошёл")
            continue
        bad = []
        for tag, _, _ in SEL_PER:
            r = t[(t["период"] == tag) & (t["вариант"] == name)].iloc[0]
            b = t[(t["период"] == tag) & (t["вариант"] == "base")].iloc[0]
            if not np.isfinite(r["доб_meanR"]) or r["доб_meanR"] < b["meanR"] - TOL_R:
                bad.append(f"{tag}: доб {r['доб_meanR']:+.3f} против базы {b['meanR']:+.3f}")
        if bad:
            print(f"  {name:7s}: отклонён — добавленные бары хуже допуска {TOL_R}R | " + "; ".join(bad))
            continue
        d = float(np.mean([t[(t["период"] == p) & (t["вариант"] == name)]["Δэпизоды%"].iloc[0]
                           for p, _, _ in SEL_PER]))
        ok.append((d, name))
        print(f"  {name:7s}: ПРОШЁЛ, прирост эпизодов {d:+.1f}% (среднее 2024/2025)")
    if ok:
        ok.sort(reverse=True)
        print(f"\n  → выбран вариант расширения: pattern_relax = '{ok[0][1]}'")
    else:
        print("\n  → ни один вариант не прошёл; расширение паттерна не делаем (это результат)")


if __name__ == "__main__":
    main()
