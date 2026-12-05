"""
Фаза 0 — Дискриминатор гипотез инверсии/стоп-рана (Inversion / Stop-Run Research 2026-07).

Задача: на паттерн-сетапах (по умолчанию PPR) посчитать ОДНУ статистику — что происходит
ПОСЛЕ касания структурного уровня SL. Это разом отсекает мёртвые ветки H1/H2/H3 до написания
любой стратегии. Только OHLCV 1h, без ML.

Классификация исхода после касания уровня (first-hit в пределах J баров от касания):
  CONTINUATION (H2) — цена продолжила ЗА уровень на ≥1R (стоп-ран / каскад чужих стопов);
  RECLAIM      (H3) — цена вернулась к цене входа (=level+1R в исходную сторону), сетап был прав;
  CHOP              — ни то ни другое в пределах J → пила, издержки съедят всё.

Где R = |entry − sl_level| (риск исходного сетапа). Для long-сетапа:
  cont_barrier   = sl_level − R   (вниз, продолжение пробоя)
  reclaim_barrier= sl_level + R = entry (вверх, реклейм к входу)
Для short-сетапа зеркально.

Дополнительно:
  - H1-EV: EV наивного зеркала на горизонте сетапа при свипе TP_K, минус 2×издержки;
  - запись ATR(14) на баре входа + разрез SL-hit-rate по бакетам ATR (гипотеза «выносы при
    повышенной волатильности»);
  - издержки round-trip в % (по умолчанию 0.12%), пересчёт в R-единицы на каждом сетапе.

Запуск:
  python3 analytics/inversion_lab/discriminator.py --pattern ppr --queue q1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_ta as ta

ROOT = Path(__file__).resolve().parents[2]          # /home/dev/trade
sys.path.insert(0, str(ROOT / "analytics"))          # чтобы импортировать signals.*

from signals.ppr_long import compute as ppr_long_sig      # noqa: E402
from signals.ppr_short import compute as ppr_short_sig     # noqa: E402

DATA_DIR = ROOT / "user_data/data/binance/futures"

# Очереди пар (§1 журнала)
QUEUES = {
    "q1": ["BCH", "AAVE", "QTUM", "LINK", "SUSHI"],
    # Q2 — представительный срез «остальных» пар из рейтинга родителя §9, сгруппирован:
    #   прибыльные робастные: XMR, ZEC, IOTA;  нейтральные: BNB, SUI;
    #   расходящиеся (высокая дисперсия, §11): SOL, AVAX, DOT, ETH;  ликвидные общие: XRP, ATOM, DOGE
    "q2": ["XMR", "ZEC", "IOTA", "BNB", "SUI", "SOL", "AVAX", "DOT", "ETH", "XRP", "ATOM", "DOGE"],
    "q2_profit": ["XMR", "ZEC", "IOTA"],
    "q2_neutral": ["BNB", "SUI"],
    "q2_diverg": ["SOL", "AVAX", "DOT", "ETH"],
}

# Параметры Фазы 0
K_TOUCH = 12                 # горизонт касания уровня SL (баров, ≤12h)
J_LIST = [3, 6, 12]          # окна классификации исхода после касания
TP_K_SWEEP = [1.0, 1.5, 2.0, 3.0]   # свип RR для H1-EV (в единицах R = структурного риска)
ATR_PERIOD = 14
COST_RT = 0.0012             # round-trip издержки, доля (0.12%)


def load_ohlcv(pair: str) -> pd.DataFrame:
    """Загрузка 1h futures feather, ATR(14), atr_pct и rolling-перцентиль ATR (без заглядывания)."""
    df = pd.read_feather(DATA_DIR / f"{pair}_USDT_USDT-1h-futures.feather").reset_index(drop=True)
    df["atr"] = ta.atr(df["high"], df["low"], df["close"], length=ATR_PERIOD)
    df["atr_pct"] = df["atr"] / df["close"]
    # rolling-перцентиль atr_pct за прошлые 720h (30d), без будущего
    df["atr_pctile"] = (
        df["atr_pct"].rolling(720, min_periods=120)
        .apply(lambda w: (w.iloc[-1] > w).mean(), raw=False)
    )
    return df


def build_setups(df: pd.DataFrame, pattern: str = "ppr") -> pd.DataFrame:
    """Собирает сетапы паттерна (long+short) с ценой входа, структурным SL и ATR.

    pattern ∈ {ppr, pinbar, obs} — боевые определения PACombo v3 (см. patterns.py).
    SL-уровень берётся из pattern (PPR: prev_low/high; PinBar/OBS: собственный low/high бара).
    """
    from patterns import PATTERNS
    p = PATTERNS[pattern](df)
    long_mask, short_mask = p["long"], p["short"]
    sl_long, sl_short = p["sl_long"], p["sl_short"]

    rows = []
    close = df["close"].to_numpy()
    atr = df["atr"].to_numpy()
    atr_pct = df["atr_pct"].to_numpy()
    atr_pctile = df["atr_pctile"].to_numpy()
    hours = df["date"].dt.hour.to_numpy()
    for i in range(len(df)):
        if long_mask[i]:
            direction, entry, sl_level = "long", close[i], sl_long[i]
        elif short_mask[i]:
            direction, entry, sl_level = "short", close[i], sl_short[i]
        else:
            continue
        if not np.isfinite(sl_level):
            continue
        R = abs(entry - sl_level)
        if R <= 0 or not np.isfinite(atr[i]):
            continue
        rows.append({
            "i": i, "direction": direction, "entry": entry, "sl_level": sl_level,
            "R": R, "R_pct": R / entry,
            "atr": atr[i], "atr_pct": atr_pct[i], "atr_pctile": atr_pctile[i],
            "hour": int(hours[i]),
        })
    return pd.DataFrame(rows)


def classify_after_touch(df: pd.DataFrame, s: pd.Series, J: int) -> str | None:
    """
    Для одного сетапа: касается ли уровня SL в пределах K_TOUCH баров, и если да —
    first-hit исход {CONTINUATION|RECLAIM|CHOP} в пределах J баров от касания.
    Возвращает None, если уровня SL не коснулись в пределах K_TOUCH.
    """
    i = int(s["i"])
    high, low = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    entry, sl_level, R, direction = s["entry"], s["sl_level"], s["R"], s["direction"]

    # 1) момент касания уровня SL
    t_touch = None
    for t in range(i + 1, min(i + 1 + K_TOUCH, n)):
        if direction == "long" and low[t] <= sl_level:
            t_touch = t; break
        if direction == "short" and high[t] >= sl_level:
            t_touch = t; break
    if t_touch is None:
        return None

    # 2) барьеры для классификации (в R от уровня)
    if direction == "long":
        cont_barrier = sl_level - R          # продолжение вниз
        reclaim_barrier = entry              # = sl_level + R, реклейм вверх к входу
    else:
        cont_barrier = sl_level + R          # продолжение вверх
        reclaim_barrier = entry              # реклейм вниз к входу

    # 3) first-hit в пределах J баров от касания (включая бар касания)
    for t in range(t_touch, min(t_touch + J + 1, n)):
        if direction == "long":
            hit_cont = low[t] <= cont_barrier
            hit_reclaim = high[t] >= reclaim_barrier
        else:
            hit_cont = high[t] >= cont_barrier
            hit_reclaim = low[t] <= reclaim_barrier
        # если оба в одном баре — консервативно считаем CHOP (неоднозначно внутри бара)
        if hit_cont and hit_reclaim:
            return "CHOP"
        if hit_cont:
            return "CONTINUATION"
        if hit_reclaim:
            return "RECLAIM"
    return "CHOP"


def original_outcome(df: pd.DataFrame, s: pd.Series, TP_K: float) -> int:
    """
    Исход ИСХОДНОГО сетапа на горизонте K_TOUCH: +1 TP первым, −1 SL первым, 0 таймаут.
    SL = структурный уровень (риск R), TP = entry ± TP_K×R.
    """
    i = int(s["i"])
    high, low = df["high"].to_numpy(), df["low"].to_numpy()
    n = len(df)
    entry, sl_level, R, direction = s["entry"], s["sl_level"], s["R"], s["direction"]
    if direction == "long":
        tp = entry + TP_K * R
        for t in range(i + 1, min(i + 1 + K_TOUCH, n)):
            hit_sl = low[t] <= sl_level
            hit_tp = high[t] >= tp
            if hit_sl and hit_tp:
                return -1           # консервативно SL при неоднозначности бара
            if hit_tp:
                return 1
            if hit_sl:
                return -1
        return 0
    else:
        tp = entry - TP_K * R
        for t in range(i + 1, min(i + 1 + K_TOUCH, n)):
            hit_sl = high[t] >= sl_level
            hit_tp = low[t] <= tp
            if hit_sl and hit_tp:
                return -1
            if hit_tp:
                return 1
            if hit_sl:
                return -1
        return 0


def analyze_pair(pair: str, pattern: str = "ppr") -> dict:
    df = load_ohlcv(pair)
    setups = build_setups(df, pattern)
    if setups.empty:
        return {"pair": pair, "n_setups": 0}

    # SL-hit-rate (касание уровня в K_TOUCH) — по всем сетапам
    touched = []
    outcomes = {J: [] for J in J_LIST}
    for _, s in setups.iterrows():
        # касание в K_TOUCH определяем один раз (по J=max, но касание от J не зависит)
        cls12 = classify_after_touch(df, s, J_LIST[-1])
        touched.append(cls12 is not None)
        for J in J_LIST:
            outcomes[J].append(classify_after_touch(df, s, J))
    setups = setups.copy()
    setups["touched"] = touched

    # распределение исходов по J (только среди коснувшихся)
    dist = {}
    for J in J_LIST:
        col = [c for c in outcomes[J] if c is not None]
        vc = pd.Series(col).value_counts()
        total = len(col)
        dist[J] = {
            "n_touched": total,
            "CONTINUATION": int(vc.get("CONTINUATION", 0)),
            "RECLAIM": int(vc.get("RECLAIM", 0)),
            "CHOP": int(vc.get("CHOP", 0)),
            "pct": {
                "CONTINUATION": round(vc.get("CONTINUATION", 0) / total, 3) if total else None,
                "RECLAIM": round(vc.get("RECLAIM", 0) / total, 3) if total else None,
                "CHOP": round(vc.get("CHOP", 0) / total, 3) if total else None,
            },
        }

    # H1-EV: свип TP_K. EV_orig = P(TP)·TP_K − P(SL)·1 (в R). EV_mirror = −EV_orig − 2·cost_R.
    # cost_R усредняем по сетапам (cost_R = COST_RT / R_pct).
    cost_R_mean = float((COST_RT / setups["R_pct"]).mean())
    h1 = {}
    for TP_K in TP_K_SWEEP:
        oc = setups.apply(lambda s: original_outcome(df, s, TP_K), axis=1)
        n = len(oc)
        p_tp = (oc == 1).mean()
        p_sl = (oc == -1).mean()
        p_to = (oc == 0).mean()
        ev_orig = p_tp * TP_K - p_sl * 1.0          # таймаут = 0R (грубо)
        ev_mirror = -ev_orig - 2 * cost_R_mean
        h1[TP_K] = {
            "n": int(n), "wr_orig": round(float(p_tp), 3), "p_sl": round(float(p_sl), 3),
            "p_timeout": round(float(p_to), 3),
            "ev_orig_R": round(float(ev_orig), 3),
            "ev_mirror_R": round(float(ev_mirror), 3),
        }

    # разрез ATR: SL-hit-rate по квартилям atr_pctile
    atr_split = {}
    sub = setups.dropna(subset=["atr_pctile"])
    if len(sub) >= 8:
        sub = sub.copy()
        sub["atr_q"] = pd.qcut(sub["atr_pctile"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        for q, g in sub.groupby("atr_q", observed=True):
            atr_split[str(q)] = {
                "n": int(len(g)),
                "sl_hit_rate": round(float(g["touched"].mean()), 3),
                "atr_pct_mean": round(float(g["atr_pct"].mean()), 4),
            }

    return {
        "pair": pair,
        "n_setups": int(len(setups)),
        "n_long": int((setups["direction"] == "long").sum()),
        "n_short": int((setups["direction"] == "short").sum()),
        "sl_touch_rate_K12": round(float(setups["touched"].mean()), 3),
        "cost_R_mean": round(cost_R_mean, 3),
        "R_pct_mean": round(float(setups["R_pct"].mean()), 4),
        "outcome_dist": dist,
        "h1_ev_sweep": h1,
        "atr_split": atr_split,
        "date_first": str(df["date"].iloc[0]),
        "date_last": str(df["date"].iloc[-1]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="ppr")
    ap.add_argument("--queue", default="q1")
    args = ap.parse_args()

    pairs = QUEUES[args.queue]
    results = [analyze_pair(p, args.pattern) for p in pairs]

    out_dir = ROOT / "scratchpad/inversion"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"discriminator_{args.pattern}_{args.queue}.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    # печать сводки
    print(f"\n=== ДИСКРИМИНАТОР {args.pattern.upper()} / {args.queue.upper()} "
          f"(K_touch={K_TOUCH}, cost_rt={COST_RT:.2%}) ===\n")
    print(f"{'pair':6s} {'setups':>6s} {'L/S':>7s} {'SLhit%':>6s} {'costR':>6s} {'Rpct%':>6s}")
    for r in results:
        if r.get("n_setups", 0) == 0:
            print(f"{r['pair']:6s}  нет сетапов"); continue
        print(f"{r['pair']:6s} {r['n_setups']:6d} {r['n_long']:3d}/{r['n_short']:<3d} "
              f"{r['sl_touch_rate_K12']*100:5.1f} {r['cost_R_mean']:6.2f} {r['R_pct_mean']*100:5.2f}")

    print(f"\n--- Распределение исхода после касания SL (J=6), % ---")
    print(f"{'pair':6s} {'n_touch':>7s} {'CONT(H2)':>9s} {'RECLAIM(H3)':>11s} {'CHOP':>6s}")
    for r in results:
        if r.get("n_setups", 0) == 0:
            continue
        d = r["outcome_dist"][6]
        p = d["pct"]
        print(f"{r['pair']:6s} {d['n_touched']:7d} "
              f"{(p['CONTINUATION'] or 0)*100:8.1f} {(p['RECLAIM'] or 0)*100:10.1f} "
              f"{(p['CHOP'] or 0)*100:5.1f}")

    # агрегат портфеля по J
    print(f"\n--- Агрегат Q1 по J (среди коснувшихся) ---")
    print(f"{'J':>3s} {'n_touch':>7s} {'CONT(H2)%':>9s} {'RECLAIM(H3)%':>12s} {'CHOP%':>6s}")
    for J in J_LIST:
        c = sum(r["outcome_dist"][J]["CONTINUATION"] for r in results if r.get("n_setups"))
        rc = sum(r["outcome_dist"][J]["RECLAIM"] for r in results if r.get("n_setups"))
        ch = sum(r["outcome_dist"][J]["CHOP"] for r in results if r.get("n_setups"))
        tot = c + rc + ch
        if tot:
            print(f"{J:3d} {tot:7d} {c/tot*100:8.1f} {rc/tot*100:11.1f} {ch/tot*100:5.1f}")

    print(f"\n--- H1 EV зеркала (R), свип TP_K, агрегат по парам ---")
    print(f"{'pair':6s} " + " ".join(f"TP{tp:<4}" for tp in TP_K_SWEEP))
    for r in results:
        if r.get("n_setups", 0) == 0:
            continue
        cells = " ".join(f"{r['h1_ev_sweep'][tp]['ev_mirror_R']:+5.2f}" for tp in TP_K_SWEEP)
        print(f"{r['pair']:6s} {cells}")

    print(f"\n--- ATR-разрез: SL-hit-rate по квартилям atr_pctile ---")
    for r in results:
        if not r.get("atr_split"):
            continue
        cells = "  ".join(f"{q}:{v['sl_hit_rate']*100:.0f}%(n{v['n']})" for q, v in r["atr_split"].items())
        print(f"{r['pair']:6s} {cells}")

    print(f"\nJSON: {out_path}")


if __name__ == "__main__":
    main()
