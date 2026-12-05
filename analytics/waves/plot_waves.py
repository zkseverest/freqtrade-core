"""
Графики для журнала Elliott Wave: (1) одиночная разметка на момент t + прогнозная зона + факт;
(2) ансамбль вариантов на момент t: уровни всех вариантов, консенсус-зоны, факт; (3) гистограммы фактических
отношений волн с Фибо-линиями; (4) сводные столбцы подтверждения.

Запуск: python3 -m analytics.waves.plot_waves [--out user-data-ai/strategies/elliott]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analytics.waves.counts import states_from_pivots
from analytics.waves.data import prepare
from analytics.waves.run_v3_confirm import TOL_ATR
from analytics.waves.zigzag import zigzag_atr
from analytics.waves.zones import VARIANT_SETS, cluster_levels, variant_events

C = dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e6e5e0", zig="#2a78d6", proj="#eb6834", fact="#1baf7a",
         up="#ffffff", down="#52514e")
plt.rcParams.update({"figure.facecolor": C["surface"], "axes.facecolor": C["surface"], "axes.edgecolor": C["grid"],
                     "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"], "ytick.color": C["ink2"], "text.color": C["ink"],
                     "font.size": 9, "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6})


def candles(ax: plt.Axes, df: pd.DataFrame, i0: int, i1: int, t_split: int) -> None:
    """Свечи баров [i0, i1): до t_split — полные, после — приглушённые (будущее относительно прогноза)."""
    for i in range(i0, i1):
        o, h, l, c = df.open[i], df.high[i], df.low[i], df.close[i]
        alpha = 1.0 if i <= t_split else 0.35
        col = C["down"]
        ax.vlines(i, l, h, color=col, lw=0.8, alpha=alpha)
        body = C["up"] if c >= o else C["down"]
        ax.bar(i, abs(c - o) if c != o else 1e-9, bottom=min(o, c), width=0.7, color=body, edgecolor=col, lw=0.8, alpha=alpha)


def date_ticks(ax: plt.Axes, df: pd.DataFrame, i0: int, i1: int, n: int = 6) -> None:
    """Подписи дат на оси X по индексам баров."""
    ticks = np.linspace(i0, i1 - 1, n).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([pd.Timestamp(df.date[i]).strftime("%Y-%m-%d %H:%M") for i in ticks], rotation=0, fontsize=8)


def plot_single(ev: pd.Series, out: Path) -> None:
    """Одиночная разметка: пивоты, метки, прогнозная зона на момент t, факт следующего пивота."""
    df = prepare(ev.pair, ev.tf)
    piv = zigzag_atr(df, ev.thr, ev.src)
    j = int(ev.j)
    pr, kd, ix, ci = piv.price.to_list(), piv.kind.to_list(), piv.idx.to_list(), piv.conf_idx.to_list()
    t = ci[j]
    n_anchor = {"w2": 2, "w3": 3, "w4": 4, "w5": 5}[ev.state]
    st = [s for s in states_from_pivots(pr[max(0, j - 4): j + 1], kd[max(0, j - 4): j + 1]) if s.name == ev.state and s.direction == ev.dir][0]
    i0 = max(0, ix[j - n_anchor + 1] - 8)
    i1 = min(len(df), ci[j + 1] + 12)
    fig, ax = plt.subplots(figsize=(12, 6))
    candles(ax, df, i0, i1, t)
    # ZigZag: известная часть (до пивота j) сплошная, дальше — пунктир (факт)
    known = [k for k in range(len(piv)) if i0 <= ix[k] <= ix[j]]
    ax.plot([ix[k] for k in known], [pr[k] for k in known], color=C["zig"], lw=2)
    ax.plot([ix[j], ix[j + 1]], [pr[j], pr[j + 1]], color=C["zig"], lw=1.5, ls=":")
    # метки волн 0..n
    anchors = list(range(j - n_anchor + 1, j + 1))
    for lbl, k in enumerate(anchors):
        ax.annotate(str(lbl), (ix[k], pr[k]), textcoords="offset points", xytext=(0, 10 if kd[k] == 1 else -14),
                    ha="center", fontsize=11, fontweight="bold", color=C["zig"])
    # прогноз
    a = df.atr[t]
    lo, hi = min(st.proj), max(st.proj)
    ax.axvline(t, color=C["ink2"], lw=1, ls="--")
    ax.text(t, ax.get_ylim()[1], " момент прогноза", va="top", ha="left", fontsize=8, color=C["ink2"])
    ax.axhspan(lo - TOL_ATR * a, hi + TOL_ATR * a, xmin=(t - i0) / (i1 - i0), color=C["proj"], alpha=0.18, lw=0)
    ratios = {"w2": [0.5, 0.618, 0.786], "w4": [0.236, 0.382, 0.5], "w3": [1.0, 1.618, 2.618], "w5": [0.618, 1.0, "0.618×(1–3)"]}[ev.state]
    for p, r in zip(sorted(st.proj, reverse=(ev.dir == 1) == (ev.state in ("w2", "w4"))), ratios):
        ax.hlines(p, t, i1 - 1, color=C["proj"], lw=1.2, ls="--")
        ax.text(i1 - 1, p, f" {r}", va="center", ha="left", fontsize=8, color=C["proj"])
    ax.hlines(st.inval, t, i1 - 1, color="#e34948", lw=1.2, ls="-.")
    ax.text(i1 - 1, st.inval, " инвалидация", va="center", ha="left", fontsize=8, color="#e34948")
    # факт
    ax.plot(ix[j + 1], pr[j + 1], "o", ms=9, color=C["fact"], mec=C["surface"], mew=1.5)
    ax.annotate(f"факт: конец {ev.state.upper()}", (ix[j + 1], pr[j + 1]), textcoords="offset points",
                xytext=(0, -16 if kd[j + 1] == -1 else 12), ha="center", fontsize=9, color=C["fact"])
    res = ("попадание" if ev.hit else "мимо") + ", разметка " + ("выжила" if ev.survive else "сломана")
    side = "вверх" if ev.dir == 1 else "вниз"
    ax.set_title(f"{ev.pair} {ev.tf} · ZigZag {ev.thr}×ATR ({ev.src}) · импульс {side} · состояние «идёт {ev.state.upper()}» "
                 f"на {pd.Timestamp(df.date[t]).strftime('%Y-%m-%d %H:%M')} → {res}", fontsize=10, loc="left")
    date_ticks(ax, df, i0, i1)
    ax.set_xlim(i0 - 1, i1 + 10)
    ax.set_ylabel("цена")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_consensus(pair: str, set_name: str, t: int, out: Path, window_before: int = 160, window_after: int = 120) -> dict:
    """Ансамбль вариантов на момент t (1h): уровни каждого варианта, консенсус-зоны, факт (следующий опорный пивот)."""
    df = prepare(pair, "1h")
    variants = VARIANT_SETS[set_name]
    events = variant_events(pair, variants, df, {"1h": df})
    active: dict = {}
    for tt, vid, levels in events:
        if tt > t:
            break
        active[vid] = levels
    px, a = df.close[t], df.atr[t]
    i0, i1 = max(0, t - window_before), min(len(df), t + window_after)
    fig, ax = plt.subplots(figsize=(13, 7))
    candles(ax, df, i0, i1, t)
    ax.axvline(t, color=C["ink2"], lw=1, ls="--")
    names = [f"{tf} {thr}×ATR {src}" for tf, thr, src in variants]
    ymin, ymax = df.low[i0:i1].min(), df.high[i0:i1].max()
    zones_out = []
    for side in (1, -1):
        pool = []
        for vid, lv in active.items():
            for x in lv:
                valid = (px > x.inval) if x.direction == 1 else (px < x.inval)
                ahead = (x.price < px) if side == 1 else (x.price > px)
                if x.side == side and valid and ahead and ymin * 0.97 <= x.price <= ymax * 1.03:
                    pool.append(x)
                    ax.hlines(x.price, t, t + 12 + 6 * vid, color=C["proj"], lw=1, alpha=0.7)
                    ax.text(t + 12 + 6 * vid, x.price, f" v{vid + 1}·{x.state}", fontsize=6.5, va="center", color=C["ink2"])
        for z in cluster_levels(pool, 1.5 * a):
            if z["votes"] >= 3:
                ax.axhspan(z["lo"] - TOL_ATR * a, z["hi"] + TOL_ATR * a, xmin=(t - i0) / (i1 + 10 - i0), color=C["proj"], alpha=0.1 + 0.05 * min(z["votes"], 5), lw=0)
                ax.text(i1 + 8, (z["lo"] + z["hi"]) / 2, f"{z['votes']}/{len(variants)} голосов", fontsize=8, va="center", ha="left", color=C["proj"])
                zones_out.append(dict(side=side, lo=z["lo"], hi=z["hi"], votes=z["votes"]))
    # факт — опорные пивоты 1h 2.0×ATR после t
    ref = zigzag_atr(df, 2.0, "hl")
    after = ref[(ref.idx > t) & (ref.idx < i1)]
    ax.plot(after.idx, after.price, "o", ms=8, color=C["fact"], mec=C["surface"], mew=1.5)
    for r in after.itertuples():
        ax.annotate("пивот", (r.idx, r.price), textcoords="offset points", xytext=(0, -14 if r.kind == -1 else 10), ha="center", fontsize=8, color=C["fact"])
    ax.set_title(f"{pair} 1h · набор {set_name} ({len(variants)} вариантов) · прогнозные уровни на {pd.Timestamp(df.date[t]).strftime('%Y-%m-%d %H:%M')}; "
                 f"тень = зона ≥3 голосов; точки = фактические пивоты после", fontsize=10, loc="left")
    ax.text(0.01, 0.02, "\n".join(f"v{i + 1}: {nm}" for i, nm in enumerate(names)), transform=ax.transAxes, fontsize=7.5, va="bottom", color=C["ink2"])
    date_ticks(ax, df, i0, i1)
    ax.set_xlim(i0 - 1, i1 + 30)
    ax.set_ylabel("цена")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return dict(zones=zones_out, pivots=after[["idx", "price", "kind"]].to_dict("records"))


def plot_ratio_hist(A: pd.DataFrame, out: Path) -> None:
    """Гистограммы фактических отношений волн (1h+4h) с Фибо-линиями."""
    spec = [("w2", "W2 / W1 (глубина отката)", (0.1, 1.05), [0.382, 0.5, 0.618, 0.786]),
            ("w4", "W4 / W3", (0.05, 1.05), [0.236, 0.382, 0.5]),
            ("w3", "W3 / W1 (растяжение)", (0.3, 4.0), [1.0, 1.618, 2.618]),
            ("w5", "W5 / W1", (0.2, 3.0), [0.618, 1.0])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, (st, title, rng, fib) in zip(axes.ravel(), spec):
        x = A[(A.state == st) & (A.tf.isin(["1h", "4h"]))].ratio.to_numpy()
        x = x[(x >= rng[0]) & (x <= rng[1])]
        ax.hist(x, bins=60, range=rng, color=C["zig"], alpha=0.85, edgecolor=C["surface"], lw=0.3)
        for f in fib:
            ax.axvline(f, color=C["proj"], lw=1.2, ls="--")
            ax.text(f, ax.get_ylim()[1] * 0.97, f"{f}", ha="center", va="top", fontsize=8, color=C["proj"])
        ax.set_title(f"{title} — n={len(x):,}", fontsize=10, loc="left")
        ax.set_ylabel("число волн")
    fig.suptitle("Фактические отношения волн (10 пар, 1h+4h, ZigZag 2.5/4.0×ATR hl + 2.5 close) против уровней Фибоначчи", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def plot_confirm_bars(a_tbl: pd.DataFrame, b_tbl: pd.DataFrame, out: Path) -> None:
    """Слева: P(конец волны в зоне) по состоянию×ТФ; справа: попадание пивота в консенсус-зону по голосам, real vs placebo."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    t = a_tbl.pivot(index="state", columns="tf", values="p_hit").reindex(["w2", "w3", "w4", "w5"])[["1h", "4h", "1d"]]
    xs = np.arange(len(t))
    cols = [C["zig"], C["proj"], C["fact"]]
    for k, tf in enumerate(t.columns):
        ax1.bar(xs + (k - 1) * 0.26, t[tf].to_numpy(), width=0.24, color=cols[k], label=tf)
        for xi, v in zip(xs, t[tf].to_numpy()):
            ax1.text(xi + (k - 1) * 0.26, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5, color=C["ink2"])
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["идёт W2", "идёт W3", "идёт W4", "идёт W5"])
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("доля: конец волны попал в прогнозную зону ±0.25 ATR")
    ax1.set_title("Одиночная разметка: попадание факта в прогноз", fontsize=10, loc="left")
    ax1.legend(frameon=False)
    b = b_tbl[b_tbl.set == "V10"].sort_values("votes")
    b = b[b.votes <= 8]
    ax2.plot(b.votes, b.hit_real, "-o", color=C["zig"], lw=2, ms=6, label="реальные зоны")
    ax2.plot(b.votes, b.hit_placebo, "-o", color=C["ink2"], lw=2, ms=6, label="плацебо (случайный уровень на том же расстоянии)")
    for r in b.itertuples():
        ax2.text(r.votes, r.hit_real + 0.015, f"{r.hit_real:.2f}", ha="center", fontsize=7.5, color=C["ink2"])
    ax2.set_xlabel("число согласных вариантов (из 10)")
    ax2.set_ylabel("доля: следующий пивот 1h попал в зону ±0.25 ATR")
    ax2.set_ylim(0, 1)
    ax2.set_title("Консенсус-зоны V10: подтверждение фактическим пивотом", fontsize=10, loc="left")
    ax2.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    """Собирает все графики в папку проекта."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="user-data-ai/strategies/elliott")
    ap.add_argument("--runs", default="analytics/waves/runs/v3")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = Path(args.runs)
    A = pd.read_parquet(runs / "single_counts.parquet")
    log = []
    # 1) одиночные примеры: BTC 4h, ZigZag 2.5 hl, 2025, каноничная геометрия; первый hit и первый miss для w4 и w2
    for st in ("w4", "w2"):
        base = A[(A.pair == "BTC") & (A.tf == "4h") & (A.thr == 2.5) & (A.src == "hl") & (A.state == st) & (A.period == "2025") & (A.score == 1.0)]
        for want in (True, False):
            sub = base[(base.hit == want) & base.survive]
            if sub.empty:
                continue
            ev = sub.iloc[len(sub) // 2]
            f = out / f"ew_single_{st}_{'hit' if want else 'miss'}_BTC_4h.png"
            plot_single(ev, f)
            log.append((str(f), ev.date, st, want))
    # 2) ансамбль: моменты, где есть зона ≥4 голосов конца коррекции (V10), ETH; один hit, один miss по опорному пивоту
    z = pd.read_parquet("analytics/waves/runs/v2/zones.parquet")
    zc = pd.read_parquet(runs / "zone_confirm.parquet")
    zz = z[(z.kind == "real") & (z.set == "V10")].reset_index(drop=True)
    zc10 = zc[(zc.kind == "real") & (zc.set == "V10")].reset_index(drop=True)
    zz["res"] = zc10.res.to_numpy() if len(zc10) == len(zz) else "?"
    for want in ("hit", "miss"):
        sub = zz[(zz.pair == "ETH") & (zz.votes >= 4) & (zz.dom_state.isin(["w2", "w4"])) & (zz.period == "2025") & (zz.res == want)]
        if sub.empty:
            continue
        r = sub.iloc[len(sub) // 2]
        f = out / f"ew_consensus_{want}_ETH_1h.png"
        info = plot_consensus("ETH", "V10", int(r.t), f)
        log.append((str(f), r.date, "consensus", want, info))
    # 3) гистограммы отношений, 4) сводные столбцы
    plot_ratio_hist(A, out / "ew_ratio_hist.png")
    a_tbl = pd.read_csv(runs / "a_by_state_tf.csv")
    b_tbl = pd.read_csv(runs / "b_by_votes.csv")
    plot_confirm_bars(a_tbl, b_tbl, out / "ew_confirm_summary.png")
    for item in log:
        print(item)
    print("готово →", out)


if __name__ == "__main__":
    main()
