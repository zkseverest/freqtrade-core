"""
PinBarFreqAI_v0_1 — Анализ размера пинбара vs исход
Гипотеза: «маленький пинбар → чаще стоп-лосс»

ПРАВИЛЬНАЯ ИНТЕРПРЕТАЦИЯ:
Стратегия работает в 2 фазы:
  Фаза 1: SL стоит на экстремуме пинбара. Если цена дошла до SL → выход stop_loss (убыток).
           Если дошла до TP → переход в Фазу 2.
  Фаза 2: SL трейлится (суперттренд). Выходы: trailing_stop_loss (87.6% WR) / supertrend_exit.

Общий WR 45% = (убытки Ф1 48.6%) + (выигрыши Ф2 45.8% с WR 87%) + (мелкие TP 4%)

Размер пинбара (SL-дистанция):
  - stop_loss: ТОЧНО = |open − close| / open  (цена ушла ровно до SL)
  - take_profit: ОЦЕНКА = profit / (rr*lev) ≈ profit / 2 (при rr≈1.0)
  - trailing/ST (Фаза 2): НЕИЗВЕСТНО (нет в данных бэктеста)
    → используем MAE как нижнюю границу
"""
import zipfile, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ZIP = "/home/dev/trade/user-data-ai/backtest_results/backtest-result-2026-04-18_11-28-51.zip"
with zipfile.ZipFile(ZIP) as z:
    data = json.loads(z.read("backtest-result-2026-04-18_11-28-51.json"))
trades = data["strategy"]["PinBarFreqAI_v0_1"]["trades"]

# ─── Разбор каждого трейда ───────────────────────────────────────────────────
records = []
for t in trades:
    reason = t["exit_reason"]
    is_short = t["is_short"]
    op, cl = t["open_rate"], t["close_rate"]
    mi, ma = t["min_rate"], t["max_rate"]
    profit = t["profit_ratio"]
    win = profit > 0

    # MAE — максимальное движение против позиции (% от входа)
    mae = ((op - mi) / op if not is_short else (ma - op) / op) * 100

    # Размер пинбара = SL-дистанция
    if reason == "stop_loss":
        pb = abs(op - cl) / op * 100    # ТОЧНО: цена дошла до SL
        phase = "P1_SL"
    elif reason == "take_profit":
        pb = abs(profit) / (1.0 * 2.0) * 100  # ОЦЕНКА: profit = pb * rr * lev
        phase = "P2_TP"
    else:
        pb = None                        # НЕИЗВЕСТНО для trailing/ST
        phase = "P2_trail"

    records.append({
        "reason": reason, "phase": phase,
        "pb": pb, "mae": mae,
        "profit": profit * 100,
        "win": int(win),
    })

# ─── Группы ──────────────────────────────────────────────────────────────────
sl_r   = [r for r in records if r["reason"] == "stop_loss"]
tp_r   = [r for r in records if r["reason"] == "take_profit"]
trail_r= [r for r in records if r["reason"] == "trailing_stop_loss"]
st_r   = [r for r in records if r["reason"] == "supertrend_exit"]
ALL    = records

pb_sl    = np.array([r["pb"]  for r in sl_r])
pb_tp    = np.array([r["pb"]  for r in tp_r])
mae_trail= np.array([r["mae"] for r in trail_r])
mae_sl   = np.array([r["mae"] for r in sl_r])    # для SL: MAE == pb (точно)

print("=" * 58)
print(f"Всего трейдов: {len(ALL)}")
print(f"  stop_loss       : {len(sl_r):5d}  ({len(sl_r)/len(ALL)*100:.1f}%)  WR={np.mean([r['win'] for r in sl_r])*100:.0f}%")
print(f"  take_profit     : {len(tp_r):5d}  ({len(tp_r)/len(ALL)*100:.1f}%)  WR={np.mean([r['win'] for r in tp_r])*100:.0f}%")
print(f"  trailing_stop   : {len(trail_r):5d}  ({len(trail_r)/len(ALL)*100:.1f}%)  WR={np.mean([r['win'] for r in trail_r])*100:.0f}%")
print(f"  supertrend_exit : {len(st_r):5d}  ({len(st_r)/len(ALL)*100:.1f}%)  WR={np.mean([r['win'] for r in st_r])*100:.0f}%")
print(f"ИТОГО WR         : {np.mean([r['win'] for r in ALL])*100:.1f}%")
print()
print(f"Размер пинбара SL-выходов:  p25={np.percentile(pb_sl,25):.2f}%  median={np.median(pb_sl):.2f}%  p75={np.percentile(pb_sl,75):.2f}%")
print(f"Размер пинбара TP-выходов:  p25={np.percentile(pb_tp,25):.2f}%  median={np.median(pb_tp):.2f}%  p75={np.percentile(pb_tp,75):.2f}%")
print(f"MAE Phase2 trailing:        p25={np.percentile(mae_trail,25):.2f}%  median={np.median(mae_trail):.2f}%  p75={np.percentile(mae_trail,75):.2f}%")

# ─── Бины (по размеру пинбара для SL и TP; по MAE для Phase2) ────────────────
EDGES  = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 100]
LABELS = ["<0.25%","0.25–0.5%","0.5–0.75%","0.75–1%",
          "1–1.5%","1.5–2%","2–3%","3–5%",">5%"]

def build_bins(values):
    cnts = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        cnts.append(np.sum((values >= lo) & (values < hi)))
    return np.array(cnts)

cnt_sl    = build_bins(pb_sl)
cnt_tp    = build_bins(pb_tp)
cnt_trail = build_bins(mae_trail)

print("\n=== Распределение по бинам ===")
print(f"{'Бин':>12}  {'SL_n':>6}  {'TP_n':>5}  {'Trail_MAE':>9}  {'Ratio SL/(SL+Trail)':>20}")
for i, lbl in enumerate(LABELS):
    total = cnt_sl[i] + cnt_trail[i]
    ratio = cnt_sl[i] / total * 100 if total > 0 else 0
    print(f"{lbl:>12}  {cnt_sl[i]:>6}  {cnt_tp[i]:>5}  {cnt_trail[i]:>9}  {ratio:>19.1f}%")

# ─── ГРАФИКИ ─────────────────────────────────────────────────────────────────
C_SL, C_TP, C_TR, C_ST = "#e74c3c", "#2ecc71", "#3498db", "#f39c12"

fig = plt.figure(figsize=(18, 13))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.38)

# ── Г1: Общая картина — пирог выходов ──────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
sizes_pie = [len(sl_r), len(trail_r), len(tp_r), len(st_r)]
labels_pie= [
    f"stop_loss\n{len(sl_r)}  WR=0%",
    f"trailing_stop\n{len(trail_r)}  WR=88%",
    f"take_profit\n{len(tp_r)}  WR=90%",
    f"supertrend\n{len(st_r)}  WR=67%",
]
colors_pie = [C_SL, C_TR, C_TP, C_ST]
wedges, texts, autotexts = ax1.pie(
    sizes_pie, labels=labels_pie, colors=colors_pie,
    autopct="%1.1f%%", startangle=120,
    textprops={"fontsize": 8.5},
    pctdistance=0.75,
)
for at in autotexts: at.set_fontsize(8)
ax1.set_title("Все 8812 трейдов\nраспределение по типу выхода", fontweight="bold")

# ── Г2: Гистограммы размеров пинбаров SL vs TP ─────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
bins_h = np.arange(0, 6.0, 0.2)
ax2.hist(pb_sl[pb_sl < 6],   bins=bins_h, color=C_SL, alpha=0.65,
         label=f"SL (n={len(pb_sl)}, median={np.median(pb_sl):.2f}%)", density=True)
ax2.hist(pb_tp[pb_tp < 6],   bins=bins_h, color=C_TP, alpha=0.80,
         label=f"TP (n={len(pb_tp)}, median={np.median(pb_tp):.2f}%)", density=True)
ax2.set_xlabel("Размер пинбара = SL-дистанция (%)", fontsize=10)
ax2.set_ylabel("Плотность", fontsize=10)
ax2.set_title("Размер пинбара:\nSL-выходы vs TP-выходы (Фаза 1)", fontweight="bold")
ax2.legend(fontsize=9)
ax2.grid(axis="y", alpha=0.3)
ax2.axvline(np.median(pb_sl), color=C_SL, ls="--", lw=1.5, alpha=0.8)
ax2.axvline(np.median(pb_tp), color=C_TP, ls="--", lw=1.5, alpha=0.8)

# ── Г3: CDF сравнение SL / TP / Trail-MAE ──────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(np.sort(pb_sl), np.linspace(0,1,len(pb_sl)),
         color=C_SL, lw=2.2, label=f"SL exits: pin bar size (n={len(pb_sl)})")
ax3.plot(np.sort(pb_tp), np.linspace(0,1,len(pb_tp)),
         color=C_TP, lw=2.2, label=f"TP exits: pin bar size (n={len(pb_tp)})")
ax3.plot(np.sort(mae_trail), np.linspace(0,1,len(mae_trail)),
         color=C_TR, lw=2.2, ls="--",
         label=f"Trailing wins: MAE / нижн. граница (n={len(mae_trail)})")
ax3.set_xlabel("Размер (%)", fontsize=10)
ax3.set_ylabel("CDF", fontsize=10)
ax3.set_xlim(0, 5)
ax3.set_title("CDF: SL pin bar  vs  TP pin bar\nvs  Phase 2 MAE (нижн. граница)", fontweight="bold")
ax3.legend(fontsize=8.5)
ax3.grid(alpha=0.3)
for q, ls in [(0.25,"dotted"),(0.50,"dashed"),(0.75,"dotted")]:
    ax3.axhline(q, color="grey", lw=0.8, ls=ls)
ax3.axvline(np.median(pb_sl),   color=C_SL, lw=1.2, ls="--", alpha=0.7)
ax3.axvline(np.median(mae_trail),color=C_TR, lw=1.2, ls="--", alpha=0.7)

# ── Г4: По бинам — n SL и n TP рядом (как реально выглядят размеры) ─────────
ax4 = fig.add_subplot(gs[1, 0])
y = np.arange(len(LABELS))
w = 0.35
mx = max(cnt_sl.max(), cnt_tp.max(), 1)
ax4.barh(y + w/2, cnt_sl / mx,  height=w, color=C_SL, alpha=0.85, label="stop_loss")
ax4.barh(y - w/2, cnt_tp / mx,  height=w, color=C_TP, alpha=0.85, label="take_profit")
for i, (s, t) in enumerate(zip(cnt_sl, cnt_tp)):
    if s > 0: ax4.text(s/mx + 0.01, y[i]+w/2, f"{s}", va="center", fontsize=7.5, color=C_SL)
    if t > 0: ax4.text(t/mx + 0.01, y[i]-w/2, f"{t}", va="center", fontsize=7.5, color=C_TP)
ax4.set_yticks(y); ax4.set_yticklabels(LABELS, fontsize=9)
ax4.axvline(0, color="black", lw=0.8)
ax4.set_title("Количество SL и TP выходов\nпо размеру пинбара", fontweight="bold")
ax4.legend(fontsize=9)

# ── Г5: По бинам — SL vs Trail MAE (доля SL относительно Фазы 2) ────────────
ax5 = fig.add_subplot(gs[1, 1])
total_bins = cnt_sl + cnt_trail
ratio_sl = np.where(total_bins > 0, cnt_sl / total_bins * 100, 0)
colors_r = [C_SL if r > 60 else C_TP if r < 40 else C_ST for r in ratio_sl]
ax5.barh(y, ratio_sl, color=colors_r, alpha=0.85, height=0.70)
ax5.axvline(50, color="black", lw=1.2, ls="--", alpha=0.7, label="50%")
for i, (r, ns, nt) in enumerate(zip(ratio_sl, cnt_sl, cnt_trail)):
    ax5.text(r + 0.5, y[i], f"{r:.0f}%  (SL={ns}, Tr={nt})", va="center", fontsize=7.8)
ax5.set_yticks(y); ax5.set_yticklabels(LABELS, fontsize=9)
ax5.set_xlabel("Доля SL / (SL + Trailing) %", fontsize=10)
ax5.set_title("Доля SL-выходов vs Trailing-MAE\n(осторожно: MAE ≠ pin bar size для trailing)", fontweight="bold")
ax5.legend(fontsize=9)
ax5.set_xlim(0, 110)

# ── Г6: Средний AvgProfit: SL vs TP по бинам ────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
avg_sl_bins, avg_tp_bins = [], []
for lo, hi in zip(EDGES[:-1], EDGES[1:]):
    sl_sub = [r["profit"] for r in sl_r if lo <= r["pb"] < hi]
    tp_sub = [r["profit"] for r in tp_r if lo <= r["pb"] < hi]
    avg_sl_bins.append(np.mean(sl_sub) if sl_sub else 0)
    avg_tp_bins.append(np.mean(tp_sub) if tp_sub else 0)
ax6.plot(LABELS, avg_tp_bins, "o-", color=C_TP, lw=2, ms=7, label="Avg TP profit")
ax6.plot(LABELS, avg_sl_bins, "s-", color=C_SL, lw=2, ms=7, label="Avg SL loss")
ax6.axhline(0, color="black", lw=0.8, ls="--")
ax6.fill_between(range(len(LABELS)), avg_tp_bins, 0, alpha=0.12, color=C_TP)
ax6.fill_between(range(len(LABELS)), avg_sl_bins, 0, alpha=0.12, color=C_SL)
ax6.set_xticks(range(len(LABELS))); ax6.set_xticklabels(LABELS, rotation=35, ha="right", fontsize=8)
ax6.set_ylabel("Avg P&L (%)", fontsize=10)
ax6.set_title("Размер пинбара → масштаб P&L\n(бо́льший пинбар = бо́льший выигрыш/проигрыш)", fontweight="bold")
ax6.legend(fontsize=9); ax6.grid(axis="y", alpha=0.3)

fig.suptitle(
    "PinBarFreqAI_v0_1 — Размер пинбара vs исход сделки\n"
    "31 пара, 2025  |  Общий WR 45% = Ф1-SL 49% + Ф2-trailing 46% (WR88%) + TP 4%",
    fontsize=12, fontweight="bold", y=1.01,
)

out = "/home/dev/trade/analytics/pinbar_v0_1_size_analysis.png"
plt.savefig(out, dpi=130, bbox_inches="tight")
print(f"\nСохранено: {out}")
