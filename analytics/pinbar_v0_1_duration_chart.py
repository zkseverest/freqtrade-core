"""
Анализ распределения трейдов v0_1 по времени удержания
Шаблон: горизонтальные бары, шаг 4h, прибыльные вправо (зелёный), убыточные влево (красный)
WR% и n= на каждом баре
"""
import zipfile
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# === Загрузка данных ===
ZIP_PATH = "/home/dev/trade/user-data-ai/backtest_results/backtest-result-2026-04-18_11-28-51.zip"

with zipfile.ZipFile(ZIP_PATH) as z:
    data = json.loads(z.read("backtest-result-2026-04-18_11-28-51.json"))

trades = data["strategy"]["PinBarFreqAI_v0_1"]["trades"]

# === Подготовка данных ===
durations_h = []   # длительность в часах
profits = []       # profit_ratio

for t in trades:
    dur_min = t["trade_duration"]          # в минутах
    dur_h = dur_min / 60.0
    profit = t["profit_ratio"]
    durations_h.append(dur_h)
    profits.append(profit)

durations_h = np.array(durations_h)
profits = np.array(profits)

# === Бины по 4 часа ===
BIN_SIZE = 4   # часов
max_h = min(int(np.max(durations_h)) + BIN_SIZE, 200)  # cap at 200h для читаемости
bins = np.arange(0, max_h + BIN_SIZE, BIN_SIZE)

bin_labels = []
win_counts = []
loss_counts = []
total_counts = []
wr_pcts = []

for i in range(len(bins) - 1):
    lo, hi = bins[i], bins[i + 1]
    mask = (durations_h >= lo) & (durations_h < hi)
    n = mask.sum()
    if n == 0:
        continue
    wins = (profits[mask] > 0).sum()
    losses = (profits[mask] <= 0).sum()
    wr = wins / n * 100
    label = f"{int(lo)}–{int(hi)}h"
    bin_labels.append(label)
    win_counts.append(wins)
    loss_counts.append(losses)
    total_counts.append(n)
    wr_pcts.append(wr)

# === Отсечка: показываем бины с n >= 5 (+ group tail) ===
# Объединим хвостовые бины с маленьким n в один "Tail"
DISPLAY_BINS = []
tail_wins = tail_losses = tail_total = 0
for i, (lbl, w, l, n, wr) in enumerate(zip(bin_labels, win_counts, loss_counts, total_counts, wr_pcts)):
    # Показываем первые 30 бинов (0-120h) и хвост
    if n >= 3:
        DISPLAY_BINS.append((lbl, w, l, n, wr))
    else:
        tail_wins += w
        tail_losses += l
        tail_total += n

if tail_total > 0:
    tail_wr = tail_wins / tail_total * 100
    DISPLAY_BINS.append((f">{DISPLAY_BINS[-1][0].split('–')[1].replace('h','') if DISPLAY_BINS else 0}h", tail_wins, tail_losses, tail_total, tail_wr))

# Обрезаем для читаемости — показываем до 48h детально
# Но все что есть, показываем в виде сводки
labels_all = [x[0] for x in DISPLAY_BINS]
wins_all = np.array([x[1] for x in DISPLAY_BINS])
losses_all = np.array([x[2] for x in DISPLAY_BINS])
totals_all = np.array([x[3] for x in DISPLAY_BINS])
wrs_all = np.array([x[4] for x in DISPLAY_BINS])

# === Построение графика ===
fig_height = max(10, len(labels_all) * 0.42)
fig, ax = plt.subplots(figsize=(14, fig_height))

y_pos = np.arange(len(labels_all))

# Нормировка: ширина бара = доля от maxn для читаемости
max_n = totals_all.max()

bar_wins = wins_all / max_n
bar_losses = losses_all / max_n

# Прибыльные → вправо (зелёный), убыточные → влево (красный)
bars_win = ax.barh(y_pos, bar_wins, color="#2ecc71", alpha=0.85, height=0.75, label="Прибыльные")
bars_loss = ax.barh(y_pos, -bar_losses, color="#e74c3c", alpha=0.85, height=0.75, label="Убыточные")

# Подписи на барах: WR% и n=
for i, (bw, bl, n, wr) in enumerate(zip(bar_wins, bar_losses, totals_all, wrs_all)):
    # WR и n — правее правого бара
    xmax = max(bw, 0.01)
    ax.text(xmax + 0.005, y_pos[i], f"WR {wr:.0f}%  n={n}", va="center", fontsize=8.5, color="#2c3e50")

ax.set_yticks(y_pos)
ax.set_yticklabels(labels_all, fontsize=9)
ax.axvline(0, color="black", linewidth=1.2)
ax.set_xlabel("Количество сделок (нормировано)", fontsize=11)
ax.set_title("PinBarFreqAI_v0_1 — Распределение сделок по времени удержания\n31 пара, 2025, шаг 4h", fontsize=13, fontweight="bold")

ax.legend(handles=[
    mpatches.Patch(color="#2ecc71", alpha=0.85, label="Прибыльные"),
    mpatches.Patch(color="#e74c3c", alpha=0.85, label="Убыточные"),
], loc="lower right", fontsize=10)

# Вертикальная линия-подсказка на WR 50%
ax.set_xlim(-bar_losses.max() * 1.05, bar_wins.max() * 1.4)

plt.tight_layout()
out_path = "/home/dev/trade/analytics/pinbar_v0_1_duration_chart.png"
plt.savefig(out_path, dpi=130, bbox_inches="tight")
print(f"Сохранено: {out_path}")

# === Текстовая сводка ===
print("\n=== Сводка по бинам ===")
print(f"{'Период':>10}  {'n':>6}  {'Wins':>5}  {'Losses':>6}  {'WR%':>6}  {'AvgProfit':>10}")
for lbl, w, l, n, wr in DISPLAY_BINS:
    print(f"{lbl:>10}  {n:>6}  {w:>5}  {l:>6}  {wr:>5.1f}%")

# Итог: где WR начинает падать
print("\n=== WR по зонам ===")
zone_labels = ["0–12h", "12–24h", "24–48h", "48–96h", "96h+"]
zone_ranges = [(0,12), (12,24), (24,48), (48,96), (96,9999)]
for zlbl, (zlo, zhi) in zip(zone_labels, zone_ranges):
    mask = (durations_h >= zlo) & (durations_h < zhi)
    n = mask.sum()
    if n == 0:
        continue
    wr = (profits[mask] > 0).sum() / n * 100
    avg_p = profits[mask].mean() * 100
    print(f"  {zlbl:>10}: n={n:>5}, WR={wr:>5.1f}%, AvgProfit={avg_p:>+6.2f}%")
