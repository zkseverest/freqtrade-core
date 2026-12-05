#!/usr/bin/env python3
"""
Анализ распределения сделок по профиту и стопам.
Цель: выявить закономерности выносов на стоп.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Загрузка результатов бэктеста
BACKTEST_FILE = Path("/home/dev/trade/user_data/backtest_results/backtest-result-2026-03-02_07-15-33.json")

with open(BACKTEST_FILE) as f:
    data = json.load(f)

# Получить трейды
trades = data['strategy']['OutsideBarStrategy_v2_ADX']['trades']
df = pd.DataFrame(trades)

print(f"📊 Анализ {len(df)} сделок из стратегии OutsideBarStrategy_v2_ADX")
print(f"Период: {df['open_date'].min()} до {df['open_date'].max()}\n")

# ============================================================================
# 1. АНАЛИЗ РАСПРЕДЕЛЕНИЯ ПО ПРОФИТУ
# ============================================================================

# Конвертируем профит в проценты
df['profit_pct'] = df['profit_ratio'] * 100

# Создаём бины для диапазонов профита (от -10% до +10%)
bins = [-100, -5, -3, -2, -1, 0, 1, 2, 3, 5, 100]
labels = ['<-5%', '-5 до -3%', '-3 до -2%', '-2 до -1%', '-1 до 0%',
          '0 до 1%', '1 до 2%', '2 до 3%', '3 до 5%', '>5%']

df['profit_range'] = pd.cut(df['profit_pct'], bins=bins, labels=labels)

profit_dist = df['profit_range'].value_counts().sort_index()
print("РАСПРЕДЕЛЕНИЕ ПО ПРОФИТУ:")
print(profit_dist)
print()

# ============================================================================
# 2. АНАЛИЗ КОНКРЕТНЫХ ТИПОВ ВЫХОДОВ (exit_reason)
# ============================================================================

print("РАСПРЕДЕЛЕНИЕ ПО ТИПАМ ВЫХОДА (exit_reason):")
exit_reason_dist = df['exit_reason'].value_counts()
for reason, count in exit_reason_dist.items():
    pct = count / len(df) * 100
    reason_data = df[df['exit_reason'] == reason]
    avg_profit = reason_data['profit_pct'].mean()
    print(f"  {reason:20s}: {count:3d} сделок ({pct:5.1f}%) | средний профит {avg_profit:7.2f}%")
print()

# ============================================================================
# 3. АНАЛИЗ: ВЫНОСИТ НА СТОП ЧАЩЕ?
# ============================================================================

print("=" * 80)
print("🔍 АНАЛИЗ ЗАКОНОМЕРНОСТИ: НА ЧТО ВЫХОДИМ ЧАЩЕ И С КАКИМ РЕЗУЛЬТАТОМ?")
print("=" * 80)

# Выделяем выходы на стопы
stop_reasons = [r for r in exit_reason_dist.index if 'stop_loss' in str(r).lower()]
tp_reasons = [r for r in exit_reason_dist.index if 'take_profit' in str(r).lower()]

print(f"\nВЫХОДЫ НА СТОПЫ ({len(stop_reasons)} типов):")
stop_trades_total = df[df['exit_reason'].isin(stop_reasons)]
print(f"  Всего сделок на стопе: {len(stop_trades_total)} ({len(stop_trades_total)/len(df)*100:.1f}%)")
print(f"  Средний профит на стопе: {stop_trades_total['profit_pct'].mean():.2f}%")
print(f"  Медиана на стопе: {stop_trades_total['profit_pct'].median():.2f}%")
print(f"  Минимум: {stop_trades_total['profit_pct'].min():.2f}%, Максимум: {stop_trades_total['profit_pct'].max():.2f}%")

print(f"\n  По типам стопов:")
for reason in sorted(stop_reasons):
    reason_data = df[df['exit_reason'] == reason]
    pct = len(reason_data) / len(df) * 100
    avg_profit = reason_data['profit_pct'].mean()
    print(f"    {reason:20s}: {len(reason_data):3d} ({pct:5.1f}%) | средний профит {avg_profit:7.2f}%")

print(f"\nВЫХОДЫ НА ПРОФИТ ({len(tp_reasons)} типов):")
tp_trades_total = df[df['exit_reason'].isin(tp_reasons)]
print(f"  Всего сделок на TP: {len(tp_trades_total)} ({len(tp_trades_total)/len(df)*100:.1f}%)")
print(f"  Средний профит на TP: {tp_trades_total['profit_pct'].mean():.2f}%")
print(f"  Медиана на TP: {tp_trades_total['profit_pct'].median():.2f}%")
print(f"  Минимум: {tp_trades_total['profit_pct'].min():.2f}%, Максимум: {tp_trades_total['profit_pct'].max():.2f}%")

print(f"\n  По типам TP:")
for reason in sorted(tp_reasons):
    reason_data = df[df['exit_reason'] == reason]
    pct = len(reason_data) / len(df) * 100
    avg_profit = reason_data['profit_pct'].mean()
    print(f"    {reason:20s}: {len(reason_data):3d} ({pct:5.1f}%) | средний профит {avg_profit:7.2f}%")

# ============================================================================
# 4. АНАЛИЗ ПО НАПРАВЛЕНИЯМ (ЛОНГ VS ШОРТ) И СТОПАМ
# ============================================================================

print(f"\n{'='*80}")
print("📊 АНАЛИЗ ВЫНОСОВ НА СТОП ПО НАПРАВЛЕНИЯМ (ЛОНГ vs ШОРТ)")
print(f"{'='*80}")

for is_short in [False, True]:
    direction_name = "ШОРТ 📉" if is_short else "ЛОНГ 📈"
    direction_data = df[df['is_short'] == is_short]
    stop_data = direction_data[direction_data['exit_reason'].isin(stop_reasons)]

    print(f"\n{direction_name}: Всего {len(direction_data)} сделок")
    print(f"  Выносов на стоп: {len(stop_data)} ({len(stop_data)/len(direction_data)*100:.1f}%)")
    print(f"  Средний профит при выносе на стоп: {stop_data['profit_pct'].mean():.2f}%")

    # По типам стопов
    for reason in sorted(stop_reasons):
        reason_data = direction_data[direction_data['exit_reason'] == reason]
        if len(reason_data) > 0:
            avg_profit = reason_data['profit_pct'].mean()
            print(f"    {reason:20s}: {len(reason_data):3d} сделок | профит {avg_profit:7.2f}%")

# ============================================================================
# 5. АНАЛИЗ ПО ENTER_TAG (ТИП СИГНАЛА)
# ============================================================================

if 'enter_tag' in df.columns and df['enter_tag'].notna().sum() > 0:
    print(f"\n{'='*80}")
    print("🏷️  АНАЛИЗ ПО ENTER_TAG (ТИП СИГНАЛА)")
    print(f"{'='*80}")

    for tag in df['enter_tag'].dropna().unique():
        tag_data = df[df['enter_tag'] == tag]
        stop_tag_data = tag_data[tag_data['exit_reason'].isin(stop_reasons)]

        if len(tag_data) > 5:  # Только если достаточно сделок
            stop_pct = len(stop_tag_data) / len(tag_data) * 100
            avg_profit = tag_data['profit_pct'].mean()
            print(f"  {str(tag):20s}: {len(tag_data):3d} сделок | {stop_pct:5.1f}% на стопе | профит {avg_profit:7.2f}%")

# ============================================================================
# 6. СОЗДАНИЕ ДИАГРАММ
# ============================================================================

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Анализ распределения сделок OutsideBarStrategy_v2_ADX', fontsize=16, fontweight='bold')

# Диаграмма 1: Распределение по профиту
ax1 = axes[0, 0]
profit_dist.plot(kind='bar', ax=ax1, color='steelblue', edgecolor='black', width=0.8)
ax1.set_title('1️⃣ РАСПРЕДЕЛЕНИЕ СДЕЛОК ПО ДИАПАЗОНАМ ПРОФИТА', fontweight='bold', fontsize=12)
ax1.set_xlabel('Диапазон профита', fontweight='bold')
ax1.set_ylabel('Количество сделок', fontweight='bold')
ax1.grid(axis='y', alpha=0.3, linestyle='--')
for i, v in enumerate(profit_dist.values):
    ax1.text(i, v + 3, str(v), ha='center', fontweight='bold', fontsize=9)
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

# Диаграмма 2: Распределение по exit_reason
ax2 = axes[0, 1]
exit_reason_colors = {}
for i, reason in enumerate(exit_reason_dist.index):
    if 'stop_loss' in str(reason).lower():
        exit_reason_colors[reason] = '#ff6b6b'
    elif 'take_profit' in str(reason).lower():
        exit_reason_colors[reason] = '#51cf66'
    elif 'roi' in str(reason).lower():
        exit_reason_colors[reason] = '#4dabf7'
    else:
        exit_reason_colors[reason] = '#ffd93d'

colors = [exit_reason_colors.get(x, 'gray') for x in exit_reason_dist.index]
exit_reason_dist.plot(kind='barh', ax=ax2, color=colors, edgecolor='black')
ax2.set_title('2️⃣ РАСПРЕДЕЛЕНИЕ ПО ТИПАМ ВЫХОДА (exit_reason)', fontweight='bold', fontsize=12)
ax2.set_xlabel('Количество сделок', fontweight='bold')
ax2.grid(axis='x', alpha=0.3, linestyle='--')
for i, v in enumerate(exit_reason_dist.values):
    pct = v / len(df) * 100
    ax2.text(v + 3, i, f'{v} ({pct:.1f}%)', va='center', fontweight='bold', fontsize=9)

# Диаграмма 3: Профит по типам выхода
ax3 = axes[1, 0]
profit_by_exit = []
for reason in exit_reason_dist.index:
    reason_data = df[df['exit_reason'] == reason]
    avg_profit = reason_data['profit_pct'].mean()
    profit_by_exit.append({'reason': reason, 'avg_profit': avg_profit})

profit_by_exit_df = pd.DataFrame(profit_by_exit).sort_values('avg_profit')
colors_profit = ['#ff6b6b' if x < 0 else '#51cf66' for x in profit_by_exit_df['avg_profit']]
ax3.barh(range(len(profit_by_exit_df)), profit_by_exit_df['avg_profit'], color=colors_profit, edgecolor='black')
ax3.set_yticks(range(len(profit_by_exit_df)))
ax3.set_yticklabels(profit_by_exit_df['reason'], fontsize=9)
ax3.set_title('3️⃣ СРЕДНИЙ ПРОФИТ ПО ТИПАМ ВЫХОДА', fontweight='bold', fontsize=12)
ax3.set_xlabel('Средний профит (%)', fontweight='bold')
ax3.axvline(x=0, color='black', linestyle='--', linewidth=1)
ax3.grid(axis='x', alpha=0.3, linestyle='--')
for i, v in enumerate(profit_by_exit_df['avg_profit']):
    ax3.text(v, i, f' {v:.2f}%', va='center', fontweight='bold', fontsize=9)

# Диаграмма 4: Стопы vs TP по направлениям
ax4 = axes[1, 1]
direction_stats = []
for is_short in [False, True]:
    direction_name = "ШОРТ" if is_short else "ЛОНГ"
    direction_data = df[df['is_short'] == is_short]

    stop_count = len(direction_data[direction_data['exit_reason'].isin(stop_reasons)])
    tp_count = len(direction_data[direction_data['exit_reason'].isin(tp_reasons)])
    other_count = len(direction_data) - stop_count - tp_count

    direction_stats.append({'direction': direction_name, 'Стопы': stop_count, 'Профит': tp_count, 'Прочее': other_count})

direction_stats_df = pd.DataFrame(direction_stats)
x_pos = np.arange(len(direction_stats_df))
width = 0.25

ax4.bar(x_pos - width, direction_stats_df['Стопы'], width, label='Стопы', color='#ff6b6b', edgecolor='black')
ax4.bar(x_pos, direction_stats_df['Профит'], width, label='TP (Профит)', color='#51cf66', edgecolor='black')
ax4.bar(x_pos + width, direction_stats_df['Прочее'], width, label='ROI/Прочее', color='#ffd93d', edgecolor='black')

ax4.set_ylabel('Количество сделок', fontweight='bold')
ax4.set_title('4️⃣ ВЫХОДЫ: СТОПЫ vs TP vs ROI (ПО НАПРАВЛЕНИЯМ)', fontweight='bold', fontsize=12)
ax4.set_xticks(x_pos)
ax4.set_xticklabels(direction_stats_df['direction'], fontweight='bold')
ax4.legend(loc='upper right', fontsize=10)
ax4.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('/home/dev/trade/trade_analysis_distribution.png', dpi=300, bbox_inches='tight')
print("\n✅ Диаграммы сохранены: /home/dev/trade/trade_analysis_distribution.png")

# ============================================================================
# 7. ЭКСПОРТ ДЕТАЛЬНОГО ОТЧЁТА
# ============================================================================

report = []
report.append(f"{'='*80}\n")
report.append(f"ДЕТАЛЬНЫЙ ОТЧЁТ: Анализ {len(df)} сделок\n")
report.append(f"{'='*80}\n\n")
report.append(f"Стратегия: OutsideBarStrategy_v2_ADX\n")
report.append(f"Период: {df['open_date'].min()} до {df['open_date'].max()}\n\n")

report.append(f"{'='*80}\n")
report.append("📊 ОБЩАЯ СТАТИСТИКА:\n")
report.append(f"{'='*80}\n")
report.append(f"  Всего сделок: {len(df)}\n")
report.append(f"  Прибыльных: {len(df[df['profit_ratio'] > 0])} ({len(df[df['profit_ratio'] > 0])/len(df)*100:.1f}%)\n")
report.append(f"  В убыток: {len(df[df['profit_ratio'] < 0])} ({len(df[df['profit_ratio'] < 0])/len(df)*100:.1f}%)\n")
report.append(f"  Средний профит: {df['profit_pct'].mean():.2f}%\n")
report.append(f"  Медиана профита: {df['profit_pct'].median():.2f}%\n")
report.append(f"  Профит фактор: {(df[df['profit_pct'] > 0]['profit_pct'].sum() / abs(df[df['profit_pct'] < 0]['profit_pct'].sum())):.2f}\n\n")

report.append(f"{'='*80}\n")
report.append("🔍 АНАЛИЗ ВЫХОДОВ НА СТОПЫ vs ПРОФИТ:\n")
report.append(f"{'='*80}\n")
report.append(f"  Выходов на СТОПЫ: {len(stop_trades_total)} ({len(stop_trades_total)/len(df)*100:.1f}%)\n")
report.append(f"    → Среднее: {stop_trades_total['profit_pct'].mean():.2f}%\n")
report.append(f"    → Медиана: {stop_trades_total['profit_pct'].median():.2f}%\n\n")

report.append(f"  Выходов на ПРОФИТ (TP): {len(tp_trades_total)} ({len(tp_trades_total)/len(df)*100:.1f}%)\n")
report.append(f"    → Среднее: {tp_trades_total['profit_pct'].mean():.2f}%\n")
report.append(f"    → Медиана: {tp_trades_total['profit_pct'].median():.2f}%\n\n")

report_text = ''.join(report)
print("\n" + report_text)

with open('/home/dev/trade/trade_analysis_report.txt', 'w', encoding='utf-8') as f:
    f.write(report_text)

print("✅ Отчёт сохранён: /home/dev/trade/trade_analysis_report.txt")
