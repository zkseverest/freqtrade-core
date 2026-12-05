#!/usr/bin/env python3
"""
Диаграмма Риск-Профит:
- Профиты: диапазоны 1% (0-1%, 1-2%, 2-3%, и т.д.)
- Убытки: сдвинуты ВЛЕВО так, чтобы убыток 1% = профит 2%
- Обе диаграммы на одном графике для наглядного сравнения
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

trades = data['strategy']['OutsideBarStrategy_v2_ADX']['trades']
df = pd.DataFrame(trades)
df['profit_pct'] = df['profit_ratio'] * 100

# Определяем стопы
stop_reasons = ['stop_loss_long', 'stop_loss_short', 'stop_loss']

# ============================================================================
# 1. ПОДГОТОВКА ДАННЫХ ДЛЯ ПРОФИТНЫХ СДЕЛОК
# ============================================================================

profit_trades = df[df['profit_pct'] > 0].copy()
loss_trades = df[df['exit_reason'].isin(stop_reasons)].copy()
loss_trades['loss_abs_pct'] = loss_trades['profit_pct'].abs()

print(f"Профитных сделок: {len(profit_trades)}")
print(f"Убыточных сделок на стопе: {len(loss_trades)}\n")

# Диапазоны профита: 0-1%, 1-2%, 2-3%, и т.д. до 25%
profit_bins = np.arange(0, 26, 1)
profit_labels = [f"{profit_bins[i]}-{profit_bins[i+1]}%" for i in range(len(profit_bins)-1)]

profit_trades['profit_range'] = pd.cut(profit_trades['profit_pct'],
                                        bins=profit_bins,
                                        labels=profit_labels,
                                        right=False)

profit_distribution = profit_trades['profit_range'].value_counts().sort_index()

# Заполняем нулями для пустых диапазонов
for label in profit_labels:
    if label not in profit_distribution.index:
        profit_distribution[label] = 0

profit_distribution = profit_distribution.reindex(profit_labels, fill_value=0)

print("ПРОФИТНЫЕ СДЕЛКИ (шаг 1%):")
for label, count in profit_distribution.items():
    if count > 0:
        pct = count / len(profit_trades) * 100
        print(f"  {label:8s}: {int(count):3d} ({pct:5.1f}%)")
print()

# ============================================================================
# 2. ПОДГОТОВКА ДАННЫХ ДЛЯ УБЫТОЧНЫХ СДЕЛОК
# ============================================================================

# Диапазоны убытка с шагом 0.5% (так как стопы обычно меньше)
loss_bins = np.arange(0, 10.5, 0.5)
loss_labels = [f"{loss_bins[i]:.1f}-{loss_bins[i+1]:.1f}%" for i in range(len(loss_bins)-1)]

loss_trades['loss_range'] = pd.cut(loss_trades['loss_abs_pct'],
                                    bins=loss_bins,
                                    labels=loss_labels,
                                    right=False)

loss_distribution = loss_trades['loss_range'].value_counts().sort_index()

# Заполняем нулями
for label in loss_labels:
    if label not in loss_distribution.index:
        loss_distribution[label] = 0

loss_distribution = loss_distribution.reindex(loss_labels, fill_value=0)

print("УБЫТОЧНЫЕ СДЕЛКИ (по величине убытка):")
for label, count in loss_distribution.items():
    if count > 0:
        pct = count / len(loss_trades) * 100
        print(f"  {label:8s}: {int(count):3d} ({pct:5.1f}%)")
print()

# ============================================================================
# 3. СОЗДАНИЕ ЕДИНОЙ ДИАГРАММЫ С НАЛОЖЕНИЕМ
# ============================================================================

fig, ax = plt.subplots(figsize=(18, 8))

# Ось X будет соответствовать профитам (0-25%)
# Профиты на своих позициях
x_profit = np.arange(len(profit_distribution))

# Убытки сдвинуты влево: убыток N% → позиция профита 2N%
# Значит убыток 1% находится на позиции где профит 2%
# Убыток 0.5% находится на позиции где профит 1%

# Создаём данные для убытков на сдвинутых позициях
shifted_loss_bars = []  # (x_pos, value, label)

for i, loss_label in enumerate(loss_distribution.index):
    loss_count = loss_distribution.iloc[i]
    if loss_count > 0:
        loss_range_start = float(loss_label.split('-')[0])

        # Позиция на оси профитов: убыток * 2
        profit_equivalent = loss_range_start * 2

        # Найти соответствующий x индекс
        x_pos = None
        for j, profit_label in enumerate(profit_labels):
            profit_range_start = float(profit_label.split('-')[0])
            profit_range_end = float(profit_label.split('-')[1].rstrip('%'))

            if profit_range_start <= profit_equivalent < profit_range_end:
                x_pos = j
                break

        if x_pos is not None:
            shifted_loss_bars.append((x_pos, loss_count, loss_label))

# Рисуем профиты
bars_profit = ax.bar(x_profit, profit_distribution.values,
                     color='#51cf66', edgecolor='black', linewidth=1.5,
                     width=0.6, alpha=0.85, label='Профитные сделки')

# Рисуем убытки (сдвинуты)
if shifted_loss_bars:
    x_loss = [bar[0] for bar in shifted_loss_bars]
    values_loss = [bar[1] for bar in shifted_loss_bars]

    # Рисуем убытки с отрицательным смещением (чтобы показать вниз)
    bars_loss = ax.bar([x - 0.35 for x in x_loss], [-v for v in values_loss],
                       color='#ff6b6b', edgecolor='black', linewidth=1.5,
                       width=0.35, alpha=0.85, label='Убыточные сделки (сдвинуто)')

# Настройка осей
ax.set_xlabel('Диапазон профита / убытка (%)', fontweight='bold', fontsize=13)
ax.set_ylabel('Количество сделок', fontweight='bold', fontsize=13)
ax.set_title('РИСК-ПРОФИТ: Профиты (вверх) vs Убытки (вниз, сдвинуто на соотношение 1:2)',
             fontweight='bold', fontsize=15, pad=20)

# Установка меток на оси X
ax.set_xticks(x_profit)
ax.set_xticklabels(profit_labels, rotation=45, ha='right', fontsize=10)

# Горизонтальная линия в ноль
ax.axhline(y=0, color='black', linestyle='-', linewidth=2)
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Добавляем значения на бары профитов
for bar in bars_profit:
    height = bar.get_height()
    if height > 0:
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(height)}',
               ha='center', va='bottom', fontweight='bold', fontsize=9)

# Добавляем значения на бары убытков
if shifted_loss_bars:
    for x_pos, loss_count, loss_label in shifted_loss_bars:
        ax.text(x_pos - 0.35, -loss_count/2,
               f'{int(loss_count)}\n{loss_label}',
               ha='center', va='center', fontweight='bold', fontsize=8,
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

# Добавляем объяснение соотношения
explanation = (
    "СООТНОШЕНИЕ РИСК × 2 = НАГРАДА:\n"
    "• Убыток 0.5% → Профит 1%\n"
    "• Убыток 1% → Профит 2%\n"
    "• Убыток 1.5% → Профит 3%\n"
    "• Убыток 2% → Профит 4%\n"
    "и т.д."
)

ax.text(0.98, 0.97, explanation, transform=ax.transAxes,
        fontsize=10, verticalalignment='top', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9, pad=1),
        family='monospace', fontweight='bold')

ax.legend(loc='upper left', fontsize=12, framealpha=0.95)

plt.tight_layout()
plt.savefig('/home/dev/trade/risk_reward_final.png', dpi=300, bbox_inches='tight')
print("✅ Диаграмма сохранена: /home/dev/trade/risk_reward_final.png\n")

# ============================================================================
# 4. АНАЛИЗ ПОКРЫТИЯ
# ============================================================================

print("="*80)
print("📊 АНАЛИЗ: ПОКРЫВАЮТСЯ ЛИ УБЫТКИ ПРИБЫЛЬЮ?")
print("="*80)
print()

total_coverage = 0
count_pairs = 0

for loss_label in loss_distribution.index:
    loss_count = loss_distribution[loss_label]
    if loss_count == 0:
        continue

    loss_range_start = float(loss_label.split('-')[0])
    profit_equivalent = loss_range_start * 2

    # Найти соответствующий диапазон профита
    expected_profit_label = None
    for profit_label in profit_labels:
        profit_range_start = float(profit_label.split('-')[0])
        profit_range_end = float(profit_label.split('-')[1].rstrip('%'))

        if profit_range_start <= profit_equivalent < profit_range_end:
            expected_profit_label = profit_label
            break

    if expected_profit_label:
        expected_profit_count = profit_distribution[expected_profit_label]
        coverage = (expected_profit_count / loss_count * 100) if loss_count > 0 else 0
        total_coverage += coverage
        count_pairs += 1

        status = "✅" if coverage >= 100 else "⚠️ " if coverage >= 50 else "❌"
        print(f"{status} Убыток {loss_label:8s} ({int(loss_count):3d} сделок) " +
              f"→ Профит {expected_profit_label:8s} ({int(expected_profit_count):3d}) | " +
              f"Покрытие {coverage:6.1f}%")

if count_pairs > 0:
    avg_coverage = total_coverage / count_pairs
    print()
    print(f"СРЕДНЕЕ ПОКРЫТИЕ: {avg_coverage:.1f}%")
    print()

    if avg_coverage >= 100:
        print("✅ ОТЛИЧНО: Убытки полностью покрываются прибылью")
    elif avg_coverage >= 75:
        print("✅ ХОРОШО: Хорошее покрытие — стратегия жизнеспособна")
    elif avg_coverage >= 50:
        print("⚠️  СРЕДНЕЕ: Требуется улучшение фильтров входа")
    else:
        print("❌ ПЛОХОЕ: Убытки не покрываются — нужна переработка")

# ============================================================================
# 5. ВЫВОДЫ
# ============================================================================

print()
print("="*80)
print("🎯 ВЫВОДЫ")
print("="*80)
print()

total_profit = len(profit_trades)
total_loss = len(loss_trades)
ratio = total_profit / total_loss if total_loss > 0 else 0

print(f"Всего профитных сделок: {total_profit}")
print(f"Всего убыточных сделок: {total_loss}")
print(f"Соотношение профит/убыток: {ratio:.2f} (нужно минимум 0.5 для жизнеспособности)")
print()

if ratio >= 0.5:
    print("✅ Соотношение приемлемо")
else:
    print("❌ Соотношение неприемлемо — слишком много убыточных сделок")

print()
print("На диаграмме легко видно:")
print("• ЗЕЛЁНЫЕ столбцы (вверх) = успешные сделки")
print("• КРАСНЫЕ столбцы (вниз) = убыточные сделки")
print("• Если красный столбец выше зелёного на одной позиции → убыток не компенсируется")
print()
