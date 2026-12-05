#!/usr/bin/env python3
"""
Скрипт для анализа количества одновременно открытых позиций в бэктесте.
Анализирует файл результатов бэктеста и выводит статистику по открытым позициям.
"""
import json
import zipfile
from datetime import datetime, timedelta
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def analyze_concurrent_trades(zip_path: str) -> Dict[int, Dict]:
    """
    Анализирует количество одновременно открытых позиций.
    
    Args:
        zip_path: Путь к zip-файлу с результатами бэктеста
        
    Returns:
        Словарь с статистикой по количеству открытых позиций
    """
    with zipfile.ZipFile(zip_path, 'r') as z:
        # Ищем JSON файл с метаданными
        files = z.namelist()
        json_file = None
        for f in files:
            if f.endswith('.json') and 'backtest' in f.lower() and '_config' not in f:
                json_file = f
                break
        
        if not json_file:
            print("Не найден JSON файл с результатами")
            return {}
        
        # Читаем данные
        with z.open(json_file) as f:
            data = json.load(f)
    
    # Структура данных: data['strategy']['StrategyName']['trades']
    strategy_data = data.get('strategy', {})
    
    # Берем первую стратегию
    if not strategy_data:
        print("Нет данных о стратегии")
        return {}
    
    # Получаем список сделок первой стратегии
    strat_name = list(strategy_data.keys())[0]
    trades = strategy_data[strat_name].get('trades', [])
    
    if not trades:
        print("Нет данных о сделках")
        return {}
    
    print(f"Всего сделок: {len(trades)}")
    
    # Сортируем сделки по времени открытия
    trades.sort(key=lambda x: x.get('open_date', ''))
    
    # События: (время, +1/-1)
    events: List[Tuple[datetime, int]] = []
    
    for trade in trades:
        open_date = trade.get('open_date', '')
        close_date = trade.get('close_date')
        
        if open_date:
            # Обрабатываем различные форматы даты
            try:
                open_dt = datetime.fromisoformat(open_date.replace('Z', '+00:00').replace(' ', 'T'))
                events.append((open_dt, 1))
            except:
                pass
        
        if close_date:
            try:
                close_dt = datetime.fromisoformat(close_date.replace('Z', '+00:00').replace(' ', 'T'))
                events.append((close_dt, -1))
            except:
                pass
        else:
            # Сделка всё ещё открыта - добавляем событие на конец периода
            pass
    
    # Сортируем события по времени
    events.sort(key=lambda x: x[0])
    
    if not events:
        print("Нет событий для анализа")
        return {}
    
    # Подсчитываем количество открытых позиций после каждого события
    # Группируем по периодам (4 часа = 1 свеча)
    concurrent_counts: Dict[int, int] = defaultdict(int)
    
    current_open = 0
    
    for time, change in events:
        current_open += change
        
        if current_open > 0:
            # Округляем до 4-часовых периодов для упрощения
            # Каждое событие = переход, считаем примерно
            concurrent_counts[current_open] += 1
    
    # Группируем по количеству открытых позиций
    result: Dict[int, Dict] = {}
    
    for num_trades, count in sorted(concurrent_counts.items()):
        # Приблизительное время в 4h свечах
        periods_4h = count
        days_count = periods_4h / 6  # 6 свечей в день (4h)
        
        result[num_trades] = {
            'count': count,
            'periods_4h': periods_4h,
            'days_approx': round(days_count, 1)
        }
    
    return result


def print_table(result: Dict[int, Dict], max_trades: int = 16):
    """Выводит результаты в виде таблицы."""
    print("\n" + "="*80)
    print("СТАТИСТИКА ОДНОВРЕМЕННО ОТКРЫТЫХ ПОЗИЦИЙ")
    print("="*80)
    print(f"\n{'Кол-во открытых':<20} {'Кол-во переходов':<20} {'Примерно дней':<20}")
    print("-"*60)
    
    total_transitions = 0
    for num in sorted(result.keys(), reverse=True):
        data = result[num]
        print(f"{num:<20} {data['count']:<20} {data['days_approx']:<20}")
        total_transitions += data['count']
    
    print("-"*60)
    print(f"{'Итого переходов:':<20} {total_transitions}")
    print()
    
    # Дополнительная статистика
    if result:
        max_open = max(result.keys())
        max_count = result[max_open]['count']
        
        print("\n" + "="*80)
        print("КЛЮЧЕВЫЕ МЕТРИКИ")
        print("="*80)
        print(f"Максимум одновременно открытых позиций: {max_open}")
        print(f"Максимум достигнут {max_count} раз (примерно {round(max_count*4/24, 1)} дней)")
        print()


if __name__ == '__main__':
    import sys
    
    # Путь к файлу по умолчанию
    default_path = 'user_data/backtest_results/backtest-result-2026-02-26_11-48-18.zip'
    
    if len(sys.argv) > 1:
        zip_path = sys.argv[1]
    else:
        zip_path = default_path
    
    if not Path(zip_path).exists():
        print(f"Файл не найден: {zip_path}")
        print("Использование: python3 analyze_concurrent_trades.py <путь_к_zip>")
        sys.exit(1)
    
    print(f"Анализ файла: {zip_path}")
    result = analyze_concurrent_trades(zip_path)
    
    if result:
        print_table(result)
    else:
        print("Нет данных для анализа")
