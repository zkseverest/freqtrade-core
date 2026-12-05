"""Проверка правок 18.09.2026 в линии PPR: временные ключи и чтение ставки финансирования.

Запуск в контейнере freqtrade: python3 /w/test_patch.py (каталог со стратегиями — в PYTHONPATH).
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

sys.path.insert(0, "/w/all")

from PPRFreqAI_1h_ATR import PPRFreqAI_1h_ATR  # noqa: E402
from PPRFreqAI_1h_ATR_v18 import PPRFreqAI_1h_ATR_v18  # noqa: E402

OK, FAIL = "OK  ", "СБОЙ"
res: list[tuple[str, bool]] = []


class _DP:
    """Заглушка провайдера данных: одна свеча с нужными полями."""

    def __init__(self, low: float, high: float, close: float) -> None:
        self._df = pd.DataFrame([{ "close": close, "prev_low": low, "prev_high": high}])

    def get_analyzed_dataframe(self, pair: str, timeframe: str):
        return self._df, None


def make_strategy() -> PPRFreqAI_1h_ATR:
    """Экземпляр стратегии без запуска freqtrade: только нужные поля."""
    s = PPRFreqAI_1h_ATR.__new__(PPRFreqAI_1h_ATR)
    s.trade_data = {}
    s.config = {}
    s.dp = _DP(low=100.0, high=110.0, close=105.0)
    return s


class _Trade:
    def __init__(self, tid: int, is_short: bool, open_date):
        self.id = tid
        self.is_short = is_short
        self.open_date_utc = open_date


# ── 1. При новом входе старые временные ключи той же пары/стороны удаляются ──
s = make_strategy()
t0 = datetime(2026, 9, 18, 10, 0, tzinfo=timezone.utc)
s.trade_data[f"BTC/USDT:USDT_long_{t0.timestamp()}"] = {"sl_price": 1.0, "tp_price": 2.0,
                                                        "entry_price": 1.5, "risk": 0.5,
                                                        "side": "long", "entry_time": None}
t1 = t0 + timedelta(hours=5)
s.confirm_trade_entry("BTC/USDT:USDT", "limit", 1.0, 105.0, "GTC", t1, None, "long")
keys = [k for k in s.trade_data if isinstance(k, str)]
res.append(("старый временный ключ удалён при новом входе", len(keys) == 1 and str(t1.timestamp()) in keys[0]))

# ── 2. order_filled берёт свежий ключ (и с ним правильные стоп/тейк) ──
s = make_strategy()
s.trade_data[f"BTC/USDT:USDT_long_{t0.timestamp()}"] = {"sl_price": 1.0, "tp_price": 2.0,
                                                        "entry_price": 1.5, "risk": 0.5,
                                                        "side": "long", "entry_time": None}
s.confirm_trade_entry("BTC/USDT:USDT", "limit", 1.0, 105.0, "GTC", t1, None, "long")
# стоп из заглушки: prev_low 100 × (1 − 0.001) = 99.9; тейк = 105 + 2 × (105 − 99.9) = 115.2
s.order_filled("BTC/USDT:USDT", _Trade(7, False, t1), None, t1)
info = s.trade_data.get(7, {})
res.append(("order_filled взял свежий сигнал", round(info.get("sl_price", 0), 3) == 99.9
            and round(info.get("tp_price", 0), 2) == 115.20))
res.append(("временные ключи после исполнения убраны",
            not [k for k in s.trade_data if isinstance(k, str)]))

# ── 3. Проверка на старом поведении: без правки был бы взят ПЕРВЫЙ (устаревший) ключ ──
res.append(("стоп не взят от устаревшего сигнала", info.get("sl_price") != 1.0))

# ── 4. Чтение ставки финансирования в обоих форматах ──
import PPRFreqAI_1h_ATR_v18 as v18mod  # noqa: E402

tmp = "/tmp/fut_test"
import os  # noqa: E402

os.makedirs(f"{tmp}/futures", exist_ok=True)
v18mod.FUT_DATA_DIR = f"{tmp}/futures"
dates = pd.date_range("2026-09-01", periods=3, freq="8h", tz="UTC")
pd.DataFrame({"date": dates, "funding_rate": [0.0001, -0.0002, 0.00005]}).to_feather(
    f"{tmp}/futures/TEST_USDT_USDT-1h-funding_rate.feather")
new = PPRFreqAI_1h_ATR_v18._load_fut_aux("TEST/USDT:USDT", "funding_rate")
res.append(("новый формат: колонка приведена к `open`", "open" in new.columns and len(new) == 3
            and abs(new["open"].iloc[0] - 0.0001) < 1e-12))
pd.DataFrame({"date": dates, "open": [0.0001, -0.0002, 0.00005], "high": 0.0, "low": 0.0,
              "close": 0.0, "volume": 0.0}).to_feather(
    f"{tmp}/futures/OLD_USDT_USDT-1h-funding_rate.feather")
old = PPRFreqAI_1h_ATR_v18._load_fut_aux("OLD/USDT:USDT", "funding_rate")
res.append(("старый формат читается как прежде", "open" in old.columns
            and abs(old["open"].iloc[1] + 0.0002) < 1e-12))
# свечи (kind=futures) не трогаем
pd.DataFrame({"date": dates, "open": [1.0, 2.0, 3.0], "high": 0.0, "low": 0.0, "close": 0.0,
              "volume": 0.0}).to_feather(f"{tmp}/futures/C_USDT_USDT-1h-futures.feather")
c = PPRFreqAI_1h_ATR_v18._load_fut_aux("C/USDT:USDT", "futures")
res.append(("свечи читаются без изменений", list(c.columns)[:2] == ["date", "open"]))


# ── 5. Восстановление стопа и тейка после рестарта (durable-фикс #32) ──────────
import PPRFreqAI_1h_ATR as base  # noqa: E402


class _OpenTrade:
    """Сделка из БД: структурный стоп в stop_loss, статический 1 % в initial_stop_loss."""

    def __init__(self, tid, pair, is_short, open_rate, structural, static_1pct, opened):
        self.id, self.pair, self.is_short = tid, pair, is_short
        self.open_rate = open_rate
        self.stop_loss = structural
        self.initial_stop_loss = static_1pct
        self.open_date_utc = opened


class _TradeStub:
    trades: list = []

    @classmethod
    def get_open_trades(cls):
        return cls.trades


base.Trade = _TradeStub  # подменяем доступ к БД

# лонг: вход 100, структурный стоп 97 (риск 3 %), статический стоп 99 (1 %)
s = make_strategy()
_TradeStub.trades = [_OpenTrade(11, "BTC/USDT:USDT", False, 100.0, 97.0, 99.0, t1)]
s.bot_loop_start(t1 + timedelta(hours=1))
info = s.trade_data.get(11, {})
res.append(("после рестарта стоп = структурный (97), а не статический (99)",
            round(info.get("sl_price", 0), 2) == 97.00))
res.append(("после рестарта тейк = 2R от структурного (106), а не от 1 % (102)",
            round(info.get("tp_price", 0), 2) == 106.00))

# шорт: вход 100, структурный стоп 103, статический 101 → тейк 94
s = make_strategy()
_TradeStub.trades = [_OpenTrade(12, "ETH/USDT:USDT", True, 100.0, 103.0, 101.0, t1)]
s.bot_loop_start(t1 + timedelta(hours=1))
info = s.trade_data.get(12, {})
res.append(("шорт: стоп 103, тейк 94",
            round(info.get("sl_price", 0), 2) == 103.00 and round(info.get("tp_price", 0), 2) == 94.00))

# запасной путь: если структурный стоп не выставлен, берём статический
s = make_strategy()
tr = _OpenTrade(13, "XRP/USDT:USDT", False, 100.0, 0.0, 99.0, t1)
_TradeStub.trades = [tr]
s.bot_loop_start(t1 + timedelta(hours=1))
info = s.trade_data.get(13, {})
res.append(("если структурного стопа нет — берётся статический (99)",
            round(info.get("sl_price", 0), 2) == 99.00))

# повторный вызов не перезаписывает уже восстановленные данные
_TradeStub.trades = []
print()
for name, ok in res:
    print(f"{OK if ok else FAIL}  {name}")
print()
print("ИТОГ (все проверки):", "пройдены" if all(o for _, o in res) else "ЕСТЬ СБОИ")
sys.exit(0 if all(o for _, o in res) else 1)
