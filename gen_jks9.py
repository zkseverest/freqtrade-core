"""Генерация конфигов серии jks9 (OOS-панель 2022/2023/2025 × 24 пары), журнал JKS §11.

Один конфиг = один прогон по ВСЕМ парам whitelist (max_open_trades = число пар, стейк 1000,
кошелёк 100000 → пары независимы, PnL сопоставим с прежними однопарными прогонами).

Блоки:
  A (ядро, пре-регистрированные кандидаты): режим {sl, ns} × порог {2.0, 2.5, 3.0}
      × стоп {f1.0, f1.5, f2.0, a1.0, a1.5, a2.0} × фильтр {nf, htf}                     = 72
  B (расширение порога): режим 2 × порог {1.5, 3.5, 4.0} × стоп {f1.5, a1.5} × фильтр 2  = 24
  C (расширение стопа): режим 2 × порог 2.5 × стоп {f2.5, f3.0, f4.0, f5.0, a2.5, a3.0} × 2 = 24
  D (дополнительные оси на 4 якорях): tp_frac 0.7/1.0, кап потенциала 6/4, фильтр m15(+htf),
      тайм-барьер 12/48 ч, вход рынком, ATR-ранг ≤ 0.67 (оси «только лонг/шорт» исключены
      по указанию пользователя 2026-09-11)                                              = 36
Имена: <режим>_t<порог>_<стоп>_<фильтр>[_<ось>].
Пары (28, решение пользователя 2026-09-11): ликвидные USDT-M перпы Binance, листинг до 2022
(полный 2022 год в данных), без переименованных/делистнутых (MATIC→POL, FTM→S, EOS).
"""
import json
import os
import shutil

SRC = "/root/freqtrade-ai/configs/jks/ETH_15m.json"
DST = "/root/freqtrade-ai/configs/jks9"
PAIRS = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE", "DOT", "AVAX", "LINK", "LTC", "BCH",
         "ATOM", "NEAR", "UNI", "AAVE", "FIL", "TRX", "ETC", "XLM", "ALGO", "SAND", "MANA",
         "THETA", "XTZ", "VET", "ZEC", "HBAR"]

BASE = {"target_mode": "nearest_alive", "tp_rule": "frac_or_free", "tp_frac": 0.5,
        "trailing_pct": 0.0, "levels_cache_dir": "/freqtrade/user_data/jks_cache"}
MODE = {
    "sl": {"require_stop_level": True, "risk_min_pct": 1.5, "risk_max_pct": 5.0},
    "ns": {"require_stop_level": False},
}
FILT = {"nf": "", "htf": "htf", "m15": "m15", "m15htf": "m15+htf"}


def stop_cfg(mode: str, stop: str) -> dict:
    """Стоп по коду: f<pct> = фикс. (sl: уровень с капом, ns: ровно кап); a<k> = k×ATR14, кап 5%."""
    kind, val = stop[0], float(stop[1:])
    if kind == "f":
        return {"stop_mode": "level" if mode == "sl" else "fixed", "max_stop_pct": val}
    return {"stop_mode": "atr", "stop_atr_mult": val, "max_stop_pct": 5.0}


def cfg(mode: str, thr: float, stop: str, filt: str, extra: dict | None = None) -> dict:
    """Секция jks одного конфига."""
    j = {**BASE, **MODE[mode], **stop_cfg(mode, stop), "min_potential_pct": thr,
         "trend_filter": FILT[filt]}
    if extra:
        j.update(extra)
    return j


blocks: dict[str, dict[str, dict]] = {"A": {}, "B": {}, "C": {}, "D": {}}
for mode in ("sl", "ns"):
    for thr in (2.0, 2.5, 3.0):
        for stop in ("f1.0", "f1.5", "f2.0", "a1.0", "a1.5", "a2.0"):
            for filt in ("nf", "htf"):
                blocks["A"][f"{mode}_t{thr}_{stop}_{filt}"] = cfg(mode, thr, stop, filt)
    for thr in (1.5, 3.5, 4.0):
        for stop in ("f1.5", "a1.5"):
            for filt in ("nf", "htf"):
                blocks["B"][f"{mode}_t{thr}_{stop}_{filt}"] = cfg(mode, thr, stop, filt)
    for stop in ("f2.5", "f3.0", "f4.0", "f5.0", "a2.5", "a3.0"):
        for filt in ("nf", "htf"):
            blocks["C"][f"{mode}_t2.5_{stop}_{filt}"] = cfg(mode, 2.5, stop, filt)

ANCHORS = [("ns", 2.5, "a1.5", "nf"), ("ns", 2.5, "f1.5", "htf"),
           ("sl", 2.5, "f1.5", "htf"), ("sl", 2.5, "f1.5", "m15")]
AXES = {
    "tp07": {"tp_frac": 0.7}, "tp10": {"tp_frac": 1.0},
    "pmax6": {"max_potential_pct": 6.0}, "pmax4": {"max_potential_pct": 4.0},
    "mth12": {"max_trade_hours": 12}, "mth48": {"max_trade_hours": 48},
    "mkt": {"entry_mode": "market"}, "atr67": {"atr_max_rank": 0.67},
}
for mode, thr, stop, filt in ANCHORS:
    # Базовый прогон якоря: три якоря попадают в блок A (фильтры nf/htf), а якорь с
    # фильтром m15 в A не попадает — добавляем его базу сюда, иначе оси блока D не с чем
    # сравнивать (найдено при запуске 2026-09-14).
    base_name = f"{mode}_t{thr}_{stop}_{filt}"
    if filt not in ("nf", "htf"):
        blocks["D"][base_name] = cfg(mode, thr, stop, filt)
    for ax, extra in AXES.items():
        blocks["D"][f"{base_name}_{ax}"] = cfg(mode, thr, stop, filt, extra)
    # добавление фильтра m15 к якорю (для якоря с m15 — добавление htf)
    add = "m15htf" if filt in ("htf", "m15") else "m15"
    blocks["D"][f"{base_name}_+{add}"] = cfg(mode, thr, stop, add)

src = json.load(open(SRC))
src["exchange"]["pair_whitelist"] = [f"{p}/USDT:USDT" for p in PAIRS]
src["max_open_trades"] = len(PAIRS)
src["dry_run_wallet"] = 100000
total = 0
if os.path.isdir(DST):                      # перегенерация: старые конфиги удаляются
    shutil.rmtree(DST)
for bl, runs in blocks.items():
    os.makedirs(f"{DST}/{bl}", exist_ok=True)
    for name, j in runs.items():
        c = json.loads(json.dumps(src))
        c["jks"] = j
        json.dump(c, open(f"{DST}/{bl}/{name}.json", "w"), indent=1)
    print(f"блок {bl}: {len(runs)} конфигов")
    total += len(runs)
print(f"всего конфигов: {total}; прогонов на 3 года: {total * 3}; пар: {len(PAIRS)}")
