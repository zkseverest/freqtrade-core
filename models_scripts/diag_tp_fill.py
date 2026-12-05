"""Диагностика раннего выхода: тейк ДЕТЕКТИРУЕТСЯ по экстремуму бара, а ИСПОЛНЯЕТСЯ по закрытию.

Гипотеза (из кода `custom_exit`):

    last = df.iloc[-1]
    if not trade.is_short and float(last["high"]) >= info["tp_price"]:
        return "tp_long"

Условие проверяется по `high`/`low` бара, то есть по внутрибарному экстремуму. Но `custom_exit`
не задаёт цену — freqtrade закрывает сделку по цене закрытия сигнальной свечи. Если цена
коснулась цели внутри бара и вернулась, фактический выход происходит там, где бар закрылся,
и часть пути до цели теряется. Именно это объясняет измеренный зазор: полного ATR-тейка
достигли 4 сделки из 41, а тег тейка стоял у 14, фактическое отношение среднего выигрыша
к среднему проигрышу 1.53 против номинального RR 2.5.

Что делает скрипт:
  1) для каждой сделки восстанавливает сигнальный бар (бар перед `open_date`) и ATR14 на нём;
  2) ВАЛИДИРУЕТ восстановление, сверяя расчётный стоп с `initial_stop_loss_abs` из записи
     сделки — если сходится, значит tp_price восстановлен верно тем же способом;
  3) сравнивает фактическую цену выхода с ценой тейка по сделкам с тегом тейка;
  4) считает, каким был бы PF и профит, если бы исполнение шло ПО ЦЕНЕ ТЕЙКА.

Запуск: CELL_ZIP=<архив> python3 /freqtrade/user_data/models/diag_tp_fill.py
"""
from __future__ import annotations

import json
import os
import sys
import warnings
import zipfile

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eth_clong_tree as T  # noqa: E402

ZIP = os.environ["CELL_ZIP"]
SL_MULT, TP_MULT = 1.5, 3.75


def load_trades(path: str) -> pd.DataFrame:
    zf = zipfile.ZipFile(path)
    res = [n for n in zf.namelist()
           if n.endswith(".json") and "config" not in n and "market_change" not in n]
    d = json.loads(zf.read(res[0]))
    k = list(d["strategy"].keys())[0]
    tr = pd.DataFrame(d["strategy"][k]["trades"])
    tr["open_date"] = pd.to_datetime(tr["open_date"], utc=True)
    tr["close_date"] = pd.to_datetime(tr["close_date"], utc=True)
    cfgn = [n for n in zf.namelist() if "config" in n]
    bot = json.loads(zf.read(cfgn[0])).get("bot_name", "?") if cfgn else "?"
    return bot, tr


def main() -> None:
    bot, tr = load_trades(ZIP)
    df = pd.read_feather(T.DATA)
    df.index = pd.DatetimeIndex(df["date"])
    atr = T.atr_wilder(df)

    # Барьеры движок ставит в `confirm_trade_entry` от ФАКТИЧЕСКОЙ цены входа (`rate`),
    # с ATR последней проанализированной свечи = бар перед баром входа:
    #   sl = open_rate ∓ 1.5·ATR, tp = open_rate ± 3.75·ATR
    # (первая версия скрипта брала базой close сигнального бара — расхождение 2%, отсюда
    #  провал валидации; поле для сверки тоже было не то: `initial_stop_loss_abs` хранит
    #  fallback-стоп конфига −10%/плечо = 3.33%, а ATR-стоп живёт в `stop_loss_abs`.)
    sig_time = tr["open_date"] - pd.Timedelta(hours=1)
    sig_atr = atr.reindex(sig_time).to_numpy(float)
    is_short = tr["is_short"].to_numpy(bool)
    open_rate_ = tr["open_rate"].to_numpy(float)

    sl_calc = np.where(is_short, open_rate_ + SL_MULT * sig_atr, open_rate_ - SL_MULT * sig_atr)
    tp_calc = np.where(is_short, open_rate_ - TP_MULT * sig_atr, open_rate_ + TP_MULT * sig_atr)

    # ── валидация восстановления по стопу из записи сделки ──
    sl_rec = tr["stop_loss_abs"].to_numpy(float)
    err = np.abs(sl_calc - sl_rec) / sl_rec * 100
    ok = np.isfinite(err) & (err < 0.05)
    print(f"архив: {bot}, сделок {len(tr)}")
    print(f"ВАЛИДАЦИЯ восстановления: стоп совпал с записью у {int(ok.sum())}/{len(tr)} сделок "
          f"(медианная ошибка {np.nanmedian(err):.4f}%)")
    if ok.sum() < len(tr) * 0.9:
        print("  ⚠️ восстановление ненадёжно — дальнейшие числа не использовать")

    tag = tr["exit_reason"].to_numpy()
    is_tp = np.isin(tag, ["tp_long", "tp_short"])
    close_rate = tr["close_rate"].to_numpy(float)
    open_rate = tr["open_rate"].to_numpy(float)
    risk = SL_MULT * sig_atr

    r_fact = np.where(is_short, open_rate - close_rate, close_rate - open_rate) / risk
    r_at_tp = np.where(is_short, open_rate - tp_calc, tp_calc - open_rate) / risk

    print(f"\n=== СДЕЛКИ С ТЕГОМ ТЕЙКА ({int(is_tp.sum())}) ===")
    print(f"  фактический R: медиана {np.nanmedian(r_fact[is_tp]):+.2f}, "
          f"средн {np.nanmean(r_fact[is_tp]):+.2f}")
    print(f"  R при исполнении ПО ЦЕНЕ ТЕЙКА: медиана {np.nanmedian(r_at_tp[is_tp]):+.2f}, "
          f"средн {np.nanmean(r_at_tp[is_tp]):+.2f}")
    lost = r_at_tp[is_tp] - r_fact[is_tp]
    print(f"  ПОТЕРЯ на исполнении: медиана {np.nanmedian(lost):+.2f} R, "
          f"средн {np.nanmean(lost):+.2f} R на сделку")
    reached = int((r_fact[is_tp] >= TP_MULT / SL_MULT - 0.05).sum())
    print(f"  фактически дошли до полного тейка: {reached} из {int(is_tp.sum())}")

    # ── пересчёт денег: что было бы при исполнении по цене тейка ──
    pr = tr["profit_ratio"].to_numpy(float)
    lev = tr["leverage"].to_numpy(float)
    # доля хода цены = profit_ratio / leverage; заменяем её для tp-сделок на ход до цели
    move_fact = pr / lev
    move_tp = np.where(is_short, (open_rate - tp_calc) / open_rate,
                       (tp_calc - open_rate) / open_rate)
    move_new = np.where(is_tp, move_tp, move_fact)
    pr_new = move_new * lev
    stake = tr["stake_amount"].to_numpy(float)

    def pf_of(ratios):
        pa = ratios * stake
        w, l = pa[pa > 0].sum(), -pa[pa < 0].sum()
        return (w / l) if l > 0 else np.inf, pa.sum()

    pf0, abs0 = pf_of(pr)
    pf1, abs1 = pf_of(pr_new)
    print(f"\n=== ЭФФЕКТ ИСПРАВЛЕНИЯ (гипотетический, при исполнении по цене тейка) ===")
    print(f"  PF: {pf0:.2f} → {pf1:.2f}   ({pf1 - pf0:+.2f})")
    print(f"  сумма profit_abs: {abs0:+.2f} → {abs1:+.2f}   ({abs1 - abs0:+.2f})")
    print("  ⚠️ верхняя оценка: предполагает, что лимитный ордер по цене тейка исполнился бы "
          "в том же баре (бар его коснулся, но проскальзывание/очередь не моделируются)")


if __name__ == "__main__":
    main()
