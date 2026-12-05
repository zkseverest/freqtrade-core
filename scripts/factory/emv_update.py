#!/usr/bin/env python3
"""
EmV — обновление CSV детектора провального состояния для live (dry-run) ботов линии MACross XLM.

Что делает (полностью повторяет процедуру, на которой EmV проверен в бэктестах —
`analytics/runs/_xvg_l2_detector_cadence.py --cadence monthly --window expanding`):

  1. Свечи 4h пары читаются из feather (обновляются `download-data` до запуска).
  2. Пул сделок эталонной лайт-конструкции (`trades.jsonl`, kind=lite_ref seed 42 + при наличии
     живые сделки бота-эталона) → разметка H-A `A_d30_pf`: бар помечен «в провале», если сделки,
     ЗАКРЫТЫЕ до этого бара за последние 30 дней (≥2 шт.), дали PF < 1. Метка причинная.
  3. Признак — один: `vol_rank` (перцентиль ATR%-14 в скользящем окне 365 дней, shift внутри
     определения `vol_state.vol_rank`).
  4. Детектор: XGBoost-классификатор, **накопительное окно** (expanding: всё до момента обучения),
     **переобучение 1-го числа каждого месяца**; предсказание — для баров текущего месяца.
     Прогон скрипта ежедневно НЕ меняет каденцию обучения: новые бары получают предсказание
     модели, обученной на последней границе месяца; новое обучение случается само, когда
     очередная граница месяца попадает в диапазон.
  5. Результат — CSV (date, regime_bad_prob) для стратегии (`macross.regime.file`).

Регрессия: `--check <старый CSV>` сверяет пересечение диапазонов бит-в-бит (должно быть 0 расхождений)
— защита от незаметного изменения процедуры.

Запуск (ежедневно по cron, см. `scripts/factory/emv_update.sh`):
    python3 scripts/factory/emv_update.py --out user-data-ai/configs/regime/A_d30_Em_volrank.csv \
        [--check user-data-ai/configs/regime/A_d30_Em_volrank.csv] [--live-db <sqlite> ...]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# Корень проекта: локально `/home/dev/trade`, на VPS-2 (в контейнере) — задаётся TRADE_ROOT.
# Причина: вся счётная нагрузка вынесена на VPS-2, где репозиторий лежит в /root/freqtrade-ai
# и обучение детектора идёт внутри образа freqtrade (xgboost в host-python VPS не установлен).
_ROOT = __import__("os").environ.get("TRADE_ROOT", "/home/dev/trade")
sys.path.insert(0, f"{_ROOT}/user-data-ai/strategies_macross")
sys.path.insert(0, f"{_ROOT}/analytics/runs")
import vol_state  # noqa: E402
from _xvg_l2_screen import make_labels  # noqa: E402  (разметка — единственный источник истины)
from _xvg_l2_detector import PARAMS  # noqa: E402  (гиперпараметры детектора — те же, что в тестах)

from xgboost import XGBClassifier  # noqa: E402

FEATHER = "/home/dev/trade/user-data-ai/data/binance/futures/XLM_USDT_USDT-4h-futures.feather"
TRADES = "/home/dev/trade/user-data-ai/analysis/xlm_regime_map/trades.jsonl"
YEAR_MIN, YEAR_MAX = 2021, 2026          # диапазон баров CSV (как в тестовой процедуре)
MIN_CLASS = 50                            # минимум примеров каждого класса для обучения
LABELING = "A_d30_pf"


def load_bars(path: str) -> pd.DataFrame:
    """Свечи 4h с датой в UTC, отсортированные."""
    df = pd.read_feather(path)
    df["date"] = pd.to_datetime(df["date"], utc=True).astype("datetime64[ns, UTC]")
    return df.sort_values("date").reset_index(drop=True)


def load_pool(trades_path: str, kind: str, seed: int, live_dbs: list[str]) -> pd.DataFrame:
    """
    Пул сделок для разметки: исторические сделки эталонной конструкции из `trades.jsonl`
    (kind/seed) + при наличии закрытые сделки живых ботов из их sqlite (накопительно).
    Дубли по (open, close) отбрасываются; пул растёт со временем — это и есть «накопительная база».
    """
    rows = [json.loads(l) for l in open(trades_path, encoding="utf-8")]
    t = pd.DataFrame(rows)
    t = t[(t["kind"] == kind) & (t["seed"] == seed)]
    hist = pd.DataFrame({
        "open": pd.to_datetime(t["open_date"], utc=True).astype("datetime64[ns, UTC]"),
        "close": pd.to_datetime(t["close_date"], utc=True).astype("datetime64[ns, UTC]"),
        "pnl": t["profit_abs"].astype(float),
        "src": "backtest",
    })
    parts = [hist]
    for db in live_dbs:
        if not Path(db).exists():
            print(f"  live-БД не найдена, пропуск: {db}")
            continue
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            live = pd.read_sql_query(
                "SELECT open_date, close_date, close_profit_abs FROM trades WHERE is_open = 0", con)
        finally:
            con.close()
        if live.empty:
            print(f"  live-БД {Path(db).name}: закрытых сделок нет")
            continue
        parts.append(pd.DataFrame({
            "open": pd.to_datetime(live["open_date"], utc=True).astype("datetime64[ns, UTC]"),
            "close": pd.to_datetime(live["close_date"], utc=True).astype("datetime64[ns, UTC]"),
            "pnl": live["close_profit_abs"].astype(float),
            "src": Path(db).name,
        }))
        print(f"  live-БД {Path(db).name}: закрытых сделок {len(live)}, последняя {live['close_date'].max()}")
    pool = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["open", "close"])
    return pool.sort_values("close").reset_index(drop=True)


def month_starts(first: pd.Timestamp, last: pd.Timestamp) -> list[pd.Timestamp]:
    """Границы переобучения — 1-е число каждого месяца."""
    return list(pd.date_range(first, last, freq="MS", tz="UTC"))


def build(bars: pd.DataFrame, pool: pd.DataFrame, start: str, seed: int,
          bars_per_day: int = 6) -> tuple[pd.DataFrame, "XGBClassifier | None", dict]:
    """
    Экспандинг-детектор с ежемесячным переобучением; возвращает (date, regime_bad_prob), последнюю
    обученную модель (действует для баров ПОСЛЕ конца CSV — стратегия считает p сама по своему vol_rank)
    и её паспорт (граница обучения, размер обучающей выборки).

    `bars_per_day` — баров в сутках у переданного feather (6 = 4h, дефолт линии; 12 = 2h).
    Окно `vol_rank` задано в ДНЯХ (365), поэтому на другом ТФ ему нужно другое число баров:
    без этого на 2h окно было бы 2190 баров = 182 дня вместо 365 (ветка MACross-2H, 05.09.2026).
    """
    # ⚠️ vol_rank считается на ПОЛНОЙ истории (прогрев окна 365 д с 2020 года) и только потом
    # обрезается по годам — иначе первый год получает ранги по неполному окну (регрессия ловит это).
    vr_full = vol_state.vol_rank(bars, bars_per_day)
    yrs = bars["date"].dt.year.to_numpy()
    m = (yrs >= YEAR_MIN) & (yrs <= YEAR_MAX)
    df = bars.loc[m].reset_index(drop=True)
    dates = df["date"]
    x = pd.Series(vr_full.loc[m].to_numpy(float)).ffill().bfill().to_numpy().reshape(-1, 1)
    lab = make_labels(dates, pool[["open", "close", "pnl"]])[LABELING]

    prob = np.full(len(df), np.nan)
    d_np = dates.dt.tz_convert(None).to_numpy()
    to64 = lambda t: t.tz_convert(None).to_datetime64()  # noqa: E731
    starts = month_starts(pd.Timestamp(start, tz="UTC"), dates.iloc[-1])
    n_fit = n_skip = 0
    last_model, last_meta = None, {}
    for i, p0 in enumerate(starts):
        # хвост последнего месяца: +1 бар ТФ (на 4h — прежние 4 часа, на 2h — 2)
        p1 = (starts[i + 1] if i + 1 < len(starts)
              else dates.iloc[-1] + pd.Timedelta(hours=24 // bars_per_day))
        te = (d_np >= to64(p0)) & (d_np < to64(p1))
        tr = (d_np < to64(p0)) & np.isfinite(lab)
        y = lab[tr].astype(int)
        if te.sum() == 0:
            continue
        if y.sum() < MIN_CLASS or (len(y) - y.sum()) < MIN_CLASS:
            n_skip += 1
            continue
        mdl = XGBClassifier(**PARAMS, random_state=seed)
        mdl.fit(x[tr], y)
        prob[te] = mdl.predict_proba(x[te])[:, 1]
        n_fit += 1
        last_model = mdl
        last_meta = {"trained_at_month_start": str(p0), "n_train": int(tr.sum()), "bad_share_train": float(y.mean()),
                     "valid_from": str(p0), "csv_last_bar": str(dates.iloc[-1]), "feature": "vol_rank",
                     "labeling": LABELING, "params": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in PARAMS.items()},
                     "seed": seed}
    print(f"  обучений {n_fit}, пропущено периодов {n_skip}; предсказано баров {int(np.isfinite(prob).sum())}/{len(df)}")
    return pd.DataFrame({"date": dates, "regime_bad_prob": prob}), last_model, last_meta


def export_model(mdl: "XGBClassifier", meta: dict, csv_out: str, csv: pd.DataFrame, x_last: np.ndarray) -> tuple[str, float]:
    """
    Сохраняет последнюю модель (XGBoost JSON) + паспорт рядом с CSV: `<stem>_model.json`, `<stem>_model.meta.json`.
    Самопроверка: перезагруженная модель на барах последнего месяца обязана дать те же p, что записаны в CSV.
    """
    stem = str(Path(csv_out).with_suffix(""))
    mpath, meta_path = f"{stem}_model.json", f"{stem}_model.meta.json"
    mdl.save_model(mpath)
    chk = XGBClassifier()
    chk.load_model(mpath)
    p_csv = csv["regime_bad_prob"].to_numpy(float)
    m = np.isfinite(p_csv)
    p_chk = chk.predict_proba(x_last)[:, 1]
    diff = float(np.nanmax(np.abs(p_chk[m] - p_csv[m]))) if m.any() else float("nan")
    meta = dict(meta, roundtrip_max_abs_diff_last_month=diff)
    Path(meta_path).write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return mpath, diff


def check(new: pd.DataFrame, old_path: str) -> bool:
    """Регрессия: на пересечении дат значения обязаны совпасть бит-в-бит."""
    old = pd.read_csv(old_path)
    old["date"] = pd.to_datetime(old["date"], utc=True)
    mrg = old.merge(new, on="date", suffixes=("_old", "_new"))
    both = mrg["regime_bad_prob_old"].notna() & mrg["regime_bad_prob_new"].notna()
    diff = (mrg.loc[both, "regime_bad_prob_old"] - mrg.loc[both, "regime_bad_prob_new"]).abs()
    nan_mismatch = int((mrg["regime_bad_prob_old"].isna() != mrg["regime_bad_prob_new"].isna()).sum())
    # допуск 1e-12: расхождение уровня double-округления (порядок 1e-17) считается совпадением
    ok = (len(diff) > 0) and (diff.max() <= 1e-12) and nan_mismatch == 0
    print(f"  регрессия к {Path(old_path).name}: пересечение {int(both.sum())} баров, max|Δ| = "
          f"{(diff.max() if len(diff) else float('nan')):.3g}, расхождений NaN {nan_mismatch} → "
          f"{'ОК' if ok else 'РАСХОЖДЕНИЕ'}")
    return ok


def main() -> int:
    """Точка входа."""
    global YEAR_MIN, YEAR_MAX
    ap = argparse.ArgumentParser()
    ap.add_argument("--feather", default=FEATHER)
    ap.add_argument("--trades", default=TRADES)
    ap.add_argument("--kind", default="lite_ref")
    ap.add_argument("--seed-trades", type=int, default=42, help="сид эталонной конструкции в trades.jsonl")
    ap.add_argument("--live-db", action="append", default=[], help="sqlite живого бота (можно несколько)")
    ap.add_argument("--start", default="2022-01-01", help="первый месяц предсказаний")
    ap.add_argument("--seed", type=int, default=42, help="сид детектора")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", default="", help="старый CSV для регрессии (проверка процедуры)")
    ap.add_argument("--fail-on-regression", action="store_true")
    ap.add_argument("--year-min", type=int, default=YEAR_MIN, help="первый год баров CSV (пары с короткой историей: позже)")
    ap.add_argument("--year-max", type=int, default=YEAR_MAX)
    ap.add_argument("--bars-per-day", dest="bars_per_day", type=int, default=6,
                    help="баров в сутках у feather: 6 = 4h (дефолт линии), 12 = 2h — задаёт число баров в окне vol_rank (365 дней)")
    args = ap.parse_args()
    YEAR_MIN, YEAR_MAX = args.year_min, args.year_max

    bars = load_bars(args.feather)
    print(f"свечи: {bars['date'].iloc[0]} → {bars['date'].iloc[-1]} ({len(bars)})")
    pool = load_pool(args.trades, args.kind, args.seed_trades, args.live_db)
    print(f"пул сделок: {len(pool)} (историч. {int((pool['src'] == 'backtest').sum())}), "
          f"последняя закрыта {pool['close'].max()}")
    out, last_model, meta = build(bars, pool, args.start, args.seed, args.bars_per_day)
    ok = True
    if args.check and Path(args.check).exists():
        ok = check(out, args.check)
    if args.check and not ok and args.fail_on_regression:
        print("СТОП: регрессия не пройдена, CSV и модель не перезаписаны")
        return 2
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    last = out.loc[out["regime_bad_prob"].notna(), "date"].max()
    share = float((out["regime_bad_prob"] > 0.6).mean())
    print(f"записано: {args.out} · строк {len(out)} · последнее предсказание {last} · "
          f"доля баров p>0.6 за всю историю {share:.3f}")
    if last_model is None:
        print("ОШИБКА: модель не обучена — файл модели не записан")
        return 3
    # модель последнего месяца — для баров после конца CSV (стратегия считает p по своему vol_rank)
    vr_full = vol_state.vol_rank(bars, args.bars_per_day)
    yrs = bars["date"].dt.year.to_numpy()
    m = (yrs >= YEAR_MIN) & (yrs <= YEAR_MAX)
    x_all = pd.Series(vr_full.loc[m].to_numpy(float)).ffill().bfill().to_numpy().reshape(-1, 1)
    month_mask = (out["date"] >= pd.Timestamp(meta["valid_from"])).to_numpy()
    mpath, diff = export_model(last_model, meta, args.out, out.loc[month_mask].reset_index(drop=True), x_all[month_mask])
    print(f"модель: {mpath} · обучена на границе {meta['valid_from']} (n_train {meta['n_train']}) · "
          f"самопроверка на барах текущего месяца max|Δ| = {diff:.3g}")
    if not (diff <= 1e-9):
        print("ОШИБКА: перезагруженная модель не воспроизводит CSV")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
