"""Метрики по годам для прогонов eth27h_* (A = настройки bot27, B = подгонка под XLM с EmV). 14.10.2026.

Ищет zip в backtest_results/ (новее --since), узнаёт прогон по freqai.identifier в конфиге внутри zip,
считает по году закрытия сделки: N, PnL, PF, WR, макс. просадку по закрытым сделкам (USDT).
Плюс сверка с журналом: сумма до 2026-08-11 (окно исследования 20230111–20260811).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import zipfile
from typing import Any


def load(zpath: str) -> tuple[str | None, list[dict[str, Any]]]:
    """Идентификатор прогона и список сделок из zip результата."""
    with zipfile.ZipFile(zpath) as z:
        ident = None
        for n in z.namelist():
            if n.endswith("_config.json"):
                cfg = json.loads(z.read(n))
                ident = (cfg.get("freqai") or {}).get("identifier")
        main = [n for n in z.namelist() if n.endswith(".json") and not n.endswith("_config.json")
                and "_market_change" not in n and not n.endswith(".meta.json")]
        trades: list[dict[str, Any]] = []
        for n in main:
            d = json.loads(z.read(n))
            if isinstance(d, dict) and "strategy" in d:
                for s in d["strategy"].values():
                    trades = s.get("trades", [])
        return ident, trades


def stats(tr: list[dict[str, Any]]) -> dict[str, Any]:
    """N, PnL, PF, WR, просадка по закрытым сделкам."""
    p = [float(t["profit_abs"]) for t in tr]
    gw = sum(x for x in p if x > 0)
    gl = -sum(x for x in p if x < 0)
    eq, peak, dd = 0.0, 0.0, 0.0
    for x in p:
        eq += x
        peak = max(peak, eq)
        dd = max(dd, peak - eq)
    return {"n": len(p), "pnl": round(sum(p), 1), "pf": round(gw / gl, 2) if gl else None,
            "wr": round(100 * sum(1 for x in p if x > 0) / len(p), 1) if p else None, "dd": round(dd, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/root/freqtrade-ai/backtest_results")
    ap.add_argument("--since", type=float, default=0.0, help="mtime zip не раньше (unix)")
    a = ap.parse_args()
    rows: dict[str, Any] = {}
    for z in sorted(glob.glob(os.path.join(a.dir, "backtest-result-*.zip"))):
        if os.path.getmtime(z) < a.since:
            continue
        try:
            ident, tr = load(z)
        except Exception:  # noqa: BLE001
            continue
        if not ident or not ident.startswith("eth27h_"):
            continue
        tr = sorted(tr, key=lambda t: t["close_date"])
        r: dict[str, Any] = {"zip": os.path.basename(z), "all": stats(tr),
                             "to_0811": stats([t for t in tr if t["close_date"] < "2026-08-11"])}
        for y in ("2023", "2024", "2025", "2026"):
            r[y] = stats([t for t in tr if t["close_date"].startswith(y)])
        rows[ident.replace("eth27h_", "")] = r
    print(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
