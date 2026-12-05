"""Полные метрики бэктеста из result-json (или .zip) → одна строка.
Правило инструкций 03/04/05/06: приводим ВСЕ метрики, не только Calmar/Profit.
Usage: python parse_bt_metrics.py <path-to-backtest-result.json|.zip> [label]"""
import json, sys, zipfile
from pathlib import Path


def load(p: Path) -> dict:
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as z:
            name = [n for n in z.namelist() if n.endswith(".json") and "config" not in n
                    and "market_change" not in n][0]
            return json.loads(z.read(name))
    return json.loads(p.read_text())


def main() -> None:
    p = Path(sys.argv[1])
    label = sys.argv[2] if len(sys.argv) > 2 else p.stem
    d = load(p)
    k = list(d["strategy"].keys())[0]
    s = d["strategy"][k]
    prof = s.get("profit_total", 0.0) * 100
    pf = s.get("profit_factor", float("nan"))
    sharpe = s.get("sharpe", float("nan"))
    sortino = s.get("sortino", float("nan"))
    calmar = s.get("calmar", float("nan"))
    dd = s.get("max_drawdown_account", s.get("max_drawdown", 0.0)) * 100
    tr = s.get("total_trades", 0)
    wr = (s.get("wins", 0) / tr * 100) if tr else float("nan")
    print(f"{label:22s} Calmar={calmar:6.2f}  Prof={prof:6.2f}  DD={dd:5.2f}  "
          f"Sharpe={sharpe:5.2f}  Sortino={sortino:6.2f}  PF={pf:4.2f}  "
          f"WR={wr:5.1f}  Tr={tr}")


if __name__ == "__main__":
    main()
