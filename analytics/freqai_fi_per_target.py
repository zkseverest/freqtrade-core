"""
FreqAI Feature Importance — анализ per target.

Парсит HTML файлы FI из папки модели FreqAI, группирует по таргету,
усредняет FI по парам и обучающим окнам.

Использование:
    python3 analytics/freqai_fi_per_target.py --identifier ppr_c14_xgb_v1
    python3 analytics/freqai_fi_per_target.py --identifier ppr_c14_xgb_v1 --output report.md
    python3 analytics/freqai_fi_per_target.py --identifier ppr_c14_xgb_v1 --top 30
"""

import argparse
import base64
import json
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

MODELS_DIR = Path("/home/dev/trade/user-data-ai/models")


def parse_html_fi(html_path: Path) -> tuple[list[str], list[float]] | None:
    """
    Извлекает feature names и importance values из plotly HTML.
    Возвращает (names, values) или None при ошибке.
    """
    try:
        content = html_path.read_text()
    except Exception:
        return None

    idx = content.find('"orientation":"h"')
    if idx == -1:
        return None
    chunk = content[idx : idx + 200000]

    bdata_m = re.search(r'"bdata":"([^"]+)"', chunk)
    y_m = re.search(r'"y":\[([^\]]+)\]', chunk)
    if not bdata_m or not y_m:
        return None

    try:
        raw = base64.b64decode(bdata_m.group(1))
        n = len(raw) // 4
        x_vals = list(struct.unpack("<" + str(n) + "f", raw))
        y_names = json.loads("[" + y_m.group(1) + "]")
    except Exception:
        return None

    return y_names, x_vals


def normalize(name: str) -> str:
    """Заменяет имя пары на PAIR для агрегации между парами."""
    return re.sub(r"[A-Z0-9]+/USDTUSDT", "PAIR", name)


def extract_target(filename: str) -> str | None:
    """
    Из имени файла cb_btc_1770249600--ret_12h.html → ret_12h
    Из cb_btc_1770249600--tb_4h.html → tb_4h
    """
    m = re.search(r"--([^.]+)\.html$", filename)
    return m.group(1) if m else None


def collect_fi_per_target(model_dir: Path) -> dict[str, dict[str, list[float]]]:
    """
    Возвращает: {target_name: {feature_name_normalized: [values...]}}
    """
    result: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    html_files = list(model_dir.rglob("*.html"))
    if not html_files:
        return result

    for html in html_files:
        target = extract_target(html.name)
        if not target:
            continue
        parsed = parse_html_fi(html)
        if parsed is None:
            continue
        names, values = parsed
        for name, val in zip(names, values):
            if np.isnan(val) or val < 0:
                continue
            result[target][normalize(name)].append(val)

    return result


def aggregate(fi_data: dict[str, dict[str, list[float]]]) -> dict[str, dict[str, float]]:
    """Усреднение и нормализация в проценты (сумма = 100% по таргету)."""
    out: dict[str, dict[str, float]] = {}
    for target, feats in fi_data.items():
        means = {name: float(np.mean(vals)) for name, vals in feats.items()}
        total = sum(means.values()) or 1.0
        out[target] = {name: 100.0 * v / total for name, v in means.items()}
    return out


def find_run_params(model_dir: Path) -> dict | None:
    """Читает run_params.json — параметры модели."""
    p = model_dir / "run_params.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def render_report(
    identifier: str,
    fi_pct: dict[str, dict[str, float]],
    top: int,
    run_params: dict | None,
    n_html_files: int,
) -> str:
    """Генерирует Markdown отчёт."""
    lines: list[str] = []
    lines.append(f"# Feature Importance per Target — {identifier}")
    lines.append("")
    lines.append(f"**Источник:** {n_html_files} HTML файлов FI из `{identifier}`")
    lines.append(f"**Таргетов найдено:** {len(fi_pct)}")
    lines.append("")

    if run_params:
        lines.append("## Параметры обучения")
        lines.append("")
        if "model_training_parameters" in run_params:
            mp = run_params["model_training_parameters"]
            for k, v in mp.items():
                lines.append(f"- `{k}`: {v}")
        lines.append("")

    if not fi_pct:
        lines.append("## ⚠️ FI данных не найдено (модели не обучены или HTML отсутствуют)")
        return "\n".join(lines)

    targets = sorted(fi_pct.keys())

    # === Топ-N по каждому таргету ===
    lines.append(f"## ТОП-{top} фичей по каждому таргету")
    lines.append("")
    for tgt in targets:
        lines.append(f"### {tgt}")
        lines.append("")
        lines.append("| # | FI % | Feature |")
        lines.append("|---|------|---------|")
        sorted_f = sorted(fi_pct[tgt].items(), key=lambda x: x[1], reverse=True)
        for i, (name, val) in enumerate(sorted_f[:top]):
            lines.append(f"| {i+1} | {val:.2f}% | `{name}` |")
        lines.append("")

    # === Сравнение фичей между таргетами ===
    lines.append("## Сравнение фичей по таргетам")
    lines.append("")
    all_features: set[str] = set()
    for tgt in targets:
        all_features.update(fi_pct[tgt].keys())

    # Объединённый рейтинг — средняя FI по всем таргетам
    avg_fi: dict[str, float] = {}
    for f in all_features:
        vals = [fi_pct[tgt].get(f, 0.0) for tgt in targets]
        avg_fi[f] = float(np.mean(vals))
    sorted_features = sorted(avg_fi.items(), key=lambda x: x[1], reverse=True)[:top]

    header = "| Feature | " + " | ".join(targets) + " | СТАБИЛЬНОСТЬ |"
    sep = "|---------|" + "|".join(["---"] * len(targets)) + "|---|"
    lines.append(header)
    lines.append(sep)
    for fname, _ in sorted_features:
        vals = [fi_pct[tgt].get(fname, 0.0) for tgt in targets]
        cells = " | ".join(f"{v:.2f}%" for v in vals)
        # СТАБИЛЬНОСТЬ: если CV < 0.3 — стабильная, если CV > 0.7 — пере-зависит от горизонта
        m = float(np.mean(vals))
        s = float(np.std(vals))
        cv = s / m if m > 0 else 0.0
        if cv < 0.3:
            tag = "🟢 стабильная"
        elif cv < 0.7:
            tag = "🟡 умеренно"
        else:
            tag = "🔴 разная по горизонтам"
        lines.append(f"| `{fname}` | {cells} | {tag} |")
    lines.append("")

    # === Спецсравнение коротких vs длинных таргетов ===
    if len(targets) >= 2:
        short_t = targets[0]
        long_t = targets[-1]
        lines.append(f"## Различия: {short_t} vs {long_t}")
        lines.append("")
        lines.append("Фичи где разница FI > 1.5% — указывают на горизонт-специфичный сигнал.")
        lines.append("")
        lines.append(f"| Feature | {short_t} | {long_t} | Δ ({long_t} − {short_t}) |")
        lines.append("|---------|---|---|---|")
        diffs: list[tuple[str, float, float, float]] = []
        for f in all_features:
            s = fi_pct[short_t].get(f, 0.0)
            ll = fi_pct[long_t].get(f, 0.0)
            diff = ll - s
            if abs(diff) >= 1.5:
                diffs.append((f, s, ll, diff))
        diffs.sort(key=lambda x: abs(x[3]), reverse=True)
        for f, s, ll, d in diffs[:20]:
            arrow = "↑" if d > 0 else "↓"
            lines.append(f"| `{f}` | {s:.2f}% | {ll:.2f}% | {arrow} {d:+.2f}% |")
        lines.append("")

    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--identifier", required=True, help="FreqAI identifier (имя папки модели)")
    ap.add_argument("--top", type=int, default=25, help="Сколько топ фичей показывать")
    ap.add_argument("--output", help="Путь для сохранения отчёта (md). Если не задан — stdout.")
    args = ap.parse_args()

    model_dir = MODELS_DIR / args.identifier
    if not model_dir.exists():
        print(f"ERROR: папка не найдена: {model_dir}", file=sys.stderr)
        sys.exit(1)

    fi_data = collect_fi_per_target(model_dir)
    n_html = sum(len(list(model_dir.rglob(f"*--{tgt}.html"))) for tgt in fi_data.keys()) if fi_data else len(list(model_dir.rglob("*.html")))
    fi_pct = aggregate(fi_data)
    run_params = find_run_params(model_dir)

    report = render_report(args.identifier, fi_pct, args.top, run_params, n_html)

    if args.output:
        Path(args.output).write_text(report)
        print(f"Отчёт сохранён: {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()
