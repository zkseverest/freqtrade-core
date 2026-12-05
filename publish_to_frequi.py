#!/usr/bin/env python3
"""
Публикация результатов бэктестов в FreqUI.

Проблема: FreqUI (freqtrade 2026.4, bt_fileutils.py) показывает ТОЛЬКО файлы по маске
`backtest-result-*-NN*.zip` из корня каталога результатов. Оркестратор фабрики переименовывает
zip'ы (например `xvg1_L80_s42_2025.zip`), и такие файлы в FreqUI невидимы. Внутри zip
freqtrade хранит файлы под исходным именем `backtest-result-YYYY-MM-DD_HH-MM-SS.json` —
скрипт восстанавливает это имя: копирует zip как `<stem>.zip` и пишет `<stem>.meta.json`.

Использование (на VPS-2 или локально):
    python3 publish_to_frequi.py --root /root/freqtrade-ai/backtest_results \
        --notes "L80 s42" backtest_results/xfc/xvg1_L80_s42_2023.zip [...]

Печатает таблицу: метка → Filename (то, что вводить в поиск FreqUI), время запуска UTC,
таймрейндж, стратегия. Существующие файлы с тем же именем не перезаписывает.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def inner_stem(zip_path: Path) -> str:
    """Исходное имя результата (stem) по содержимому zip."""
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".json") and not n.endswith("_config.json")]
    stems = [Path(n).stem for n in names if Path(n).stem.startswith("backtest-result-")]
    if not stems:
        raise ValueError(f"{zip_path}: внутри нет backtest-result-*.json")
    return stems[0]


def load_meta(zip_path: Path) -> dict:
    """Читает .meta.json рядом с zip (или восстанавливает из содержимого zip)."""
    meta_path = zip_path.with_suffix(".meta.json")
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    # запасной путь: собрать meta из статистики внутри zip
    stem = inner_stem(zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        stats = json.loads(zf.read(f"{stem}.json"))
    meta: dict = {}
    for strat, s in stats.get("strategy", {}).items():
        meta[strat] = {
            "run_id": s.get("run_id", ""),
            # время ЗАПУСКА бэктеста — backtest_run_start_ts (секунды);
            # backtest_start_ts — начало ПЕРИОДА и в новых версиях в МИЛЛИСЕКУНДАХ
            "backtest_start_time": s.get("backtest_run_start_ts", 0),
            "timeframe": s.get("timeframe"),
            "timeframe_detail": s.get("timeframe_detail"),
            "backtest_start_ts": int(datetime.fromisoformat(s["backtest_start"]).timestamp()) if s.get("backtest_start") else None,
            "backtest_end_ts": int(datetime.fromisoformat(s["backtest_end"]).timestamp()) if s.get("backtest_end") else None,
        }
    return meta


def ensure_run_id(meta: dict, stem: str) -> dict:
    """Заполняет ПУСТОЙ run_id детерминированным sha1 `<stem>:<strategy>`.

    FreqUI 3.x ключует загруженные результаты как `run_id ?? "<strategy>_<N>_<profit>"`; оператор `??`
    не срабатывает на пустой строке, поэтому все результаты с `run_id: ""` попадали под один ключ и
    вытесняли друг друга (ошибка #49, 30.09.2026: 190 опубликованных результатов на VPS-2).
    """
    for strat, v in meta.items():
        if not v.get("run_id"):
            v["run_id"] = hashlib.sha1(f"{stem}:{strat}".encode()).hexdigest()
    return meta


def _to_seconds(ts: int | float) -> int:
    """Нормализация unix-метки: миллисекунды (freqtrade 2026.x *_ts) → секунды."""
    ts = int(ts)
    return ts // 1000 if ts > 100_000_000_000 else ts


def fmt_ts(ts: int | None) -> str:
    """Секунды (или миллисекунды) unix → 'YYYY-MM-DD HH:MM:SS' UTC."""
    if not ts:
        return "-"
    return datetime.fromtimestamp(_to_seconds(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def fmt_range(a: int | None, b: int | None) -> str:
    """Таймрейндж в формате FreqUI (YYYYMMDD-YYYYMMDD)."""
    if not a or not b:
        return "-"
    return (f"{datetime.fromtimestamp(_to_seconds(a), tz=timezone.utc):%Y%m%d}"
            f"-{datetime.fromtimestamp(_to_seconds(b), tz=timezone.utc):%Y%m%d}")


def run_ids(meta: dict) -> set[str]:
    """Множество НЕПУСТЫХ run_id из meta (для распознавания «тот же прогон уже опубликован»).

    Пустые/None run_id (freqtrade 2026.x в json кладёт None) не сравниваются:
    иначе два РАЗНЫХ прогона с run_id=None считались бы одним («exists») —
    дефект найден 2026-09-03 на батче jks4 (thr=4.0 и thr=4.5 в одну секунду).
    """
    return {str(v["run_id"]) for v in meta.values() if v.get("run_id")}


def bump_stem(stem: str, delta: int) -> str:
    """Сдвиг секунд в имени backtest-result-YYYY-MM-DD_HH-MM-SS на delta (для коллизий имён)."""
    from datetime import timedelta
    ts = datetime.strptime(stem[len("backtest-result-"):], "%Y-%m-%d_%H-%M-%S") + timedelta(seconds=delta)
    return f"backtest-result-{ts:%Y-%m-%d_%H-%M-%S}"


def repack(zip_path: Path, old_stem: str, new_stem: str, dst_zip: Path) -> None:
    """Перепаковка zip с заменой префикса имён внутренних файлов (freqtrade ищет `<stem>.json` внутри)."""
    with zipfile.ZipFile(zip_path) as src, zipfile.ZipFile(dst_zip, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            dst.writestr(info.filename.replace(old_stem, new_stem), data)


def publish(zip_path: Path, root: Path, notes: str, dry_run: bool) -> dict:
    """Публикует один zip; возвращает строку таблицы."""
    stem = inner_stem(zip_path)
    meta = ensure_run_id(load_meta(zip_path), stem)
    if notes:
        for v in meta.values():
            v["notes"] = notes
    status = "ok"
    # коллизия имён: параллельные воркеры заканчивают в одну секунду → тот же stem у разных прогонов.
    # Если в корне уже лежит ЭТОТ прогон (тот же run_id) — «exists»; если чужой — сдвигаем секунды и перепаковываем.
    orig_stem, delta = stem, 0
    while (root / f"{stem}.zip").exists():
        try:
            existing = json.loads((root / f"{stem}.meta.json").read_text())
        except Exception:  # noqa: BLE001
            existing = {}
        if run_ids(existing) & run_ids(meta):
            status = "exists"
            break
        delta += 1
        stem = bump_stem(orig_stem, delta)
        status = f"renamed(+{delta}s)"
    dst_zip = root / f"{stem}.zip"
    dst_meta = root / f"{stem}.meta.json"
    if status != "exists" and not dry_run:
        if stem == orig_stem:
            shutil.copy2(zip_path, dst_zip)
        else:
            repack(zip_path, orig_stem, stem, dst_zip)
        dst_meta.write_text(json.dumps(meta))
    strat, v = next(iter(meta.items()))
    return {
        "label": notes or zip_path.stem,
        "src": zip_path.name,
        "filename": stem,
        "start_utc": fmt_ts(v.get("backtest_start_time")),
        "timerange": fmt_range(v.get("backtest_start_ts"), v.get("backtest_end_ts")),
        "strategy": strat,
        "status": status,
    }


def main() -> int:
    """Точка входа."""
    ap = argparse.ArgumentParser(description="Публикация zip-результатов в FreqUI под родным именем")
    ap.add_argument("zips", nargs="+", help="zip-файлы результатов (переименованные оркестратором)")
    ap.add_argument("--root", required=True, help="корень backtest_results, который читает FreqUI")
    ap.add_argument("--notes", default="", help="метка (пишется в meta.notes всех переданных файлов)")
    ap.add_argument("--dry-run", action="store_true", help="только показать, что будет сделано")
    ap.add_argument("--json", action="store_true", help="вывод в JSON вместо таблицы")
    args = ap.parse_args()

    root = Path(args.root)
    rows = []
    for z in args.zips:
        try:
            rows.append(publish(Path(z), root, args.notes, args.dry_run))
        except Exception as e:  # noqa: BLE001
            rows.append({"label": args.notes or Path(z).stem, "src": Path(z).name, "filename": "-",
                         "start_utc": "-", "timerange": "-", "strategy": "-", "status": f"error: {e}"})
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
    else:
        print(f"{'метка':<22} {'источник':<34} {'Filename (поиск FreqUI)':<38} {'запуск UTC':<20} {'таймрейндж':<18} {'стратегия':<20} статус")
        for r in rows:
            print(f"{r['label']:<22} {r['src']:<34} {r['filename']:<38} {r['start_utc']:<20} {r['timerange']:<18} {r['strategy']:<20} {r['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
