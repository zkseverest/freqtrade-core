"""
Парсер VTT-субтитров YouTube auto-sub → plain text с тайм-стампами.

YouTube auto-caption генерирует множество дублирующих cue с overlap;
скрипт удаляет повторы и группирует речь по блокам ~30 сек с маркером [MM:SS].
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Iterable


TS_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2})\.(\d{3})")
TAG_RE = re.compile(r"<[^>]+>")


def ts_seconds(ts: str) -> int:
    """'00:01:23.456' → 83"""
    h, m, s, _ = TS_RE.match(ts).groups()
    return int(h) * 3600 + int(m) * 60 + int(s)


def fmt_mmss(sec: int) -> str:
    return f"{sec // 60:02d}:{sec % 60:02d}"


def parse_vtt(path: Path) -> list[tuple[int, str]]:
    """Возвращает [(start_seconds, line), ...] без дублей подряд."""
    lines: list[tuple[int, str]] = []
    current_start: int | None = None
    seen: set[str] = set()

    raw = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in raw:
        line = line.rstrip()
        m = re.match(r"(\d{2}:\d{2}:\d{2}\.\d{3}) --> ", line)
        if m:
            current_start = ts_seconds(m.group(1))
            continue
        if not line or line.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")):
            continue
        if line.isdigit():
            continue
        clean = TAG_RE.sub("", line).strip()
        if not clean:
            continue
        # auto-caption любит повторять последние 1-2 фразы — фильтруем
        if clean in seen:
            continue
        seen.add(clean)
        if current_start is None:
            continue
        lines.append((current_start, clean))

    return lines


def group_by_window(
    cues: Iterable[tuple[int, str]], window: int = 30
) -> list[tuple[int, str]]:
    """Склеить cue в блоки по `window` секунд."""
    buckets: dict[int, list[str]] = {}
    for sec, text in cues:
        key = (sec // window) * window
        buckets.setdefault(key, []).append(text)
    return [(k, " ".join(v)) for k, v in sorted(buckets.items())]


def vtt_to_txt(vtt_path: Path, out_path: Path) -> int:
    cues = parse_vtt(vtt_path)
    grouped = group_by_window(cues, window=30)
    with out_path.open("w", encoding="utf-8") as f:
        for sec, text in grouped:
            f.write(f"[{fmt_mmss(sec)}] {text}\n")
    return len(grouped)


def main() -> None:
    src_dir = Path("/home/dev/trade/analytics/trader-analysis/subs")
    dst_dir = Path("/home/dev/trade/analytics/trader-analysis/transcripts")
    dst_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(src_dir.glob("*.vtt"))
    print(f"Найдено VTT-файлов: {len(files)}")
    total_blocks = 0
    for vtt in files:
        out = dst_dir / (vtt.stem + ".txt")
        n = vtt_to_txt(vtt, out)
        total_blocks += n
    print(f"Сконвертировано: {len(files)} файлов, {total_blocks} блоков по 30 сек")


if __name__ == "__main__":
    main()
