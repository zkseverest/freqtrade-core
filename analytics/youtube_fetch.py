#!/usr/bin/env python3
"""
YouTube Transcript Fetcher для FreqAI проекта.

Извлекает транскрипт YouTube видео без скачивания.
Анализ делает Claude Code в чате.

Использование:
    python3 analytics/youtube_fetch.py <url>
    python3 analytics/youtube_fetch.py <url> --timestamps
    python3 analytics/youtube_fetch.py <url> --out /tmp/transcript.txt
"""

import sys
import re
import argparse
from pathlib import Path


def extract_video_id(url: str) -> str:
    """Извлечь ID видео из YouTube URL любого формата."""
    patterns = [
        r'(?:v=)([a-zA-Z0-9_-]{11})',
        r'(?:youtu\.be/)([a-zA-Z0-9_-]{11})',
        r'(?:/embed/)([a-zA-Z0-9_-]{11})',
        r'(?:/shorts/)([a-zA-Z0-9_-]{11})',
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(f"Не удалось извлечь ID видео из URL: {url}")


def fetch_transcript(video_id: str, with_timestamps: bool = False) -> tuple[str, str]:
    """
    Получить транскрипт. Возвращает (текст, язык).
    Порядок предпочтений: ru → en → любой доступный.
    """
    from youtube_transcript_api import YouTubeTranscriptApi

    preferred = ['ru', 'en', 'de', 'fr', 'es', 'it', 'pt', 'zh-Hans', 'zh', 'ja', 'ko', 'tr', 'ar']

    api = YouTubeTranscriptApi()
    transcript_list = api.list(video_id)

    # Сначала ручные субтитры, потом авто
    found_transcript = None
    for manual_first in [True, False]:
        for lang in preferred:
            try:
                if manual_first:
                    found_transcript = transcript_list.find_manually_created_transcript([lang])
                else:
                    found_transcript = transcript_list.find_generated_transcript([lang])
                break
            except Exception:
                continue
        if found_transcript:
            break

    if not found_transcript:
        # Берём первый доступный
        found_transcript = next(iter(transcript_list))

    is_generated = found_transcript.is_generated
    lang_label = found_transcript.language_code + (" (auto)" if is_generated else "")
    entries = found_transcript.fetch()

    if with_timestamps:
        lines = []
        for e in entries:
            mins = int(e.start // 60)
            secs = int(e.start % 60)
            lines.append(f"[{mins:02d}:{secs:02d}] {e.text}")
        text = '\n'.join(lines)
    else:
        text = ' '.join(e.text.replace('\n', ' ') for e in entries)

    return text, lang_label


def fetch_via_ytdlp(video_id: str) -> tuple[str, str]:
    """
    Fallback: скачать субтитры через yt-dlp если youtube-transcript-api не справился.
    Не скачивает видео/аудио.
    """
    import yt_dlp
    import json
    import tempfile
    import os

    url = f"https://www.youtube.com/watch?v={video_id}"
    with tempfile.TemporaryDirectory() as tmpdir:
        ydl_opts = {
            'writesubtitles': True,
            'writeautomaticsub': True,
            'subtitleslangs': ['ru', 'en', 'all'],
            'skip_download': True,
            'outtmpl': f'{tmpdir}/%(id)s.%(ext)s',
            'quiet': True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

        # Ищем скачанный VTT/SRT файл
        for lang in ['ru', 'en']:
            for ext in ['vtt', 'srt', 'json3']:
                path = Path(tmpdir) / f"{video_id}.{lang}.{ext}"
                if path.exists():
                    raw = path.read_text(encoding='utf-8')
                    # Убираем теги VTT
                    text = re.sub(r'<[^>]+>', '', raw)
                    text = re.sub(r'\d{2}:\d{2}:\d{2}\.\d+ --> .+', '', text)
                    text = re.sub(r'WEBVTT.*?\n\n', '', text, flags=re.DOTALL)
                    text = ' '.join(text.split())
                    return text, lang

    raise RuntimeError("yt-dlp: субтитры не найдены")


def get_video_title(video_id: str) -> str:
    """Получить название видео через yt-dlp (без скачивания)."""
    try:
        import yt_dlp
        url = f"https://www.youtube.com/watch?v={video_id}"
        with yt_dlp.YoutubeDL({'quiet': True, 'skip_download': True}) as ydl:
            info = ydl.extract_info(url, download=False)
            return info.get('title', 'Unknown')
    except Exception:
        return 'Unknown'


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Извлечь транскрипт YouTube видео"
    )
    parser.add_argument("url", help="YouTube URL")
    parser.add_argument("--timestamps", action="store_true", help="Добавить временные метки [MM:SS]")
    parser.add_argument("--out", help="Сохранить транскрипт в файл (по умолчанию — stdout)")
    parser.add_argument("--title", action="store_true", help="Получить название видео")
    args = parser.parse_args()

    # Извлечь ID
    video_id = extract_video_id(args.url)
    print(f"[INFO] Video ID: {video_id}", file=sys.stderr)

    # Название (опционально)
    if args.title:
        title = get_video_title(video_id)
        print(f"[INFO] Title: {title}", file=sys.stderr)
    else:
        title = None

    # Транскрипт
    print("[INFO] Получение транскрипта...", file=sys.stderr)
    try:
        transcript, lang = fetch_transcript(video_id, with_timestamps=args.timestamps)
        print(f"[INFO] Язык: {lang}, символов: {len(transcript)}", file=sys.stderr)
    except Exception as e1:
        print(f"[WARN] youtube-transcript-api: {e1}", file=sys.stderr)
        print("[INFO] Пробую yt-dlp fallback...", file=sys.stderr)
        try:
            transcript, lang = fetch_via_ytdlp(video_id)
            print(f"[INFO] yt-dlp: язык={lang}, символов={len(transcript)}", file=sys.stderr)
        except Exception as e2:
            print(f"[ERROR] Субтитры недоступны: {e2}", file=sys.stderr)
            print("[HINT] Возможно видео закрытое или субтитры отключены автором.", file=sys.stderr)
            sys.exit(1)

    # Заголовок для вывода
    header_lines = [
        f"URL: {args.url}",
        f"Video ID: {video_id}",
        f"Язык: {lang}",
        f"Символов: {len(transcript)}",
    ]
    if title:
        header_lines.insert(2, f"Название: {title}")

    header = "--- МЕТАДАННЫЕ ---\n" + "\n".join(header_lines) + "\n--- ТРАНСКРИПТ ---\n"
    output = header + transcript

    # Вывод
    if args.out:
        Path(args.out).write_text(output, encoding='utf-8')
        print(f"[OK] Сохранено в {args.out}", file=sys.stderr)
    else:
        print(output)


if __name__ == "__main__":
    main()
