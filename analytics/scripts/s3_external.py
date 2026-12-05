#!/usr/bin/env python3
"""
Тонкий S3-хелпер для внешних источников данных ветки FeatureSources.

Хранение построено в два тира под префиксом ``external/`` бакета Beget:
  external/raw/<kind>/<SYMBOL>-<kind>-5m.feather  — сырьё без потерь (один объект/символ)
  external/<kind>/<SYMBOL>-<kind>.feather          — пересобранный 1h feather (продукт)

Идея: сырьё живёт на S3 (пересобираемо), VPS-2 держит только компактный 1h-продукт,
который тянется по требованию перед train/backtest и удаляется после.

Доступ — через boto3 с ключами из ``backup/.env`` (как в backup/backup.py) либо из
переменных среды ``S3_ACCESS_KEY`` / ``S3_SECRET_KEY``. На VPS-2 те же объекты доступны
через уже настроенный rclone-remote ``beget:`` (см. scripts/vps2/README.md).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import boto3
from botocore.exceptions import ClientError

# ── Константы бакета (совпадают с backup/backup.py) ──────────────────────────
S3_ENDPOINT: str = "https://s3.ru1.storage.beget.cloud"
S3_BUCKET: str = "1659b4b9af66-laudable-luchia"
S3_REGION: str = "ru1"
EXTERNAL_PREFIX: str = "external"

# Корень проекта — на два уровня выше analytics/scripts/
BASE_DIR: Path = Path(__file__).resolve().parents[2]


def _load_env_credentials() -> tuple[str, str]:
    """Загружает ключи S3 из переменных среды или из backup/.env.

    Возвращает пару (access_key, secret_key). Кидает RuntimeError, если ключей нет.
    """
    ak: Optional[str] = os.environ.get("S3_ACCESS_KEY")
    sk: Optional[str] = os.environ.get("S3_SECRET_KEY")

    if not ak or not sk:
        env_file = BASE_DIR / "backup" / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
            ak = os.environ.get("S3_ACCESS_KEY")
            sk = os.environ.get("S3_SECRET_KEY")

    if not ak or not sk:
        raise RuntimeError(
            "S3_ACCESS_KEY / S3_SECRET_KEY не заданы — создайте backup/.env "
            "или экспортируйте переменные среды."
        )
    return ak, sk


def get_client():
    """Возвращает boto3-клиент S3, настроенный на бакет Beget."""
    ak, sk = _load_env_credentials()
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=ak,
        aws_secret_access_key=sk,
        region_name=S3_REGION,
    )


def raw_key(kind: str, symbol: str) -> str:
    """Ключ S3 для сырья: external/raw/<kind>/<SYMBOL>-<kind>-5m.feather."""
    return f"{EXTERNAL_PREFIX}/raw/{kind}/{symbol}-{kind}-5m.feather"


def assembled_key(kind: str, symbol: str) -> str:
    """Ключ S3 для продукта: external/<kind>/<SYMBOL>-<kind>.feather."""
    return f"{EXTERNAL_PREFIX}/{kind}/{symbol}-{kind}.feather"


def exists(s3, key: str) -> bool:
    """True, если объект с данным ключом существует в бакете."""
    try:
        s3.head_object(Bucket=S3_BUCKET, Key=key)
        return True
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
            return False
        raise


def upload(s3, local_path: Path, key: str) -> None:
    """Загружает локальный файл в S3 по ключу key."""
    size_mb = local_path.stat().st_size / 1024 / 1024
    s3.upload_file(str(local_path), S3_BUCKET, key, ExtraArgs={"StorageClass": "STANDARD"})
    print(f"  ↑ s3://{S3_BUCKET}/{key}  ({size_mb:.2f} MB)")


def download(s3, key: str, local_path: Path) -> bool:
    """Скачивает объект key в local_path. False, если объекта нет."""
    if not exists(s3, key):
        return False
    local_path.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(S3_BUCKET, key, str(local_path))
    return True


def list_external(s3, prefix: str = EXTERNAL_PREFIX) -> list[dict]:
    """Список объектов под префиксом (Key, Size, LastModified)."""
    out: list[dict] = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=prefix):
        out.extend(page.get("Contents", []))
    return out


if __name__ == "__main__":
    # Быстрый самотест: подключение + листинг external/
    cli = get_client()
    objs = list_external(cli)
    total = sum(o["Size"] for o in objs)
    print(f"external/: {len(objs)} объектов, {total/1e6:.2f} MB")
    for o in sorted(objs, key=lambda x: x["Key"]):
        print(f"  {o['Key']:<60} {o['Size']/1e6:8.3f} MB")
