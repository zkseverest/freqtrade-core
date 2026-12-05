"""
Связка лаборатории с единым модулем «состояние сделки» движка MACross 2h (ветка MLExit, 25.09.2026).

Ядро гипотетической сделки сегмента и блок признаков `ma_trade_state` живут в ОДНОМ файле движка
`user-data-ai/strategies_macross2h/fl_ma_trade_state.py` (бриф §4, фаза 2: один файл для лаборатории
и движка). Маски `ma_cross_in_trade*.py`, метка `ma_state_continuation` и обёртка Feature Lab грузят его
отсюда по пути файла (`importlib`), не трогая `sys.path`, чтобы пакет `signals` лаборатории не подменился
копией движка. Путь переопределяется переменной окружения `MX_STRAT_DIR`.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

_DEFAULT_DIR = Path(__file__).resolve().parents[2] / "user-data-ai" / "strategies_macross2h"


def trade_state_module() -> ModuleType:
    """Модуль `fl_ma_trade_state` движка (кэшируется в sys.modules под своим именем)."""
    name = "fl_ma_trade_state"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(os.environ.get("MX_STRAT_DIR", str(_DEFAULT_DIR))) / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"не найден модуль состояния сделки: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
