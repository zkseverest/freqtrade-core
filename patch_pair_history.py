import pathlib, sys

path = pathlib.Path("/freqtrade/freqtrade/rpc/api_server/api_pair_history.py")
src = path.read_text()

# 1. Патч GET /pair_history — fallback на raw OHLCV при ошибке стратегии
old_get = (
    "    try:\n"
    "        return RPC._rpc_analysed_history_full(config_loc, pair, timeframe, exchange, None, False)\n"
    "    except Exception as e:\n"
    "        raise HTTPException(status_code=502, detail=str(e))"
)
new_get = (
    "    try:\n"
    "        return RPC._rpc_analysed_history_full(config_loc, pair, timeframe, exchange, None, False)\n"
    "    except Exception as e:\n"
    "        logger.warning(f\"Strategy analysis failed ({e}), falling back to raw OHLCV\")\n"
    "        config_loc.pop(\"strategy\", None)\n"
    "        try:\n"
    "            return RPC._rpc_analysed_history_full(config_loc, pair, timeframe, exchange, None, False)\n"
    "        except Exception as e2:\n"
    "            raise HTTPException(status_code=502, detail=str(e2))"
)

if old_get not in src:
    print("ERROR: GET patch point not found")
    sys.exit(1)
src = src.replace(old_get, new_get, 1)

# 2. Патч POST /pair_history — поддержка сигнатуры Freqtrade 2026.11 (со strategy_params и ConfigurationError)
old_post_new = (
    "    try:\n"
    "        return RPC._rpc_analysed_history_full(\n"
    "            config_loc,\n"
    "            payload.pair,\n"
    "            payload.timeframe,\n"
    "            exchange,\n"
    "            payload.columns,\n"
    "            payload.live_mode,\n"
    "            [dict(p) for p in (payload.strategy_params or [])],\n"
    "        )\n"
    "    except ConfigurationError as e:\n"
    "        raise HTTPException(status_code=400, detail=str(e))\n"
    "    except Exception as e:\n"
    "        logger.exception(\"Error in pair_history_filtered\")\n"
    "        raise HTTPException(status_code=502, detail=str(e))"
)
new_post_new = (
    "    try:\n"
    "        return RPC._rpc_analysed_history_full(\n"
    "            config_loc,\n"
    "            payload.pair,\n"
    "            payload.timeframe,\n"
    "            exchange,\n"
    "            payload.columns,\n"
    "            payload.live_mode,\n"
    "            [dict(p) for p in (payload.strategy_params or [])],\n"
    "        )\n"
    "    except ConfigurationError as e:\n"
    "        raise HTTPException(status_code=400, detail=str(e))\n"
    "    except Exception as e:\n"
    "        logger.warning(f\"Strategy analysis failed ({e}), falling back to raw OHLCV\")\n"
    "        config_loc.pop(\"strategy\", None)\n"
    "        try:\n"
    "            return RPC._rpc_analysed_history_full(\n"
    "                config_loc,\n"
    "                payload.pair,\n"
    "                payload.timeframe,\n"
    "                exchange,\n"
    "                payload.columns,\n"
    "                payload.live_mode,\n"
    "                [],\n"
    "            )\n"
    "        except Exception as e2:\n"
    "            logger.exception(\"Fallback to raw OHLCV also failed\")\n"
    "            raise HTTPException(status_code=502, detail=str(e2))"
)

if old_post_new not in src:
    print("ERROR: POST patch point not found")
    sys.exit(1)
src = src.replace(old_post_new, new_post_new, 1)

path.write_text(src)
print("api_pair_history.py patched OK (Freqtrade 2026.11)")
