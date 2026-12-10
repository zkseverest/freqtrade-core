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

# 3. Патч POST /backtest/history/{file}/{strategy}/pair_history (api_backtest.py)
bt_path = pathlib.Path("/freqtrade/freqtrade/rpc/api_server/api_backtest.py")
bt_src = bt_path.read_text()

old_bt = (
    "        # The strategy is imported lazily, so the directory must exist for the whole call.\n"
    "        with backtest_strategy_dir(file_abs, strategy) as strategy_dir:\n"
    "            config_loc[\"strategy_path\"] = str(strategy_dir)\n"
    "            exchange = get_exchange(config_loc)\n"
    "            validate_config_consistency(config_loc)\n"
    "\n"
    "            return RPC._rpc_analysed_history_full(\n"
    "                config_loc, payload.pair, timeframe, exchange, payload.columns, False\n"
    "            )"
)
new_bt = (
    "        # Перенос кастомных секций стратегии (mr, macross_pairs, grid и т.п.) для корректных графиков\n"
    "        for _k in (\"mr\", \"macross_pairs\", \"macross\", \"grid\", \"gr\", \"jks\", \"extrema\"):\n"
    "            if _k in bt_config:\n"
    "                config_loc[_k] = deepcopy(bt_config[_k])\n"
    "        if isinstance(config_loc.get(\"mr\"), dict):\n"
    "            # Для графика 1 пары отключаем тяжёлый MR-POOL кэш (индикаторы строит MRRangeBaseline)\n"
    "            config_loc[\"mr\"].pop(\"pool\", None)\n"
    "            _aq = config_loc[\"mr\"].get(\"atrq\")\n"
    "            if isinstance(_aq, dict) and _aq.get(\"events\") and not Path(str(_aq[\"events\"])).exists():\n"
    "                _aq.pop(\"events\", None)\n"
    "        # The strategy is imported lazily, so the directory must exist for the whole call.\n"
    "        with backtest_strategy_dir(file_abs, strategy) as strategy_dir:\n"
    "            _mr_feat = Path(\"/freqtrade/user_data/strategies_mr/MRRangePooled_features.json\")\n"
    "            if _mr_feat.exists() and not (strategy_dir / _mr_feat.name).exists():\n"
    "                (strategy_dir / _mr_feat.name).symlink_to(_mr_feat)\n"
    "            config_loc[\"strategy_path\"] = str(strategy_dir)\n"
    "            exchange = get_exchange(config_loc)\n"
    "            validate_config_consistency(config_loc)\n"
    "\n"
    "            try:\n"
    "                return RPC._rpc_analysed_history_full(\n"
    "                    config_loc, payload.pair, timeframe, exchange, payload.columns, False\n"
    "                )\n"
    "            except Exception as _e:\n"
    "                logger.warning(\n"
    "                    f\"Backtest strategy analysis failed for {strategy} ({_e}), falling back to raw OHLCV\"\n"
    "                )\n"
    "                config_loc.pop(\"strategy\", None)\n"
    "                return RPC._rpc_analysed_history_full(\n"
    "                    config_loc, payload.pair, timeframe, exchange, payload.columns, False\n"
    "                )"
)

if old_bt not in bt_src:
    print("ERROR: api_backtest pair_history patch point not found")
    sys.exit(1)
bt_src = bt_src.replace(old_bt, new_bt, 1)
bt_path.write_text(bt_src)
print("api_backtest.py patched OK (Freqtrade 2026.11)")
