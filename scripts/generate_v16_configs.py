"""
Генератор конфигов матрицы v16 (двухтаргетная: TP/SL First-Hit + Forward Sharpe).

База: config_v15_g3_n24_t120_bt.json (победитель v15).
Меняем: identifier, bot_name, strategy, feature_groups, use_sharpe_target,
        entry_params, pair_whitelist (для 31p рана).

Запуск: cd /home/dev/trade/user-data-ai && python3 scripts/generate_v16_configs.py
Конфиги → configs/v16/config_v16_<name>_bt.json
"""
import json
from pathlib import Path

ROOT = Path("/home/dev/trade/user-data-ai")
TEMPLATE = ROOT / "configs" / "v15" / "config_v15_g3_n24_t120_bt.json"
OUT_DIR = ROOT / "configs" / "v16"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 17 пар v11b_filt17 (как в v15)
PAIRS_17 = [
    "1INCH/USDT:USDT", "TAO/USDT:USDT", "BAND/USDT:USDT", "FIL/USDT:USDT",
    "DOT/USDT:USDT", "BNB/USDT:USDT", "BCH/USDT:USDT", "IOTA/USDT:USDT",
    "QTUM/USDT:USDT", "XMR/USDT:USDT", "EGLD/USDT:USDT", "DOGE/USDT:USDT",
    "SUSHI/USDT:USDT", "TON/USDT:USDT", "ATOM/USDT:USDT", "SOL/USDT:USDT",
    "ZEC/USDT:USDT",
]
# +13 пар → 30 (superset проверенных 17; лидеры AND-правила из combo_trigger).
# DASH ИСКЛЮЧЁН: данные обрываются 2026-03-24 → поздние train-окна пустые →
# MinMaxScaler ValueError (0 samples). Это уронило 31p-ран в первой матрице.
PAIRS_30 = PAIRS_17 + [
    "AVAX/USDT:USDT", "BTC/USDT:USDT", "ETH/USDT:USDT", "XRP/USDT:USDT",
    "SUI/USDT:USDT", "ARPA/USDT:USDT", "AAVE/USDT:USDT",
    "ADA/USDT:USDT", "LINK/USDT:USDT", "NEAR/USDT:USDT", "HBAR/USDT:USDT",
    "OP/USDT:USDT", "LTC/USDT:USDT",
]

# Матрица: (name, feature_groups, use_sharpe_target, use_tp_target, pairs, max_open_trades)
MATRIX = [
    ("single_g3",       ["baseline", "levels"],                                False, True,  PAIRS_17, 17),
    ("dual_g3",         ["baseline", "levels"],                                True,  True,  PAIRS_17, 17),
    ("dual_g3_sm",      ["baseline", "levels", "strategy_metrics"],            True,  True,  PAIRS_17, 17),
    ("dual_g3sm_g7v2",  ["baseline", "levels", "strategy_metrics", "vol_regime_v2"], True, True, PAIRS_17, 17),
    ("dual_sm_only",    ["baseline", "strategy_metrics"],                      True,  True,  PAIRS_17, 17),
    # Широкая вселенная (30 пар, DASH исключён). Две версии для честного сравнения:
    ("dual_g3_sm_30p",  ["baseline", "levels", "strategy_metrics"],            True,  True,  PAIRS_30, 30),
    ("single_g3_30p",   ["baseline", "levels"],                                False, True,  PAIRS_30, 30),
    # SHARPE-ONLY: единственный таргет &-fwd_sharpe (нет multi-target конфликта).
    # Группы = топ-FI предикторы Шарпа (1d_atr_pct, sm_*, levels).
    ("sharpe_only",     ["baseline", "levels", "strategy_metrics"],            True,  False, PAIRS_17, 17),
]


def main() -> None:
    base = json.loads(TEMPLATE.read_text())
    for name, groups, use_sharpe, use_tp, pairs, max_open in MATRIX:
        cfg = json.loads(json.dumps(base))  # deep copy
        ident = f"v16_{name}"

        cfg["bot_name"] = ident
        cfg["strategy"] = "PPRFreqAI_1h_ATR_v16"
        cfg["max_open_trades"] = max_open
        cfg["exchange"]["pair_whitelist"] = pairs

        fr = cfg["freqai"]
        fr["identifier"] = ident
        fr["feature_groups"] = groups
        fr["use_sharpe_target"] = use_sharpe
        fr["use_tp_target"] = use_tp
        fr["entry_params"] = {"min_sharpe_long": 0.3, "min_sharpe_short": 0.3}
        # FI + TensorBoard — обязательно для матрицы
        fr["save_backtest_models"] = True
        fr["activate_tensorboard"] = True
        fr["feature_parameters"]["plot_feature_importances"] = 50
        # N=24, train=120 уже в шаблоне (победитель v15)

        out = OUT_DIR / f"config_v16_{name}_bt.json"
        out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
        print(f"✅ {out.name:<34} groups={groups} sharpe={use_sharpe} pairs={len(pairs)}")


if __name__ == "__main__":
    main()
