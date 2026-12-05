"""
Генератор матрицы модификаций sharpe-only (таргет &-fwd_sharpe, БЕЗ tp).

Цель: сделать sharpe-only пригодным (исходно 17p дал +935$ но DD 50.5%, PF 1.14,
6/17 пар в минусе). Рычаги: селективность (порог min_sharpe), early stopping
(против переобучения), аблация strategy_metrics.

База: config_v16_dual_g3_sm_30p_bt.json (30 пар) → use_tp_target=false (только Шарп).
Все раны: 30 пар, N=24, seed=42, plot_FI=0/tb=false/save=false (диск), период задаёт раннер.

Запуск: cd /home/dev/trade/user-data-ai && python3 scripts/generate_v16_so_matrix.py
"""
import json
from pathlib import Path

ROOT = Path("/home/dev/trade/user-data-ai")
TEMPLATE = ROOT / "configs" / "v16" / "config_v16_dual_g3_sm_30p_bt.json"  # 30 пар
OUT = ROOT / "configs" / "v16"

# (id, feature_groups, min_sharpe, early_stopping_rounds|None, вопрос)
MATRIX = [
    ("so30_g3sm_t03",       ["baseline", "levels", "strategy_metrics"], 0.3, None, "базлайн (логика прошлого sharpe_only, но 30п+seed)"),
    ("so30_g3sm_t05",       ["baseline", "levels", "strategy_metrics"], 0.5, None, "порог↑ → ниже DD/выше качество?"),
    ("so30_g3sm_t07",       ["baseline", "levels", "strategy_metrics"], 0.7, None, "порог↑↑ — край селективности"),
    ("so30_g3sm_es100_t05", ["baseline", "levels", "strategy_metrics"], 0.5, 100,  "⭐ early stopping (против переобучения sm)"),
    ("so30_g3_t05",         ["baseline", "levels"],                     0.5, None, "БЕЗ strategy_metrics (проверка overfitting sm)"),
    ("so30_smonly_t05",     ["baseline", "strategy_metrics"],           0.5, None, "sm вместо levels (sm — топ-FI для Шарпа)"),
]


def main() -> None:
    base = json.loads(TEMPLATE.read_text())
    print(f"Матрица sharpe-only: {len(MATRIX)} ранов, 30 пар, таргет=&-fwd_sharpe\n")
    for name, groups, thr, es, q in MATRIX:
        cfg = json.loads(json.dumps(base))
        ident = f"v16_{name}"
        cfg["bot_name"] = ident
        cfg["strategy"] = "PPRFreqAI_1h_ATR_v16"
        # max_open_trades = число пар (капитал всё равно ограничит, см. журнал)
        cfg["max_open_trades"] = 30

        fr = cfg["freqai"]
        fr["identifier"] = ident
        fr["feature_groups"] = groups
        fr["use_sharpe_target"] = True
        fr["use_tp_target"] = False            # ← ТОЛЬКО Шарп
        fr["entry_params"] = {"min_sharpe_long": thr, "min_sharpe_short": thr}
        # Диск/скорость: без html-плотов, без tensorboard, без сохранения моделей
        fr["save_backtest_models"] = False
        fr["activate_tensorboard"] = False
        fr["feature_parameters"]["plot_feature_importances"] = 0
        # Воспроизводимость
        fr["model_training_parameters"]["seed"] = 42
        if es is not None:
            fr["model_training_parameters"]["early_stopping_rounds"] = es
        else:
            fr["model_training_parameters"].pop("early_stopping_rounds", None)

        (OUT / f"config_v16_{name}_bt.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))
        es_s = f"ES={es}" if es else "—"
        print(f"  {name:<22} groups={groups} thr={thr} {es_s:<6} | {q}")


if __name__ == "__main__":
    main()
