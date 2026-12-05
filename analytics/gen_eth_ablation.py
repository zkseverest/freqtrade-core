"""
Генератор production FreqAI конфигов для ETH-solo group-ablation (v23_dtfl, always_on).
Базовый шаблон tcm_s4clean → ETH-solo, use_ppr_gate=false (ML-only), fl_groups=набор, feature_keep=[] (все фичи).
Запуск: cd /home/dev/trade && python3 analytics/gen_eth_ablation.py <mode>
  mode=pilot     — один пробный конфиг (проверка pipeline)
  mode=standalone <target> — по одному конфигу на каждую группу
"""
import json, copy, sys
from pathlib import Path

# Короткие уникальные теги для таргетов с общим префиксом (target[:6] сталкивается:
# dual_barrier vs dual_barrier_atr_norm оба → "dual_b").
SHORT_TAG = {"dual_barrier_atr_norm": "dbanrm", "realized_vol_ratio": "rvr",
             "parkinson_natr": "park", "bb_width_change": "bbw"}
# Теги dual-связок Пакета F (T1×T2): идентификаторы eth_D_<tag>_<label>_<group>
DUAL_TAG = {("extrema_smoothed", "atr_ratio"): "exd",
            ("traj_slope", "atr_ratio"): "tsd"}

BASE = json.load(open("user-data-ai/configs/tcmoney/config_tcm_s4clean_t05_off_bt.json"))
OUTDIR = Path("user-data-ai/configs/eth_ablation")
OUTDIR.mkdir(exist_ok=True)

# все группы с prod fl_-версией (для полного перебора); без отсутствующих в prod
PROD_GROUPS = ["momentum", "trend", "volatility", "volume", "returns", "regime",
               "microstructure", "macd_extended", "swing_position", "strategy_metrics",
               "impulse", "time", "sequence_patterns", "speed", "levels",
               "prediction_proxy", "ichimoku", "smart_money", "divergence", "multi_timeframe",
               # Пакет B: ордерфлоу (aggTrades перп+спот + 4×15м intrabar). Движок грузит feather
               # через _enrich_orderflow; данные ETH на VPS. Требуют orderflow-feather для пары.
               "orderflow", "orderflow_intrabar",
               # Ветка FeatureSources Ф2: позиционирование деривативов (OI/LSR/taker/basis/funding).
               # Движок грузит metrics/premium из {datadir}/external/ + funding через _enrich_positioning.
               "positioning",
               # Ветка FeatureSources Ф3: кросс-рыночные индексы (build_market_indices.py → feather).
               # Движок грузит market_indices.feather через _enrich_cross_market. Окно 2024-09-20…2026-05-28.
               "cross_market",
               # Ветка FeatureSources Ф4: медленный momentum + календарь событий (чистый OHLCV/статика).
               "tsmom_slow", "event_calendar"]


def make(target, groups, horizon, ident, timerange, min_sharpe=0.05,
         backtest_days=14, train_days=120, mot=1, traj_points=None,
         second_target="none", tf="1h", atr_period=14):
    c = copy.deepcopy(BASE)
    c["max_open_trades"] = mot
    c["exchange"]["pair_whitelist"] = ["ETH/USDT:USDT"]
    c["timerange"] = timerange
    c["timeframe"] = tf                  # solo15: 15m per-group разбивка
    fa = c["freqai"]
    fa["identifier"] = ident
    fa["train_period_days"] = train_days
    fa["backtest_period_days"] = backtest_days
    fa["use_ppr_gate"] = False          # ML-only always_on вход
    fa["use_sharpe_target"] = True
    fa["primary_target"] = target       # fwd_sharpe | multi_trajectory | ...
    fa["dt_second_target"] = second_target  # "none"=single | имя T2 (dual, Пакет F)
    fa["feature_mode"] = "fl_groups"
    fa["feature_groups"] = []           # инкумбент off
    fa["fl_groups"] = groups
    fa["feature_keep"] = []             # ВСЕ фичи групп (полный перебор)
    fa["feature_parameters"]["label_period_candles"] = horizon
    fa["feature_parameters"]["include_timeframes"] = [tf]   # один ТФ (solo15 → 15m)
    fa["feature_parameters"]["include_corr_pairlist"] = []  # одна пара (#28)
    fa["dt_params"] = {"horizon": horizon, "atr_period": atr_period}
    # Траекторные таргеты (traj_slope/traj_mono) — многогоризонтные точки наклона.
    # Задаём явно (по умолчанию движка [12,24,36,48]); для ETH-solo исключаем 12.
    if traj_points is not None:
        fa["dt_params"]["traj_points"] = traj_points
    fa["entry_params"] = {"min_sharpe_long": min_sharpe, "min_sharpe_short": min_sharpe}
    fa["target_params"] = {"N": horizon, "TP_K": 2.0, "SL_K": 1.0}
    return c


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if mode == "pilot":
        cfg = make("fwd_sharpe", ["trend", "volatility", "volume", "momentum", "regime", "returns"],
                   12, "eth_A_fs_pilot", "20250101-20260101", backtest_days=30)
        p = OUTDIR / "eth_A_fs_pilot.json"
        json.dump(cfg, open(p, "w"), indent=2, ensure_ascii=False)
        print(f"pilot: {p}  fl_groups={cfg['freqai']['fl_groups']}")
    elif mode == "standalone":
        target = sys.argv[2] if len(sys.argv) > 2 else "fwd_sharpe"
        # Опц. 3-й арг = timerange (для OOS forward: train(2025)→test 2026 = 20260101-20260623),
        # 4-й = метка идентификатора (solo|oos26). По умолчанию — 2025 in-sample (solo).
        timerange = sys.argv[3] if len(sys.argv) > 3 else "20250101-20260101"
        slabel = sys.argv[4] if len(sys.argv) > 4 else "solo"
        tag = "fs" if target == "fwd_sharpe" else SHORT_TAG.get(target, target[:6])
        # Траекторные таргеты: горизонты [24,36,48] (без 12), label = max горизонта.
        is_traj = target in ("traj_slope", "traj_mono")
        # Барьерные таргеты (Пакет B): горизонт окна first-hit = 24 (как в скрине MODEL 0.39).
        is_barrier = target in ("ppr_native_structural", "ppr_native_adx", "triple_barrier",
                                "dual_barrier", "dual_barrier_atr_norm", "atr_hit_21",
                                "excursion_atr", "extrema_smoothed")
        tp = [24, 36, 48] if is_traj else None
        hz = 48 if is_traj else (24 if is_barrier else 12)
        written = []
        for g in PROD_GROUPS:
            ident = f"eth_A_{tag}_{slabel}_{g}"
            cfg = make(target, [g], hz, ident, timerange,
                       backtest_days=14, traj_points=tp)
            p = OUTDIR / f"{ident}.json"
            json.dump(cfg, open(p, "w"), indent=2, ensure_ascii=False)
            written.append(p.name)
        print(f"standalone {target}: {len(written)} конфигов в {OUTDIR}")
    elif mode == "combo":
        # ОДНА a-priori комбинация групп (анти-переоптимизация: состав задан заранее).
        # combo <target> <g1,g2,...> [timerange] [label]
        target = sys.argv[2]
        groups = sys.argv[3].split(",")
        timerange = sys.argv[4] if len(sys.argv) > 4 else "20250101-20260101"
        slabel = sys.argv[5] if len(sys.argv) > 5 else "combo"
        tag = "fs" if target == "fwd_sharpe" else SHORT_TAG.get(target, target[:6])
        is_traj = target in ("traj_slope", "traj_mono")
        tp = [24, 36, 48] if is_traj else None
        hz = 48 if is_traj else 12
        ident = f"eth_A_{tag}_{slabel}"
        cfg = make(target, groups, hz, ident, timerange, backtest_days=14, traj_points=tp)
        p = OUTDIR / f"{ident}.json"
        json.dump(cfg, open(p, "w"), indent=2, ensure_ascii=False)
        print(f"combo {target} [{','.join(groups)}] {timerange}: {p} (id={ident})")
    elif mode == "dual":
        # Пакет F, Этап 1: по-групповая абляция DUAL-конфигом (T1×T2, обе головы в TensorBoard).
        # dual <t1> <t2> [timerange] [label]
        t1 = sys.argv[2]
        t2 = sys.argv[3]
        timerange = sys.argv[4] if len(sys.argv) > 4 else "20250101-20260101"
        slabel = sys.argv[5] if len(sys.argv) > 5 else "solo"
        tag = DUAL_TAG.get((t1, t2), f"{SHORT_TAG.get(t1, t1[:4])}x{SHORT_TAG.get(t2, t2[:4])}")
        is_traj = t1 in ("traj_slope", "traj_mono")
        tp = [24, 36, 48] if is_traj else None
        # extrema: order = dt_horizon = 24 (денежный оптимум DT-исследования); traj: label = max точки
        hz = 48 if is_traj else 24
        written = []
        for g in PROD_GROUPS:
            ident = f"eth_D_{tag}_{slabel}_{g}"
            cfg = make(t1, [g], hz, ident, timerange, backtest_days=14,
                       traj_points=tp, second_target=t2)
            pth = OUTDIR / f"{ident}.json"
            json.dump(cfg, open(pth, "w"), indent=2, ensure_ascii=False)
            written.append(pth.name)
        print(f"dual {t1}×{t2} ({slabel}): {len(written)} конфигов, tag={tag}, hz={hz}")
    elif mode == "solo15":
        # ПАКЕТ H / E2-разбор: per-group IC на 15m (train_120, горизонты E2 в свечах = тот же
        # горизонт-в-ЧАСАХ, что 1h-матрица §6.1). solo15 <target> [is|oos]
        # Цель — вскрыть, какая группа несёт сигнал 15m (монолит 397ф прячет).
        target = sys.argv[2] if len(sys.argv) > 2 else "atr_ratio"
        label = sys.argv[3] if len(sys.argv) > 3 else "is"
        timerange = "20250101-20260101" if label == "is" else "20260101-20260623"
        # 17 групп пула E2 (без внешних данных / ichimoku / mtf), atr_period=56 (14×4 под 15m)
        E2_GROUPS = ["volatility", "time", "impulse", "momentum", "microstructure",
                     "swing_position", "smart_money", "volume", "returns", "trend",
                     "levels", "macd_extended", "sequence_patterns", "speed",
                     "divergence", "regime", "prediction_proxy"]
        # Горизонты E2 в свечах 15m (тот же горизонт-в-часах): ar/fs 48=12h, rp 96=24h, ts traj
        HZ15 = {"atr_ratio": (48, None), "regime_persistence": (96, None),
                "fwd_sharpe": (48, None), "traj_slope": (96, [32, 48, 96])}
        hz, tp = HZ15.get(target, (48, None))
        tag = "fs" if target == "fwd_sharpe" else SHORT_TAG.get(target, target[:6])
        written = []
        for g in E2_GROUPS:
            ident = f"eth_A15_{tag}_{label}_{g}"
            cfg = make(target, [g], hz, ident, timerange, backtest_days=14,
                       train_days=120, traj_points=tp, tf="15m", atr_period=56)
            p = OUTDIR / f"{ident}.json"
            json.dump(cfg, open(p, "w"), indent=2, ensure_ascii=False)
            written.append(p.name)
        print(f"solo15 {target}/{label}: {len(written)} конфигов (15m, train120, hz={hz}) в {OUTDIR}")
    else:
        print("mode: pilot | standalone <target> [timerange] [label] | combo <target> <g1,g2> [tr] [label] | dual <t1> <t2> [tr] [label] | solo15 <target> [is|oos]")


if __name__ == "__main__":
    main()
