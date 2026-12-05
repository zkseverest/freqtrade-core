"""
Feature Lab CLI.
Запуск:
    python -m feature_lab.cli run --config feature_lab/configs/<name>.yaml
"""
import argparse
import importlib
from pathlib import Path
from datetime import datetime

import pandas as pd
import yaml

from target_lab.core.data import load_feather
from feature_lab.core.pipeline import build_all_groups, run_selection
from feature_lab.core.report import write_outputs
from signals import resolve_mask
from feature_lab.core.plots import (
    plot_funnel, plot_corr_heatmap, plot_clustermap, plot_pca,
    plot_importance_bars, plot_mi_vs_perm, plot_vif,
    plot_features_timeseries, plot_target_joint, plot_group_survival,
)


def _generate_plots(run_dir: Path, df: pd.DataFrame, X_quality: pd.DataFrame,
                    X_after_corr: pd.DataFrame, X_full: pd.DataFrame,
                    y: pd.Series, stages: dict):
    """Все визуализации Feature Lab."""
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    mi_series = pd.Series(stages.get("mi_scores", {}))
    perm_series = pd.Series(stages.get("perm_scores", {}))
    vif_series = pd.Series(stages.get("vif", {}))
    final = stages.get("final_features", [])

    plot_funnel(stages, plots_dir / "01_funnel.png")
    plot_group_survival(list(X_full.columns), final, plots_dir / "02_group_survival.png")
    plot_corr_heatmap(X_quality, plots_dir / "03_corr_before.png",
                      "Correlation BEFORE pruning")
    plot_corr_heatmap(X_after_corr, plots_dir / "04_corr_after.png",
                      "Correlation AFTER pruning (>0.95 removed)")
    plot_clustermap(X_after_corr, plots_dir / "05_clustermap.png")
    plot_pca(X_after_corr, y, plots_dir / "06_pca.png")
    plot_importance_bars(mi_series, plots_dir / "07_mi_top.png",
                         "Mutual Information top-30", color="steelblue")
    plot_importance_bars(perm_series, plots_dir / "08_perm_top.png",
                         "Permutation importance top-30", color="darkorange")
    plot_mi_vs_perm(mi_series, perm_series, plots_dir / "09_mi_vs_perm.png", final)
    plot_vif(vif_series, plots_dir / "10_vif.png")
    plot_features_timeseries(df["close"], X_full, final,
                             plots_dir / "11_features_timeseries.png")
    plot_target_joint(X_full, y, final, plots_dir)


def _load_orderflow_feather(of_dir: str, symbol: str, market: str,
                            index: pd.Index) -> pd.DataFrame | None:
    """
    Грузит один ордерфлоу-feather и выравнивает на индекс свечей.
    Возвращает df с колонками taker_buy/sell_vol, delta, total_vol, n_trades, vwap
    или None, если файла нет.
    """
    path = Path(of_dir) / f"{symbol}-{market}-orderflow_aggtrades-1h.feather"
    if not path.exists():
        return None
    ofdf = pd.read_feather(path)
    ofdf["date"] = pd.to_datetime(ofdf["date"], utc=True)
    ofdf = ofdf.set_index("date").sort_index()
    return ofdf.reindex(index)


def _mix_orderflow(df: pd.DataFrame, of_dir: str, cfg: dict) -> None:
    """
    Подмешивает колонки ордерфлоу в df (in-place) с префиксом of_.
    Перп обязателен (market из cfg['orderflow_market'], дефолт 'um');
    спот ('spot') — опционален, колонки получают суффикс _spot.
    """
    symbol = cfg["pair"].split(":")[0].replace("/", "")  # ETH/USDT:USDT → ETHUSDT
    market = cfg.get("orderflow_market", "um")
    rename = {"taker_buy_vol": "of_taker_buy", "taker_sell_vol": "of_taker_sell",
              "delta": "of_delta", "total_vol": "of_total_vol",
              "n_trades": "of_ntrades", "vwap": "of_vwap"}

    perp = _load_orderflow_feather(of_dir, symbol, market, df.index)
    if perp is None:
        print(f"   ⚠ Ордерфлоу {symbol}-{market} не найден в {of_dir} — группа orderflow пропущена")
        return
    for src, dst in rename.items():
        df[dst] = perp[src]
    print(f"   Ордерфлоу {symbol}-{market} подмешан ({perp['delta'].notna().sum()}/{len(df)} баров)")

    spot = _load_orderflow_feather(of_dir, symbol, "spot", df.index)
    if spot is not None:
        for src, dst in rename.items():
            df[f"{dst}_spot"] = spot[src]
        print(f"   Ордерфлоу {symbol}-spot подмешан (кросс-рыночные признаки активны)")


def _load_ext_feather(external_dir: str, kind: str, symbol: str,
                      index: pd.Index) -> "pd.DataFrame | None":
    """Грузит external/<kind>/<SYMBOL>-<kind>.feather и выравнивает на индекс свечей."""
    path = Path(external_dir) / kind / f"{symbol}-{kind}.feather"
    if not path.exists():
        return None
    d = pd.read_feather(path)
    d["date"] = pd.to_datetime(d["date"], utc=True)
    return d.set_index("date").sort_index().reindex(index)


def _load_funding_1h(cfg: dict, index: pd.Index) -> "pd.Series | None":
    """Funding settlement (8h) → 1h-сетка через union-ffill (past-only), выравнивание на index.
    Эталон — движок _add_funding_rate: значение в колонке `open`."""
    pair_tag = cfg["pair"].replace("/", "_").replace(":", "_")  # ETH/USDT:USDT→ETH_USDT_USDT
    path = (Path(cfg["userdata_dir"]) / "data" / cfg["exchange"] / "futures"
            / f"{pair_tag}-1h-funding_rate.feather")
    if not path.exists():
        return None
    fr = pd.read_feather(path)
    fr["date"] = pd.to_datetime(fr["date"], utc=True)
    funding = fr.set_index("date").sort_index()["open"]
    union = funding.index.union(index)
    return funding.reindex(union).ffill().reindex(index)


def _mix_positioning(df: pd.DataFrame, external_dir: str, cfg: dict) -> None:
    """Подмешивает сырьё позиционирования (metrics/premium/funding) в df (in-place).
    Колонки pos_* используются группой positioning. Availability-aligned на верх часа —
    лаг shift(1)+ffill≤2h применяет сама группа build() (идентичность lab↔prod, #30).
    Нет metrics → группа positioning тихо пропускается."""
    symbol = cfg["pair"].split(":")[0].replace("/", "")  # ETH/USDT:USDT → ETHUSDT
    m = _load_ext_feather(external_dir, "metrics", symbol, df.index)
    if m is None:
        print(f"   ⚠ metrics {symbol} не найден в {external_dir} — группа positioning пропущена")
        return
    df["pos_oi"] = m["sum_open_interest"]
    df["pos_oi_value"] = m["sum_open_interest_value"]
    df["pos_lsr_top_cnt"] = m["count_toptrader_long_short_ratio"]
    df["pos_lsr_top"] = m["sum_toptrader_long_short_ratio"]
    df["pos_lsr_glob"] = m["count_long_short_ratio"]
    df["pos_taker"] = m["sum_taker_long_short_vol_ratio"]
    print(f"   Positioning metrics {symbol} подмешан "
          f"({df['pos_oi'].notna().sum()}/{len(df)} баров)")
    p = _load_ext_feather(external_dir, "premium", symbol, df.index)
    if p is not None:
        df["pos_basis_raw"] = p["premium"]
    funding = _load_funding_1h(cfg, df.index)
    if funding is not None:
        df["pos_funding"] = funding
        print(f"   Positioning funding подмешан ({funding.notna().sum()}/{len(df)} баров)")


def _mix_cross_market(df: pd.DataFrame, indices_path: str, cfg: dict) -> None:
    """Подмешивает кросс-рыночные индексы (для группы cross_market) в df (in-place).
    Индексные xm_* — общие; per-pair ранг xm_rank168__<SYM> → xm_rs_rank_168.
    BTC-пара: btc_ret обнуляется. Нет feather → cross_market тихо пропускается."""
    path = Path(indices_path)
    if not path.exists():
        print(f"   ⚠ market_indices не найден в {indices_path} — cross_market пропущена")
        return
    mi = pd.read_feather(path)
    mi["date"] = pd.to_datetime(mi["date"], utc=True)
    mi = mi.set_index("date").sort_index()
    sym = cfg["pair"].split(":")[0].replace("/", "")  # ETH/USDT:USDT → ETHUSDT
    idx_cols = [c for c in mi.columns if c.startswith("xm_") and "__" not in c]
    for c in idx_cols:
        df[c] = mi[c].reindex(df.index)
    if sym == "BTCUSDT":
        for c in ("xm_btc_ret_1", "xm_btc_ret_4", "xm_btc_ret_24"):
            df[c] = 0.0
    rc = f"xm_rank168__{sym}"
    if rc in mi.columns:
        df["xm_rs_rank_168"] = mi[rc].reindex(df.index)
    print(f"   cross_market indices подмешаны "
          f"({df['xm_breadth_ema50'].notna().sum()}/{len(df)} баров, ранг={'да' if rc in mi.columns else 'нет'})")


def _mix_cross_market(df: pd.DataFrame, indices_path: str, cfg: dict) -> None:
    """Подмешивает кросс-рыночные индексы (для группы cross_market) в df (in-place).
    Индексные xm_* — общие; per-pair ранг xm_rank168__<SYM> → xm_rs_rank_168.
    BTC-пара: btc_ret обнуляется. Нет feather → cross_market тихо пропускается."""
    path = Path(indices_path)
    if not path.exists():
        print(f"   ⚠ market_indices не найден в {indices_path} — cross_market пропущена")
        return
    mi = pd.read_feather(path)
    mi["date"] = pd.to_datetime(mi["date"], utc=True)
    mi = mi.set_index("date").sort_index()
    sym = cfg["pair"].split(":")[0].replace("/", "")  # ETH/USDT:USDT → ETHUSDT
    idx_cols = [c for c in mi.columns if c.startswith("xm_") and "__" not in c]
    for c in idx_cols:
        df[c] = mi[c].reindex(df.index)
    if sym == "BTCUSDT":
        for c in ("xm_btc_ret_1", "xm_btc_ret_4", "xm_btc_ret_24"):
            df[c] = 0.0
    rc = f"xm_rank168__{sym}"
    if rc in mi.columns:
        df["xm_rs_rank_168"] = mi[rc].reindex(df.index)
    print(f"   cross_market indices подмешаны "
          f"({df['xm_breadth_ema50'].notna().sum()}/{len(df)} баров, ранг={'да' if rc in mi.columns else 'нет'})")


def _mix_pair_indices(df: pd.DataFrame, indices_dir: str, cfg: dict) -> None:
    """Подмешивает индексы и признаки группы inter_pair_indices (in-place; фабрика Grid_1h4h_P6, блок C2).
    Каталог indices_dir: idx_1h.feather (общие ix_*), idx_pairs_1h.feather (ix_<признак>__<SYM> → ix_<признак> для пары конфига).
    Таблицы часовые (закрытые бары); бару ТФ k ч [T, T + k) — значение часа T + k − 1 (`analytics.signals.grid_ix.tf_align`).
    Нет каталога / файлов → группа тихо пуста."""
    try:
        from analytics.signals import grid_ix
    except ImportError:                                  # запуск из analytics/ (python -m feature_lab.cli) без корня проекта в sys.path
        from signals import grid_ix
    base = Path(indices_dir)
    p_common, p_pairs = base / "idx_1h.feather", base / "idx_pairs_1h.feather"
    if not p_common.exists():
        print(f"   ⚠ pair_indices не найден в {indices_dir} — inter_pair_indices пропущена")
        return
    k = int(str(cfg["timeframe"]).rstrip("h"))
    common = pd.read_feather(p_common)
    common["date"] = pd.to_datetime(common["date"], utc=True)
    al = grid_ix.tf_align(common.set_index("date").sort_index(), df.index, k)
    for c in al.columns:
        df[c] = al[c].values
    n_pair = 0
    if p_pairs.exists():
        sym = cfg["pair"].split(":")[0].replace("/", "")  # ETH/USDT:USDT → ETHUSDT
        pw = pd.read_feather(p_pairs)
        pw["date"] = pd.to_datetime(pw["date"], utc=True)
        cols = [c for c in pw.columns if c.endswith(f"__{sym}")]
        if cols:
            alp = grid_ix.tf_align(pw.set_index("date").sort_index()[cols], df.index, k)
            for c in cols:
                df[c.split("__")[0]] = alp[c].values
            n_pair = len(cols)
    print(f"   inter_pair_indices подмешаны ({al.shape[1]} общих, {n_pair} пара/MAJ; "
          f"{int(al.iloc[:, 0].notna().sum())}/{len(df)} баров, ТФ {k}h)")


def run(config_path: str):
    cfg = yaml.safe_load(Path(config_path).read_text())

    # Загрузка свечей через target_lab.data (тот же путь, что использует Target Lab)
    df = load_feather(
        cfg["userdata_dir"], cfg["exchange"], cfg["pair"],
        cfg["timeframe"], cfg.get("candle_type", "futures"),
        cfg.get("timerange"),
    )

    # Опционально: подмешиваем объём спотовой пары (для группы volume).
    # Спот-пара деривируется из перп-пары: "BTC/USDT:USDT" → "BTC/USDT".
    # Спот обычно лежит в отдельном userdata (обычный контейнер, не FreqAI).
    spot_userdata = cfg.get("spot_userdata_dir")
    if spot_userdata:
        spot_pair = cfg["pair"].split(":")[0]  # отбрасываем ":USDT"
        try:
            spot_df = load_feather(
                spot_userdata, cfg["exchange"], spot_pair,
                cfg["timeframe"], candle_type="spot",
                timerange=cfg.get("timerange"),
            )
            # Выравниваем спот-объём на индекс перпа (оба 1h, индекс — date)
            df["vol_spot"] = spot_df["volume"].reindex(df.index)
            # Спот-цены для VWAP (typical price = hlc3 спота)
            for col in ("high", "low", "close"):
                df[f"{col}_spot"] = spot_df[col].reindex(df.index)
            print(f"   Spot volume+OHLC подмешан из {spot_pair} "
                  f"({df['vol_spot'].notna().sum()}/{len(df)} баров)")
        except FileNotFoundError:
            print(f"   ⚠ Спот-данные {spot_pair} не найдены в {spot_userdata} — "
                  f"спот-признаки пропущены")

    # Опционально: подмешиваем ордерфлоу из aggTrades (для группы orderflow).
    # Файлы: <orderflow_dir>/<SYMBOL>-<market>-orderflow_aggtrades-1h.feather,
    # SYMBOL деривируется из перп-пары "ETH/USDT:USDT" → "ETHUSDT".
    # Перп (market=um по умолчанию) — обязателен; спот (market=spot) — опционален.
    of_dir = cfg.get("orderflow_dir")
    if of_dir:
        _mix_orderflow(df, of_dir, cfg)

    # Опционально: подмешиваем сырьё позиционирования деривативов (для группы positioning).
    # external_dir/<kind>/<SYMBOL>-<kind>.feather (kind: metrics, premium) + funding из futures.
    external_dir = cfg.get("external_dir")
    if external_dir:
        _mix_positioning(df, external_dir, cfg)

    # Опционально: кросс-рыночные индексы (для группы cross_market) из одного feather.
    market_indices = cfg.get("market_indices")
    if market_indices:
        _mix_cross_market(df, market_indices, cfg)

    # Опционально: индексы рынка и «пара против индекса» (для группы inter_pair_indices) — каталог build_indices.py.
    pair_indices = cfg.get("pair_indices")
    if pair_indices:
        _mix_pair_indices(df, pair_indices, cfg)

    # Таргет вычисляем через тот же target_lab.targets — синхронизация лабораторий
    tmod = importlib.import_module(f"target_lab.targets.{cfg['target']['module']}")
    y = tmod.compute(df, **cfg["target"]["params"])

    # Построение фич по группам (на полном df — нужен временной контекст)
    groups = cfg.get("groups", ["momentum", "trend", "volatility", "volume"])
    raw, reduced = build_all_groups(df, groups)
    X = reduced if cfg.get("use_reduced", True) else raw

    if X.empty:
        raise RuntimeError("Не сгенерировано ни одной фичи (проверь group_modules)")

    # Маска: оставляем только строки где паттерн активен.
    # Фичи строились на полном df (правильно — нужен контекст), а отбираем на паттерн-барах.
    mask_spec = cfg.get("mask")
    if mask_spec:
        mask = resolve_mask(mask_spec, df)
        # Выравниваем индексы X и y перед фильтрацией
        common_idx = X.index.intersection(y.dropna().index).intersection(mask.index[mask])
        X = X.loc[common_idx]
        y = y.loc[common_idx]
        active = len(common_idx)
        total = len(df)
        print(f"   Mask '{mask_spec}': {active}/{total} паттерн-баров ({100*active/total:.1f}%)")

    # Сохраняем промежуточные X для визуализаций
    sel_cfg = cfg.get("selection", {})
    # фильтр качества (отдельно для plot)
    from feature_lab.core.selection import drop_low_quality, drop_correlated
    X_quality = drop_low_quality(X, max_nan_ratio=sel_cfg.get("max_nan_ratio", 0.3))
    X_after_corr, _ = drop_correlated(X_quality, threshold=sel_cfg.get("corr_threshold", 0.95))

    # Полный pipeline (повторяет drop_low_quality + drop_correlated внутри)
    stages = run_selection(X, y, sel_cfg)

    # Папка прогона
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path("runs/feature_lab") / f"{stamp}_{cfg['name']}"
    run_dir.mkdir(parents=True, exist_ok=True)

    _generate_plots(run_dir, df, X_quality, X_after_corr, X, y, stages)
    write_outputs(run_dir, cfg, stages, target_info=cfg["target"])

    from feature_lab.core.report import verdict_from_stages
    v = verdict_from_stages(stages)
    print(f"✅ Done: {run_dir}/report.md")
    print(f"   Decision: {v['decision']} "
          f"(final={v['count']}, top_perm={v['top_perm']:.5f}, max_vif={v['max_vif']:.2f})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.config)


if __name__ == "__main__":
    main()