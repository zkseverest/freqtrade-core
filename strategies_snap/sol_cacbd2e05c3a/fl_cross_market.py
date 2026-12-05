"""
Группа cross_market (ветка FeatureSources, Ф3).

Механизм (§4): information diffusion (BTC ведёт альты, лаг минуты–часы); breadth/корреляция =
режим risk-on/off; относительная сила = кросс-секционный контекст пары.

Источник — feather `external/market_indices.feather` (build_market_indices.py, Variant C),
подмешивается upstream (cli.py `market_indices` / движок `_enrich_cross_market`). Индексные
колонки xm_* общие; per-pair ранг приходит как xm_rs_rank_168; относительные фичи
(rel_strength/btc_beta) считаются здесь из df (ретёрны пары) + basket/btc-колонок feather.
Нет xm_breadth_ema50 → группа тихо пуста.

Lookahead-safe: индексы из закрытых баров (build_market_indices), тот же 1h-бар, что и остальные
OHLCV-группы (volatility/trend) → БЕЗ доп. shift (в отличие от positioning: OHLCV не публикуется с лагом).
Обёртки §3.3: btc_ret/ethbtc/rel — clip; disp нестационарна → z-score; breadth/rank — [0,1] passthrough.
"""
import numpy as np
import pandas as pd

GROUP = "cross_market"
EPS = 1e-9


def _z(s: pd.Series, w: int) -> pd.Series:
    return (s - s.rolling(w, min_periods=w // 2).mean()) / \
           (s.rolling(w, min_periods=w // 2).std() + EPS)


def _atr_pct(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period // 2).mean() / (c + EPS)


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if "xm_breadth_ema50" not in df.columns:
        return out

    # ── индексные (контекст рынка) ──────────────────────────────────────────
    out["btc_ret_1"] = df["xm_btc_ret_1"].clip(-0.1, 0.1)
    out["btc_ret_4"] = df["xm_btc_ret_4"].clip(-0.15, 0.15)
    out["btc_ret_24"] = df["xm_btc_ret_24"].clip(-0.3, 0.3)
    out["ethbtc_trend_24"] = df["xm_ethbtc_trend_24"].clip(-0.3, 0.3)
    out["breadth_ema50"] = df["xm_breadth_ema50"]                 # [0,1]
    out["breadth_ret24"] = df["xm_breadth_ret24"]                 # [0,1]
    out["avg_corr_72"] = df["xm_avg_corr_72"].clip(-1, 1)
    out["disp_24_z"] = _z(df["xm_disp_24"], 168).clip(-4, 4)      # дисперсия нестационарна → z

    # ── относительная сила пары (ret пары − ret корзины, ÷ATR·√w) ───────────
    close = df["close"]
    atrp = _atr_pct(df)
    for w in (24, 72, 168):
        pair_ret = close.pct_change(w)
        norm = atrp * np.sqrt(w) + EPS
        rel = (pair_ret - df[f"xm_basket_ret_{w}"]) / norm
        out[f"rel_strength_{w}"] = rel.clip(-6, 6)

    # ── rolling-бета пары к BTC (168h) ──────────────────────────────────────
    pr = close.pct_change(1)
    br = df["xm_btc_ret_1"]
    cov = pr.rolling(168, min_periods=84).cov(br)
    var = br.rolling(168, min_periods=84).var()
    out["btc_beta_168"] = (cov / (var + EPS)).clip(-3, 3)

    # ── кросс-секционный ранг пары (из feather) ─────────────────────────────
    if "xm_rs_rank_168" in df.columns:
        out["rs_rank_168"] = df["xm_rs_rank_168"].fillna(0.5)

    return out
