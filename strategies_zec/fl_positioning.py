"""
Группа positioning (ветка FeatureSources, Ф2 — ГЛАВНАЯ ставка).

Механизм: перекос позиционирования деривативов = асимметрия будущих ВЫНУЖДЕННЫХ потоков
(crowded long → топливо сквиза вниз; deleverage-спайк = каскад прошёл). Класс уже
валидирован funding-претестом (лонг-MR при f<0 платит 3/3 периода).

Источник — подмешиваются upstream (cli.py `external_dir` / движок `_enrich_positioning`),
аналогично orderflow. Ожидаемые подмешанные колонки (сырьё, availability-aligned на верх часа):
    pos_oi          ← sum_open_interest              (metrics 5m→1h last)
    pos_oi_value    ← sum_open_interest_value
    pos_lsr_top_cnt ← count_toptrader_long_short_ratio (аккаунты топов)
    pos_lsr_top     ← sum_toptrader_long_short_ratio   (позиции топов)
    pos_lsr_glob    ← count_long_short_ratio            (аккаунты, вся биржа)
    pos_taker       ← sum_taker_long_short_vol_ratio
    pos_basis_raw   ← premium index close (доля)
    pos_funding     ← funding rate settlement (8h→1h ffill, past-only)
Нет pos_oi → группа тихо пуста (паттерн orderflow/derivatives).

Lookahead (§3.1): ВНУТРИ build() к каждому сырому входу применяется ffill(limit=2)=≤2h
(заделка дырок metrics) + shift(1) = защитный лаг ≥1 бар («значение последнего ЗАКРЫТОГО
часа»). Лаг здесь, а НЕ в mix — чтобы lab и prod-копия (fl_positioning.py) были идентичны
(Ошибка #30). Обёртки (z-score/clip/pctl) — по §4.
"""
import numpy as np
import pandas as pd

GROUP = "positioning"

EPS = 1e-9
# Сырые входы, к которым применяется единый ffill≤2h + shift(1)
_RAW_INPUTS = ["pos_oi", "pos_oi_value", "pos_lsr_top_cnt", "pos_lsr_top",
               "pos_lsr_glob", "pos_taker", "pos_basis_raw", "pos_funding"]


def _z(s: pd.Series, w: int) -> pd.Series:
    """Rolling z-score (past-only)."""
    return (s - s.rolling(w, min_periods=w // 2).mean()) / \
           (s.rolling(w, min_periods=w // 2).std() + EPS)


def _atr_pct(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR/close на своём df (без внешних libs, past-only)."""
    h, l, c = df["high"], df["low"], df["close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period // 2).mean() / (c + EPS)


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    # Без подмешанного OI группа пропускается (как orderflow/derivatives без данных)
    if "pos_oi" not in df.columns:
        return out

    # Единый lookahead-барьер: ffill≤2h (дырки metrics) + shift(1) (лаг ≥1 бар).
    inp: dict[str, pd.Series] = {}
    for col in _RAW_INPUTS:
        if col in df.columns:
            inp[col] = df[col].ffill(limit=2).shift(1)
        else:
            inp[col] = pd.Series(np.nan, index=df.index)
    oi = inp["pos_oi"]
    oi_value = inp["pos_oi_value"]
    lsr_top = inp["pos_lsr_top"]
    lsr_glob = inp["pos_lsr_glob"]
    taker = inp["pos_taker"]
    basis_raw = inp["pos_basis_raw"]
    funding = inp["pos_funding"]
    close = df["close"]
    atrp = _atr_pct(df)

    # ── OI-блок ──────────────────────────────────────────────────────────────
    out["oi_z_100"] = _z(oi, 100).clip(-4, 4)
    out["oi_chg_1"] = oi.pct_change(1).clip(-0.2, 0.2)
    oi_chg_24 = oi.pct_change(24).clip(-0.2, 0.2)
    out["oi_chg_24"] = oi_chg_24
    # OI_value (quote/USD) / оборот 24h в quote (volume базовый × close)
    quote_vol_24 = (df["volume"] * close).rolling(24, min_periods=12).sum()
    out["oi_value_ratio"] = (oi_value / (quote_vol_24 + EPS)).clip(0, 5).fillna(1.0)
    # deleverage-спайк: OI↓>2% за 1h И |ret|>1.5·ATR (каскад ликвидаций прошёл)
    ret1 = close.pct_change(1)
    out["deleverage_spike"] = ((oi.pct_change(1) < -0.02) &
                               (ret1.abs() > 1.5 * atrp)).astype("int8")
    # OI×цена дивергенция за 6h: {+1 buildup согласный, −1 расхождение, 0}
    out["oi_price_div_6"] = (np.sign(oi.pct_change(6)) *
                             np.sign(close.pct_change(6))).fillna(0)

    # ── LSR-блок (умные топы vs толпа) ───────────────────────────────────────
    out["lsr_global"] = _z(lsr_glob, 168).clip(-4, 4)
    out["lsr_top_pos"] = _z(lsr_top, 168).clip(-4, 4)
    # спред «позиции топов − аккаунты толпы» (сырые O(1)-отношения)
    out["lsr_spread"] = (lsr_top - lsr_glob).clip(-2, 2)

    # ── taker (агрессивные покупки/продажи) ──────────────────────────────────
    out["taker_ratio"] = _z(np.log(taker.clip(lower=EPS)), 72).clip(-4, 4)

    # ── basis / premium index ────────────────────────────────────────────────
    basis_bps = (basis_raw * 1e4)
    out["basis"] = basis_bps.clip(-100, 100)
    out["basis_z_168"] = _z(basis_raw, 168).clip(-4, 4)
    out["basis_trend_24"] = (basis_bps - basis_bps.shift(24)).clip(-50, 50)

    # ── funding-блок ─────────────────────────────────────────────────────────
    # «cum» реализован как rolling MEAN (инвариант к 8×-дублированию ffill'а
    # settlement-значения на 1h-сетке; см. журнал/ответ по нормализации).
    out["fund_cum_72"] = funding.rolling(72, min_periods=24).mean().clip(-0.005, 0.005)
    out["fund_cum_168"] = funding.rolling(168, min_periods=48).mean().clip(-0.005, 0.005)
    # перцентиль |funding| за 30д → [0,1] (rolling rank, pandas≥1.4)
    fund_pctl = funding.abs().rolling(720, min_periods=100).rank(pct=True)
    out["fund_pctl_720"] = fund_pctl.fillna(0.5)
    # кто платит за наращивание: sign(funding)·oi_chg_24
    out["fund_x_oi"] = (np.sign(funding) * oi_chg_24).clip(-0.2, 0.2)

    # ── crowded (бинарные экстремумы позиционирования) ───────────────────────
    q75 = lsr_glob.rolling(720, min_periods=100).quantile(0.75)
    q25 = lsr_glob.rolling(720, min_periods=100).quantile(0.25)
    oi_z = out["oi_z_100"]
    out["crowded_long"] = ((funding > 0) & (fund_pctl > 0.9) &
                           (lsr_glob > q75) & (oi_z > 1)).astype("int8")
    out["crowded_short"] = ((funding < 0) & (fund_pctl > 0.9) &
                            (lsr_glob < q25) & (oi_z > 1)).astype("int8")

    return out
