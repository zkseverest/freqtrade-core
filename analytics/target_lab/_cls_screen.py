"""V2-СКРИН классификационных таргетов CLS-ветки (triple-barrier и родня) + переподбор признаков.

Контекст: движок CLSFreqAI_1h_ETH (механика ✅ 2026-07-11) живёт на мини-наборе ~16 фич;
переподбор = честный per-group скрин ПОД КЛАССИФИКАЦИОННУЮ задачу → a-priori комбо → fl_groups.

Таргеты (разметка 1:1 с движком, векторизовано):
  cls3_h12_k10  — triple-barrier симметричный k=1.0×ATR, H=12 (дефолт движка)
  cls3_h24_k15  — вариант k=1.5/H=24 (массовый 'flat' — правило 2 методологии)
  lwin_h12      — бинарный исход ЛОНГ-сетапа TP+2×ATR / SL−1×ATR, H=12 (голова dual)
  swin_h12      — зеркально шорт
  mwin_h12      — meta: направление = PPR на паттерн-барах, иначе знак наклона EMA20;
                  оценка и на всех барах, и ТОЛЬКО на PPR-барах (money-срез)

Метрики (не IC! уроки разводок 2026-07-07):
  AUC26/AUC25   — качество на честном forward (P1 train24→test25, P2 train24+25→test26H1)
  для cls3: AUC_ud = AUC(P(up)˄норм | бары up/down) — ЧИСТОЕ направление (vol-часть вырезана);
            AUC_fl = flat-vs-rest — vol-компонента (диагностика конфаунда)
  пол: shuffle-таргет (3 сида, p95) на whole-фичсете
Гейт группы: метрика > 0.5+0.03 на ОБОИХ периодах (для cls3 — по AUC_ud).

Запуск: cd /home/dev/trade/analytics && python3 -m target_lab._cls_screen
"""
from __future__ import annotations

import warnings

warnings.filterwarnings("ignore")
import sys

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from feature_lab.core.pipeline import build_all_groups
from target_lab.core.data import load_feather

sys.path.insert(0, "/home/dev/trade/analytics")
from signals import ppr_long, ppr_short  # noqa: E402 (формулы = движок 1:1)

USER = "/home/dev/trade/user-data-ai"
PAIR = "ETH/USDT:USDT"
TR = "20240101-20260630"
ATR_PERIOD = 14
MARGIN = 0.03

GROUPS = ["momentum", "volatility", "time_features", "impulse", "levels", "multi_timeframe",
          "returns", "microstructure", "trend", "regime", "divergence", "macd_extended",
          "swing_position", "smart_money", "speed", "sequence_patterns", "prediction_proxy",
          "ichimoku", "strategy_metrics", "volume", "hmm"]

P1 = (("2024-01-01", "2025-01-01"), ("2025-01-01", "2026-01-01"))
P2 = (("2024-01-01", "2026-01-01"), ("2026-01-01", "2026-07-01"))


def _first_hit(high: np.ndarray, low: np.ndarray, close: np.ndarray, atr: np.ndarray,
               H: int, up_mult: float, dn_mult: float) -> tuple[np.ndarray, np.ndarray]:
    """Векторизованный first-hit: для каждого t индекс первого касания верхнего (close+up_mult×ATR)
    и нижнего (close−dn_mult×ATR) барьера в окне t+1..t+H; H+1 = не коснулся. Хвост → −1."""
    n = len(close)
    hi_w = sliding_window_view(high, H)[1:]   # окно начинается в t+1 → строк n−H
    lo_w = sliding_window_view(low, H)[1:]
    m = hi_w.shape[0]
    up_lvl = (close[:m] + up_mult * atr[:m])[:, None]
    dn_lvl = (close[:m] - dn_mult * atr[:m])[:, None]
    up_hit = hi_w >= up_lvl
    dn_hit = lo_w <= dn_lvl
    up_i = np.where(up_hit.any(axis=1), up_hit.argmax(axis=1), H + 1)
    dn_i = np.where(dn_hit.any(axis=1), dn_hit.argmax(axis=1), H + 1)
    up_full = np.full(n, -1, dtype=np.int64)
    dn_full = np.full(n, -1, dtype=np.int64)
    up_full[:m] = up_i
    dn_full[:m] = dn_i
    return up_full, dn_full


def _atr_wilder(df: pd.DataFrame, period: int) -> np.ndarray:
    """ATR по Уайлдеру (RMA) — эквивалент talib ATR движка (паритет разметки)."""
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean()
    atr.iloc[: period] = np.nan  # прогрев — не размечаем
    return atr.to_numpy(float)


def make_labels(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Все таргеты скрина. Классы int (вне FreqAI строки не нужны): cls3 −1/0/+1; бинарные 0/1."""
    close = df["close"].to_numpy(float)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    atr = _atr_wilder(df, ATR_PERIOD)
    idx = df.index
    out: dict[str, pd.Series] = {}

    def tail_nan(arr: np.ndarray, H: int) -> pd.Series:
        s = pd.Series(arr, index=idx, dtype="float64")
        s.iloc[-H:] = np.nan
        s[~np.isfinite(atr)] = np.nan  # прогрев ATR не размечаем (в движке — 'loss', для скрина чище NaN)
        return s

    # ── triple-barrier 3-класс (симметричный) ──
    for name, H, k in (("cls3_h12_k10", 12, 1.0), ("cls3_h24_k15", 24, 1.5)):
        up_i, dn_i = _first_hit(high, low, close, atr, H, k, k)
        lab = np.zeros(len(close))
        lab[(up_i < dn_i) & (up_i <= H)] = 1.0
        lab[(dn_i < up_i) & (dn_i <= H)] = -1.0   # одновременно/таймаут → 0 (flat), как в движке
        out[name] = tail_nan(lab, H)

    # ── бинарные исходы сетапов TP2/SL1 (головы dual) ──
    up_i, dn_i = _first_hit(high, low, close, atr, 12, 2.0, 1.0)
    out["lwin_h12"] = tail_nan((up_i < dn_i).astype(float), 12)      # TP-лонг раньше SL-лонг
    up_i2, dn_i2 = _first_hit(high, low, close, atr, 12, 1.0, 2.0)   # шорт: TP снизу 2×, SL сверху 1×
    out["swin_h12"] = tail_nan((dn_i2 < up_i2).astype(float), 12)

    # ── meta: направление PPR / fallback наклон EMA20 ──
    pl = ppr_long.compute(df).to_numpy(bool)
    ps = ppr_short.compute(df).to_numpy(bool)
    ema20 = pd.Series(close, index=idx).ewm(span=20, adjust=False).mean()
    slope_sign = np.sign(ema20.diff()).replace(0, 1).to_numpy(float)
    direction = np.where(pl, 1.0, np.where(ps, -1.0, slope_sign))
    up_i, dn_i = _first_hit(high, low, close, atr, 12, 2.0, 1.0)         # лонг-барьеры
    up_is, dn_is = _first_hit(high, low, close, atr, 12, 1.0, 2.0)       # шорт-барьеры
    mwin = np.where(direction > 0, (up_i < dn_i), (dn_is < up_is)).astype(float)
    out["mwin_h12"] = tail_nan(mwin, 12)
    out["_ppr_mask"] = pd.Series(pl | ps, index=idx)                     # служебная (money-срез meta)
    return out


def _fit_predict(X: pd.DataFrame, y: pd.Series, tr, te, H: int,
                 shuffle_seed: int | None = None):
    """Один forward-фит классификатора; возвращает (proba, классы, test-индекс) или None."""
    ok = y.notna()
    tri = X.index[(X.index >= tr[0]) & (X.index < tr[1]) & ok]
    if len(tri) > H:
        tri = tri[:-H]                                    # anti overlap-leak
    tei = X.index[(X.index >= te[0]) & (X.index < te[1]) & ok]
    if len(tri) < 300 or len(tei) < 100:
        return None
    y_tr = y.loc[tri].to_numpy()
    if shuffle_seed is not None:
        y_tr = y_tr.copy()
        np.random.default_rng(shuffle_seed).shuffle(y_tr)
    classes = np.unique(y_tr)
    if len(classes) < 2:
        return None
    y_enc = np.searchsorted(classes, y_tr)
    m = XGBClassifier(n_estimators=200, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      learning_rate=0.05, tree_method="hist", random_state=42, n_jobs=4,
                      eval_metric="logloss", verbosity=0)
    m.fit(X.loc[tri], y_enc)
    return m.predict_proba(X.loc[tei]), classes, tei


def metrics_cls3(proba, classes, tei, y) -> tuple[float, float]:
    """(AUC_ud — чистое направление up-vs-down; AUC_flat — vol-компонента flat-vs-rest)."""
    yt = y.loc[tei].to_numpy()
    p = {c: proba[:, i] for i, c in enumerate(classes)}
    ud = np.isin(yt, (-1.0, 1.0))
    auc_ud = float("nan")
    if ud.sum() > 100 and len(np.unique(yt[ud])) == 2:
        p_up = p.get(1.0, np.zeros(len(yt)))[ud]
        p_dn = p.get(-1.0, np.zeros(len(yt)))[ud]
        auc_ud = roc_auc_score((yt[ud] == 1.0), p_up / (p_up + p_dn + 1e-12))
    auc_fl = float("nan")
    if 0.0 in classes and 0 < (yt == 0).sum() < len(yt):
        auc_fl = roc_auc_score((yt == 0.0), p[0.0])
    return auc_ud, auc_fl


def metric_bin(proba, classes, tei, y, mask: pd.Series | None = None) -> float:
    yt = y.loc[tei].to_numpy()
    p1 = proba[:, int(np.where(classes == 1.0)[0][0])]
    sel = np.ones(len(yt), bool) if mask is None else mask.loc[tei].to_numpy(bool)
    if sel.sum() < 60 or len(np.unique(yt[sel])) < 2:
        return float("nan")
    return roc_auc_score(yt[sel] == 1.0, p1[sel])


def main() -> None:
    df = load_feather(USER, "binance", PAIR, "1h", "futures", TR)
    L = make_labels(df)
    ppr_mask = L.pop("_ppr_mask")

    # доли классов (правило 2 методологии — все классы массовые?)
    print(f"### CLS V2-СКРИН  ETH 1h  rows={len(df)}  | доли классов (полная выборка):")
    for name, y in L.items():
        vc = y.value_counts(normalize=True).sort_index()
        print(f"  {name:14s} " + "  ".join(f"{k:+.0f}:{v:.1%}" for k, v in vc.items()))

    Xg: dict[str, pd.DataFrame] = {}
    for g in GROUPS:
        try:
            raw, _ = build_all_groups(df, [g])
            if raw.shape[1]:
                Xg[g] = raw.replace([np.inf, -np.inf], np.nan)
        except Exception:
            pass
    Xwhole = pd.concat(Xg.values(), axis=1)
    print(f"групп: {len(Xg)}, whole={Xwhole.shape[1]}ф\n")

    H_of = {"cls3_h12_k10": 12, "cls3_h24_k15": 24, "lwin_h12": 12, "swin_h12": 12, "mwin_h12": 12}

    for name, y in L.items():
        H = H_of[name]
        is3 = name.startswith("cls3")
        # shuffle-пол на whole (P2, 3 сида, p95)
        floor_vals = []
        for s in (11, 22, 33):
            r = _fit_predict(Xwhole, y, P2[0], P2[1], H, shuffle_seed=s)
            if r is None:
                continue
            if is3:
                a, _ = metrics_cls3(*r, y)
            else:
                a = metric_bin(*r, y)
            if a == a:
                floor_vals.append(a)
        floor = float(np.percentile(floor_vals, 95)) if floor_vals else 0.5

        hdr = "AUC_ud25 AUC_ud26 AUCfl25 AUCfl26" if is3 else (
            "AUC25   AUC26   PPR25   PPR26" if name == "mwin_h12" else "AUC25   AUC26")
        print(f"── {name}  (пол p95={floor:.3f}, гейт >{0.5 + MARGIN:.2f} оба)  {hdr}")
        rows = []
        for g, X in list(Xg.items()) + [("WHOLE", Xwhole)]:
            r1 = _fit_predict(X, y, *P1, H)
            r2 = _fit_predict(X, y, *P2, H)
            if r1 is None or r2 is None:
                continue
            if is3:
                a1, f1 = metrics_cls3(*r1, y)
                a2, f2 = metrics_cls3(*r2, y)
                star = "★" if (a1 == a1 and a2 == a2 and a1 > 0.5 + MARGIN and a2 > 0.5 + MARGIN) else ""
                rows.append((a1, f"{g:18s}{a1:8.3f}{a2:9.3f}{f1:8.3f}{f2:8.3f}   {star}"))
            elif name == "mwin_h12":
                a1 = metric_bin(*r1, y)
                a2 = metric_bin(*r2, y)
                m1 = metric_bin(*r1, y, ppr_mask)
                m2 = metric_bin(*r2, y, ppr_mask)
                star = "★" if (a1 > 0.5 + MARGIN and a2 > 0.5 + MARGIN) else ""
                rows.append((a1, f"{g:18s}{a1:8.3f}{a2:8.3f}{m1:8.3f}{m2:8.3f}   {star}"))
            else:
                a1 = metric_bin(*r1, y)
                a2 = metric_bin(*r2, y)
                star = "★" if (a1 > 0.5 + MARGIN and a2 > 0.5 + MARGIN) else ""
                rows.append((a1, f"{g:18s}{a1:8.3f}{a2:8.3f}   {star}"))
        for _, line in sorted(rows, reverse=True):
            print(line)
        print()


if __name__ == "__main__":
    main()
