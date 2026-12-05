"""
Стенд ветки «стековая укладка против попарного обучения» (стоп-голова MACross 4h).

Журнал ветки: `user-data-ai/strategies/MACross_StackVsPair_SL_Research.md` — единственный
источник истины по дизайну (§3 каркас, §4 решающие правила, §7 регламент). Здесь только код.

ЗАЧЕМ ОТДЕЛЬНЫЙ СТЕНД. Проверяется методическая гипотеза: модель стоп-головы, обученная на
СТЕКЕ девяти пар (панель «пара × время», одна модель на окно), против девяти попарных моделей
(ровно то, что делает FreqAI). FreqAI по своей конструкции стек не умеет, поэтому счёт вынесен
в отдельный стенд; паритет стенда с FreqAI проверяется отдельно (§3.6).

ЧТО СЧИТАЕТСЯ (фазы):
  --phase data          F0: диапазон/непрерывность/дубли/нулевые бары/кресты по годам
  --phase homogeneity   F1: KS признаков «пара против остальных», доля sl=1, событий/год,
                            корреляция недельных долей стопов между парами
  --phase run           F4/F5/F6: обучение выбранной ветви, предсказания, важность, метрики, деньги
  --phase money         пересчёт денег и метрик из готовых `preds_*.parquet` (без обучения)
  --phase verify        F2: сверка меток `sl`/`tp` с `_build_heads` стратегии MACrossFreqAI_4h

КАРКАС (§3.2, менять запрещено): крест EMA 10/50 (`PRIMARY`), барьеры SL 1.5 / TP 3.0 ATR14,
горизонт 24 бара, издержки 0.12 % round-trip, окно обучения 365 дней, шаг теста 7 дней,
обучение all-bars с весом ×30 на барах креста, XGBRegressor профиль v0, прочистка 25 + эмбарго 6.

ДВЕ ВЕТВИ (§3.3):
  pair  — своя модель на каждую пару в каждом окне;
  stack — одна модель на окно для всех пар (идентификатор пары в признаки НЕ входит),
          вес событий пары домножается на mean_k(n_k)/n_pair (`--balance pair`).

Запуск (внутри docker-образа на VPS-2, §0.1 журнала):
  python3 target_lab/_macross_stack_stand.py --phase data  --out /freqtrade/runs/stk1
  python3 target_lab/_macross_stack_stand.py --phase run --arm pair  --seeds 42 --out ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.metrics import roc_auc_score
from xgboost import XGBRegressor

# §6: стенд сам добавляет корень репозитория и analytics в sys.path — тогда импорты
# `analytics.signals…` и `feature_lab…` работают и локально, и внутри docker (/freqtrade).
_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "analytics")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from feature_lab.core.pipeline import build_all_groups  # noqa: E402
from analytics.signals._ma_cross_core import atr as ma_atr, cross_dir, primary_params  # noqa: E402
from analytics.signals.ma_cross_any import compute as cross_mask  # noqa: E402
from target_lab.targets.ma_cross_outcome import compute as outcome_compute  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Константы каркаса §3.2 — менять запрещено (§7.4)
# ─────────────────────────────────────────────────────────────────────────────
G, C = "ma_geometry__", "ma_cross_context__"

#: признаки стоп-головы — набор `weights` (14) движка MACrossFreqAI_4h, порт 1:1
FEATURES_SL: list[str] = [
    C + "vol_rank_200", C + "rvol_20", C + "cusum_rate_96", C + "cusum_flips_96",
    C + "natr_14", G + "dist_abs", C + "bb_width_20", C + "parkinson_20",
    C + "dist_high_m1", C + "dist_low_w1", C + "dist_low_w2", C + "range_w1",
    C + "squeeze_age", C + "cusum_last_sign_f",
]
#: признаки тейк-головы (контроль) — набор `context` (15), порт 1:1
FEATURES_TP: list[str] = [
    C + "adx_14", C + "adx_slope_5", C + "di_diff", C + "adx_x_dir",
    C + "natr_14", C + "atr_ratio_7_28", C + "bb_width_rank_200", C + "squeeze_age",
    C + "cusum_net_f", C + "cusum_rate_96", C + "cusum_flips_96", C + "cusum_dir_agree",
    C + "dist_low_w1", C + "pos_in_w1", C + "range_w1",
]
HEAD_FEATURES: dict[str, list[str]] = {"sl": FEATURES_SL, "tp": FEATURES_TP}

GROUPS: list[str] = ["ma_geometry", "ma_geometry_ext", "ma_cross_context"]

#: якоря П7 — «универсальность = якорь волатильности?» (§4 п.8)
ANCHOR_COLS: list[str] = [C + "vol_rank_200", C + "natr_14", C + "atr_ratio_7_28"]

# ── §10.2 (сессия 2): признаки-идентификаторы бара креста ─────────────────────
#: При `--features all129` исключаются признаки, которые почти детерминированно отличают бар
#: креста от остальных баров (§9.2: `dist_abs` 0.06–0.09 на кресте против 1.0–1.3 вне). При
#: обучении all-bars такие признаки решают задачу «это бар креста», а не задачу стопа, и
#: забирают верх рейтинга важности. Критерий — измеримый, не по имени: AUC признака в задаче
#: «бар креста против остальных» вне [1−EVENT_ID_AUC, EVENT_ID_AUC].
EVENT_ID_AUC: float = 0.95

#: признаки уровня для `--feat-norm rank200` (перцентиль внутри пары по 200 прошлым барам).
#: Уже ранговые/нормированные (`*_rank_*`, `*_pct*`, `*_ratio_*`, знаковые, бинарные) не трогаются.
LEVEL_NORM_SKIP: tuple[str, ...] = ("_rank_", "_pct", "_ratio_", "_sign", "_agree", "_flips",
                                    "_age", "pos_in_", "_dir", "_flag", "_is_")
RANK_WINDOW, RANK_MIN = 200, 100

#: профиль модели v0 (конфиг bot25 `p8_cw_c_l10_q30.json`, `model_training_parameters`)
MODEL_V0: dict[str, object] = dict(
    n_estimators=400, learning_rate=0.02, max_depth=6,
    subsample=0.7, colsample_bytree=0.7, gamma=0,
    reg_alpha=0.5, reg_lambda=2.0, tree_method="hist", verbosity=0,
)

BARS_PER_DAY = 6                    # 4h
SL_MULT, TP_MULT, HORIZON = 1.5, 3.0, 24
COST_FRAC = 0.0012

DEFAULT_DATA_DIR = os.environ.get(
    "MACROSS_DATA_DIR", "/home/dev/trade/user-data-ai/data/binance/futures")

#: сиды перемешивания метки для оценки пола различимости (как в `_macross_eventlab`)
SHUFFLE_SEEDS: tuple[int, ...] = (11, 22, 33, 44, 55, 66, 77, 88, 99, 111)


# ─────────────────────────────────────────────────────────────────────────────
# Служебное
# ─────────────────────────────────────────────────────────────────────────────
def _now() -> str:
    """Текущее время UTC строкой для журнала прогресса."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class Progress:
    """Журнал прогресса `_progress.log` (§7.2 п.7) — пишет и в файл, и в stdout."""

    def __init__(self, out_dir: Path) -> None:
        self.path = out_dir / "_progress.log"

    def __call__(self, msg: str) -> None:
        line = f"{_now()} | {msg}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _kish_neff(w: np.ndarray) -> float:
    """Эффективное число наблюдений по Кишу: (Σw)² / Σw²."""
    if w.size == 0:
        return 0.0
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    return (s1 * s1 / s2) if s2 > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Данные, признаки, метки
# ─────────────────────────────────────────────────────────────────────────────
def load_pair(pair: str, data_dir: str) -> pd.DataFrame:
    """Загрузка feather одной пары: индекс `date`, дедуп, сортировка."""
    path = Path(data_dir) / f"{pair}_USDT_USDT-4h-futures.feather"
    if not path.exists():
        raise FileNotFoundError(f"нет данных пары {pair}: {path}")
    df = pd.read_feather(path).set_index("date")
    if df.empty:
        return df
    return df[~df.index.duplicated(keep="first")].sort_index()


def build_heads(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Порт `MACrossFreqAI_4h._build_heads` 1:1 (строки 404–451 движка).

    tp — 1.0, если тейк достигнут РАНЬШЕ стопа; sl — 1.0, если стоп задет раньше тейка;
    to — 1.0, если за горизонт не сработал ни один барьер. Вне баров креста метка 0.0
    (запрет #24). Хвост без полного окна метки помечается NaN — в отличие от движка,
    где он занулён: занулённый хвост это скрытая граница трейн/тест (Ч2 §4.17-ж),
    в стенде такие бары обязаны выпадать из обучения и оценки.
    """
    sp, lp, k = primary_params()
    n = len(df)
    op = df["open"].to_numpy(float)
    hi_a, lo_a = df["high"].to_numpy(float), df["low"].to_numpy(float)
    a = ma_atr(df).to_numpy(float)
    cd = cross_dir(df, sp, lp, k).to_numpy(float)

    out = {name: np.zeros(n, dtype=float) for name in ("tp", "sl", "to")}
    for t in range(n - HORIZON - 1):
        d = cd[t]
        if d == 0.0:
            continue
        atr_t, entry = a[t], op[t + 1]
        if not np.isfinite(atr_t) or atr_t <= 0 or not np.isfinite(entry):
            continue
        hh = hi_a[t + 1: t + 1 + HORIZON]
        ll = lo_a[t + 1: t + 1 + HORIZON]
        if d > 0:
            tp_hits, sl_hits = hh >= entry + TP_MULT * atr_t, ll <= entry - SL_MULT * atr_t
        else:
            tp_hits, sl_hits = ll <= entry - TP_MULT * atr_t, hh >= entry + SL_MULT * atr_t
        tp_i = int(np.argmax(tp_hits)) if tp_hits.any() else HORIZON + 1
        sl_i = int(np.argmax(sl_hits)) if sl_hits.any() else HORIZON + 1
        if tp_i < sl_i:
            out["tp"][t] = 1.0
        elif sl_i <= HORIZON:
            out["sl"][t] = 1.0
        else:
            out["to"][t] = 1.0
    # хвост без полного окна метки — NaN (см. docstring)
    tail = max(0, n - HORIZON - 1)
    for name in out:
        out[name][tail:] = np.nan
    return out


def rank_normalize(s: pd.Series) -> pd.Series:
    """
    Перцентиль значения среди `RANK_WINDOW` ПРОШЛЫХ баров внутри пары (§10.2 п.3).

    `Rolling.rank` ранжирует последнее значение окна — заглядывания вперёд нет.
    Приводит признаки уровня (natr, rvol, parkinson…) к общей шкале до стекования.
    """
    return s.rolling(RANK_WINDOW, min_periods=RANK_MIN).rank(pct=True)


class PairPanel:
    """Панель одной пары: признаки, маска креста, метки голов, исход в R, якоря."""

    def __init__(self, pair: str, data_dir: str, keep: list[str] | None = None,
                 feat_norm: str = "none") -> None:
        self.pair = pair
        df = load_pair(pair, data_dir)
        self.df = df
        if df.empty:
            self.X = pd.DataFrame()
            self.universe: list[str] = []
            return
        X_all, _ = build_all_groups(df, GROUPS)
        self.universe = list(X_all.columns)
        if keep == "ALL":                      # проба для отбора идентификаторов события
            keep = list(X_all.columns)
        keep = sorted(set(keep or (set(FEATURES_SL) | set(FEATURES_TP))) | set(ANCHOR_COLS))
        missing = [c for c in keep if c not in X_all.columns]
        if missing:
            raise ValueError(f"{pair}: нет признаков {missing}")
        X = X_all[keep].copy()
        if feat_norm == "rank200":
            # ⛔ якоря не нормируются: П7/R5 сравнивают модель с сырым vol_rank_200 (§10.3 R5)
            norm_cols = [c for c in keep
                         if c not in ANCHOR_COLS
                         and not any(p in c for p in LEVEL_NORM_SKIP)]
            for c in norm_cols:
                X[c] = rank_normalize(X[c])
            self.normed = norm_cols
        else:
            self.normed = []
        self.X = X
        self.mask = cross_mask(df).fillna(False).to_numpy(bool)
        heads = build_heads(df)
        self.y = {h: heads[h] for h in ("sl", "tp")}
        self.y_to = heads["to"]
        self.outcome_R = outcome_compute(
            df, horizon=HORIZON, sl_mult=SL_MULT, tp_mult=TP_MULT, cost_frac=COST_FRAC
        ).to_numpy(float)
        self.index = df.index

    def ok_rows(self, head: str, cols: list[str] | None = None) -> np.ndarray:
        """Строки, пригодные для обучения головы: все её признаки и метка определены."""
        cols = cols or HEAD_FEATURES[head]
        return (self.X[cols].notna().all(axis=1).to_numpy()
                & np.isfinite(self.y[head]))


# ─────────────────────────────────────────────────────────────────────────────
# Наборы признаков (§10.2 п.4): weights14 | all129 | file:<json>
# ─────────────────────────────────────────────────────────────────────────────
def event_id_features(P: "PairPanel", thr: float = EVENT_ID_AUC) -> list[str]:
    """
    Признаки, почти детерминированно отличающие бар креста от остальных (§9.2).

    Считается AUC каждого признака в задаче «маска креста» на всей истории пары;
    возвращаются те, у кого AUC ≥ thr или ≤ 1−thr (связь любого знака).
    """
    out: list[str] = []
    y = P.mask.astype(float)
    for c in P.X.columns:
        v = P.X[c].to_numpy(float)
        ok = np.isfinite(v)
        if ok.sum() < 500 or len(set(y[ok].tolist())) < 2:
            continue
        a = float(roc_auc_score(y[ok], v[ok]))
        if a >= thr or a <= 1.0 - thr:
            out.append(c)
    return out


def resolve_features(spec: str, universe: list[str], pairs: list[str], drop: list[str],
                     log: Progress, probe: "PairPanel | None" = None
                     ) -> dict[str, dict[str, list[str]]]:
    """
    Возвращает {head: {"__panel__": [...], "<pair>": [...]}} — набор на пару и на панель.

    `weights14` — штатные наборы §3.2; `all129` — все признаки групп GROUPS, кроме
    идентификаторов бара креста (EVENT_ID_PATTERNS); `file:<json>` — набор из файла
    ({"__panel__": [...], "XLM": [...]}), имена признаков — короткие или полные.
    """
    def expand(names: list[str]) -> list[str]:
        out = []
        for n in names:
            if n in universe:
                out.append(n)
                continue
            cand = [c for c in universe if c.split("__")[-1] == n]
            if not cand:
                raise ValueError(f"признак не найден: {n}")
            out.append(cand[0])
        return out

    if spec == "weights14":
        base = {"sl": list(FEATURES_SL), "tp": list(FEATURES_TP)}
    elif spec == "all129":
        bad = set(event_id_features(probe)) if probe is not None else set()
        cols = [c for c in universe if c not in bad]
        log(f"all129: {len(cols)} признаков; исключены как идентификаторы бара креста "
            f"(AUC маски ≥{EVENT_ID_AUC}, {len(bad)}): "
            f"{', '.join(sorted(x.split('__')[-1] for x in bad)) or '—'}")
        base = {"sl": cols, "tp": cols}
    elif spec.startswith("file:"):
        raw = json.loads(Path(spec[5:]).read_text())
        # формат: {"sl": {"__panel__": [...], "XLM": [...]}, "tp": {...}} либо плоский для sl
        if "sl" not in raw and "tp" not in raw:
            raw = {"sl": raw}
        out: dict[str, dict[str, list[str]]] = {}
        for head, per in raw.items():
            d = {k: expand(v) for k, v in per.items()}
            if "__panel__" not in d:
                d["__panel__"] = sorted({c for k, v in d.items() for c in v})
            for p in pairs:
                d.setdefault(p, d["__panel__"])
            out[head] = d
        log(f"наборы из файла {spec[5:]}: "
            + "; ".join(f"{h}: панель {len(v['__panel__'])}, "
                        f"по парам {min(len(v[p]) for p in pairs)}–{max(len(v[p]) for p in pairs)}"
                        for h, v in out.items()))
        return out
    else:
        raise ValueError(f"неизвестный --features: {spec}")

    if drop:
        drop_full = set(expand(drop))
        base = {h: [c for c in v if c not in drop_full] for h, v in base.items()}
        log(f"исключены признаки: {', '.join(sorted(x.split('__')[-1] for x in drop_full))}")
    return {h: {**{p: v for p in pairs}, "__panel__": v} for h, v in base.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Фолды: общий календарь разрезов для всех пар (§3.3)
# ─────────────────────────────────────────────────────────────────────────────
def cut_calendar(is_start: pd.Timestamp, end: pd.Timestamp, test_days: int) -> list[pd.Timestamp]:
    """Моменты начала тестовых окон: is_start, +test_days, … < end."""
    out, t = [], is_start
    while t < end:
        out.append(t)
        t = t + pd.Timedelta(days=test_days)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Обучение
# ─────────────────────────────────────────────────────────────────────────────
def _fit_predict(Xtr: np.ndarray, ytr: np.ndarray, wtr: np.ndarray, Xte: np.ndarray,
                 seed: int, mcw: int, n_jobs: int, feat_names: list[str],
                 shuffle_seed: int | None = None, params: dict | None = None,
                 mcw_frac: float | None = None, early_stop: int = 0,
                 es_split: tuple[np.ndarray, np.ndarray] | None = None,
                 es_fallback: int = 100
                 ) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    """
    Обучение XGBRegressor и предсказание; возвращает (preds, gain-важность, лог обучения).

    Важность приходит с техническими именами `f0…fN` (обучение на numpy) — возвращаем
    её уже с настоящими именами признаков. Признаки, ни разу не вошедшие в деревья,
    в словаре отсутствуют — при сборке рейтингов их гейн считается нулевым.

    Сессия 3 (§14): `params` переопределяет поля MODEL_V0; `mcw_frac` задаёт минимальный вес
    листа в ДОЛЯХ суммарного веса выборки (одинаковая эффективная ёмкость для попарной и
    стековой ветвей); `early_stop` > 0 — ранняя остановка по валидационному хвосту окна
    (`es_split` = (маска обучения, маска валидации), между ними прочистка), после чего модель
    переобучается на всём окне с найденным числом деревьев. Лог: число деревьев, лист,
    AUC на собственной обучающей выборке (§13.2 — разрыв обучение/OOS).
    """
    y = ytr
    if shuffle_seed is not None:
        y = np.random.default_rng(shuffle_seed).permutation(ytr)
    base = dict(MODEL_V0)
    if params:
        base.update(params)
    mcw_eff = mcw
    if mcw_frac is not None:
        mcw_eff = max(1, int(round(mcw_frac * float(np.sum(wtr)))))
    n_trees = int(base["n_estimators"])
    es_used = 0
    if early_stop > 0:
        # ранняя остановка невозможна (мало валидационных событий) → запасное число деревьев,
        # а НЕ верхний предел сетки: иначе попарная ветвь молча получает 2000 деревьев
        n_trees = int(es_fallback)
        base["n_estimators"] = n_trees
    if early_stop > 0 and es_split is not None:
        fit_m, val_m = es_split
        yv = y[val_m]
        if fit_m.sum() >= 20 and val_m.sum() >= 10 and len(set(yv.tolist())) > 1:
            es_used = 1
            base["n_estimators"] = int((params or {}).get("n_estimators", 2000))
            m1 = XGBRegressor(**base, min_child_weight=mcw_eff, random_state=seed, n_jobs=n_jobs,
                              early_stopping_rounds=early_stop)
            m1.fit(Xtr[fit_m], y[fit_m], sample_weight=wtr[fit_m],
                   eval_set=[(Xtr[val_m], yv)], sample_weight_eval_set=[wtr[val_m]],
                   verbose=False)
            n_trees = max(10, int(m1.best_iteration) + 1)
            base["n_estimators"] = n_trees
    model = XGBRegressor(**base, min_child_weight=mcw_eff, random_state=seed, n_jobs=n_jobs)
    model.fit(Xtr, y, sample_weight=wtr)
    pred = model.predict(Xte)
    raw = model.get_booster().get_score(importance_type="gain")
    gain = {(feat_names[int(k[1:])] if k[0] == "f" and k[1:].isdigit() else k): v
            for k, v in raw.items()}
    info = {"n_rows": int(len(y)), "n_trees": int(n_trees), "mcw_used": int(mcw_eff),
            "es_used": es_used, "n_val": int(es_split[1].sum()) if es_split is not None else 0,
            "train_auc": _auc(y, model.predict(Xtr))}
    return pred, gain, info


def _es_split(dates: pd.DatetimeIndex, t_lo: pd.Timestamp, t_hi: pd.Timestamp,
              val_frac: float, purge_bars: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Разрез окна обучения на часть для подгонки и валидационный хвост (ранняя остановка).

    Хвост — последние `val_frac` длины окна по времени; между частями прочистка `purge_bars`
    баров (метка смотрит вперёд на горизонт), строки прочистки не входят ни туда, ни туда.
    """
    t_v = t_hi - (t_hi - t_lo) * val_frac
    gap = pd.Timedelta(hours=4 * purge_bars)
    d = pd.DatetimeIndex(dates)
    if d.tz is None:
        d = d.tz_localize("UTC")
    val = np.asarray(d >= t_v, dtype=bool)
    fit = np.asarray(d < (t_v - gap), dtype=bool)
    return fit, val


def _row_weights(mask: np.ndarray, sw_mult: float, balance: float = 1.0) -> np.ndarray:
    """Вес строки: 1 вне события, sw_mult на баре креста; balance — множитель событий пары."""
    w = np.ones(mask.shape[0], dtype=float)
    w[mask] = sw_mult * balance
    return w


def run_arm(panels: dict[str, PairPanel], args: argparse.Namespace, seed: int,
            mcw: int, log: Progress, shuffle: bool = False
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Прогон одной ветви на одном сиде. Возвращает (предсказания, важность).

    Ветвь `pair`: цикл по парам, своя модель в каждом окне.
    Ветвь `stack`: панель всех пар в окне конкатенируется, одна модель на окно;
    предсказания раскладываются обратно по парам. Идентификатор пары в X не входит (§3.3).
    """
    purge_total = args.purge + args.embargo
    cuts = cut_calendar(pd.Timestamp(args.is_start, tz="UTC"),
                        pd.Timestamp(args.end, tz="UTC"), args.test_days)
    train_delta = pd.Timedelta(days=args.train_days)
    heads = args.heads.split(",")
    sh_seeds = SHUFFLE_SEEDS[:args.shuffle_floor] if shuffle else (None,)
    fsets = getattr(args, "feature_sets", None) or {h: {} for h in heads}
    events_only = getattr(args, "train_rows", "all") == "events"
    # §10.2 п.5: одно окно обучения для всех тестовых недель (обрезка purge+embargo — ниже)
    fixed = getattr(args, "train_fixed", None)
    fx_lo, fx_hi = (None, None)
    if fixed:
        a, b = fixed.split(":")
        fx_lo, fx_hi = pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")

    def cols_for(head: str, pair: str, arm: str) -> list[str]:
        """Набор признаков головы: ветвь P — набор своей пары, ветвь S — панельный."""
        d = fsets.get(head) or {}
        if not d:
            return HEAD_FEATURES[head]
        return d["__panel__"] if arm == "stack" else d.get(pair, d["__panel__"])

    pred_rows: list[dict] = []
    fi_rows: list[dict] = []
    fit_rows: list[dict] = []
    t0 = time.time()
    n_fit = 0
    m_params = getattr(args, "params", None)
    m_frac = getattr(args, "mcw_frac", None)
    m_es = int(getattr(args, "early_stop", 0) or 0)
    m_vf = float(getattr(args, "val_frac", 0.15))
    m_fb = int(getattr(args, "es_fallback", 100))
    last: tuple[int, float] = (0, 0.0)      # (строк обучения, N_eff) последнего обучения

    for wid, t in enumerate(cuts):
        te_hi = t + pd.Timedelta(days=args.test_days)
        tr_lo = t - train_delta
        # ── подготовка срезов по каждой паре (общий момент разреза, прочистка по паре)
        parts: dict[str, dict] = {}
        for pair, P in panels.items():
            idx = P.index
            hi_pos = int(idx.searchsorted(t)) - purge_total
            if hi_pos <= 0:
                continue
            tr_hi = idx[hi_pos - 1]
            if fixed:
                # окно фиксировано; прочистка та же — обучение обрезается за purge+embargo
                # до начала ЭТОГО теста (если фиксированное окно кончается позже)
                tr = (idx >= fx_lo) & (idx <= min(fx_hi, tr_hi))
            else:
                tr = (idx >= tr_lo) & (idx <= tr_hi)
            te = (idx >= t) & (idx < te_hi) & P.mask
            if events_only:
                tr = tr & P.mask
            if tr.sum() < (30 if events_only else 100):
                continue
            parts[pair] = {"tr": tr, "te": te, "tr_hi": tr_hi}
        if not parts:
            continue
        # событий в тестовом окне суммарно — если ни у кого нет, окно бессмысленно
        if sum(int(v["te"].sum()) for v in parts.values()) == 0:
            continue

        for head in heads:
            if args.arm == "pair":
                for pair, sl_ in parts.items():
                    P = panels[pair]
                    cols = cols_for(head, pair, "pair")
                    ok = P.ok_rows(head, cols)
                    tr = sl_["tr"] & ok
                    te = sl_["te"] & ok
                    if te.sum() == 0 or tr.sum() < (30 if events_only else 100):
                        continue
                    Xtr = P.X.loc[tr, cols].to_numpy(float)
                    ytr = P.y[head][tr]
                    wtr = _row_weights(P.mask[tr], 1.0 if events_only else args.sw_mult)
                    Xte = P.X.loc[te, cols].to_numpy(float)
                    es = (_es_split(P.index[tr], tr_lo if not fixed else fx_lo, sl_["tr_hi"],
                                    m_vf, args.purge) if m_es else None)
                    for ss in sh_seeds:
                        pred, gain, info = _fit_predict(Xtr, ytr, wtr, Xte, seed, mcw,
                                                        args.n_jobs, cols, ss, m_params,
                                                        m_frac, m_es, es, m_fb)
                        n_fit += 1
                        if ss is None:
                            fit_rows.append({"window_id": wid, "test_start": t, "pair": pair,
                                             "head": head, **info})
                        for i, dt in enumerate(P.index[te]):
                            row = {"pair": pair, "date": dt, "window_id": wid, "head": head,
                                   "pred": float(pred[i]),
                                   "y_sl": float(P.y["sl"][te][i]),
                                   "y_tp": float(P.y["tp"][te][i]),
                                   "outcome_R": float(P.outcome_R[te][i])}
                            if ss is not None:
                                row["sh_seed"] = ss
                            pred_rows.append(row)
                        if ss is None:
                            for f, g in gain.items():
                                fi_rows.append({"window_id": wid, "test_start": t, "pair": pair,
                                                "head": head, "feature": f, "gain": float(g)})
                    last = (int(tr.sum()), _kish_neff(wtr))
            else:  # stack
                cols = cols_for(head, "__panel__", "stack")
                Xtr_l, ytr_l, wtr_l = [], [], []
                te_map: list[tuple[str, np.ndarray]] = []
                n_ev = {}
                for pair, sl_ in parts.items():
                    P = panels[pair]
                    ok = P.ok_rows(head, cols)
                    tr = sl_["tr"] & ok
                    n_ev[pair] = int((tr & P.mask).sum())
                for pair, sl_ in parts.items():
                    P = panels[pair]
                    ok = P.ok_rows(head, cols)
                    tr = sl_["tr"] & ok
                    te = sl_["te"] & ok
                    if tr.sum() < (30 if events_only else 100):
                        continue
                    if args.balance == "pair":
                        vals = [v for v in n_ev.values() if v > 0]
                        bal = (float(np.mean(vals)) / n_ev[pair]) if n_ev.get(pair, 0) > 0 else 1.0
                    else:
                        bal = 1.0
                    Xtr_l.append(P.X.loc[tr, cols].to_numpy(float))
                    ytr_l.append(P.y[head][tr])
                    wtr_l.append(_row_weights(P.mask[tr],
                                              1.0 if events_only else args.sw_mult, bal))
                    if te.sum() > 0:
                        te_map.append((pair, te))
                if not Xtr_l or not te_map:
                    continue
                Xtr = np.concatenate(Xtr_l)
                ytr = np.concatenate(ytr_l)
                wtr = np.concatenate(wtr_l)
                Xte = np.concatenate([panels[p].X.loc[te, cols].to_numpy(float)
                                      for p, te in te_map])
                es = None
                if m_es:
                    d_all = pd.DatetimeIndex(np.concatenate(
                        [np.asarray(panels[p].index[sl_["tr"] & panels[p].ok_rows(head, cols)])
                         for p, sl_ in parts.items()
                         if (sl_["tr"] & panels[p].ok_rows(head, cols)).sum()
                         >= (30 if events_only else 100)]))
                    tr_hi_all = min(panels[p].index[int(panels[p].index.searchsorted(t)) - purge_total - 1]
                                    for p in parts)
                    es = _es_split(d_all, tr_lo if not fixed else fx_lo, tr_hi_all, m_vf, args.purge)
                for ss in sh_seeds:
                    pred, gain, info = _fit_predict(Xtr, ytr, wtr, Xte, seed, mcw, args.n_jobs,
                                                    cols, ss, m_params, m_frac, m_es, es, m_fb)
                    n_fit += 1
                    if ss is None:
                        fit_rows.append({"window_id": wid, "test_start": t, "pair": "STACK",
                                         "head": head, **info})
                    off = 0
                    for pair, te in te_map:
                        P = panels[pair]
                        k = int(te.sum())
                        for i, dt in enumerate(P.index[te]):
                            row = {"pair": pair, "date": dt, "window_id": wid, "head": head,
                                   "pred": float(pred[off + i]),
                                   "y_sl": float(P.y["sl"][te][i]),
                                   "y_tp": float(P.y["tp"][te][i]),
                                   "outcome_R": float(P.outcome_R[te][i])}
                            if ss is not None:
                                row["sh_seed"] = ss
                            pred_rows.append(row)
                        off += k
                    if ss is None:
                        for f, g in gain.items():
                            fi_rows.append({"window_id": wid, "test_start": t, "pair": "STACK",
                                            "head": head, "feature": f, "gain": float(g)})
                last = (len(ytr), _kish_neff(wtr))

        # ── прогресс: одна строка на каждое 10-е окно, независимо от того, у какой пары
        # были события (§7.2 п.7: N_eff по Кишу пишется для каждого залогированного окна)
        if wid % 10 == 0:
            log(f"[{args.arm} s{seed} mcw{mcw}] окно {wid}/{len(cuts)} {t.date()} "
                f"строк={last[0]} N_eff={last[1]:.0f} обучений={n_fit} "
                f"предсказаний={len(pred_rows)} ({time.time()-t0:.0f}s)")

    fit_df = pd.DataFrame(fit_rows)
    if not fit_df.empty:
        log(f"[{args.arm} s{seed}] обучение: деревьев медиана {fit_df.n_trees.median():.0f}, "
            f"лист медиана {fit_df.mcw_used.median():.0f}, строк медиана {fit_df.n_rows.median():.0f}, "
            f"AUC на обучении среднее {fit_df.train_auc.mean():.3f}"
            + (f", ранняя остановка сработала в {fit_df.es_used.mean()*100:.0f} % обучений "
               f"(валид. событий медиана {fit_df.n_val.median():.0f})" if m_es else ""))
    log(f"[{args.arm} s{seed} mcw{mcw}] готово: обучений {n_fit}, предсказаний {len(pred_rows)}, "
        f"время {time.time()-t0:.0f}s")
    return pd.DataFrame(pred_rows), pd.DataFrame(fi_rows), fit_df


# ─────────────────────────────────────────────────────────────────────────────
# Метрики модели (§3.7 п.6)
# ─────────────────────────────────────────────────────────────────────────────
def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """AUC; NaN, если в выборке один класс или мало точек."""
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 10 or len(set(y[ok].tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], p[ok]))


def model_metrics(preds: pd.DataFrame, panels: dict[str, PairPanel], arm: str, seed: int,
                  mcw: int, tag: str = "") -> pd.DataFrame:
    """AUC / Spearman IC по паре × году × голове + pooled; якоря П7."""
    rows: list[dict] = []
    anchors = {}
    for pair, P in panels.items():
        anchors[pair] = {c: pd.Series(P.X[c].to_numpy(float), index=P.index) for c in ANCHOR_COLS}
    df = preds.copy()
    df["year"] = pd.DatetimeIndex(df["date"]).year
    for head, gh in df.groupby("head"):
        ycol = f"y_{head}"
        for pair, gp in gh.groupby("pair"):
            groups = [(str(y), g) for y, g in gp.groupby("year")]
            groups.append(("pooled", gp[gp["year"] <= 2025]))
            groups.append(("pooled_all", gp))
            for yr, g in groups:
                if len(g) < 5:
                    continue
                y = g[ycol].to_numpy(float)
                p = g["pred"].to_numpy(float)
                ic = float(spearmanr(p, y).correlation) if len(g) > 5 else float("nan")
                best_name, best_auc = "", float("nan")
                for c in ANCHOR_COLS:
                    v = anchors[pair][c].reindex(pd.DatetimeIndex(g["date"])).to_numpy(float)
                    a = _auc(y, v)
                    if np.isfinite(a):
                        a = max(a, 1.0 - a)
                        if not np.isfinite(best_auc) or a > best_auc:
                            best_name, best_auc = c.split("__")[-1], a
                n = len(g)
                rows.append({
                    "arm": arm, "seed": seed, "mcw": mcw, "tag": tag, "pair": pair, "year": yr,
                    "head": head, "n_events": n,
                    "n_pos": int(np.nansum(y)),
                    "auc": round(_auc(y, p), 4) if np.isfinite(_auc(y, p)) else np.nan,
                    "ic_spearman": round(ic, 4) if np.isfinite(ic) else np.nan,
                    "floor_ic_analytic": round(1.65 / np.sqrt(max(n, 1)), 4),
                    "anchor_best": best_name,
                    "anchor_auc": round(best_auc, 4) if np.isfinite(best_auc) else np.nan,
                })
    return pd.DataFrame(rows)


def shuffle_floor(preds_sh: pd.DataFrame) -> pd.DataFrame:
    """Пол различимости: p95 ориентированного AUC по 10 перемешанным меткам, пара × год × голова."""
    rows: list[dict] = []
    df = preds_sh.copy()
    df["year"] = pd.DatetimeIndex(df["date"]).year
    for (head, pair), g0 in df.groupby(["head", "pair"]):
        groups = [(str(y), g) for y, g in g0.groupby("year")]
        groups.append(("pooled", g0[g0["year"] <= 2025]))
        groups.append(("pooled_all", g0))
        for yr, g in groups:
            vals = []
            for _, gs in g.groupby("sh_seed"):
                a = _auc(gs[f"y_{head}"].to_numpy(float), gs["pred"].to_numpy(float))
                if np.isfinite(a):
                    vals.append(max(a, 1.0 - a))
            if len(vals) >= 5:
                rows.append({"pair": pair, "year": yr, "head": head,
                             "floor_p95": round(float(np.percentile(vals, 95)), 4),
                             "floor_n_seeds": len(vals)})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Деньги на стенде (§3.4)
# ─────────────────────────────────────────────────────────────────────────────
def _gate_threshold(pred: pd.Series, q: float, window: int, min_ev: int, head: str) -> pd.Series:
    """
    Порог вето по ПРОШЛЫМ событиям: скользящий квантиль, `shift(1)` (⛔ абсолютные пороги).

    sl-голова: вход, пока P(стоп) НИЖЕ q-перцентиля (порт `slveto` движка) — доля объёма ≈ q.
    tp-голова (контроль П6): зеркально — вход, пока P(тейк) ВЫШЕ (1−q)-перцентиля, чтобы
    доля пропускаемого объёма совпадала с sl-веткой и разница между ветвями была только в модели.
    """
    qq = q / 100.0 if head == "sl" else 1.0 - q / 100.0
    return pred.rolling(window, min_periods=min_ev).quantile(qq).shift(1)


def _maxdd(r: np.ndarray) -> float:
    """Максимальная просадка кумулятивного ряда R."""
    if r.size == 0:
        return 0.0
    cum = np.cumsum(r)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    return float(np.max(peak - cum))


def _pf(r: np.ndarray) -> float:
    """Profit factor в R-единицах."""
    pos = float(np.sum(r[r > 0]))
    neg = float(-np.sum(r[r < 0]))
    if neg <= 0:
        return float("inf") if pos > 0 else float("nan")
    return pos / neg


def money_metrics(preds: pd.DataFrame, args: argparse.Namespace, arm: str, seed: int,
                  mcw: int, thr_mode: str, tag: str = "") -> pd.DataFrame:
    """Экономика сигнала в R по паре × году × q + строка базы (все кресты)."""
    rows: list[dict] = []
    qs = [float(x) for x in args.q.split(",")]
    for head, gh in preds.groupby("head"):
        g = gh.sort_values("date").reset_index(drop=True)
        g["year"] = pd.DatetimeIndex(g["date"]).year
        # ── база: все кресты
        for (pair, yr), gb in g.groupby(["pair", "year"]):
            r = gb["outcome_R"].to_numpy(float)
            r = r[np.isfinite(r)]
            rows.append({"arm": arm, "seed": seed, "mcw": mcw, "tag": tag, "thr_mode": thr_mode,
                         "q": "base", "pair": pair, "year": int(yr), "head": head,
                         "n_base": len(r), "n_entered": len(r),
                         "sumR": round(float(np.sum(r)), 3), "pf_r": round(_pf(r), 3),
                         "wr": round(float(np.mean(r > 0)) if len(r) else np.nan, 4),
                         "maxdd_r": round(_maxdd(r), 3),
                         "base_sumR": round(float(np.sum(r)), 3),
                         "base_pf_r": round(_pf(r), 3)})
        for q in qs:
            if thr_mode == "per-pair":
                thr = g.groupby("pair")["pred"].transform(
                    lambda s: _gate_threshold(s, q, args.pred_window, args.pred_min, head))
            else:  # global — окно по объединённому хронологическому ряду событий
                thr = _gate_threshold(g["pred"], q, args.thr_global_window, args.pred_min, head)
            enter = (g["pred"] < thr) if head == "sl" else (g["pred"] > thr)
            enter = enter.fillna(False)
            for (pair, yr), gb in g.groupby(["pair", "year"]):
                sel = enter.loc[gb.index]
                r_all = gb["outcome_R"].to_numpy(float)
                r = gb.loc[sel, "outcome_R"].to_numpy(float)
                r = r[np.isfinite(r)]
                r_all = r_all[np.isfinite(r_all)]
                rows.append({"arm": arm, "seed": seed, "mcw": mcw, "tag": tag,
                             "thr_mode": thr_mode,
                             "q": int(q), "pair": pair, "year": int(yr), "head": head,
                             "n_base": len(r_all), "n_entered": len(r),
                             "sumR": round(float(np.sum(r)), 3), "pf_r": round(_pf(r), 3),
                             "wr": round(float(np.mean(r > 0)) if len(r) else np.nan, 4),
                             "maxdd_r": round(_maxdd(r), 3),
                             "base_sumR": round(float(np.sum(r_all)), 3),
                             "base_pf_r": round(_pf(r_all), 3)})
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Накопительные CSV (идемпотентность: строки с тем же ключом переписываются)
# ─────────────────────────────────────────────────────────────────────────────
def upsert_csv(path: Path, new: pd.DataFrame, keys: list[str]) -> None:
    """Дописать строки в CSV, заменив прежние с тем же ключом."""
    if new.empty:
        return
    if path.exists():
        old = pd.read_csv(path)
        common = [k for k in keys if k in old.columns and k in new.columns]
        if common:
            key_new = set(map(tuple, new[common].astype(str).to_numpy()))
            keep = ~old[common].astype(str).apply(tuple, axis=1).isin(key_new)
            old = old[keep]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


# ─────────────────────────────────────────────────────────────────────────────
# Фаза F0 — данные
# ─────────────────────────────────────────────────────────────────────────────
def phase_data(pairs: list[str], args: argparse.Namespace, log: Progress) -> None:
    """Диапазон, непрерывность 4h-индекса, дубли, нулевые бары, кресты по годам."""
    rows: list[dict] = []
    for pair in pairs:
        raw = pd.read_feather(Path(args.data_dir) / f"{pair}_USDT_USDT-4h-futures.feather")
        n_raw = len(raw)
        df = raw.set_index("date")
        n_dup = int(df.index.duplicated().sum())
        df = df[~df.index.duplicated(keep="first")].sort_index()
        step = pd.Timedelta(hours=4)
        deltas = df.index.to_series().diff().dropna()
        gaps = deltas[deltas > step]
        expected = int((df.index.max() - df.index.min()) / step) + 1
        zero_ohlc = int(((df[["open", "high", "low", "close"]] <= 0).any(axis=1)).sum())
        bad_hl = int((df["high"] < df["low"]).sum())
        zero_vol = int((df["volume"] <= 0).sum())
        nan_ohlc = int(df[["open", "high", "low", "close"]].isna().any(axis=1).sum())
        cd = cross_dir(df, *primary_params())
        ev = pd.Series((cd != 0).to_numpy(), index=df.index)
        per_year = {str(y): int(ev[ev.index.year == y].sum())
                    for y in range(2022, 2027) if (ev.index.year == y).any()}
        row = {"pair": pair, "first_bar": str(df.index.min()), "last_bar": str(df.index.max()),
               "n_bars": len(df), "n_raw": n_raw, "n_dup": n_dup,
               "expected_bars": expected, "missing_bars": expected - len(df),
               "n_gaps": int(len(gaps)),
               "max_gap_h": round(float(gaps.max() / pd.Timedelta(hours=1)), 1) if len(gaps) else 0.0,
               "zero_ohlc": zero_ohlc, "bad_high_low": bad_hl, "nan_ohlc": nan_ohlc,
               "zero_volume": zero_vol,
               "bars_before_2022": int((df.index < pd.Timestamp("2022-01-01", tz="UTC")).sum()),
               "crosses_total": int(ev.sum())}
        row.update({f"cross_{y}": v for y, v in per_year.items()})
        rows.append(row)
        log(f"F0 {pair}: {row['n_bars']} баров, пропусков {row['missing_bars']}, "
            f"разрывов {row['n_gaps']}, крестов {row['crosses_total']}")
    out = pd.DataFrame(rows)
    out.to_csv(Path(args.out) / "data_check.csv", index=False)
    print(out.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# Фаза F1 — однородность
# ─────────────────────────────────────────────────────────────────────────────
def phase_homogeneity(panels: dict[str, PairPanel], args: argparse.Namespace,
                      log: Progress) -> None:
    """
    KS каждого признака «пара против остальных» на барах креста; доля sl=1 и событий по годам;
    корреляция недельных долей стопов между парами; доля «одновременных» событий (§3.3).
    """
    lo = pd.Timestamp(args.is_start, tz="UTC") - pd.Timedelta(days=args.train_days)
    hi = pd.Timestamp(args.end, tz="UTC")
    feats = sorted(set(FEATURES_SL) | set(FEATURES_TP))

    ev_vals: dict[str, pd.DataFrame] = {}
    pair_stats: dict[str, dict] = {}
    weekly: dict[str, pd.Series] = {}
    weeks_ev: dict[str, pd.Series] = {}
    for pair, P in panels.items():
        sel = P.mask & (P.index >= lo) & (P.index < hi)
        idx = P.index[sel]
        ev_vals[pair] = P.X.loc[sel, feats]
        y_sl = pd.Series(P.y["sl"][sel], index=idx)
        st = {"n_events_total": int(sel.sum())}
        for y in range(2023, 2027):
            m = idx.year == y
            st[f"n_events_{y}"] = int(m.sum())
            st[f"sl_rate_{y}"] = round(float(y_sl[m].mean()), 4) if m.sum() else np.nan
        st["sl_rate_all"] = round(float(y_sl.mean()), 4) if len(y_sl) else np.nan
        pair_stats[pair] = st
        wk = idx.to_period("W")
        weekly[pair] = y_sl.groupby(wk).mean()
        weeks_ev[pair] = pd.Series(1, index=wk).groupby(level=0).sum()

    rows: list[dict] = []
    for pair in panels:
        rest = pd.concat([ev_vals[p] for p in panels if p != pair])
        for f in feats:
            a = ev_vals[pair][f].dropna().to_numpy(float)
            b = rest[f].dropna().to_numpy(float)
            ks = float(ks_2samp(a, b).statistic) if len(a) > 20 and len(b) > 20 else np.nan
            row = {"feature": f.split("__")[-1], "feature_full": f, "pair": pair,
                   "ks_vs_rest": round(ks, 4) if np.isfinite(ks) else np.nan,
                   "head": ("sl+tp" if f in FEATURES_SL and f in FEATURES_TP
                            else "sl" if f in FEATURES_SL else "tp")}
            row.update(pair_stats[pair])
            rows.append(row)
    hom = pd.DataFrame(rows)
    hom.to_csv(Path(args.out) / "homogeneity.csv", index=False)

    # ── корреляция недельных долей стопов между парами
    wk_df = pd.DataFrame(weekly).sort_index()
    corr = wk_df.corr(method="spearman", min_periods=20)
    corr.to_csv(Path(args.out) / "homogeneity_weekly_slcorr.csv")
    off = corr.to_numpy(float)[~np.eye(len(corr), dtype=bool)]
    med_corr = float(np.nanmedian(off))

    # ── доля «одновременных» событий: события пары, в неделю которых есть события других пар
    ev_wk = pd.DataFrame(weeks_ev).fillna(0.0).sort_index()
    total_ev = ev_wk.to_numpy(float).sum()
    concurrent = 0.0
    for pair in ev_wk.columns:
        others = ev_wk.drop(columns=[pair]).sum(axis=1)
        concurrent += float(ev_wk[pair][others > 0].sum())
    share_conc = concurrent / total_ev if total_ev else np.nan

    summary = {"median_ks_sl": round(float(hom[hom["head"].isin(["sl", "sl+tp"])]["ks_vs_rest"].median()), 4),
               "median_ks_tp": round(float(hom[hom["head"].isin(["tp", "sl+tp"])]["ks_vs_rest"].median()), 4),
               "median_weekly_slcorr": round(med_corr, 4),
               "share_concurrent_events": round(float(share_conc), 4),
               "weeks_with_events": int(len(ev_wk))}
    (Path(args.out) / "homogeneity_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    log(f"F1: медиана KS sl={summary['median_ks_sl']} tp={summary['median_ks_tp']}, "
        f"медиана корр. недельных долей стопов={summary['median_weekly_slcorr']}, "
        f"доля одновременных событий={summary['share_concurrent_events']}")
    print(pd.DataFrame(pair_stats).T.to_string())
    print("\nKS (медиана по признакам, пара против остальных):")
    print(hom.groupby(["pair", "head"])["ks_vs_rest"].median().unstack().round(3).to_string())


# ─────────────────────────────────────────────────────────────────────────────
# Фаза verify (F2) — сверка меток с движком
# ─────────────────────────────────────────────────────────────────────────────
def phase_verify(panels: dict[str, PairPanel], args: argparse.Namespace, log: Progress) -> None:
    """Сверка `sl`/`tp`/`to` стенда с `_build_heads` стратегии MACrossFreqAI_4h (равенство 100 %)."""
    import importlib
    import types
    strat_dir = args.strategy_dir
    if strat_dir not in sys.path:
        sys.path.insert(0, strat_dir)
    mod = importlib.import_module("MACrossFreqAI_4h")
    cls = getattr(mod, "MACrossFreqAI_4h")

    class _Shim:
        """Минимальная заглушка: `_build_heads` использует только эти поля и `_ma_params`."""

    ok_all = True
    for pair, P in panels.items():
        sh = _Shim()
        sh.config = {}
        sh.max_bars, sh.sl_mult, sh.tp_mult = HORIZON, SL_MULT, TP_MULT
        sh._ma_params = types.MethodType(cls._ma_params, sh)
        ref = cls._build_heads(sh, P.df)
        n_tail = HORIZON + 1
        for head in ("sl", "tp", "to"):
            mine = P.y[head] if head in P.y else P.y_to
            a = mine[:-n_tail]
            b = ref[head][:-n_tail]
            eq = int(np.sum(a == b))
            tot = len(a)
            ev = P.mask[:-n_tail]
            eq_ev = int(np.sum(a[ev] == b[ev]))
            tot_ev = int(ev.sum())
            ok = (eq == tot)
            ok_all &= ok
            log(f"F2 сверка {pair} {head}: все бары {eq}/{tot} "
                f"({100.0*eq/tot:.4f} %), события {eq_ev}/{tot_ev} "
                f"({100.0*eq_ev/max(tot_ev,1):.4f} %) — {'СОВПАЛО' if ok else 'РАСХОЖДЕНИЕ'}")
    log(f"F2 итог сверки меток: {'100 % совпадение' if ok_all else 'ЕСТЬ РАСХОЖДЕНИЯ'}")


# ─────────────────────────────────────────────────────────────────────────────
# Фаза run / money
# ─────────────────────────────────────────────────────────────────────────────
def _preds_path(out: Path, arm: str, seed: int, mcw: int, shuffle: bool = False,
                tag: str = "") -> Path:
    suf = (f"_{tag}" if tag else "") + (f"_mcw{mcw}" if mcw != 10 else "")
    pre = "preds_shuffle" if shuffle else "preds"
    return out / f"{pre}_{arm}{suf}_s{seed}.parquet"


def _fi_path(out: Path, arm: str, seed: int, mcw: int, tag: str = "") -> Path:
    suf = (f"_{tag}" if tag else "") + (f"_mcw{mcw}" if mcw != 10 else "")
    return out / f"fi_{arm}{suf}_s{seed}.csv"


def phase_run(panels: dict[str, PairPanel], args: argparse.Namespace, log: Progress) -> None:
    """Обучение ветви на списке сидов + метрики модели и денег."""
    out = Path(args.out)
    for seed in [int(s) for s in args.seeds.split(",")]:
        mcw = args.mcw
        tag = args.tag
        p_preds = _preds_path(out, args.arm, seed, mcw, tag=tag)
        p_fi = _fi_path(out, args.arm, seed, mcw, tag=tag)
        if p_preds.exists() and p_fi.exists() and not args.force:
            log(f"пропуск (идемпотентность): {p_preds.name} уже есть")
            preds = pd.read_parquet(p_preds)
        else:
            preds, fi, fit_df = run_arm(panels, args, seed, mcw, log)
            if preds.empty:
                log("ПУСТО: предсказаний нет — проверить период и данные")
                continue
            preds.to_parquet(p_preds, index=False)
            fi.to_csv(p_fi, index=False)
            if not fit_df.empty:
                fit_df.to_csv(out / p_fi.name.replace("fi_", "fit_"), index=False)
            log(f"сохранено: {p_preds.name} ({len(preds)} строк), {p_fi.name} ({len(fi)} строк)")

        mm = model_metrics(preds, panels, args.arm, seed, mcw, tag)
        upsert_csv(out / "metrics_model.csv", mm,
                   ["arm", "seed", "mcw", "tag", "pair", "year", "head"])
        modes = ["per-pair", "global"] if args.thr == "both" else [args.thr]
        for mode in modes:
            mo = money_metrics(preds, args, args.arm, seed, mcw, mode, tag)
            upsert_csv(out / "metrics_money.csv", mo,
                       ["arm", "seed", "mcw", "tag", "thr_mode", "q", "pair", "year", "head"])
        log(f"метрики обновлены: metrics_model.csv (+{len(mm)}), metrics_money.csv")

        if args.shuffle_floor > 0 and seed == 42:
            p_sh = _preds_path(out, args.arm, seed, mcw, shuffle=True, tag=tag)
            if p_sh.exists() and not args.force:
                log(f"пропуск (идемпотентность): {p_sh.name} уже есть")
                preds_sh = pd.read_parquet(p_sh)
            else:
                a2 = argparse.Namespace(**vars(args))
                a2.heads = "sl"
                preds_sh, _, _ = run_arm(panels, a2, seed, mcw, log, shuffle=True)
                preds_sh.to_parquet(p_sh, index=False)
                log(f"сохранено: {p_sh.name} ({len(preds_sh)} строк)")
            fl = shuffle_floor(preds_sh)
            fl.to_csv(out / f"shuffle_floor_{args.arm}{('_'+tag) if tag else ''}_s{seed}.csv",
                      index=False)
            log(f"пол различимости: {len(fl)} строк, медиана p95 AUC "
                f"{fl['floor_p95'].median():.4f}")


def phase_money(args: argparse.Namespace, log: Progress) -> None:
    """Пересчёт денег и метрик модели из готовых parquet без обучения."""
    out = Path(args.out)
    files = sorted(out.glob("preds_*.parquet"))
    files = [f for f in files if not f.name.startswith("preds_shuffle")]
    panels = None
    for f in files:
        parts = f.stem.split("_")
        arm = parts[1]
        seed = int([x for x in parts if x.startswith("s") and x[1:].isdigit()][-1][1:])
        mcw_p = [x for x in parts if x.startswith("mcw")]
        mcw = int(mcw_p[0][3:]) if mcw_p else 10
        tag = "_".join(x for x in parts[2:]
                       if not (x.startswith("s") and x[1:].isdigit()) and not x.startswith("mcw"))
        preds = pd.read_parquet(f)
        if panels is None:
            panels = load_panels(sorted(preds["pair"].unique()), args, log)
        mm = model_metrics(preds, panels, arm, seed, mcw, tag)
        upsert_csv(out / "metrics_model.csv", mm,
                   ["arm", "seed", "mcw", "tag", "pair", "year", "head"])
        modes = ["per-pair", "global"] if args.thr == "both" else [args.thr]
        for mode in modes:
            mo = money_metrics(preds, args, arm, seed, mcw, mode, tag)
            upsert_csv(out / "metrics_money.csv", mo,
                       ["arm", "seed", "mcw", "tag", "thr_mode", "q", "pair", "year", "head"])
        log(f"пересчитано из {f.name}")


# ─────────────────────────────────────────────────────────────────────────────
def load_panels(pairs: list[str], args: argparse.Namespace, log: Progress,
                keep: list[str] | None = None) -> dict[str, PairPanel]:
    """Загрузка панелей всех пар с логом."""
    panels: dict[str, PairPanel] = {}
    norm = getattr(args, "feat_norm", "none")
    for pair in pairs:
        t0 = time.time()
        P = PairPanel(pair, args.data_dir, keep=keep, feat_norm=norm)
        if P.df.empty:
            log(f"ПУСТО: {pair}")
            continue
        panels[pair] = P
        log(f"панель {pair}: {len(P.df)} баров, крестов {int(P.mask.sum())}, "
            f"признаков {P.X.shape[1]}"
            + (f", ранг-нормировано {len(P.normed)}" if P.normed else "")
            + f" ({time.time()-t0:.1f}s)")
    return panels


def main() -> None:
    ap = argparse.ArgumentParser(description="Стенд «стек против попарного», MACross 4h")
    ap.add_argument("--phase", default="run",
                    choices=["data", "homogeneity", "run", "money", "verify"])
    ap.add_argument("--pairs", default="XLM,XRP,ATOM,AVAX,DOGE,BAND,FIL,SOL,LINK")
    ap.add_argument("--arm", default="pair", choices=["pair", "stack"])
    ap.add_argument("--heads", default="sl,tp")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--mcw", type=int, default=10)
    ap.add_argument("--balance", default="pair", choices=["pair", "none"])
    ap.add_argument("--thr", default="per-pair", choices=["per-pair", "global", "both"])
    ap.add_argument("--q", default="40,50,60,70,80,90")
    ap.add_argument("--pred-window", dest="pred_window", type=int, default=50)
    ap.add_argument("--pred-min", dest="pred_min", type=int, default=15)
    ap.add_argument("--thr-global-window", dest="thr_global_window", type=int, default=150)
    ap.add_argument("--train-days", dest="train_days", type=int, default=365)
    ap.add_argument("--test-days", dest="test_days", type=int, default=7)
    ap.add_argument("--purge", type=int, default=25)
    ap.add_argument("--embargo", type=int, default=6)
    ap.add_argument("--sw-mult", dest="sw_mult", type=float, default=30.0)
    ap.add_argument("--is-start", dest="is_start", default="2023-01-01")
    ap.add_argument("--end", default="2026-08-11")
    ap.add_argument("--shuffle-floor", dest="shuffle_floor", type=int, default=0)
    # ── §10.2 (сессия 2): новые оси; значения по умолчанию воспроизводят stk1 ──
    ap.add_argument("--train-rows", dest="train_rows", default="all", choices=["all", "events"],
                    help="all — обучение на всех барах (как FreqAI); events — только бары креста")
    ap.add_argument("--drop-features", dest="drop_features", default="",
                    help="исключить признаки из наборов обеих голов (короткие имена через запятую)")
    ap.add_argument("--feat-norm", dest="feat_norm", default="none", choices=["none", "rank200"],
                    help="rank200 — перцентиль признаков уровня внутри пары по 200 прошлым барам")
    ap.add_argument("--features", default="weights14",
                    help="weights14 | all129 | file:<путь к json с наборами>")
    ap.add_argument("--train-fixed", dest="train_fixed", default=None,
                    help="YYYY-MM-DD:YYYY-MM-DD — одно окно обучения для всех тестовых недель")
    ap.add_argument("--tag", default="", help="метка конфигурации в именах файлов и метриках")
    # ── §14 (сессия 3): ёмкость модели
    ap.add_argument("--n-est", dest="n_est", type=int, default=None, help="число деревьев")
    ap.add_argument("--depth", type=int, default=None, help="max_depth")
    ap.add_argument("--lr", type=float, default=None, help="learning_rate")
    ap.add_argument("--mcw-frac", dest="mcw_frac", type=float, default=None,
                    help="минимальный вес листа в ДОЛЯХ суммарного веса выборки (вместо --mcw)")
    ap.add_argument("--early-stop", dest="early_stop", type=int, default=0,
                    help="раундов без улучшения на валидационном хвосте окна (0 — выкл.)")
    ap.add_argument("--val-frac", dest="val_frac", type=float, default=0.15,
                    help="доля окна обучения (по времени) под валидацию ранней остановки")
    ap.add_argument("--es-fallback", dest="es_fallback", type=int, default=100,
                    help="число деревьев, если ранняя остановка невозможна (<10 валид. событий)")
    ap.add_argument("--n-jobs", dest="n_jobs", type=int, default=3)
    ap.add_argument("--out", default="/freqtrade/runs/stk1")
    ap.add_argument("--data-dir", dest="data_dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--strategy-dir", dest="strategy_dir",
                    default=str(_ROOT / "user-data-ai" / "strategies_macross"))
    ap.add_argument("--force", action="store_true", help="пересчитать, игнорируя готовые файлы")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Progress(out)
    args.params = {k: v for k, v in (("n_estimators", args.n_est), ("max_depth", args.depth),
                                     ("learning_rate", args.lr)) if v is not None}
    pairs = [p.strip() for p in args.pairs.split(",") if p.strip()]
    log(f"ФАЗА {args.phase} | пары {','.join(pairs)} | ветвь {args.arm} | головы {args.heads} | "
        f"сиды {args.seeds} | mcw {args.mcw} | окно {args.train_days}д шаг {args.test_days}д | "
        f"IS {args.is_start}…{args.end} | данные {args.data_dir}")

    if args.phase == "data":
        phase_data(pairs, args, log)
        return
    if args.phase == "money":
        phase_money(args, log)
        return

    # ── наборы признаков (§10.2 п.4): универс берём по первой паре, затем грузим панели
    drop = [x.strip() for x in args.drop_features.split(",") if x.strip()]
    if args.features == "weights14" and not drop:
        args.feature_sets = None
        keep = sorted(set(FEATURES_SL) | set(FEATURES_TP))
    else:
        probe = PairPanel(pairs[0], args.data_dir,
                          keep=None if args.features != "all129" else "ALL")
        if not probe.universe:
            raise SystemExit(f"нет данных пары {pairs[0]}")
        args.feature_sets = resolve_features(args.features, probe.universe, pairs, drop, log,
                                             probe=probe)
        keep = sorted({c for hv in args.feature_sets.values()
                       for v in hv.values() for c in v})
        del probe
    log(f"конфигурация: features={args.features} tag='{args.tag}' train_rows={args.train_rows} "
        f"feat_norm={args.feat_norm} train_fixed={args.train_fixed} "
        f"признаков в панели {len(keep)} | модель: {args.params or 'v0'} "
        f"mcw_frac={args.mcw_frac} early_stop={args.early_stop} val_frac={args.val_frac}")

    panels = load_panels(pairs, args, log, keep=keep)
    if not panels:
        raise SystemExit("нет ни одной панели")
    if args.phase == "homogeneity":
        phase_homogeneity(panels, args, log)
    elif args.phase == "verify":
        phase_verify(panels, args, log)
    else:
        phase_run(panels, args, log)


if __name__ == "__main__":
    main()
