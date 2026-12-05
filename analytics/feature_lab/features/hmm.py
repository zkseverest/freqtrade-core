"""
Группа hmm: признаки на основе скрытой марковской модели (HMM).

⚠️ SCREENING ONLY — РЕЖИМ C1 (GLOBAL FIT, LOOKAHEAD LEAK).
   Модель фитится ОДИН раз на ВСЁМ окне, posteriors — сглаженные (forward-backward).
   Для старших ТФ режим мапится на 1h через reindex(ffill) — внутри TF-окна тоже
   небольшой forward-leak. Это осознанно: цель — широкий скрининг «есть ли сигнал»
   у максимума вариантов HMM до дорогого обучения FreqAI. perm здесь ≠ прод-готовность.
   Causal (C2: forward-only / filtered + shift(1) на TF) — отдельный шаг для выживших.

ОСИ ПРОСТРАНСТВА ВАРИАНТОВ (имя фичи кодирует происхождение):
  <lib>_<obs><k>_<tf>_<output>     напр. hl_rv3_4h_p0, sm_vol2_1h_phigh, hl_vol2_1h_surprise

  lib   : hl=hmmlearn GaussianHMM | sm=statsmodels MarkovRegression (Hamilton)
  obs   : vol=realized_vol | ret=log_ret | rv=[ret,vol] | trend=[ret,ema_slope]
  k     : число состояний (2/3/4)
  tf    : 1h | 4h | 1d (4h/1d резэмплятся из 1h)
  output: phigh/p0..pk (posteriors, упорядочены по mean/var) | surprise (−logpdf под
          Viterbi) | entropy | dwell | pswitch | expret/expvol | state

  + multi-TF agreement: mtf_volagree_1h4h/1h1d, mtf_voldiff_1h4h, mtf_rvstate_1h4h

Все фичи индексируются по df.index; warmup = NaN (drop_low_quality отсеет при <0.3).
random_state фикс — воспроизводимость и стабильность меток состояний.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

GROUP = "hmm"

SEED = 42
RV_WINDOW = 10        # окно реализованной волатильности (rolling std лог-доходностей)
EMA_SPAN = 20         # EMA для trend-обсервации
EMA_SLOPE_LAG = 10    # лаг наклона EMA


# ─────────────────────────────────────────────────────────────────────────────
# НИЗКОУРОВНЕВЫЕ ХЕЛПЕРЫ
# ─────────────────────────────────────────────────────────────────────────────
def _gaussian_diag_logpdf(X: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Лог-плотность многомерного гаусса с диагональной ковариацией (per-row)."""
    var = np.clip(var, 1e-12, None)
    d = X.shape[1]
    diff2 = (X - mean) ** 2 / var
    return -0.5 * (d * np.log(2.0 * np.pi) + np.sum(np.log(var)) + diff2.sum(axis=1))


def _dwell_time(states: np.ndarray) -> np.ndarray:
    """Число баров подряд в текущем состоянии."""
    out = np.ones(len(states), dtype=float)
    for i in range(1, len(states)):
        out[i] = out[i - 1] + 1 if states[i] == states[i - 1] else 1.0
    return out


def _fit_gaussian_hmm(X: np.ndarray, n_states: int):
    """Фит GaussianHMM (diag) на стандартизованных обсервациях. (model, scaler) | (None, None)."""
    from hmmlearn.hmm import GaussianHMM
    from sklearn.preprocessing import StandardScaler

    if len(X) < 200 or not np.isfinite(X).all():
        return None, None
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = GaussianHMM(
        n_components=n_states, covariance_type="diag",
        n_iter=100, random_state=SEED, tol=1e-3,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model.fit(Xs)
        except Exception:
            return None, None
    return model, scaler


def _ghmm_arrays(X: np.ndarray, k: int, order_by: str = "mean0",
                 value_mat: np.ndarray | None = None,
                 value_names: tuple[str, ...] = (),
                 emit: tuple[str, ...] = ("post", "surprise")) -> dict[str, np.ndarray]:
    """
    Единый эмиттер выходов GaussianHMM. Возвращает {output_suffix: array} на порядке X.
    order_by: 'mean0' (по среднему 0-й оси) | 'var' (по дисперсии 0-й оси) — для упорядочивания
    состояний (борьба с label-switching, интерпретируемость phigh/p0..pk).
    """
    model, scaler = _fit_gaussian_hmm(X, k)
    if model is None:
        return {}
    Xs = scaler.transform(X)
    proba = model.predict_proba(Xs)
    states = model.predict(Xs)
    means = model.means_
    covs = np.diagonal(model.covars_, axis1=1, axis2=2)

    surprise = np.empty(len(Xs))
    for s in range(k):
        m = states == s
        if m.any():
            surprise[m] = -_gaussian_diag_logpdf(Xs[m], means[s], covs[s])

    crit = covs[:, 0] if order_by == "var" else means[:, 0]
    order = np.argsort(crit)          # по возрастанию
    rank = np.argsort(order)

    res: dict[str, np.ndarray] = {}
    if "post" in emit:
        if k == 2:
            res["phigh"] = proba[:, order[-1]]
        else:
            for nk, ok in enumerate(order):
                res[f"p{nk}"] = proba[:, ok]
    if "state" in emit:
        res["state"] = rank[states].astype(float)
    if "surprise" in emit:
        res["surprise"] = surprise
    if "entropy" in emit:
        p = np.clip(proba, 1e-9, 1.0)
        res["entropy"] = -(p * np.log(p)).sum(axis=1) / np.log(k)
    if "dwell" in emit:
        res["dwell"] = np.tanh(_dwell_time(states) / 24.0)
    if "pswitch" in emit:
        res["pswitch"] = (1.0 - np.diag(model.transmat_))[states]
    if value_mat is not None and "exp" in emit:
        w = proba / np.clip(proba.sum(axis=0, keepdims=True), 1e-9, None)
        for j, nm in enumerate(value_names):
            state_mean = (w * value_mat[:, [j]]).sum(axis=0)   # (k,)
            res[f"exp{nm}"] = proba @ state_mean
    return res


def _put(out: pd.DataFrame, idx: pd.Index, prefix: str, arrays: dict[str, np.ndarray],
         full_index: pd.Index | None = None, shift_tf: bool = False) -> None:
    """
    Кладёт массивы в out. full_index=None → 1h (по idx); иначе TF (reindex ffill на 1h).
    shift_tf=True → сдвиг на 1 TF-бар перед маппингом (causal, убирает intraday-leak).
    """
    for suf, arr in arrays.items():
        col = f"{prefix}_{suf}"
        if full_index is None:
            out.loc[idx, col] = arr
        else:
            s = pd.Series(arr, index=idx)
            if shift_tf:
                s = s.shift(1)
            out[col] = s.reindex(full_index, method="ffill")


# ── statsmodels (Hamilton MarkovRegression) ─────────────────────────────────
def _fit_markov(y: np.ndarray, k: int, switching_mean: bool):
    """Фит MarkovRegression (switching variance). (res, high_idx) | (None, None)."""
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    if len(y) < 300 or not np.isfinite(y).all():
        return None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            mod = MarkovRegression(
                y, k_regimes=k, trend="c",
                switching_trend=switching_mean, switching_variance=True,
            )
            res = mod.fit(disp=False)
        except Exception:
            return None, None
    names = res.model.param_names
    sig = {nm: val for nm, val in zip(names, res.params) if "sigma2" in nm}
    high_idx = int(np.argmax([sig.get(f"sigma2[{i}]", -np.inf) for i in range(k)]))
    return res, high_idx


def _markov_surprise(res, y: np.ndarray) -> np.ndarray:
    """Квадрат стандартизованного остатка от regime-weighted предсказания."""
    yhat = np.asarray(res.predict())
    smooth = np.asarray(res.smoothed_marginal_probabilities)
    names = res.model.param_names
    sig = {nm: val for nm, val in zip(names, res.params) if "sigma2" in nm}
    sig2 = np.array([sig.get(f"sigma2[{i}]", np.nan) for i in range(smooth.shape[1])])
    var_t = np.clip((smooth * sig2).sum(axis=1), 1e-12, None)
    return (y - yhat) ** 2 / var_t


# ─────────────────────────────────────────────────────────────────────────────
# TF-БЛОКИ (4h / 1d, резэмпл из 1h)
# ─────────────────────────────────────────────────────────────────────────────
def _tf_block(df: pd.DataFrame, rule: str, tag: str, out: pd.DataFrame,
              causal: bool = False) -> None:
    """
    Резэмпл OHLC → vol2 + rv3 HMM на старшем ТФ, маппинг на 1h (ffill).

    causal=True: фичи сдвигаются на 1 TF-бар ПЕРЕД маппингом → каждый 1h-бар видит
    только ПРЕДЫДУЩИЙ закрытый TF-бар (убирает intraday-утечку P1). При causal=False
    (legacy) бар дня D раздаётся на все часы дня D — содержит будущее внутри дня.
    """
    o = (df[["open", "high", "low", "close"]].resample(rule)
         .agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna())
    if len(o) < 200:
        return
    lr = np.log(o["close"]).diff()
    rv = lr.rolling(RV_WINDOW).std()
    base = pd.DataFrame({"ret": lr, "rv": rv}).dropna()
    if len(base) < 200:
        return
    tfidx = base.index
    fi = df.index

    a = _ghmm_arrays(base[["rv"]].to_numpy(), 2, order_by="mean0",
                     emit=("post", "surprise"))
    _put(out, tfidx, f"hl_vol2_{tag}", a, full_index=fi, shift_tf=causal)

    Xrv = base[["ret", "rv"]].to_numpy()
    b = _ghmm_arrays(Xrv, 3, order_by="mean0", value_mat=Xrv, value_names=("vol",),
                     emit=("post", "state", "surprise"))
    _put(out, tfidx, f"hl_rv3_{tag}", b, full_index=fi, shift_tf=causal)


# ─────────────────────────────────────────────────────────────────────────────
# ОСНОВНАЯ ТОЧКА ВХОДА
# ─────────────────────────────────────────────────────────────────────────────
def build(df: pd.DataFrame, causal_tf: bool = False) -> pd.DataFrame:
    """
    causal_tf=False (legacy/скрининг): TF-фичи раздаются на все часы своего TF-окна
      (intraday-leak P1 — допустимо только в смысле грубого C1-скрининга).
    causal_tf=True: TF-фичи сдвинуты на 1 TF-бар → только предыдущий закрытый бар
      (убирает intraday-leak; остаётся принятый C1 global-fit smoothing-leak).
    """
    out = pd.DataFrame(index=df.index)
    if df.empty or len(df) < 300:
        return out

    # Базовые 1h-обсервации
    log_ret = np.log(df["close"]).diff()
    realized_vol = log_ret.rolling(RV_WINDOW).std()
    ema = df["close"].ewm(span=EMA_SPAN, adjust=False).mean()
    ema_slope = ema.pct_change(EMA_SLOPE_LAG)

    base = pd.DataFrame(
        {"ret": log_ret, "rv": realized_vol, "slope": ema_slope}, index=df.index
    )
    valid = base.dropna()
    if len(valid) < 300:
        return out
    vidx = valid.index
    Xret = valid[["ret"]].to_numpy()
    Xvol = valid[["rv"]].to_numpy()
    Xrv = valid[["ret", "rv"]].to_numpy()
    Xtrend = valid[["ret", "slope"]].to_numpy()

    # ── 1h hmmlearn: vol ────────────────────────────────────────────────────
    _put(out, vidx, "hl_vol2_1h", _ghmm_arrays(
        Xvol, 2, order_by="mean0", emit=("post", "surprise", "entropy", "dwell")))
    _put(out, vidx, "hl_vol3_1h", _ghmm_arrays(
        Xvol, 3, order_by="mean0", emit=("post", "surprise")))

    # ── 1h hmmlearn: ret (high state = высокая дисперсия) ────────────────────
    _put(out, vidx, "hl_ret2_1h", _ghmm_arrays(
        Xret, 2, order_by="var", emit=("post", "surprise", "entropy")))
    _put(out, vidx, "hl_ret3_1h", _ghmm_arrays(
        Xret, 3, order_by="var", emit=("surprise", "entropy")))

    # ── 1h hmmlearn: rv = [ret, vol] ────────────────────────────────────────
    _put(out, vidx, "hl_rv2_1h", _ghmm_arrays(
        Xrv, 2, order_by="mean0", value_mat=Xrv, value_names=("ret", "vol"),
        emit=("post", "surprise", "exp")))
    _put(out, vidx, "hl_rv3_1h", _ghmm_arrays(
        Xrv, 3, order_by="mean0", value_mat=Xrv, value_names=("ret", "vol"),
        emit=("post", "state", "surprise", "entropy", "exp")))
    _put(out, vidx, "hl_rv4_1h", _ghmm_arrays(
        Xrv, 4, order_by="mean0", emit=("post", "surprise")))

    # ── 1h hmmlearn: trend = [ret, ema_slope] (phigh = бычий режим) ──────────
    _put(out, vidx, "hl_trend2_1h", _ghmm_arrays(
        Xtrend, 2, order_by="mean0", emit=("post", "surprise", "dwell")))
    _put(out, vidx, "hl_trend3_1h", _ghmm_arrays(
        Xtrend, 3, order_by="mean0", emit=("post", "surprise")))

    # ── 1h statsmodels (Hamilton) — база для абляции библиотек ───────────────
    y = valid["ret"].to_numpy()
    res2, hi2 = _fit_markov(y, 2, switching_mean=False)
    if res2 is not None:
        sm2 = np.asarray(res2.smoothed_marginal_probabilities)[:, hi2]
        _put(out, vidx, "sm_vol2_1h", {"phigh": sm2, "surprise": _markov_surprise(res2, y)})
    res2m, hi2m = _fit_markov(y, 2, switching_mean=True)
    if res2m is not None:
        sm2m = np.asarray(res2m.smoothed_marginal_probabilities)[:, hi2m]
        _put(out, vidx, "sm_ret2_1h", {"phigh": sm2m, "surprise": _markov_surprise(res2m, y)})
    res3, hi3 = _fit_markov(y, 3, switching_mean=False)
    if res3 is not None:
        sm3 = np.asarray(res3.smoothed_marginal_probabilities)[:, hi3]
        _put(out, vidx, "sm_vol3_1h", {"phigh": sm3, "surprise": _markov_surprise(res3, y)})

    # ── Старшие ТФ (резэмпл из 1h) ──────────────────────────────────────────
    _tf_block(df, "4h", "4h", out, causal=causal_tf)
    _tf_block(df, "1D", "1d", out, causal=causal_tf)

    # ── Multi-TF agreement ──────────────────────────────────────────────────
    def _col(name: str) -> pd.Series | None:
        return out[name] if name in out.columns else None

    v1, v4, v1d = _col("hl_vol2_1h_phigh"), _col("hl_vol2_4h_phigh"), _col("hl_vol2_1d_phigh")
    if v1 is not None and v4 is not None:
        out["mtf_volagree_1h4h"] = v1 * v4
        out["mtf_voldiff_1h4h"] = (v1 - v4).abs()
    if v1 is not None and v1d is not None:
        out["mtf_volagree_1h1d"] = v1 * v1d
    s1, s4 = _col("hl_rv3_1h_state"), _col("hl_rv3_4h_state")
    if s1 is not None and s4 is not None:
        out["mtf_rvstate_1h4h"] = (s1 == s4).astype(float)

    return out
