"""
Группа fracdiff: дробно-дифференцированные признаки (López de Prado, гл. 5, листинг 5.3).

Идея главы: целочисленное дифференцирование (d=1, обычные доходности) делает ряд
стационарным, но стирает ВСЮ память. Дробное дифференцирование с окном фиксированной
ширины (FFD) достигает стационарности при d << 1, сохраняя большую часть памяти.

Замер на ZEC 1h (журнал `LopezDePrado_Methods_Research.md`, запись B1 от 2026-08-04):
`log_close` проходит ADF уже при d=0.20 с corr 0.984 к исходному ряду; при d=1 corr падает
до −0.001. Сила признака (min |IC| по 2024/2025 к мета-метке T32) в оптимуме против d=1:
log_close 0.022 (d=0.7) → 0.003; obv 0.029 (d=0.6) → 0.005, то есть d=1 срезает IC в 6–7 раз.

БАЗОВЫЕ РЯДЫ — только ЗНАКОПЕРЕМЕННЫЕ кумулятивные. Монотонные (cumsum объёма, ATR,
диапазона) вырождаются: их FFD при любом d даёт corr 1.000 с исходным рядом и одинаковый
IC — фактически это счётчик времени, а не рыночная информация (B1, факт 4).

НОРМИРОВКА обязательна и является частью признака. Сырой FFD в прод непригоден:
замер дрейфа (B1d) — центр распределения уезжает между train и predict на 1.8–5.6 σ,
у `ret_sign_d04` 11.5% баров predict выходят за диапазон train → MinMaxScaler FreqAI,
обученный на train-окне, отправит модель в незнакомую зону (ошибка #30).
Rolling z-score устраняет дрейф по построению и попутно делает признак инвариантным
к точке начала cumsum (константа уходит вместе с rolling mean) — это то, что обеспечивает
совпадение лаборатории и прода, где длина истории разная.

Проверены и отвергнуты альтернативы нормировки (B1c): `x / rolling_std` без центрирования
(7 прошедших гейт против 12 у z-score) и percentile rank (11 против 12).
"""
import numpy as np
import pandas as pd

GROUP = "fracdiff"

FFD_THRES = 1e-4      # порог обрыва весов → ширина окна (d=0.4 → 281 бар, d=0.6 → 139)
Z_WIN = 200           # окно rolling z-score
Z_CLIP = 8.0          # клип хвостов ДО MinMax FreqAI (обязательная часть обёртки)

# Отобранный набор: (имя, базовый ряд, d). Отбор — гейт линии ZEC (|IC| ≥ 0.02 на 2024 И 2025
# при стабильном знаке) + corr-prune 0.90 против инкумбентов и между собой (B1b).
# Потолок неизбыточности — 5 признаков: соседние d одного ряда дают corr 0.96–0.99.
FEATURES: list[tuple[str, str, float]] = [
    ("mfv_d04", "mfv", 0.4),
    ("intrabar_d06", "intrabar", 0.6),
    ("ret_sign_d05", "ret_sign", 0.5),
    ("mfv_d06", "mfv", 0.6),
    ("intrabar_d04", "intrabar", 0.4),
]


def _ffd_weights(d: float, thres: float = FFD_THRES) -> np.ndarray:
    """Веса FFD (листинг 5.3): ω_k = −ω_{k−1}·(d−k+1)/k, обрыв при |ω_k| < thres."""
    w = [1.0]
    k = 1
    while True:
        w_ = -w[-1] / k * (d - k + 1)
        if abs(w_) < thres:
            break
        w.append(w_)
        k += 1
    return np.array(w)


def _frac_diff(x: np.ndarray, d: float) -> np.ndarray:
    """Свёртка ряда с весами FFD. Первые `width` баров — NaN (окно не набрано)."""
    w = _ffd_weights(d)
    width = len(w) - 1
    out = np.full(len(x), np.nan)
    if width >= len(x):
        return out
    conv = np.convolve(x, w, mode="full")[: len(x)]
    out[width:] = conv[width:]
    return out


def _znorm(x: np.ndarray, index: pd.Index) -> pd.Series:
    """Продовая форма признака: rolling z-score(Z_WIN) + clip. См. шапку модуля."""
    s = pd.Series(x, index=index)
    mean = s.rolling(Z_WIN, min_periods=Z_WIN // 2).mean()
    std = s.rolling(Z_WIN, min_periods=Z_WIN // 2).std().replace(0, np.nan)
    return ((s - mean) / std).clip(-Z_CLIP, Z_CLIP)


def _base_series(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Знакопеременные кумулятивные ряды с памятью (монотонные исключены, см. шапку)."""
    c = df["close"].to_numpy(float)
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    v = df["volume"].to_numpy(float)
    rng = np.where((h - low) > 0, h - low, np.nan)
    ret = np.diff(np.log(c), prepend=np.nan)
    body_frac = np.nan_to_num((c - o) / rng)          # доля тела в диапазоне свечи ∈ [−1, 1]
    return {
        # money flow volume: объём со знаком положения закрытия внутри диапазона
        "mfv": np.nancumsum(v * np.nan_to_num(((c - low) - (h - c)) / rng)),
        # накопленный интрабар-дрейф (без объёма)
        "intrabar": np.nancumsum(body_frac),
        # баланс направлений баров
        "ret_sign": np.nancumsum(np.sign(np.nan_to_num(ret))),
    }


def build(df: pd.DataFrame) -> pd.DataFrame:
    """FFD-признаки в продовой форме: FFD(base, d) → rolling z(200) → clip(±8)."""
    out = pd.DataFrame(index=df.index)
    if len(df) < Z_WIN:
        return out
    bases = _base_series(df)
    for name, base, d in FEATURES:
        out[name] = _znorm(_frac_diff(bases[base], d), df.index)
    return out
