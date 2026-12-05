"""
Группа orderflow: ордерфлоу из ленты сделок (aggTrades) Binance.

Источник — настоящий taker buy/sell из агрегированных сделок (не proxy по
направлению свечи, как в группе microstructure). Колонки подмешиваются upstream
(cli.py через `orderflow_dir`, аналогично vol_spot/funding): если их нет —
вся группа тихо пропускается.

Ожидаемые подмешанные колонки (перп; спот — с суффиксом _spot):
    of_taker_buy, of_taker_sell, of_delta, of_total_vol, of_ntrades, of_vwap

Покрывает ВЕСЬ каталог L0-признаков ордерфлоу из исследования
`user-data-ai/strategies/ETH_Orderflow_Microstructure_Research.md` —
сырые и производные, НЕЗАВИСИМО от того, какой IC они дали:
  Family A (направление): ofi, cvd_W, bsr_log, delta_z
  Family B (энергия/волатильность): ntr_z, vol_z, avgtr, avgtr_z, disp_z
  Family C (накопление→разгрузка): effort_result(C1), divergence(C2),
                                    delta_persist(C3), exhaust(C4), climax(C5)
  Кросс-рынок spot↔perp: дивергенция потока, ratio активности/объёма.

Результаты IC (для справки, см. журнал): НАПРАВЛЕНИЕ — шум (|IC|≲0.03,
слабый контртренд); ВОЛАТИЛЬНОСТЬ — сильно (ntr/vol/disp IC 0.25–0.34);
«спот опережает перп» отвергнуто. Признаки оставлены все — отбор делает
сам Feature Lab (MI/permutation), а ценность валидируется на стратегии.

НЕ покрыто (нужен L1/L2 пере-расчёт сырья, недоступно из часового feather):
  Family D (профиль объёма: POC/VA/skew), Family E (жизнь уровней),
  Family F (паттерн × микроструктура, sub-bar delta).
"""
import numpy as np
import pandas as pd

GROUP = "orderflow"

# Окна сглаживания/накопления (часы)
WINS = [6, 24, 48]
ZWINS = [50, 100]
EPS = 1e-9


def _zscore(s: pd.Series, w: int) -> pd.Series:
    """Rolling z-score."""
    return (s - s.rolling(w).mean()) / (s.rolling(w).std() + EPS)


def _roll_slope_norm(s: pd.Series, w: int) -> pd.Series:
    """
    Нормированный наклон за окно: прирост за w баров, делённый на rolling-std.
    Делает наклоны разных рядов (CVD vs цена) сопоставимыми для дивергенции.
    """
    delta = s - s.shift(w)
    return delta / (s.rolling(w).std() + EPS)


def _flow_features(df: pd.DataFrame, suf: str = "") -> pd.DataFrame:
    """
    Все ордерфлоу-признаки одного рынка. suf="" для перпа, "_spot" для спота.
    Использует колонки of_*{suf} + OHLC из df (high/low/close общие).
    """
    out = pd.DataFrame(index=df.index)
    buy = df[f"of_taker_buy{suf}"]
    sell = df[f"of_taker_sell{suf}"]
    delta = df[f"of_delta{suf}"]
    total = df[f"of_total_vol{suf}"]
    ntr = df[f"of_ntrades{suf}"]
    vwap = df[f"of_vwap{suf}"]
    h, l, c = df["high"], df["low"], df["close"]
    rng = (h - l).replace(0, np.nan)

    p = suf  # суффикс имён результата

    # --- Family A: направленный поток ---
    ofi = delta / (total + EPS)                       # imbalance [-1,1]
    out[f"ofi{p}"] = ofi
    out[f"bsr_log{p}"] = np.log((buy + 1) / (sell + 1))
    for w in ZWINS:
        out[f"delta_z{p}_{w}"] = _zscore(delta, w)
    # CVD за окно (нормированная кумулятивная дельта; сырой CVD нестационарен)
    for w in WINS:
        out[f"cvd{p}_{w}"] = delta.rolling(w).sum() / (total.rolling(w).sum() + EPS)
    # VWAP-отклонение цены (перп-close vs ордерфлоу-VWAP бара)
    out[f"vwap_dist{p}"] = (c - vwap) / (vwap + EPS)

    # --- Family B: энергия / волатильность ---
    for w in ZWINS:
        out[f"ntr_z{p}_{w}"] = _zscore(ntr, w)
        out[f"vol_z{p}_{w}"] = _zscore(total, w)
    avgtr = total / (ntr + EPS)                       # средний размер сделки
    out[f"avgtr{p}"] = avgtr
    out[f"avgtr_z{p}"] = _zscore(avgtr, 100)
    disp = rng / c                                    # дисперсия (HL-диапазон)
    out[f"disp_z{p}"] = _zscore(disp, 100)

    # --- Family C: накопление → разгрузка ---
    # C1 поглощение: много объёма, мало хода
    effort = total / rng
    out[f"effort_result{p}"] = _zscore(effort, 100)
    # C2 дивергенция: CVD растёт, цена стоит (нормированные наклоны)
    for w in [6, 24]:
        cvd_cum = delta.cumsum()
        out[f"divergence{p}_{w}"] = _roll_slope_norm(cvd_cum, w) - _roll_slope_norm(c, w)
    # C3 односторонность потока N баров (persist)
    sgn = np.sign(delta)
    for w in [6, 24]:
        out[f"delta_persist{p}_{w}"] = sgn.rolling(w).mean()
    # C4 истощение: persist высокий, |delta| падает
    persist6 = sgn.rolling(6).mean()
    dabs = delta.abs()
    out[f"exhaust{p}"] = persist6 * (-(dabs - dabs.shift(3)))
    # C5 климакс: пик активности и пик дисперсии одновременно
    out[f"climax{p}"] = _zscore(ntr, 100) * _zscore(disp, 100)

    return out


def build(df: pd.DataFrame) -> pd.DataFrame:
    # Без подмешанных ордерфлоу-колонок группа пропускается
    if "of_delta" not in df.columns:
        return pd.DataFrame(index=df.index)

    out = _flow_features(df, suf="")

    # --- Кросс-рынок spot↔perp (если подмешан спотовый ордерфлоу) ---
    if "of_delta_spot" in df.columns:
        out = pd.concat([out, _flow_features(df, suf="_spot")], axis=1)
        out = pd.concat([out, _cross_market(df)], axis=1)

    return out


def _cross_market(df: pd.DataFrame) -> pd.DataFrame:
    """
    Различия потока перп vs спот. Гипотеза lead-lag отвергнута на 1h (см. журнал),
    но дивергенции оставлены — отбор/валидация решат на стратегии.
    """
    out = pd.DataFrame(index=df.index)
    ofi_p = df["of_delta"] / (df["of_total_vol"] + EPS)
    ofi_s = df["of_delta_spot"] / (df["of_total_vol_spot"] + EPS)
    # Расхождение направленного дисбаланса между рынками
    out["xm_ofi_diff"] = ofi_p - ofi_s
    # Кто активнее: лог-отношение числа сделок и объёма
    out["xm_ntr_ratio"] = np.log((df["of_ntrades"] + 1) / (df["of_ntrades_spot"] + 1))
    out["xm_vol_ratio"] = np.log((df["of_total_vol"] + EPS) / (df["of_total_vol_spot"] + EPS))
    # Дивергенция накопления (CVD) перп vs спот за 24ч
    cvd_p = df["of_delta"].rolling(24).sum() / (df["of_total_vol"].rolling(24).sum() + EPS)
    cvd_s = df["of_delta_spot"].rolling(24).sum() / (df["of_total_vol_spot"].rolling(24).sum() + EPS)
    out["xm_cvd24_diff"] = cvd_p - cvd_s
    return out
