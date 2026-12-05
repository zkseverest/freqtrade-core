"""
Optuna — walk-forward оптимизация LightGBM для ORBFreqAIStrategy
================================================================
Симулирует FreqAI walk-forward: train 30 дней → val 7 дней → сдвиг 7 дней.
Найденные параметры работают именно в условиях FreqAI (не на глобальном сплите).

Метрика: среднее directional_accuracy по всем окнам с ML_K фильтром.
DA std логируется → видно стабильность модели по окнам.

Запуск:
  bash analytics/run_freqai_lgbm_optuna.sh

Dashboard:
  http://77.73.232.19:8095/  (study: freqai_lgbm_ltc_wf)
"""

from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pandas_ta as pta
import optuna
from lightgbm import LGBMRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)

# ── Настройки ─────────────────────────────────────────────────────────────────
DATA_FILE  = Path("/home/dev/trade/user-data-ai/data/binance/futures/LTC_USDT_USDT-1m-futures.feather")
# DATA_FILE  = Path("/home/dev/trade/user-data-ai/data/binance/futures/SOL_USDT_USDT-1m-futures.feather")

DB_PATH    = "sqlite:////home/dev/trade/analytics/orb_optuna.db"
STUDY_NAME = "freqai_lgbm_ltc_wf"   # wf = walk-forward

LABEL_PERIOD   = 120   # свечей вперёд для таргета (120m = 2 часа)
NY_OPEN_H      = 9
NY_OPEN_M      = 30
RANGE_MIN      = 5     # минут OR

# Walk-forward параметры — совпадают с FreqAI конфигом
TRAIN_DAYS     = 30    # train_period_days
VAL_DAYS       = 7     # backtest_period_days
MIN_TRAIN_BARS = 500   # минимум баров в окне обучения
MIN_VAL_SIG    = 5     # минимум сигналов в val-окне (иначе пропускаем)


# ── Подготовка данных ──────────────────────────────────────────────────────────

def load_and_prepare(path: Path) -> pd.DataFrame:
    df = pd.read_feather(path).copy()
    df = df.sort_values("date").reset_index(drop=True)

    tz = ZoneInfo("America/New_York")
    date_et = df["date"].dt.tz_convert(tz)
    df["_hour"]    = date_et.dt.hour
    df["_minute"]  = date_et.dt.minute
    df["_weekday"] = date_et.dt.dayofweek
    df["_date_et"] = date_et.dt.date.astype(str)

    # ── ORB диапазон дня ──────────────────────────────────────────────────────
    mask = (df["_hour"] == NY_OPEN_H) & \
           (df["_minute"] >= NY_OPEN_M) & \
           (df["_minute"] < NY_OPEN_M + RANGE_MIN)

    daily = (
        df[mask].groupby("_date_et")
        .agg(ny_high=("high", "max"), ny_low=("low", "min"))
        .reset_index()
    )
    df = df.merge(daily, on="_date_et", how="left")
    df["range_size"] = (df["ny_high"] - df["ny_low"]).replace(0, np.nan)
    df["range_pct"]  = df["range_size"] / df["close"] * 100

    # ── Фичи (совпадают с feature_engineering_* в ORBFreqAIStrategy) ─────────
    df["f_time_since_open"] = (
        (df["_hour"] - NY_OPEN_H) * 60 + df["_minute"] - NY_OPEN_M
    ).clip(0, 390) / 390.0

    df["f_hour"]      = df["_hour"]    / 23.0
    df["f_weekday"]   = df["_weekday"] / 4.0
    df["f_range_pct"] = df["range_pct"]

    # ATR 14 (как %-atr_pct-period)
    atr_s = pta.atr(df["high"], df["low"], df["close"], length=14)
    df["atr"]       = atr_s.fillna((df["high"] - df["low"]).rolling(14).mean())
    df["f_atr_pct"] = df["atr"] / df["close"] * 100

    # RSI 14 (как %-rsi-period)
    df["f_rsi"] = pta.rsi(df["close"], length=14)

    # ADX 14 (как %-adx-period)
    adx_df = pta.adx(df["high"], df["low"], df["close"], length=14)
    df["f_adx"] = adx_df["ADX_14"] if adx_df is not None else np.nan

    # Объём OR / среднедневной 14d (как %-open_vol_ratio)
    or_mask      = (df["_hour"] == NY_OPEN_H) & \
                   (df["_minute"] >= NY_OPEN_M) & \
                   (df["_minute"] < NY_OPEN_M + RANGE_MIN)
    or_vol       = df[or_mask].groupby("_date_et")["volume"].sum()
    daily_vol    = df.groupby("_date_et")["volume"].sum()
    daily_vol_14 = daily_vol.rolling(14, min_periods=1).mean()
    df["f_open_vol_ratio"] = (
        df["_date_et"].map(or_vol / daily_vol_14.where(daily_vol_14 > 0, np.nan))
        .fillna(1.0)
    )

    # Дневной контекст (как %-daily_trend_20, %-daily_mom_5)
    dagg = (
        df.groupby("_date_et")
        .agg(d_close=("close", "last"), d_high=("high", "max"), d_low=("low", "min"))
        .sort_index()
    )
    ema_20 = dagg["d_close"].ewm(span=20, adjust=False).mean()
    dagg["f_daily_trend_20"] = dagg["d_close"] / ema_20 - 1.0
    dagg["f_daily_mom_5"]    = dagg["d_close"].pct_change(5)

    atr_d = dagg["d_close"].rolling(14, min_periods=1).std()
    atr_d = atr_d.where(atr_d > 0, np.nan)
    dagg["f_dist_prev_high"] = ((dagg["d_close"] - dagg["d_high"].shift(1)) / atr_d).clip(-5, 5)
    dagg["f_dist_prev_low"]  = ((dagg["d_close"] - dagg["d_low"].shift(1))  / atr_d).clip(-5, 5)

    for col in ["f_daily_trend_20", "f_daily_mom_5", "f_dist_prev_high", "f_dist_prev_low"]:
        df[col] = df["_date_et"].map(dagg[col]).fillna(0.0)

    # ── Таргет (совпадает с set_freqai_targets) ───────────────────────────────
    fwd_return   = df["close"].shift(-LABEL_PERIOD) - df["close"]
    df["target"] = (fwd_return / df["range_size"]).clip(-4, 4)

    # ── Фильтр: только окно сигналов (9:35–14:59 ET, будние) ─────────────────
    sig = (
        (df["_weekday"] < 5) &
        (df["ny_high"].notna()) &
        (df["range_pct"] >= 0.3) &
        ((df["_hour"] > NY_OPEN_H) |
         ((df["_hour"] == NY_OPEN_H) & (df["_minute"] >= NY_OPEN_M + RANGE_MIN))) &
        (df["_hour"] < 15)
    )
    df = df[sig].copy()
    df = df.dropna(subset=["target", "f_atr_pct", "f_rsi", "f_adx"])
    df = df.reset_index(drop=True)
    return df


FEATURE_COLS = [
    "f_time_since_open", "f_hour", "f_weekday",
    "f_range_pct", "f_open_vol_ratio",
    "f_atr_pct", "f_rsi", "f_adx",
    "f_daily_trend_20", "f_daily_mom_5",
    "f_dist_prev_high", "f_dist_prev_low",
]


def build_windows(df: pd.DataFrame) -> list:
    """
    Walk-forward окна: train TRAIN_DAYS → val VAL_DAYS, шаг VAL_DAYS.
    Возвращает список (train_indices, val_indices).
    """
    dates = sorted(df["_date_et"].unique())
    windows = []
    i = 0
    while i + TRAIN_DAYS + VAL_DAYS <= len(dates):
        tr_dates  = set(dates[i : i + TRAIN_DAYS])
        val_dates = set(dates[i + TRAIN_DAYS : i + TRAIN_DAYS + VAL_DAYS])
        tr_idx    = df.index[df["_date_et"].isin(tr_dates)].tolist()
        val_idx   = df.index[df["_date_et"].isin(val_dates)].tolist()
        if len(tr_idx) >= MIN_TRAIN_BARS and len(val_idx) > 0:
            windows.append((tr_idx, val_idx))
        i += VAL_DAYS
    return windows


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """% баров где знак предсказания совпадает со знаком факта."""
    mask = y_true != 0
    if mask.sum() == 0:
        return 0.0
    return float((np.sign(y_true[mask]) == np.sign(y_pred[mask])).mean())


# ── Загрузка данных и построение окон (один раз при старте) ───────────────────

print("Загрузка данных...")
DF      = load_and_prepare(DATA_FILE)
WINDOWS = build_windows(DF)
X_ALL   = DF[FEATURE_COLS].values
y_ALL   = DF["target"].values
print(f"Баров в окне сигналов: {len(DF)}")
print(f"Walk-forward окон: {len(WINDOWS)}  "
      f"(~{TRAIN_DAYS}d train / {VAL_DAYS}d val)")
print(f"Диапазон: {DF['date'].min().date()} – {DF['date'].max().date()}")


# ── Objective ──────────────────────────────────────────────────────────────────

def objective(trial: optuna.Trial) -> float:
    params = {
        "n_estimators":  trial.suggest_int("n_estimators", 50, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves":    trial.suggest_int("num_leaves", 15, 100),
        "random_state":  42,
        "n_jobs":        2,
        "verbose":       -1,
    }
    ml_k = trial.suggest_float("ml_k", 0.2, 1.5, step=0.1)

    da_scores = []
    n_signals = []

    for tr_idx, val_idx in WINDOWS:
        X_tr, y_tr   = X_ALL[tr_idx], y_ALL[tr_idx]
        X_val, y_val = X_ALL[val_idx], y_ALL[val_idx]

        model = LGBMRegressor(**params)
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)

        std_p = y_pred.std()
        if std_p < 1e-9:
            continue  # модель выдала константу — пропускаем

        mean_p = y_pred.mean()
        sig_mask = (
            (y_pred > mean_p + ml_k * std_p) |
            (y_pred < mean_p - ml_k * std_p)
        )
        n_sig = int(sig_mask.sum())
        if n_sig < MIN_VAL_SIG:
            continue  # мало сигналов в окне

        da = directional_accuracy(y_val[sig_mask], y_pred[sig_mask])
        da_scores.append(da)
        n_signals.append(n_sig)

    if not da_scores:
        return 0.0

    mean_da = float(np.mean(da_scores))

    trial.set_user_attr("n_windows",     len(da_scores))
    trial.set_user_attr("da_std",        round(float(np.std(da_scores)), 4))
    trial.set_user_attr("avg_n_signal",  int(np.mean(n_signals)))

    return mean_da


# ── Запуск ─────────────────────────────────────────────────────────────────────

study = optuna.create_study(
    study_name=STUDY_NAME,
    storage=DB_PATH,
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
    load_if_exists=True,
)

print(f"\nStudy: {STUDY_NAME}  |  уже trials: {len(study.trials)}")
print(f"Dashboard: http://77.73.232.19:8095/")
print("-" * 60)

study.optimize(objective, n_trials=50, show_progress_bar=True)

best = study.best_trial
print(f"\n{'='*60}")
print(f"Лучший trial #{best.number}: mean DA = {best.value:.4f}")
print(f"Параметры: {best.params}")
print(f"Окон: {best.user_attrs['n_windows']}  "
      f"DA std: {best.user_attrs['da_std']}  "
      f"Avg signals/окно: {best.user_attrs['avg_n_signal']}")
