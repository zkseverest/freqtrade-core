"""
Группа strategy_metrics: rolling-метрики "качества торговли" самого актива (buy&hold).

Идея: трактуем сам инструмент как стратегию (доходность = pct_change), и считаем
по скользящему окну прошлых возвратов классические перформанс-метрики:
Sharpe, Sortino, Calmar, Omega/Gain-to-Pain, Ulcer, Max DD, Win Rate, Profit Factor,
Kelly, Tail ratio, Skew/Kurtosis, Vol-of-vol.

Это описание РЕЖИМА рынка через призму риск-метрик — то что обычно считают постфактум
по эквити стратегии, но здесь как ВХОДНАЯ фича для FreqAI.

⚠️ Lookahead: ВСЕ метрики past-only — rolling по возвратам, заканчивающимся на текущем
баре (close[t] известен на закрытии бара t). Никакого shift(-N). Безопасно для FreqAI.
"""
import numpy as np
import pandas as pd

GROUP = "strategy_metrics"

# Окна в барах: 24=1д, 72=3д, 168=неделя (для 1h ТФ)
WINDOWS = [24, 72, 168]


def build(df: pd.DataFrame) -> pd.DataFrame:
    """Строит rolling перформанс-метрики по нескольким окнам. Все past-only."""
    out = pd.DataFrame(index=df.index)
    if df.empty:
        return out

    close = df["close"]
    r = close.pct_change()                      # барный возврат
    gains = r.clip(lower=0.0)                    # положительные возвраты
    losses = (-r).clip(lower=0.0)               # модуль отрицательных возвратов
    downside_sq = np.minimum(r, 0.0) ** 2       # квадрат просадочной части

    for w in WINDOWS:
        mean_w = r.rolling(w).mean()
        std_w = r.rolling(w).std()
        std_safe = std_w.replace(0, np.nan)

        # --- Sharpe: средний возврат на единицу общей волатильности ---
        out[f"sharpe_{w}"] = mean_w / std_safe

        # --- Sortino: возврат на единицу downside-волатильности ---
        downside_dev = np.sqrt(downside_sq.rolling(w).mean()).replace(0, np.nan)
        out[f"sortino_{w}"] = mean_w / downside_dev

        # --- Max Drawdown по окну (через цену как эквити buy&hold) ---
        roll_peak = close.rolling(w).max()
        dd = close / roll_peak - 1.0            # текущая просадка от пика окна (<=0)
        max_dd_w = dd.rolling(w).min()          # самая глубокая просадка за окно
        out[f"max_dd_{w}"] = max_dd_w
        out[f"cur_dd_{w}"] = dd                 # где сейчас относительно пика

        # --- Calmar: доходность окна / глубина просадки ---
        total_ret_w = close / close.shift(w) - 1.0
        out[f"calmar_{w}"] = total_ret_w / max_dd_w.abs().replace(0, np.nan)

        # --- Ulcer Index: RMS просадок (штрафует затяжные DD) ---
        out[f"ulcer_{w}"] = np.sqrt((dd ** 2).rolling(w).mean())

        # --- Gain-to-Pain / Omega(0): сумма прибылей / сумма убытков ---
        sum_gain = gains.rolling(w).sum()
        sum_loss = losses.rolling(w).sum().replace(0, np.nan)
        out[f"gain_pain_{w}"] = sum_gain / sum_loss

        # --- Win Rate: доля баров с положительным возвратом ---
        out[f"win_rate_{w}"] = (r > 0).rolling(w).mean()

        # --- Profit Factor: средняя прибыль на средний убыток (на бар) ---
        avg_gain = gains.rolling(w).mean()
        avg_loss = losses.rolling(w).mean().replace(0, np.nan)
        out[f"profit_factor_{w}"] = avg_gain / avg_loss

        # --- Kelly fraction (proportional): mean / var ---
        out[f"kelly_{w}"] = mean_w / (std_w ** 2).replace(0, np.nan)

        # --- Tail ratio: |правый хвост| / |левый хвост| ---
        q95 = r.rolling(w).quantile(0.95)
        q05 = r.rolling(w).quantile(0.05)
        out[f"tail_ratio_{w}"] = q95 / q05.abs().replace(0, np.nan)

        # --- Форма распределения возвратов ---
        out[f"ret_skew_{w}"] = r.rolling(w).skew()
        out[f"ret_kurt_{w}"] = r.rolling(w).kurt()

        # --- Vol-of-vol: нестабильность волатильности ---
        out[f"vov_{w}"] = std_w.rolling(w).std()

    # Чистка бесконечностей и экстремальных выбросов от деления на ~0
    out = out.replace([np.inf, -np.inf], np.nan)
    # Жёсткие клипы на коэффициентах с возможным разлётом
    for col in out.columns:
        if any(k in col for k in ("calmar", "gain_pain", "profit_factor", "kelly", "tail_ratio")):
            out[col] = out[col].clip(-50.0, 50.0)

    return out
