"""
Тесты группы changepoint (CUSUM). Запуск из /home/dev/trade/analytics:

    python3 -m feature_lab._test_changepoint

pytest в окружении нет — самостоятельный раннер, каждый тест возвращает (ok, сообщение).
Проверяются: причинность (poison-тест), свойства теста Пейджа, сброс накопителя,
инвариантность к масштабу цены, качество выхода (NaN/dtypes/уникальность имён).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from feature_lab.features import changepoint as cp

SEED = 42


# ─────────────────────────────────────────────────────────────────────────────
# СИНТЕТИЧЕСКИЕ ДАННЫЕ
# ─────────────────────────────────────────────────────────────────────────────
def _ohlcv_from_close(close: np.ndarray, seed: int = SEED) -> pd.DataFrame:
    """OHLCV вокруг заданной траектории close (диапазон бара ~0.3% цены)."""
    rng = np.random.default_rng(seed)
    n = len(close)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    spread = np.abs(close) * 0.003
    high = close + spread * rng.uniform(0.2, 1.0, n)
    low = close - spread * rng.uniform(0.2, 1.0, n)
    open_ = np.r_[close[0], close[:-1]]
    vol = rng.lognormal(mean=5.0, sigma=0.4, size=n)
    return pd.DataFrame({"open": open_, "high": high, "low": low,
                         "close": close, "volume": vol}, index=idx)


def _noise_df(n: int = 1500, sigma: float = 0.002, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, sigma, n)))
    return _ohlcv_from_close(close, seed)


def _drift_df(n: int = 1500, sigma: float = 0.002, drift: float = 0.0015,
              seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(drift, sigma, n)))
    return _ohlcv_from_close(close, seed)


# ─────────────────────────────────────────────────────────────────────────────
# ТЕСТЫ
# ─────────────────────────────────────────────────────────────────────────────
def test_causality(df: pd.DataFrame) -> tuple[bool, str]:
    """Poison-тест на lookahead: расчёт на усечённом ряде df[:t] обязан совпасть
    со срезом [:t] полного расчёта. Любое заглядывание вперёд ломает равенство."""
    full = cp.build(df)
    t = int(len(df) * 0.7)
    trunc = cp.build(df.iloc[:t])
    cols = [c for c in full.columns if c in trunc.columns]
    if len(cols) != len(full.columns):
        return False, f"состав колонок разошёлся: {len(cols)} из {len(full.columns)}"
    a = full[cols].iloc[:t].to_numpy(dtype="float64")
    b = trunc[cols].to_numpy(dtype="float64")
    same_nan = (~np.isfinite(a)) == (~np.isfinite(b))
    m = np.isfinite(a) & np.isfinite(b)
    close = np.allclose(a[m], b[m], rtol=1e-9, atol=1e-12)
    if not same_nan.all():
        bad = [cols[j] for j in np.unique(np.argwhere(~same_nan)[:, 1])]
        return False, f"разная маска NaN: {bad[:5]}"
    if not close:
        diff = np.abs(a[m] - b[m])
        j = np.argmax(diff)
        return False, f"значения расходятся, max|Δ|={diff[j]:.3e}"
    return True, f"{len(cols)} колонок, срез {t} баров — совпадение бит-в-бит"


def test_page_properties() -> tuple[bool, str]:
    """Свойства теста Пейджа на ядре: шум ниже дрейфа не даёт событий,
    устойчивый снос — даёт, знак событий соответствует направлению сноса."""
    rng = np.random.default_rng(SEED)
    quiet = rng.normal(0.0, 0.1, 5000)          # σ=0.1 << k=0.5 → накопитель гасится дрейфом
    _, _, ev_q = cp._cusum_kernel(quiet, cp.DRIFT_K, 4.0)
    if (ev_q != 0).sum() != 0:
        return False, f"на шуме σ=0.1 при k=0.5 сработало {(ev_q != 0).sum()} событий"

    up = rng.normal(0.8, 0.2, 2000)             # снос 0.8 > k → устойчивое накопление вверх
    _, _, ev_u = cp._cusum_kernel(up, cp.DRIFT_K, 4.0)
    n_up, n_dn = int((ev_u == 1).sum()), int((ev_u == -1).sum())
    if n_up == 0 or n_dn != 0:
        return False, f"снос вверх: событий ↑={n_up}, ↓={n_dn} (ожидалось ↑>0, ↓=0)"

    dn = rng.normal(-0.8, 0.2, 2000)
    _, _, ev_d = cp._cusum_kernel(dn, cp.DRIFT_K, 4.0)
    if int((ev_d == -1).sum()) == 0 or int((ev_d == 1).sum()) != 0:
        return False, "снос вниз дал неверный знак событий"
    return True, f"шум: 0 событий; снос ↑: {n_up} событий, знак корректен"


def test_reset_and_bounds() -> tuple[bool, str]:
    """После события соответствующий накопитель сброшен в 0; между событиями
    накопители не выходят за порог (S⁺ ≤ h, S⁻ ≥ −h)."""
    rng = np.random.default_rng(SEED)
    x = rng.normal(0.1, 1.0, 8000)
    h = 4.0
    sp, sn, ev = cp._cusum_kernel(x, cp.DRIFT_K, h)
    up_i, dn_i = np.flatnonzero(ev == 1), np.flatnonzero(ev == -1)
    if up_i.size == 0 or dn_i.size == 0:
        return False, "не получено событий обоих знаков — тест не информативен"
    if not (np.all(sp[up_i] == 0.0) and np.all(sn[dn_i] == 0.0)):
        return False, "накопитель не сброшен после события"
    if sp.max() > h or sn.min() < -h:
        return False, f"выход за порог: max S⁺={sp.max():.3f}, min S⁻={sn.min():.3f}, h={h}"
    return True, f"сброс корректен ({up_i.size}↑/{dn_i.size}↓ событий), |S| ≤ h"


def test_scale_invariance(df: pd.DataFrame) -> tuple[bool, str]:
    """Умножение всех цен на константу не меняет признаки: ретёрны нормированы на ATR,
    пороги заданы в ATR-единицах. Проверка обёртки, а не только формулы."""
    scaled = df.copy()
    for col in ("open", "high", "low", "close"):
        scaled[col] = scaled[col] * 137.0
    a, b = cp.build(df), cp.build(scaled)
    if list(a.columns) != list(b.columns):
        return False, "состав колонок изменился при масштабировании"
    x, y = a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64")
    m = np.isfinite(x) & np.isfinite(y)
    if ((~np.isfinite(x)) != (~np.isfinite(y))).any():
        return False, "маска NaN изменилась при масштабировании"
    if not np.allclose(x[m], y[m], rtol=1e-6, atol=1e-9):
        j = int(np.argmax(np.abs(x[m] - y[m])))
        return False, f"расхождение max|Δ|={np.abs(x[m] - y[m])[j]:.3e}"
    return True, "×137 к ценам — признаки не изменились"


def test_output_quality(df: pd.DataFrame) -> tuple[bool, str]:
    """Уникальность имён, числовые dtypes, отсутствие NaN после прогрева,
    отсутствие бесконечностей и вырожденных (константных) колонок."""
    out = cp.build(df)
    if out.columns.duplicated().any():
        return False, f"дубли имён: {list(out.columns[out.columns.duplicated()])}"
    non_num = [c for c in out.columns if not np.issubdtype(out[c].dtype, np.number)]
    if non_num:
        return False, f"нечисловые dtypes: {non_num}"
    if np.isinf(out.to_numpy(dtype="float64")).any():
        return False, "в выходе есть inf"
    warm = 300                                   # прогрев: ATR(14) + rolling 200 рангов
    tail_nan = out.iloc[warm:].isna().mean()
    bad = tail_nan[tail_nan > 0.0]
    if len(bad):
        return False, f"NaN после прогрева: {bad.head(5).to_dict()}"
    const = [c for c in out.columns if out[c].iloc[warm:].nunique() <= 1]
    if const:
        return False, f"константные колонки: {const}"
    return True, f"{out.shape[1]} колонок, warmup ≤ {warm} баров, NaN/inf/констант нет"


def test_prod_format(df: pd.DataFrame) -> tuple[bool, str]:
    """Прод-формат: у движка FreqAI df приходит с RangeIndex и колонкой date.
    Значения обязаны совпасть с лабораторным расчётом (индекс не используется)."""
    prod = df.reset_index().rename(columns={"index": "date"})
    a = cp.build(df).to_numpy(dtype="float64")
    b = cp.build(prod).to_numpy(dtype="float64")
    m = np.isfinite(a) & np.isfinite(b)
    if a.shape != b.shape or not np.allclose(a[m], b[m], rtol=1e-9, atol=1e-12):
        return False, "лабораторный и прод-формат дают разный результат"
    return True, "RangeIndex+date ≡ DatetimeIndex"


def test_carriers_optional(df: pd.DataFrame) -> tuple[bool, str]:
    """Носители of_delta / pos_funding подключаются, если cli их подмешал, и не ломают
    расчёт при отсутствии (тихий пропуск, как в группах orderflow/positioning)."""
    base = cp.build(df)
    if any(c.startswith("cusum_of_") for c in base.columns):
        return False, "of-носитель появился без колонки of_delta"
    rng = np.random.default_rng(SEED)
    ext = df.copy()
    ext["of_delta"] = rng.normal(0, 1000, len(df))
    ext["pos_funding"] = np.repeat(rng.normal(0, 1e-4, len(df) // 8 + 1), 8)[:len(df)]
    rich = cp.build(ext)
    n_of = sum(c.startswith("cusum_of_") for c in rich.columns)
    n_fund = sum(c.startswith("cusum_fund_") for c in rich.columns)
    if n_of != 9 or n_fund != 9:
        return False, f"ожидалось 9+9 колонок носителей, получено {n_of}+{n_fund}"
    if list(base.columns) != [c for c in rich.columns if c in base.columns]:
        return False, "подключение носителей изменило порядок базовых колонок"
    return True, f"без сырья — пропуск; с сырьём — +{n_of} of, +{n_fund} funding"


def main() -> int:
    noise, drift = _noise_df(), _drift_df()
    tests = [
        ("причинность (poison-тест, шум)", lambda: test_causality(noise)),
        ("причинность (poison-тест, тренд)", lambda: test_causality(drift)),
        ("свойства теста Пейджа", test_page_properties),
        ("сброс накопителя и границы", test_reset_and_bounds),
        ("инвариантность к масштабу цены", lambda: test_scale_invariance(drift)),
        ("качество выхода", lambda: test_output_quality(noise)),
        ("прод-формат (date + RangeIndex)", lambda: test_prod_format(noise)),
        ("опциональные носители", lambda: test_carriers_optional(noise)),
    ]
    failed = 0
    for name, fn in tests:
        try:
            ok, msg = fn()
        except Exception as exc:                        # noqa: BLE001
            ok, msg = False, f"{type(exc).__name__}: {exc}"
        print(f"{'✅' if ok else '❌'} {name}: {msg}")
        failed += int(not ok)
    print(f"\nИтог: {len(tests) - failed}/{len(tests)} тестов пройдено")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
