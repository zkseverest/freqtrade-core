"""
jks_levels — мультитаймфреймовые фракталы, пивоты и подбор торговых уровней.

Порт логики TSLab-стратегии JKSHM (автор идеи — К. Жданов, исходная реализация —
И. Вакула, TSLab 1.2.24.0) на pandas/numpy для Freqtrade.

Соответствие исходным C#-классам:
    Compression.cs  → resample_ohlc()          — сжатие базового ТФ в старшие
    Fractals.cs     → pivot_mask() (окно ±period//2, лаг подтверждения period//2+1)
    PivotUp/Down.cs → pivot_hold_series() с асимметричным окном (left/right)
    Strategy.evaluateAndAnalyzePotentialsAndStops() → add_jks_levels()

Ключевые идеи оригинала, которые сохранены:
    1. Уровень входа = последний подтверждённый пивот базового ТФ (PivotUp/PivotDown).
    2. Цель (prevUpPivot) ищется по фракталам старших ТФ: обход идёт таймфрейм за
       таймфреймом (30m → 1h → 2h → 4h → 1d), внутри таймфрейма — назад по времени
       от свежих фракталов к старым, в пределах «времени жизни» уровня. Каждый
       встреченный уровень выше текущего либо становится целью (если разрыв больше
       min_potential_pct), либо поднимает уровень входа и поиск продолжается.
       Порядок обхода важен: он хронологический, а не по возрастанию цены — именно
       поэтому уровень входа обычно остаётся вблизи рынка.
    3. Стоп-уровень ищется зеркально: спуск по поддержкам до разрыва больше
       stop_potential_pct → стоп под последней значимой поддержкой перед разрывом.
    4. Время жизни уровня (LevelLife): младший ТФ живёт сутки, старший — недели и
       месяцы. Просроченные уровни из набора выбывают.
    5. Если ни одного уровня выше/ниже нет — исторический экстремум: цель ставится
       с процентным запасом (в оригинале ×1.02 / ×0.98).

Отличия от оригинала (осознанные, задокументированы в журнале стратегии):
    - Старшие ТФ строятся штатным pandas-ресемплом базового ТФ; в оригинале своя
      компрессия с привязкой к началу торгового дня (на крипторынке 24/7
      привязка к полуночи UTC эквивалентна).
    - «Ценовой потенциал» оригинала (проверка high/low базового ТФ по ходу обхода)
      выполняется один раз на слой — по максимуму/минимуму слоя, а не бар за баром.
      Порядок срабатывания при этом может отличаться: оригинал прерывал поиск на
      первом же баре, где сработало любое из двух условий.

Lookahead-safety: пивот на баре p подтверждается только после закрытия бара p+right
и становится доступен с бара p+right+1. Уровни старших ТФ доступны базовому бару
только после закрытия соответствующего старшего бара.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from pandas import DataFrame, Series

# Минуты в одном баре для правил ресемпла pandas
RULE_MINUTES: Dict[str, int] = {
    "5min": 5,
    "15min": 15,
    "30min": 30,
    "1h": 60,
    "2h": 120,
    "4h": 240,
    "1D": 1440,
    # Недельные (понедельник 00:00 UTC, как у биржи) и месячные бары — ветка JKS Bounce, 23.09.2026.
    # Для месяца взят 31 день: лаг подтверждения фрактала avail = pivot + bar × (half+1) не может
    # наступить раньше реального закрытия бара (консервативно, без заглядывания).
    "W-MON": 10080,
    "MS": 44640,
}

NS_PER_DAY: int = 86_400_000_000_000


def _ns_int64(values) -> np.ndarray:
    """
    Время → int64 НАНОСЕКУНДЫ, независимо от единиц хранения pandas.

    pandas 3.x может хранить datetime в микросекундах ("us") — тогда голый
    .astype("int64") даёт МИКРОсекунды, и все константы модуля (NS_PER_DAY,
    bar_ns, life_ns) расходятся с данными в 1000 раз: уровни «не подтверждаются»,
    сроки жизни раздуваются. Приводим к "ns" явно (найдено 2026-09-03).
    """
    idx = pd.DatetimeIndex(values)
    return idx.as_unit("ns").asi8


@dataclass
class JKSLevelConfig:
    """
    Параметры построения уровней.

    Атрибуты:
        fractal_period: период фрактала старших ТФ (оригинал PeriodFractal = 7 →
            окно ±3 бара, подтверждение через 4 бара).
        pivot_left / pivot_right: окно пивота базового ТФ (оригинал 3 / 4).
        min_potential_pct: минимальный разрыв до цели, % (оригинал MinPotencial = 1.4).
        stop_potential_pct: минимальный разрыв под стоп-уровнем, %
            (оригинал PotencialForstopLong / PotencialForstopShort = 1.0).
        hist_extreme_margin_pct: запас для цели при историческом экстремуме, %
            (оригинал ×1.02 / ×0.98).
        timeframe_life_days: {правило ресемпла: время жизни уровня в днях}.
            Порядок словаря = порядок обхода таймфреймов (от младшего к старшему),
            как в SortedList оригинала. Оригинал: 30m → 7д, 1h → 14д, 2h → 30д,
            4h → 60д, 1d → 365д.
        base_life_days: время жизни уровней базового ТФ, дней (оригинал 1).
        include_base_fractals: включать ли фракталы базового ТФ в набор уровней
            (в оригинале поиск цели шёл только по старшим ТФ → False).
        layered_depth: слоистая глубина поиска (как в оригинале через
            `firstBarFormListSybol`): каждый следующий таймфрейм просматривает
            только историю ГЛУБЖЕ границы жизни предыдущего. 30m отвечает за
            последние 7 дней, 1h — за интервал 7–14 дней, 2h — 14–20 и так далее.
            False — каждый ТФ смотрит своё окно от текущего момента (слои
            перекрываются).
        price_potential: учитывать «ценовой потенциал» — вторую проверку оригинала:
            если в просматриваемом слое сам базовый ТФ ходил выше (ниже) уровня
            более чем на min_potential_pct, потенциал считается подтверждённым и
            поиск прекращается. Целью остаётся последний встреченный фрактал;
            если такого не было — цель не определена и вход запрещён.
    """

    fractal_period: int = 7
    pivot_left: int = 3
    pivot_right: int = 4
    min_potential_pct: float = 1.4
    stop_potential_pct: float = 1.0
    hist_extreme_margin_pct: float = 2.0
    timeframe_life_days: Dict[str, int] = field(
        default_factory=lambda: {"30min": 7, "1h": 14, "2h": 30, "4h": 60, "1D": 60}
    )
    base_life_days: int = 1
    include_base_fractals: bool = False
    layered_depth: bool = True
    price_potential: bool = True


# ============================================================
# 1. ПИВОТЫ И ФРАКТАЛЫ
# ============================================================

def pivot_mask(values: np.ndarray, left: int, right: int, is_high: bool) -> np.ndarray:
    """
    Bool-маска пивотов: values[p] — экстремум окна [p-left, p+right].

    Равенство соседних значений допускается — как в оригинальном C#, где условие
    сбрасывалось только при СТРОГО более высоком (низком) соседе.

    Аргументы:
        values: массив high (is_high=True) или low (is_high=False)
        left: число баров слева
        right: число баров справа
        is_high: True — верхний пивот, False — нижний
    """
    n = len(values)
    result = np.zeros(n, dtype=bool)
    if n < left + right + 1:
        return result

    s = pd.Series(values, dtype="float64")
    window = left + right + 1
    if is_high:
        # rolling(window).max() на баре p+right = максимум окна [p-left, p+right]
        win_extreme = s.rolling(window).max().shift(-right)
        mask = s >= win_extreme
    else:
        win_extreme = s.rolling(window).min().shift(-right)
        mask = s <= win_extreme

    result = mask.fillna(False).to_numpy(dtype=bool).copy()
    # Крайние бары окном не покрываются
    result[:left] = False
    if right > 0:
        result[-right:] = False
    return result


def pivot_hold_series(
    values: np.ndarray, left: int, right: int, is_high: bool
) -> np.ndarray:
    """
    «Удерживаемый» уровень пивота: значение последнего ПОДТВЕРЖДЁННОГО пивота.

    Аналог PivotUp.CalculatePivotUp / Fractals.GetUpFractalSeries: серия хранит
    последний найденный экстремум и переносит его вперёд до появления нового.
    Подтверждение приходит через right+1 баров после экстремума — раньше уровень
    использовать нельзя (иначе заглядывание в будущее).
    """
    mask = pivot_mask(values, left, right, is_high)
    raw = pd.Series(np.where(mask, values, np.nan), dtype="float64")
    confirmed = raw.shift(right + 1)
    return confirmed.ffill().to_numpy(dtype="float64")


def resample_ohlc(dataframe: DataFrame, rule: str) -> DataFrame:
    """
    Сжатие базового ТФ в старший (аналог Compression.GetConvertFromTime).

    Метка бара — время открытия (как в датафрейме Freqtrade), поэтому
    label="left", closed="left".
    """
    return (
        dataframe.set_index("date")
        .resample(rule, label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna(subset=["high", "low"])
    )


# ============================================================
# 2. УРОВНИ ОДНОГО ТАЙМФРЕЙМА
# ============================================================

@dataclass
class TimeframeLevels:
    """
    Подтверждённые уровни одного таймфрейма, отсортированные по времени.

    Поля:
        rule: правило ресемпла ("1h", "4h", ...)
        life_ns: время жизни уровня в наносекундах (LevelLife)
        pivot_ns: время формирования пивота
        avail_ns: время, с которого уровень подтверждён и доступен
        price: цена уровня
        death_ns: время СМЕРТИ уровня по пробою ценой базового ТФ (int64.max —
            не пробит; заполняется attach_death_times, только режим nearest_alive).
            Пробой в будущем не влияет на прошлые бары: жив на момент now, если
            death_ns > now — каузально по построению (проверено префикс-тестом).
    """

    rule: str
    life_ns: int
    pivot_ns: np.ndarray
    avail_ns: np.ndarray
    price: np.ndarray
    death_ns: np.ndarray | None = None

    def alive_levels(self, now_ns: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        ЖИВЫЕ уровни на момент now_ns (семантика «nearest_alive»): (цены, время
        формирования пивота). Живой = подтверждён (avail ≤ now), не протух
        (pivot > now − life), не пробит ценой (death > now).
        """
        hi = int(np.searchsorted(self.avail_ns, now_ns, side="right"))
        lo = int(np.searchsorted(self.pivot_ns, now_ns - self.life_ns, side="right"))
        if hi <= lo:
            return np.empty(0, dtype="float64"), np.empty(0, dtype="int64")
        prices = self.price[lo:hi]
        pivots = self.pivot_ns[lo:hi]
        if self.death_ns is None:
            return prices, pivots
        keep = self.death_ns[lo:hi] > now_ns
        return prices[keep], pivots[keep]

    def alive_prices(self, now_ns: int) -> np.ndarray:
        """Только цены живых уровней (см. alive_levels)."""
        return self.alive_levels(now_ns)[0]

    def window(self, now_ns: int, boundary_ns: int) -> np.ndarray:
        """
        Живые и подтверждённые уровни на момент now_ns, от старых к свежим.

        Аргументы:
            now_ns: текущий момент — позже него уровни ещё не подтверждены
            boundary_ns: верхняя граница слоя (при слоистой глубине — граница
                жизни предыдущего таймфрейма; иначе now_ns)
        """
        hi = int(np.searchsorted(self.avail_ns, now_ns, side="right"))
        if boundary_ns < now_ns:
            hi = min(hi, int(np.searchsorted(self.pivot_ns, boundary_ns, side="right")))
        lo = int(np.searchsorted(self.pivot_ns, now_ns - self.life_ns, side="right"))
        if hi <= lo:
            return np.empty(0, dtype="float64")
        return self.price[lo:hi]


def build_timeframe_levels(
    ohlc: DataFrame, rule: str, half: int, life_days: int, is_high: bool
) -> TimeframeLevels:
    """
    Построить уровни одного таймфрейма: фракталы + время подтверждения и жизни.

    Уровень доступен через half+1 баров после экстремума (лаг подтверждения
    фрактала в оригинале) и живёт life_days суток от момента формирования.
    """
    empty = TimeframeLevels(
        rule=rule,
        life_ns=int(life_days) * NS_PER_DAY,
        pivot_ns=np.empty(0, dtype="int64"),
        avail_ns=np.empty(0, dtype="int64"),
        price=np.empty(0, dtype="float64"),
    )
    if ohlc.empty:
        return empty

    values = (ohlc["high"] if is_high else ohlc["low"]).to_numpy(dtype="float64")
    mask = pivot_mask(values, half, half, is_high)
    if not mask.any():
        return empty

    pivot_times = ohlc.index[mask]
    bar_ns = RULE_MINUTES.get(rule, 15) * 60 * 1_000_000_000
    pivot_ns = _ns_int64(pivot_times)

    return TimeframeLevels(
        rule=rule,
        life_ns=int(life_days) * NS_PER_DAY,
        pivot_ns=pivot_ns,
        avail_ns=pivot_ns + bar_ns * (half + 1),
        price=values[mask],
    )


def collect_timeframe_levels(
    dataframe: DataFrame, cfg: JKSLevelConfig, base_rule: str
) -> Tuple[List[TimeframeLevels], List[TimeframeLevels]]:
    """
    Собрать уровни по всем таймфреймам конфига.

    Возвращает (верхние уровни, нижние уровни) — списки в порядке обхода:
    от младшего таймфрейма к старшему, как SortedList<Frames> в оригинале.
    """
    half = max(1, cfg.fractal_period // 2)
    rules: Dict[str, int] = {}
    if cfg.include_base_fractals:
        rules[base_rule] = cfg.base_life_days
    rules.update(cfg.timeframe_life_days)

    ups: List[TimeframeLevels] = []
    downs: List[TimeframeLevels] = []

    for rule, life_days in rules.items():
        if rule == base_rule:
            ohlc = dataframe.set_index("date")[["open", "high", "low", "close"]]
        else:
            ohlc = resample_ohlc(dataframe, rule)
        if len(ohlc) < cfg.fractal_period + 2:
            continue
        ups.append(build_timeframe_levels(ohlc, rule, half, life_days, True))
        downs.append(build_timeframe_levels(ohlc, rule, half, life_days, False))

    return ups, downs


def attach_death_times(
    levels: List[TimeframeLevels],
    ts: np.ndarray,
    extreme: np.ndarray,
    is_high: bool,
) -> None:
    """
    Проставить каждому уровню время смерти по пробою ценой базового ТФ.

    Верхний уровень (сопротивление) умирает на первом баре с high > цены уровня,
    нижний (поддержка) — с low < цены уровня; поиск начинается с момента
    ПОДТВЕРЖДЕНИЯ уровня (внутри окна фрактала пробой невозможен по построению).
    Касание ровно в цену пробоем не считается. Не пробит — int64.max.

    Аргументы:
        levels: уровни (модифицируются на месте — заполняется death_ns)
        ts: время баров базового ТФ, наносекунды (int64, по возрастанию)
        extreme: high (is_high=True) или low (is_high=False) базового ТФ
        is_high: True — верхние уровни, False — нижние
    """
    n = len(extreme)
    no_death = np.iinfo(np.int64).max
    chunk = 4096
    for tfl in levels:
        death = np.full(len(tfl.price), no_death, dtype="int64")
        starts = np.searchsorted(ts, tfl.avail_ns, side="left")
        for k in range(len(tfl.price)):
            price = tfl.price[k]
            i = int(starts[k])
            while i < n:
                j = min(n, i + chunk)
                hit = (extreme[i:j] > price) if is_high else (extreme[i:j] < price)
                pos = int(np.argmax(hit))
                if hit[pos]:
                    death[k] = int(ts[i + pos])
                    break
                i = j
        tfl.death_ns = death


# ============================================================
# 3. ПОДБОР УРОВНЕЙ (ядро evaluateAndAnalyzePotentialsAndStops)
# ============================================================

def _search_up(
    start: float,
    now_ns: int,
    levels: List[TimeframeLevels],
    layer_max: np.ndarray,
    min_gap_pct: float,
    margin_pct: float,
    layered: bool,
    use_price_potential: bool,
) -> Tuple[float, float, bool]:
    """
    Подъём вверх по живым уровням до первого разрыва больше min_gap_pct.

    Обход: таймфрейм за таймфреймом (от младшего к старшему), внутри таймфрейма —
    назад по времени от свежих уровней к старым (как в C#-цикле `for i = bar15; i--`).
    При layered=True каждый следующий ТФ смотрит только глубже границы жизни
    предыдущего — это перенос механики `firstBarFormListSybol` оригинала.

    Аргументы:
        layer_max: максимум high базового ТФ в слое каждого таймфрейма на текущем
            баре (для проверки «ценового потенциала» оригинала)

    Возвращает (уровень входа, цель, признак исторического максимума).
    Цель = NaN означает: потенциал подтверждён ценой, но уровня-цели выше нет —
    вход по такому сигналу оригинал запрещал условием `prevUpPivot > 0`.
    """
    current = start
    last_above = np.nan
    boundary = now_ns

    for idx, tfl in enumerate(levels):
        prices = tfl.window(now_ns, boundary)
        if prices.size and prices.max() > current:
            for k in range(prices.size - 1, -1, -1):
                price = prices[k]
                if price <= current:
                    continue
                last_above = price
                if (price - current) / current * 100.0 > min_gap_pct:
                    return current, price, False
                current = price

        # Ценовой потенциал: цена сама ходила выше уровня в пределах слоя
        if use_price_potential and idx < len(layer_max):
            top = layer_max[idx]
            if np.isfinite(top) and (top - current) / current * 100.0 > min_gap_pct:
                return current, last_above, False

        boundary = (now_ns - tfl.life_ns) if layered else now_ns

    return current, current * (1.0 + margin_pct / 100.0), True


def _search_down(
    start: float,
    now_ns: int,
    levels: List[TimeframeLevels],
    layer_min: np.ndarray,
    min_gap_pct: float,
    margin_pct: float,
    layered: bool,
    use_price_potential: bool,
) -> Tuple[float, float, bool]:
    """
    Спуск вниз по живым уровням до первого разрыва больше min_gap_pct.

    Зеркальная версия _search_up (шортовые цели и стоп лонга).
    """
    current = start
    last_below = np.nan
    boundary = now_ns

    for idx, tfl in enumerate(levels):
        prices = tfl.window(now_ns, boundary)
        if prices.size and prices.min() < current:
            for k in range(prices.size - 1, -1, -1):
                price = prices[k]
                if price >= current or price <= 0:
                    continue
                last_below = price
                if (current - price) / current * 100.0 > min_gap_pct:
                    return current, price, False
                current = price

        if use_price_potential and idx < len(layer_min):
            bottom = layer_min[idx]
            if np.isfinite(bottom) and (current - bottom) / current * 100.0 > min_gap_pct:
                return current, last_below, False

        boundary = (now_ns - tfl.life_ns) if layered else now_ns

    return current, current * (1.0 - margin_pct / 100.0), True


def build_layer_extremes(
    dataframe: DataFrame, levels: List[TimeframeLevels], base_minutes: int, layered: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Максимум high и минимум low базового ТФ в слое каждого таймфрейма.

    Слой таймфрейма при layered=True — интервал [now − life_tf, now − life_prev],
    при layered=False — всё окно [now − life_tf, now]. Нужен для «ценового
    потенциала»: в оригинале high/low базового ТФ проверялись на тех же барах,
    по которым шёл обход фракталов.

    Возвращает две матрицы формы (n_баров, n_таймфреймов).
    """
    n = len(dataframe)
    highs = dataframe["high"]
    lows = dataframe["low"]
    bars_per_day = max(1, int(1440 / base_minutes))

    layer_max = np.full((n, len(levels)), np.nan)
    layer_min = np.full((n, len(levels)), np.nan)

    prev_bars = 0
    for idx, tfl in enumerate(levels):
        life_bars = max(1, int(tfl.life_ns / NS_PER_DAY * bars_per_day))
        shift_bars = prev_bars if layered else 0
        window = max(1, life_bars - shift_bars)
        layer_max[:, idx] = (
            highs.rolling(window).max().shift(shift_bars).to_numpy(dtype="float64")
        )
        layer_min[:, idx] = (
            lows.rolling(window).min().shift(shift_bars).to_numpy(dtype="float64")
        )
        prev_bars = life_bars

    return layer_max, layer_min


def _add_potential_risk(df: DataFrame) -> None:
    """Потенциал (до цели) и риск (до стопа) в процентах от уровня входа."""
    df["long_potential_pct"] = (
        (df["long_target_level"] - df["long_entry_level"]) / df["long_entry_level"] * 100.0
    )
    df["long_risk_pct"] = (
        (df["long_entry_level"] - df["long_stop_level"]) / df["long_entry_level"] * 100.0
    )
    df["short_potential_pct"] = (
        (df["short_entry_level"] - df["short_target_level"]) / df["short_entry_level"] * 100.0
    )
    df["short_risk_pct"] = (
        (df["short_stop_level"] - df["short_entry_level"]) / df["short_entry_level"] * 100.0
    )


def _fill_nearest_alive(
    df: DataFrame, cfg: JKSLevelConfig,
    up_levels: List[TimeframeLevels], dn_levels: List[TimeframeLevels],
) -> None:
    """
    Режим nearest_alive (семантика пользователя, 2026-09-03).

    Уровень живёт с момента подтверждения, умирает по истечении срока жизни
    своего ТФ ЛИБО при пробое ценой базового ТФ (high > уровня для сопротивлений,
    low < уровня для поддержек; касание не пробой). Цель лонга = минимальный
    живой верхний уровень СТРОГО выше уровня входа; цель шорта — зеркально.
    Живых уровней за входом нет → цель NaN («путь свободен»).

    Подтягивания уровня входа и «ценового потенциала» из C#-обхода здесь НЕТ.
    Стоп-уровень ищется прежней механикой (_search_down/_search_up по живым
    по СРОКУ уровням, без учёта пробоя — как в chrono).

    Дополнительно: лестница живых уровней от close текущего бара —
    lvl_up_1..3 (ближайшие сопротивления), lvl_dn_1..3 (ближайшие поддержки) —
    для постоянной визуализации уровней на графике.
    """
    n = len(df)
    ts = _ns_int64(df["date"])
    highs = df["high"].to_numpy(dtype="float64")
    lows = df["low"].to_numpy(dtype="float64")
    closes = df["close"].to_numpy(dtype="float64")
    pivot_up = df["pivot_up"].to_numpy(dtype="float64")
    pivot_dn = df["pivot_dn"].to_numpy(dtype="float64")
    fract_up = df["fract_up"].to_numpy(dtype="float64")
    fract_dn = df["fract_dn"].to_numpy(dtype="float64")

    # Смерть уровней по пробою ценой базового ТФ
    attach_death_times(up_levels, ts, highs, True)
    attach_death_times(dn_levels, ts, lows, False)

    long_entry = np.full(n, np.nan)
    long_target = np.full(n, np.nan)
    long_stop = np.full(n, np.nan)
    short_entry = np.full(n, np.nan)
    short_target = np.full(n, np.nan)
    short_stop = np.full(n, np.nan)
    lvl_up = np.full((n, 3), np.nan)
    lvl_dn = np.full((n, 3), np.nan)
    # Ступень 1 лестницы: индекс ТФ и возраст уровня в часах (JKS Bounce)
    lvl_up_tf1 = np.full(n, -1, dtype="int64")
    lvl_dn_tf1 = np.full(n, -1, dtype="int64")
    lvl_up_age1 = np.full(n, np.nan)
    lvl_dn_age1 = np.full(n, np.nan)
    # Признаки уровня цели (ТЗ №3, 2026-09-11): ТФ уровня (индекс в лестнице),
    # возраст уровня в часах на момент бара, число живых уровней за входом
    long_target_tf = np.full(n, -1, dtype="int64")
    short_target_tf = np.full(n, -1, dtype="int64")
    long_target_age = np.full(n, np.nan)
    short_target_age = np.full(n, np.nan)
    long_n_beyond = np.zeros(n, dtype="int64")
    short_n_beyond = np.zeros(n, dtype="int64")

    stop_pot = cfg.stop_potential_pct
    margin = cfg.hist_extreme_margin_pct
    layered = cfg.layered_depth
    empty = np.empty(0, dtype="float64")
    empty_i = np.empty(0, dtype="int64")
    ns_per_hour = 3_600_000_000_000

    def _alive_all(levels: List[TimeframeLevels], now: int
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Живые уровни всех ТФ лестницы: (цены, индекс ТФ, время пивота)."""
        if not levels:
            return empty, empty_i, empty_i
        prices, tfs, pivots = [], [], []
        for k, t in enumerate(levels):
            p, pv = t.alive_levels(now)
            if p.size:
                prices.append(p)
                tfs.append(np.full(p.size, k, dtype="int64"))
                pivots.append(pv)
        if not prices:
            return empty, empty_i, empty_i
        return np.concatenate(prices), np.concatenate(tfs), np.concatenate(pivots)

    for i in range(n):
        now = int(ts[i])
        ups_alive, ups_tf, ups_pv = _alive_all(up_levels, now)
        dns_alive, dns_tf, dns_pv = _alive_all(dn_levels, now)

        # ── ЛОНГ: вход = пивот, цель = ближайшее живое сопротивление выше ──
        pu = pivot_up[i]
        if np.isfinite(pu) and pu > 0:
            long_entry[i] = pu
            mask = ups_alive > pu
            long_n_beyond[i] = int(mask.sum())
            if long_n_beyond[i]:
                j = int(np.argmin(np.where(mask, ups_alive, np.inf)))
                long_target[i] = float(ups_alive[j])
                long_target_tf[i] = int(ups_tf[j])
                long_target_age[i] = (now - int(ups_pv[j])) / ns_per_hour
        sd = fract_dn[i]
        if np.isfinite(sd) and sd > 0:
            long_stop[i], _, _ = _search_down(
                sd, now, dn_levels, empty, stop_pot, margin, layered, False
            )

        # ── ШОРТ: вход = пивот вниз, цель = ближайшая живая поддержка ниже ──
        pdn = pivot_dn[i]
        if np.isfinite(pdn) and pdn > 0:
            short_entry[i] = pdn
            mask = dns_alive < pdn
            short_n_beyond[i] = int(mask.sum())
            if short_n_beyond[i]:
                j = int(np.argmax(np.where(mask, dns_alive, -np.inf)))
                short_target[i] = float(dns_alive[j])
                short_target_tf[i] = int(dns_tf[j])
                short_target_age[i] = (now - int(dns_pv[j])) / ns_per_hour
        su = fract_up[i]
        if np.isfinite(su) and su > 0:
            short_stop[i], _, _ = _search_up(
                su, now, up_levels, empty, stop_pot, margin, layered, False
            )

        # ── Лестница живых уровней от close — визуализация ──
        c = closes[i]
        mu = ups_alive > c
        if mu.any():
            order = np.argsort(ups_alive[mu])
            au = ups_alive[mu][order]
            lvl_up[i, : min(3, au.size)] = au[:3]
            # ТФ и возраст ступени 1 (ветка JKS Bounce, 2026-09-23; значения lvl_* не меняются)
            lvl_up_tf1[i] = int(ups_tf[mu][order][0])
            lvl_up_age1[i] = (now - int(ups_pv[mu][order][0])) / ns_per_hour
        md_ = dns_alive < c
        if md_.any():
            order = np.argsort(dns_alive[md_])[::-1]
            ad = dns_alive[md_][order]
            lvl_dn[i, : min(3, ad.size)] = ad[:3]
            lvl_dn_tf1[i] = int(dns_tf[md_][order][0])
            lvl_dn_age1[i] = (now - int(dns_pv[md_][order][0])) / ns_per_hour

    df["long_entry_level"] = long_entry
    df["long_target_level"] = long_target
    df["long_stop_level"] = long_stop
    df["long_hist_max"] = np.zeros(n, dtype=bool)
    df["short_entry_level"] = short_entry
    df["short_target_level"] = short_target
    df["short_stop_level"] = short_stop
    df["short_hist_min"] = np.zeros(n, dtype=bool)
    for k in range(3):
        df[f"lvl_up_{k + 1}"] = lvl_up[:, k]
        df[f"lvl_dn_{k + 1}"] = lvl_dn[:, k]
    # Признаки цели: ТФ уровня цели (правило ресемпла, "" = цели нет),
    # возраст уровня цели в часах, число живых уровней за уровнем входа
    up_rules = np.array([t.rule for t in up_levels] + [""], dtype=object)
    dn_rules = np.array([t.rule for t in dn_levels] + [""], dtype=object)
    df["long_target_tf"] = up_rules[np.where(long_target_tf >= 0, long_target_tf, len(up_rules) - 1)]
    df["short_target_tf"] = dn_rules[np.where(short_target_tf >= 0, short_target_tf, len(dn_rules) - 1)]
    df["long_target_age_h"] = long_target_age
    df["short_target_age_h"] = short_target_age
    df["long_n_beyond"] = long_n_beyond
    df["short_n_beyond"] = short_n_beyond
    # Ближайшие живые уровни от close (ступень 1): правило ТФ ("" = уровня нет) и возраст, ч — JKS Bounce
    df["lvl_up_tf_1"] = up_rules[np.where(lvl_up_tf1 >= 0, lvl_up_tf1, len(up_rules) - 1)]
    df["lvl_dn_tf_1"] = dn_rules[np.where(lvl_dn_tf1 >= 0, lvl_dn_tf1, len(dn_rules) - 1)]
    df["lvl_up_age_h_1"] = lvl_up_age1
    df["lvl_dn_age_h_1"] = lvl_dn_age1


def add_jks_levels(
    dataframe: DataFrame,
    cfg: JKSLevelConfig,
    base_rule: str = "15min",
    target_mode: str = "chrono",
) -> DataFrame:
    """
    Добавить в датафрейм все уровни JKS.

    target_mode:
        "chrono" — оригинал C#: хронологический обход слоями с подтягиванием
            уровня входа и «ценовым потенциалом» (цель может отсутствовать).
        "nearest_alive" — семантика пользователя (2026-09-03): уровень живёт
            с подтверждения до истечения срока жизни ЛИБО до пробоя ценой;
            цель = БЛИЖАЙШИЙ живой уровень за уровнем входа (без подтягивания
            и без ценового потенциала); нет живых уровней — цель NaN («путь
            свободен», вход при этом РАЗРЕШЁН — решает стратегия). Дополнительно
            эмитится лестница живых уровней lvl_up_1..3 / lvl_dn_1..3 от close.

    Добавляемые колонки:
        pivot_up, pivot_dn    — пивоты базового ТФ (стартовые уровни входа)
        fract_up, fract_dn    — фракталы базового ТФ (стартовые уровни стопа)
        long_entry_level      — уровень пробоя для лонга
        long_target_level     — ближайшее сопротивление за уровнем входа (цель)
        long_stop_level       — значимая поддержка под входом (стоп)
        long_potential_pct    — потенциал до цели, %
        long_risk_pct         — расстояние вход → стоп, %
        long_hist_max         — цель получена как исторический максимум + запас
        short_*               — зеркальные колонки для шорта

    Аргументы:
        dataframe: датафрейм Freqtrade базового ТФ (обязательна колонка date)
        cfg: параметры уровней
        base_rule: правило ресемпла базового ТФ (для времени жизни его уровней)
    """
    if dataframe.empty:
        return dataframe

    df = dataframe
    highs = df["high"].to_numpy(dtype="float64")
    lows = df["low"].to_numpy(dtype="float64")

    # Пивоты базового ТФ — уровни входа (PivotUp/PivotDown в оригинале)
    df["pivot_up"] = pivot_hold_series(highs, cfg.pivot_left, cfg.pivot_right, True)
    df["pivot_dn"] = pivot_hold_series(lows, cfg.pivot_left, cfg.pivot_right, False)

    # Фракталы базового ТФ — стартовые уровни стопа (upper15Fractal/lower15Fractal)
    half = max(1, cfg.fractal_period // 2)
    df["fract_up"] = pivot_hold_series(highs, half, half, True)
    df["fract_dn"] = pivot_hold_series(lows, half, half, False)

    up_levels, dn_levels = collect_timeframe_levels(df, cfg, base_rule)

    # Режим пользователя 2026-09-03: цель = ближайший живой уровень
    if target_mode == "nearest_alive":
        _fill_nearest_alive(df, cfg, up_levels, dn_levels)
        _add_potential_risk(df)
        return df

    # Экстремумы базового ТФ по слоям — для проверки «ценового потенциала»
    base_minutes = RULE_MINUTES.get(base_rule, 15)
    layer_max, layer_min = build_layer_extremes(
        df, up_levels, base_minutes, cfg.layered_depth
    )

    n = len(df)
    ts = _ns_int64(df["date"])
    pivot_up = df["pivot_up"].to_numpy(dtype="float64")
    pivot_dn = df["pivot_dn"].to_numpy(dtype="float64")
    fract_up = df["fract_up"].to_numpy(dtype="float64")
    fract_dn = df["fract_dn"].to_numpy(dtype="float64")

    long_entry = np.full(n, np.nan)
    long_target = np.full(n, np.nan)
    long_stop = np.full(n, np.nan)
    long_hist = np.zeros(n, dtype=bool)
    short_entry = np.full(n, np.nan)
    short_target = np.full(n, np.nan)
    short_stop = np.full(n, np.nan)
    short_hist = np.zeros(n, dtype=bool)

    min_pot = cfg.min_potential_pct
    stop_pot = cfg.stop_potential_pct
    margin = cfg.hist_extreme_margin_pct

    layered = cfg.layered_depth
    price_pot = cfg.price_potential

    for i in range(n):
        now = int(ts[i])
        lmax = layer_max[i]
        lmin = layer_min[i]

        # ── ЛОНГ: уровень входа вверх от пивота, стоп вниз от нижнего фрактала ──
        start_up = pivot_up[i]
        if np.isfinite(start_up) and start_up > 0:
            entry, target, hist = _search_up(
                start_up, now, up_levels, lmax, min_pot, margin, layered, price_pot
            )
            long_entry[i] = entry
            long_target[i] = target
            long_hist[i] = hist

        # Стоп ищется без «ценового потенциала»: в оригинале для стоп-уровня
        # проверка по high/low велась по тому же правилу, что и для цели, но
        # прерывание поиска ценой стопа не задавало — стоп остаётся уровнем.
        start_dn_stop = fract_dn[i]
        if np.isfinite(start_dn_stop) and start_dn_stop > 0:
            stop_level, _, _ = _search_down(
                start_dn_stop, now, dn_levels, lmin, stop_pot, margin, layered, False
            )
            long_stop[i] = stop_level

        # ── ШОРТ: уровень входа вниз от пивота, стоп вверх от верхнего фрактала ─
        start_dn = pivot_dn[i]
        if np.isfinite(start_dn) and start_dn > 0:
            entry, target, hist = _search_down(
                start_dn, now, dn_levels, lmin, min_pot, margin, layered, price_pot
            )
            short_entry[i] = entry
            short_target[i] = target
            short_hist[i] = hist

        start_up_stop = fract_up[i]
        if np.isfinite(start_up_stop) and start_up_stop > 0:
            stop_level, _, _ = _search_up(
                start_up_stop, now, up_levels, lmax, stop_pot, margin, layered, False
            )
            short_stop[i] = stop_level

    df["long_entry_level"] = long_entry
    df["long_target_level"] = long_target
    df["long_stop_level"] = long_stop
    df["long_hist_max"] = long_hist
    df["short_entry_level"] = short_entry
    df["short_target_level"] = short_target
    df["short_stop_level"] = short_stop
    df["short_hist_min"] = short_hist

    # Потенциал (до цели) и риск (до стопа) в процентах от уровня входа
    _add_potential_risk(df)
    return df


# ============================================================
# 4. ВСПОМОГАТЕЛЬНОЕ ДЛЯ СТРАТЕГИИ
# ============================================================

def take_profit_price(
    entry_level: float,
    potential_pct: float,
    potential_split_pct: float,
    profit_fraction: float,
    profit_fixed_pct: float,
    is_long: bool,
) -> float:
    """
    Цена тейк-профита по правилу оригинала (evalLongProfitDependingOnPotential).

    Если потенциал уровня <= potential_split_pct — берём его долю (profit_fraction),
    иначе фиксированный profit_fixed_pct. Смысл: у «тесных» уровней цель скромнее,
    у широких — фиксированная, чтобы не ждать полного хода до сопротивления.
    """
    if potential_pct <= potential_split_pct:
        tp_pct = potential_pct * profit_fraction
    else:
        tp_pct = profit_fixed_pct
    if is_long:
        return entry_level * (1.0 + tp_pct / 100.0)
    return entry_level * (1.0 - tp_pct / 100.0)


def rolling_untouched(
    series: Series, level: Series, bars: int, above: bool
) -> Series:
    """
    Проверка «уровень не трогали последние bars баров».

    Аналог prevLevelUpUse / LastLevelDownStop оригинала: уровень, который уже
    пробивали, считается отработанным, и вход по нему запрещён.

    Аргументы:
        series: high (above=True) или low (above=False)
        level: проверяемый уровень
        bars: глубина проверки в барах (текущий бар не учитывается)
        above: True — уровень не должен был пробиваться вверх
    """
    if above:
        prior = series.shift(1).rolling(bars).max()
        return prior < level
    prior = series.shift(1).rolling(bars).min()
    return prior > level
