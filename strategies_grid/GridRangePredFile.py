"""
GridRangePredFile — Grid-Range ступень M, программа m2 (бриф `agent/factory/briefs/Grid_Range_ML_2026-10.md` §9.1): ML-гейт и правила `ref_*` по ГОТОВЫМ
предсказаниям из файла (одна модель на все пары `gl_pooled.py`, сводный дамп `gl_m2_dump.py`), без FreqAI. Журнал: `user-data-ai/strategies/Grid_Range_ML_Research.md`.

Наследует `GridRangeBaseline` (md5 dcf90df1, не тронут): индикаторы, сигналы и исполнение (вход, решётка, стоп, выход, барьер, запрет перевхода) — целиком базы.
  * секция `grid`: `ml` — спецификация гейта стенда `grid_stand.py` (`<атомы grid_gate через +>[@pfN,wN,mN]`, по умолчанию pf100); `ml_pred_dir` — дамп формата FreqAI
    (`<пара>.feather`: date, do_predict, &-<голова>, ref_*), склейка по date, нет файла → do_predict 0; `ml_pf_events` — файл событий порога по портфелю стенда
    (`out/_pf/<ключ>.feather`, ключ `grid_stand.pf_key` того же узла и дампа);
  * гейт — `grid_gate.gate_mask` (тот же код, что у стенда); события порога — сигналы узла без окна `trade_from` на популяции do_predict == 1; порог по портфелю —
    `mr_gate.portfolio_threshold` по файлу событий (последние N событий всех пар строго раньше бара, минимум 10 — причинно); сигнал, которого нет среди событий файла,
    порога не имеет и не допускается (как в стенде);
  * `ml none` — движок = `GridRangeBaseline` бит-в-бит (дамп не читается, сигналы не меняются); `base_dp` — сигналы на популяции do_predict == 1;
  * узлы m2 — классы-наследники с атрибутом `NODE` (`GridM2Nodes.py`): параметры узла по умолчанию, секция `grid` конфига поверх (у вьюера FreqUI секции `grid` нет);
  * вьюер FreqUI (RunMode.WEBSERVER, ошибки #38 / #38b): ТФ индикаторов — по шагу дат кадра (в конфиге вьюера 1h, данные 2h); дамп и события — запасной каталог
    `grid_m2/{pred,_pf}/` рядом с файлом стратегии.
Метки времени порога — в наносекундах (`as_unit("ns")`: кадр freqtrade хранит date в ms — урок bot42).
Программа m3 (бриф §10.2–§10.3): `grid.liq_log` — диагностика плеча (строка LIQ в лог при полной решётке: цена ликвидации против стопа движка); портфельная пауза П3 —
`grid.pause_h` (0 — выкл), `pause_adds`, `pause_pairs`, `pause_win`; лимит позиций П2 — `max_open_trades` конфига (одним ботом на 36 пар). Всё по умолчанию выкл → движок m2 бит-в-бит.
Программа m4 (бриф §12.1–§12.2): плечо от волатильности сделки — `grid.lev_mode` fixed (база, `grid.leverage`) | atr | file, `lev_cap`, `lev_min` (3), `lev_reserve` (1.0 % цены),
`lev_file` (CSV пара, сигнальный бар → плечо); строка LEV в лог на каждое назначение; `liq_log` — дополнительно строка LIQX на КАЖДОЕ исполнение ордера (нога, плечо, средняя,
ликвидация, стоп, расстояния в долях цены). По умолчанию fixed → движок m3 бит-в-бит.
Программа m5 (бриф §13.1, блок N): `grid.sl_mode` off — `custom_stoploss` возвращает None (стоп движка выключен; остаётся начальный стоп freqtrade −0.99 маржи) → выход
только ликвидацией, по средней SMA20 и барьером (`hb` 0 — без барьера). По умолчанию (atr) — движок m4 бит-в-бит.
"""
from __future__ import annotations

import bisect
import copy
import logging
import os
import sys
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from pandas import DataFrame

for _p in ("/home/dev/trade", "/freqtrade", os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.append(_p)

from freqtrade.persistence import Trade  # noqa: E402
from GridRangeBaseline import GridRangeBaseline  # noqa: E402
from analytics.signals import grid_gate  # noqa: E402
from analytics.signals import grid_range as gc  # noqa: E402
from analytics.signals import mr_core as mc  # noqa: E402

logger = logging.getLogger(__name__)

PF_DEFAULT = 100                          # порог по портфелю по умолчанию (как `grid_stand.PF_DEFAULT`)
PLOT_BOOL = ("in_va", "pin_l", "pin_s")   # булевы колонки графика → 0 / 1 (FreqUI рисует числа)

# График FreqUI (решение пользователя 14.10, m2): лента Боллинджера, средняя SMA20, область стоимости; ранг ATR %, «внутри области», пин-бары, ATR %
PLOT_BASE: Dict = {
    "main_plot": {"g_bb_up": {"color": "#6fa8dc"}, "g_bb_lo": {"color": "#6fa8dc"}, "g_mean": {"color": "#ff8c00"},
                  "g_val": {"color": "#93c47d"}, "g_vah": {"color": "#e06666"}, "g_poc": {"color": "#c080ff"}},
    "subplots": {"vol_rank_365": {"vol_rank_365": {"color": "#c04040"}},
                 "in_va": {"in_va": {"color": "#40a040", "type": "bar"}},
                 "pin_l / pin_s": {"pin_l": {"color": "#00a000", "type": "bar"}, "pin_s": {"color": "#c00000", "type": "bar"}},
                 "atr_pct": {"atr_pct": {"color": "#808000"}}},
}


def plot_with(cols: List[str]) -> Dict:
    """plot_config базы + подграфик «ml» с колонками гейта узла (головы `&-…` и правила `ref_…`)."""
    pc = copy.deepcopy(PLOT_BASE)
    if cols:
        palette = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")
        pc["subplots"]["ml"] = {c: {"color": palette[k % len(palette)]} for k, c in enumerate(cols)}
    return pc


def parse_ml(ml: str) -> Tuple[str, Dict]:
    """'veto:mae_13:0.3+veto:ref_volrank:0.3@pf100' → (спецификация grid_gate, опции порога {window, min_events, pf}) — семантика `grid_stand.parse_ml`."""
    spec, _, opt = ml.partition("@")
    o = {"window": grid_gate.WINDOW_DEFAULT, "min_events": grid_gate.MIN_EVENTS_DEFAULT, "pf": PF_DEFAULT}
    for tok in (opt.split(",") if opt else []):
        if tok.startswith("pf"):
            o["pf"] = int(tok[2:])
        elif tok.startswith("w"):
            o["window"] = int(tok[1:])
            o["pf"] = 0
        elif tok.startswith("m"):
            o["min_events"] = int(tok[1:])
        else:
            raise ValueError(f"grid.ml: неизвестная опция порога {tok} в {ml}")
    grid_gate.parse_spec(spec)                                     # проверка синтаксиса
    return spec, o


class GridRangePredFile(GridRangeBaseline):
    """Правила Grid-Range + ML-гейт / правила ref_* по предсказаниям из файла (объединённая модель) и порогу по портфелю из файла событий стенда."""

    NODE: Dict = {}                       # параметры узла по умолчанию (классы GridM2_<№>); секция grid конфига — поверх
    plot_config = plot_with([])

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        if self.NODE:
            g: Dict = {**gc.DEFAULTS, **self.EXEC_DEFAULTS, **self.NODE, **dict(config.get("grid", {}))}
            if g.get("side") and g["side"] != "both":           # синонимы — как в GridRangeBaseline.__init__
                g["sides"] = g["side"]
            if g["add_mode"] == "edge":
                g["level_mode"] = "edge"
            if g["base_exit"] == "ema3":
                g["xf"] = 3
            self.g = g
        self.ml_spec, self.ml_opt = parse_ml(str(self.g.get("ml") or "none"))
        self.pred_dir: str = self._resolve(str(self.g.get("ml_pred_dir") or ""), "pred")
        self.pf_events: str = self._resolve(str(self.g.get("ml_pf_events") or ""), "_pf")
        self._pf_cache: Dict = {}

    @staticmethod
    def _resolve(path: str, sub: str) -> str:
        """Путь из конфига; если его нет (вьюер FreqUI) — `grid_m2/<sub>/<имя>` рядом с файлом стратегии."""
        if not path or os.path.exists(path):
            return path
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grid_m2", sub, os.path.basename(path.rstrip("/")))
        return alt if os.path.exists(alt) else path

    def _is_webserver(self) -> bool:
        if self.dp is None:
            return False
        from freqtrade.enums import RunMode
        return self.dp.runmode == RunMode.WEBSERVER

    def _stop_abs(self, trade, ctx: Dict, p0: float) -> float:
        """Уровень стопа движка (та же формула, что `GridRangeBaseline.custom_stoploss`) — только для диагностики `liq_log`.
        sl_mode off (m5) — текущий стоп freqtrade (начальный −0.99 маржи)."""
        sl_mode = str(self.g["sl_mode"])
        if sl_mode == "off":
            return float(trade.stop_loss) if trade.stop_loss else float("nan")
        if sl_mode == "va":                                       # m5 S-stop: сглаженная граница сигнального бара ∓ sl·ATR
            df, _ = self.dp.get_analyzed_dataframe(trade.pair, self.timeframe)
            vb = df["g_vah_s" if trade.is_short else "g_val_s"].iloc[int(ctx["i_sig"])]
            if pd.isna(vb):
                return float("nan")
            return float(vb) + (1.0 if trade.is_short else -1.0) * float(self.g["sl"]) * ctx["a"]
        if sl_mode == "edge":
            off = float(self.g["sl_off"]) * ctx["a"]
            return ctx["hi"] + off if trade.is_short else ctx["lo"] - off
        if sl_mode == "pct":
            stop = self._target_price(p0, -float(self.g["sl"]) / 100.0 * p0, trade)
        else:
            stop = self._target_price(p0, -float(self.g["sl"]) * ctx["a"], trade)
        cap = float(self.g.get("sl_cap") or 0.0)
        if cap > 0:
            lim = self._target_price(p0, -cap / 100.0 * p0, trade)
            stop = min(stop, lim) if trade.is_short else max(stop, lim)
        return float(stop)

    def custom_stoploss(self, pair: str, trade, current_time, current_rate: float, current_profit: float, after_fill: bool, **kwargs) -> Optional[float]:
        """База без изменений. Диагностика плеча (m3 §10.3, флаг `grid.liq_log`, по умолчанию выкл): при первом вызове с открытыми ВСЕМИ ногами решётки
        (докупок ≥ уровней сделки, уровней ≥ 1) — строка лога `LIQ|пара|вход|L/S|цена ликвидации|стоп движка|средняя|ног|уровней|время`
        (цена ликвидации freqtrade к этому моменту пересчитана после исполнения). На решения не влияет."""
        # m5 §13.1 (блок N): sl_mode off — стопа движка нет, остаётся начальный стоп freqtrade (stoploss −0.99) → выход ликвидацией / по средней / барьером;
        # m5 §13.2 (S-stop): sl_mode va — уровень у сглаженной границы сигнального бара, отношение — как в базе (после исполнения — от «жёсткой» из двух цен)
        sl_mode = str(self.g["sl_mode"])
        if sl_mode == "off":
            r = None
        elif sl_mode == "va":
            r = None
            ctx = self._ctx(pair, trade)
            legs = self._legs(trade)
            if ctx is not None and legs:
                stop = self._stop_abs(trade, ctx, float(legs[0].safe_price))
                if stop == stop:
                    ref = current_rate
                    if after_fill and self.dp is not None:
                        from freqtrade.enums import RunMode
                        if self.dp.runmode in (RunMode.BACKTEST, RunMode.HYPEROPT):
                            avg = float(trade.open_rate)
                            ref = min(current_rate, avg) if trade.is_short else max(current_rate, avg)
                    from freqtrade.strategy import stoploss_from_absolute
                    r = stoploss_from_absolute(stop, ref, is_short=trade.is_short, leverage=trade.leverage)
        else:
            r = super().custom_stoploss(pair, trade, current_time, current_rate, current_profit, after_fill, **kwargs)
        if self.g.get("liq_log") and trade.liquidation_price:
            key = (pair, str(trade.open_date_utc), int(trade.nr_of_successful_entries))
            seen = self.__dict__.setdefault("_liq_seen", set())
            if key not in seen:
                ctx = self._ctx(pair, trade)
                legs = self._legs(trade)
                if ctx is not None and legs:
                    p0 = float(legs[0].safe_price)
                    levels = self._levels(pair, trade, ctx, p0)
                    if levels and len(legs) - 1 >= len(levels):
                        seen.add(key)
                        logger.info("LIQ|%s|%s|%s|%.10g|%.10g|%.10g|%d|%d|%s", pair, trade.open_date_utc.isoformat(), "S" if trade.is_short else "L",
                                    float(trade.liquidation_price), self._stop_abs(trade, ctx, p0), float(trade.open_rate), len(legs), len(levels),
                                    pd.Timestamp(current_time).isoformat())
            # m4 §12.1: запись на КАЖДОЕ исполнение ордера (вызов после исполнения — цена ликвидации уже пересчитана freqtrade)
            n_ord = int(trade.nr_of_successful_entries) + int(trade.nr_of_successful_exits)
            keyx = (pair, str(trade.open_date_utc), n_ord)
            seenx = self.__dict__.setdefault("_liqx_seen", set())
            if keyx not in seenx:
                ctx = self._ctx(pair, trade)
                legs = self._legs(trade)
                if ctx is not None and legs:
                    seenx.add(keyx)
                    avg, liq = float(trade.open_rate), float(trade.liquidation_price)
                    stop = self._stop_abs(trade, ctx, float(legs[0].safe_price))
                    d_stop = (stop - avg) / avg if trade.is_short else (avg - stop) / avg
                    logger.info("LIQX|%s|%s|%s|%d|%d|%.6g|%.10g|%.10g|%.10g|%.6f|%.6f|%s", pair, trade.open_date_utc.isoformat(), "S" if trade.is_short else "L",
                                len(legs), n_ord, float(trade.leverage or 1.0), avg, liq, stop, abs(avg - liq) / avg, d_stop, pd.Timestamp(current_time).isoformat())
        return r

    # ------------------------------------------------------------------------------------------
    # m4 (бриф §12.2): плечо от волатильности сделки. fixed — база (`grid.leverage`); atr — наибольшее целое L в [lev_min, lev_cap], при котором дистанция до
    # ликвидации D(L) (функция freqtrade с буфером движка) ≥ дистанции стопа первого входа (sl × ATR14 сигнального бара ÷ p0 — та же величина, что берёт стоп)
    # + lev_reserve % цены; нет такого — lev_min; file — L из CSV (пара, сигнальный бар), нет строки — детерминированный выбор из плеч файла.
    # Итог — min(L, max_leverage); докупки идут с плечом сделки.
    # ------------------------------------------------------------------------------------------
    def _sig_row(self, pair: str, current_time) -> Optional[pd.Series]:
        """Сигнальный бар первого входа — последний бар ТФ строго до времени входа (как `_ctx` базы)."""
        if self.dp is None:
            return None
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty:
            return None
        i = int(df["date"].searchsorted(pd.Timestamp(current_time), side="left"))
        return df.iloc[i - 1] if i > 0 else None

    def _stop_frac(self, a: float, p0: float) -> Optional[float]:
        """Расстояние стопа первого входа в долях цены (формула `custom_stoploss` базы, с потолком sl_cap); edge — не поддерживается (None)."""
        sl_mode = str(self.g["sl_mode"])
        if sl_mode == "atr":
            s = float(self.g["sl"]) * a / p0
        elif sl_mode == "pct":
            s = float(self.g["sl"]) / 100.0
        else:
            return None
        cap = float(self.g.get("sl_cap") or 0.0)
        return min(s, cap / 100.0) if cap > 0 else s

    def _price_prec(self, pair: str, current_time) -> Tuple[Optional[float], Optional[int]]:
        """Шаг цены сделки. Бэктест freqtrade берёт его НЕ с биржи, а из истории свечей основного ТФ (`Backtesting.get_pair_precision`:
        `get_tick_size_over_time` по месяцам, режим TICK_SIZE) — здесь то же по `dp.historic_ohlcv` (те же данные и окно, что у бэктеста); в dry / live — шаг биржи."""
        ex = self.dp._exchange
        from freqtrade.enums import RunMode
        if self.dp.runmode in (RunMode.BACKTEST, RunMode.HYPEROPT):
            cache = self.__dict__.setdefault("_tick_cache", {})
            if pair not in cache:
                try:
                    from freqtrade.data.btanalysis import get_tick_size_over_time
                    cache[pair] = get_tick_size_over_time(self.dp.historic_ohlcv(pair, self.timeframe))
                except Exception:  # noqa: BLE001 — запасной путь: шаг биржи
                    cache[pair] = None
            ser = cache[pair]
            if ser is not None and len(ser):
                v = ser.asof(pd.Timestamp(current_time))
                if v == v:
                    from ccxt import TICK_SIZE
                    return float(v), TICK_SIZE
        return ex.get_precision_price(pair), ex.precision_mode_price

    def _liq_dist(self, pair: str, p0: float, is_short: bool, lev: float, current_time=None) -> Tuple[float, int]:
        """D(L) — расстояние от цены входа до цены ликвидации в долях цены: функция freqtrade (`get_liquidation_price`, буфер `liquidation_buffer`, те же аргументы,
        что у `update_liquidation_prices` для isolated); запасная закрытая форма с mmr `grid.lev_mmr` (1 %). Второе значение — 1, если взята запасная форма."""
        stake = self.config.get("stake_amount")
        stake = float(stake) if isinstance(stake, (int, float)) else 100.0
        ex = getattr(self.dp, "_exchange", None) if self.dp is not None else None
        if ex is not None:
            try:
                liq = ex.get_liquidation_price(pair=pair, open_rate=p0, is_short=is_short, amount=stake * lev / p0, stake_amount=stake, leverage=lev,
                                               wallet_balance=stake)
                if liq is not None:
                    # сделка хранит цену ликвидации, округлённую до шага цены сделки (`Trade.set_liquidation_price` → price_to_precision, ROUND) —
                    # то же округление здесь (m4 it24: без него DOT 13.04.2024 7× — расстояние после исполнения на 0.0006 % цены меньше правила)
                    from freqtrade.exchange.exchange_utils import price_to_precision
                    prec, mode = self._price_prec(pair, current_time)
                    liq = price_to_precision(float(liq), prec, mode)
                    return abs(p0 - float(liq)) / p0, 0
            except Exception:  # noqa: BLE001 — запасная форма
                pass
        mmr = float(self.g.get("lev_mmr") or 0.01)
        buf = float(self.config.get("liquidation_buffer", 0.05))
        d = (1.0 + 1.0 / lev) / (1.0 + mmr) - 1.0 if is_short else 1.0 - (1.0 - 1.0 / lev) / (1.0 - mmr)
        return (1.0 - buf) * d, 1

    def _lev_file(self) -> Dict:
        """CSV `grid.lev_file`: pair, sig (ISO сигнального бара), lev → словарь {(pair, sig): lev} и список плеч файла (для недостающих строк)."""
        hit = self.__dict__.get("_lev_tab")
        if hit is None:
            path = str(self.g.get("lev_file") or "")
            t = pd.read_csv(path)
            hit = {"map": {(p, s): float(v) for p, s, v in zip(t["pair"], t["sig"], t["lev"])}, "pool": sorted(float(v) for v in t["lev"])}
            self.__dict__["_lev_tab"] = hit
        return hit

    def leverage(self, pair: str, current_time, current_rate: float, proposed_leverage: float, max_leverage: float, entry_tag: Optional[str], side: str,
                 **kwargs) -> float:
        mode = str(self.g.get("lev_mode") or "fixed")
        if mode == "fixed":
            return super().leverage(pair, current_time, current_rate, proposed_leverage, max_leverage, entry_tag, side, **kwargs)
        lo, cap = int(self.g.get("lev_min") or 3), int(self.g.get("lev_cap") or 10)
        is_short = side == "short"
        row = self._sig_row(pair, current_time)
        sig = pd.Timestamp(row["date"]).isoformat() if row is not None else ""
        a = float(row["atr14"]) if row is not None and pd.notna(row.get("atr14")) else float("nan")
        p0 = float(current_rate)
        s = self._stop_frac(a, p0) if a == a and a > 0 else None
        flag, d_l, fb = "ok", float("nan"), 0
        if mode == "atr":
            lev = None
            if s is not None:
                res = float(self.g.get("lev_reserve", 1.0)) / 100.0
                for cand in range(cap, lo - 1, -1):                    # D(L) убывает с L → первое подходящее сверху = наибольшее
                    d_l, fb = self._liq_dist(pair, p0, is_short, float(cand), current_time)
                    if d_l >= s + res:
                        lev = cand
                        break
            if lev is None:
                lev, flag = lo, ("floor" if s is not None else "nosig")
        elif mode == "file":
            tab = self._lev_file()
            lev = tab["map"].get((pair, sig))
            if lev is None:                                            # строки нет (цепочка разошлась) — детерминированный выбор из плеч файла
                pool = tab["pool"]
                lev, flag = pool[zlib.crc32(f"{pair}|{sig}".encode()) % len(pool)], "miss"
        else:
            raise ValueError(f"grid.lev_mode {mode}")
        out = float(min(float(lev), max_leverage))
        logger.info("LEV|%s|%s|%s|%s|%.10g|%.10g|%.6f|%.6g|%.6f|%s|%d|%.6g", pair, pd.Timestamp(current_time).isoformat(), sig, "S" if is_short else "L", a, p0,
                    s if s is not None else float("nan"), out, d_l, flag, fb, max_leverage)
        return out

    # ------------------------------------------------------------------------------------------
    # П3 — портфельная пауза (m3 §10.2; решение пользователя 14.10: подтверждение во freqtrade одним ботом на 36 пар).
    # Событие — стоп пары; момент t = конец 1h-бара стопа. Если в (t − pause_win, t] стопы у ≥ pause_pairs разных пар — пауза [t, t + pause_h):
    # запрещены первые входы, при pause_adds = 1 — и докупки открытых сделок (тейк верхней ноги разрешён). pause_h = 0 — выкл (движок = прежний).
    # ------------------------------------------------------------------------------------------
    def _pause_on(self, current_time) -> bool:
        ph = float(self.g.get("pause_h") or 0)
        ev: List = self.__dict__.get("_stop_ev", [])
        if ph <= 0 or not ev:
            return False
        t = pd.Timestamp(current_time)
        if t.tzinfo is None:
            t = t.tz_localize("UTC")
        p_len, win = pd.Timedelta(hours=ph), pd.Timedelta(hours=float(self.g.get("pause_win") or 24))
        need = int(self.g.get("pause_pairs") or 2)
        k = bisect.bisect_right(ev, (t, "￿")) - 1               # последнее событие с момента ≤ t
        while k >= 0 and ev[k][0] > t - p_len:
            te = ev[k][0]
            pairs = set()
            m = k
            while m >= 0 and ev[m][0] > te - win:
                pairs.add(ev[m][1])
                m -= 1
            if len(pairs) >= need:
                return True
            k -= 1
        return False

    def confirm_trade_exit(self, pair: str, trade, order_type: str, amount: float, rate: float, time_in_force: str,
                           exit_reason: str, current_time, **kwargs) -> bool:
        ok = super().confirm_trade_exit(pair, trade, order_type, amount, rate, time_in_force, exit_reason, current_time, **kwargs)
        if ok and float(self.g.get("pause_h") or 0) > 0 and exit_reason in ("stop_loss", "trailing_stop_loss"):
            te = pd.Timestamp(current_time)
            te = (te.tz_localize("UTC") if te.tzinfo is None else te).floor("1h") + pd.Timedelta(hours=1)
            bisect.insort(self.__dict__.setdefault("_stop_ev", []), (te, pair))
        if ok and int(self.g.get("reentry") or 0) > 0 and exit_reason != "partial_exit":
            # m5 перезаход: окно открывает выход по стопу / vax (глубина — у сделки-перезахода из записи при входе), прочие выходы окно закрывают
            st = self.__dict__.setdefault("_re_state", {})
            depth = self.__dict__.setdefault("_re_depth", {}).get(pair, 0)
            if exit_reason in ("stop_loss", "trailing_stop_loss", "vax"):
                st[pair] = {"t": pd.Timestamp(current_time), "short": bool(trade.is_short), "depth": depth}
            else:
                st.pop(pair, None)
        return ok

    def confirm_trade_entry(self, pair: str, order_type: str, amount: float, rate: float, time_in_force: str,
                            current_time, entry_tag: Optional[str], side: str, **kwargs) -> bool:
        if not super().confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side, **kwargs):
            return False
        if float(self.g.get("pause_h") or 0) > 0 and not Trade.get_trades_proxy(pair=pair, is_open=True) and self._pause_on(current_time):
            return False                                           # первый вход в паузе
        if int(self.g.get("reentry") or 0) > 0 and not Trade.get_trades_proxy(pair=pair, is_open=True):
            st = self.__dict__.setdefault("_re_state", {})
            dep = self.__dict__.setdefault("_re_depth", {})
            if entry_tag == "re":                                  # m5 перезаход: только в окне W ч после выхода по стопу / vax, та же сторона, лимит подряд
                s = st.get(pair)
                if (s is None or s["short"] != (side == "short") or s["depth"] >= int(self.g.get("reentry_max") or 1)
                        or pd.Timestamp(current_time) - s["t"] > pd.Timedelta(hours=int(self.g["reentry"]))):
                    return False
                st.pop(pair, None)
                dep[pair] = s["depth"] + 1
            else:                                                  # сигнал носителя — окно перезахода закрывается
                st.pop(pair, None)
                dep[pair] = 0
        return True

    def adjust_trade_position(self, trade, current_time, current_rate: float, current_profit: float, min_stake: Optional[float], max_stake: float,
                              current_entry_rate: float, current_exit_rate: float, current_entry_profit: float, current_exit_profit: float, **kwargs):
        r = super().adjust_trade_position(trade, current_time, current_rate, current_profit, min_stake, max_stake, current_entry_rate,
                                          current_exit_rate, current_entry_profit, current_exit_profit, **kwargs)
        if r is not None and int(self.g.get("pause_adds") or 0) and float(self.g.get("pause_h") or 0) > 0:
            amt = r[0] if isinstance(r, tuple) else r
            if amt is not None and amt > 0 and self._pause_on(current_time):
                return None                                        # докупка в паузе запрещена (тейк — нет)
        return r

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """База; во вьюере FreqUI (WEBSERVER) кадр сокращается до свечей, сигналов и колонок графика: `/pair_history` отдаёт все колонки
        (173 колонки × 25 тыс. свечей ≈ 49 МБ JSON на пару → график строится десятки секунд). На бэктест и торговлю не влияет."""
        dataframe = super().populate_exit_trend(dataframe, metadata)
        if not self._is_webserver():
            return dataframe
        keep = {"date", "open", "high", "low", "close", "volume", "enter_long", "enter_short", "exit_long", "exit_short", "enter_tag", "exit_tag",
                "do_predict"}
        pc = self.plot_config or {}
        keep |= set((pc.get("main_plot") or {}).keys())
        for sub in (pc.get("subplots") or {}).values():
            keep |= set(sub.keys())
        return dataframe[[c for c in dataframe.columns if c in keep]]

    def _fix_tf_webserver(self, dataframe: DataFrame) -> None:
        """Вьюер FreqUI: ТФ стратегии берётся из конфига вьюера (1h), а данные графика — 2h → ТФ индикаторов по шагу дат кадра."""
        if self.dp is None or len(dataframe) < 3:
            return
        from freqtrade.enums import RunMode
        if self.dp.runmode != RunMode.WEBSERVER:
            return
        step = pd.Series(pd.to_datetime(dataframe["date"])).diff().median()
        sec = int(step.total_seconds()) if pd.notna(step) else 0
        tf = f"{sec // 3600}h" if sec > 0 and sec % 3600 == 0 else ""
        if tf in mc.TF_HOURS and tf != self.timeframe:
            logger.info("GRID-PF вьюер: ТФ индикаторов %s → %s (по данным)", self.timeframe, tf)
            self.timeframe = tf

    # ------------------------------------------------------------------------------------------
    # Индикаторы + предсказания из файла
    # ------------------------------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        self._fix_tf_webserver(dataframe)
        dataframe = super().populate_indicators(dataframe, metadata)
        if dataframe.empty:
            return dataframe
        for c in PLOT_BOOL:
            if c in dataframe.columns:
                dataframe[c] = dataframe[c].astype(float)
        if self._va_needed():                                   # m5: сглаженные границы области для правил после входа
            dataframe["g_val_s"], dataframe["g_vah_s"] = self._smooth_va(dataframe)
        if self.ml_spec == "none":
            return dataframe
        path = os.path.join(self.pred_dir, f"{metadata['pair'].split('/')[0]}.feather")
        if not os.path.exists(path):
            dataframe["do_predict"] = 0.0
            logger.warning(f"GRID-PF {metadata['pair']}: нет файла предсказаний {path} — do_predict 0")
            return dataframe
        pdf = pd.read_feather(path)
        cols = ["date", "do_predict"] + [c for c in pdf.columns if c.startswith("&-") or c.startswith("ref_")]
        pdf = pdf[cols].copy()
        pdf["date"] = pd.to_datetime(pdf["date"], utc=True).astype(dataframe["date"].dtype)
        pdf = pdf.drop_duplicates("date")
        out = dataframe.merge(pdf, on="date", how="left")
        out["do_predict"] = out["do_predict"].fillna(0.0)
        out.index = dataframe.index
        logger.info(f"GRID-PF {metadata['pair']}: предсказаний do_predict=1 — {int((out['do_predict'] == 1).sum())} из {len(out)}")
        return out

    def _pf_threshold(self, dates: pd.Series, head: str, q: float) -> np.ndarray:
        """Порог по портфелю на барах кадра (в моменты событий файла; прочие бары — NaN), метки в нс."""
        if "ev" not in self._pf_cache:
            if not self.pf_events or not os.path.exists(self.pf_events):
                raise RuntimeError(f"GRID-PF: нет файла событий порога по портфелю {self.pf_events}")
            ev = pd.read_feather(self.pf_events)
            # метки событий стенда — `DatetimeIndex.asi8` в разрешении индекса стенда (pandas выводит s / ms / us / ns по данным) → приводим к нс
            # по порядку величины (2020-е: нс ≈ 1.6e18); сдвиг масштаба одинаков для всех событий — порядок и «строго раньше» сохраняются
            t = ev["t"].to_numpy(dtype=np.int64)
            med = float(np.median(t)) if len(t) else 1e18
            mult = 1 if med > 1e17 else (1_000 if med > 1e14 else (1_000_000 if med > 1e11 else 1_000_000_000))
            ev["t"] = t * mult
            self._pf_cache["ev"] = ev
            logger.info(f"GRID-PF: события порога {os.path.basename(self.pf_events)} — {len(ev)}, метки × {mult} → нс")
        k = (head, float(q))
        if k not in self._pf_cache:
            ev = self._pf_cache["ev"]
            if head not in ev.columns:
                raise KeyError(f"GRID-PF: нет головы {head} в {self.pf_events}")
            self._pf_cache[k] = grid_gate.portfolio_threshold(ev["t"].to_numpy(), ev[head].to_numpy(dtype=float), q, self.ml_opt["pf"],
                                                              self.ml_opt["min_events"])
        ut, thr = self._pf_cache[k]
        bt = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).as_unit("ns").asi8
        out = np.full(len(bt), np.nan)
        if len(ut):
            pos = np.clip(np.searchsorted(ut, bt), 0, len(ut) - 1)
            hit = ut[pos] == bt
            out[hit] = thr[pos[hit]]
        return out

    # ------------------------------------------------------------------------------------------
    # m5 (бриф §13.2–§13.3): сглаженные границы области стоимости для правил ПОСЛЕ входа (та же формула, что `grid_stand.smooth_va`): S-stop (sl_mode va),
    # S-exit (va_exit ≥ 0, причина vax), перезаход (reentry W > 0: кандидаты — бары с закрытием внутри сглаженной области, метка re; вход разрешается только
    # в окне W ч после выхода пары по стопу / vax, той же стороны, не больше reentry_max подряд; ML-гейт не применяется). Всё по умолчанию выкл.
    # ------------------------------------------------------------------------------------------
    def _va_needed(self) -> bool:
        return str(self.g.get("sl_mode")) == "va" or float(self.g.get("va_exit", -1.0)) >= 0 or int(self.g.get("reentry") or 0) > 0

    def _smooth_va(self, dataframe: DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        vpn = int(self.g.get("va_vp_n") or 0)
        src = dataframe if vpn <= 0 or vpn == int(self.g["vp_n"]) else gc.build_indicators(dataframe, self.timeframe, {**self.g, "vp_n": vpn})
        mode = str(self.g.get("va_smooth") or "off")
        atr = np.asarray(src["atr14"], dtype=float)
        out = []
        for col in ("g_val", "g_vah"):
            raw = pd.Series(np.asarray(src[col], dtype=float))
            if mode == "off":
                v = raw.values
            elif mode.startswith("ema"):
                v = raw.ewm(span=int(mode[3:]), adjust=False).mean().values
            elif mode.startswith("med"):
                v = raw.rolling(int(mode[3:]), min_periods=1).median().values
            elif mode.startswith("hyst"):
                x = float(mode[4:])
                r = raw.values
                v = np.full(len(r), np.nan)
                cur = np.nan
                for t in range(len(r)):
                    if np.isfinite(r[t]) and (not np.isfinite(cur) or (np.isfinite(atr[t]) and abs(r[t] - cur) >= x * atr[t])):
                        cur = r[t]
                    v[t] = cur
            else:
                raise ValueError(f"grid.va_smooth {mode}")
            out.append(np.asarray(v, dtype=float))
        return out[0], out[1]

    def custom_exit(self, pair: str, trade, current_time, current_rate: float, current_profit: float, **kwargs):
        """База; S-exit (m5): закрытие последнего закрытого бара ТФ за сглаженной границей на ≥ va_exit·ATR14 → выход vax (после «средней», до барьера — как стенд)."""
        r = super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        x = float(self.g.get("va_exit", -1.0))
        if x < 0 or r == "mean":
            return r
        since = self._since_entry(pair, trade, current_time)
        if since is None or since.empty:
            return r
        last = since.iloc[-1]
        b = last.get("g_vah_s" if trade.is_short else "g_val_s")
        c, a = last["close"], last["atr14"]
        side = -1.0 if trade.is_short else 1.0
        if pd.notna(b) and pd.notna(c) and pd.notna(a) and side * (float(c) - (float(b) - side * x * float(a))) <= 0:
            return "vax"
        return r

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe = self._entry_signals(dataframe, metadata)
        if int(self.g.get("reentry") or 0) <= 0 or dataframe.empty:
            return dataframe
        sides = str(self.g.get("sides") or "both")
        if sides not in ("long", "short"):
            raise ValueError("grid.reentry во freqtrade — только для узлов одной стороны (лонг и шорт на одном баре freqtrade не принимает)")
        cl = dataframe["close"].to_numpy(dtype=float)
        bnd = dataframe["g_val_s" if sides == "long" else "g_vah_s"].to_numpy(dtype=float)
        cand = np.isfinite(bnd) & np.isfinite(cl) & ((cl >= bnd) if sides == "long" else (cl <= bnd))
        cand &= (dataframe["enter_long"].to_numpy() != 1) & (dataframe["enter_short"].to_numpy() != 1)
        if self.g.get("trade_from"):
            cand &= (dataframe["date"] >= pd.Timestamp(self.g["trade_from"], tz="UTC")).to_numpy()
        if "enter_tag" not in dataframe.columns:
            dataframe["enter_tag"] = None
        dataframe.loc[cand, "enter_long" if sides == "long" else "enter_short"] = 1
        dataframe.loc[cand, "enter_tag"] = "re"
        logger.info(f"GRID-RE {metadata.get('pair')}: кандидатов перезахода {int(cand.sum())}")
        return dataframe

    def _entry_signals(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        """Сигналы узла (правила + ML-гейт) — прежний `populate_entry_trend` m2–m4."""
        if self.ml_spec == "none":
            return super().populate_entry_trend(dataframe, metadata)
        if dataframe.empty or "do_predict" not in dataframe.columns:
            dataframe["enter_long"] = 0
            dataframe["enter_short"] = 0
            return dataframe
        trade_from = self.g.get("trade_from")
        self.g["trade_from"] = None                       # события порога — сигналы узла на всей истории кадра
        try:
            dataframe = super().populate_entry_trend(dataframe, metadata)
        finally:
            self.g["trade_from"] = trade_from
        ev_l = dataframe["enter_long"].to_numpy() == 1
        ev_s = dataframe["enter_short"].to_numpy() == 1
        preds: Dict[str, np.ndarray] = {}
        for c in dataframe.columns:
            if c.startswith("&-"):
                preds[c[2:]] = dataframe[c].to_numpy(dtype=float)
            elif c.startswith("ref_"):
                v = dataframe[c].to_numpy(dtype=float)
                preds[c] = v
                preds["n" + c] = -v
        dp = dataframe["do_predict"].to_numpy(dtype=float)
        thr_ext: Optional[Dict] = None
        heads = grid_gate.quantile_heads(self.ml_spec)
        if self.ml_opt["pf"] > 0 and heads:
            thr_ext = {(h, q): self._pf_threshold(dataframe["date"], h, q) for h, q in heads}
        if thr_ext:
            is_ev = (ev_l | ev_s) & (dp == 1.0)
            hit = int((is_ev & np.isfinite(next(iter(thr_ext.values())))).sum())
            logger.info(f"GRID-PF {metadata.get('pair')}: событий узла на популяции {int(is_ev.sum())}, с порогом из файла {hit}")
        ok = grid_gate.gate_mask(self.ml_spec, preds, ev_l, ev_s, dp, window=self.ml_opt["window"], min_events=self.ml_opt["min_events"],
                                 thr_ext=thr_ext)
        if trade_from:
            ok &= (dataframe["date"] >= pd.Timestamp(trade_from, tz="UTC")).to_numpy()
        dataframe.loc[~(ev_l & ok), "enter_long"] = 0
        dataframe.loc[~(ev_s & ok), "enter_short"] = 0
        drop = ~((dataframe["enter_long"] == 1) | (dataframe["enter_short"] == 1))
        if "enter_tag" in dataframe.columns:
            dataframe.loc[drop, "enter_tag"] = None
        logger.info(f"GRID-PF {metadata.get('pair')}: гейт {self.ml_spec} (pf {self.ml_opt['pf']}) — сигналов правил {int(ev_l.sum() + ev_s.sum())}, "
                    f"после гейта и окна {int((~drop).sum())}")
        return dataframe
