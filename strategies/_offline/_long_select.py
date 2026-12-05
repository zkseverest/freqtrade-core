'''ОТБОР ПРИЗНАКОВ ПОД LONG-ONLY МЕТУ (ETH, ветка side_mode=long_only).

Метод ETH (этап 9/14b), воспроизводим дословно:
  1. Метка = триплбарьер (те же барьеры, что у лидера a@0.7: sl 1.5 / tp 3.75 x ATR14,
     окно meta_horizon=24) — считается ТОЛЬКО на long-барах Ишимоку-гейта.
  2. IC = Spearman(признак(t), метка(t)) на паттерн-барах, ОТДЕЛЬНО по 2024 и 2025.
     2026 в отборе НЕ участвует (только OOS-контроль).
  3. Критерий отбора: знак IC СТАБИЛЕН между 2024 и 2025 И |IC| >= порога в обоих годах.
     Признак, значимый только в один год = curve-fit, отбрасывается.
  4. shuffle-пол: та же схема с перемешанной меткой -> оценка уровня шума.
'''
import os, sys, json
import numpy as np
import pandas as pd
import talib.abstract as ta
from scipy.stats import spearmanr

sys.path.insert(0, '/freqtrade/user_data/strategies')
import fl_divergence, fl_ichimoku, fl_ichimoku_ext, fl_impulse, fl_interactions, fl_levels
import fl_macd_extended, fl_microstructure, fl_momentum, fl_multi_timeframe
import fl_prediction_proxy, fl_regime, fl_returns, fl_sequence_patterns, fl_smart_money
import fl_speed, fl_strategy_metrics, fl_swing_position, fl_time_features, fl_trend
import fl_volatility, fl_volume

MODS = [fl_divergence, fl_ichimoku, fl_ichimoku_ext, fl_impulse, fl_interactions, fl_levels,
        fl_macd_extended, fl_microstructure, fl_momentum, fl_multi_timeframe, fl_prediction_proxy,
        fl_regime, fl_returns, fl_sequence_patterns, fl_smart_money, fl_speed, fl_strategy_metrics,
        fl_swing_position, fl_time_features, fl_trend, fl_volatility, fl_volume]
REG = {m.GROUP: m.build for m in MODS}

DATA = '/freqtrade/user_data/data/binance/futures/ETH_USDT_USDT-1h-futures.feather'
SL, TP, H = 1.5, 3.75, 24
YEARS = {'2024': ('2024-01-01','2025-01-01'), '2025': ('2025-01-01','2026-01-01')}

o = pd.read_feather(DATA)
o['date'] = pd.to_datetime(o['date']).dt.tz_localize(None)
o = o.set_index('date').sort_index()
c, h, l = o['close'], o['high'], o['low']

# --- Ишимоку LONG-гейт (1:1 с движком) ---
tk = (h.rolling(9).max()+l.rolling(9).min())/2
kj = (h.rolling(26).max()+l.rolling(26).min())/2
sa = (tk+kj)/2
sb = (h.rolling(52).max()+l.rolling(52).min())/2
ct = pd.concat([sa.shift(26), sb.shift(26)], axis=1).max(axis=1)
gate_long = ((c>ct)&(tk>kj)&(c>c.shift(26))).fillna(False)
print('long-баров всего:', int(gate_long.sum()), 'из', len(o))

# --- Метка: триплбарьер ТОЛЬКО на long-барах ---
atr = ta.ATR(o, timeperiod=14).to_numpy(float)
close, high, low = c.to_numpy(float), h.to_numpy(float), l.to_numpy(float)
gl = gate_long.to_numpy(bool)
n = len(o); rr = TP/SL
lab = np.full(n, np.nan)
for t in range(n-H):
    if not gl[t]:
        continue
    a = atr[t]
    if not np.isfinite(a) or a <= 0:
        continue
    e = close[t]; risk = SL*a
    hi = high[t+1:t+H+1]; lo = low[t+1:t+H+1]
    tp_h = hi >= e + TP*a
    sl_h = lo <= e - risk
    ti = int(np.argmax(tp_h)) if tp_h.any() else H+1
    si = int(np.argmax(sl_h)) if sl_h.any() else H+1
    if ti < si:      lab[t] = rr
    elif si <= H:    lab[t] = -1.0
    else:            lab[t] = float(np.clip((close[t+H]-e)/risk, -1.0, rr))
o['_label'] = lab
print('размечено long-сетапов:', int(np.isfinite(lab).sum()))

# --- Признаки ---
src = o[['open','high','low','close','volume']].copy()
src.insert(0, 'date', o.index)
feats = {}
for g, build in REG.items():
    try:
        f = build(src.copy())
        for col in f.columns:
            feats[f'{g}__{col}'] = f[col].replace([np.inf,-np.inf], np.nan).values
    except Exception as ex:
        print('SKIP группа', g, ':', str(ex)[:70])
F = pd.DataFrame(feats, index=o.index)
print('признаков посчитано:', F.shape[1])

# --- IC по годам на long-барах ---
rows = []
rng = np.random.default_rng(42)
for name in F.columns:
    rec = {'feature': name}
    ok_all = True
    for y,(d0,d1) in YEARS.items():
        m = (o.index>=d0)&(o.index<d1)&np.isfinite(o['_label'].values)
        x = F[name].values[m]; yv = o['_label'].values[m]
        good = np.isfinite(x)
        if good.sum() < 40 or np.nanstd(x[good]) == 0:
            rec[f'ic_{y}'] = np.nan; ok_all = False; continue
        ic, _ = spearmanr(x[good], yv[good])
        rec[f'ic_{y}'] = ic
        rec[f'n_{y}'] = int(good.sum())
    rows.append(rec)
R = pd.DataFrame(rows).dropna(subset=['ic_2024','ic_2025'])

# shuffle-пол
floor_vals = []
lab_ok = np.isfinite(o['_label'].values)
for _ in range(200):
    m = (o.index>=YEARS['2024'][0])&(o.index<YEARS['2024'][1])&lab_ok
    yv = o['_label'].values[m].copy(); rng.shuffle(yv)
    x = F.iloc[:,rng.integers(0,F.shape[1])].values[m]
    good = np.isfinite(x)
    if good.sum() > 40 and np.nanstd(x[good])>0:
        ic,_ = spearmanr(x[good], yv[good]); floor_vals.append(abs(ic))
FLOOR = float(np.percentile(floor_vals, 95)) if floor_vals else 0.05
print(f'shuffle-пол |IC| (p95, 200 итераций): {FLOOR:.4f}')

R['sign_stable'] = np.sign(R['ic_2024']) == np.sign(R['ic_2025'])
R['min_abs'] = R[['ic_2024','ic_2025']].abs().min(axis=1)
R['mean_ic'] = R[['ic_2024','ic_2025']].mean(axis=1)
sel = R[R['sign_stable'] & (R['min_abs'] >= FLOOR)].copy()
sel = sel.sort_values('min_abs', ascending=False)

print()
print('='*100)
print(f'КАНДИДАТЫ: знак стабилен 2024<->2025 И |IC| >= пола в ОБА года -> {len(sel)} из {len(R)}')
print('='*100)
print(f"{'#':>3s} {'признак':52s} {'IC2024':>8s} {'IC2025':>8s} {'min|IC|':>8s}")
for i,(_,r) in enumerate(sel.head(45).iterrows(), 1):
    print(f"{i:3d} {r['feature'][:52]:52s} {r['ic_2024']:8.4f} {r['ic_2025']:8.4f} {r['min_abs']:8.4f}")
sel.to_csv('/freqtrade/user_data/models/_long_select_candidates.csv', index=False)
R.to_csv('/freqtrade/user_data/models/_long_select_all.csv', index=False)
print()
print('сохранено: models/_long_select_candidates.csv (и _all.csv)')
