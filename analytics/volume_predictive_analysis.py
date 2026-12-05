"""
Volume Predictive Analysis — проверка гипотезы:
"Объём спота / ratio perp/spot предсказывает движение цены?"

Три теста:
1. Volume → Volatility  (подтверждает ли объём волатильность?)
2. Volume → Direction   (есть ли directional bias после спайка объёма?)
3. Ratio anomaly        (высокий ratio = манипуляция или реальное давление?)

Метрики: IC (Spearman), квантильный анализ, forward return профили
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

SPOT_BASE = '/home/dev/trade/user_data/data/binance'
PERP_BASE = '/home/dev/trade/user-data-ai/data/binance/futures'
OUT_DIR   = '/home/dev/trade/analytics'

SYMBOLS  = ['BTC', 'ETH', 'DOGE', 'BAND', 'BNB']
HORIZONS = [1, 2, 4, 8, 24]   # часов вперёд
PERIOD_START = '2025-01-01'
PERIOD_END   = '2026-01-01'

DARK_BG   = '#0e1117'
PANEL_BG  = '#161b22'
CLR_GREEN = '#3fb950'
CLR_RED   = '#f78166'
CLR_BLUE  = '#58a6ff'
CLR_PURP  = '#d2a8ff'
CLR_YELL  = '#ffa657'
CLR_GREY  = '#8b949e'


# ─── загрузка ────────────────────────────────────────────────────────────────
def load(sym: str) -> pd.DataFrame:
    spot = pd.read_feather(f'{SPOT_BASE}/{sym}_USDT-1h.feather')
    perp = pd.read_feather(f'{PERP_BASE}/{sym}_USDT_USDT-1h-futures.feather')

    spot['date'] = pd.to_datetime(spot['date'], utc=True)
    perp['date'] = pd.to_datetime(perp['date'], utc=True)

    df = pd.merge(
        spot[['date', 'open', 'high', 'low', 'close', 'volume']],
        perp[['date', 'volume']].rename(columns={'volume': 'vol_perp'}),
        on='date', how='inner'
    )
    df = df.rename(columns={'volume': 'vol_spot'})
    mask = (df['date'] >= PERIOD_START) & (df['date'] < PERIOD_END)
    return df[mask].set_index('date').sort_index().copy()


# ─── фичи ────────────────────────────────────────────────────────────────────
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # z-score объёма относительно скользящего среднего 48h (2 дня)
    roll48 = d['vol_spot'].rolling(48, min_periods=12)
    d['vol_spot_z'] = (d['vol_spot'] - roll48.mean()) / (roll48.std() + 1e-9)

    roll48p = d['vol_perp'].rolling(48, min_periods=12)
    d['vol_perp_z'] = (d['vol_perp'] - roll48p.mean()) / (roll48p.std() + 1e-9)

    # ratio perp/spot (нормализованный z-score)
    d['ratio'] = d['vol_perp'] / (d['vol_spot'] + 1e-9)
    roll_r = d['ratio'].rolling(48, min_periods=12)
    d['ratio_z'] = (d['ratio'] - roll_r.mean()) / (roll_r.std() + 1e-9)

    # log-объём (для scatter)
    d['log_vol_spot'] = np.log1p(d['vol_spot'])

    # квантили объёма (5 групп)
    d['vol_spot_q'] = pd.qcut(d['vol_spot_z'].clip(-5, 5), 5,
                              labels=['Q1\n(тихо)', 'Q2', 'Q3\n(норма)', 'Q4', 'Q5\n(спайк)'])

    d['ratio_q'] = pd.qcut(d['ratio_z'].clip(-5, 5), 5,
                           labels=['R1\n(спот>перп)', 'R2', 'R3\n(норма)', 'R4', 'R5\n(перп>>спот)'])

    # forward returns и волатильность
    log_ret = np.log(d['close'] / d['close'].shift(1))
    for h in HORIZONS:
        # суммарный лог-доход
        d[f'fwd_ret_{h}h'] = log_ret.shift(-h).rolling(h).sum().shift(-(h - 1))
        # знак движения (1 = рост, 0 = падение)
        d[f'fwd_dir_{h}h'] = (d[f'fwd_ret_{h}h'] > 0).astype(float)
        # реализованная волатильность (std log-returns)
        d[f'fwd_vol_{h}h'] = log_ret.shift(-1).rolling(h).std().shift(-(h - 1))

    # текущая свечная волатильность (HL range)
    d['hl_range_pct'] = (d['high'] - d['low']) / d['close'] * 100

    return d


# ─── IC анализ ───────────────────────────────────────────────────────────────
def compute_ic(df: pd.DataFrame, feature: str) -> dict:
    results = {}
    for h in HORIZONS:
        sub = df[[feature, f'fwd_ret_{h}h', f'fwd_vol_{h}h']].dropna()
        if len(sub) < 100:
            continue
        ic_ret = sub[feature].corr(sub[f'fwd_ret_{h}h'], method='spearman')
        ic_vol = sub[feature].corr(sub[f'fwd_vol_{h}h'], method='spearman')
        results[h] = {'ic_ret': ic_ret, 'ic_vol': ic_vol, 'n': len(sub)}
    return results


# ─── квантильный анализ ──────────────────────────────────────────────────────
def quantile_profile(df: pd.DataFrame, q_col: str, horizon: int) -> pd.DataFrame:
    ret_col = f'fwd_ret_{horizon}h'
    vol_col = f'fwd_vol_{horizon}h'
    sub = df[[q_col, ret_col, vol_col]].dropna()
    g = sub.groupby(q_col, observed=True)
    return pd.DataFrame({
        'mean_ret':    g[ret_col].mean() * 100,      # в %
        'mean_absret': g[ret_col].apply(lambda x: x.abs().mean()) * 100,
        'mean_vol':    g[vol_col].mean() * 100,
        'win_rate':    g[ret_col].apply(lambda x: (x > 0).mean()) * 100,
        'n':           g[ret_col].count(),
    })


# ─── стиль осей ──────────────────────────────────────────────────────────────
def ax_dark(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=CLR_GREY, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color('#2d333b')
    if title:
        ax.set_title(title, color='#e6edf3', fontsize=9, pad=4)
    if xlabel:
        ax.set_xlabel(xlabel, color=CLR_GREY, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=CLR_GREY, fontsize=8)


# ─── главный чарт по символу ─────────────────────────────────────────────────
def make_sym_chart(sym: str, df: pd.DataFrame):
    fig = plt.figure(figsize=(20, 16))
    fig.patch.set_facecolor(DARK_BG)
    gs = gridspec.GridSpec(4, 3, figure=fig,
                           hspace=0.50, wspace=0.35,
                           left=0.06, right=0.97, top=0.94, bottom=0.05)

    # ── строка 0: IC (vol_spot_z → ret и vol) ────────────────────────────────
    ax_ic_ret = fig.add_subplot(gs[0, 0])
    ax_ic_vol = fig.add_subplot(gs[0, 1])
    ax_ic_rat = fig.add_subplot(gs[0, 2])

    ic_spot = compute_ic(df, 'vol_spot_z')
    ic_ratio = compute_ic(df, 'ratio_z')

    hs = list(ic_spot.keys())
    ic_ret_vals  = [ic_spot[h]['ic_ret'] for h in hs]
    ic_vol_vals  = [ic_spot[h]['ic_vol'] for h in hs]
    ic_rat_vals  = [ic_ratio[h]['ic_ret'] for h in hs]
    ic_rvol_vals = [ic_ratio[h]['ic_vol'] for h in hs]

    def bar_ic(ax, vals, title, color):
        colors = [CLR_GREEN if v > 0 else CLR_RED for v in vals]
        bars = ax.bar([f'{h}h' for h in hs], vals, color=colors, alpha=0.85, width=0.6)
        ax.axhline(0, color=CLR_GREY, lw=0.8)
        ax.axhline(0.02, color=CLR_YELL, lw=0.7, ls='--', alpha=0.5)
        ax.axhline(-0.02, color=CLR_YELL, lw=0.7, ls='--', alpha=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2,
                    v + (0.003 if v >= 0 else -0.006),
                    f'{v:.3f}', ha='center', va='bottom' if v >= 0 else 'top',
                    color='#e6edf3', fontsize=7)
        ax_dark(ax, title, 'Горизонт', 'IC (Spearman)')

    bar_ic(ax_ic_ret, ic_ret_vals,
           f'IC: vol_spot_z → доходность (Spearman)', CLR_BLUE)
    bar_ic(ax_ic_vol, ic_vol_vals,
           f'IC: vol_spot_z → волатильность (Spearman)', CLR_PURP)
    bar_ic(ax_ic_rat, ic_rat_vals,
           f'IC: ratio_z (перп/спот) → доходность', CLR_YELL)

    # ── строка 1: квантильный профиль vol_spot (горизонт 4h) ─────────────────
    ax_q1 = fig.add_subplot(gs[1, 0])
    ax_q2 = fig.add_subplot(gs[1, 1])
    ax_q3 = fig.add_subplot(gs[1, 2])

    prof = quantile_profile(df, 'vol_spot_q', horizon=4)

    def bar_quant(ax, col, title, color, ylabel, fmt='{:.2f}%'):
        vals = prof[col].values
        clrs = [CLR_GREEN if v > vals.mean() else CLR_RED for v in vals]
        bars = ax.bar(prof.index.astype(str), vals, color=clrs, alpha=0.85, width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + abs(b.get_height())*0.02,
                    fmt.format(v), ha='center', va='bottom', color='#e6edf3', fontsize=7)
        ax_dark(ax, title, 'Квантиль объёма спота', ylabel)

    bar_quant(ax_q1, 'mean_absret',
              'Ср. |доходность| через 4h по квантилям объёма', CLR_BLUE, '|return|, %')
    bar_quant(ax_q2, 'mean_vol',
              'Реализ. волатильность через 4h по квантилям объёма', CLR_PURP, 'σ log-ret, %')
    bar_quant(ax_q3, 'win_rate',
              'WinRate (рост через 4h) по квантилям объёма', CLR_GREEN, 'WR, %', fmt='{:.1f}%')
    ax_q3.axhline(50, color=CLR_YELL, lw=0.8, ls='--')

    # ── строка 2: квантильный профиль ratio (горизонт 4h) ────────────────────
    ax_r1 = fig.add_subplot(gs[2, 0])
    ax_r2 = fig.add_subplot(gs[2, 1])
    ax_r3 = fig.add_subplot(gs[2, 2])

    prof_r = quantile_profile(df, 'ratio_q', horizon=4)

    def bar_quant_r(ax, col, title, ylabel, fmt='{:.2f}%'):
        vals = prof_r[col].values
        clrs = [CLR_BLUE if v > vals.mean() else CLR_RED for v in vals]
        bars = ax.bar(prof_r.index.astype(str), vals, color=clrs, alpha=0.85, width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + abs(b.get_height())*0.02,
                    fmt.format(v), ha='center', va='bottom', color='#e6edf3', fontsize=7)
        ax_dark(ax, title, 'Квантиль ratio перп/спот', ylabel)

    bar_quant_r(ax_r1, 'mean_absret',
                'Ср. |доходность| через 4h по квантилям ratio', '|return|, %')
    bar_quant_r(ax_r2, 'mean_vol',
                'Реализ. волатильность через 4h по квантилям ratio', 'σ log-ret, %')
    bar_quant_r(ax_r3, 'win_rate',
                'WinRate (рост через 4h) по квантилям ratio', 'WR, %', fmt='{:.1f}%')
    ax_r3.axhline(50, color=CLR_YELL, lw=0.8, ls='--')

    # ── строка 3: scatter vol_z vs fwd_ret_4h + combined vol×ratio ───────────
    ax_sc1 = fig.add_subplot(gs[3, 0])
    ax_sc2 = fig.add_subplot(gs[3, 1])
    ax_sc3 = fig.add_subplot(gs[3, 2])

    sub = df[['vol_spot_z', 'ratio_z', 'fwd_ret_4h', 'fwd_vol_4h', 'hl_range_pct']].dropna()

    # scatter vol_z vs ret_4h
    ax_sc1.scatter(sub['vol_spot_z'].clip(-4, 4),
                   sub['fwd_ret_4h'] * 100,
                   alpha=0.05, s=1, c=CLR_GREY)
    # бинная линия тренда
    bins = pd.cut(sub['vol_spot_z'].clip(-4, 4), 20)
    trend = sub.groupby(bins, observed=True)['fwd_ret_4h'].mean() * 100
    xs = [iv.mid for iv in trend.index]
    ax_sc1.plot(xs, trend.values, color=CLR_YELL, lw=2)
    ax_sc1.axhline(0, color=CLR_GREY, lw=0.8)
    ax_sc1.axvline(0, color=CLR_GREY, lw=0.8)
    ax_dark(ax_sc1, 'vol_spot_z vs доходность +4h', 'vol_spot z-score', 'fwd_ret_4h, %')

    # scatter ratio_z vs vol_4h (волатильность)
    ax_sc2.scatter(sub['ratio_z'].clip(-4, 4),
                   sub['fwd_vol_4h'] * 100,
                   alpha=0.05, s=1, c=CLR_GREY)
    bins2 = pd.cut(sub['ratio_z'].clip(-4, 4), 20)
    trend2 = sub.groupby(bins2, observed=True)['fwd_vol_4h'].mean() * 100
    xs2 = [iv.mid for iv in trend2.index]
    ax_sc2.plot(xs2, trend2.values, color=CLR_PURP, lw=2)
    ax_sc2.axvline(0, color=CLR_GREY, lw=0.8)
    ax_dark(ax_sc2, 'ratio_z (перп/спот) vs волатильность +4h', 'ratio z-score', 'σ, %')

    # vol_spot_z vs HL range текущей свечи (реальная связь объём→размах)
    ax_sc3.scatter(sub['vol_spot_z'].clip(-4, 4),
                   sub['hl_range_pct'].clip(0, sub['hl_range_pct'].quantile(0.99)),
                   alpha=0.05, s=1, c=CLR_GREY)
    bins3 = pd.cut(sub['vol_spot_z'].clip(-4, 4), 20)
    trend3 = sub.groupby(bins3, observed=True)['hl_range_pct'].mean()
    xs3 = [iv.mid for iv in trend3.index]
    ax_sc3.plot(xs3, trend3.values, color=CLR_GREEN, lw=2)
    ax_sc3.axvline(0, color=CLR_GREY, lw=0.8)
    ax_dark(ax_sc3, 'vol_spot_z vs HL-range текущей свечи', 'vol_spot z-score', 'HL range, %')

    fig.suptitle(
        f'{sym}/USDT — Volume Predictive Analysis | 1h, 2025 год',
        fontsize=13, color='#e6edf3', y=0.975
    )
    out = f'{OUT_DIR}/{sym.lower()}_volume_predictive_2025.png'
    fig.savefig(out, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


# ─── сводный IC chart по всем парам ──────────────────────────────────────────
def make_ic_summary(all_ic: dict):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor(DARK_BG)

    syms = list(all_ic.keys())
    colors = [CLR_BLUE, CLR_GREEN, CLR_YELL, CLR_PURP, CLR_RED]
    x = np.arange(len(HORIZONS))
    width = 0.15

    for ax_idx, (feat_key, ax_title) in enumerate([
        ('vol_spot_z', 'IC: vol_spot_z → forward return (Spearman)'),
        ('ratio_z',    'IC: ratio_z перп/спот → forward return (Spearman)'),
    ]):
        ax = axes[ax_idx]
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=CLR_GREY, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color('#2d333b')
        ax.set_title(ax_title, color='#e6edf3', fontsize=10)
        ax.set_ylabel('IC (Spearman)', color=CLR_GREY)
        ax.set_xlabel('Горизонт', color=CLR_GREY)
        ax.axhline(0, color=CLR_GREY, lw=0.8)
        ax.axhline(0.02, color=CLR_YELL, lw=0.7, ls='--', alpha=0.5, label='±0.02 порог')
        ax.axhline(-0.02, color=CLR_YELL, lw=0.7, ls='--', alpha=0.5)

        for i, (sym, clr) in enumerate(zip(syms, colors)):
            ic_data = all_ic[sym][feat_key]
            vals = [ic_data.get(h, {}).get('ic_ret', 0) for h in HORIZONS]
            offset = (i - len(syms)/2) * width + width/2
            bars = ax.bar(x + offset, vals, width, color=clr, alpha=0.8, label=sym)

        ax.set_xticks(x)
        ax.set_xticklabels([f'{h}h' for h in HORIZONS], color='#e6edf3')
        ax.legend(facecolor='#0d1117', labelcolor='white', fontsize=8, framealpha=0.7)

    fig.suptitle('Сводный IC: информативность объёма для предсказания движения | 5 пар | 2025',
                 fontsize=12, color='#e6edf3', y=1.01)
    fig.tight_layout()
    out = f'{OUT_DIR}/summary_volume_ic_2025.png'
    fig.savefig(out, dpi=140, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close(fig)
    return out


# ─── текстовый отчёт ─────────────────────────────────────────────────────────
def print_report(sym: str, df: pd.DataFrame):
    print(f'\n{"═"*60}')
    print(f'  {sym} — Volume Predictive Report')
    print(f'{"═"*60}')

    # IC таблица
    print(f'\n{"─"*50}')
    print(f'  IC (Spearman): vol_spot_z → forward return')
    print(f'  {"Horizon":>8}  {"IC_ret":>8}  {"IC_vol":>8}  {"p-val":>8}')
    print(f'{"─"*50}')
    for h in HORIZONS:
        sub = df[['vol_spot_z', f'fwd_ret_{h}h', f'fwd_vol_{h}h']].dropna()
        ic, pval = stats.spearmanr(sub['vol_spot_z'], sub[f'fwd_ret_{h}h'])
        ic_v, _  = stats.spearmanr(sub['vol_spot_z'], sub[f'fwd_vol_{h}h'])
        sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
        print(f'  {h:>5}h  {ic:>8.4f}  {ic_v:>8.4f}  {pval:>7.4f} {sig}')

    # IC ratio
    print(f'\n  IC (Spearman): ratio_z → forward return')
    print(f'  {"Horizon":>8}  {"IC_ret":>8}  {"p-val":>8}')
    print(f'{"─"*50}')
    for h in HORIZONS:
        sub = df[['ratio_z', f'fwd_ret_{h}h']].dropna()
        ic, pval = stats.spearmanr(sub['ratio_z'], sub[f'fwd_ret_{h}h'])
        sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
        print(f'  {h:>5}h  {ic:>8.4f}          {pval:>7.4f} {sig}')

    # квантили Q5 (спайк) vs Q1 (тихо)
    print(f'\n  Квантильный анализ: vol_spot (Q5 спайк vs Q1 тихо), горизонт 4h')
    print(f'  {"Метрика":>20}  {"Q1":>8}  {"Q5":>8}  {"Ratio Q5/Q1":>12}')
    print(f'{"─"*50}')
    prof = quantile_profile(df, 'vol_spot_q', horizon=4)
    for col, name in [('mean_absret', '|return|,%'), ('mean_vol', 'σ,%'), ('win_rate', 'WinRate,%')]:
        q1 = prof[col].iloc[0]
        q5 = prof[col].iloc[-1]
        ratio = q5 / (q1 + 1e-9)
        print(f'  {name:>20}  {q1:>8.3f}  {q5:>8.3f}  {ratio:>12.2f}×')


# ─── main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    all_ic = {}

    for sym in SYMBOLS:
        print(f'\nОбработка {sym}...')
        try:
            df_raw = load(sym)
            df = build_features(df_raw)

            ic_spot = compute_ic(df, 'vol_spot_z')
            ic_ratio = compute_ic(df, 'ratio_z')
            all_ic[sym] = {'vol_spot_z': ic_spot, 'ratio_z': ic_ratio}

            print_report(sym, df)
            out = make_sym_chart(sym, df)
            print(f'  → Chart: {out}')

        except Exception as e:
            import traceback
            print(f'  [ОШИБКА] {sym}: {e}')
            traceback.print_exc()

    if all_ic:
        summary = make_ic_summary(all_ic)
        print(f'\nСводный IC chart: {summary}')
        print('\nГотово.')
