"""
Анализ корреляции объёмов: Спот vs Перп (1h, 2025 год)
Пары: BTC, ETH, DOGE, BAND, BNB
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
import warnings
warnings.filterwarnings('ignore')

SPOT_BASE  = '/home/dev/trade/user_data/data/binance'
PERP_BASE  = '/home/dev/trade/user-data-ai/data/binance/futures'
OUT_DIR    = '/home/dev/trade/analytics'

SYMBOLS = ['BTC', 'ETH', 'DOGE', 'BAND', 'BNB']
PERIOD_START = '2025-01-01'
PERIOD_END   = '2026-01-01'

# ──────────────────────────────────────────────
def load_pair(sym: str) -> tuple[pd.Series, pd.Series]:
    spot_path = f'{SPOT_BASE}/{sym}_USDT-1h.feather'
    perp_path = f'{PERP_BASE}/{sym}_USDT_USDT-1h-futures.feather'

    spot = pd.read_feather(spot_path)[['date', 'volume']].rename(columns={'volume': 'vol_spot'})
    perp = pd.read_feather(perp_path)[['date', 'volume']].rename(columns={'volume': 'vol_perp'})

    spot['date'] = pd.to_datetime(spot['date'], utc=True)
    perp['date'] = pd.to_datetime(perp['date'], utc=True)

    df = pd.merge(spot, perp, on='date', how='inner')
    mask = (df['date'] >= PERIOD_START) & (df['date'] < PERIOD_END)
    df = df[mask].set_index('date').sort_index()
    return df['vol_spot'], df['vol_perp']


def compute_stats(spot: pd.Series, perp: pd.Series) -> dict:
    df = pd.DataFrame({'spot': spot, 'perp': perp}).dropna()
    pearson  = df['spot'].corr(df['perp'])
    spearman = df['spot'].rank().corr(df['perp'].rank())

    # скользящая корреляция 30 дней
    roll = df['spot'].rolling(720).corr(df['perp'])

    # ratio perp/spot
    ratio = df['perp'] / df['spot']

    # дневные агрегаты
    daily_spot = df['spot'].resample('D').sum()
    daily_perp = df['perp'].resample('D').sum()
    daily_ratio = daily_perp / daily_spot

    return dict(
        df=df, pearson=pearson, spearman=spearman,
        roll=roll, ratio=ratio,
        daily_spot=daily_spot, daily_perp=daily_perp,
        daily_ratio=daily_ratio,
        n=len(df),
    )


# ──────────────────────────────────────────────
def make_chart(sym: str, s: dict):
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor('#0e1117')
    gs = gridspec.GridSpec(3, 2, figure=fig,
                           hspace=0.42, wspace=0.32,
                           left=0.06, right=0.97, top=0.92, bottom=0.06)

    def ax_style(ax, title):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#aaaaaa', labelsize=8)
        for sp in ax.spines.values():
            sp.set_color('#2d333b')
        ax.title.set_color('#e6edf3')
        ax.title.set_fontsize(10)
        ax.set_title(title)
        ax.yaxis.label.set_color('#aaaaaa')
        ax.xaxis.label.set_color('#aaaaaa')

    def fmt_vol(x, _):
        if x >= 1e9: return f'{x/1e9:.1f}B'
        if x >= 1e6: return f'{x/1e6:.1f}M'
        if x >= 1e3: return f'{x/1e3:.0f}K'
        return f'{x:.0f}'

    df = s['df']

    # 1. Дневные объёмы
    ax1 = fig.add_subplot(gs[0, :])
    ax_style(ax1, f'{sym}: Дневные объёмы — Спот vs Перп (2025)')
    ax1.bar(s['daily_spot'].index, s['daily_spot'].values,
            color='#3fb950', alpha=0.7, label='Спот', width=0.8)
    ax1.bar(s['daily_perp'].index, s['daily_perp'].values,
            color='#58a6ff', alpha=0.55, label='Перп', width=0.8)
    ax1.yaxis.set_major_formatter(FuncFormatter(fmt_vol))
    ax1.legend(fontsize=9, facecolor='#161b22', labelcolor='white', framealpha=0.6)
    ax1.set_xlabel('')

    # 2. Scatter spot vs perp (лог-шкала)
    ax2 = fig.add_subplot(gs[1, 0])
    ax_style(ax2, 'Scatter: Спот vs Перп (log-log, 1h свечи)')
    sc = ax2.scatter(df['spot'], df['perp'],
                     alpha=0.15, s=2, c='#8b949e')
    # линия идеальной корреляции
    mn = min(df['spot'].min(), df['perp'].min())
    mx = max(df['spot'].max(), df['perp'].max())
    ax2.plot([mn, mx], [mn, mx], color='#f78166', lw=1, ls='--', label='y=x')
    ax2.set_xscale('log'); ax2.set_yscale('log')
    ax2.set_xlabel('Объём Спот'); ax2.set_ylabel('Объём Перп')
    ax2.legend(fontsize=8, facecolor='#161b22', labelcolor='white', framealpha=0.6)
    ax2.text(0.05, 0.93,
             f'Pearson: {s["pearson"]:.4f}\nSpearman: {s["spearman"]:.4f}',
             transform=ax2.transAxes, fontsize=9, color='#ffa657',
             bbox=dict(facecolor='#0d1117', alpha=0.7, edgecolor='none'))

    # 3. Скользящая корреляция (30d)
    ax3 = fig.add_subplot(gs[1, 1])
    ax_style(ax3, 'Скользящая корреляция (окно 30 дней)')
    roll = s['roll'].dropna()
    ax3.plot(roll.index, roll.values, color='#d2a8ff', lw=1)
    ax3.axhline(s['pearson'], color='#ffa657', lw=1, ls='--',
                label=f'Средняя: {s["pearson"]:.3f}')
    ax3.set_ylim(-0.1, 1.05)
    ax3.set_ylabel('Корреляция')
    ax3.legend(fontsize=8, facecolor='#161b22', labelcolor='white', framealpha=0.6)
    ax3.fill_between(roll.index, roll.values, s['pearson'],
                     where=roll.values > s['pearson'],
                     alpha=0.15, color='#3fb950')
    ax3.fill_between(roll.index, roll.values, s['pearson'],
                     where=roll.values < s['pearson'],
                     alpha=0.15, color='#f78166')

    # 4. Ratio perp/spot дневной
    ax4 = fig.add_subplot(gs[2, 0])
    ax_style(ax4, 'Ratio Перп/Спот (дневные суммы)')
    daily_ratio = s['daily_ratio'].dropna()
    ax4.plot(daily_ratio.index, daily_ratio.values, color='#79c0ff', lw=1)
    ax4.axhline(daily_ratio.median(), color='#ffa657', lw=1, ls='--',
                label=f'Медиана: {daily_ratio.median():.2f}×')
    ax4.fill_between(daily_ratio.index, daily_ratio.values, daily_ratio.median(),
                     where=daily_ratio.values > daily_ratio.median(),
                     alpha=0.15, color='#58a6ff')
    ax4.fill_between(daily_ratio.index, daily_ratio.values, daily_ratio.median(),
                     where=daily_ratio.values < daily_ratio.median(),
                     alpha=0.15, color='#f78166')
    ax4.set_ylabel('Perp / Spot')
    ax4.legend(fontsize=8, facecolor='#161b22', labelcolor='white', framealpha=0.6)

    # 5. Распределение ratio (гистограмма)
    ax5 = fig.add_subplot(gs[2, 1])
    ax_style(ax5, 'Распределение Ratio (1h свечи)')
    ratio_1h = s['ratio'].replace([np.inf, -np.inf], np.nan).dropna()
    p5, p95 = ratio_1h.quantile(0.05), ratio_1h.quantile(0.95)
    ratio_clip = ratio_1h.clip(p5, p95)
    ax5.hist(ratio_clip.values, bins=80, color='#8b949e', edgecolor='none', alpha=0.8)
    ax5.axvline(ratio_clip.median(), color='#ffa657', lw=1.5, ls='--',
                label=f'Медиана: {ratio_clip.median():.2f}')
    ax5.axvline(1.0, color='#3fb950', lw=1, ls=':',
                label='1× (равный объём)')
    ax5.set_xlabel('Perp / Spot'); ax5.set_ylabel('Частота')
    ax5.legend(fontsize=8, facecolor='#161b22', labelcolor='white', framealpha=0.6)

    fig.suptitle(
        f'{sym}/USDT — Спот vs Перп | Объёмы 1h | 2025 год | '
        f'n={s["n"]:,} часов',
        fontsize=13, color='#e6edf3', y=0.975
    )

    out = f'{OUT_DIR}/{sym.lower()}_spot_vs_perp_volume_2025.png'
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


# ──────────────────────────────────────────────
def make_summary_chart(results: dict):
    """Сводный chart: корреляции и медианный ratio по всем парам."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#0e1117')

    syms   = list(results.keys())
    pearson  = [results[s]['pearson']  for s in syms]
    spearman = [results[s]['spearman'] for s in syms]
    ratio_med = [results[s]['ratio'].replace([np.inf,-np.inf],np.nan).dropna().median()
                 for s in syms]

    def ax_style(ax, title):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#aaaaaa', labelsize=9)
        for sp in ax.spines.values():
            sp.set_color('#2d333b')
        ax.title.set_color('#e6edf3')
        ax.title.set_fontsize(11)
        ax.set_title(title)

    # Корреляции
    ax = axes[0]
    ax_style(ax, 'Корреляция объёмов Спот vs Перп (2025)')
    x = np.arange(len(syms))
    bars1 = ax.bar(x - 0.2, pearson,  0.35, label='Pearson',  color='#58a6ff', alpha=0.85)
    bars2 = ax.bar(x + 0.2, spearman, 0.35, label='Spearman', color='#3fb950', alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(syms, color='#e6edf3', fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Корреляция', color='#aaaaaa')
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom',
                color='#58a6ff', fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{bar.get_height():.3f}', ha='center', va='bottom',
                color='#3fb950', fontsize=8)
    ax.legend(facecolor='#0d1117', labelcolor='white', fontsize=9, framealpha=0.7)

    # Ratio
    ax2 = axes[1]
    ax_style(ax2, 'Медианный Ratio Перп/Спот (1h, 2025)')
    colors = ['#3fb950' if r < 1 else '#f78166' if r > 2 else '#58a6ff'
              for r in ratio_med]
    bars = ax2.bar(syms, ratio_med, color=colors, alpha=0.85, edgecolor='none')
    ax2.axhline(1.0, color='#ffa657', lw=1.2, ls='--', label='1× (паритет)')
    for bar, v in zip(bars, ratio_med):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{v:.2f}×', ha='center', va='bottom', color='#e6edf3', fontsize=9)
    ax2.set_ylabel('Perp / Spot', color='#aaaaaa')
    ax2.set_xticklabels(syms, color='#e6edf3', fontsize=10)
    ax2.tick_params(colors='#aaaaaa')
    ax2.legend(facecolor='#0d1117', labelcolor='white', fontsize=9, framealpha=0.7)

    fig.suptitle('Сводная аналитика: Спот vs Перп объёмы | 2025 год | 5 пар',
                 fontsize=13, color='#e6edf3', y=1.02)
    fig.tight_layout()

    out = f'{OUT_DIR}/summary_spot_vs_perp_volume_2025.png'
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close(fig)
    return out


# ──────────────────────────────────────────────
def print_table(results: dict):
    print(f"\n{'='*72}")
    print(f"{'Пара':<8} {'Часов':>7} {'Pearson':>9} {'Spearman':>10} "
          f"{'Ratio(мед)':>12} {'Ratio(P5-P95)':>16}")
    print('─'*72)
    for sym, s in results.items():
        ratio = s['ratio'].replace([np.inf,-np.inf],np.nan).dropna()
        p5, p95 = ratio.quantile(0.05), ratio.quantile(0.95)
        print(f"{sym:<8} {s['n']:>7,} {s['pearson']:>9.4f} {s['spearman']:>10.4f} "
              f"{ratio.median():>12.3f}× {p5:.2f}×–{p95:.2f}×")
    print('='*72)


# ──────────────────────────────────────────────
if __name__ == '__main__':
    results = {}
    for sym in SYMBOLS:
        print(f'Загрузка {sym}...')
        try:
            spot, perp = load_pair(sym)
            stats = compute_stats(spot, perp)
            results[sym] = stats
            out = make_chart(sym, stats)
            print(f'  → {out}')
        except Exception as e:
            print(f'  [ОШИБКА] {sym}: {e}')

    if results:
        summary_out = make_summary_chart(results)
        print_table(results)
        print(f'\nСводный chart: {summary_out}')
