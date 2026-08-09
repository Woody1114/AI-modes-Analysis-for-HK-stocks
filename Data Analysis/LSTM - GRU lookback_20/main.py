# model_comparison_visualizer.py (最终版 - 英文输出 + R²限制)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 设置字体
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = True

# 定义实验数据
experiments = [
    {
        'name': 'LSTM_50',
        'model': 'LSTM',
        'epochs': 50,
        'results': {
            '0005.HK': {'mae': 5.69, 'r2': -0.2423},
            '2888.HK': {'mae': 4.80, 'r2': 0.5252},
            '0669.HK': {'mae': 6.46, 'r2': -1.3179},
            '0688.HK': {'mae': 1.13, 'r2': -0.2807},
            '0700.HK': {'mae': 14.06, 'r2': 0.2803},
            '1810.HK': {'mae': 4.08, 'r2': -4.1988},
            '2020.HK': {'mae': 2.85, 'r2': -1.1184},
            '2388.HK': {'mae': 1.76, 'r2': -0.6110},
            '9988.HK': {'mae': 7.12, 'r2': 0.1534}
        }
    },
    {
        'name': 'GRU_50',
        'model': 'GRU',
        'epochs': 50,
        'results': {
            '0005.HK': {'mae': 2.22, 'r2': 0.6627},
            '2888.HK': {'mae': 4.43, 'r2': 0.6551},
            '0669.HK': {'mae': 3.68, 'r2': 0.1123},
            '0688.HK': {'mae': 0.68, 'r2': 0.5738},
            '0700.HK': {'mae': 12.02, 'r2': 0.4364},
            '1810.HK': {'mae': 3.42, 'r2': -2.7413},
            '2020.HK': {'mae': 2.71, 'r2': -0.6045},
            '2388.HK': {'mae': 0.94, 'r2': 0.3974},
            '9988.HK': {'mae': 9.38, 'r2': -0.3477}
        }
    },
    {
        'name': 'LSTM_40',
        'model': 'LSTM',
        'epochs': 40,
        'results': {
            '0005.HK': {'mae': 3.37, 'r2': 0.4323},
            '2888.HK': {'mae': 6.68, 'r2': 0.3806},
            '0669.HK': {'mae': 6.17, 'r2': -1.3233},
            '0688.HK': {'mae': 1.05, 'r2': -0.1137},
            '0700.HK': {'mae': 19.34, 'r2': -0.6147},
            '1810.HK': {'mae': 1.96, 'r2': -0.3802},
            '2020.HK': {'mae': 1.65, 'r2': 0.1016},
            '2388.HK': {'mae': 1.30, 'r2': 0.0985},
            '9988.HK': {'mae': 10.75, 'r2': -0.8979}
        }
    },
    {
        'name': 'GRU_40',
        'model': 'GRU',
        'epochs': 40,
        'results': {
            '0005.HK': {'mae': 3.14, 'r2': 0.5163},
            '2888.HK': {'mae': 4.24, 'r2': 0.6465},
            '0669.HK': {'mae': 5.19, 'r2': -0.5226},
            '0688.HK': {'mae': 0.59, 'r2': 0.6470},
            '0700.HK': {'mae': 18.28, 'r2': -0.1160},
            '1810.HK': {'mae': 3.90, 'r2': -3.6625},
            '2020.HK': {'mae': 2.37, 'r2': -0.2713},
            '2388.HK': {'mae': 1.10, 'r2': 0.0797},
            '9988.HK': {'mae': 7.47, 'r2': 0.0429}
        }
    },
    {
        'name': 'LSTM_30',
        'model': 'LSTM',
        'epochs': 30,
        'results': {
            '0005.HK': {'mae': 3.44, 'r2': 0.4841},
            '2888.HK': {'mae': 7.48, 'r2': 0.2653},
            '0669.HK': {'mae': 7.70, 'r2': -2.1820},
            '0688.HK': {'mae': 1.21, 'r2': -0.6192},
            '0700.HK': {'mae': 16.02, 'r2': 0.0685},
            '1810.HK': {'mae': 1.28, 'r2': 0.4153},
            '2020.HK': {'mae': 3.43, 'r2': -1.8244},
            '2388.HK': {'mae': 1.39, 'r2': -0.0917},
            '9988.HK': {'mae': 13.37, 'r2': -2.2176}
        }
    },
    {
        'name': 'GRU_30',
        'model': 'GRU',
        'epochs': 30,
        'results': {
            '0005.HK': {'mae': 5.30, 'r2': -0.1971},
            '2888.HK': {'mae': 5.06, 'r2': 0.5720},
            '0669.HK': {'mae': 4.52, 'r2': -0.3120},
            '0688.HK': {'mae': 0.57, 'r2': 0.4963},
            '0700.HK': {'mae': 8.88, 'r2': 0.6341},
            '1810.HK': {'mae': 2.52, 'r2': -0.8848},
            '2020.HK': {'mae': 3.29, 'r2': -1.2219},
            '2388.HK': {'mae': 0.86, 'r2': 0.4900},
            '9988.HK': {'mae': 10.73, 'r2': -0.7568}
        }
    }
]

# Stock code to name mapping
STOCK_NAMES = {
    '0005.HK': 'HSBC',
    '2888.HK': 'STANCHART',
    '0669.HK': 'Techtronic',
    '0688.HK': 'COLI',
    '0700.HK': 'Tencent',
    '1810.HK': 'Xiaomi',
    '2020.HK': 'Anta Sports',
    '2388.HK': 'BOCHK',
    '9988.HK': 'Alibaba'
}

# Sector mapping
SECTOR_MAPPING = {
    '0005.HK': 'Financial',
    '2888.HK': 'Financial',
    '0688.HK': 'Consumer',
    '0700.HK': 'Technology',
    '1810.HK': 'Technology',
    '2020.HK': 'Consumer',
    '2388.HK': 'Financial',
    '9988.HK': 'Technology',
    '0669.HK': 'Consumer'
}

# Color scheme
SECTOR_COLORS = {
    'Technology': '#FF6B6B',
    'Financial': '#4ECDC4',
    'Consumer': '#45B7D1'
}

# Sector order for display
SECTOR_ORDER = ['Technology', 'Financial', 'Consumer']

EXPERIMENTS_ORDER = ['LSTM_30', 'LSTM_40', 'LSTM_50', 'GRU_30', 'GRU_40', 'GRU_50']


def get_sector_order(stock_list):
    """Sort stocks by sector order"""
    sector_groups = {sector: [] for sector in SECTOR_ORDER}
    for stock in stock_list:
        sector = SECTOR_MAPPING.get(stock, 'Other')
        if sector in sector_groups:
            sector_groups[sector].append(stock)
        else:
            sector_groups.setdefault('Other', []).append(stock)
    
    sorted_stocks = []
    for sector in SECTOR_ORDER:
        if sector in sector_groups:
            sorted_stocks.extend(sorted(sector_groups[sector]))
    if 'Other' in sector_groups:
        sorted_stocks.extend(sorted(sector_groups['Other']))
    return sorted_stocks


def cap_r2_values(df, col='R2', lower=-1.0, upper=1.0):
    """Cap R² values to [-1, 1] range"""
    df_capped = df.copy()
    df_capped['R2_capped'] = df_capped[col].clip(lower=lower, upper=upper)
    return df_capped


def prepare_dataframe():
    """Convert experiment data to DataFrame with capped R²"""
    records = []
    for exp in experiments:
        for stock, metrics in exp['results'].items():
            # Cap R² to [-1, 1]
            r2_capped = max(-1.0, min(1.0, metrics['r2']))
            records.append({
                'Experiment': exp['name'],
                'Model': exp['model'],
                'Epochs': exp['epochs'],
                'Stock': stock,
                'Stock_Name': STOCK_NAMES.get(stock, stock),
                'Sector': SECTOR_MAPPING.get(stock, 'Other'),
                'MAE': metrics['mae'],
                'R2': metrics['r2'],  # Original R²
                'R2_capped': r2_capped,  # Capped R² for analysis
                'R2_used': r2_capped  # Use capped version for all analysis
            })
    return pd.DataFrame(records)


def plot_comprehensive_comparison(df):
    """Generate comprehensive comparison chart"""
    fig = plt.figure(figsize=(22, 18))
    fig.suptitle('LSTM vs GRU Model Performance Comparison (HK Stocks)', fontsize=18, fontweight='bold')
    
    # 1. R² distribution by experiment (using capped R²)
    ax1 = plt.subplot(3, 3, 1)
    experiment_r2 = df.groupby('Experiment')['R2_used'].agg(['mean', 'median', 'std']).reindex(EXPERIMENTS_ORDER)
    
    x = np.arange(len(EXPERIMENTS_ORDER))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, experiment_r2['mean'], width, label='Mean R²', color='steelblue', alpha=0.8)
    ax1.errorbar(x - width/2, experiment_r2['mean'], yerr=experiment_r2['std'], 
                fmt='none', capsize=5, color='black', alpha=0.5)
    bars2 = ax1.bar(x + width/2, experiment_r2['median'], width, label='Median R²', color='coral', alpha=0.8)
    
    ax1.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
    ax1.axhline(y=0.5, color='green', linestyle=':', linewidth=1, alpha=0.5, label='Good (0.5)')
    ax1.set_xlabel('Experiment Configuration')
    ax1.set_ylabel('R² Score')
    ax1.set_title('R² Statistics by Configuration\n(Capped to [-1, 1])', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(EXPERIMENTS_ORDER, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-1.0, 1.1)
    
    # 2. R² heatmap by stock and experiment (Sector grouped)
    ax2 = plt.subplot(3, 3, 2)
    
    # Get stocks sorted by sector
    all_stocks = df['Stock'].unique()
    sorted_stocks = get_sector_order(all_stocks)
    
    # Create pivot table with sorted stocks
    pivot_r2 = df.pivot(index='Stock', columns='Experiment', values='R2_used')
    pivot_r2 = pivot_r2.reindex(sorted_stocks)
    pivot_r2 = pivot_r2[EXPERIMENTS_ORDER]
    
    im = ax2.imshow(pivot_r2.values, cmap='RdYlGn_r', aspect='auto', vmin=-1, vmax=1)
    ax2.set_xticks(np.arange(len(EXPERIMENTS_ORDER)))
    ax2.set_xticklabels(EXPERIMENTS_ORDER, rotation=45, ha='right')
    
    # Add sector labels on y-axis
    y_labels = []
    current_sector = None
    for stock in sorted_stocks:
        sector = SECTOR_MAPPING.get(stock, 'Other')
        if sector != current_sector:
            y_labels.append(f'┃ {sector} ┃ {stock}')
            current_sector = sector
        else:
            y_labels.append(f'  {stock}')
    
    ax2.set_yticks(np.arange(len(sorted_stocks)))
    ax2.set_yticklabels(y_labels, fontsize=8)
    ax2.set_title('R² Heatmap by Stock & Configuration\n(Sector Grouped, Capped to [-1, 1])', 
                 fontsize=12, fontweight='bold')
    
    # Add value labels
    for i in range(len(sorted_stocks)):
        for j in range(len(EXPERIMENTS_ORDER)):
            val = pivot_r2.values[i, j]
            ax2.text(j, i, f'{val:.2f}', ha="center", va="center", 
                    color="black" if abs(val) < 0.5 else "white", fontsize=8)
    
    # Add sector separator lines
    current_sector = None
    for i, stock in enumerate(sorted_stocks):
        sector = SECTOR_MAPPING.get(stock, 'Other')
        if sector != current_sector:
            if current_sector is not None:
                ax2.axhline(y=i - 0.5, color='black', linewidth=1.5, linestyle='-')
            current_sector = sector
    
    plt.colorbar(im, ax=ax2)
    
    # 3. Sector average R² by experiment
    ax3 = plt.subplot(3, 3, 3)
    sector_r2 = df.groupby(['Experiment', 'Sector'])['R2_used'].mean().unstack()
    sector_r2 = sector_r2.reindex(columns=SECTOR_ORDER + [c for c in sector_r2.columns if c not in SECTOR_ORDER])
    sector_r2 = sector_r2.reindex(EXPERIMENTS_ORDER)
    
    sector_r2.plot(kind='bar', ax=ax3, color=[SECTOR_COLORS.get(s, 'gray') for s in sector_r2.columns])
    ax3.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
    ax3.axhline(y=0.5, color='green', linestyle=':', linewidth=1, alpha=0.5)
    ax3.set_xlabel('Experiment Configuration')
    ax3.set_ylabel('Average R²')
    ax3.set_title('Sector Average R² by Configuration\n(Capped to [-1, 1])', fontsize=12, fontweight='bold')
    ax3.legend(title='Sector', loc='best')
    ax3.grid(True, alpha=0.3)
    ax3.set_xticklabels(EXPERIMENTS_ORDER, rotation=45)
    ax3.set_ylim(-1.0, 1.1)
    
    # 4. MAE vs R² scatter plot
    ax4 = plt.subplot(3, 3, 4)
    for sector in SECTOR_ORDER + [s for s in df['Sector'].unique() if s not in SECTOR_ORDER]:
        sector_data = df[df['Sector'] == sector]
        ax4.scatter(sector_data['MAE'], sector_data['R2_used'], 
                   label=sector, color=SECTOR_COLORS.get(sector, 'gray'), 
                   alpha=0.6, s=50)
    
    ax4.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax4.axhline(y=0.5, color='green', linestyle=':', linewidth=1, alpha=0.5)
    ax4.set_xlabel('MAE (HKD)')
    ax4.set_ylabel('R² Score')
    ax4.set_title('MAE vs R² Relationship\n(Color = Sector)', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(-1.0, 1.1)
    
    # 5. Best configuration for each stock (Sector grouped)
    ax5 = plt.subplot(3, 3, 5)
    best_r2 = df.loc[df.groupby('Stock')['R2_used'].idxmax()]
    best_r2 = best_r2.sort_values('R2_used', ascending=True)
    
    # Reorder by sector
    sorted_stocks_for_best = get_sector_order(best_r2['Stock'].tolist())
    best_r2 = best_r2.set_index('Stock').reindex(sorted_stocks_for_best).reset_index()
    
    colors = [SECTOR_COLORS.get(SECTOR_MAPPING.get(s, 'Other'), 'gray') for s in best_r2['Stock']]
    bars = ax5.barh([f"{row['Stock']} ({row['Stock_Name']})" for _, row in best_r2.iterrows()], 
                   best_r2['R2_used'].values, color=colors)
    
    for bar, (_, row) in zip(bars, best_r2.iterrows()):
        ax5.text(max(0.01, bar.get_width() + 0.02), bar.get_y() + bar.get_height()/2, 
                f"{row['Experiment']}", va='center', fontsize=8)
    
    ax5.axvline(x=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax5.axvline(x=0.5, color='green', linestyle=':', linewidth=1, alpha=0.5)
    ax5.set_xlabel('Best R² Score')
    ax5.set_title('Best R² Performance by Stock\n(Sector Grouped)', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='x')
    ax5.set_xlim(-1.0, 1.1)
    
    # 6. LSTM vs GRU performance by epochs
    ax6 = plt.subplot(3, 3, 6)
    model_epoch_perf = df.groupby(['Model', 'Epochs'])['R2_used'].agg(['mean', 'median']).reset_index()
    
    for model in ['LSTM', 'GRU']:
        model_data = model_epoch_perf[model_epoch_perf['Model'] == model]
        ax6.plot(model_data['Epochs'], model_data['mean'], marker='o', label=f'{model} (Mean)', linewidth=2)
        ax6.plot(model_data['Epochs'], model_data['median'], marker='s', linestyle='--', 
                label=f'{model} (Median)', linewidth=2, alpha=0.7)
    
    ax6.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax6.axhline(y=0.5, color='green', linestyle=':', linewidth=1, alpha=0.5)
    ax6.set_xlabel('Epochs')
    ax6.set_ylabel('R² Score')
    ax6.set_title('LSTM vs GRU: Performance Trend by Epochs\n(Capped to [-1, 1])', fontsize=12, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    ax6.set_ylim(-1.0, 1.1)
    
    # 7. Stock performance ranking (Sector grouped)
    ax7 = plt.subplot(3, 3, 7)
    stock_avg_r2 = df.groupby('Stock')['R2_used'].agg(['mean', 'std']).reset_index()
    
    # Sort by sector then by mean R² within sector
    sorted_stocks_for_ranking = get_sector_order(stock_avg_r2['Stock'].tolist())
    stock_avg_r2 = stock_avg_r2.set_index('Stock').reindex(sorted_stocks_for_ranking).reset_index()
    
    colors = [SECTOR_COLORS.get(SECTOR_MAPPING.get(s, 'Other'), 'gray') for s in stock_avg_r2['Stock']]
    bars = ax7.barh([f"{idx} ({STOCK_NAMES.get(idx, idx)})" for idx in stock_avg_r2['Stock']], 
                   stock_avg_r2['mean'].values, color=colors,
                   xerr=stock_avg_r2['std'].values, capsize=3)
    
    ax7.axvline(x=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax7.axvline(x=0.5, color='green', linestyle=':', linewidth=1, alpha=0.5)
    ax7.set_xlabel('Average R² (±Std)')
    ax7.set_title('Stock Performance Ranking\n(Sector Grouped)', fontsize=12, fontweight='bold')
    ax7.grid(True, alpha=0.3, axis='x')
    ax7.set_xlim(-1.0, 1.1)
    
    # 8. Best configuration by sector
    ax8 = plt.subplot(3, 3, 8)
    
    sector_best_list = []
    for sector in SECTOR_ORDER + [s for s in df['Sector'].unique() if s not in SECTOR_ORDER]:
        sector_df = df[df['Sector'] == sector]
        sector_avg = sector_df.groupby('Experiment')['R2_used'].mean()
        best_exp = sector_avg.idxmax()
        best_r2_val = sector_avg.max()
        sector_best_list.append({
            'Sector': sector,
            'Experiment': best_exp,
            'R2': best_r2_val
        })
    
    sector_best_df = pd.DataFrame(sector_best_list)
    
    bars = ax8.bar(sector_best_df['Sector'], sector_best_df['R2'], 
                   color=[SECTOR_COLORS.get(s, 'gray') for s in sector_best_df['Sector']])
    
    for bar, (_, row) in zip(bars, sector_best_df.iterrows()):
        height = bar.get_height()
        ax8.text(bar.get_x() + bar.get_width()/2, height + 0.02,
                f"{row['Experiment']}\nR²={row['R2']:.3f}", 
                ha='center', va='bottom', fontsize=9)
    
    ax8.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax8.axhline(y=0.5, color='green', linestyle=':', linewidth=1, alpha=0.5)
    ax8.set_xlabel('Sector')
    ax8.set_ylabel('Best R²')
    ax8.set_title('Best Performance by Sector\n(Capped to [-1, 1])', fontsize=12, fontweight='bold')
    ax8.grid(True, alpha=0.3, axis='y')
    ax8.set_ylim(-1.0, 1.1)
    
    # 9. Key insights summary
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('off')
    
    # Calculate key statistics using capped R²
    best_idx = df['R2_used'].idxmax()
    best_overall = df.loc[best_idx]
    
    worst_idx = df['R2_used'].idxmin()
    worst_overall = df.loc[worst_idx]
    
    best_model = df.groupby('Model')['R2_used'].mean().idxmax()
    best_model_r2 = df[df['Model'] == best_model]['R2_used'].mean()
    
    best_epoch = df.groupby('Epochs')['R2_used'].mean().idxmax()
    
    best_stock = df.groupby('Stock')['R2_used'].mean().idxmax()
    
    # Sector best stocks
    sector_best_stocks = []
    for sector in SECTOR_ORDER + [s for s in df['Sector'].unique() if s not in SECTOR_ORDER]:
        sector_df = df[df['Sector'] == sector]
        stock_avg = sector_df.groupby('Stock')['R2_used'].mean()
        best_stock_in_sector = stock_avg.idxmax()
        best_stock_name = STOCK_NAMES.get(best_stock_in_sector, best_stock_in_sector)
        sector_best_stocks.append(f"{sector}: {best_stock_in_sector} ({best_stock_name})")
    
    insights = [
        f"🏆 Best Overall: {best_overall['Stock']} ({best_overall['Stock_Name']})",
        f"   R²={best_overall['R2_used']:.3f}, Config={best_overall['Experiment']}",
        "",
        f"📊 Best Model: {best_model} (Avg R²={best_model_r2:.3f})",
        f"⏱️ Best Epochs: {best_epoch}",
        f"📈 Best Stock: {best_stock} ({STOCK_NAMES.get(best_stock, best_stock)})",
        "",
        "🏢 Sector Best:",
    ]
    
    for stock_info in sector_best_stocks:
        insights.append(f"   {stock_info}")
    
    insights.append("")
    insights.append(f"⚠️ Worst: {worst_overall['Stock']} ({worst_overall['R2_used']:.2f})")
    
    y_pos = 0.95
    for insight in insights:
        ax9.text(0.05, y_pos, insight, transform=ax9.transAxes, fontsize=10, 
                verticalalignment='top', 
                fontweight='bold' if insight.startswith('🏆') or insight.startswith('🏢') else 'normal')
        y_pos -= 0.045
    
    plt.tight_layout()
    return fig


def plot_individual_r2_analysis(df):
    """Generate individual stock R² analysis chart (Sector grouped)"""
    # Get stocks sorted by sector
    all_stocks = df['Stock'].unique()
    sorted_stocks = get_sector_order(all_stocks)
    
    n_stocks = len(sorted_stocks)
    n_cols = 3
    n_rows = (n_stocks + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5 * n_rows))
    if n_rows * n_cols > 1:
        axes = axes.flatten()
    else:
        axes = [axes]
    
    fig.suptitle('Individual Stock R² Analysis: LSTM vs GRU (Sector Grouped)', fontsize=16, fontweight='bold')
    
    # Add sector header tracking
    current_sector = None
    sector_headers_added = 0
    
    for idx, stock in enumerate(sorted_stocks):
        ax = axes[idx]
        stock_data = df[df['Stock'] == stock]
        sector = SECTOR_MAPPING.get(stock, 'Other')
        
        # Add sector header
        if sector != current_sector:
            current_sector = sector
            sector_headers_added += 1
            # Draw sector separator
            ax.axhspan(0.95, 1.05, facecolor=SECTOR_COLORS.get(sector, 'gray'), alpha=0.2, zorder=0)
            ax.text(0.5, 1.02, f'┃ {sector} ┃', transform=ax.transAxes, 
                   ha='center', va='bottom', fontsize=10, fontweight='bold',
                   color=SECTOR_COLORS.get(sector, 'gray'))
        
        # Group by experiment
        stock_exp = stock_data.set_index('Experiment').reindex(EXPERIMENTS_ORDER)
        
        x = np.arange(len(EXPERIMENTS_ORDER))
        width = 0.6
        
        # Plot R² only
        bars = ax.bar(x, stock_exp['R2_used'], width, color='steelblue', alpha=0.8)
        
        # Add color based on performance
        for i, bar in enumerate(bars):
            val = stock_exp['R2_used'].iloc[i]
            if val >= 0.5:
                bar.set_color('green')
            elif val >= 0:
                bar.set_color('steelblue')
            else:
                bar.set_color('coral')
        
        ax.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
        ax.axhline(y=0.5, color='green', linestyle=':', linewidth=1, alpha=0.5)
        ax.set_xlabel('Experiment')
        ax.set_ylabel('R² Score')
        
        # Add sector badge on title
        ax.set_title(f'{stock} ({STOCK_NAMES.get(stock, stock)})', fontsize=10, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(EXPERIMENTS_ORDER, rotation=45, ha='right', fontsize=7)
        ax.set_ylim(-1.0, 1.1)
        
        # Add value labels
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height, f'{height:.2f}', 
                   ha='center', va='bottom' if height >= 0 else 'top', fontsize=7)
        
        ax.grid(True, alpha=0.3, axis='y')
    
    # Hide unused subplots
    for idx in range(len(sorted_stocks), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    return fig


def plot_individual_mae_analysis(df):
    """Generate individual stock MAE analysis chart (Sector grouped)"""
    # Get stocks sorted by sector
    all_stocks = df['Stock'].unique()
    sorted_stocks = get_sector_order(all_stocks)
    
    n_stocks = len(sorted_stocks)
    n_cols = 3
    n_rows = (n_stocks + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5 * n_rows))
    if n_rows * n_cols > 1:
        axes = axes.flatten()
    else:
        axes = [axes]
    
    fig.suptitle('Individual Stock MAE Analysis: LSTM vs GRU (Sector Grouped)', fontsize=16, fontweight='bold')
    
    # Add sector header tracking
    current_sector = None
    
    for idx, stock in enumerate(sorted_stocks):
        ax = axes[idx]
        stock_data = df[df['Stock'] == stock]
        sector = SECTOR_MAPPING.get(stock, 'Other')
        
        # Add sector header
        if sector != current_sector:
            current_sector = sector
            # Draw sector separator
            ax.axhspan(0.95, 1.05, facecolor=SECTOR_COLORS.get(sector, 'gray'), alpha=0.2, zorder=0)
            ax.text(0.5, 1.02, f'┃ {sector} ┃', transform=ax.transAxes, 
                   ha='center', va='bottom', fontsize=10, fontweight='bold',
                   color=SECTOR_COLORS.get(sector, 'gray'))
        
        # Group by experiment
        stock_exp = stock_data.set_index('Experiment').reindex(EXPERIMENTS_ORDER)
        
        x = np.arange(len(EXPERIMENTS_ORDER))
        width = 0.6
        
        # Plot MAE only
        bars = ax.bar(x, stock_exp['MAE'], width, color='coral', alpha=0.8)
        
        # Color by MAE magnitude
        max_mae = stock_exp['MAE'].max()
        for i, bar in enumerate(bars):
            val = stock_exp['MAE'].iloc[i]
            if val <= max_mae * 0.3:
                bar.set_color('green')
            elif val <= max_mae * 0.6:
                bar.set_color('orange')
            else:
                bar.set_color('red')
        
        ax.set_xlabel('Experiment')
        ax.set_ylabel('MAE (HKD)')
        ax.set_title(f'{stock} ({STOCK_NAMES.get(stock, stock)})', fontsize=10, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(EXPERIMENTS_ORDER, rotation=45, ha='right', fontsize=7)
        
        # Add value labels
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height, f'{height:.1f}', 
                   ha='center', va='bottom', fontsize=7)
        
        ax.grid(True, alpha=0.3, axis='y')
    
    # Hide unused subplots
    for idx in range(len(sorted_stocks), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    return fig


def plot_sector_summary(df):
    """Generate sector summary chart"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Sector-Level Performance Summary', fontsize=16, fontweight='bold')
    
    # 1. Sector average R² by experiment
    ax1 = axes[0, 0]
    sector_all = df.groupby(['Sector', 'Experiment'])['R2_used'].mean().unstack()
    sector_all = sector_all.reindex(columns=SECTOR_ORDER + [c for c in sector_all.columns if c not in SECTOR_ORDER])
    sector_all = sector_all.reindex(columns=EXPERIMENTS_ORDER)
    
    sector_all.T.plot(ax=ax1, marker='o', linewidth=2)
    ax1.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax1.axhline(y=0.5, color='green', linestyle=':', linewidth=1, alpha=0.5)
    ax1.set_xlabel('Experiment Configuration')
    ax1.set_ylabel('Average R²')
    ax1.set_title('Sector Performance Trend by Experiment\n(Capped to [-1, 1])', fontsize=12, fontweight='bold')
    ax1.legend(title='Sector', loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-1.0, 1.1)
    
    # 2. Best stock by sector
    ax2 = axes[0, 1]
    
    sector_best_stock_list = []
    for sector in SECTOR_ORDER + [s for s in df['Sector'].unique() if s not in SECTOR_ORDER]:
        sector_df = df[df['Sector'] == sector]
        stock_avg = sector_df.groupby('Stock')['R2_used'].mean()
        best_stock = stock_avg.idxmax()
        best_r2_val = stock_avg.max()
        
        best_stock_df = sector_df[sector_df['Stock'] == best_stock]
        best_exp = best_stock_df.loc[best_stock_df['R2_used'].idxmax(), 'Experiment']
        
        sector_best_stock_list.append({
            'Sector': sector,
            'Stock': best_stock,
            'Stock_Name': STOCK_NAMES.get(best_stock, best_stock),
            'R2': best_r2_val,
            'Experiment': best_exp
        })
    
    sector_best_stock_df = pd.DataFrame(sector_best_stock_list)
    
    colors = [SECTOR_COLORS.get(s, 'gray') for s in sector_best_stock_df['Sector']]
    bars = ax2.bar([f"{row['Sector']}\n{row['Stock']}" for _, row in sector_best_stock_df.iterrows()], 
                  sector_best_stock_df['R2'].values, color=colors)
    
    for bar, (_, row) in zip(bars, sector_best_stock_df.iterrows()):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, height + 0.05,
                f"{row['Experiment']}\nR²={row['R2']:.3f}",
                ha='center', va='bottom', fontsize=9)
    
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax2.axhline(y=0.5, color='green', linestyle=':', linewidth=1, alpha=0.5)
    ax2.set_ylabel('Best R²')
    ax2.set_title('Best Performing Stock by Sector\n(Capped to [-1, 1])', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_ylim(-1.0, 1.1)
    
    # 3. LSTM vs GRU performance by sector
    ax3 = axes[1, 0]
    model_sector = df.groupby(['Model', 'Sector'])['R2_used'].mean().unstack()
    model_sector = model_sector.reindex(columns=SECTOR_ORDER + [c for c in model_sector.columns if c not in SECTOR_ORDER])
    model_sector.plot(kind='bar', ax=ax3, color=[SECTOR_COLORS.get(s, 'gray') for s in model_sector.columns])
    ax3.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax3.axhline(y=0.5, color='green', linestyle=':', linewidth=1, alpha=0.5)
    ax3.set_xlabel('Model')
    ax3.set_ylabel('Average R²')
    ax3.set_title('LSTM vs GRU Performance by Sector\n(Capped to [-1, 1])', fontsize=12, fontweight='bold')
    ax3.legend(title='Sector', loc='best')
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(-1.0, 1.1)
    
    # 4. R² distribution by sector
    ax4 = axes[1, 1]
    sector_data = []
    sector_labels = []
    
    # Ensure consistent sector order
    ordered_sectors = SECTOR_ORDER + [s for s in df['Sector'].unique() if s not in SECTOR_ORDER]
    for sector in ordered_sectors:
        sector_r2 = df[df['Sector'] == sector]['R2_used'].values
        sector_data.append(sector_r2)
        sector_labels.append(sector)
    
    bp = ax4.boxplot(sector_data, labels=sector_labels, patch_artist=True)
    
    for patch, sector in zip(bp['boxes'], sector_labels):
        patch.set_facecolor(SECTOR_COLORS.get(sector, 'gray'))
        patch.set_alpha(0.7)
    
    ax4.axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
    ax4.axhline(y=0.5, color='green', linestyle=':', linewidth=1, alpha=0.5)
    ax4.set_xlabel('Sector')
    ax4.set_ylabel('R² Score Distribution')
    ax4.set_title('R² Distribution by Sector\n(Capped to [-1, 1])', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.set_ylim(-1.0, 1.1)
    
    plt.tight_layout()
    return fig


def main():
    """Main function"""
    # Create results directory
    Path('./comparison_results').mkdir(exist_ok=True)
    
    # Prepare data with capped R²
    df = prepare_dataframe()
    
    print("=" * 70)
    print("📊 Model Performance Comparison Analysis")
    print("=" * 70)
    print(f"\n📈 Total Experiments: {len(df['Experiment'].unique())}")
    print(f"📊 Total Stocks: {len(df['Stock'].unique())}")
    print(f"📋 Total Records: {len(df)}")
    print(f"\n📌 R² values are capped to [-1, 1] for analysis")
    
    # Show original vs capped comparison for extreme values
    print("\n📌 Extreme R² values capped:")
    extreme_r2 = df[df['R2'] < -1]
    if len(extreme_r2) > 0:
        for _, row in extreme_r2.iterrows():
            print(f"   {row['Stock']} ({row['Experiment']}): {row['R2']:.4f} → {row['R2_capped']:.4f}")
    
    # Show sector grouping
    print("\n📌 Sector Grouping:")
    for sector in SECTOR_ORDER:
        stocks = df[df['Sector'] == sector]['Stock'].unique()
        print(f"   {sector}: {', '.join(stocks)}")
    
    # Generate charts
    print("\n🔄 Generating comprehensive comparison chart...")
    fig1 = plot_comprehensive_comparison(df)
    fig1.savefig('./comparison_results/comprehensive_comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig1)
    print("   ✅ comprehensive_comparison.png")
    
    print("\n📈 Generating individual R² analysis chart (Sector grouped)...")
    fig2 = plot_individual_r2_analysis(df)
    fig2.savefig('./comparison_results/individual_r2_analysis.png', dpi=150, bbox_inches='tight')
    plt.close(fig2)
    print("   ✅ individual_r2_analysis.png")
    
    print("\n📈 Generating individual MAE analysis chart (Sector grouped)...")
    fig3 = plot_individual_mae_analysis(df)
    fig3.savefig('./comparison_results/individual_mae_analysis.png', dpi=150, bbox_inches='tight')
    plt.close(fig3)
    print("   ✅ individual_mae_analysis.png")
    
    print("\n🏢 Generating sector summary chart...")
    fig4 = plot_sector_summary(df)
    fig4.savefig('./comparison_results/sector_summary.png', dpi=150, bbox_inches='tight')
    plt.close(fig4)
    print("   ✅ sector_summary.png")
    
    # Save statistics
    print("\n📊 Generating statistics...")
    
    # Statistics using capped R²
    summary_stats = df.groupby(['Model', 'Epochs']).agg({
        'R2_used': ['mean', 'median', 'std', 'min', 'max'],
        'MAE': ['mean', 'median']
    }).round(4)
    summary_stats.to_csv('./comparison_results/performance_summary.csv')
    print("   ✅ performance_summary.csv")
    
    # Best configurations
    best_configs = df.loc[df.groupby('Stock')['R2_used'].idxmax()][['Stock', 'Stock_Name', 'Sector', 'Experiment', 'R2_used', 'MAE']]
    best_configs = best_configs.sort_values(['Sector', 'R2_used'], ascending=[True, False])
    best_configs.to_csv('./comparison_results/best_configurations.csv', index=False)
    print("   ✅ best_configurations.csv")
    
    # Sector statistics
    sector_stats = df.groupby(['Sector', 'Experiment']).agg({
        'R2_used': ['mean', 'std'],
        'MAE': ['mean']
    }).round(4)
    sector_stats.to_csv('./comparison_results/sector_statistics.csv')
    print("   ✅ sector_statistics.csv")
    
    # Show original R² stats for comparison
    print("\n📊 Original R² Statistics (before capping):")
    original_stats = df.groupby('Model')['R2'].agg(['mean', 'median', 'min', 'max']).round(4)
    print(original_stats)
    
    print("\n📊 Capped R² Statistics ([-1, 1]):")
    capped_stats = df.groupby('Model')['R2_used'].agg(['mean', 'median', 'min', 'max']).round(4)
    print(capped_stats)
    
    print("\n" + "=" * 70)
    print("✅ All charts generated successfully!")
    print(f"📁 Results saved in: ./comparison_results/")
    print("=" * 70)
    
    # Print key findings by sector
    print("\n🔍 Key Findings by Sector:")
    print("-" * 50)
    
    for sector in SECTOR_ORDER:
        sector_df = df[df['Sector'] == sector]
        avg_r2 = sector_df['R2_used'].mean()
        avg_mae = sector_df['MAE'].mean()
        best_idx = sector_df['R2_used'].idxmax()
        best = sector_df.loc[best_idx]
        
        print(f"\n🏢 {sector}:")
        print(f"   Average R²: {avg_r2:.3f}")
        print(f"   Average MAE: {avg_mae:.2f}")
        print(f"   Best Stock: {best['Stock']} ({best['Stock_Name']})")
        print(f"      R²={best['R2_used']:.3f} ({best['Experiment']})")

if __name__ == "__main__":
    main()