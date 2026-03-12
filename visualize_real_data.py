"""
可视化真实数据
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# 添加code目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'code'))

from visualization import VolatilityVisualizer

print("="*60)
print("可视化真实数据")
print("="*60)

# 读取数据
print("\n1. 读取数据...")
df_5m = pd.read_csv('lithium_5min_data.csv', index_col=0, parse_dates=True)
rv_measures = pd.read_csv('rv_measures_real.csv', index_col=0, parse_dates=True)

print(f"   价格数据: {len(df_5m)} 条")
print(f"   RV测度: {len(rv_measures)} 天")

# 创建可视化器
viz = VolatilityVisualizer()

# 创建输出目录
output_dir = 'figures_real'
os.makedirs(output_dir, exist_ok=True)

print("\n2. 生成图表...")

# 图1: RV时间序列
print("   生成RV时间序列图...")
fig1, ax1 = viz.plot_rv_series(rv_measures['RV'], 
                                title='碳酸锂期货已实现波动率 (2025年3月)',
                                save_path=f'{output_dir}/01_rv_series.png')

# 图2: RV分解
print("   生成RV分解图...")
fig2, ax2 = viz.plot_rv_decomposition(rv_measures,
                                       save_path=f'{output_dir}/02_rv_decomposition.png')

# 图3: 价格走势
print("   生成价格走势图...")
fig3, ax3 = plt.subplots(figsize=(12, 6))
ax3.plot(df_5m.index, df_5m['close'], color='#1f77b4', linewidth=1)
ax3.set_xlabel('时间', fontsize=12)
ax3.set_ylabel('收盘价', fontsize=12)
ax3.set_title('碳酸锂期货价格走势 (2025年3月)', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{output_dir}/03_price_trend.png', dpi=300, bbox_inches='tight')
plt.close()

# 图4: RV与价格对比
print("   生成RV与价格对比图...")
fig4, (ax4a, ax4b) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# 日度价格
daily_price = df_5m['close'].resample('D').last()
ax4a.plot(daily_price.index, daily_price.values, color='#2ca02c', linewidth=2)
ax4a.set_ylabel('收盘价', fontsize=11)
ax4a.set_title('碳酸锂期货价格与波动率对比', fontsize=14, fontweight='bold')
ax4a.grid(True, alpha=0.3)

ax4b.bar(rv_measures.index, rv_measures['RV'], color='#d62728', alpha=0.7)
ax4b.set_ylabel('已实现波动率', fontsize=11)
ax4b.set_xlabel('日期', fontsize=11)
ax4b.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{output_dir}/04_price_vs_rv.png', dpi=300, bbox_inches='tight')
plt.close()

# 图5: 正负半方差
print("   生成正负半方差图...")
fig5, ax5 = plt.subplots(figsize=(10, 6))
x = np.arange(len(rv_measures))
width = 0.35

ax5.bar(x - width/2, rv_measures['RV_Pos'], width, label='正半方差', color='green', alpha=0.7)
ax5.bar(x + width/2, rv_measures['RV_Neg'], width, label='负半方差', color='red', alpha=0.7)

ax5.set_xlabel('日期', fontsize=11)
ax5.set_ylabel('半方差', fontsize=11)
ax5.set_title('已实现半方差分解', fontsize=14, fontweight='bold')
ax5.set_xticks(x)
ax5.set_xticklabels([d.strftime('%m-%d') for d in rv_measures.index], rotation=45)
ax5.legend()
ax5.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(f'{output_dir}/05_semivariance.png', dpi=300, bbox_inches='tight')
plt.close()

# 图6: 跳跃成分
print("   生成跳跃成分图...")
fig6, ax6 = plt.subplots(figsize=(10, 6))

jump_ratio = rv_measures['Jump'] / rv_measures['RV'] * 100
ax6.bar(rv_measures.index, jump_ratio, color='orange', alpha=0.7)
ax6.axhline(y=jump_ratio.mean(), color='red', linestyle='--', 
           label=f'平均值: {jump_ratio.mean():.2f}%')

ax6.set_xlabel('日期', fontsize=11)
ax6.set_ylabel('跳跃占比 (%)', fontsize=11)
ax6.set_title('跳跃成分占比', fontsize=14, fontweight='bold')
ax6.legend()
ax6.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(f'{output_dir}/06_jump_ratio.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"\n" + "="*60)
print(f"✅ 所有图表已生成，保存到 {output_dir}/ 目录")
print("="*60)

# 生成数据摘要报告
print("\n3. 生成数据摘要报告...")
report = f"""
{'='*60}
碳酸锂期货数据分析报告
{'='*60}

1. 数据概况
   分析期间: {df_5m.index[0].strftime('%Y-%m-%d')} 至 {df_5m.index[-1].strftime('%Y-%m-%d')}
   价格数据: {len(df_5m)} 条5分钟数据
   RV测度: {len(rv_measures)} 个交易日

2. 价格统计
   最新收盘价: {df_5m['close'].iloc[-1]:.2f} 元/吨
   期间最高价: {df_5m['high'].max():.2f} 元/吨
   期间最低价: {df_5m['low'].min():.2f} 元/吨
   价格波动幅度: {((df_5m['high'].max() - df_5m['low'].min()) / df_5m['low'].min() * 100):.2f}%
   平均成交量: {df_5m['volume'].mean():.0f} 手
   平均持仓量: {df_5m['open_interest'].mean():.0f} 手

3. 波动率统计
   平均RV: {rv_measures['RV'].mean()*100:.4f}%
   RV标准差: {rv_measures['RV'].std()*100:.4f}%
   最大RV: {rv_measures['RV'].max()*100:.4f}% ({rv_measures['RV'].idxmax().strftime('%Y-%m-%d')})
   最小RV: {rv_measures['RV'].min()*100:.4f}% ({rv_measures['RV'].idxmin().strftime('%Y-%m-%d')})
   
4. 跳跃成分分析
   平均跳跃占比: {(rv_measures['Jump'] / rv_measures['RV']).mean()*100:.2f}%
   跳跃天数: {(rv_measures['Jump'] > 0).sum()} / {len(rv_measures)}
   
5. 非对称性分析
   平均正半方差: {rv_measures['RV_Pos'].mean()*100:.4f}%
   平均负半方差: {rv_measures['RV_Neg'].mean()*100:.4f}%
   平均RS比率: {rv_measures['RS_Ratio'].mean():.4f}

{'='*60}
"""

with open(f'{output_dir}/data_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print(report)
print(f"\n报告已保存到 {output_dir}/data_report.txt")
