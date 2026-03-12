"""
处理真实数据：计算已实现波动率
"""

import pandas as pd
import numpy as np
import sys
import os

# 添加code目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'code'))

from rv_measures import RealizedVolatilityMeasures

print("="*60)
print("处理真实数据 - 计算已实现波动率")
print("="*60)

# 读取5分钟数据
print("\n1. 读取5分钟高频数据...")
df_5m = pd.read_csv('lithium_5min_data.csv', index_col=0, parse_dates=True)
print(f"   数据条数: {len(df_5m)}")
print(f"   时间范围: {df_5m.index[0]} 至 {df_5m.index[-1]}")

# 计算已实现波动率
print("\n2. 计算已实现波动率...")
rv_calc = RealizedVolatilityMeasures(df_5m)

# 计算所有RV测度
rv_measures = rv_calc.get_all_measures()

print(f"   计算完成，共 {len(rv_measures)} 天")
print("\n   RV测度预览:")
print(rv_measures.head())

print("\n   RV统计信息:")
print(rv_measures.describe())

# 保存结果
print("\n3. 保存结果...")
rv_measures.to_csv('rv_measures_real.csv', encoding='utf-8-sig')
print("   ✅ RV测度已保存到 rv_measures_real.csv")

# 显示详细信息
print("\n" + "="*60)
print("数据摘要")
print("="*60)
print(f"\n价格数据:")
print(f"  最新收盘价: {df_5m['close'].iloc[-1]:.2f}")
print(f"  最高价: {df_5m['high'].max():.2f}")
print(f"  最低价: {df_5m['low'].min():.2f}")
print(f"  平均成交量: {df_5m['volume'].mean():.0f}")

print(f"\n已实现波动率:")
print(f"  最新RV: {rv_measures['RV'].iloc[-1]:.6f}")
print(f"  平均RV: {rv_measures['RV'].mean():.6f}")
print(f"  RV标准差: {rv_measures['RV'].std():.6f}")
if 'Jump' in rv_measures.columns:
    print(f"  平均跳跃成分: {rv_measures['Jump'].mean():.6f}")
    print(f"  跳跃占比: {(rv_measures['Jump'] / rv_measures['RV']).mean()*100:.2f}%")

print("\n" + "="*60)
print("✅ 数据处理完成!")
print("="*60)
