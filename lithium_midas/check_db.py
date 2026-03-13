#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查数据库内容
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.database import DatabaseManager

db = DatabaseManager(db_path="lithium_volatility.db")

print("=" * 60)
print("检查数据库内容")
print("=" * 60)

price_df = db.get_price_data("LC.XSGE")
print(f"\n价格数据: {len(price_df)} 条")
if len(price_df) > 0:
    print(f"  时间范围: {price_df['timestamp'].min()} 到 {price_df['timestamp'].max()}")
    print(f"  前3条:")
    print(price_df.head(3))

rv_df = db.get_rv_measures()
print(f"\nRV数据: {len(rv_df)} 条")
if len(rv_df) > 0:
    print(f"  时间范围: {rv_df['date'].min()} 到 {rv_df['date'].max()}")
    print(f"  前3条:")
    print(rv_df.head(3))

perf_df = db.get_all_performance()
print(f"\n模型性能: {len(perf_df)} 条")
if len(perf_df) > 0:
    print(perf_df)

print("\n" + "=" * 60)
