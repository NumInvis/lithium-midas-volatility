"""
测试聚宽数据连接
"""

from jqdatasdk import *
import pandas as pd

# 账号信息
username = '15171587952'
password = 'Lymqxynwgx1'

print("正在登录聚宽...")
try:
    auth(username, password)
    print("✅ 登录成功!")
    
    # 获取账号信息
    info = get_account_info()
    print(f"\n账号信息:")
    print(f"  账号类型: {info}")
    
    # 尝试获取碳酸锂期货数据（使用账号允许的时间范围）
    print("\n正在获取碳酸锂期货数据...")
    print("注意：试用账号只能获取2024-12-02之后的数据")
    
    df = get_price('LC8888.GFEX', 
                   start_date='2024-12-02', 
                   end_date='2025-03-12',  # 到今天
                   frequency='1d',
                   fields=['open', 'high', 'low', 'close', 'volume', 'open_interest'])
    
    if df is not None and len(df) > 0:
        print(f"✅ 成功获取 {len(df)} 条日度数据")
        print("\n数据预览:")
        print(df.head(10))
        print("\n数据统计:")
        print(df.describe())
        
        # 保存到CSV
        df.to_csv('lithium_daily_data.csv', encoding='utf-8-sig')
        print("\n✅ 日度数据已保存到 lithium_daily_data.csv")
        
        # 尝试获取5分钟数据
        print("\n正在获取5分钟高频数据（最近10天）...")
        df_5m = get_price('LC8888.GFEX',
                         start_date='2025-03-01',
                         end_date='2025-03-12',
                         frequency='5m',
                         fields=['open', 'high', 'low', 'close', 'volume', 'open_interest'])
        
        if df_5m is not None and len(df_5m) > 0:
            print(f"✅ 成功获取 {len(df_5m)} 条5分钟数据")
            print("\n5分钟数据预览:")
            print(df_5m.head())
            
            # 保存到CSV
            df_5m.to_csv('lithium_5min_data.csv', encoding='utf-8-sig')
            print("\n✅ 5分钟数据已保存到 lithium_5min_data.csv")
        else:
            print("❌ 未获取到5分钟数据")
    else:
        print("❌ 未获取到数据")
        
except Exception as e:
    print(f"❌ 错误: {e}")
    import traceback
    traceback.print_exc()
