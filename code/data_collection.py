"""
数据获取模块
用于从聚宽平台获取碳酸锂期货高频数据
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def get_lithium_futures_data(symbol='LC8888.GFEX', start_date='2023-07-21', 
                              end_date=None, frequency='5m'):
    """
    获取碳酸锂期货数据
    
    参数:
    symbol: 合约代码, 默认主力连续合约 LC8888.GFEX
    start_date: 开始日期, 默认2023-07-21(上市日)
    end_date: 结束日期, 默认今天
    frequency: 数据频率, 默认5分钟
    
    返回:
    DataFrame包含open, high, low, close, volume等字段
    """
    if end_date is None:
        end_date = datetime.today().strftime('%Y-%m-%d')
    
    try:
        # 聚宽平台数据获取
        df = get_price(symbol, 
                       start_date=start_date, 
                       end_date=end_date, 
                       frequency=frequency,
                       fields=['open', 'high', 'low', 'close', 'volume', 'open_interest'])
        return df
    except Exception as e:
        print(f"数据获取失败: {e}")
        return None


def calculate_realized_volatility(df, freq='5m'):
    """
    计算已实现波动率(RV)
    
    参数:
    df: 包含价格数据的DataFrame
    freq: 数据频率
    
    返回:
    日度已实现波动率序列
    """
    # 计算对数收益率
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # 删除缺失值
    df = df.dropna()
    
    # 按日期分组计算RV
    df['date'] = df.index.date
    
    rv = df.groupby('date')['log_return'].apply(
        lambda x: np.sum(x**2)
    )
    
    return rv


def calculate_rv_with_night_session(df):
    """
    考虑夜盘的已实现波动率计算
    中国期货市场夜盘: 21:00-23:00
    
    参数:
    df: 包含时间戳的价格数据
    
    返回:
    区分夜盘和日盘的RV
    """
    df['time'] = df.index.time
    df['date'] = df.index.date
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # 区分夜盘和日盘
    # 夜盘: 21:00-23:00
    night_mask = (df['time'] >= pd.Timestamp('21:00').time()) & \
                 (df['time'] <= pd.Timestamp('23:00').time())
    
    df['session'] = 'day'
    df.loc[night_mask, 'session'] = 'night'
    
    # 计算日度RV分解
    results = []
    for date in df['date'].unique():
        day_data = df[df['date'] == date]
        
        rv_day = np.sum(day_data[day_data['session'] == 'day']['log_return']**2)
        rv_night = np.sum(day_data[day_data['session'] == 'night']['log_return']**2)
        rv_total = rv_day + rv_night
        
        results.append({
            'date': date,
            'rv_total': rv_total,
            'rv_day': rv_day,
            'rv_night': rv_night
        })
    
    return pd.DataFrame(results).set_index('date')


def get_main_contract_data(start_date='2023-07-21', end_date=None):
    """
    获取主力合约数据并处理换月跳空
    
    参数:
    start_date: 开始日期
    end_date: 结束日期
    
    返回:
    连续合约数据
    """
    # 碳酸锂期货合约月份: 1-12月
    # 主力合约通常是最近月份
    
    if end_date is None:
        end_date = datetime.today().strftime('%Y-%m-%d')
    
    all_data = []
    current_date = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    
    while current_date <= end:
        # 确定当前主力合约
        year = current_date.year
        month = current_date.month
        contract_code = f"LC{year%100}{month:02d}.GFEX"
        
        try:
            df = get_price(contract_code, 
                          start_date=current_date.strftime('%Y-%m-%d'),
                          end_date=(current_date + pd.Timedelta(days=30)).strftime('%Y-%m-%d'),
                          frequency='5m',
                          fields=['open', 'high', 'low', 'close', 'volume'])
            if len(df) > 0:
                df['contract'] = contract_code
                all_data.append(df)
        except:
            pass
        
        current_date += pd.Timedelta(days=30)
    
    if all_data:
        return pd.concat(all_data)
    return None


if __name__ == "__main__":
    # 测试数据获取
    print("开始获取碳酸锂期货数据...")
    
    # 获取主力合约数据
    data = get_lithium_futures_data()
    
    if data is not None:
        print(f"数据获取成功, 共{len(data)}条记录")
        print(data.head())
        
        # 计算已实现波动率
        rv = calculate_realized_volatility(data)
        print("\n已实现波动率:")
        print(rv.head())
    else:
        print("数据获取失败")
