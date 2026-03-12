"""
聚宽数据下载模块
使用JQData SDK在本地获取碳酸锂期货数据

安装依赖:
pip install jqdatasdk

使用方法:
1. 确保已安装jqdatasdk: pip install jqdatasdk
2. 运行本脚本下载数据
3. 数据将保存到data/目录
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import sqlite3
import warnings
warnings.filterwarnings('ignore')

# 尝试导入jqdatasdk
try:
    from jqdatasdk import *
    JQDATA_AVAILABLE = True
except ImportError:
    JQDATA_AVAILABLE = False
    print("警告: jqdatasdk未安装。请运行: pip install jqdatasdk")

from jqdatasdk_config import JQDATA_ACCOUNT, DATA_CONFIG


class JQDataDownloader:
    """
    聚宽数据下载器
    用于在本地环境获取JQData数据
    """
    
    def __init__(self, username=None, password=None):
        """
        初始化下载器
        
        参数:
        username: 聚宽账号（手机号）
        password: 聚宽密码
        """
        self.username = username or JQDATA_ACCOUNT['username']
        self.password = password or JQDATA_ACCOUNT['password']
        self.is_authenticated = False
        
        # 创建数据目录
        self.data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        os.makedirs(self.data_dir, exist_ok=True)
        
        self.db_path = os.path.join(self.data_dir, 'lithium_futures.db')
        
    def authenticate(self):
        """
        登录聚宽数据平台
        
        返回:
        bool: 是否登录成功
        """
        if not JQDATA_AVAILABLE:
            print("错误: jqdatasdk未安装")
            return False
        
        try:
            auth(self.username, self.password)
            self.is_authenticated = True
            print(f"✅ 登录成功! 账号: {self.username}")
            
            # 显示账号信息
            self.show_account_info()
            return True
            
        except Exception as e:
            print(f"❌ 登录失败: {e}")
            return False
    
    def show_account_info(self):
        """显示账号信息和权限"""
        try:
            info = get_account_info()
            print("\n📊 账号信息:")
            print(f"   账号类型: {info.get('account_type', '未知')}")
            print(f"   有效期至: {info.get('expire_date', '未知')}")
            print(f"   每日流量限制: {info.get('daily_limit', '未知')}条")
            print(f"   历史数据范围: {info.get('data_range', '未知')}")
        except:
            pass
    
    def download_lithium_futures(self, symbol=None, start_date=None, 
                                  end_date=None, frequency='5m',
                                  save_to_db=True, save_to_csv=True):
        """
        下载碳酸锂期货数据
        
        参数:
        symbol: 合约代码，默认LC8888.GFEX（主力连续）
        start_date: 开始日期，默认2023-07-21
        end_date: 结束日期，默认今天
        frequency: 数据频率: '1m', '5m', '15m', '30m', '60m', '1d'
        save_to_db: 是否保存到SQLite数据库
        save_to_csv: 是否保存为CSV文件
        
        返回:
        DataFrame: 下载的数据
        """
        if not self.is_authenticated:
            print("请先调用authenticate()登录")
            return None
        
        # 设置参数
        symbol = symbol or DATA_CONFIG['symbol']
        start_date = start_date or DATA_CONFIG['start_date']
        end_date = end_date or datetime.today().strftime('%Y-%m-%d')
        
        print(f"\n📥 正在下载 {symbol} 数据...")
        print(f"   时间范围: {start_date} 至 {end_date}")
        print(f"   数据频率: {frequency}")
        
        try:
            # 使用get_price获取数据
            df = get_price(
                symbol,
                start_date=start_date,
                end_date=end_date,
                frequency=frequency,
                fields=['open', 'high', 'low', 'close', 'volume', 'open_interest'],
                skip_paused=True
            )
            
            if df is None or len(df) == 0:
                print("❌ 未获取到数据")
                return None
            
            print(f"✅ 成功下载 {len(df)} 条数据")
            
            # 添加元数据
            df['symbol'] = symbol
            df['frequency'] = frequency
            
            # 保存数据
            if save_to_csv:
                self._save_to_csv(df, symbol, frequency)
            
            if save_to_db:
                self._save_to_database(df, 'price_data')
            
            return df
            
        except Exception as e:
            print(f"❌ 下载失败: {e}")
            return None
    
    def download_multiple_symbols(self, symbols, **kwargs):
        """
        下载多个合约的数据
        
        参数:
        symbols: 合约代码列表
        **kwargs: 其他参数传递给download_lithium_futures
        
        返回:
        dict: {symbol: DataFrame}
        """
        results = {}
        for symbol in symbols:
            df = self.download_lithium_futures(symbol=symbol, **kwargs)
            if df is not None:
                results[symbol] = df
        return results
    
    def download_related_futures(self, save_to_db=True, save_to_csv=True):
        """
        下载相关期货数据（钴、镍）
        
        返回:
        dict: 各品种数据
        """
        symbols = {
            'cobalt': 'CO8888.XSGE',
            'nickel': 'NI8888.XSGE'
        }
        
        results = {}
        for name, symbol in symbols.items():
            print(f"\n📥 下载{name}期货数据...")
            df = self.download_lithium_futures(
                symbol=symbol,
                save_to_db=save_to_db,
                save_to_csv=save_to_csv
            )
            if df is not None:
                results[name] = df
        
        return results
    
    def _save_to_csv(self, df, symbol, frequency):
        """保存数据到CSV文件"""
        filename = f"{symbol.replace('.', '_')}_{frequency}.csv"
        filepath = os.path.join(self.data_dir, filename)
        
        df.to_csv(filepath, encoding='utf-8-sig')
        print(f"💾 CSV已保存: {filepath}")
    
    def _save_to_database(self, df, table_name):
        """保存数据到SQLite数据库"""
        conn = sqlite3.connect(self.db_path)
        
        # 将数据写入数据库
        df.to_sql(table_name, conn, if_exists='append', index=True)
        
        conn.close()
        print(f"💾 数据库已更新: {self.db_path}")
    
    def query_data(self, sql):
        """
        执行SQL查询
        
        参数:
        sql: SQL查询语句
        
        返回:
        DataFrame: 查询结果
        """
        conn = sqlite3.connect(self.db_path)
        result = pd.read_sql_query(sql, conn)
        conn.close()
        return result
    
    def get_data_summary(self):
        """获取数据摘要"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 获取所有表
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        
        print("\n📊 数据库摘要:")
        for table in tables:
            table_name = table[0]
            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            count = cursor.fetchone()[0]
            print(f"   {table_name}: {count}条记录")
        
        conn.close()


def main():
    """
    主函数：演示数据下载流程
    """
    print("="*60)
    print("聚宽数据下载工具")
    print("="*60)
    
    # 创建下载器
    downloader = JQDataDownloader()
    
    # 登录
    if not downloader.authenticate():
        print("\n登录失败，请检查：")
        print("1. 是否已安装jqdatasdk: pip install jqdatasdk")
        print("2. 账号密码是否正确")
        return
    
    # 下载碳酸锂期货数据
    print("\n" + "="*60)
    print("开始下载碳酸锂期货数据")
    print("="*60)
    
    # 下载5分钟数据
    df_5m = downloader.download_lithium_futures(
        frequency='5m',
        save_to_db=True,
        save_to_csv=True
    )
    
    if df_5m is not None:
        print("\n📈 数据预览:")
        print(df_5m.head())
        print(f"\n数据统计:")
        print(df_5m.describe())
    
    # 下载日度数据
    print("\n" + "="*60)
    print("开始下载日度数据")
    print("="*60)
    
    df_daily = downloader.download_lithium_futures(
        frequency='1d',
        save_to_db=True,
        save_to_csv=True
    )
    
    # 下载相关期货数据
    print("\n" + "="*60)
    print("开始下载相关期货数据")
    print("="*60)
    
    related_data = downloader.download_related_futures()
    
    # 显示数据摘要
    print("\n" + "="*60)
    print("数据下载完成")
    print("="*60)
    downloader.get_data_summary()
    
    print("\n✅ 所有数据已保存到data/目录")
    print(f"   数据库: {downloader.db_path}")


if __name__ == "__main__":
    main()
