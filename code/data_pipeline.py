"""
完整数据处理流程
从聚宽下载数据 -> 计算RV -> 保存到数据库

使用步骤:
1. pip install jqdatasdk
2. python data_pipeline.py
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import sys

# 导入自定义模块
from data_downloader import JQDataDownloader
from rv_measures import RealizedVolatilityMeasures
from jqdatasdk_config import DATA_CONFIG


class DataPipeline:
    """
    数据处理流程类
    整合数据下载、RV计算、数据库存储
    """
    
    def __init__(self):
        """初始化数据处理流程"""
        self.downloader = JQDataDownloader()
        self.data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        os.makedirs(self.data_dir, exist_ok=True)
        
    def run_full_pipeline(self, download_data=True, calculate_rv=True, 
                         frequency='5m'):
        """
        运行完整数据处理流程
        
        参数:
        download_data: 是否从聚宽下载数据
        calculate_rv: 是否计算RV
        frequency: 数据频率
        
        返回:
        dict: 处理结果
        """
        results = {}
        
        # 步骤1: 下载数据
        if download_data:
            print("\n" + "="*60)
            print("步骤1: 从聚宽下载数据")
            print("="*60)
            
            if not self.downloader.authenticate():
                print("登录失败，流程终止")
                return None
            
            # 下载碳酸锂期货数据
            df_price = self.downloader.download_lithium_futures(
                frequency=frequency,
                save_to_db=True,
                save_to_csv=True
            )
            
            if df_price is None:
                print("数据下载失败")
                return None
            
            results['price_data'] = df_price
        else:
            # 从CSV加载已有数据
            print("\n从本地加载已有数据...")
            csv_path = os.path.join(self.data_dir, 
                                   f"LC8888_GFEX_{frequency}.csv")
            if os.path.exists(csv_path):
                df_price = pd.read_csv(csv_path, index_col=0, parse_dates=True)
                results['price_data'] = df_price
            else:
                print(f"找不到文件: {csv_path}")
                return None
        
        # 步骤2: 计算已实现波动率
        if calculate_rv:
            print("\n" + "="*60)
            print("步骤2: 计算已实现波动率")
            print("="*60)
            
            rv_results = self.calculate_rv_measures(results['price_data'])
            results['rv_measures'] = rv_results
        
        # 步骤3: 生成数据摘要
        print("\n" + "="*60)
        print("步骤3: 数据摘要")
        print("="*60)
        self.generate_summary(results)
        
        return results
    
    def calculate_rv_measures(self, price_df):
        """
        计算各种RV测度
        
        参数:
        price_df: 价格数据DataFrame
        
        返回:
        DataFrame: RV测度
        """
        # 确保数据按时间排序
        price_df = price_df.sort_index()
        
        # 创建RV计算器
        rv_calc = RealizedVolatilityMeasures(price_df)
        
        # 计算所有RV测度
        print("计算RV测度...")
        rv_measures = rv_calc.get_all_measures()
        
        # 保存到CSV
        rv_csv_path = os.path.join(self.data_dir, 'rv_measures.csv')
        rv_measures.to_csv(rv_csv_path, encoding='utf-8-sig')
        print(f"RV测度已保存: {rv_csv_path}")
        
        # 保存到数据库
        self.downloader._save_to_database(rv_measures, 'rv_measures')
        
        return rv_measures
    
    def generate_summary(self, results):
        """生成数据摘要报告"""
        print("\n📊 数据处理摘要:")
        print("-" * 40)
        
        if 'price_data' in results:
            df = results['price_data']
            print(f"价格数据:")
            print(f"  时间范围: {df.index[0]} 至 {df.index[-1]}")
            print(f"  记录数: {len(df)}")
            print(f"  字段: {list(df.columns)}")
        
        if 'rv_measures' in results:
            rv = results['rv_measures']
            print(f"\nRV测度:")
            print(f"  记录数: {len(rv)}")
            print(f"  平均RV: {rv['RV'].mean():.6f}")
            print(f"  RV标准差: {rv['RV'].std():.6f}")
            if 'Jump' in rv.columns:
                print(f"  平均跳跃成分: {rv['Jump'].mean():.6f}")
        
        print("-" * 40)
    
    def get_data_for_modeling(self, start_date=None, end_date=None):
        """
        获取用于建模的数据
        
        参数:
        start_date: 开始日期
        end_date: 结束日期
        
        返回:
        DataFrame: 建模数据
        """
        # 从数据库查询数据
        sql = "SELECT * FROM rv_measures"
        if start_date and end_date:
            sql += f" WHERE date BETWEEN '{start_date}' AND '{end_date}'"
        
        df = self.downloader.query_data(sql)
        
        if len(df) == 0:
            print("数据库中没有数据，请先运行数据下载流程")
            return None
        
        return df


def main():
    """主函数"""
    print("="*60)
    print("碳酸锂期货数据处理流程")
    print("="*60)
    
    # 创建数据处理流程
    pipeline = DataPipeline()
    
    # 运行完整流程
    results = pipeline.run_full_pipeline(
        download_data=True,  # 设置为False如果已有数据
        calculate_rv=True,
        frequency='5m'
    )
    
    if results:
        print("\n" + "="*60)
        print("✅ 数据处理完成!")
        print("="*60)
        print(f"\n数据文件位置:")
        print(f"  CSV文件: {pipeline.data_dir}")
        print(f"  数据库: {pipeline.downloader.db_path}")
    else:
        print("\n❌ 数据处理失败")


if __name__ == "__main__":
    main()
