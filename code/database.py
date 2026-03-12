"""
数据库操作模块
基于SQLite的碳酸锂期货波动率预测数据库管理
"""

import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
import json
import hashlib
from pathlib import Path


class VolatilityDatabase:
    """
    波动率预测数据库管理类
    """
    
    def __init__(self, db_path='lithium_volatility.db'):
        """
        初始化数据库连接
        
        参数:
        db_path: 数据库文件路径
        """
        self.db_path = db_path
        self.conn = None
        self.cursor = None
        self.connect()
        self.init_tables()
        
    def connect(self):
        """建立数据库连接"""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.cursor = self.conn.cursor()
        
    def close(self):
        """关闭数据库连接"""
        if self.conn:
            self.conn.close()
            
    def init_tables(self):
        """初始化数据表"""
        # 读取SQL文件
        schema_path = Path(__file__).parent / 'database_schema.sql'
        if schema_path.exists():
            with open(schema_path, 'r', encoding='utf-8') as f:
                sql_script = f.read()
            self.cursor.executescript(sql_script)
            self.conn.commit()
            
    def insert_price_data(self, df, symbol='LC8888.GFEX'):
        """
        插入价格数据
        
        参数:
        df: DataFrame包含价格数据
        symbol: 合约代码
        """
        df = df.copy()
        df['symbol'] = symbol
        
        # 确保列存在
        required_cols = ['open', 'high', 'low', 'close', 'volume', 'open_interest']
        for col in required_cols:
            if col not in df.columns:
                df[col] = None
                
        # 插入数据
        for idx, row in df.iterrows():
            try:
                self.cursor.execute("""
                    INSERT OR REPLACE INTO price_data 
                    (symbol, timestamp, open, high, low, close, volume, open_interest, session)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    symbol, idx, row.get('open'), row.get('high'), 
                    row.get('low'), row.get('close'), 
                    row.get('volume'), row.get('open_interest'),
                    row.get('session', 'day')
                ))
            except Exception as e:
                print(f"插入数据失败 {idx}: {e}")
                
        self.conn.commit()
        
    def insert_rv_measures(self, df, symbol='LC8888.GFEX'):
        """
        插入已实现波动率测度
        
        参数:
        df: DataFrame包含RV测度
        symbol: 合约代码
        """
        for idx, row in df.iterrows():
            try:
                self.cursor.execute("""
                    INSERT OR REPLACE INTO rv_measures 
                    (date, symbol, rv, rv_log, rv_sqrt, rv_pos, rv_neg, rs_ratio,
                     bv, jump, jump_significant, jump_ratio, rv_kernel, rv_tsrv)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    idx, symbol,
                    row.get('RV'), row.get('RV_log'), row.get('RV_sqrt'),
                    row.get('RV_Positive'), row.get('RV_Negative'), row.get('RS_Ratio'),
                    row.get('BV'), row.get('Jump'), row.get('Jump_Significant'),
                    row.get('Jump_Ratio'), row.get('RK'), row.get('TSRV')
                ))
            except Exception as e:
                print(f"插入RV数据失败 {idx}: {e}")
                
        self.conn.commit()
        
    def insert_external_factors(self, df):
        """
        插入外部因子数据
        
        参数:
        df: DataFrame包含外部因子
        """
        for idx, row in df.iterrows():
            try:
                self.cursor.execute("""
                    INSERT OR REPLACE INTO external_factors 
                    (date, lithium_spot_price, lithium_hydroxide_price, cobalt_price, nickel_price,
                     ev_sales, battery_installation, lithium_production, lithium_import, spodumene_price,
                     m2_growth, pmi, industrial_added_value, exchange_rate, sh300_volatility,
                     baidu_index, futures_oi_change)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    idx,
                    row.get('lithium_spot_price'), row.get('lithium_hydroxide_price'),
                    row.get('cobalt_price'), row.get('nickel_price'),
                    row.get('ev_sales'), row.get('battery_installation'),
                    row.get('lithium_production'), row.get('lithium_import'),
                    row.get('spodumene_price'), row.get('m2_growth'), row.get('pmi'),
                    row.get('industrial_added_value'), row.get('exchange_rate'),
                    row.get('sh300_volatility'), row.get('baidu_index'),
                    row.get('futures_oi_change')
                ))
            except Exception as e:
                print(f"插入因子数据失败 {idx}: {e}")
                
        self.conn.commit()
        
    def insert_prediction(self, model_name, date, symbol, predicted_rv, actual_rv=None,
                         pred_lower_95=None, pred_upper_95=None,
                         train_start=None, train_end=None):
        """
        插入预测结果
        """
        # 获取模型ID
        self.cursor.execute("SELECT id FROM models WHERE model_name = ?", (model_name,))
        result = self.cursor.fetchone()
        if not result:
            print(f"模型 {model_name} 不存在")
            return
        model_id = result['id']
        
        try:
            self.cursor.execute("""
                INSERT OR REPLACE INTO predictions 
                (model_id, date, symbol, predicted_rv, actual_rv, 
                 pred_lower_95, pred_upper_95, train_start_date, train_end_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (model_id, date, symbol, predicted_rv, actual_rv,
                  pred_lower_95, pred_upper_95, train_start, train_end))
            self.conn.commit()
        except Exception as e:
            print(f"插入预测失败: {e}")
            
    def insert_model_performance(self, model_name, evaluation_date, metrics):
        """
        插入模型性能评估
        
        参数:
        model_name: 模型名称
        evaluation_date: 评估日期
        metrics: 字典包含各项评估指标
        """
        # 获取模型ID
        self.cursor.execute("SELECT id FROM models WHERE model_name = ?", (model_name,))
        result = self.cursor.fetchone()
        if not result:
            print(f"模型 {model_name} 不存在")
            return
        model_id = result['id']
        
        try:
            self.cursor.execute("""
                INSERT OR REPLACE INTO model_performance 
                (model_id, evaluation_date, start_date, end_date, rmse, mae, mse, qlike,
                 r2_oos, cw_stat, cw_pvalue, directional_accuracy, pt_stat)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (model_id, evaluation_date,
                  metrics.get('start_date'), metrics.get('end_date'),
                  metrics.get('rmse'), metrics.get('mae'), metrics.get('mse'),
                  metrics.get('qlike'), metrics.get('r2_oos'), metrics.get('cw_stat'),
                  metrics.get('cw_pvalue'), metrics.get('directional_accuracy'),
                  metrics.get('pt_stat')))
            self.conn.commit()
        except Exception as e:
            print(f"插入性能评估失败: {e}")
            
    def insert_feature_importance(self, model_name, feature_name, shap_mean, 
                                   shap_std=None, importance_rank=None, date=None):
        """
        插入特征重要性 (SHAP值)
        """
        # 获取模型ID
        self.cursor.execute("SELECT id FROM models WHERE model_name = ?", (model_name,))
        result = self.cursor.fetchone()
        if not result:
            print(f"模型 {model_name} 不存在")
            return
        model_id = result['id']
        
        try:
            self.cursor.execute("""
                INSERT OR REPLACE INTO feature_importance 
                (model_id, feature_name, date, shap_mean, shap_std, importance_rank)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (model_id, feature_name, date, shap_mean, shap_std, importance_rank))
            self.conn.commit()
        except Exception as e:
            print(f"插入特征重要性失败: {e}")
            
    def get_price_data(self, symbol='LC8888.GFEX', start_date=None, end_date=None):
        """
        获取价格数据
        """
        query = "SELECT * FROM price_data WHERE symbol = ?"
