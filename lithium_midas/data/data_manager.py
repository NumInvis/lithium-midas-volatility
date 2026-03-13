import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List, Tuple
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.database import DatabaseManager, PriceData, RVMeasure


class DataManager:
    def __init__(self, db_path: str = "lithium_volatility.db"):
        self.db = DatabaseManager(db_path)
        self.jq_auth = False

    def init_jqdata(self, username: str, password: str) -> bool:
        try:
            import jqdatasdk as jq
            jq.auth(username, password)
            self.jq_auth = True
            return True
        except Exception as e:
            print(f"聚宽认证失败: {e}")
            return False

    def fetch_high_frequency_data(
        self,
        symbol: str = "LC.XSGE",
        start_date: str = "2023-07-21",
        end_date: Optional[str] = None,
        frequency: str = "15m",
        use_cache: bool = True
    ) -> pd.DataFrame:
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        
        if use_cache:
            cached_data = self.db.get_price_data(symbol, start_date, end_date)
            if not cached_data.empty:
                print(f"从数据库加载 {len(cached_data)} 条价格数据")
                return cached_data
        
        if not self.jq_auth:
            raise RuntimeError("未进行聚宽认证，请提供有效的聚宽账号和密码")
        
        import jqdatasdk as jq
        
        print(f"从聚宽获取 {symbol} {frequency} 数据...")
        
        try:
            df = jq.get_price(
                security=symbol,
                start_date=start_date,
                end_date=end_date,
                frequency=frequency,
                fields=['open', 'high', 'low', 'close', 'volume'],
                skip_paused=False,
                fq='pre'
            )
            
            if df is None or df.empty:
                raise RuntimeError(f"从聚宽未获取到数据，请检查日期范围和标的代码: {symbol}")
            
            df = df.reset_index()
            df.rename(columns={'index': 'timestamp'}, inplace=True)
            df['symbol'] = symbol
            df['frequency'] = frequency
            
            price_data_list = []
            for _, row in df.iterrows():
                price_data = PriceData(
                    symbol=row['symbol'],
                    timestamp=row['timestamp'].strftime("%Y-%m-%d %H:%M:%S"),
                    open=float(row['open']) if pd.notna(row['open']) else 0.0,
                    high=float(row['high']) if pd.notna(row['high']) else 0.0,
                    low=float(row['low']) if pd.notna(row['low']) else 0.0,
                    close=float(row['close']) if pd.notna(row['close']) else 0.0,
                    volume=float(row['volume']) if pd.notna(row['volume']) else 0.0,
                    frequency=row['frequency']
                )
                price_data_list.append(price_data)
            
            self.db.save_price_data_batch(price_data_list)
            print(f"保存 {len(price_data_list)} 条价格数据到数据库")
            
            return df
            
        except Exception as e:
            raise RuntimeError(f"获取聚宽数据失败: {str(e)}") from e

    def calculate_realized_volatility(
        self,
        price_df: pd.DataFrame,
        use_cache: bool = True
    ) -> pd.DataFrame:
        if use_cache:
            cached_rv = self.db.get_rv_measures()
            if not cached_rv.empty:
                print(f"从数据库加载 {len(cached_rv)} 条RV数据")
                return cached_rv
        
        print("计算已实现波动率...")
        
        if 'timestamp' in price_df.columns:
            price_df['date'] = pd.to_datetime(price_df['timestamp']).dt.date
        else:
            price_df = price_df.reset_index()
            price_df['date'] = pd.to_datetime(price_df['index']).dt.date
        
        daily_rv = []
        
        for date, group in price_df.groupby('date'):
            group = group.sort_values('timestamp') if 'timestamp' in group.columns else group.sort_index()
            
            if 'close' in group.columns:
                returns = np.log(group['close'] / group['close'].shift(1)).dropna()
            else:
                returns = np.log(group['close'] / group['close'].shift(1)).dropna()
            
            rv = np.sum(returns ** 2)
            
            pos_returns = returns[returns > 0]
            neg_returns = returns[returns < 0]
            rv_pos = np.sum(pos_returns ** 2) if len(pos_returns) > 0 else 0
            rv_neg = np.sum(neg_returns ** 2) if len(neg_returns) > 0 else 0
            
            n = len(returns)
            if n >= 2:
                abs_returns = np.abs(returns)
                bv = (np.pi / 2) * np.sum(abs_returns[:-1] * abs_returns[1:])
            else:
                bv = 0
            
            jump = max(rv - bv, 0)
            
            daily_rv.append({
                'date': date,
                'rv': rv,
                'rv_pos': rv_pos,
                'rv_neg': rv_neg,
                'bv': bv,
                'jump': jump
            })
        
        rv_df = pd.DataFrame(daily_rv)
        rv_df = rv_df.sort_values('date').reset_index(drop=True)
        
        rv_df['rv_week'] = rv_df['rv'].rolling(window=5, min_periods=1).mean()
        rv_df['rv_month'] = rv_df['rv'].rolling(window=22, min_periods=1).mean()
        
        rv_df['date'] = pd.to_datetime(rv_df['date'])
        
        rv_measures_list = []
        for _, row in rv_df.iterrows():
            rv_measure = RVMeasure(
                date=row['date'].strftime("%Y-%m-%d"),
                rv=float(row['rv']) if pd.notna(row['rv']) else 0.0,
                rv_pos=float(row['rv_pos']) if pd.notna(row['rv_pos']) else 0.0,
                rv_neg=float(row['rv_neg']) if pd.notna(row['rv_neg']) else 0.0,
                bv=float(row['bv']) if pd.notna(row['bv']) else 0.0,
                jump=float(row['jump']) if pd.notna(row['jump']) else 0.0,
                rv_week=float(row['rv_week']) if pd.notna(row['rv_week']) else 0.0,
                rv_month=float(row['rv_month']) if pd.notna(row['rv_month']) else 0.0
            )
            rv_measures_list.append(rv_measure)
        
        self.db.save_rv_measures_batch(rv_measures_list)
        print(f"保存 {len(rv_measures_list)} 条RV数据到数据库")
        
        return rv_df

    def prepare_features(self, rv_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        df = rv_df.copy()
        
        df['rv_lag1'] = df['rv'].shift(1)
        df['rv_lag2'] = df['rv'].shift(2)
        df['rv_lag3'] = df['rv'].shift(3)
        
        df['log_rv'] = np.log(df['rv'] + 1e-10)
        df['log_rv_lag1'] = df['log_rv'].shift(1)
        df['log_rv_week'] = np.log(df['rv_week'] + 1e-10)
        df['log_rv_month'] = np.log(df['rv_month'] + 1e-10)
        
        df['target'] = df['rv'].shift(-1)
        df['log_target'] = df['log_rv'].shift(-1)
        
        df = df.dropna()
        
        feature_cols = [
            'rv_lag1', 'rv_lag2', 'rv_lag3',
            'rv_week', 'rv_month',
            'log_rv_lag1', 'log_rv_week', 'log_rv_month',
            'rv_pos', 'rv_neg', 'bv', 'jump'
        ]
        
        available_features = [col for col in feature_cols if col in df.columns]
        
        X = df[available_features]
        y = df['target']
        
        return X, y

    def get_full_dataset(
        self,
        symbol: str = "LC.XSGE",
        start_date: str = "2023-07-21",
        end_date: Optional[str] = None,
        frequency: str = "15m",
        jq_username: Optional[str] = None,
        jq_password: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
        if jq_username and jq_password:
            self.init_jqdata(jq_username, jq_password)
        
        price_df = self.fetch_high_frequency_data(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            frequency=frequency
        )
        
        rv_df = self.calculate_realized_volatility(price_df)
        
        X, y = self.prepare_features(rv_df)
        
        return price_df, rv_df, X, y
