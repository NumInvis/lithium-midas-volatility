"""
已实现波动率测度模块
包含各种RV计算方法：标准RV、正负半方差、跳跃成分等
"""

import pandas as pd
import numpy as np
from scipy import stats


class RealizedVolatilityMeasures:
    """
    已实现波动率测度类
    实现文献中提到的各种RV计算方法
    """
    
    def __init__(self, df):
        """
        初始化
        
        参数:
        df: DataFrame, 包含高频价格数据, 需有'close'列
        """
        self.df = df.copy()
        self.df['log_return'] = np.log(self.df['close'] / self.df['close'].shift(1))
        self.df = self.df.dropna()
        
    def standard_rv(self):
        """
        标准已实现波动率
        Andersen and Bollerslev (1998)
        
        RV_t = sum(r_{t,j}^2)
        
        返回:
        日度RV序列
        """
        self.df['date'] = self.df.index.date
        rv = self.df.groupby('date')['log_return'].apply(
            lambda x: np.sum(x**2)
        )
        return rv
    
    def bipower_variation(self):
        """
        双幂变差 (Bipower Variation)
        Barndorff-Nielsen and Shephard (2004)
        
        BV_t = (pi/2) * sum(|r_{t,j}| * |r_{t,j-1}|)
        
        用于检测跳跃成分
        """
        self.df['abs_return'] = np.abs(self.df['log_return'])
        self.df['abs_return_lag'] = self.df['abs_return'].shift(1)
        self.df['bv_component'] = (np.pi / 2) * self.df['abs_return'] * self.df['abs_return_lag']
        
        self.df['date'] = self.df.index.date
        bv = self.df.groupby('date')['bv_component'].apply(
            lambda x: np.sum(x.dropna())
        )
        return bv
    
    def detect_jumps(self, alpha=0.999):
        """
        跳跃成分检测
        
        参数:
        alpha: 置信水平, 默认0.999
        
        返回:
        DataFrame包含RV, BV, Jump成分
        """
        rv = self.standard_rv()
        bv = self.bipower_variation()
        
        # 计算跳跃成分
        jump = np.maximum(rv - bv, 0)
        
        # 统计检验 (Barndorff-Nielsen and Shephard检验)
        # 计算Z统计量
        self.df['date'] = self.df.index.date
        n = self.df.groupby('date').size()  # 每日观测数
        
        # 跳跃显著性检验
        z_stat = (rv - bv) / rv * np.sqrt(n)
        critical_value = stats.norm.ppf(alpha)
        
        jump_significant = (z_stat > critical_value).astype(int)
        
        result = pd.DataFrame({
            'RV': rv,
            'BV': bv,
            'Jump': jump,
            'Jump_Significant': jump_significant,
            'Continuous': bv,
            'Jump_Ratio': jump / rv
        })
        
        return result
    
    def realized_semivariance(self):
        """
        已实现半方差
        Barndorff-Nielsen et al. (2008)
        
        RV_t^+ = sum(r_{t,j}^2 * I(r_{t,j} > 0))
        RV_t^- = sum(r_{t,j}^2 * I(r_{t,j} < 0))
        
        返回:
        DataFrame包含正负半方差
        """
        self.df['date'] = self.df.index.date
        
        # 正半方差
        rv_pos = self.df[self.df['log_return'] > 0].groupby('date')['log_return'].apply(
            lambda x: np.sum(x**2)
        )
        
        # 负半方差
        rv_neg = self.df[self.df['log_return'] < 0].groupby('date')['log_return'].apply(
            lambda x: np.sum(x**2)
        )
        
        # 合并结果
        result = pd.DataFrame({
            'RV_Positive': rv_pos,
            'RV_Negative': rv_neg
        }).fillna(0)
        
        result['RV_Total'] = result['RV_Positive'] + result['RV_Negative']
        result['RS_Ratio'] = result['RV_Positive'] / result['RV_Negative']
        
        return result
    
    def realized_kernel(self, kernel_type='bartlett', bandwidth=None):
        """
        已实现核估计
        Barndorff-Nielsen et al. (2008)
        
        用于处理市场微观结构噪声
        
        参数:
        kernel_type: 核函数类型 ('bartlett', 'parzen', 'tukey-hanning')
        bandwidth: 带宽, 默认自动选择
        """
        if bandwidth is None:
            # 自动选择带宽
            n = len(self.df)
            bandwidth = int(np.power(n, 0.6))
        
        self.df['date'] = self.df.index.date
        
        results = []
        for date in self.df['date'].unique():
            day_returns = self.df[self.df['date'] == date]['log_return'].values
            n = len(day_returns)
            
            if n < bandwidth:
                continue
            
            # 计算自协方差
            gamma = []
            for h in range(bandwidth):
                if h == 0:
                    gamma_h = np.sum(day_returns**2)
                else:
                    gamma_h = np.sum(day_returns[:-h] * day_returns[h:])
                gamma.append(gamma_h)
            
            # 应用核权重
            if kernel_type == 'bartlett':
                weights = 1 - np.arange(bandwidth) / bandwidth
            elif kernel_type == 'parzen':
                h = np.arange(bandwidth) / bandwidth
                weights = np.where(h <= 0.5, 
                                  1 - 6*h**2 + 6*h**3,
                                  2*(1-h)**3)
            else:  # tukey-hanning
                h = np.arange(bandwidth) / bandwidth
                weights = (1 + np.cos(np.pi * h)) / 2
            
            rk = gamma[0] + 2 * np.sum(weights[1:] * np.array(gamma[1:]))
            results.append({'date': date, 'RK': rk})
        
        return pd.DataFrame(results).set_index('date')['RK']
    
    def two_scale_rv(self, K=None):
        """
        两尺度已实现波动率
        Zhang et al. (2005)
        
        用于处理微观结构噪声
        
        参数:
        K: 稀疏采样频率, 默认自动选择
        """
        if K is None:
            # 自动选择K
            n = len(self.df)
            K = int(np.sqrt(n))
        
        self.df['date'] = self.df.index.date
        
        results = []
        for date in self.df['date'].unique():
            day_data = self.df[self.df['date'] == date]
            n = len(day_data)
            
            if n < K:
                continue
            
            returns = day_data['log_return'].values
            
            # 细尺度RV (全部数据)
            rv_fine = np.sum(returns**2)
            
            # 粗尺度RV (每K个采样)
            rv_coarse = 0
            for k in range(K):
                subsample = returns[k::K]
                if len(subsample) > 1:
                    log_prices = np.cumsum(np.insert(subsample, 0, 0))
                    rv_coarse += np.sum(np.diff(log_prices)**2)
            
            rv_coarse = rv_coarse / K
            
            # 两尺度估计
            tsrv = rv_coarse - (n - K + 1) / (n * K) * rv_fine
            
            results.append({'date': date, 'TSRV': max(tsrv, 0)})
        
        return pd.DataFrame(results).set_index('date')['TSRV']
    
    def get_all_measures(self):
        """
        获取所有波动率测度
        
        返回:
        DataFrame包含所有RV测度
        """
        rv = self.standard_rv()
        jump_result = self.detect_jumps()
        rs = self.realized_semivariance()
        
        # 合并所有结果
        result = pd.DataFrame({
            'RV': rv,
            'BV': jump_result['BV'],
            'Jump': jump_result['Jump'],
            'Jump_Significant': jump_result['Jump_Significant'],
            'RV_Pos': rs['RV_Positive'],
            'RV_Neg': rs['RV_Negative'],
            'RS_Ratio': rs['RS_Ratio']
        })
        
        return result


if __name__ == "__main__":
    # 测试代码
    print("RV测度模块测试")
    
    # 生成模拟数据
    np.random.seed(42)
    n = 1000
    dates = pd.date_range('2023-07-21', periods=n, freq='5min')
    prices = 100 + np.cumsum(np.random.randn(n) * 0.01)
    
    df = pd.DataFrame({
        'close': prices
    }, index=dates)
    
    # 计算RV测度
    rv_measures = RealizedVolatilityMeasures(df)
    
    print("\n标准RV:")
    print(rv_measures.standard_rv().head())
    
    print("\n跳跃检测:")
    print(rv_measures.detect_jumps().head())
    
    print("\n已实现半方差:")
    print(rv_measures.realized_semivariance().head())
