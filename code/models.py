"""
预测模型模块
包含HAR-RV、GARCH-MIDAS、机器学习模型等
"""

import pandas as pd
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')


class HARRVModel:
    """
    HAR-RV模型
    Corsi (2009)
    """
    
    def __init__(self):
        self.params = None
        
    def fit(self, rv_series):
        """
        估计HAR-RV模型参数
        
        参数:
        rv_series: RV时间序列
        """
        # 计算日、周、月RV
        rv_d = rv_series
        rv_w = rv_series.rolling(window=5).mean()
        rv_m = rv_series.rolling(window=22).mean()
        
        # 构建数据
        data = pd.DataFrame({
            'RV_t': rv_series,
            'RV_d': rv_d.shift(1),
            'RV_w': rv_w.shift(1),
            'RV_m': rv_m.shift(1)
        }).dropna()
        
        # OLS估计
        X = data[['RV_d', 'RV_w', 'RV_m']].values
        X = np.column_stack([np.ones(len(X)), X])
        y = data['RV_t'].values
        
        # 解析解
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        
        self.params = {
            'beta0': beta[0],
            'beta_d': beta[1],
            'beta_w': beta[2],
            'beta_m': beta[3]
        }
        
        return self.params
    
    def predict(self, rv_d, rv_w, rv_m):
        """
        预测下一期RV
        """
        if self.params is None:
            raise ValueError("模型尚未拟合")
        
        pred = (self.params['beta0'] + 
                self.params['beta_d'] * rv_d +
                self.params['beta_w'] * rv_w +
                self.params['beta_m'] * rv_m)
        
        return pred
    
    def rolling_predict(self, rv_series, window=500):
        """
        滚动预测
        """
        predictions = []
        
        for i in range(window, len(rv_series)):
            train_data = rv_series.iloc[i-window:i]
            self.fit(train_data)
            
            rv_d = rv_series.iloc[i-1]
            rv_w = rv_series.iloc[i-5:i].mean()
            rv_m = rv_series.iloc[i-22:i].mean()
            
            pred = self.predict(rv_d, rv_w, rv_m)
            predictions.append({
                'date': rv_series.index[i],
                'actual': rv_series.iloc[i],
                'predicted': pred
            })
        
        return pd.DataFrame(predictions).set_index('date')


class GARCHMIDAS:
    """
    GARCH-MIDAS模型
    Engle et al. (2013)
    """
    
    def __init__(self, K=22):
        """
        初始化
        
        参数:
        K: MIDAS滞后阶数
        """
        self.K = K
        self.params = None
        self.tau = None
        
    def beta_weights(self, w1, w2, K):
        """
        计算Beta滞后权重
        """
        k = np.arange(1, K+1) / K
        weights = (k**(w1-1)) * ((1-k)**(w2-1))
        weights = weights / np.sum(weights)
        return weights
    
    def fit(self, returns, X=None):
        """
        估计GARCH-MIDAS模型
        
        参数:
        returns: 收益率序列
        X: 外生变量(可选), 默认使用RV的滞后值
        """
        if X is None:
            # 使用已实现波动率作为外生变量
            X = returns**2
        
        # 初始化参数
        # [mu, alpha, beta, m, theta, w1, w2]
        init_params = [0, 0.1, 0.85, 0.1, 0.1, 1, 5]
        
        # 参数约束
        bounds = [(-0.1, 0.1),    # mu
                  (0.001, 0.3),   # alpha
                  (0.5, 0.999),   # beta
                  (0.001, 10),    # m
                  (-10, 10),      # theta
                  (0.1, 10),      # w1
                  (1, 20)]        # w2
        
        # 优化
        result = minimize(self.log_likelihood, 
                         init_params,
                         args=(returns, X),
                         bounds=bounds,
                         method='L-BFGS-B')
        
        self.params = {
            'mu': result.x[0],
            'alpha': result.x[1],
            'beta': result.x[2],
            'm': result.x[3],
            'theta': result.x[4],
            'w1': result.x[5],
            'w2': result.x[6]
        }
        
        # 计算长期成分
        self.tau = self.compute_tau(X, self.params)
        
        return self.params
    
    def log_likelihood(self, params, returns, X):
        """
        计算对数似然函数
        """
        mu, alpha, beta, m, theta, w1, w2 = params
        
        T = len(returns)
        
        # 计算长期成分tau
        tau = self.compute_tau(X, {
            'm': m, 'theta': theta, 'w1': w1, 'w2': w2
        })
        
        # 计算短期成分g
        g = np.ones(T)
        for t in range(1, T):
            g[t] = (1 - alpha - beta) + alpha * ((returns[t-1] - mu)**2) / tau[t] + beta * g[t-1]
        
        # 计算条件方差
        sigma2 = tau * g
        
        # 对数似然
        loglik = -0.5 * np.sum(np.log(2 * np.pi * sigma2) + (returns - mu)**2 / sigma2)
        
        return -loglik
    
    def compute_tau(self, X, params):
        """
        计算长期成分tau
        """
        m = params['m']
        theta = params['theta']
        w1 = params['w1']
        w2 = params['w2']
        
        weights = self.beta_weights(w1, w2, self.K)
        
        T = len(X)
        tau = np.ones(T) * m
        
        for t in range(self.K, T):
            tau[t] = m + theta * np.sum(weights * X[t-self.K:t])
        
        return tau
    
    def predict(self, returns, X):
        """
        预测条件方差
        """
        if self.params is None:
            raise ValueError("模型尚未拟合")
        
        params = self.params
        
        # 计算tau
        tau = self.compute_tau(X, params)
        
        # 计算g
        T = len(returns)
        g = np.ones(T)
        for t in range(1, T):
            g[t] = ((1 - params['alpha'] - params['beta']) + 
                    params['alpha'] * ((returns[t-1] - params['mu'])**2) / tau[t] + 
                    params['beta'] * g[t-1])
        
        sigma2 = tau * g
        
        return sigma2


class ModelEvaluation:
    """
    模型评估工具类
    """
    
    @staticmethod
    def rmse(actual, predicted):
        """均方根误差"""
        return np.sqrt(np.mean((actual - predicted)**2))
    
    @staticmethod
    def mae(actual, predicted):
        """平均绝对误差"""
        return np.mean(np.abs(actual - predicted))
    
    @staticmethod
    def mse(actual, predicted):
        """均方误差"""
        return np.mean((actual - predicted)**2)
    
    @staticmethod
    def qlike(actual, predicted):
        """QLIKE损失函数"""
        return np.mean(np.log(predicted) + actual / predicted)
    
    @staticmethod
    def r2_oos(actual, predicted, benchmark):
        """样本外R²"""
        ss_res = np.sum((actual - predicted)**2)
        ss_tot = np.sum((actual - benchmark)**2)
        return 1 - ss_res / ss_tot
    
    @staticmethod
    def dm_test(actual, pred1, pred2, loss='mse'):
        """
        Diebold-Mariano检验
        
        参数:
        actual: 实际值
        pred1, pred2: 两个模型的预测值
        loss: 损失函数类型
        """
        if loss == 'mse':
            d = (actual - pred1)**2 - (actual - pred2)**2
        elif loss == 'mae':
            d = np.abs(actual - pred1) - np.abs(actual - pred2)
        elif loss == 'qlike':
            d = (np.log(pred1) + actual/pred1) - (np.log(pred2) + actual/pred2)
        else:
            raise ValueError("不支持的损失函数")
        
        mean_d = np.mean(d)
        var_d = np.var(d, ddof=1) / len(d)
        dm_stat = mean_d / np.sqrt(var_d)
        
        p_value = 2 * (1 - norm.cdf(np.abs(dm_stat)))
        
        return dm_stat, p_value


if __name__ == "__main__":
    # 测试代码
    print("模型模块测试")
    
    # 生成模拟数据
    np.random.seed(42)
    n = 500
    rv = np.abs(np.random.randn(n) * 0.01)
    returns = np.random.randn(n) * np.sqrt(rv)
    
    dates = pd.date_range('2023-07-21', periods=n, freq='D')
    rv_series = pd.Series(rv, index=dates)
    returns_series = pd.Series(returns, index=dates)
    
    # 测试HAR-RV
    print("\nHAR-RV模型:")
    har = HARRVModel()
    params = har.fit(rv_series)
    print(f"参数: {params}")
    
    # 测试GARCH-MIDAS
    print("\nGARCH-MIDAS模型:")
    garch_midas = GARCHMIDAS(K=22)
    try:
        params = garch_midas.fit(returns_series.values, rv_series.values)
        print(f"参数: {params}")
    except Exception as e:
        print(f"估计失败: {e}")
    
    # 测试评估指标
    print("\n评估指标:")
    pred = rv_series.shift(1).dropna()
    actual = rv_series.iloc[1:]
    print(f"RMSE: {ModelEvaluation.rmse(actual, pred):.6f}")
    print(f"MAE: {ModelEvaluation.mae(actual, pred):.6f}")
