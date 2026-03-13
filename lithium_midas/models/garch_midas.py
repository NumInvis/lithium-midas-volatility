"""
GARCH-MIDAS模型实现 - 简化版
直接使用已实现波动率建模，避免收益率计算错误
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, List
from scipy.optimize import minimize
from scipy.stats import norm


class GARCH_MIDAS_Model:
    """
    简化版GARCH-MIDAS模型，直接对已实现波动率建模
    
    模型设定：
    RV_{t+1} = μ + τ_t + ε_{t+1}
    
    长期成分（MIDAS部分）：
    τ_t = m + θ·∑_{k=1}^{K} φ_k(ω)·X_{t-k}
    
    权重函数（Beta滞后结构）：
    φ_k(ω) = [(k/K)^{ω-1}] / ∑_{j=1}^{K}[(j/K)^{ω-1}]
    """
    
    def __init__(
        self,
        midas_lags: int = 12,
        midas_type: str = 'beta'
    ):
        self.midas_lags = midas_lags
        self.midas_type = midas_type
        
        self.params: Optional[Dict[str, float]] = None
        self.tau: Optional[np.ndarray] = None
        self.log_likelihood: Optional[float] = None
        self.aic: Optional[float] = None
        self.bic: Optional[float] = None
        
        self.mu: Optional[float] = None
        self.m: Optional[float] = None
        self.theta: Optional[float] = None
        self.omega: Optional[float] = None
        
        self.exog_data: Optional[np.ndarray] = None
        self.exog_weights: Optional[np.ndarray] = None
    
    def _beta_weights(self, omega: float) -> np.ndarray:
        """
        计算Beta权重函数（简化版，只有一个参数ω）
        """
        k = np.arange(1, self.midas_lags + 1)
        K = self.midas_lags
        
        weights = (k / K) ** (omega - 1)
        weights = weights / np.sum(weights)
        
        return weights
    
    def _compute_tau(
        self,
        exog_data: Optional[np.ndarray] = None,
        m: float = None,
        theta: float = None,
        omega: float = None,
        n: int = None
    ) -> np.ndarray:
        """
        计算长期成分τ_t
        """
        if n is None:
            n = len(exog_data) if exog_data is not None else 100
        
        if exog_data is None:
            tau = np.ones(n) * m
        else:
            if self.midas_type == 'fixed':
                weights = np.ones(self.midas_lags) / self.midas_lags
            else:
                weights = self._beta_weights(omega)
            
            tau = np.zeros(n)
            for t in range(self.midas_lags, n):
                tau[t] = m + theta * np.sum(weights * exog_data[t-self.midas_lags:t][::-1])
            
            tau[:self.midas_lags] = tau[self.midas_lags]
        
        tau = np.maximum(tau, 1e-10)
        return tau
    
    def _neg_log_likelihood(
        self,
        params: np.ndarray,
        rv: np.ndarray,
        exog_data: Optional[np.ndarray] = None
    ) -> float:
        """
        负对数似然函数
        假设RV服从正态分布
        """
        mu = params[0]
        m = params[1]
        theta = params[2]
        omega = params[3]
        
        if m <= 0 or omega <= 0:
            return 1e10
        
        tau = self._compute_tau(exog_data, m, theta, omega, n=len(rv))
        
        expected_rv = mu + tau
        
        sigma2 = np.var(rv - expected_rv)
        
        ll = -0.5 * np.sum(
            np.log(2 * np.pi * sigma2) + 
            ((rv - expected_rv) ** 2) / sigma2
        )
        
        if np.isnan(ll) or np.isinf(ll):
            return 1e10
        
        return -ll
    
    def fit(
        self,
        rv: np.ndarray,
        exog_data: Optional[np.ndarray] = None,
        max_iter: int = 1000
    ) -> 'GARCH_MIDAS_Model':
        """
        拟合GARCH-MIDAS模型
        
        Parameters
        ----------
        rv : np.ndarray
            已实现波动率序列
        exog_data : np.ndarray, optional
            外生变量数据（低频，如周/月平均RV）
        max_iter : int
            最大迭代次数
        """
        n = len(rv)
        
        if exog_data is not None:
            if len(exog_data) != n:
                exog_data = np.interp(
                    np.arange(n), 
                    np.linspace(0, n-1, len(exog_data)), 
                    exog_data
                )
        
        self.exog_data = exog_data
        
        init_params = np.array([
            np.mean(rv) * 0.1,
            np.mean(rv) * 0.8,
            0.1,
            2.0
        ])
        
        bounds = [
            (0.0, 10.0),
            (1e-6, 10.0),
            (-10.0, 10.0),
            (0.1, 10.0)
        ]
        
        def objective(params):
            return self._neg_log_likelihood(params, rv, exog_data)
        
        result = minimize(
            objective,
            init_params,
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': max_iter, 'ftol': 1e-8}
        )
        
        opt_params = result.x
        
        self.mu = float(opt_params[0])
        self.m = float(opt_params[1])
        self.theta = float(opt_params[2])
        self.omega = float(opt_params[3])
        
        self.params = {
            'mu': self.mu,
            'm': self.m,
            'theta': self.theta,
            'omega': self.omega
        }
        
        self.tau = self._compute_tau(exog_data, self.m, self.theta, self.omega, n=len(rv))
        self.log_likelihood = -result.fun
        
        k = len(opt_params)
        self.aic = 2 * k - 2 * self.log_likelihood
        self.bic = k * np.log(n) - 2 * self.log_likelihood
        
        if exog_data is not None:
            if self.midas_type == 'fixed':
                self.exog_weights = np.ones(self.midas_lags) / self.midas_lags
            else:
                self.exog_weights = self._beta_weights(self.omega)
        
        return self
    
    def predict(
        self,
        rv: Optional[np.ndarray] = None,
        exog_data: Optional[np.ndarray] = None,
        horizon: int = 1
    ) -> np.ndarray:
        """
        预测已实现波动率
        """
        if self.params is None:
            raise ValueError("模型尚未训练")
        
        if horizon == 1:
            if exog_data is not None and len(exog_data) >= self.midas_lags:
                tau_forecast = self.m + self.theta * np.sum(
                    self.exog_weights * exog_data[-self.midas_lags:][::-1]
                )
            else:
                tau_forecast = self.m
            
            rv_forecast = self.mu + tau_forecast
            return np.maximum(rv_forecast, 1e-10)
        else:
            rv_forecasts = np.ones(horizon) * (self.mu + self.m)
            return np.maximum(rv_forecasts, 1e-10)
    
    def get_summary(self) -> Dict[str, any]:
        """
        获取模型摘要
        """
        if self.params is None:
            return {}
        
        summary = {
            'mu': self.mu,
            'm': self.m,
            'theta': self.theta,
            'omega': self.omega,
            'log_likelihood': self.log_likelihood,
            'aic': self.aic,
            'bic': self.bic
        }
        
        return summary


class GARCH_MIDAS_Predictor:
    """
    GARCH-MIDAS预测器
    整合GARCH-MIDAS模型到滚动预测框架
    """
    
    def __init__(self, midas_lags: int = 12, midas_type: str = 'beta'):
        self.midas_lags = midas_lags
        self.midas_type = midas_type
        self.model: Optional[GARCH_MIDAS_Model] = None
        self.results: Dict[str, any] = {}
    
    def prepare_exog_data(
        self,
        X: pd.DataFrame,
        exog_cols: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        准备外生变量数据
        """
        if exog_cols is None:
            exog_cols = ['rv_week', 'rv_month']
        
        available_cols = [col for col in exog_cols if col in X.columns]
        
        if len(available_cols) == 0:
            return None
        
        exog_data = X[available_cols].mean(axis=1).values
        
        return exog_data
    
    def rolling_forecast(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        window_size: int = 50,
        use_exog: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        滚动预测
        """
        n = len(X)
        predictions = []
        actuals = []
        
        if use_exog:
            exog_data = self.prepare_exog_data(X)
        else:
            exog_data = None
        
        for i in range(window_size, n):
            X_train = X.iloc[i-window_size:i]
            y_train = y.iloc[i-window_size:i]
            
            rv_train = y_train.values
            
            if exog_data is not None:
                exog_train = exog_data[i-window_size:i]
            else:
                exog_train = None
            
            self.model = GARCH_MIDAS_Model(
                midas_lags=min(self.midas_lags, window_size // 4),
                midas_type=self.midas_type
            )
            
            try:
                self.model.fit(rv_train, exog_train, max_iter=500)
                
                if exog_data is not None:
                    exog_current = exog_data[:i+1]
                else:
                    exog_current = None
                
                pred_rv = self.model.predict(rv_train, exog_current, horizon=1)
                
            except Exception as e:
                pred_rv = np.mean(y_train.values)
            
            predictions.append(pred_rv)
            actuals.append(y.values[i])
        
        return np.array(predictions), np.array(actuals)
    
    def run(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        dates: pd.Series,
        window_size: int = 50,
        use_exog: bool = True
    ) -> Dict[str, any]:
        """
        运行GARCH-MIDAS预测
        """
        print(f"训练 GARCH-MIDAS 模型（MIDAS滞后={self.midas_lags}）...")
        
        predictions, actuals = self.rolling_forecast(
            X, y, window_size=window_size, use_exog=use_exog
        )
        
        if hasattr(dates, 'iloc'):
            test_dates = dates.iloc[window_size:].values
        else:
            test_dates = dates[window_size:]
        
        mse = np.mean((actuals - predictions) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(actuals - predictions))
        
        y_pred_safe = np.maximum(predictions, 1e-10)
        qlike = np.mean(np.log(y_pred_safe) + actuals / y_pred_safe)
        
        results = {
            'metrics': {
                'rmse': float(rmse),
                'mae': float(mae),
                'qlike': float(qlike)
            },
            'predictions': predictions,
            'actuals': actuals,
            'dates': test_dates,
            'model_summary': self.model.get_summary() if self.model else None
        }
        
        self.results = results
        
        print(f"  GARCH-MIDAS训练完成 - RMSE: {rmse:.6f}")
        
        return results
