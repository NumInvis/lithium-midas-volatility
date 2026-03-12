"""
机器学习模型模块
基于Christensen et al. (2023) 和 冯凌秉等 (2025) 的方法
包含XGBoost、LightGBM、CatBoost、RandomForest、ElasticNet
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import ElasticNetCV, RidgeCV, LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# 尝试导入GBDT库
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not installed")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("Warning: LightGBM not installed")

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("Warning: CatBoost not installed")


class BaseMLModel:
    """机器学习模型基类"""
    
    def __init__(self, name):
        self.name = name
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_fitted = False
    
    def prepare_features(self, rv_series, external_factors=None, lags=[1, 5, 22]):
        """
        准备特征矩阵
        
        参数:
        rv_series: RV时间序列
        external_factors: 外部因子DataFrame
        lags: 滞后阶数列表 [日, 周, 月]
        
        返回:
        X: 特征矩阵
        y: 目标变量
        feature_names: 特征名称列表
        """
        data = pd.DataFrame({'RV': rv_series})
        
        # HAR-RV特征
        for lag in lags:
            data[f'RV_lag_{lag}'] = rv_series.shift(lag)
        
        # 日、周、月平均
        data['RV_d'] = rv_series.shift(1)
        data['RV_w'] = rv_series.rolling(window=5).mean().shift(1)
        data['RV_m'] = rv_series.rolling(window=22).mean().shift(1)
        
        # 外部因子
        if external_factors is not None:
            data = data.join(external_factors, how='left')
        
        # 目标变量 (下一期RV)
        data['target'] = rv_series.shift(-1)
        
        # 删除缺失值
        data = data.dropna()
        
        # 分离X和y
        feature_cols = [col for col in data.columns if col not in ['RV', 'target']]
        X = data[feature_cols]
        y = data['target']
        
        self.feature_names = feature_cols
        
        return X, y
    
    def fit(self, X, y):
        """训练模型"""
        raise NotImplementedError
    
    def predict(self, X):
        """预测"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def rolling_predict(self, rv_series, external_factors=None, window=500, step=1):
        """
        滚动预测 (向前一步)
        
        基于冯凌秉等 (2025) 的向前一步滚动算法
        
        参数:
        rv_series: RV时间序列
        external_factors: 外部因子
        window: 滚动窗口大小
        step: 预测步长
        
        返回:
        DataFrame包含预测值和实际值
        """
        predictions = []
        
        # 准备完整特征
        X_full, y_full = self.prepare_features(rv_series, external_factors)
        
        for i in range(window, len(X_full), step):
            # 训练数据
            X_train = X_full.iloc[i-window:i]
            y_train = y_full.iloc[i-window:i]
            
            # 预测数据
            X_test = X_full.iloc[i:i+1]
            y_test = y_full.iloc[i:i+1]
            
            # 训练模型
            self.fit(X_train, y_train)
            
            # 预测
            y_pred = self.predict(X_test)
            
            predictions.append({
                'date': X_full.index[i],
                'actual': y_test.values[0],
                'predicted': y_pred[0]
            })
        
        return pd.DataFrame(predictions).set_index('date')


class XGBoostModel(BaseMLModel):
    """XGBoost模型"""
    
    def __init__(self, **kwargs):
        super().__init__('XGBoost')
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost not installed")
        
        self.params = {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            **kwargs
        }
    
    def fit(self, X, y):
        """训练XGBoost模型"""
        X_scaled = self.scaler.fit_transform(X)
        
        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        return self
    
    def get_feature_importance(self):
        """获取特征重要性"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
        
        importance = self.model.feature_importances_
        return pd.Series(importance, index=self.feature_names).sort_values(ascending=False)


class LightGBMModel(BaseMLModel):
    """LightGBM模型"""
    
    def __init__(self, **kwargs):
        super().__init__('LightGBM')
        if not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM not installed")
        
        self.params = {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'verbose': -1,
            **kwargs
        }
    
    def fit(self, X, y):
        """训练LightGBM模型"""
        X_scaled = self.scaler.fit_transform(X)
        
        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        return self
    
    def get_feature_importance(self):
        """获取特征重要性"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
        
        importance = self.model.feature_importances_
        return pd.Series(importance, index=self.feature_names).sort_values(ascending=False)


class CatBoostModel(BaseMLModel):
    """CatBoost模型"""
    
    def __init__(self, **kwargs):
        super().__init__('CatBoost')
        if not CATBOOST_AVAILABLE:
            raise ImportError("CatBoost not installed")
        
        self.params = {
            'iterations': 100,
            'depth': 6,
            'learning_rate': 0.1,
            'random_seed': 42,
            'verbose': False,
            **kwargs
        }
    
    def fit(self, X, y):
        """训练CatBoost模型"""
        X_scaled = self.scaler.fit_transform(X)
        
        self.model = cb.CatBoostRegressor(**self.params)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        return self
    
    def get_feature_importance(self):
        """获取特征重要性"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
        
        importance = self.model.get_feature_importance()
        return pd.Series(importance, index=self.feature_names).sort_values(ascending=False)


class RandomForestModel(BaseMLModel):
    """随机森林模型"""
    
    def __init__(self, **kwargs):
        super().__init__('RandomForest')
        
        self.params = {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42,
            **kwargs
        }
    
    def fit(self, X, y):
        """训练随机森林模型"""
        X_scaled = self.scaler.fit_transform(X)
        
        self.model = RandomForestRegressor(**self.params)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        return self
    
    def get_feature_importance(self):
        """获取特征重要性"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
        
        importance = self.model.feature_importances_
        return pd.Series(importance, index=self.feature_names).sort_values(ascending=False)


class ElasticNetModel(BaseMLModel):
    """弹性网络模型"""
    
    def __init__(self, **kwargs):
        super().__init__('ElasticNet')
        
        self.params = {
            'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],
            'cv': 5,
            'max_iter': 10000,
            **kwargs
        }
    
    def fit(self, X, y):
        """训练弹性网络模型"""
        X_scaled = self.scaler.fit_transform(X)
        
        self.model = ElasticNetCV(**self.params)
        self.model.fit(X_scaled, y)
        self.is_fitted = True
        
        return self
    
    def get_feature_importance(self):
        """获取特征重要性 (系数绝对值)"""
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
        
        importance = np.abs(self.model.coef_)
        return pd.Series(importance, index=self.feature_names).sort_values(ascending=False)


class ModelComparison:
    """模型比较类"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
    
    def add_model(self, name, model):
        """添加模型"""
        self.models[name] = model
    
    def compare_models(self, rv_series, external_factors=None, window=500):
        """
        比较所有模型的性能
        
        返回:
        DataFrame包含各模型的预测结果
        """
        for name, model in self.models.items():
            print(f"训练模型: {name}")
            result = model.rolling_predict(rv_series, external_factors, window)
            self.results[name] = result
        
        # 合并结果
        comparison = pd.DataFrame()
        for name, result in self.results.items():
            comparison[f'{name}_pred'] = result['predicted']
        comparison['actual'] = self.results[list(self.results.keys())[0]]['actual']
        
        return comparison
    
    def get_feature_importance_comparison(self):
        """获取所有模型的特征重要性比较"""
        importance_dict = {}
        
        for name, model in self.models.items():
            try:
                importance = model.get_feature_importance()
                importance_dict[name] = importance
            except:
                pass
        
        return pd.DataFrame(importance_dict)


if __name__ == "__main__":
    # 测试代码
    print("机器学习模型模块测试")
    
    # 生成模拟数据
    np.random.seed(42)
    n = 1000
    rv = np.abs(np.random.randn(n) * 0.01)
    dates = pd.date_range('2023-07-21', periods=n, freq='D')
    rv_series = pd.Series(rv, index=dates)
    
    # 测试ElasticNet (不依赖外部库)
    print("\n测试ElasticNet模型:")
    model = ElasticNetModel()
    result = model.rolling_predict(rv_series, window=100)
    print(f"预测结果: {len(result)}条")
    print(result.head())
    
    # 测试特征重要性
    print("\n特征重要性:")
    X, y = model.prepare_features(rv_series)
    model.fit(X.iloc[:500], y.iloc[:500])
    importance = model.get_feature_importance()
    print(importance)
