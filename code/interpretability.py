"""
可解释性分析模块
基于冯凌秉等 (2025) 的SHAP值分析方法
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# 尝试导入SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: SHAP not installed")


class SHAPAnalyzer:
    """
    SHAP值分析器
    基于冯凌秉等 (2025) 的方法
    """
    
    def __init__(self, model, feature_names=None):
        """
        初始化
        
        参数:
        model: 训练好的模型 (sklearn或XGBoost等)
        feature_names: 特征名称列表
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP not installed. Run: pip install shap")
        
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None
    
    def fit_explainer(self, X_background):
        """
        拟合SHAP解释器
        
        参数:
        X_background: 背景数据集 (用于计算基线)
        """
        # 根据模型类型选择解释器
        model_type = type(self.model).__name__
        
        if 'XGB' in model_type or 'LGBM' in model_type or 'CatBoost' in model_type:
            # 树模型使用TreeExplainer
            self.explainer = shap.TreeExplainer(self.model)
        elif 'Linear' in model_type or 'ElasticNet' in model_type or 'Ridge' in model_type or 'Lasso' in model_type:
            # 线性模型使用LinearExplainer
            self.explainer = shap.LinearExplainer(self.model, X_background)
        else:
            # 其他模型使用KernelExplainer
            self.explainer = shap.KernelExplainer(self.model.predict, X_background)
        
        return self
    
    def calculate_shap_values(self, X):
        """
        计算SHAP值
        
        参数:
        X: 特征矩阵
        
        返回:
        shap_values: SHAP值数组
        """
        if self.explainer is None:
            raise ValueError("请先调用fit_explainer()")
        
        self.shap_values = self.explainer.shap_values(X)
        
        return self.shap_values
    
    def get_feature_importance(self, absolute=True):
        """
        获取特征重要性 (基于SHAP值)
        
        参数:
        absolute: 是否使用绝对值
        
        返回:
        DataFrame包含特征重要性
        """
        if self.shap_values is None:
            raise ValueError("请先调用calculate_shap_values()")
        
        # 计算平均绝对SHAP值
        if absolute:
            importance = np.abs(self.shap_values).mean(axis=0)
        else:
            importance = self.shap_values.mean(axis=0)
        
        # 创建DataFrame
        if self.feature_names is not None:
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'shap_importance': importance
            })
        else:
            importance_df = pd.DataFrame({
                'feature': [f'feature_{i}' for i in range(len(importance))],
                'shap_importance': importance
            })
        
        importance_df = importance_df.sort_values('shap_importance', ascending=False)
        importance_df['rank'] = range(1, len(importance_df) + 1)
        
        return importance_df
    
    def get_feature_importance_by_time(self, X, dates):
        """
        获取时变特征重要性
        
        基于冯凌秉等 (2025) 的时变特征贡献分析
        
        参数:
        X: 特征矩阵
        dates: 日期索引
        
        返回:
        DataFrame包含时变重要性
        """
        if self.shap_values is None:
            self.calculate_shap_values(X)
        
        # 计算每个时间点的特征重要性
        results = []
        for i, date in enumerate(dates):
            shap_abs = np.abs(self.shap_values[i])
            for j, feature in enumerate(self.feature_names or range(len(shap_abs))):
                results.append({
                    'date': date,
                    'feature': feature if isinstance(feature, str) else f'feature_{feature}',
                    'shap_value': self.shap_values[i][j],
                    'shap_abs': shap_abs[j]
                })
        
        return pd.DataFrame(results)
    
    def analyze_by_market_state(self, X, dates, rv_series, threshold_percentile=75):
        """
        分市场状态分析特征重要性
        
        参数:
        X: 特征矩阵
        dates: 日期索引
        rv_series: RV序列 (用于定义市场状态)
        threshold_percentile: 高波动阈值百分位数
        
        返回:
        dict包含不同市场状态下的重要性
        """
        if self.shap_values is None:
            self.calculate_shap_values(X)
        
        # 定义市场状态
        rv_threshold = np.percentile(rv_series, threshold_percentile)
        
        high_vol_idx = rv_series >= rv_threshold
        low_vol_idx = rv_series < rv_threshold
        
        # 计算不同状态下的重要性
        results = {}
        
        # 高波动期
        if np.sum(high_vol_idx) > 0:
            shap_high = self.shap_values[high_vol_idx]
            importance_high = np.abs(shap_high).mean(axis=0)
            results['high_volatility'] = pd.DataFrame({
                'feature': self.feature_names or [f'feature_{i}' for i in range(len(importance_high))],
                'shap_importance': importance_high
            }).sort_values('shap_importance', ascending=False)
        
        # 低波动期
        if np.sum(low_vol_idx) > 0:
            shap_low = self.shap_values[low_vol_idx]
            importance_low = np.abs(shap_low).mean(axis=0)
            results['low_volatility'] = pd.DataFrame({
                'feature': self.feature_names or [f'feature_{i}' for i in range(len(importance_low))],
                'shap_importance': importance_low
            }).sort_values('shap_importance', ascending=False)
        
        return results
    
    def get_top_features(self, n=10):
        """
        获取最重要的n个特征
        
        参数:
        n: 特征数量
        
        返回:
        list特征名称
        """
        importance_df = self.get_feature_importance(absolute=True)
        return importance_df.head(n)['feature'].tolist()
    
    def save_results(self, output_dir='./results'):
        """
        保存SHAP分析结果
        
        参数:
        output_dir: 输出目录
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存特征重要性
        importance_df = self.get_feature_importance()
        importance_df.to_csv(f'{output_dir}/shap_feature_importance.csv', index=False)
        
        # 保存SHAP值
        if self.shap_values is not None:
            shap_df = pd.DataFrame(
                self.shap_values,
                columns=self.feature_names or [f'feature_{i}' for i in range(self.shap_values.shape[1])]
            )
            shap_df.to_csv(f'{output_dir}/shap_values.csv', index=False)
        
        print(f"SHAP结果已保存到: {output_dir}")


class ALEAnalyzer:
    """
    累积局部效应 (Accumulated Local Effects) 分析
    基于Christensen et al. (2023) 的方法
    """
    
    def __init__(self, model):
        """
        初始化
        
        参数:
        model: 训练好的模型
        """
        self.model = model
    
    def calculate_ale(self, X, feature_idx, n_bins=50):
        """
        计算单个特征的ALE
        
        参数:
        X: 特征矩阵
        feature_idx: 特征索引或名称
        n_bins: 分箱数
        
        返回:
        ale_values: ALE值
        bin_centers: 分箱中心
        """
        if isinstance(feature_idx, str):
            feature_idx = list(X.columns).index(feature_idx)
        
        feature_values = X.iloc[:, feature_idx].values
        
        # 创建分箱
        bins = np.linspace(feature_values.min(), feature_values.max(), n_bins + 1)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        
        ale_values = []
        
        for i in range(len(bins) - 1):
            # 找到当前分箱的样本
            mask = (feature_values >= bins[i]) & (feature_values < bins[i+1])
            
            if np.sum(mask) == 0:
                ale_values.append(0)
                continue
            
            # 计算预测差异
            X_temp = X.copy()
            X_temp.iloc[mask, feature_idx] = bins[i+1]
            pred_upper = self.model.predict(X_temp)
            
            X_temp.iloc[mask, feature_idx] = bins[i]
            pred_lower = self.model.predict(X_temp)
            
            # 计算ALE
            ale = np.mean(pred_upper[mask] - pred_lower[mask])
            ale_values.append(ale)
        
        # 累积ALE
        ale_values = np.cumsum(ale_values)
        
        # 中心化
        ale_values = ale_values - np.mean(ale_values)
        
        return ale_values, bin_centers


if __name__ == "__main__":
    # 测试代码
    print("可解释性分析模块测试")
    
    if not SHAP_AVAILABLE:
        print("SHAP未安装，跳过测试")
    else:
        from sklearn.ensemble import RandomForestRegressor
        
        # 生成模拟数据
        np.random.seed(42)
        n = 500
        X = np.random.randn(n, 5)
        y = X[:, 0] * 2 + X[:, 1] * 1.5 + np.random.randn(n) * 0.1
        
        X_df = pd.DataFrame(X, columns=['feature_1', 'feature_2', 'feature_3', 'feature_4', 'feature_5'])
        
        # 训练模型
        model = RandomForestRegressor(n_estimators=10, random_state=42)
        model.fit(X, y)
        
        # SHAP分析
        print("\nSHAP分析:")
        analyzer = SHAPAnalyzer(model, feature_names=X_df.columns.tolist())
        analyzer.fit_explainer(X[:100])
        shap_values = analyzer.calculate_shap_values(X[:50])
        
        importance = analyzer.get_feature_importance()
        print("\n特征重要性:")
        print(importance)
        
        top_features = analyzer.get_top_features(n=3)
        print(f"\nTop 3特征: {top_features}")
