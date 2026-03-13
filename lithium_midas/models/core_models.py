import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import uuid
import pickle
import json
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.database import DatabaseManager, ModelInfo, Prediction, ModelPerformance, FeatureImportance
from models.statistical_tests import DieboldMarianoTest, ModelConfidenceSet
from models.garch_midas import GARCH_MIDAS_Predictor


class HAR_RV_Model:
    """HAR-RV模型，使用statsmodels估计"""
    
    def __init__(self):
        self.coefficients: Optional[Dict[str, float]] = None
        self.intercept: Optional[float] = None
        self.results: Optional[any] = None
        self.feature_names: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'HAR_RV_Model':
        """
        拟合HAR-RV模型
        
        Parameters
        ----------
        X : pd.DataFrame
            特征矩阵
        y : pd.Series
            目标变量
            
        Returns
        -------
        HAR_RV_Model
            自身
        """
        features = ['rv_lag1', 'rv_week', 'rv_month']
        available_features = [f for f in features if f in X.columns]
        self.feature_names = available_features
        
        X_har = X[available_features].copy()
        X_har['const'] = 1
        
        try:
            import statsmodels.api as sm
            model = sm.OLS(y, X_har)
            self.results = model.fit(cov_type='HAC', cov_kwds={'maxlags': 5})
            
            self.intercept = float(self.results.params['const'])
            self.coefficients = {}
            for feat in available_features:
                self.coefficients[feat] = float(self.results.params[feat])
        except ImportError:
            X_array = X_har.values
            y_array = y.values
            
            beta = np.linalg.lstsq(X_array, y_array, rcond=None)[0]
            
            self.intercept = beta[-1]
            self.coefficients = {}
            for i, feat in enumerate(available_features):
                self.coefficients[feat] = beta[i]
        
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测
        
        Parameters
        ----------
        X : pd.DataFrame
            特征矩阵
            
        Returns
        -------
        np.ndarray
            预测值
        """
        if self.coefficients is None or self.intercept is None:
            raise ValueError("模型尚未训练")
        
        if self.results is not None:
            features = list(self.coefficients.keys())
            X_pred = X[features].copy()
            X_pred['const'] = 1
            return self.results.predict(X_pred).values
        
        features = list(self.coefficients.keys())
        X_pred = X[features].copy()
        
        predictions = self.intercept
        for feat, coef in self.coefficients.items():
            predictions += X_pred[feat] * coef
        
        return predictions.values

    def get_coefficients(self) -> Dict[str, float]:
        """
        获取系数
        
        Returns
        -------
        Dict[str, float]
            系数字典
        """
        if self.coefficients is None:
            return {}
        result = {'intercept': self.intercept} if self.intercept else {}
        result.update(self.coefficients)
        return result
    
    def get_summary(self) -> Optional[Dict[str, any]]:
        """
        获取模型摘要（包含t统计量、p值等）
        
        Returns
        -------
        Optional[Dict[str, any]]
            模型摘要
        """
        if self.results is None:
            return None
        
        return {
            'r_squared': float(self.results.rsquared),
            'adj_r_squared': float(self.results.rsquared_adj),
            'aic': float(self.results.aic),
            'bic': float(self.results.bic),
            'coefficients': {
                name: {
                    'coef': float(self.results.params[name]),
                    't_stat': float(self.results.tvalues[name]),
                    'p_value': float(self.results.pvalues[name])
                }
                for name in self.results.params.index
            }
        }


class XGBoostModel:
    def __init__(self, **kwargs):
        self.params = {
            'n_estimators': kwargs.get('n_estimators', 1000),
            'learning_rate': kwargs.get('learning_rate', 0.02),
            'max_depth': kwargs.get('max_depth', 6),
            'subsample': kwargs.get('subsample', 0.8),
            'colsample_bytree': kwargs.get('colsample_bytree', 0.8),
            'random_state': kwargs.get('random_state', 42)
        }
        self.model = None
        self.feature_names: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'XGBoostModel':
        try:
            import xgboost as xgb
            self.feature_names = list(X.columns)
            self.model = xgb.XGBRegressor(**self.params)
            self.model.fit(X, y)
        except ImportError:
            from sklearn.ensemble import GradientBoostingRegressor
            self.feature_names = list(X.columns)
            self.model = GradientBoostingRegressor(
                n_estimators=self.params['n_estimators'],
                learning_rate=self.params['learning_rate'],
                max_depth=self.params['max_depth'],
                subsample=self.params['subsample'],
                random_state=self.params['random_state']
            )
            self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("模型尚未训练")
        return self.model.predict(X)

    def get_feature_importance(self) -> Dict[str, float]:
        if self.model is None or self.feature_names is None:
            return {}
        return dict(zip(self.feature_names, self.model.feature_importances_))


class LightGBMModel:
    def __init__(self, **kwargs):
        self.params = {
            'n_estimators': kwargs.get('n_estimators', 1000),
            'learning_rate': kwargs.get('learning_rate', 0.02),
            'max_depth': kwargs.get('max_depth', 6),
            'subsample': kwargs.get('subsample', 0.8),
            'colsample_bytree': kwargs.get('colsample_bytree', 0.8),
            'random_state': kwargs.get('random_state', 42),
            'verbose': -1
        }
        self.model = None
        self.feature_names: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'LightGBMModel':
        try:
            import lightgbm as lgb
            self.feature_names = list(X.columns)
            self.model = lgb.LGBMRegressor(**self.params)
            self.model.fit(X, y)
        except ImportError:
            from sklearn.ensemble import GradientBoostingRegressor
            self.feature_names = list(X.columns)
            self.model = GradientBoostingRegressor(
                n_estimators=self.params['n_estimators'],
                learning_rate=self.params['learning_rate'],
                max_depth=self.params['max_depth'],
                subsample=self.params['subsample'],
                random_state=self.params['random_state']
            )
            self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("模型尚未训练")
        return self.model.predict(X)

    def get_feature_importance(self) -> Dict[str, float]:
        if self.model is None or self.feature_names is None:
            return {}
        return dict(zip(self.feature_names, self.model.feature_importances_))


class CatBoostModel:
    def __init__(self, **kwargs):
        self.params = {
            'n_estimators': kwargs.get('n_estimators', 1000),
            'learning_rate': kwargs.get('learning_rate', 0.02),
            'max_depth': kwargs.get('max_depth', 6),
            'subsample': kwargs.get('subsample', 0.8),
            'random_state': kwargs.get('random_state', 42),
            'verbose': 0
        }
        self.model = None
        self.feature_names: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'CatBoostModel':
        try:
            import catboost as cb
            self.feature_names = list(X.columns)
            self.model = cb.CatBoostRegressor(**self.params)
            self.model.fit(X, y, silent=True)
        except ImportError:
            from sklearn.ensemble import GradientBoostingRegressor
            self.feature_names = list(X.columns)
            self.model = GradientBoostingRegressor(
                n_estimators=self.params['n_estimators'],
                learning_rate=self.params['learning_rate'],
                max_depth=self.params['max_depth'],
                subsample=self.params['subsample'],
                random_state=self.params['random_state']
            )
            self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("模型尚未训练")
        return self.model.predict(X)

    def get_feature_importance(self) -> Dict[str, float]:
        if self.model is None or self.feature_names is None:
            return {}
        return dict(zip(self.feature_names, self.model.feature_importances_))


class VolatilityPredictor:
    def __init__(self, db_path: str = "lithium_volatility.db"):
        self.db = DatabaseManager(db_path)
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Any] = {}

    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        y_pred_safe = np.maximum(y_pred, 1e-10)
        
        mse = np.mean((y_true - y_pred) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y_true - y_pred))
        qlike = np.mean(np.log(y_pred_safe) + y_true / y_pred_safe)
        
        return {
            'rmse': float(rmse),
            'mae': float(mae),
            'qlike': float(qlike)
        }

    def calculate_r2_oos(self, y_true: np.ndarray, y_pred: np.ndarray, y_benchmark: np.ndarray) -> float:
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred) & ~np.isnan(y_benchmark)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        y_benchmark = y_benchmark[mask]
        
        mse_pred = np.mean((y_true - y_pred) ** 2)
        mse_bench = np.mean((y_true - y_benchmark) ** 2)
        
        if mse_bench == 0:
            return 0.0
        
        return 1 - mse_pred / mse_bench

    def calculate_doc_rate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        true_change = np.diff(y_true)
        pred_change = np.diff(y_pred)
        
        if len(true_change) == 0:
            return 0.0
        
        correct = np.sum((true_change > 0) == (pred_change > 0))
        return correct / len(true_change)

    def dm_test(self, loss1: np.ndarray, loss2: np.ndarray, h: int = 1) -> Tuple[float, float]:
        d = loss1 - loss2
        mean_d = np.mean(d)
        var_d = np.var(d, ddof=1)
        
        if var_d == 0:
            return 0.0, 1.0
        
        stat = mean_d / np.sqrt(var_d / len(d))
        
        from scipy.stats import norm
        p_value = 2 * (1 - norm.cdf(np.abs(stat)))
        
        return float(stat), float(p_value)

    def rolling_forecast(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model,
        window_size: int = 100,
        model_name: str = "model"
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(X)
        predictions = []
        actuals = []
        
        for i in range(window_size, n):
            X_train = X.iloc[i-window_size:i]
            y_train = y.iloc[i-window_size:i]
            X_test = X.iloc[i:i+1]
            y_test = y.iloc[i:i+1]
            
            model.fit(X_train, y_train)
            pred = model.predict(X_test)[0]
            
            predictions.append(pred)
            actuals.append(y_test.values[0])
        
        return np.array(predictions), np.array(actuals)

    def run_all_models(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        dates: pd.Series,
        window_size: int = 50,
        save_to_db: bool = True
    ) -> Dict[str, Any]:
        models = {
            'HAR-RV': HAR_RV_Model(),
            'XGBoost': XGBoostModel(),
            'LightGBM': LightGBMModel(),
            'CatBoost': CatBoostModel()
        }
        
        results = {}
        all_predictions = {}
        
        actual_window_size = min(window_size, len(X) // 3)
        if actual_window_size < 20:
            actual_window_size = max(20, len(X) // 4)
        
        for name, model in models.items():
            print(f"训练 {name} 模型...")
            
            predictions, actuals = self.rolling_forecast(
                X, y, model, 
                window_size=actual_window_size,
                model_name=name
            )
            test_dates = dates.iloc[actual_window_size:].values
            
            metrics = self.calculate_metrics(actuals, predictions)
            
            results[name] = {
                'metrics': metrics,
                'predictions': predictions,
                'actuals': actuals,
                'dates': test_dates
            }
            all_predictions[name] = predictions
            
            if save_to_db:
                self._save_model_to_db(
                    model, name, X, y,
                    predictions, actuals, test_dates,
                    metrics
                )
        
        results['all_predictions'] = all_predictions
        self.results = results
        
        print("执行统计检验...")
        dm_results = {}
        model_losses = {}
        
        for name in results:
            if name != 'all_predictions' and 'metrics' in results[name]:
                actuals = results[name]['actuals']
                predictions = results[name]['predictions']
                mse_loss = (actuals - predictions) ** 2
                model_losses[name] = mse_loss
        
        model_names = list(model_losses.keys())
        if len(model_names) >= 2:
            for i in range(len(model_names)):
                for j in range(i + 1, len(model_names)):
                    name1 = model_names[i]
                    name2 = model_names[j]
                    dm_stat, dm_pvalue = DieboldMarianoTest.test(
                        model_losses[name1],
                        model_losses[name2],
                        loss_type='mse'
                    )
                    key = f"{name1}_vs_{name2}"
                    dm_results[key] = {'dm_stat': dm_stat, 'p_value': dm_pvalue}
            
            mcs_result = ModelConfidenceSet.test(model_losses, alpha=0.1)
            results['statistical_tests'] = {
                'dm_tests': dm_results,
                'mcs': mcs_result
            }
            
            print("  DM检验和MCS检验完成")
        
        return results

    def _save_model_to_db(
        self,
        model: Any,
        model_name: str,
        X: pd.DataFrame,
        y: pd.Series,
        predictions: np.ndarray,
        actuals: np.ndarray,
        dates: np.ndarray,
        metrics: Dict[str, float]
    ):
        model_id = str(uuid.uuid4())
        
        try:
            model_bytes = pickle.dumps(model)
        except:
            model_bytes = None
        
        model_info = ModelInfo(
            model_id=model_id,
            model_name=model_name,
            model_type=model.__class__.__name__,
            hyperparameters=json.dumps(getattr(model, 'params', {})),
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            model_object=model_bytes
        )
        self.db.save_model(model_info)
        
        prediction_list = []
        for i, (pred, actual, date) in enumerate(zip(predictions, actuals, dates)):
            date_str = pd.to_datetime(date).strftime("%Y-%m-%d") if isinstance(date, np.datetime64) else str(date)
            prediction = Prediction(
                prediction_id=f"{model_id}_{i}",
                model_id=model_id,
                date=date_str,
                predicted_rv=float(pred),
                actual_rv=float(actual) if pd.notna(actual) else None
            )
            prediction_list.append(prediction)
        
        self.db.save_predictions_batch(prediction_list)
        
        performance = ModelPerformance(
            performance_id=str(uuid.uuid4()),
            model_id=model_id,
            rmse=metrics['rmse'],
            mae=metrics['mae'],
            qlike=metrics['qlike'],
            r2_oos=None,
            doc_rate=None,
            evaluation_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        self.db.save_performance(performance)
        
        if hasattr(model, 'get_feature_importance'):
            try:
                importance_dict = model.get_feature_importance()
                importance_list = []
                for feat_name, imp_value in importance_dict.items():
                    importance = FeatureImportance(
                        importance_id=str(uuid.uuid4()),
                        model_id=model_id,
                        feature_name=feat_name,
                        importance_value=float(imp_value),
                        shap_value=None
                    )
                    importance_list.append(importance)
                
                self.db.save_feature_importance_batch(importance_list)
            except:
                pass
