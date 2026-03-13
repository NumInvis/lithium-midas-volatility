"""
统计检验模块
包含Diebold-Mariano (DM)检验和Model Confidence Set (MCS)检验
"""
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import stats


class DieboldMarianoTest:
    """Diebold-Mariano检验"""
    
    @staticmethod
    def test(
        loss1: np.ndarray, 
        loss2: np.ndarray, 
        loss_type: str = 'mse',
        h: int = 1
    ) -> Tuple[float, float]:
        """
        Diebold-Mariano检验
        
        Parameters
        ----------
        loss1, loss2 : array-like
            两个模型的预测损失
        loss_type : str
            损失函数类型 ('mse', 'mae', 'qlike')
        h : int
            预测步长
            
        Returns
        -------
        dm_stat : float
            DM统计量
        p_value : float
            p值
        """
        loss1 = np.asarray(loss1)
        loss2 = np.asarray(loss2)
        
        d = loss1 - loss2
        n = len(d)
        
        if n < 2:
            return 0.0, 1.0
        
        mean_d = np.mean(d)
        gamma0 = np.var(d, ddof=1)
        
        if gamma0 == 0:
            return 0.0, 1.0
        
        var_d = gamma0 / n
        
        if h > 1:
            for k in range(1, h):
                if k < n:
                    gamma_k = np.cov(d[:-k], d[k:])[0, 1] if np.var(d[:-k]) > 0 and np.var(d[k:]) > 0 else 0
                    var_d += 2 * (1 - k/h) * gamma_k / n
        
        if var_d <= 0:
            var_d = gamma0 / n
        
        dm_stat = mean_d / np.sqrt(var_d)
        
        p_value = 2 * (1 - stats.norm.cdf(np.abs(dm_stat)))
        
        return float(dm_stat), float(p_value)


class ModelConfidenceSet:
    """Model Confidence Set检验"""
    
    @staticmethod
    def test(
        model_losses: Dict[str, np.ndarray],
        alpha: float = 0.1,
        bootstrap_iterations: int = 1000,
        random_state: int = 42
    ) -> Dict[str, any]:
        """
        Model Confidence Set检验
        
        Parameters
        ----------
        model_losses : dict
            模型名称到损失数组的映射
        alpha : float
            显著性水平
        bootstrap_iterations : int
            Bootstrap迭代次数
        random_state : int
            随机种子
            
        Returns
        -------
        dict
            MCS结果，包含included_models, p_values, excluded_models
        """
        np.random.seed(random_state)
        
        model_names = list(model_losses.keys())
        n_models = len(model_names)
        
        if n_models < 2:
            return {
                'included_models': model_names,
                'p_values': {name: 1.0 for name in model_names},
                'excluded_models': []
            }
        
        n_obs = len(next(iter(model_losses.values())))
        
        mean_losses = {name: np.mean(loss) for name, loss in model_losses.items()}
        
        mcs = set(model_names)
        p_values = {name: 1.0 for name in model_names}
        
        while len(mcs) > 1:
            mcs_list = list(mcs)
            
            worst_model = max(mcs_list, key=lambda x: mean_losses[x])
            
            relative_losses = []
            for name in mcs_list:
                if name != worst_model:
                    relative_losses.append(mean_losses[worst_model] - mean_losses[name])
            
            if not relative_losses:
                break
            
            t_stat = np.mean(relative_losses) / (np.std(relative_losses, ddof=1) + 1e-8)
            
            bootstrap_stats = []
            for _ in range(bootstrap_iterations):
                boot_indices = np.random.choice(n_obs, size=n_obs, replace=True)
                
                boot_mean_losses = {}
                for name in mcs_list:
                    boot_loss = model_losses[name][boot_indices]
                    boot_mean_losses[name] = np.mean(boot_loss)
                
                boot_worst = max(mcs_list, key=lambda x: boot_mean_losses[x])
                
                boot_relative = []
                for name in mcs_list:
                    if name != boot_worst:
                        boot_relative.append(boot_mean_losses[boot_worst] - boot_mean_losses[name])
                
                if boot_relative:
                    boot_t = np.mean(boot_relative) / (np.std(boot_relative, ddof=1) + 1e-8)
                    bootstrap_stats.append(boot_t)
            
            if bootstrap_stats:
                p_value = np.mean(np.array(bootstrap_stats) >= t_stat)
            else:
                p_value = 1.0
            
            p_values[worst_model] = float(p_value)
            
            if p_value < alpha:
                mcs.remove(worst_model)
            else:
                break
        
        return {
            'included_models': list(mcs),
            'p_values': p_values,
            'excluded_models': [name for name in model_names if name not in mcs]
        }
