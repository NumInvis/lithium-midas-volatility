"""
可视化分析模块
用于生成论文所需的图表
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import rcParams
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class VolatilityVisualizer:
    """
    波动率可视化类
    生成LaTeX可用的图表
    """
    
    def __init__(self, style='seaborn-v0_8'):
        """
        初始化
        
        参数:
        style: matplotlib样式
        """
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')
        
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    def plot_rv_series(self, rv_series, title='已实现波动率时间序列', 
                       figsize=(12, 6), save_path=None):
        """
        绘制RV时间序列图
        
        参数:
        rv_series: RV时间序列
        title: 图表标题
        figsize: 图表大小
        save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(rv_series.index, rv_series.values, 
                color=self.colors[0], linewidth=1, alpha=0.8)
        
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('已实现波动率', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # 格式化x轴日期
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存: {save_path}")
        
        return fig, ax
    
    def plot_rv_decomposition(self, rv_data, figsize=(14, 10), save_path=None):
        """
        绘制RV分解图 (RV, 连续成分, 跳跃成分)
        
        参数:
        rv_data: DataFrame包含RV, BV, Jump等列
        figsize: 图表大小
        save_path: 保存路径
        """
        fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
        
        # 总RV
        axes[0].plot(rv_data.index, rv_data['RV'], 
                    color=self.colors[0], linewidth=1, label='RV')
        axes[0].set_ylabel('RV', fontsize=11)
        axes[0].set_title('已实现波动率分解', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 连续成分 (BV)
        if 'BV' in rv_data.columns:
            axes[1].plot(rv_data.index, rv_data['BV'], 
                        color=self.colors[1], linewidth=1, label='连续成分 (BV)')
            axes[1].set_ylabel('连续成分', fontsize=11)
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        # 跳跃成分
        if 'Jump' in rv_data.columns:
            axes[2].bar(rv_data.index, rv_data['Jump'], 
                       color=self.colors[3], alpha=0.6, label='跳跃成分')
            axes[2].set_ylabel('跳跃成分', fontsize=11)
            axes[2].set_xlabel('日期', fontsize=11)
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
        
        # 格式化x轴
        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存: {save_path}")
        
        return fig, axes
    
    def plot_prediction_comparison(self, predictions_df, title='预测结果对比',
                                   figsize=(14, 8), save_path=None):
        """
        绘制多模型预测结果对比图
        
        参数:
        predictions_df: DataFrame包含各模型预测值和实际值
        title: 图表标题
        figsize: 图表大小
        save_path: 保存路径
        """
        fig, axes = plt.subplots(2, 1, figsize=figsize)
        
        # 上图：预测vs实际
        ax1 = axes[0]
        
        # 实际值
        if 'actual' in predictions_df.columns:
            ax1.plot(predictions_df.index, predictions_df['actual'], 
                    color='black', linewidth=2, label='实际值', alpha=0.8)
        
        # 各模型预测值
        pred_cols = [col for col in predictions_df.columns if 'pred' in col or 'predicted' in col]
        for i, col in enumerate(pred_cols):
            model_name = col.replace('_pred', '').replace('_predicted', '')
            ax1.plot(predictions_df.index, predictions_df[col], 
                    color=self.colors[i % len(self.colors)], 
                    linewidth=1, alpha=0.7, label=f'{model_name}预测')
        
        ax1.set_ylabel('已实现波动率', fontsize=11)
        ax1.set_title(title, fontsize=14, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # 下图：预测误差
        ax2 = axes[1]
        for i, col in enumerate(pred_cols):
            model_name = col.replace('_pred', '').replace('_predicted', '')
            error = predictions_df[col] - predictions_df['actual']
            ax2.plot(predictions_df.index, error, 
                    color=self.colors[i % len(self.colors)], 
                    linewidth=1, alpha=0.7, label=f'{model_name}误差')
        
        ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax2.set_ylabel('预测误差', fontsize=11)
        ax2.set_xlabel('日期', fontsize=11)
        ax2.legend(loc='upper right', fontsize=9)
        ax2.grid(True, alpha=0.3)
        
        # 格式化x轴
        for ax in axes:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存: {save_path}")
        
        return fig, axes
    
    def plot_cumsfe(self, cumsfe_data, benchmark_name='HAR-RV',
                    figsize=(12, 6), save_path=None):
        """
        绘制累积预测误差平方差 (CumSFE) 图
        基于冯凌秉等 (2025) 的方法
        
        参数:
        cumsfe_data: DataFrame包含CumSFE值
        benchmark_name: 基准模型名称
        figsize: 图表大小
        save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # 绘制各模型相对于基准的CumSFE
        for col in cumsfe_data.columns:
            if col != 'date':
                ax.plot(cumsfe_data.index, cumsfe_data[col], 
                       linewidth=1.5, label=col)
        
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel(f'CumSFE (vs {benchmark_name})', fontsize=12)
        ax.set_title('累积预测误差平方差', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # 格式化x轴
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存: {save_path}")
        
        return fig, ax
    
    def plot_feature_importance(self, importance_df, title='特征重要性',
                                top_n=15, figsize=(10, 8), save_path=None):
        """
        绘制特征重要性条形图
        
        参数:
        importance_df: DataFrame包含特征重要性
        title: 图表标题
        top_n: 显示前n个特征
        figsize: 图表大小
        save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # 取前n个特征
        plot_data = importance_df.head(top_n).sort_values('shap_importance')
        
        # 绘制水平条形图
        colors = plt.cm.RdYlBu(np.linspace(0.2, 0.8, len(plot_data)))
        bars = ax.barh(range(len(plot_data)), plot_data['shap_importance'], color=colors)
        
        # 设置y轴标签
        ax.set_yticks(range(len(plot_data)))
        ax.set_yticklabels(plot_data['feature'], fontsize=10)
        
        ax.set_xlabel('SHAP重要性 (平均绝对SHAP值)', fontsize=11)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        # 添加数值标签
        for i, (idx, row) in enumerate(plot_data.iterrows()):
            ax.text(row['shap_importance'], i, f' {row["shap_importance"]:.4f}',
                   va='center', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存: {save_path}")
        
        return fig, ax
    
    def plot_model_comparison_metrics(self, metrics_df, title='模型性能对比',
                                      figsize=(12, 6), save_path=None):
        """
        绘制模型性能指标对比图
        
        参数:
        metrics_df: DataFrame包含各模型的评估指标
        title: 图表标题
        figsize: 图表大小
        save_path: 保存路径
        """
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        metrics = ['rmse', 'mae', 'qlike']
        metric_names = ['RMSE', 'MAE', 'QLIKE']
        
        for i, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
            if metric in metrics_df.columns:
                ax = axes[i]
                models = metrics_df.index
                values = metrics_df[metric].values
                
                bars = ax.bar(range(len(models)), values, 
                             color=self.colors[:len(models)], alpha=0.7)
                
                ax.set_xticks(range(len(models)))
                ax.set_xticklabels(models, rotation=45, ha='right', fontsize=9)
                ax.set_ylabel(metric_name, fontsize=11)
                ax.set_title(f'{metric_name}对比', fontsize=12, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='y')
                
                # 添加数值标签
                for j, (bar, val) in enumerate(zip(bars, values)):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                           f'{val:.4f}', ha='center', va='bottom', fontsize=8)
        
        plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存: {save_path}")
        
        return fig, axes
    
    def plot_rolling_r2(self, rolling_r2_df, title='滚动样本外R²',
                        figsize=(12, 6), save_path=None):
        """
        绘制滚动R²图
        
        参数:
        rolling_r2_df: DataFrame包含滚动R²值
        title: 图表标题
        figsize: 图表大小
        save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        for col in rolling_r2_df.columns:
            ax.plot(rolling_r2_df.index, rolling_r2_df[col], 
                   linewidth=1.5, label=col, alpha=0.8)
        
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('R²oos', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # 格式化x轴
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存: {save_path}")
        
        return fig, ax
    
    def save_all_figures(self, output_dir='./figures'):
        """
        保存所有图表到指定目录
        
        参数:
        output_dir: 输出目录
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        print(f"图表将保存到: {output_dir}")
        return output_dir


if __name__ == "__main__":
    # 测试代码
    print("可视化模块测试")
    
    # 生成模拟数据
    np.random.seed(42)
    n = 200
    dates = pd.date_range('2023-07-21', periods=n, freq='D')
    
    rv = np.abs(np.random.randn(n) * 0.01)
    rv_series = pd.Series(rv, index=dates)
    
    # 创建可视化器
    viz = VolatilityVisualizer()
    
    # 测试RV时间序列图
    print("\n测试RV时间序列图...")
    viz.plot_rv_series(rv_series, save_path='./test_rv_series.png')
    
    # 测试预测对比图
    print("\n测试预测对比图...")
    pred_df = pd.DataFrame({
        'actual': rv,
        'HAR_pred': rv + np.random.randn(n) * 0.002,
        'XGBoost_pred': rv + np.random.randn(n) * 0.0015,
    }, index=dates)
    viz.plot_prediction_comparison(pred_df, save_path='./test_prediction.png')
    
    # 测试特征重要性图
    print("\n测试特征重要性图...")
    importance_df = pd.DataFrame({
        'feature': ['RV_d', 'RV_w', 'RV_m', 'M2', 'PMI', 'EV_Sales', 'Lithium_Price'],
        'shap_importance': [0.35, 0.25, 0.15, 0.10, 0.08, 0.05, 0.02]
    })
    viz.plot_feature_importance(importance_df, save_path='./test_importance.png')
    
    print("\n测试完成!")
