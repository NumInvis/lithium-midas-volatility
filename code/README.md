# 代码模块说明

## 项目概述

本代码模块实现了基于混频数据抽样（MIDAS）的碳酸锂期货市场波动率预测。使用聚宽（JQData）SDK在本地获取数据。

## 安装依赖

```bash
pip install -r requirements.txt
```

主要依赖：
- `jqdatasdk` - 聚宽数据SDK
- `pandas`, `numpy` - 数据处理
- `scikit-learn` - 机器学习
- `xgboost`, `lightgbm`, `catboost` - GBDT模型
- `shap` - 可解释性分析
- `matplotlib` - 可视化

## 数据获取（使用聚宽账号）

### 配置账号信息

在 `jqdatasdk_config.py` 中已配置：
- 账号: 15171587952
- 密码: Lymqxynwgx1
- 有效期至: 2026-06-13

### 下载数据

```bash
# 方法1: 直接运行下载脚本
python data_downloader.py

# 方法2: 运行完整数据处理流程
python data_pipeline.py
```

数据将保存到：
- CSV文件: `../data/LC8888_GFEX_5m.csv`
- SQLite数据库: `../data/lithium_futures.db`

## 代码模块结构

### 1. 数据获取模块

**`jqdatasdk_config.py`**
- 聚宽账号配置
- 数据获取参数
- 外部因子配置

**`data_downloader.py`**
- `JQDataDownloader` 类
- 登录聚宽平台
- 下载碳酸锂期货数据
- 下载相关期货（钴、镍）
- 保存到CSV和SQLite

**`data_pipeline.py`**
- 完整数据处理流程
- 下载数据 -> 计算RV -> 保存数据库

### 2. 已实现波动率测度

**`rv_measures.py`**
- `RealizedVolatilityMeasures` 类
- 标准RV (Andersen & Bollerslev, 1998)
- 双幂变差BV (Barndorff-Nielsen & Shephard, 2004)
- 跳跃检测
- 已实现半方差
- 已实现核估计
- 两尺度RV (Zhang et al., 2005)

### 3. 预测模型

**`models.py`**
- `HARRVModel` - HAR-RV模型 (Corsi, 2009)
- `GARCHMIDAS` - GARCH-MIDAS模型 (Engle et al., 2013)
- `ModelEvaluation` - 评估指标

**`ml_models.py`**
- `XGBoostModel` - XGBoost回归
- `LightGBMModel` - LightGBM回归
- `CatBoostModel` - CatBoost回归
- `RandomForestModel` - 随机森林
- `ElasticNetModel` - 弹性网络
- `ModelComparison` - 模型比较

### 4. 可解释性分析

**`interpretability.py`**
- `SHAPAnalyzer` - SHAP值分析
- `ALEAnalyzer` - 累积局部效应分析
- 特征重要性排序
- 时变特征贡献
- 分市场状态分析

### 5. 可视化

**`visualization.py`**
- `VolatilityVisualizer` - 波动率可视化
- RV时间序列图
- 预测结果对比图
- CumSFE累积误差图
- 特征重要性图
- 模型性能对比图

### 6. 数据库结构

**`database_schema.sql`**
- price_data - 价格数据表
- rv_measures - RV测度表
- external_factors - 外部因子表
- models - 模型信息表
- predictions - 预测结果表
- model_performance - 模型性能表
- feature_importance - 特征重要性表
- mcs_results - MCS检验结果表
- cumsfe_data - CumSFE数据表

## 使用流程

### 第一步：安装依赖

```bash
pip install jqdatasdk pandas numpy scikit-learn xgboost lightgbm catboost shap matplotlib
```

### 第二步：下载数据

```bash
python data_pipeline.py
```

这将：
1. 登录聚宽平台
2. 下载碳酸锂期货5分钟数据
3. 计算已实现波动率
4. 保存到CSV和数据库

### 第三步：运行模型

```python
from data_pipeline import DataPipeline
from models import HARRVModel
from ml_models import XGBoostModel

# 加载数据
pipeline = DataPipeline()
rv_data = pipeline.get_data_for_modeling()

# 训练HAR-RV模型
har = HARRVModel()
har.fit(rv_data['RV'])

# 训练XGBoost模型
xgb = XGBoostModel()
X, y = xgb.prepare_features(rv_data['RV'])
xgb.fit(X, y)
```

### 第四步：可解释性分析

```python
from interpretability import SHAPAnalyzer

# SHAP分析
analyzer = SHAPAnalyzer(xgb.model, feature_names=X.columns)
analyzer.fit_explainer(X)
shap_values = analyzer.calculate_shap_values(X)
importance = analyzer.get_feature_importance()
```

### 第五步：可视化

```python
from visualization import VolatilityVisualizer

viz = VolatilityVisualizer()
viz.plot_rv_series(rv_data['RV'], save_path='rv_series.png')
viz.plot_feature_importance(importance, save_path='importance.png')
```

## 数据说明

### 碳酸锂期货合约

- **主力合约代码**: LC8888.GFEX
- **交易所**: 广州期货交易所（GFEX）
- **上市日期**: 2023年7月21日
- **交易时间**: 
  - 日盘: 9:00-10:15, 10:30-11:30, 13:30-15:00
  - 夜盘: 21:00-23:00

### 数据频率

- 5分钟数据（用于计算日内RV）
- 日度数据（用于低频分析）

### 数据字段

- open: 开盘价
- high: 最高价
- low: 最低价
- close: 收盘价
- volume: 成交量
- open_interest: 持仓量

## 注意事项

1. **账号限制**: 试用账号每日流量限制100万条
2. **数据范围**: 试用账号可获取前15个月至前3个月的历史数据
3. **网络要求**: 需要联网访问聚宽服务器
4. **数据更新**: 建议定期运行下载脚本更新数据

## 故障排除

### 登录失败

```python
# 检查账号密码
from jqdatasdk import auth
auth('15171587952', 'Lymqxynwgx1')
```

### 数据获取失败

- 检查网络连接
- 确认账号未过期
- 检查是否超出流量限制

### 缺少依赖

```bash
pip install jqdatasdk
```

## 参考文献

- Andersen, T. G., & Bollerslev, T. (1998)
- Barndorff-Nielsen, O. E., & Shephard, N. (2002, 2004, 2008)
- Corsi, F. (2009)
- Engle, R. F., Ghysels, E., & Sohn, B. (2013)
- Christensen, K., Siggaard, M., & Veliyev, B. (2023)
- 冯凌秉等 (2025)
