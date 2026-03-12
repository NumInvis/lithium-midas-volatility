# 基于混频数据抽样（MIDAS）的碳酸锂期货市场波动率预测

## 项目简介

本项目是基于混频数据抽样（MIDAS）方法的碳酸锂期货市场波动率预测研究。碳酸锂期货于2023年7月在广州期货交易所上市，作为新能源产业链的核心原材料，其价格波动对产业链上下游企业具有重大影响。

## 研究目标

1. 构建GARCH-MIDAS模型预测碳酸锂期货波动率
2. 识别影响碳酸锂波动率的关键预测因子
3. 对比机器学习模型（GBDT）与传统计量模型的预测性能
4. 分析不同市场状态下预测因子的动态重要性

## 项目结构

```
.
├── README.md                          # 项目说明
├── 研究思路过程.tex                    # LaTeX研究思路文档
├── 研究思路过程.pdf                    # PDF版本
├── code/                              # 代码文件夹
│   ├── README.md                      # 代码说明
│   ├── data_collection.py             # 数据获取模块
│   ├── rv_measures.py                 # 已实现波动率测度
│   ├── models.py                      # HAR-RV和GARCH-MIDAS模型
│   ├── ml_models.py                   # 机器学习模型(XGBoost/LightGBM/CatBoost)
│   ├── interpretability.py            # SHAP可解释性分析
│   ├── visualization.py               # 可视化图表生成
│   ├── database_schema.sql            # 数据库结构定义
│   └── requirements.txt               # Python依赖
├── papers/                            # 参考文献
│   └── (论文PDF文件)
└── .gitignore                         # Git忽略文件
```

## 核心方法

### 1. 已实现波动率测度

- **标准RV**: Andersen and Bollerslev (1998)
- **双幂变差(BV)**: Barndorff-Nielsen and Shephard (2004)
- **跳跃检测**: Barndorff-Nielsen and Shephard 检验
- **已实现半方差**: Barndorff-Nielsen et al. (2008)
- **两尺度RV**: Zhang et al. (2005)

### 2. 预测模型

- **HAR-RV**: Corsi (2009)
- **GARCH-MIDAS**: Engle et al. (2013)
- **XGBoost/LightGBM**: 梯度提升树模型
- **混合模型**: GARCH-MIDAS-ML

### 3. 评估方法

- RMSE, MAE, MSE, QLIKE
- Diebold-Mariano (DM) 检验
- Model Confidence Set (MCS) 检验
- 样本外 R²

## 数据来源

- **碳酸锂期货数据**: 广州期货交易所
- **高频数据**: 聚宽(JoinQuant)量化平台
- **合约代码**: LC8888.GFEX (主力连续合约)
- **上市日期**: 2023年7月21日

## 样本期间

- **训练期**: 2023年7月-2024年6月
- **测试期**: 2024年7月-2024年12月

## 安装与使用

### 环境要求

```bash
pip install -r code/requirements.txt
```

### 主要依赖

- pandas >= 1.5.0
- numpy >= 1.21.0
- scipy >= 1.9.0
- scikit-learn >= 1.1.0
- xgboost >= 1.6.0
- lightgbm >= 3.3.0
- shap >= 0.41.0

### 快速开始

```python
# 1. 数据获取
from code.data_collection import get_lithium_futures_data
df = get_lithium_futures_data(symbol='LC8888.GFEX', frequency='5m')

# 2. 计算RV
from code.rv_measures import RealizedVolatilityMeasures
rv_calc = RealizedVolatilityMeasures(df)
rv = rv_calc.standard_rv()

# 3. 模型预测
from code.models import HARRVModel
har = HARRVModel()
har.fit(rv)
predictions = har.rolling_predict(rv, window=100)
```

## 参考文献

### 核心文献

1. **Andersen, T. G., & Bollerslev, T. (1998)**. Answering the skeptics: Yes, standard volatility models do provide accurate forecasts. *International Economic Review*.

2. **Barndorff-Nielsen, O. E., & Shephard, N. (2002, 2004, 2008)**. 系列论文关于已实现波动率和双幂变差。

3. **Corsi, F. (2009)**. A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174-196.

4. **Engle, R. F., Ghysels, E., & Sohn, B. (2013)**. Stock market volatility and macroeconomic fundamentals. *Review of Economics and Statistics*, 95(3), 776-797.

5. **Christensen, K., Siggaard, M., & Veliyev, B. (2023)**. A machine learning approach to volatility. *Journal of Financial Econometrics*, 21(5), 1680-1727.

6. **马嫣然等 (2024)**. 谁是驱动中国原油期货价格波动的关键信息. *管理科学学报*, 27(1), 113-125.

7. **冯凌秉等 (2025)**. 中国贵金属期货市场的波动率预测——基于梯度提升树模型和可解释性工具的融合研究. *计量经济学报*, 5(2), 584-608.

## 研究局限性

1. **样本长度限制**: 碳酸锂期货2023年7月才上市，可用数据时间较短
2. **数据质量**: 高频数据可能存在市场微观结构噪声
3. **模型复杂度**: GARCH-MIDAS模型参数较多，在短样本下估计困难

## 贡献指南

欢迎提交Issue和Pull Request。对于重大变更，请先开Issue讨论。

## 许可证

MIT License

## 联系方式

如有问题或建议，欢迎通过GitHub Issues联系。

---

**免责声明**: 本项目仅供学术研究使用，不构成任何投资建议。期货市场风险较大，投资需谨慎。
