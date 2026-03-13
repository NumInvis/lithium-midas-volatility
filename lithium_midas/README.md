# Lithium-MIDAS: 碳酸锂期货波动率预测系统

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **基于混频数据抽样（MIDAS）的碳酸锂期货市场波动率预测研究**

这是一个专业级的开源金融计量经济学项目，实现了完整的碳酸锂期货波动率预测分析框架，包括MIDAS模型、GARCH-MIDAS、HAR-RV、机器学习模型、LSTM神经网络以及混合模型。

## 核心特性

### 模型实现
- **MIDAS核心**: Beta多项式、指数Almon滞后、阶梯函数、线性衰减四种权重函数
- **GARCH-MIDAS**: Engle et al. (2013) 双成分波动率模型
- **HAR-RV**: Corsi (2009) 异质自回归已实现波动率模型
- **机器学习**: XGBoost、LightGBM、CatBoost、Random Forest、Elastic Net、SVR
- **深度学习**: LSTM + 注意力机制（自注意力、时序注意力、多头注意力）
- **混合模型**: GARCH-MIDAS-ML组合策略（两步法、级联、集成、堆叠）

### 统计检验
- **Diebold-Mariano (DM) 检验**: 预测精度比较
- **Model Confidence Set (MCS)**: 模型置信集
- **Clark-West (CW) 检验**: 嵌套模型比较
- **Pesaran-Timmermann (PT) 检验**: 方向准确性

### 数据管道
- **JoinQuant集成**: 完整的聚宽数据获取与处理
- **已实现波动率**: RV、BV、跳跃、半方差计算
- **特征工程**: 技术指标、日历效应、市场微观结构特征

### 可视化与报告
- **Web界面**: 专业级Flask应用（端口4020）
- **LaTeX报告**: 自动生成学术风格PDF报告
- **交互式图表**: Plotly可视化

## 快速开始

### 安装

```bash
# 克隆仓库
git clone https://github.com/yourusername/lithium-midas.git
cd lithium-midas

# 创建虚拟环境
python -m venv venv

# 激活环境
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 配置

编辑 `config.yaml` 文件：

```yaml
# 聚宽账号配置
joinquant:
  username: "your_username"
  password: "your_password"

# 数据配置
data:
  symbol: "LC8888.GFEX"  # 碳酸锂主力合约
  start_date: "2024-01-01"
  end_date: "2025-12-31"
```

### 运行Web界面

```bash
python -m lithium_midas.web.app
```

访问 http://localhost:4020

### 命令行使用

```python
from lithium_midas.data.data_pipeline import DataPipeline
from lithium_midas.models.garch_midas import GARCHMIDAS
from lithium_midas.models.har_rv import HARRV

# 1. 获取数据
pipeline = DataPipeline()
data = pipeline.run_full_pipeline()

# 2. 训练GARCH-MIDAS
model = GARCHMIDAS()
result = model.fit(data['returns'], data['rv_daily'])
forecast = model.forecast(data['returns'], data['rv_daily'], steps=5)

# 3. 训练HAR-RV
har = HARRV()
har_result = har.fit(data['rv_daily'])
har_forecast = har.forecast(data['rv_daily'], steps=5)
```

## 项目结构

```
lithium_midas/
├── README.md                 # 项目说明
├── requirements.txt          # Python依赖
├── config.yaml              # 配置文件
├── setup.py                 # 安装脚本
├── 
├── models/                  # 模型实现
│   ├── __init__.py
│   ├── midas_core.py       # MIDAS核心
│   ├── garch_midas.py      # GARCH-MIDAS
│   ├── har_rv.py           # HAR-RV
│   ├── ml_models.py        # 机器学习
│   ├── lstm_model.py       # LSTM神经网络
│   ├── hybrid_model.py     # 混合模型
│   └── statistical_tests.py # 统计检验
│
├── data/                    # 数据处理
│   ├── __init__.py
│   └── data_pipeline.py    # 数据管道
│
├── features/                # 特征工程
│   ├── __init__.py
│   └── feature_engineering.py
│
├── report/                  # 报告生成
│   ├── __init__.py
│   └── latex_generator.py  # LaTeX生成器
│
├── web/                     # Web界面
│   ├── app.py              # Flask后端
│   └── templates/
│       └── index.html      # 前端界面
│
├── tests/                   # 单元测试
│   └── test_models.py
│
├── examples/                # 示例脚本
│   ├── basic_usage.py
│   ├── model_comparison.py
│   └── full_pipeline.py
│
└── docs/                    # 文档
    ├── api_reference.md
    ├── theory.md
    └── tutorial.md
```

## 学术背景

### 核心文献

1. **Ghysels, E., Santa-Clara, P., & Valkanov, R. (2004)**. "The MIDAS Touch: Mixed Data Sampling Regression Models." *Working Paper*.

2. **Ghysels, E., Sinko, A., & Valkanov, R. (2007)**. "MIDAS Regressions: Further Results and New Directions." *Econometric Reviews*, 26(1), 53-90.

3. **Engle, R. F., Ghysels, E., & Sohn, B. (2013)**. "Stock Market Volatility and Macroeconomic Fundamentals." *Review of Economics and Statistics*, 95(3), 776-797.

4. **Corsi, F. (2009)**. "A Simple Approximate Long-Memory Model of Realized Volatility." *Journal of Financial Econometrics*, 7(2), 174-196.

5. **Andersen, T. G., Bollerslev, T., & Diebold, F. X. (2007)**. "Roughing It Up: Including Jump Components in the Measurement, Modeling, and Forecasting of Return Volatility." *The Review of Economics and Statistics*, 89(4), 701-720.

## API参考

### MIDAS核心

```python
from lithium_midas.models.midas_core import MIDASRegressor, WeightFunction

# 创建MIDAS回归器
model = MIDASRegressor(
    weight_function=WeightFunction.BETA,
    n_lags=252,
    normalize=True
)

# 拟合模型
model.fit(X_low_freq, X_high_freq, y)

# 预测
y_pred = model.predict(X_low_freq_new, X_high_freq_new)
```

### GARCH-MIDAS

```python
from lithium_midas.models.garch_midas import GARCHMIDAS, GARCHMIDASConfig

# 配置
config = GARCHMIDASConfig(
    p=1, q=1,                    # GARCH阶数
    m=12,                        # MIDAS滞后阶数
    weight_function='beta',      # 权重函数
    use_realized_vol=True        # 使用RV
)

# 创建模型
model = GARCHMIDAS(config)

# 拟合与预测
result = model.fit(returns, rv_daily)
forecast = model.forecast(returns, rv_daily, steps=5)
```

### HAR-RV

```python
from lithium_midas.models.har_rv import HARRV

# 创建模型
har = HARRV(use_bv=True, use_jump=True)

# 拟合
result = har.fit(rv_daily, bv=bv, jump=jump)

# 滚动预测
forecasts = har.rolling_forecast(rv_daily, train_size=500, steps=5)
```

### 机器学习

```python
from lithium_midas.models.ml_models import MLPipeline, MLConfig

# 配置
config = MLConfig(
    model_types=['xgboost', 'lightgbm', 'catboost'],
    cv_folds=5,
    use_feature_selection=True
)

# 创建管道
pipeline = MLPipeline(config)

# 训练与评估
results = pipeline.train_and_evaluate(X_train, y_train, X_test, y_test)
```

### LSTM

```python
from lithium_midas.models.lstm_model import LSTMVolatilityModel, LSTMConfig

# 配置
config = LSTMConfig(
    hidden_size=128,
    num_layers=2,
    attention_type='self',       # 'self', 'temporal', 'multihead'
    dropout=0.2
)

# 创建模型
model = LSTMVolatilityModel(config)

# 训练
history = model.fit(X_train, y_train, epochs=100)

# 预测
y_pred = model.predict(X_test)
```

### 混合模型

```python
from lithium_midas.models.hybrid_model import GARCHMIDASMLHybrid, HybridConfig, HybridStrategy

# 配置
config = HybridConfig(
    strategy=HybridStrategy.STACKING,
    ml_model_types=['xgboost', 'lightgbm'],
    meta_learner='ridge'
)

# 创建混合模型
hybrid = GARCHMIDASMLHybrid(config)

# 训练
result = hybrid.fit(returns, X_high_freq, X_ml_features)

# 预测
forecast = hybrid.predict(returns, X_high_freq, X_ml_features)
```

## 统计检验

```python
from lithium_midas.models.statistical_tests import (
    diebold_mariano_test,
    model_confidence_set,
    clark_west_test,
    pesaran_timmermann_test
)

# DM检验
dm_stat, p_value = diebold_mariano_test(actual, forecast1, forecast2)

# MCS
mcs_result = model_confidence_set(losses, alpha=0.1)

# CW检验
cw_stat, p_value = clark_west_test(actual, nested_forecast, encompassing_forecast)

# PT检验
pt_stat, p_value = pesaran_timmermann_test(actual, forecast)
```

## 贡献指南

欢迎贡献！请遵循以下步骤：

1. Fork本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建Pull Request

## 许可证

本项目采用MIT许可证 - 详见 [LICENSE](LICENSE) 文件

## 联系方式

- 项目维护者: [Your Name]
- 邮箱: [your.email@example.com]
- 项目链接: https://github.com/yourusername/lithium-midas

## 致谢

- 感谢Ghysels教授及其团队在MIDAS领域的开创性工作
- 感谢JoinQuant（聚宽）提供的数据支持
- 感谢开源社区的所有贡献者

---

**免责声明**: 本项目仅供学术研究使用，不构成任何投资建议。金融市场有风险，投资需谨慎。
