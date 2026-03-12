# 碳酸锂期货波动率预测 - 代码模块

## 项目结构

```
code/
├── data_collection.py      # 数据获取模块
├── rv_measures.py          # 已实现波动率测度模块
├── models.py               # 预测模型模块
├── requirements.txt        # 依赖包列表
└── README.md              # 说明文档
```

## 模块说明

### 1. data_collection.py - 数据获取模块

用于从聚宽平台获取碳酸锂期货高频数据。

**主要功能:**
- `get_lithium_futures_data()`: 获取碳酸锂期货数据
- `calculate_realized_volatility()`: 计算已实现波动率
- `calculate_rv_with_night_session()`: 考虑夜盘的RV计算
- `get_main_contract_data()`: 获取主力合约数据并处理换月

**使用示例:**
```python
from data_collection import get_lithium_futures_data, calculate_realized_volatility

# 获取数据
df = get_lithium_futures_data(symbol='LC8888.GFEX', 
                               start_date='2023-07-21', 
                               frequency='5m')

# 计算RV
rv = calculate_realized_volatility(df)
```

### 2. rv_measures.py - 已实现波动率测度模块

实现文献中提到的各种RV计算方法。

**主要功能:**
- `standard_rv()`: 标准已实现波动率 (Andersen and Bollerslev, 1998)
- `bipower_variation()`: 双幂变差 (Barndorff-Nielsen and Shephard, 2004)
- `detect_jumps()`: 跳跃成分检测
- `realized_semivariance()`: 已实现半方差 (Barndorff-Nielsen et al., 2008)
- `realized_kernel()`: 已实现核估计
- `two_scale_rv()`: 两尺度已实现波动率 (Zhang et al., 2005)

**使用示例:**
```python
from rv_measures import RealizedVolatilityMeasures

# 初始化
rv_calc = RealizedVolatilityMeasures(df)

# 计算所有测度
all_measures = rv_calc.get_all_measures()

# 单独计算某项
rv = rv_calc.standard_rv()
jump_result = rv_calc.detect_jumps()
```

### 3. models.py - 预测模型模块

包含HAR-RV、GARCH-MIDAS等预测模型。

**主要功能:**
- `HARRVModel`: HAR-RV模型 (Corsi, 2009)
- `GARCHMIDAS`: GARCH-MIDAS模型 (Engle et al., 2013)
- `ModelEvaluation`: 模型评估工具类

**使用示例:**
```python
from models import HARRVModel, GARCHMIDAS, ModelEvaluation

# HAR-RV模型
har = HARRVModel()
params = har.fit(rv_series)
predictions = har.rolling_predict(rv_series, window=500)

# GARCH-MIDAS模型
garch_midas = GARCHMIDAS(K=22)
params = garch_midas.fit(returns, X=exog_vars)

# 模型评估
rmse = ModelEvaluation.rmse(actual, predicted)
dm_stat, p_value = ModelEvaluation.dm_test(actual, pred1, pred2)
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 数据来源

- **聚宽平台 (JoinQuant)**: 碳酸锂期货高频数据
  - 主力合约代码: LC8888.GFEX
  - 上市日期: 2023年7月21日
  - 交易时间: 日盘 9:00-15:00, 夜盘 21:00-23:00

## 注意事项

1. 聚宽平台的代码需要在聚宽研究环境中运行
2. 高频数据可能需要申请权限
3. 碳酸锂期货2023年7月才上市，样本量有限
4. 主力合约切换时需要处理换月跳空问题

## 参考文献

- Andersen, T. G., & Bollerslev, T. (1998). Answering the skeptics
- Barndorff-Nielsen, O. E., & Shephard, N. (2002, 2004, 2008)
- Corsi, F. (2009). A simple approximate long-memory model
- Engle, R. F., Ghysels, E., & Sohn, B. (2013). Stock market volatility
- Zhang, L., Mykland, P. A., & Aït-Sahalia, Y. (2005)
