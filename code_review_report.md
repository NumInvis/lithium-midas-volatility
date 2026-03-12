# 代码检阅报告

## 一、论文核心方法总结

### 1. Christensen et al. (2023) - 机器学习方法
**核心贡献：**
- 比较了多种ML模型：Ridge、LASSO、ElasticNet、Random Forest、XGBoost、神经网络
- 提出累积局部效应（ALE）方法评估变量重要性
- 发现ML模型在更长预测周期中表现更优
- 能捕捉额外预测变量的增量信息

**关键发现：**
- ML模型优于HAR模型
- 优势在更长预测周期中更显著
- 能捕捉非线性关系和交互作用

### 2. 马嫣然等 (2024) - GARCH-MIDAS原油研究
**核心贡献：**
- 构建六类预测因子：供需、市场金融化、汇率、商品市场、宏观经济、事件因子
- 应用GARCH-MIDAS模型
- 发现不同时间尺度下驱动因素的差异性

**关键发现：**
- 短期和中期：事件预测因子起主导作用
- 长期：供需因子是关键

### 3. 冯凌秉等 (2025) - GBDT贵金属期货研究
**核心贡献：**
- 比较GBDT模型：XGBoost、LightGBM、CatBoost
- 融合SHAP值进行可解释性分析
- 采用向前一步滚动算法

**评估指标：**
- RMSE、MAE、QLIKE
- R²oos、CW统计量
- DM检验、MCS检验
- CumSFE曲线

**关键发现：**
- GBDT模型表现优异
- 市场情绪变量关键作用
- 不同市场条件下变量贡献异质性

---

## 二、现有代码检阅

### 已实现的模块

#### ✅ data_collection.py
- 聚宽数据获取接口
- 已实现波动率计算
- 夜盘数据分离
- 主力合约处理

**问题：**
- 缺少数据缓存机制
- 没有数据质量检查
- 缺少缺失值处理

#### ✅ rv_measures.py
- 标准RV (Andersen & Bollerslev, 1998)
- 双幂变差BV (Barndorff-Nielsen & Shephard, 2004)
- 跳跃检测
- 已实现半方差 (Barndorff-Nielsen et al., 2008)
- 已实现核估计
- 两尺度RV (Zhang et al., 2005)

**问题：**
- 缺少RV标准化处理
- 没有异常值检测
- 缺少RV对数变换选项

#### ✅ models.py
- HAR-RV模型 (Corsi, 2009)
- GARCH-MIDAS模型 (Engle et al., 2013)
- 基础评估指标

**问题：**
- ❌ 缺少机器学习模型（XGBoost、LightGBM、CatBoost）
- ❌ 缺少SHAP可解释性分析
- ❌ 缺少MCS检验实现
- ❌ 缺少CumSFE曲线计算
- GARCH-MIDAS优化可能不稳定

---

## 三、缺失的关键组件

### 1. 机器学习模型
```python
# 需要添加：
- XGBoostRegressor
- LightGBMRegressor
- CatBoostRegressor
- RandomForestRegressor
- ElasticNetCV
```

### 2. 可解释性分析
```python
# 需要添加：
- SHAP值计算
- 特征重要性排序
- ALE (Accumulated Local Effects)
- 部分依赖图 (PDP)
```

### 3. 统计检验
```python
# 需要添加：
- MCS检验 (Model Confidence Set)
- CumSFE曲线
- 方向准确率 (Directional Accuracy)
- PT检验 (Pesaran-Timmermann)
```

### 4. 数据库结构
```python
# 需要设计：
- SQLite数据库
- 数据表：prices, rv_measures, predictions, model_performance
- 元数据表：models, features
```

### 5. 可视化分析
```python
# 需要添加：
- RV时间序列图
- 预测vs实际对比图
- CumSFE曲线图
- SHAP值力图 (force plot)
- 特征重要性条形图
```

---

## 四、改进计划

### 阶段1：数据库设计
1. 设计SQLite数据库结构
2. 实现数据导入导出功能
3. 添加数据版本控制

### 阶段2：完善模型
1. 实现GBDT模型（XGBoost、LightGBM、CatBoost）
2. 添加超参数调优
3. 实现滚动预测框架

### 阶段3：可解释性
1. 集成SHAP库
2. 实现特征重要性分析
3. 添加可视化工具

### 阶段4：统计检验
1. 实现MCS检验
2. 添加CumSFE计算
3. 完善评估指标体系

### 阶段5：可视化
1. 创建可视化模块
2. 生成LaTeX可用图表
3. 添加交互式图表选项

---

## 五、文献引用检查

### 已正确引用的文献：
- ✅ Andersen & Bollerslev (1998)
- ✅ Barndorff-Nielsen & Shephard (2002, 2004, 2008)
- ✅ Corsi (2009)
- ✅ Engle et al. (2013)
- ✅ Zhang et al. (2005)

### 需要补充引用的文献：
- ⚠️ Christensen et al. (2023) - ML方法
- ⚠️ 冯凌秉等 (2025) - GBDT和SHAP
- ⚠️ Hansen et al. (2011) - MCS检验
- ⚠️ Diebold & Mariano (1995) - DM检验

---

## 六、代码结构建议

```
code/
├── data/
│   ├── __init__.py
│   ├── database.py          # 数据库操作
│   ├── collection.py        # 数据获取
│   └── preprocessing.py     # 数据预处理
├── features/
│   ├── __init__.py
│   ├── rv_measures.py       # RV测度（已有）
│   └── external_factors.py  # 外部因子
├── models/
│   ├── __init__.py
│   ├── har.py              # HAR模型（已有）
│   ├── garch_midas.py      # GARCH-MIDAS（已有）
│   ├── ml_models.py        # 机器学习模型（新增）
│   └── ensemble.py         # 集成模型（新增）
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py          # 评估指标（已有，需扩展）
│   ├── statistical_tests.py # 统计检验（新增）
│   └── interpretability.py  # 可解释性（新增）
├── visualization/
│   ├── __init__.py
│   ├── plots.py            # 可视化（新增）
│   └── latex_export.py     # LaTeX导出（新增）
├── pipeline/
│   ├── __init__.py
│   └── main.py             # 主流程
└── config/
    ├── __init__.py
    └── settings.py         # 配置文件
```

---

## 七、下一步行动

1. **立即行动**：设计数据库结构
2. **高优先级**：实现GBDT模型
3. **中优先级**：添加SHAP可解释性
4. **低优先级**：完善可视化
