# ✅ 数据获取成功！

## 数据获取结果

### 成功获取的数据

1. **碳酸锂期货日度数据**
   - 文件: `lithium_daily_data.csv`
   - 时间范围: 2024-12-02 至 2025-03-12
   - 数据条数: 66 个交易日
   - 字段: open, high, low, close, volume, open_interest

2. **碳酸锂期货5分钟高频数据**
   - 文件: `lithium_5min_data.csv`
   - 时间范围: 2025-03-03 至 2025-03-11
   - 数据条数: 315 条
   - 字段: open, high, low, close, volume, open_interest

3. **已实现波动率测度**
   - 文件: `rv_measures_real.csv`
   - 计算期间: 7 个交易日 (2025-03-03 至 2025-03-11)
   - 包含: RV, BV, Jump, RV_Pos, RV_Neg, RS_Ratio

### 数据分析结果

#### 价格统计
- 最新收盘价: 76,204.56 元/吨
- 期间最高价: 77,219.66 元/吨
- 期间最低价: 75,284.26 元/吨
- 价格波动幅度: 2.57%
- 平均成交量: 3,017 手
- 平均持仓量: 383,239 手

#### 波动率统计
- 平均RV: 0.0054%
- RV标准差: 0.0031%
- 最大RV: 0.0100% (2025-03-06)
- 最小RV: 0.0017% (2025-03-04)

#### 跳跃成分分析
- 平均跳跃占比: 8.53%
- 跳跃天数: 4 / 7

#### 非对称性分析
- 平均正半方差: 0.0032%
- 平均负半方差: 0.0021%
- 平均RS比率: 2.1935

### 生成的图表

所有图表保存在 `figures_real/` 目录：

1. `01_rv_series.png` - 已实现波动率时间序列
2. `02_rv_decomposition.png` - RV分解（RV、BV、Jump）
3. `03_price_trend.png` - 价格走势
4. `04_price_vs_rv.png` - 价格与RV对比
5. `05_semivariance.png` - 正负半方差
6. `06_jump_ratio.png` - 跳跃成分占比

### 数据报告

详细报告保存在 `figures_real/data_report.txt`

## 账号限制说明

**聚宽试用账号限制：**
- 数据范围: 2024-12-02 至 2025-12-09
- 每日流量: 100万条
- 历史数据: 只能获取最近3个月的数据

**如需更长时间的数据：**
- 联系聚宽客服升级正式账号
- 邮箱: jqdatasdk@joinquant.com
- 或访问官网购买付费套餐

## 使用流程

### 1. 安装依赖
```bash
pip install jqdatasdk pandas numpy matplotlib
```

### 2. 运行数据获取
```bash
python test_jqdata.py
```

### 3. 计算RV测度
```bash
python process_real_data.py
```

### 4. 生成可视化
```bash
python visualize_real_data.py
```

## 数据验证

所有数据均来自聚宽官方API：
- 合约代码: LC8888.GFEX (碳酸锂期货主力连续)
- 交易所: 广州期货交易所 (GFEX)
- 数据来源: 聚宽量化平台 (https://www.joinquant.com/)
