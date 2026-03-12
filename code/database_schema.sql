-- 碳酸锂期货波动率预测数据库结构
-- 基于MIDAS和机器学习模型

-- 1. 价格数据表 (高频数据)
CREATE TABLE IF NOT EXISTS price_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,                    -- 合约代码
    timestamp DATETIME NOT NULL,             -- 时间戳
    open REAL,                               -- 开盘价
    high REAL,                               -- 最高价
    low REAL,                                -- 最低价
    close REAL NOT NULL,                     -- 收盘价
    volume INTEGER,                          -- 成交量
    open_interest INTEGER,                   -- 持仓量
    session TEXT,                            -- 交易时段 (day/night)
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(symbol, timestamp)
);

CREATE INDEX idx_price_symbol_time ON price_data(symbol, timestamp);

-- 2. 已实现波动率测度表
CREATE TABLE IF NOT EXISTS rv_measures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date DATE NOT NULL,                      -- 日期
    symbol TEXT NOT NULL,                    -- 合约代码
    
    -- 基础RV测度
    rv REAL,                                 -- 标准已实现波动率
    rv_log REAL,                             -- 对数RV
    rv_sqrt REAL,                            -- 平方根RV
    
    -- 半方差
    rv_pos REAL,                             -- 正半方差
    rv_neg REAL,                             -- 负半方差
    rs_ratio REAL,                           -- 正负半方差比率
    
    -- 跳跃成分
    bv REAL,                                 -- 双幂变差
    jump REAL,                               -- 跳跃成分
    jump_significant INTEGER,                -- 跳跃是否显著 (0/1)
    jump_ratio REAL,                         -- 跳跃占比
    
    -- 其他测度
    rv_kernel REAL,                          -- 核估计RV
    rv_tsrv REAL,                            -- 两尺度RV
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(date, symbol)
);

CREATE INDEX idx_rv_date_symbol ON rv_measures(date, symbol);

-- 3. 外部因子数据表
CREATE TABLE IF NOT EXISTS external_factors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date DATE NOT NULL,                      -- 日期
    
    -- 产业链因子
    lithium_spot_price REAL,                 -- 碳酸锂现货价格
    lithium_hydroxide_price REAL,            -- 氢氧化锂价格
    cobalt_price REAL,                       -- 钴价格
    nickel_price REAL,                       -- 镍价格
    
    -- 需求端因子
    ev_sales REAL,                           -- 新能源汽车销量
    battery_installation REAL,               -- 动力电池装机量
    
    -- 供给端因子
    lithium_production REAL,                 -- 碳酸锂产量
    lithium_import REAL,                     -- 锂辉石进口量
    spodumene_price REAL,                    -- 锂辉石价格
    
    -- 宏观金融因子
    m2_growth REAL,                          -- M2增速
    pmi REAL,                                -- PMI指数
    industrial_added_value REAL,             -- 工业增加值
    exchange_rate REAL,                      -- 人民币汇率
    sh300_volatility REAL,                   -- 沪深300波动率
    
    -- 市场情绪因子
    baidu_index REAL,                        -- 百度搜索指数
    futures_oi_change REAL,                  -- 期货持仓量变化
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(date)
);

CREATE INDEX idx_factors_date ON external_factors(date);

-- 4. 模型信息表
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,                -- 模型名称
    model_type TEXT NOT NULL,                -- 模型类型 (HAR/GARCH_MIDAS/ML)
    model_version TEXT,                      -- 版本
    hyperparameters TEXT,                    -- 超参数 (JSON格式)
    description TEXT,                        -- 描述
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 5. 预测结果表
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,               -- 模型ID
    date DATE NOT NULL,                      -- 预测日期
    symbol TEXT NOT NULL,                    -- 合约代码
    
    -- 预测值
    predicted_rv REAL,                       -- 预测RV
    actual_rv REAL,                          -- 实际RV
    
    -- 预测区间
    pred_lower_95 REAL,                      -- 95%置信区间下限
    pred_upper_95 REAL,                      -- 95%置信区间上限
    
    -- 训练信息
    train_start_date DATE,                   -- 训练开始日期
    train_end_date DATE,                     -- 训练结束日期
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (model_id) REFERENCES models(id),
    UNIQUE(model_id, date, symbol)
);

CREATE INDEX idx_pred_model_date ON predictions(model_id, date);

-- 6. 模型性能评估表
CREATE TABLE IF NOT EXISTS model_performance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,               -- 模型ID
    evaluation_date DATE NOT NULL,           -- 评估日期
    
    -- 样本期间
    start_date DATE,                         -- 开始日期
    end_date DATE,                           -- 结束日期
    
    -- 评估指标
    rmse REAL,                               -- 均方根误差
    mae REAL,                                -- 平均绝对误差
    mse REAL,                                -- 均方误差
    qlike REAL,                              -- QLIKE损失
    r2_oos REAL,                             -- 样本外R²
    cw_stat REAL,                            -- Clark-West统计量
    cw_pvalue REAL,                          -- CW检验p值
    
    -- 方向准确率
    directional_accuracy REAL,               -- 方向准确率
    pt_stat REAL,                            -- Pesaran-Timmermann统计量
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (model_id) REFERENCES models(id),
    UNIQUE(model_id, evaluation_date)
);

-- 7. 特征重要性表 (SHAP值)
CREATE TABLE IF NOT EXISTS feature_importance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,               -- 模型ID
    feature_name TEXT NOT NULL,              -- 特征名称
    date DATE,                               -- 日期 (可为空表示全局重要性)
    
    -- SHAP值统计
    shap_mean REAL,                          -- 平均SHAP值
    shap_std REAL,                           -- SHAP值标准差
    importance_rank INTEGER,                 -- 重要性排名
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (model_id) REFERENCES models(id),
    UNIQUE(model_id, feature_name, date)
);

-- 8. MCS检验结果表
CREATE TABLE IF NOT EXISTS mcs_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    evaluation_date DATE NOT NULL,           -- 评估日期
    loss_function TEXT NOT NULL,             -- 损失函数 (MSE/MAE/QLIKE)
    alpha REAL DEFAULT 0.1,                  -- 显著性水平
    
    -- 模型集合
    model_set TEXT NOT NULL,                 -- 参与检验的模型ID列表 (JSON)
    included_models TEXT,                    -- 纳入MCS的模型ID列表 (JSON)
    excluded_models TEXT,                    -- 排除的模型ID列表 (JSON)
    
    -- 检验统计量
    p_values TEXT,                           -- 各模型p值 (JSON)
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(evaluation_date, loss_function, alpha)
);

-- 9. CumSFE数据表
CREATE TABLE IF NOT EXISTS cumsfe_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_id INTEGER NOT NULL,               -- 模型ID
    benchmark_model_id INTEGER NOT NULL,     -- 基准模型ID
    date DATE NOT NULL,                      -- 日期
    
    -- CumSFE值
    cumsfe REAL,                             -- 累积预测误差平方差
    daily_sfe REAL,                          -- 当日预测误差平方差
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (model_id) REFERENCES models(id),
    FOREIGN KEY (benchmark_model_id) REFERENCES models(id),
    UNIQUE(model_id, benchmark_model_id, date)
);

CREATE INDEX idx_cumsfe_model ON cumsfe_data(model_id, benchmark_model_id);

-- 10. 数据版本控制表
CREATE TABLE IF NOT EXISTS data_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    table_name TEXT NOT NULL,                -- 表名
    version TEXT NOT NULL,                   -- 版本号
    description TEXT,                        -- 描述
    record_count INTEGER,                    -- 记录数
    checksum TEXT,                           -- 校验和
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 插入初始模型数据
INSERT OR IGNORE INTO models (model_name, model_type, description) VALUES
('HAR-RV', 'HAR', '异质自回归已实现波动率模型 (Corsi, 2009)'),
('GARCH-MIDAS', 'GARCH_MIDAS', 'GARCH-MIDAS混频模型 (Engle et al., 2013)'),
('XGBoost', 'ML', '极端梯度提升树模型'),
('LightGBM', 'ML', '轻量级梯度提升树模型'),
('CatBoost', 'ML', '类别特征梯度提升树模型'),
('RandomForest', 'ML', '随机森林模型'),
('ElasticNet', 'ML', '弹性网络回归模型');
