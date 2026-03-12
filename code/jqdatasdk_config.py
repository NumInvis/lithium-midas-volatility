"""
聚宽数据SDK配置
使用JQData在本地获取碳酸锂期货数据
"""

# 聚宽账号配置
JQDATA_ACCOUNT = {
    'username': '15171587952',
    'password': 'Lymqxynwgx1'
}

# 数据获取配置
DATA_CONFIG = {
    # 碳酸锂期货主力合约代码
    'symbol': 'LC8888.GFEX',
    
    # 数据起始日期（碳酸锂期货上市日期）
    'start_date': '2023-07-21',
    
    # 数据结束日期（默认今天）
    'end_date': None,
    
    # 数据频率: '1m', '5m', '15m', '30m', '60m', '1d'
    'frequency': '5m',
    
    # 数据字段
    'fields': ['open', 'high', 'low', 'close', 'volume', 'open_interest'],
    
    # 数据库路径
    'db_path': '../data/lithium_futures.db',
    
    # CSV导出路径
    'csv_path': '../data/'
}

# 外部因子配置
EXTERNAL_FACTORS = {
    # 产业链相关
    'related_symbols': {
        'cobalt': 'CO8888.XSGE',      # 钴期货（上期所）
        'nickel': 'NI8888.XSGE',      # 镍期货（上期所）
    },
    
    # 宏观指数
    'macro_indices': [
        '000300.XSHG',  # 沪深300
    ]
}
