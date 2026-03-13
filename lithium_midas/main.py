#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
碳酸锂期货波动率预测系统 - 主入口
基于研究思路过程.tex方法论彻底重构
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.data_manager import DataManager
from models.core_models import VolatilityPredictor
from models.garch_midas import GARCH_MIDAS_Predictor
from report.latex_writer import LaTeXReportGenerator
from utils.database import DatabaseManager
from utils.config import config


def main():
    print("=" * 70)
    print("碳酸锂期货波动率预测系统")
    print("基于混频数据抽样（MIDAS）的研究方法论")
    print("=" * 70)
    print()
    
    print("[1/4] 初始化数据管理器...")
    data_manager = DataManager(db_path=config.DB_PATH)
    
    print("[2/4] 从数据库加载数据...")
    price_df, rv_df, X, y = data_manager.get_full_dataset(
        symbol="LC.XSGE",
        start_date="2023-07-21",
        end_date="2026-03-13",
        frequency="15m",
        jq_username=config.JQ_USERNAME,
        jq_password=config.JQ_PASSWORD
    )
    
    print(f"   - 价格数据: {len(price_df)} 条")
    print(f"   - RV数据: {len(rv_df)} 条")
    print(f"   - 特征矩阵: {X.shape[0]} 样本, {X.shape[1]} 特征")
    print()
    
    print("[3/4] 初始化预测器并训练模型...")
    predictor = VolatilityPredictor(db_path=config.DB_PATH)
    
    if 'date' in rv_df.columns:
        dates = rv_df['date']
    else:
        dates = rv_df.index
    
    results = predictor.run_all_models(
        X, y, dates,
        window_size=min(50, len(X) // 3),
        save_to_db=True
    )
    
    print("   训练 GARCH-MIDAS 模型...")
    garch_midas_pred = GARCH_MIDAS_Predictor(midas_lags=12, midas_type='beta')
    garch_midas_results = garch_midas_pred.run(
        X, y, dates,
        window_size=min(220, len(X) // 2),
        use_exog=True
    )
    results['GARCH-MIDAS'] = garch_midas_results
    
    print("   模型性能:")
    for name in results:
        if name != 'all_predictions' and name != 'statistical_tests' and 'metrics' in results[name]:
            m = results[name]['metrics']
            print(f"   - {name}: RMSE={m['rmse']:.6f}, MAE={m['mae']:.6f}, QLIKE={m['qlike']:.6f}")
    print()
    
    if 'statistical_tests' in results:
        print("   统计检验结果:")
        if 'mcs' in results['statistical_tests']:
            mcs = results['statistical_tests']['mcs']
            print(f"   - MCS包含模型: {', '.join(mcs['included_models'])}")
        if 'dm_tests' in results['statistical_tests']:
            print("   - DM检验（p值<0.05表示显著差异）:")
            for key, val in list(results['statistical_tests']['dm_tests'].items())[:3]:
                print(f"     * {key}: DM={val['dm_stat']:.4f}, p={val['p_value']:.4f}")
    print()
    
    print("[4/4] 生成LaTeX学术报告...")
    latex_generator = LaTeXReportGenerator()
    
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"lithium_volatility_report_{timestamp}.tex"
    
    latex_generator.generate_report(results, rv_df, output_path=report_path)
    
    print()
    print("=" * 70)
    print("✅ 系统测试完成！")
    print(f"📄 LaTeX报告: {report_path}")
    print(f"💾 数据库: {config.DB_PATH}")
    print("=" * 70)
    print()
    print("启动Web界面请运行: cd web && python app.py")
    print()


if __name__ == "__main__":
    main()
