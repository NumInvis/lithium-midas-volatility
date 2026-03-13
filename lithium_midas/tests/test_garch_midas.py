"""
单元测试套件
测试GARCH-MIDAS模型的核心功能
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.garch_midas import GARCH_MIDAS_Model, GARCH_MIDAS_Predictor


def test_beta_weights_sum_to_one():
    """测试 Beta 权重和为 1"""
    model = GARCH_MIDAS_Model(midas_lags=12)
    weights = model._beta_weights(omega=2.0)
    assert np.isclose(np.sum(weights), 1.0, rtol=1e-6)


def test_beta_weights_uniform():
    """测试 omega=1 时是均匀权重"""
    model = GARCH_MIDAS_Model(midas_lags=5)
    weights = model._beta_weights(omega=1.0)
    expected = np.ones(5) / 5
    assert np.allclose(weights, expected, rtol=1e-6)


def test_beta_weights_increasing():
    """测试 omega>1 时权重递增"""
    model = GARCH_MIDAS_Model(midas_lags=10)
    weights = model._beta_weights(omega=3.0)
    assert np.all(np.diff(weights) >= -1e-6)


def test_garch_midas_fit():
    """测试模型能正常拟合（用模拟数据）"""
    np.random.seed(42)
    n = 200
    
    rv = np.random.normal(0.001, 0.0005, n)
    rv = np.maximum(rv, 1e-10)
    
    exog_data = np.random.normal(0.001, 0.0003, n)
    exog_data = np.maximum(exog_data, 1e-10)
    
    model = GARCH_MIDAS_Model(midas_lags=12)
    model.fit(rv, exog_data, max_iter=500)
    
    assert model.params is not None
    assert model.m > 0
    assert model.omega > 0
    assert model.log_likelihood is not None
    assert not np.isnan(model.log_likelihood)


def test_garch_midas_predict():
    """测试模型预测功能"""
    np.random.seed(42)
    n = 200
    
    rv = np.random.normal(0.001, 0.0005, n)
    rv = np.maximum(rv, 1e-10)
    
    exog_data = np.random.normal(0.001, 0.0003, n)
    exog_data = np.maximum(exog_data, 1e-10)
    
    model = GARCH_MIDAS_Model(midas_lags=12)
    model.fit(rv, exog_data, max_iter=500)
    
    pred = model.predict(rv, exog_data, horizon=1)
    
    assert pred is not None
    assert pred > 0
    assert not np.isnan(pred)


def test_garch_midas_summary():
    """测试模型摘要功能"""
    np.random.seed(42)
    n = 200
    
    rv = np.random.normal(0.001, 0.0005, n)
    rv = np.maximum(rv, 1e-10)
    
    model = GARCH_MIDAS_Model(midas_lags=12)
    model.fit(rv, None, max_iter=500)
    
    summary = model.get_summary()
    
    assert 'mu' in summary
    assert 'm' in summary
    assert 'theta' in summary
    assert 'omega' in summary
    assert 'log_likelihood' in summary
    assert 'aic' in summary
    assert 'bic' in summary


def test_predictor_prepare_exog_data():
    """测试预测器的外生变量准备功能"""
    import pandas as pd
    
    n = 100
    X = pd.DataFrame({
        'rv_week': np.random.rand(n),
        'rv_month': np.random.rand(n),
        'other_col': np.random.rand(n)
    })
    
    predictor = GARCH_MIDAS_Predictor(midas_lags=12)
    exog_data = predictor.prepare_exog_data(X)
    
    assert exog_data is not None
    assert len(exog_data) == n


def test_predictor_rolling_forecast():
    """测试预测器的滚动预测功能"""
    import pandas as pd
    
    np.random.seed(42)
    n = 100
    window_size = 50
    
    X = pd.DataFrame({
        'rv_lag1': np.random.rand(n),
        'rv_week': np.random.rand(n),
        'rv_month': np.random.rand(n)
    })
    
    y = pd.Series(np.random.normal(0.001, 0.0005, n))
    y = y.apply(lambda x: max(x, 1e-10))
    
    dates = pd.date_range('2024-01-01', periods=n)
    
    predictor = GARCH_MIDAS_Predictor(midas_lags=12)
    predictions, actuals = predictor.rolling_forecast(
        X, y, window_size=window_size, use_exog=True
    )
    
    assert len(predictions) == n - window_size
    assert len(actuals) == n - window_size
    assert np.all(predictions > 0)
    assert np.all(actuals > 0)


def test_predictor_run():
    """测试预测器的完整运行功能"""
    import pandas as pd
    
    np.random.seed(42)
    n = 80
    window_size = 40
    
    X = pd.DataFrame({
        'rv_lag1': np.random.rand(n),
        'rv_week': np.random.rand(n),
        'rv_month': np.random.rand(n)
    })
    
    y = pd.Series(np.random.normal(0.001, 0.0005, n))
    y = y.apply(lambda x: max(x, 1e-10))
    
    dates = pd.date_range('2024-01-01', periods=n)
    
    predictor = GARCH_MIDAS_Predictor(midas_lags=12)
    results = predictor.run(X, y, dates, window_size=window_size, use_exog=True)
    
    assert 'metrics' in results
    assert 'rmse' in results['metrics']
    assert 'mae' in results['metrics']
    assert 'qlike' in results['metrics']
    assert 'predictions' in results
    assert 'actuals' in results


if __name__ == '__main__':
    print("=" * 60)
    print("GARCH-MIDAS 模型单元测试")
    print("=" * 60)
    
    tests_passed = 0
    tests_failed = 0
    
    test_functions = [
        test_beta_weights_sum_to_one,
        test_beta_weights_uniform,
        test_beta_weights_increasing,
        test_garch_midas_fit,
        test_garch_midas_predict,
        test_garch_midas_summary,
        test_predictor_prepare_exog_data,
        test_predictor_rolling_forecast,
        test_predictor_run
    ]
    
    for i, test_func in enumerate(test_functions, 1):
        try:
            print(f"\n[{i}/{len(test_functions)}] 测试: {test_func.__name__}")
            test_func()
            print("   ✓ 通过")
            tests_passed += 1
        except Exception as e:
            print(f"   ✗ 失败: {str(e)}")
            tests_failed += 1
    
    print("\n" + "=" * 60)
    print(f"测试完成: {tests_passed} 通过, {tests_failed} 失败")
    print("=" * 60)
    
    if tests_failed == 0:
        print("\n🎉 所有测试通过！")
    else:
        print(f"\n⚠️  有 {tests_failed} 个测试失败")
