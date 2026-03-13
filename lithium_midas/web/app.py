from flask import Flask, render_template, request, jsonify, send_file
import sys
import os
from datetime import datetime
import uuid
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.data_manager import DataManager
from models.core_models import VolatilityPredictor
from report.latex_writer import LaTeXReportGenerator
from utils.database import DatabaseManager

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False

data_manager = DataManager(db_path="lithium_volatility.db")
predictor = VolatilityPredictor(db_path="lithium_volatility.db")
latex_generator = LaTeXReportGenerator()
db = DatabaseManager(db_path="lithium_volatility.db")

global_results = None
global_rv_df = None
global_X = None
global_y = None
global_price_df = None


@app.route('/')
def index():
    return render_template('index_new.html')


@app.route('/api/data/fetch', methods=['POST'])
def fetch_data():
    try:
        data = request.json
        symbol = data.get('symbol', 'LC.XSGE')
        start_date = data.get('start_date', '2023-07-21')
        end_date = data.get('end_date', None)
        frequency = data.get('frequency', '15m')
        jq_username = data.get('jq_username', None)
        jq_password = data.get('jq_password', None)
        
        global global_price_df, global_rv_df, global_X, global_y
        
        price_df, rv_df, X, y = data_manager.get_full_dataset(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            frequency=frequency,
            jq_username=jq_username,
            jq_password=jq_password
        )
        
        global_price_df = price_df
        global_rv_df = rv_df
        global_X = X
        global_y = y
        
        return jsonify({
            'success': True,
            'message': '数据获取成功',
            'price_count': len(price_df),
            'rv_count': len(rv_df),
            'feature_count': X.shape[1],
            'sample_count': len(y)
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/models/train', methods=['POST'])
def train_models():
    try:
        global global_results, global_rv_df, global_X, global_y
        
        if global_X is None or global_y is None:
            return jsonify({'success': False, 'message': '请先获取数据'}), 400
        
        data = request.json
        window_size = data.get('window_size', 50)
        
        if 'date' in global_rv_df.columns:
            dates = global_rv_df['date']
        else:
            dates = global_rv_df.index
        
        results = predictor.run_all_models(
            global_X, 
            global_y, 
            dates,
            window_size=window_size,
            save_to_db=True
        )
        
        global_results = results
        
        model_performance = {}
        for name in results:
            if name != 'all_predictions' and 'metrics' in results[name]:
                model_performance[name] = results[name]['metrics']
        
        return jsonify({
            'success': True,
            'message': '模型训练成功',
            'performance': model_performance
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/report/generate', methods=['POST'])
def generate_report():
    try:
        global global_results, global_rv_df
        
        if global_results is None or global_rv_df is None:
            return jsonify({'success': False, 'message': '请先训练模型'}), 400
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"lithium_volatility_report_{timestamp}.tex"
        
        latex_generator.generate_report(
            global_results,
            global_rv_df,
            output_path=output_path
        )
        
        return jsonify({
            'success': True,
            'message': 'LaTeX报告生成成功',
            'file_path': output_path
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/data/price', methods=['GET'])
def get_price_data():
    try:
        symbol = request.args.get('symbol', 'LC.XSGE')
        df = db.get_price_data(symbol)
        
        records = []
        for _, row in df.iterrows():
            records.append({
                'timestamp': row['timestamp'].strftime("%Y-%m-%d %H:%M:%S") if hasattr(row['timestamp'], 'strftime') else str(row['timestamp']),
                'open': float(row['open']),
                'high': float(row['high']),
                'low': float(row['low']),
                'close': float(row['close']),
                'volume': float(row['volume'])
            })
        
        return jsonify({'success': True, 'data': records})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/data/rv', methods=['GET'])
def get_rv_data():
    try:
        df = db.get_rv_measures()
        
        records = []
        for _, row in df.iterrows():
            record = {'date': row['date'].strftime("%Y-%m-%d") if hasattr(row['date'], 'strftime') else str(row['date'])}
            for col in ['rv', 'rv_pos', 'rv_neg', 'bv', 'jump', 'rv_week', 'rv_month']:
                if col in row:
                    record[col] = float(row[col]) if pd.notna(row[col]) else None
            records.append(record)
        
        return jsonify({'success': True, 'data': records})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/models/performance', methods=['GET'])
def get_all_performance():
    try:
        df = db.get_all_performance()
        
        records = []
        for _, row in df.iterrows():
            records.append({
                'model_id': row['model_id'],
                'rmse': float(row['rmse']),
                'mae': float(row['mae']),
                'qlike': float(row['qlike']),
                'r2_oos': float(row['r2_oos']) if pd.notna(row['r2_oos']) else None,
                'doc_rate': float(row['doc_rate']) if pd.notna(row['doc_rate']) else None,
                'evaluation_date': row['evaluation_date']
            })
        
        return jsonify({'success': True, 'data': records})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/database/clear', methods=['POST'])
def clear_database():
    try:
        db.clear_all_data()
        return jsonify({'success': True, 'message': '数据库已清空'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500


if __name__ == '__main__':
    print("=" * 60)
    print("碳酸锂期货波动率预测系统")
    print("=" * 60)
    print("\n系统已启动，请访问: http://127.0.0.1:5000")
    print("\n主要功能:")
    print("  1. 获取数据 (15分钟高频数据)")
    print("  2. 训练模型 (HAR-RV、XGBoost、LightGBM、CatBoost)")
    print("  3. 查看结果 (模型性能对比)")
    print("  4. 生成报告 (LaTeX学术论文)")
    print("=" * 60)
    print()
    app.run(debug=True, host='127.0.0.1', port=5000)
