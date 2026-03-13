import sqlite3
import json
import pickle
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List
from datetime import datetime
import pandas as pd
import numpy as np
from pathlib import Path


@dataclass
class PriceData:
    symbol: str
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    frequency: str


@dataclass
class RVMeasure:
    date: str
    rv: float
    rv_pos: Optional[float] = None
    rv_neg: Optional[float] = None
    bv: Optional[float] = None
    jump: Optional[float] = None
    rv_week: Optional[float] = None
    rv_month: Optional[float] = None


@dataclass
class ModelInfo:
    model_id: str
    model_name: str
    model_type: str
    hyperparameters: str
    created_at: str
    model_object: Optional[bytes] = None


@dataclass
class Prediction:
    prediction_id: str
    model_id: str
    date: str
    predicted_rv: float
    actual_rv: Optional[float] = None


@dataclass
class ModelPerformance:
    performance_id: str
    model_id: str
    rmse: float
    mae: float
    qlike: float
    evaluation_date: str
    r2_oos: Optional[float] = None
    doc_rate: Optional[float] = None


@dataclass
class FeatureImportance:
    importance_id: str
    model_id: str
    feature_name: str
    importance_value: float
    shap_value: Optional[float] = None


class DatabaseManager:
    def __init__(self, db_path: str = "lithium_volatility.db"):
        self.db_path = db_path
        self._init_database()

    def _get_connection(self):
        return sqlite3.connect(self.db_path)

    def _init_database(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS price_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                frequency TEXT,
                UNIQUE(symbol, timestamp)
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS rv_measures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL UNIQUE,
                rv REAL,
                rv_pos REAL,
                rv_neg REAL,
                bv REAL,
                jump REAL,
                rv_week REAL,
                rv_month REAL
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS models (
                model_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                model_type TEXT NOT NULL,
                hyperparameters TEXT,
                created_at TEXT NOT NULL,
                model_object BLOB
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                prediction_id TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                date TEXT NOT NULL,
                predicted_rv REAL NOT NULL,
                actual_rv REAL,
                FOREIGN KEY (model_id) REFERENCES models(model_id)
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_performance (
                performance_id TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                rmse REAL,
                mae REAL,
                qlike REAL,
                r2_oos REAL,
                doc_rate REAL,
                evaluation_date TEXT NOT NULL,
                FOREIGN KEY (model_id) REFERENCES models(model_id)
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS feature_importance (
                importance_id TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                feature_name TEXT NOT NULL,
                importance_value REAL,
                shap_value REAL,
                FOREIGN KEY (model_id) REFERENCES models(model_id)
            )
        ''')
        
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_price_symbol ON price_data(symbol)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_price_timestamp ON price_data(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_pred_model ON predictions(model_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_pred_date ON predictions(date)')
        
        conn.commit()
        conn.close()

    def save_price_data(self, price_data: PriceData):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO price_data 
                (symbol, timestamp, open, high, low, close, volume, frequency)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                price_data.symbol, price_data.timestamp,
                price_data.open, price_data.high, price_data.low,
                price_data.close, price_data.volume, price_data.frequency
            ))
            conn.commit()
        finally:
            conn.close()

    def save_price_data_batch(self, price_data_list: List[PriceData]):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            for pd in price_data_list:
                cursor.execute('''
                    INSERT OR REPLACE INTO price_data 
                    (symbol, timestamp, open, high, low, close, volume, frequency)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    pd.symbol, pd.timestamp, pd.open, pd.high, pd.low,
                    pd.close, pd.volume, pd.frequency
                ))
            conn.commit()
        finally:
            conn.close()

    def get_price_data(self, symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        conn = self._get_connection()
        try:
            query = "SELECT * FROM price_data WHERE symbol = ?"
            params = [symbol]
            
            if start_date:
                query += " AND timestamp >= ?"
                params.append(start_date)
            if end_date:
                query += " AND timestamp <= ?"
                params.append(end_date)
            
            query += " ORDER BY timestamp"
            
            df = pd.read_sql_query(query, conn, params=params)
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            return df
        finally:
            conn.close()

    def save_rv_measure(self, rv_measure: RVMeasure):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO rv_measures 
                (date, rv, rv_pos, rv_neg, bv, jump, rv_week, rv_month)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                rv_measure.date, rv_measure.rv, rv_measure.rv_pos,
                rv_measure.rv_neg, rv_measure.bv, rv_measure.jump,
                rv_measure.rv_week, rv_measure.rv_month
            ))
            conn.commit()
        finally:
            conn.close()

    def save_rv_measures_batch(self, rv_measures: List[RVMeasure]):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            for rv in rv_measures:
                cursor.execute('''
                    INSERT OR REPLACE INTO rv_measures 
                    (date, rv, rv_pos, rv_neg, bv, jump, rv_week, rv_month)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    rv.date, rv.rv, rv.rv_pos, rv.rv_neg,
                    rv.bv, rv.jump, rv.rv_week, rv.rv_month
                ))
            conn.commit()
        finally:
            conn.close()

    def get_rv_measures(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> pd.DataFrame:
        conn = self._get_connection()
        try:
            query = "SELECT * FROM rv_measures"
            params = []
            
            if start_date or end_date:
                query += " WHERE"
                if start_date:
                    query += " date >= ?"
                    params.append(start_date)
                if end_date:
                    if start_date:
                        query += " AND"
                    query += " date <= ?"
                    params.append(end_date)
            
            query += " ORDER BY date"
            
            df = pd.read_sql_query(query, conn, params=params)
            if not df.empty:
                df['date'] = pd.to_datetime(df['date'])
            return df
        finally:
            conn.close()

    def save_model(self, model_info: ModelInfo):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO models 
                (model_id, model_name, model_type, hyperparameters, created_at, model_object)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                model_info.model_id, model_info.model_name, model_info.model_type,
                model_info.hyperparameters, model_info.created_at, model_info.model_object
            ))
            conn.commit()
        finally:
            conn.close()

    def get_model(self, model_id: str) -> Optional[ModelInfo]:
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("SELECT * FROM models WHERE model_id = ?", (model_id,))
            row = cursor.fetchone()
            if row:
                return ModelInfo(
                    model_id=row[0],
                    model_name=row[1],
                    model_type=row[2],
                    hyperparameters=row[3],
                    created_at=row[4],
                    model_object=row[5]
                )
            return None
        finally:
            conn.close()

    def save_prediction(self, prediction: Prediction):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO predictions 
                (prediction_id, model_id, date, predicted_rv, actual_rv)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                prediction.prediction_id, prediction.model_id,
                prediction.date, prediction.predicted_rv, prediction.actual_rv
            ))
            conn.commit()
        finally:
            conn.close()

    def save_predictions_batch(self, predictions: List[Prediction]):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            for pred in predictions:
                cursor.execute('''
                    INSERT OR REPLACE INTO predictions 
                    (prediction_id, model_id, date, predicted_rv, actual_rv)
                    VALUES (?, ?, ?, ?, ?)
                ''', (
                    pred.prediction_id, pred.model_id, pred.date,
                    pred.predicted_rv, pred.actual_rv
                ))
            conn.commit()
        finally:
            conn.close()

    def get_predictions(self, model_id: str) -> pd.DataFrame:
        conn = self._get_connection()
        try:
            query = "SELECT * FROM predictions WHERE model_id = ? ORDER BY date"
            df = pd.read_sql_query(query, conn, params=[model_id])
            if not df.empty:
                df['date'] = pd.to_datetime(df['date'])
            return df
        finally:
            conn.close()

    def save_performance(self, performance: ModelPerformance):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO model_performance 
                (performance_id, model_id, rmse, mae, qlike, r2_oos, doc_rate, evaluation_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                performance.performance_id, performance.model_id,
                performance.rmse, performance.mae, performance.qlike,
                performance.r2_oos, performance.doc_rate, performance.evaluation_date
            ))
            conn.commit()
        finally:
            conn.close()

    def get_performance(self, model_id: str) -> Optional[ModelPerformance]:
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("SELECT * FROM model_performance WHERE model_id = ?", (model_id,))
            row = cursor.fetchone()
            if row:
                return ModelPerformance(
                    performance_id=row[0],
                    model_id=row[1],
                    rmse=row[2],
                    mae=row[3],
                    qlike=row[4],
                    r2_oos=row[5],
                    doc_rate=row[6],
                    evaluation_date=row[7]
                )
            return None
        finally:
            conn.close()

    def get_all_performance(self) -> pd.DataFrame:
        conn = self._get_connection()
        try:
            query = "SELECT * FROM model_performance ORDER BY evaluation_date DESC"
            df = pd.read_sql_query(query, conn)
            return df
        finally:
            conn.close()

    def save_feature_importance(self, importance: FeatureImportance):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO feature_importance 
                (importance_id, model_id, feature_name, importance_value, shap_value)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                importance.importance_id, importance.model_id,
                importance.feature_name, importance.importance_value,
                importance.shap_value
            ))
            conn.commit()
        finally:
            conn.close()

    def save_feature_importance_batch(self, importances: List[FeatureImportance]):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            for imp in importances:
                cursor.execute('''
                    INSERT OR REPLACE INTO feature_importance 
                    (importance_id, model_id, feature_name, importance_value, shap_value)
                    VALUES (?, ?, ?, ?, ?)
                ''', (
                    imp.importance_id, imp.model_id, imp.feature_name,
                    imp.importance_value, imp.shap_value
                ))
            conn.commit()
        finally:
            conn.close()

    def get_feature_importance(self, model_id: str) -> pd.DataFrame:
        conn = self._get_connection()
        try:
            query = "SELECT * FROM feature_importance WHERE model_id = ? ORDER BY importance_value DESC"
            df = pd.read_sql_query(query, conn, params=[model_id])
            return df
        finally:
            conn.close()

    def clear_all_data(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            cursor.execute("DELETE FROM price_data")
            cursor.execute("DELETE FROM rv_measures")
            cursor.execute("DELETE FROM models")
            cursor.execute("DELETE FROM predictions")
            cursor.execute("DELETE FROM model_performance")
            cursor.execute("DELETE FROM feature_importance")
            conn.commit()
        finally:
            conn.close()
