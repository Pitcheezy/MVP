"""
경기 결과 예측 모델
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import yaml
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb


class GamePredictor:
    """
    운동학적 특징을 기반으로 경기 결과를 예측하는 클래스
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Args:
            config_path: 설정 파일 경로
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.prediction_config = self.config['prediction']
        self.training_config = self.config['training']
        
        self.scaler = StandardScaler()
        self.models: Dict[str, Any] = {}
        
    def prepare_features(
        self,
        df: pd.DataFrame,
        target_column: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        특징 데이터 준비
        
        Args:
            df: 입력 데이터프레임
            target_column: 타겟 변수 컬럼명
            
        Returns:
            (X, y) 튜플
        """
        # 타겟 변수 분리
        y = df[target_column].values
        
        # 특징 변수 선택 (타겟 및 ID 컬럼 제외)
        feature_cols = [
            col for col in df.columns 
            if col not in self.prediction_config['target_variables'] 
            and col not in ['game_id', 'date', 'pitcher_name']
        ]
        
        X = df[feature_cols].values
        
        return X, y
    
    def train_random_forest(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        task_type: str = 'classification'
    ) -> Any:
        """
        랜덤 포레스트 모델 학습
        
        Args:
            X_train: 학습 특징
            y_train: 학습 타겟
            task_type: 'classification' 또는 'regression'
            
        Returns:
            학습된 모델
        """
        if task_type == 'classification':
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=self.training_config['random_seed'],
                n_jobs=-1
            )
        else:
            model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=self.training_config['random_seed'],
                n_jobs=-1
            )
        
        model.fit(X_train, y_train)
        return model
    
    def train_xgboost(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        task_type: str = 'classification'
    ) -> Any:
        """
        XGBoost 모델 학습
        
        Args:
            X_train: 학습 특징
            y_train: 학습 타겟
            task_type: 'classification' 또는 'regression'
            
        Returns:
            학습된 모델
        """
        if task_type == 'classification':
            model = xgb.XGBClassifier(
                n_estimators=100,
                learning_rate=self.training_config['learning_rate'],
                max_depth=6,
                random_state=self.training_config['random_seed']
            )
        else:
            model = xgb.XGBRegressor(
                n_estimators=100,
                learning_rate=self.training_config['learning_rate'],
                max_depth=6,
                random_state=self.training_config['random_seed']
            )
        
        model.fit(X_train, y_train)
        return model
    
    def train_lightgbm(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        task_type: str = 'classification'
    ) -> Any:
        """
        LightGBM 모델 학습
        
        Args:
            X_train: 학습 특징
            y_train: 학습 타겟
            task_type: 'classification' 또는 'regression'
            
        Returns:
            학습된 모델
        """
        if task_type == 'classification':
            model = lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=self.training_config['learning_rate'],
                max_depth=6,
                random_state=self.training_config['random_seed']
            )
        else:
            model = lgb.LGBMRegressor(
                n_estimators=100,
                learning_rate=self.training_config['learning_rate'],
                max_depth=6,
                random_state=self.training_config['random_seed']
            )
        
        model.fit(X_train, y_train)
        return model
    
    def train_all_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        target_name: str,
        task_type: str = 'classification'
    ) -> Dict[str, Any]:
        """
        모든 모델 학습
        
        Args:
            X_train: 학습 특징
            y_train: 학습 타겟
            target_name: 타겟 변수 이름
            task_type: 태스크 타입
            
        Returns:
            학습된 모델 딕셔너리
        """
        # 특징 정규화
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        models = {}
        
        print(f"\n{target_name} 예측 모델 학습 중...")
        
        # Random Forest
        print("  - Random Forest 학습 중...")
        models['random_forest'] = self.train_random_forest(
            X_train_scaled, y_train, task_type
        )
        
        # XGBoost
        print("  - XGBoost 학습 중...")
        models['xgboost'] = self.train_xgboost(
            X_train_scaled, y_train, task_type
        )
        
        # LightGBM
        print("  - LightGBM 학습 중...")
        models['lightgbm'] = self.train_lightgbm(
            X_train_scaled, y_train, task_type
        )
        
        self.models[target_name] = models
        
        return models
    
    def evaluate_models(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        target_name: str,
        task_type: str = 'classification'
    ) -> Dict[str, Dict[str, float]]:
        """
        모델 평가
        
        Args:
            X_test: 테스트 특징
            y_test: 테스트 타겟
            target_name: 타겟 변수 이름
            task_type: 태스크 타입
            
        Returns:
            모델별 평가 메트릭
        """
        X_test_scaled = self.scaler.transform(X_test)
        
        results = {}
        
        for model_name, model in self.models[target_name].items():
            y_pred = model.predict(X_test_scaled)
            
            if task_type == 'classification':
                acc = accuracy_score(y_test, y_pred)
                results[model_name] = {'accuracy': acc}
                print(f"  {model_name}: Accuracy = {acc:.4f}")
            else:
                mse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                results[model_name] = {'mse': mse, 'r2': r2}
                print(f"  {model_name}: MSE = {mse:.4f}, R2 = {r2:.4f}")
        
        return results
    
    def predict(
        self,
        X: np.ndarray,
        target_name: str,
        model_name: str = 'xgboost'
    ) -> np.ndarray:
        """
        예측 수행
        
        Args:
            X: 입력 특징
            target_name: 타겟 변수 이름
            model_name: 사용할 모델 이름
            
        Returns:
            예측값
        """
        if target_name not in self.models:
            raise ValueError(f"학습되지 않은 타겟: {target_name}")
        
        if model_name not in self.models[target_name]:
            raise ValueError(f"학습되지 않은 모델: {model_name}")
        
        X_scaled = self.scaler.transform(X)
        model = self.models[target_name][model_name]
        
        predictions = model.predict(X_scaled)
        return predictions
    
    def save_models(self, output_dir: str):
        """
        학습된 모델 저장
        
        Args:
            output_dir: 출력 디렉토리
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Scaler 저장
        joblib.dump(self.scaler, output_path / 'scaler.pkl')
        
        # 모델 저장
        for target_name, models in self.models.items():
            target_dir = output_path / target_name
            target_dir.mkdir(exist_ok=True)
            
            for model_name, model in models.items():
                model_path = target_dir / f'{model_name}.pkl'
                joblib.dump(model, model_path)
        
        print(f"모델 저장 완료: {output_dir}")
    
    def load_models(self, model_dir: str):
        """
        저장된 모델 로드
        
        Args:
            model_dir: 모델 디렉토리
        """
        model_path = Path(model_dir)
        
        # Scaler 로드
        scaler_path = model_path / 'scaler.pkl'
        if scaler_path.exists():
            self.scaler = joblib.load(scaler_path)
        
        # 모델 로드
        self.models = {}
        for target_dir in model_path.iterdir():
            if target_dir.is_dir():
                target_name = target_dir.name
                self.models[target_name] = {}
                
                for model_file in target_dir.glob('*.pkl'):
                    model_name = model_file.stem
                    self.models[target_name][model_name] = joblib.load(model_file)
        
        print(f"모델 로드 완료: {model_dir}")

