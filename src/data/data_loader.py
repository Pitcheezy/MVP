"""
데이터 로딩 및 관리 모듈
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import yaml
import json


class DataLoader:
    """
    처리된 데이터를 로드하고 관리하는 클래스
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Args:
            config_path: 설정 파일 경로
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.paths = self.config['paths']
        
    def load_pose_data(
        self,
        file_path: str,
        format: str = 'json'
    ) -> Dict:
        """
        포즈 추정 데이터 로드
        
        Args:
            file_path: 데이터 파일 경로
            format: 파일 형식 ('json', 'csv', 'npy')
            
        Returns:
            포즈 데이터
        """
        path = Path(file_path)
        
        if format == 'json':
            with open(path, 'r') as f:
                return json.load(f)
        elif format == 'csv':
            return pd.read_csv(path)
        elif format == 'npy':
            return np.load(path, allow_pickle=True)
        else:
            raise ValueError(f"지원하지 않는 형식: {format}")
    
    def load_kinematic_features(
        self,
        file_path: str
    ) -> pd.DataFrame:
        """
        추출된 운동학적 특징 로드
        
        Args:
            file_path: 특징 파일 경로
            
        Returns:
            특징 데이터프레임
        """
        return pd.read_csv(file_path)
    
    def load_game_results(
        self,
        file_path: str
    ) -> pd.DataFrame:
        """
        경기 결과 데이터 로드
        
        Args:
            file_path: 경기 결과 파일 경로
            
        Returns:
            경기 결과 데이터프레임
        """
        df = pd.read_csv(file_path)
        
        # 날짜 형식 변환
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        
        return df
    
    def merge_features_with_results(
        self,
        features_df: pd.DataFrame,
        results_df: pd.DataFrame,
        on: str = 'game_id'
    ) -> pd.DataFrame:
        """
        운동학적 특징과 경기 결과 병합
        
        Args:
            features_df: 특징 데이터프레임
            results_df: 경기 결과 데이터프레임
            on: 병합 기준 컬럼
            
        Returns:
            병합된 데이터프레임
        """
        merged = pd.merge(features_df, results_df, on=on, how='inner')
        return merged
    
    def get_train_test_split(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42,
        method: str = 'time_series'
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        학습/테스트 데이터 분할
        
        Args:
            df: 전체 데이터프레임
            test_size: 테스트 데이터 비율
            random_state: 랜덤 시드
            method: 분할 방법 ('random', 'time_series')
            
        Returns:
            (train_df, test_df) 튜플
        """
        if method == 'time_series':
            # 시간 순서대로 분할
            split_idx = int(len(df) * (1 - test_size))
            train_df = df.iloc[:split_idx]
            test_df = df.iloc[split_idx:]
        else:
            # 랜덤 분할
            from sklearn.model_selection import train_test_split
            train_df, test_df = train_test_split(
                df,
                test_size=test_size,
                random_state=random_state
            )
        
        return train_df, test_df
    
    def save_processed_data(
        self,
        data: pd.DataFrame,
        output_path: str,
        format: str = 'csv'
    ):
        """
        처리된 데이터 저장
        
        Args:
            data: 저장할 데이터
            output_path: 출력 경로
            format: 파일 형식 ('csv', 'parquet', 'pickle')
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'csv':
            data.to_csv(path, index=False)
        elif format == 'parquet':
            data.to_parquet(path, index=False)
        elif format == 'pickle':
            data.to_pickle(path)
        else:
            raise ValueError(f"지원하지 않는 형식: {format}")

