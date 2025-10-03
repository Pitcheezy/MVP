"""
운동학적 특징 분석 모듈
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import yaml
from scipy import signal
from scipy.spatial.distance import euclidean


class KinematicAnalyzer:
    """
    포즈 데이터로부터 운동학적 특징을 추출하는 클래스
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Args:
            config_path: 설정 파일 경로
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.kinematic_config = self.config['kinematic_features']
        self.fps = self.config['video_processing']['target_fps']
        
    def calculate_velocity(
        self,
        positions: np.ndarray,
        time_step: Optional[float] = None
    ) -> np.ndarray:
        """
        위치 데이터로부터 속도 계산
        
        Args:
            positions: 위치 배열 (n_frames, n_dims)
            time_step: 시간 간격 (None이면 fps 기반으로 계산)
            
        Returns:
            속도 배열
        """
        if time_step is None:
            time_step = 1.0 / self.fps
        
        velocities = np.diff(positions, axis=0) / time_step
        return velocities
    
    def calculate_acceleration(
        self,
        velocities: np.ndarray,
        time_step: Optional[float] = None
    ) -> np.ndarray:
        """
        속도 데이터로부터 가속도 계산
        
        Args:
            velocities: 속도 배열
            time_step: 시간 간격
            
        Returns:
            가속도 배열
        """
        if time_step is None:
            time_step = 1.0 / self.fps
        
        accelerations = np.diff(velocities, axis=0) / time_step
        return accelerations
    
    def calculate_angular_velocity(
        self,
        angles: np.ndarray,
        time_step: Optional[float] = None
    ) -> np.ndarray:
        """
        각도 데이터로부터 각속도 계산
        
        Args:
            angles: 각도 배열 (라디안)
            time_step: 시간 간격
            
        Returns:
            각속도 배열
        """
        if time_step is None:
            time_step = 1.0 / self.fps
        
        angular_velocities = np.diff(angles) / time_step
        return angular_velocities
    
    def extract_elbow_angle(
        self,
        shoulder_pos: np.ndarray,
        elbow_pos: np.ndarray,
        wrist_pos: np.ndarray
    ) -> np.ndarray:
        """
        엘보우 굴곡 각도 계산
        
        Args:
            shoulder_pos: 어깨 위치 (n_frames, 2 or 3)
            elbow_pos: 엘보우 위치
            wrist_pos: 손목 위치
            
        Returns:
            프레임별 엘보우 각도
        """
        n_frames = len(shoulder_pos)
        angles = np.zeros(n_frames)
        
        for i in range(n_frames):
            # 벡터 계산
            v1 = shoulder_pos[i] - elbow_pos[i]
            v2 = wrist_pos[i] - elbow_pos[i]
            
            # 코사인 법칙
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
            angles[i] = angle
        
        return angles
    
    def extract_trunk_rotation(
        self,
        left_shoulder: np.ndarray,
        right_shoulder: np.ndarray,
        reference_vector: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        몸통 회전 각도 계산
        
        Args:
            left_shoulder: 왼쪽 어깨 위치
            right_shoulder: 오른쪽 어깨 위치
            reference_vector: 기준 벡터 (None이면 첫 프레임 기준)
            
        Returns:
            프레임별 몸통 회전 각도
        """
        n_frames = len(left_shoulder)
        shoulder_vectors = right_shoulder - left_shoulder
        
        if reference_vector is None:
            reference_vector = shoulder_vectors[0]
        
        angles = np.zeros(n_frames)
        for i in range(n_frames):
            cos_angle = np.dot(shoulder_vectors[i][:2], reference_vector[:2]) / (
                np.linalg.norm(shoulder_vectors[i][:2]) * np.linalg.norm(reference_vector[:2])
            )
            angles[i] = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        
        return angles
    
    def calculate_stride_length(
        self,
        front_foot: np.ndarray,
        back_foot: np.ndarray
    ) -> float:
        """
        스트라이드 길이 계산
        
        Args:
            front_foot: 앞발 위치 (wind-up 시작)
            back_foot: 뒷발 위치 (릴리즈 시점)
            
        Returns:
            스트라이드 길이
        """
        return euclidean(front_foot[:2], back_foot[:2])
    
    def detect_pitch_phases(
        self,
        pose_sequence: List[Dict]
    ) -> Dict[str, int]:
        """
        투구 동작의 각 단계 감지
        
        Args:
            pose_sequence: 프레임별 포즈 데이터 리스트
            
        Returns:
            각 단계의 프레임 인덱스
        """
        # TODO: 실제 단계 감지 알고리즘 구현
        # 현재는 플레이스홀더
        n_frames = len(pose_sequence)
        
        phases = {
            'wind_up_start': 0,
            'leg_lift': n_frames // 5,
            'stride': n_frames // 3,
            'arm_cocking': n_frames // 2,
            'acceleration': int(n_frames * 0.7),
            'release': int(n_frames * 0.85),
            'follow_through': n_frames - 1
        }
        
        return phases
    
    def extract_all_features(
        self,
        pose_sequence: List[Dict]
    ) -> pd.DataFrame:
        """
        포즈 시퀀스로부터 모든 운동학적 특징 추출
        
        Args:
            pose_sequence: 프레임별 포즈 데이터
            
        Returns:
            특징 데이터프레임
        """
        # TODO: 실제 특징 추출 구현
        # 현재는 샘플 데이터 반환
        
        features = {
            'arm_angular_velocity_max': 0.0,
            'elbow_extension_velocity_max': 0.0,
            'hip_rotation_velocity_max': 0.0,
            'stride_velocity_avg': 0.0,
            'shoulder_abduction_max': 0.0,
            'elbow_flexion_min': 0.0,
            'trunk_rotation_max': 0.0,
            'hip_shoulder_separation_max': 0.0,
            'knee_flexion_max': 0.0,
            'wind_up_duration': 0.0,
            'leg_lift_duration': 0.0,
            'stride_duration': 0.0,
            'arm_acceleration_duration': 0.0,
            'release_time': 0.0,
            'stride_length': 0.0,
            'release_point_height': 0.0,
            'release_point_distance': 0.0
        }
        
        return pd.DataFrame([features])
    
    def smooth_trajectory(
        self,
        trajectory: np.ndarray,
        window_length: int = 5,
        polyorder: int = 2
    ) -> np.ndarray:
        """
        Savitzky-Golay 필터를 사용한 궤적 스무딩
        
        Args:
            trajectory: 원본 궤적
            window_length: 윈도우 길이
            polyorder: 다항식 차수
            
        Returns:
            스무딩된 궤적
        """
        if len(trajectory) < window_length:
            return trajectory
        
        smoothed = signal.savgol_filter(
            trajectory,
            window_length,
            polyorder,
            axis=0
        )
        
        return smoothed

