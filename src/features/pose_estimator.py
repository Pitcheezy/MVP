"""
포즈 추정 모듈 (MediaPipe 기반)
"""

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
import yaml
from pathlib import Path

# MediaPipe는 Python 3.13을 아직 지원하지 않으므로 선택적으로 import
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("경고: MediaPipe를 사용할 수 없습니다. Python 3.11 이하 버전을 사용하거나 다른 포즈 추정 방법을 사용하세요.")


class PoseEstimator:
    """
    MediaPipe를 사용한 투수 포즈 추정 클래스
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Args:
            config_path: 설정 파일 경로
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.pose_config = self.config['pose_estimation']
        
        # MediaPipe 포즈 모델 초기화
        if not MEDIAPIPE_AVAILABLE:
            print("MediaPipe를 사용할 수 없습니다. 포즈 추정 기능이 제한됩니다.")
            self.mp_pose = None
            self.pose = None
            self.mp_drawing = None
            self.mp_drawing_styles = None
            return
        
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.pose_config['model_complexity'],
            min_detection_confidence=self.pose_config['confidence_threshold'],
            min_tracking_confidence=self.pose_config['tracking_confidence']
        )
        
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
    def estimate_pose(
        self,
        image: np.ndarray
    ) -> Optional[Dict]:
        """
        단일 이미지에서 포즈 추정
        
        Args:
            image: 입력 이미지 (BGR)
            
        Returns:
            포즈 랜드마크 딕셔너리 또는 None
        """
        # BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 포즈 추정
        results = self.pose.process(image_rgb)
        
        if results.pose_landmarks is None:
            return None
        
        # 랜드마크를 딕셔너리로 변환
        landmarks = {}
        for idx, landmark in enumerate(results.pose_landmarks.landmark):
            landmarks[idx] = {
                'x': landmark.x,
                'y': landmark.y,
                'z': landmark.z,
                'visibility': landmark.visibility
            }
        
        return {
            'landmarks': landmarks,
            'world_landmarks': results.pose_world_landmarks
        }
    
    def estimate_pose_video(
        self,
        video_path: str,
        output_dir: Optional[str] = None
    ) -> List[Dict]:
        """
        비디오에서 프레임별 포즈 추정
        
        Args:
            video_path: 비디오 파일 경로
            output_dir: 결과 저장 디렉토리 (None이면 저장 안함)
            
        Returns:
            프레임별 포즈 데이터 리스트
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"비디오를 열 수 없습니다: {video_path}")
        
        pose_data = []
        frame_idx = 0
        
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # 포즈 추정
            pose_result = self.estimate_pose(frame)
            
            if pose_result:
                pose_result['frame_idx'] = frame_idx
                pose_data.append(pose_result)
            
            frame_idx += 1
        
        cap.release()
        
        return pose_data
    
    def draw_pose_landmarks(
        self,
        image: np.ndarray,
        landmarks: Dict,
        draw_connections: bool = True
    ) -> np.ndarray:
        """
        이미지에 포즈 랜드마크 그리기
        
        Args:
            image: 입력 이미지
            landmarks: 포즈 랜드마크 딕셔너리
            draw_connections: 관절 연결선 그리기 여부
            
        Returns:
            랜드마크가 그려진 이미지
        """
        annotated_image = image.copy()
        
        # 랜드마크 그리기
        for idx, lm in landmarks.items():
            x = int(lm['x'] * image.shape[1])
            y = int(lm['y'] * image.shape[0])
            
            # 가시성이 높은 경우에만 그리기
            if lm['visibility'] > 0.5:
                cv2.circle(annotated_image, (x, y), 5, (0, 255, 0), -1)
        
        return annotated_image
    
    def get_joint_coordinates(
        self,
        landmarks: Dict,
        joint_name: str
    ) -> Optional[Tuple[float, float, float]]:
        """
        특정 관절의 3D 좌표 반환
        
        Args:
            landmarks: 포즈 랜드마크
            joint_name: 관절 이름
            
        Returns:
            (x, y, z) 좌표 튜플 또는 None
        """
        # MediaPipe 랜드마크 인덱스 매핑
        joint_mapping = {
            'nose': 0,
            'left_shoulder': 11,
            'right_shoulder': 12,
            'left_elbow': 13,
            'right_elbow': 14,
            'left_wrist': 15,
            'right_wrist': 16,
            'left_hip': 23,
            'right_hip': 24,
            'left_knee': 25,
            'right_knee': 26,
            'left_ankle': 27,
            'right_ankle': 28
        }
        
        if joint_name not in joint_mapping:
            return None
        
        joint_idx = joint_mapping[joint_name]
        if joint_idx not in landmarks:
            return None
        
        lm = landmarks[joint_idx]
        return (lm['x'], lm['y'], lm['z'])
    
    def calculate_angle(
        self,
        point1: Tuple[float, float],
        point2: Tuple[float, float],
        point3: Tuple[float, float]
    ) -> float:
        """
        세 점으로 이루는 각도 계산
        
        Args:
            point1: 첫 번째 점 (x, y)
            point2: 두 번째 점 (중심점) (x, y)
            point3: 세 번째 점 (x, y)
            
        Returns:
            각도 (도 단위)
        """
        # 벡터 계산
        vector1 = np.array([point1[0] - point2[0], point1[1] - point2[1]])
        vector2 = np.array([point3[0] - point2[0], point3[1] - point2[1]])
        
        # 코사인 법칙으로 각도 계산
        cos_angle = np.dot(vector1, vector2) / (
            np.linalg.norm(vector1) * np.linalg.norm(vector2)
        )
        
        # 각도를 라디안에서 도로 변환
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        return np.degrees(angle)
    
    def __del__(self):
        """소멸자: MediaPipe 리소스 해제"""
        if hasattr(self, 'pose') and self.pose is not None:
            self.pose.close()

