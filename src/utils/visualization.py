"""
시각화 유틸리티
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2


class Visualizer:
    """
    분석 결과 시각화 클래스
    """
    
    def __init__(self, style: str = 'seaborn-v0_8-darkgrid'):
        """
        Args:
            style: matplotlib 스타일
        """
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')
        
        sns.set_palette("husl")
        
    def plot_kinematic_time_series(
        self,
        data: pd.DataFrame,
        feature_name: str,
        title: Optional[str] = None,
        save_path: Optional[str] = None
    ):
        """
        운동학적 특징의 시계열 플롯
        
        Args:
            data: 데이터프레임
            feature_name: 특징 이름
            title: 그래프 제목
            save_path: 저장 경로
        """
        plt.figure(figsize=(12, 6))
        
        if feature_name in data.columns:
            plt.plot(data.index, data[feature_name], linewidth=2)
            plt.xlabel('프레임', fontsize=12)
            plt.ylabel(feature_name, fontsize=12)
            plt.title(title or f'{feature_name} 시계열', fontsize=14, fontweight='bold')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
            plt.show()
        else:
            print(f"경고: '{feature_name}' 컬럼을 찾을 수 없습니다.")
    
    def plot_multiple_features(
        self,
        data: pd.DataFrame,
        feature_names: List[str],
        title: Optional[str] = None,
        save_path: Optional[str] = None
    ):
        """
        여러 운동학적 특징을 한 번에 플롯
        
        Args:
            data: 데이터프레임
            feature_names: 특징 이름 리스트
            title: 그래프 제목
            save_path: 저장 경로
        """
        n_features = len(feature_names)
        fig, axes = plt.subplots(n_features, 1, figsize=(12, 4 * n_features))
        
        if n_features == 1:
            axes = [axes]
        
        for idx, feature in enumerate(feature_names):
            if feature in data.columns:
                axes[idx].plot(data.index, data[feature], linewidth=2)
                axes[idx].set_xlabel('프레임', fontsize=10)
                axes[idx].set_ylabel(feature, fontsize=10)
                axes[idx].set_title(feature, fontsize=12, fontweight='bold')
                axes[idx].grid(True, alpha=0.3)
        
        if title:
            fig.suptitle(title, fontsize=14, fontweight='bold', y=1.00)
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_feature_importance(
        self,
        feature_names: List[str],
        importances: np.ndarray,
        title: str = "특징 중요도",
        top_n: int = 15,
        save_path: Optional[str] = None
    ):
        """
        특징 중요도 플롯
        
        Args:
            feature_names: 특징 이름 리스트
            importances: 중요도 배열
            title: 그래프 제목
            top_n: 표시할 상위 특징 개수
            save_path: 저장 경로
        """
        # 중요도 정렬
        indices = np.argsort(importances)[::-1][:top_n]
        
        plt.figure(figsize=(10, 8))
        plt.barh(
            range(top_n),
            importances[indices],
            align='center'
        )
        plt.yticks(range(top_n), [feature_names[i] for i in indices])
        plt.xlabel('중요도', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_prediction_results(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_name: str,
        save_path: Optional[str] = None
    ):
        """
        예측 결과 시각화
        
        Args:
            y_true: 실제 값
            y_pred: 예측 값
            target_name: 타겟 변수 이름
            save_path: 저장 경로
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Scatter plot
        axes[0].scatter(y_true, y_pred, alpha=0.6)
        axes[0].plot(
            [y_true.min(), y_true.max()],
            [y_true.min(), y_true.max()],
            'r--',
            linewidth=2
        )
        axes[0].set_xlabel('실제 값', fontsize=12)
        axes[0].set_ylabel('예측 값', fontsize=12)
        axes[0].set_title(f'{target_name} 예측 결과', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Residual plot
        residuals = y_true - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.6)
        axes[1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[1].set_xlabel('예측 값', fontsize=12)
        axes[1].set_ylabel('잔차', fontsize=12)
        axes[1].set_title('잔차 플롯', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        class_names: List[str],
        title: str = "Confusion Matrix",
        save_path: Optional[str] = None
    ):
        """
        혼동 행렬 시각화
        
        Args:
            cm: 혼동 행렬
            class_names: 클래스 이름 리스트
            title: 그래프 제목
            save_path: 저장 경로
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': '개수'}
        )
        plt.xlabel('예측', fontsize=12)
        plt.ylabel('실제', fontsize=12)
        plt.title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def create_pose_overlay_video(
        self,
        video_path: str,
        pose_data: List[Dict],
        output_path: str,
        fps: int = 30
    ):
        """
        포즈 오버레이 비디오 생성
        
        Args:
            video_path: 원본 비디오 경로
            pose_data: 프레임별 포즈 데이터
            output_path: 출력 비디오 경로
            fps: 프레임레이트
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"비디오를 열 수 없습니다: {video_path}")
        
        # 비디오 속성
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # 출력 비디오 설정
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # 포즈 데이터가 있으면 오버레이
            if frame_idx < len(pose_data):
                # TODO: 실제 포즈 오버레이 구현
                pass
            
            out.write(frame)
            frame_idx += 1
        
        cap.release()
        out.release()
        
        print(f"포즈 오버레이 비디오 생성 완료: {output_path}")

