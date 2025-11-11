"""
Data Preprocessing and Phase Detection
Handles normalization, outlier clipping, and phase identification.
"""

import numpy as np
from typing import Optional, Tuple
from collections import deque
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


class DataPreprocessor:
    """
    Online data preprocessing with adaptive normalization.
    """
    
    def __init__(self, n_features: int, clip_threshold: float = 5.0):
        """
        Initialize preprocessor.
        
        Args:
            n_features: Number of features
            clip_threshold: Standard deviations for outlier clipping
        """
        self.n_features = n_features
        self.clip_threshold = clip_threshold
        
        # Online statistics
        self.mean = np.zeros(n_features)
        self.var = np.ones(n_features)
        self.n_samples = 0
        
        # Exponential moving average for adaptation
        self.alpha = 0.01
        
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit on batch data and transform.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Normalized data
        """
        self.mean = np.mean(X, axis=0)
        self.var = np.var(X, axis=0) + 1e-8
        self.n_samples = len(X)
        
        return self.transform(X)
    
    def transform(self, x: np.ndarray) -> np.ndarray:
        """
        Transform a single sample or batch.
        
        Args:
            x: Input sample (n_features,) or batch (n_samples, n_features)
            
        Returns:
            Normalized sample/batch
        """
        # Clip outliers
        x_clipped = np.clip(
            x,
            self.mean - self.clip_threshold * np.sqrt(self.var),
            self.mean + self.clip_threshold * np.sqrt(self.var)
        )
        
        # Normalize
        x_normalized = (x_clipped - self.mean) / (np.sqrt(self.var) + 1e-8)
        
        return x_normalized
    
    def partial_fit(self, x: np.ndarray) -> np.ndarray:
        """
        Update statistics and transform a single sample online.
        
        Args:
            x: Input sample (n_features,)
            
        Returns:
            Normalized sample
        """
        # Update running statistics with exponential moving average
        if self.n_samples == 0:
            self.mean = x.copy()
            self.var = np.ones_like(x)
        else:
            delta = x - self.mean
            self.mean += self.alpha * delta
            self.var = (1 - self.alpha) * self.var + self.alpha * (delta ** 2)
        
        self.n_samples += 1
        
        return self.transform(x)


class PhaseDetector:
    """
    Online phase detection for SWaT process stages.
    
    Detects operational phases (P1-P6) using streaming change-point detection
    and k-means clustering.
    """
    
    def __init__(self, n_phases: int = 6, window_size: int = 100, 
                 change_threshold: float = 0.05):
        """
        Initialize phase detector.
        
        Args:
            n_phases: Number of distinct phases
            window_size: Window size for change detection
            change_threshold: Threshold for detecting phase changes
        """
        self.n_phases = n_phases
        self.window_size = window_size
        self.change_threshold = change_threshold
        
        # Phase model
        self.kmeans: Optional[KMeans] = None
        self.current_phase = 0
        self.phase_history = deque(maxlen=window_size)
        
        # Change detection
        self.window = deque(maxlen=window_size)
        self.phase_stable = True
        
    def fit(self, X: np.ndarray) -> 'PhaseDetector':
        """
        Fit phase detector on batch data.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Self
        """
        # Cluster data into phases
        self.kmeans = KMeans(n_clusters=self.n_phases, random_state=42, n_init=10)
        self.kmeans.fit(X)
        
        return self
    
    def predict(self, x: np.ndarray) -> int:
        """
        Predict phase for a single sample.
        
        Args:
            x: Input sample (n_features,)
            
        Returns:
            Phase ID (0 to n_phases-1)
        """
        if self.kmeans is None:
            # Initialize with first sample
            return 0
        
        phase = self.kmeans.predict(x.reshape(1, -1))[0]
        return phase
    
    def update(self, x: np.ndarray) -> Tuple[int, bool]:
        """
        Update phase detector with new sample and detect changes.
        
        Args:
            x: Input sample (n_features,)
            
        Returns:
            Tuple of (current_phase, phase_changed)
        """
        # Predict phase
        if self.kmeans is None:
            # Cold start: accumulate samples
            self.window.append(x)
            if len(self.window) >= self.window_size:
                X = np.array(self.window)
                self.fit(X)
                self.current_phase = self.predict(x)
            return self.current_phase, False
        
        new_phase = self.predict(x)
        phase_changed = False
        
        # Detect phase change
        if new_phase != self.current_phase:
            self.phase_history.append(new_phase)
            
            # Confirm change if consistent over recent history
            if len(self.phase_history) >= 10:
                recent_phases = list(self.phase_history)[-10:]
                if recent_phases.count(new_phase) >= 7:
                    self.current_phase = new_phase
                    phase_changed = True
                    self.phase_stable = True
                else:
                    self.phase_stable = False
        else:
            self.phase_history.append(new_phase)
            self.phase_stable = True
        
        # Update window
        self.window.append(x)
        
        return self.current_phase, phase_changed
    
    def get_phase_name(self, phase_id: int) -> str:
        """
        Get human-readable phase name.
        
        Args:
            phase_id: Phase ID
            
        Returns:
            Phase name
        """
        return f"P{phase_id + 1}"
