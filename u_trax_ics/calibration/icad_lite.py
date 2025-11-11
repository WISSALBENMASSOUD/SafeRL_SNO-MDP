"""
ICAD-lite: Online Conformal Anomaly Detection (Lightweight)
Converts raw anomaly scores to calibrated p-values using sliding windows.
"""

import numpy as np
from typing import Optional
from collections import deque
from scipy import stats


class ICADLiteCalibrator:
    """
    Online conformal calibration for anomaly scores.
    
    Converts raw detector scores to p-values with controlled false alarm rate.
    Adapts window size based on distribution stability (KS test).
    """
    
    def __init__(self, window_size: int = 200, min_window: int = 50,
                 max_window: int = 1000, ks_threshold: float = 0.05,
                 alpha: float = 0.01, phase_aware: bool = True):
        """
        Initialize ICAD-lite calibrator.
        
        Args:
            window_size: Initial window size for calibration
            min_window: Minimum window size
            max_window: Maximum window size
            ks_threshold: KS test threshold for distribution change
            alpha: Target false positive rate
            phase_aware: Whether to maintain per-phase calibrators
        """
        self.window_size = window_size
        self.min_window = min_window
        self.max_window = max_window
        self.ks_threshold = ks_threshold
        self.alpha = alpha
        self.phase_aware = phase_aware
        
        # Calibration window
        self.score_window = deque(maxlen=max_window)
        self.prev_window = None
        
        # Phase-specific calibrators
        self.phase_calibrators = {}
        self.current_phase = 0
        
        # Adaptive window control
        self.n_samples = 0
        self.check_interval = 50
    
    def _get_window(self, phase: int) -> deque:
        """Get calibration window for current phase."""
        if not self.phase_aware:
            return self.score_window
        
        if phase not in self.phase_calibrators:
            self.phase_calibrators[phase] = deque(maxlen=self.max_window)
        
        return self.phase_calibrators[phase]
    
    def fit(self, scores: np.ndarray, phase: int = 0):
        """
        Initialize calibrator with batch scores.
        
        Args:
            scores: Array of anomaly scores
            phase: Current phase ID
        """
        self.current_phase = phase
        window = self._get_window(phase)
        
        # Initialize window
        for score in scores:
            window.append(score)
        
        self.n_samples = len(scores)
    
    def calibrate(self, score: float, phase: int = 0) -> float:
        """
        Convert raw score to calibrated p-value.
        
        Args:
            score: Raw anomaly score
            phase: Current phase ID
            
        Returns:
            Calibrated p-value in [0, 1]
        """
        self.current_phase = phase
        window = self._get_window(phase)
        
        # Add score to window
        window.append(score)
        self.n_samples += 1
        
        # Need minimum samples for calibration
        if len(window) < self.min_window:
            # Return raw score as p-value
            return 1.0 - score
        
        # Compute p-value: proportion of calibration scores <= current score
        calibration_scores = np.array(list(window))
        n_less_or_equal = np.sum(calibration_scores <= score)
        p_value = 1.0 - (n_less_or_equal / len(calibration_scores))
        
        # Adaptive window size adjustment
        if self.n_samples % self.check_interval == 0:
            self._adapt_window_size(window)
        
        return np.clip(p_value, 0.0, 1.0)
    
    def _adapt_window_size(self, window: deque):
        """
        Adapt window size based on distribution stability.
        Uses Kolmogorov-Smirnov test to detect distribution changes.
        """
        if len(window) < 2 * self.min_window:
            return
        
        # Split window into two halves
        scores = list(window)
        mid = len(scores) // 2
        first_half = scores[:mid]
        second_half = scores[mid:]
        
        # KS test for distribution change
        try:
            ks_stat, p_value = stats.ks_2samp(first_half, second_half)
            
            if p_value < self.ks_threshold:
                # Distribution changed: reduce window size
                new_size = max(self.min_window, 
                             int(window.maxlen * 0.8))
            else:
                # Distribution stable: can increase window size
                new_size = min(self.max_window,
                             int(window.maxlen * 1.1))
            
            # Update window size
            if new_size != window.maxlen:
                new_window = deque(list(window)[-new_size:], maxlen=new_size)
                
                if self.phase_aware:
                    self.phase_calibrators[self.current_phase] = new_window
                else:
                    self.score_window = new_window
        
        except Exception:
            # KS test failed, keep current window size
            pass
    
    def get_threshold(self, phase: int = 0) -> float:
        """
        Get current anomaly threshold for target FPR.
        
        Args:
            phase: Current phase ID
            
        Returns:
            Threshold value
        """
        window = self._get_window(phase)
        
        if len(window) < self.min_window:
            return 0.5
        
        # Compute threshold at (1 - alpha) quantile
        scores = np.array(list(window))
        threshold = np.quantile(scores, 1 - self.alpha)
        
        return threshold
    
    def get_statistics(self, phase: int = 0) -> dict:
        """
        Get calibration statistics.
        
        Args:
            phase: Current phase ID
            
        Returns:
            Dictionary of statistics
        """
        window = self._get_window(phase)
        
        if len(window) == 0:
            return {
                'window_size': 0,
                'mean_score': 0.0,
                'std_score': 0.0,
                'threshold': 0.5
            }
        
        scores = np.array(list(window))
        
        return {
            'window_size': len(window),
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'threshold': self.get_threshold(phase)
        }
