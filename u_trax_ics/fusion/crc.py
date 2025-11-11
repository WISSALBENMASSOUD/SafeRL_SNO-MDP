"""
CRC: Conformal Risk Controller
PID-style controller to adjust alert threshold and maintain target FPR.
"""

import numpy as np
from typing import Optional
from collections import deque


class CRCController:
    """
    Conformal Risk Controller using PID control.
    
    Dynamically adjusts alert threshold to maintain target false positive rate
    while maximizing recall.
    """
    
    def __init__(self, target_fpr: float = 0.01, kp: float = 0.1,
                 ki: float = 0.01, kd: float = 0.05,
                 alpha_min: float = 0.001, alpha_max: float = 0.5,
                 window_size: int = 100):
        """
        Initialize CRC controller.
        
        Args:
            target_fpr: Target false positive rate
            kp: Proportional gain
            ki: Integral gain
            kd: Derivative gain
            alpha_min: Minimum threshold
            alpha_max: Maximum threshold
            window_size: Window for FPR estimation
        """
        self.target_fpr = target_fpr
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.window_size = window_size
        
        # Current threshold
        self.alpha = 0.05  # Initial threshold
        
        # PID state
        self.error_integral = 0.0
        self.prev_error = 0.0
        
        # FPR estimation window
        self.predictions = deque(maxlen=window_size)
        self.labels = deque(maxlen=window_size)
        
        # Statistics
        self.n_updates = 0
        self.fpr_history = deque(maxlen=100)
    
    def update(self, prediction: int, label: Optional[int] = None,
               p_value: float = 0.5):
        """
        Update controller with new prediction.
        
        Args:
            prediction: Predicted label (0 = normal, 1 = anomaly)
            label: True label (if available)
            p_value: Risk score (p-value)
        """
        # Store prediction and label
        self.predictions.append(prediction)
        if label is not None:
            self.labels.append(label)
        
        # Update threshold only if we have labels
        if len(self.labels) >= 10:
            # Compute current FPR
            current_fpr = self._compute_fpr()
            self.fpr_history.append(current_fpr)
            
            # PID control
            error = current_fpr - self.target_fpr
            
            # Proportional term
            p_term = self.kp * error
            
            # Integral term
            self.error_integral += error
            i_term = self.ki * self.error_integral
            
            # Derivative term
            d_term = self.kd * (error - self.prev_error)
            
            # Update threshold
            adjustment = p_term + i_term + d_term
            self.alpha = np.clip(self.alpha + adjustment, 
                               self.alpha_min, self.alpha_max)
            
            # Update state
            self.prev_error = error
            self.n_updates += 1
    
    def _compute_fpr(self) -> float:
        """Compute false positive rate from recent predictions."""
        if len(self.labels) == 0:
            return 0.0
        
        preds = np.array(list(self.predictions)[-len(self.labels):])
        labels = np.array(list(self.labels))
        
        # FPR = FP / (FP + TN)
        negatives = labels == 0
        if np.sum(negatives) == 0:
            return 0.0
        
        false_positives = np.sum((preds == 1) & (labels == 0))
        fpr = false_positives / np.sum(negatives)
        
        return fpr
    
    def should_alert(self, p_value: float) -> bool:
        """
        Determine if alert should be raised.
        
        Args:
            p_value: Risk score (p-value)
            
        Returns:
            True if alert should be raised
        """
        # Alert if p-value is below threshold (low p-value = high risk)
        return p_value < self.alpha
    
    def get_threshold(self) -> float:
        """Get current alert threshold."""
        return self.alpha
    
    def get_statistics(self) -> dict:
        """Get controller statistics."""
        if len(self.fpr_history) > 0:
            current_fpr = self.fpr_history[-1]
            mean_fpr = np.mean(list(self.fpr_history))
        else:
            current_fpr = 0.0
            mean_fpr = 0.0
        
        return {
            'threshold': self.alpha,
            'target_fpr': self.target_fpr,
            'current_fpr': current_fpr,
            'mean_fpr': mean_fpr,
            'error_integral': self.error_integral,
            'n_updates': self.n_updates
        }


from typing import Optional
