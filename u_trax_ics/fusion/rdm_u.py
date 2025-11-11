"""
RDM-U: Replay-Drift Memory (Unsupervised)
Stores boundary samples for drift adaptation and warm-start.
"""

import numpy as np
from typing import List, Tuple, Optional
from collections import deque


class RDMUMemory:
    """
    Replay memory for drift adaptation.
    
    Stores samples near decision boundary to:
    1. Warm-start calibrators after drift
    2. Retrain micro-clusters
    3. Prevent catastrophic forgetting
    """
    
    def __init__(self, capacity: int = 1000, boundary_margin: float = 0.1,
                 drift_threshold: float = 0.1):
        """
        Initialize RDM-U memory.
        
        Args:
            capacity: Maximum number of samples to store
            boundary_margin: Margin around threshold for boundary samples
            drift_threshold: Threshold for drift detection
        """
        self.capacity = capacity
        self.boundary_margin = boundary_margin
        self.drift_threshold = drift_threshold
        
        # Memory storage
        self.samples: deque = deque(maxlen=capacity)
        self.p_values: deque = deque(maxlen=capacity)
        self.phases: deque = deque(maxlen=capacity)
        self.timestamps: deque = deque(maxlen=capacity)
        
        # Drift detection
        self.score_window = deque(maxlen=100)
        self.prev_mean = 0.0
        self.drift_detected = False
        
        # Statistics
        self.n_stored = 0
        self.n_replays = 0
    
    def store(self, sample: np.ndarray, p_value: float, threshold: float,
              phase: int = 0, timestamp: float = 0.0):
        """
        Store sample if it's near decision boundary.
        
        Args:
            sample: Input sample
            p_value: Risk score (p-value)
            threshold: Current decision threshold
            phase: Current phase ID
            timestamp: Sample timestamp
        """
        # Check if sample is near boundary
        distance_to_threshold = abs(p_value - threshold)
        
        if distance_to_threshold <= self.boundary_margin:
            self.samples.append(sample.copy())
            self.p_values.append(p_value)
            self.phases.append(phase)
            self.timestamps.append(timestamp)
            self.n_stored += 1
        
        # Update drift detection
        self.score_window.append(p_value)
        self._detect_drift()
    
    def _detect_drift(self):
        """Detect drift using score distribution change."""
        if len(self.score_window) < 50:
            self.drift_detected = False
            return
        
        # Compute current mean
        current_mean = np.mean(list(self.score_window))
        
        # Check for significant change
        if self.prev_mean > 0:
            change = abs(current_mean - self.prev_mean) / (self.prev_mean + 1e-8)
            self.drift_detected = change > self.drift_threshold
        else:
            self.drift_detected = False
        
        self.prev_mean = current_mean
    
    def get_replay_samples(self, phase: Optional[int] = None,
                          n_samples: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get samples for replay.
        
        Args:
            phase: Filter by phase (None = all phases)
            n_samples: Number of samples to retrieve (None = all)
            
        Returns:
            Tuple of (samples, p_values)
        """
        if len(self.samples) == 0:
            return np.array([]), np.array([])
        
        # Filter by phase if specified
        if phase is not None:
            indices = [i for i, p in enumerate(self.phases) if p == phase]
        else:
            indices = list(range(len(self.samples)))
        
        if len(indices) == 0:
            return np.array([]), np.array([])
        
        # Sample subset if requested
        if n_samples is not None and n_samples < len(indices):
            indices = np.random.choice(indices, n_samples, replace=False)
        
        # Retrieve samples
        samples = np.array([self.samples[i] for i in indices])
        p_vals = np.array([self.p_values[i] for i in indices])
        
        self.n_replays += 1
        
        return samples, p_vals
    
    def warm_start_detectors(self, detectors: List, phase: int = 0):
        """
        Warm-start detectors with replay samples.
        
        Args:
            detectors: List of detector objects with fit() method
            phase: Current phase ID
        """
        samples, _ = self.get_replay_samples(phase=phase)
        
        if len(samples) == 0:
            return
        
        # Warm-start each detector
        for detector in detectors:
            if hasattr(detector, 'fit'):
                try:
                    detector.fit(samples, phase=phase)
                except Exception:
                    # Detector doesn't support phase parameter
                    try:
                        detector.fit(samples)
                    except Exception:
                        pass
    
    def is_drift_detected(self) -> bool:
        """Check if drift was detected."""
        return self.drift_detected
    
    def clear_drift_flag(self):
        """Clear drift detection flag."""
        self.drift_detected = False
    
    def get_statistics(self) -> dict:
        """Get memory statistics."""
        phase_counts = {}
        for phase in self.phases:
            phase_counts[phase] = phase_counts.get(phase, 0) + 1
        
        return {
            'n_stored': self.n_stored,
            'n_replays': self.n_replays,
            'current_size': len(self.samples),
            'capacity': self.capacity,
            'drift_detected': self.drift_detected,
            'phase_distribution': phase_counts
        }
    
    def get_samples_by_phase(self, phase: int) -> int:
        """Get number of samples stored for a phase."""
        return sum(1 for p in self.phases if p == phase)
