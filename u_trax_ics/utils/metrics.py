"""
Metrics Calculator
Computes performance metrics for anomaly detection.
"""

import numpy as np
from typing import List, Dict, Optional
from collections import defaultdict


class MetricsCalculator:
    """
    Calculates performance metrics for anomaly detection.
    """
    
    def __init__(self):
        self.predictions = []
        self.labels = []
        self.scores = []
        self.latencies = []
        self.phases = []
    
    def add_result(self, prediction: int, label: Optional[int],
                   score: float, latency: float, phase: int):
        """
        Add a detection result.
        
        Args:
            prediction: Predicted label (0 or 1)
            label: True label (optional)
            score: Anomaly score
            latency: Detection latency in ms
            phase: Phase ID
        """
        self.predictions.append(prediction)
        if label is not None:
            self.labels.append(label)
        self.scores.append(score)
        self.latencies.append(latency)
        self.phases.append(phase)
    
    def compute_metrics(self) -> Dict:
        """
        Compute all metrics.
        
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Latency metrics
        if self.latencies:
            metrics['latency'] = {
                'mean_ms': float(np.mean(self.latencies)),
                'median_ms': float(np.median(self.latencies)),
                'p95_ms': float(np.percentile(self.latencies, 95)),
                'p99_ms': float(np.percentile(self.latencies, 99)),
                'max_ms': float(np.max(self.latencies))
            }
        
        # Detection metrics (if labels available)
        if len(self.labels) > 0:
            preds = np.array(self.predictions[:len(self.labels)])
            labels = np.array(self.labels)
            
            # Confusion matrix
            tp = np.sum((preds == 1) & (labels == 1))
            tn = np.sum((preds == 0) & (labels == 0))
            fp = np.sum((preds == 1) & (labels == 0))
            fn = np.sum((preds == 0) & (labels == 1))
            
            metrics['confusion_matrix'] = {
                'TP': int(tp),
                'TN': int(tn),
                'FP': int(fp),
                'FN': int(fn)
            }
            
            # Derived metrics
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
            accuracy = (tp + tn) / len(labels) if len(labels) > 0 else 0.0
            
            metrics['performance'] = {
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'fpr': float(fpr),
                'fnr': float(fnr),
                'accuracy': float(accuracy)
            }
        
        # Phase-wise metrics
        if self.phases:
            phase_metrics = defaultdict(lambda: {'count': 0, 'anomalies': 0})
            
            for i, phase in enumerate(self.phases):
                phase_metrics[phase]['count'] += 1
                if self.predictions[i] == 1:
                    phase_metrics[phase]['anomalies'] += 1
            
            metrics['phase_distribution'] = {
                f'P{phase+1}': {
                    'samples': stats['count'],
                    'anomalies': stats['anomalies'],
                    'anomaly_rate': stats['anomalies'] / stats['count']
                }
                for phase, stats in phase_metrics.items()
            }
        
        # Overall statistics
        metrics['overall'] = {
            'total_samples': len(self.predictions),
            'total_anomalies': sum(self.predictions),
            'anomaly_rate': sum(self.predictions) / len(self.predictions) if self.predictions else 0.0
        }
        
        return metrics
    
    def compute_detection_delay(self, window_size: int = 10) -> float:
        """
        Compute average detection delay (time to detect after anomaly starts).
        
        Args:
            window_size: Window size for delay computation
            
        Returns:
            Average detection delay in samples
        """
        if len(self.labels) < window_size:
            return 0.0
        
        delays = []
        in_anomaly = False
        anomaly_start = 0
        
        for i in range(len(self.labels)):
            if self.labels[i] == 1 and not in_anomaly:
                # Anomaly started
                in_anomaly = True
                anomaly_start = i
            elif self.labels[i] == 0 and in_anomaly:
                # Anomaly ended
                in_anomaly = False
            
            if in_anomaly and self.predictions[i] == 1:
                # Detected anomaly
                delay = i - anomaly_start
                delays.append(delay)
                in_anomaly = False
        
        return float(np.mean(delays)) if delays else 0.0
    
    def reset(self):
        """Reset all stored results."""
        self.predictions = []
        self.labels = []
        self.scores = []
        self.latencies = []
        self.phases = []
