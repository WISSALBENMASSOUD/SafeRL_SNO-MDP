"""
Streaming Pipeline: Main orchestrator for U-TRAX-ICS
Integrates all components for online anomaly detection.
"""

import time
import numpy as np
from typing import Dict, List, Optional, Tuple
import yaml
from pathlib import Path

from ..data.preprocessor import DataPreprocessor, PhaseDetector
from ..detectors import (
    HSTQFDBDetector, IForestASDPPDetector,
    CluStreamQDetector, RRCFTIDetector
)
from ..calibration import ICADLiteCalibrator
from ..fusion import FOAFUFusion, CRCController, RDMUMemory
from ..explainability import XAIExtractor, XCRRegularizer


class StreamingPipeline:
    """
    Complete U-TRAX-ICS streaming pipeline.
    
    Orchestrates all components for online anomaly detection with:
    - Phase-aware preprocessing
    - Multi-detector ensemble
    - Conformal calibration
    - Adaptive fusion
    - Risk control
    - Explainability
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize streaming pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = self._default_config()
        
        self.n_features = self.config['data']['n_features']
        self.n_phases = self.config['data']['n_phases']
        
        # Initialize components
        self._initialize_components()
        
        # Performance tracking
        self.latencies = {
            'preprocessing': [],
            'detection': [],
            'calibration': [],
            'fusion': [],
            'explainability': [],
            'total': []
        }
        
        # Statistics
        self.n_samples = 0
        self.n_anomalies = 0
        self.alerts = []
        
    def _default_config(self) -> Dict:
        """Get default configuration."""
        return {
            'data': {'n_features': 51, 'n_phases': 6},
            'phase_detection': {
                'window_size': 100,
                'n_clusters': 6,
                'change_threshold': 0.05
            },
            'detectors': {
                'hst_qf_db': {
                    'n_trees': 25,
                    'max_depth': 15,
                    'window_size': 256,
                    'quantile_threshold': 0.95,
                    'drift_alpha': 0.01
                },
                'iforest_asd_pp': {
                    'n_trees': 100,
                    'subsample_size': 256,
                    'shadow_ratio': 0.5,
                    'adaptation_rate': 0.01
                },
                'clustream_q': {
                    'n_micro_clusters': 50,
                    'horizon': 1000,
                    't_gap': 100,
                    'radius_factor': 2.0
                },
                'rrcf_ti': {
                    'n_trees': 40,
                    'tree_size': 256,
                    'temporal_weight': 0.3
                }
            },
            'calibration': {
                'icad_lite': {
                    'window_size': 200,
                    'min_window': 50,
                    'max_window': 1000,
                    'ks_threshold': 0.05,
                    'alpha': 0.01
                }
            },
            'fusion': {
                'foaf_u': {
                    'learning_rate': 0.1,
                    'fn_weight': 3.0,
                    'fp_weight': 1.0,
                    'latency_weight': 0.1,
                    'explain_weight': 0.1
                },
                'crc': {
                    'target_fpr': 0.01,
                    'kp': 0.1,
                    'ki': 0.01,
                    'kd': 0.05,
                    'alpha_min': 0.001,
                    'alpha_max': 0.5
                },
                'rdm_u': {
                    'capacity': 1000,
                    'boundary_margin': 0.1,
                    'drift_threshold': 0.1
                }
            },
            'explainability': {
                'xai': {'top_k_features': 5},
                'xcr': {
                    'stability_weight': 0.2,
                    'window_size': 10
                }
            }
        }
    
    def _initialize_components(self):
        """Initialize all pipeline components."""
        # Preprocessing
        self.preprocessor = DataPreprocessor(self.n_features)
        self.phase_detector = PhaseDetector(
            **self.config['phase_detection']
        )
        
        # Detectors
        self.detectors = [
            HSTQFDBDetector(**self.config['detectors']['hst_qf_db']),
            IForestASDPPDetector(**self.config['detectors']['iforest_asd_pp']),
            CluStreamQDetector(**self.config['detectors']['clustream_q']),
            RRCFTIDetector(**self.config['detectors']['rrcf_ti'])
        ]
        self.detector_names = ['HST-QF-DB', 'iForest-ASD++', 'CluStream-Q', 'RRCF-TI']
        
        # Calibration (one per detector)
        self.calibrators = [
            ICADLiteCalibrator(**self.config['calibration']['icad_lite'])
            for _ in range(len(self.detectors))
        ]
        
        # Fusion and control
        self.fusion = FOAFUFusion(
            n_detectors=len(self.detectors),
            **self.config['fusion']['foaf_u']
        )
        self.crc = CRCController(**self.config['fusion']['crc'])
        self.rdm = RDMUMemory(**self.config['fusion']['rdm_u'])
        
        # Explainability
        self.xai = XAIExtractor(
            self.n_features,
            **self.config['explainability']['xai']
        )
        self.xcr = XCRRegularizer(**self.config['explainability']['xcr'])
        
        self.initialized = False
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """
        Initialize pipeline with batch data.
        
        Args:
            X: Training data (n_samples, n_features)
            y: Labels (optional, for supervised initialization)
        """
        print(f"Initializing U-TRAX-ICS with {len(X)} samples...")
        
        # Fit preprocessor
        X_normalized = self.preprocessor.fit_transform(X)
        
        # Fit phase detector
        self.phase_detector.fit(X_normalized)
        
        # Fit detectors for each phase
        for phase in range(self.n_phases):
            # Get samples for this phase
            phase_samples = []
            for x in X_normalized:
                p, _ = self.phase_detector.update(x)
                if p == phase:
                    phase_samples.append(x)
            
            if len(phase_samples) > 0:
                phase_data = np.array(phase_samples)
                
                # Fit detectors
                for detector in self.detectors:
                    detector.fit(phase_data, phase=phase)
                
                # Warm up calibrators
                for i, (detector, calibrator) in enumerate(
                    zip(self.detectors, self.calibrators)
                ):
                    scores = [detector.score(x, phase) for x in phase_data[:100]]
                    calibrator.fit(np.array(scores), phase=phase)
        
        self.initialized = True
        print("Initialization complete!")
    
    def process_sample(self, x: np.ndarray, label: Optional[int] = None,
                      timestamp: Optional[float] = None) -> Dict:
        """
        Process a single sample through the pipeline.
        
        Args:
            x: Input sample (n_features,)
            label: True label (optional, for evaluation)
            timestamp: Sample timestamp (optional)
            
        Returns:
            Dictionary with detection results and explanations
        """
        if timestamp is None:
            timestamp = time.time()
        
        start_time = time.time()
        
        # 1. Preprocessing and phase detection
        t0 = time.time()
        x_normalized = self.preprocessor.partial_fit(x)
        current_phase, phase_changed = self.phase_detector.update(x_normalized)
        self.latencies['preprocessing'].append((time.time() - t0) * 1000)
        
        # 2. Edge detection
        t0 = time.time()
        raw_scores = []
        for detector in self.detectors:
            score = detector.score(x_normalized, phase=current_phase)
            raw_scores.append(score)
        raw_scores = np.array(raw_scores)
        self.latencies['detection'].append((time.time() - t0) * 1000)
        
        # 3. Calibration
        t0 = time.time()
        p_values = []
        for i, (score, calibrator) in enumerate(zip(raw_scores, self.calibrators)):
            p_value = calibrator.calibrate(score, phase=current_phase)
            p_values.append(p_value)
        p_values = np.array(p_values)
        self.latencies['calibration'].append((time.time() - t0) * 1000)
        
        # 4. Fusion and risk control
        t0 = time.time()
        fused_p_value = self.fusion.fuse(p_values, phase=current_phase)
        alert = self.crc.should_alert(fused_p_value)
        self.latencies['fusion'].append((time.time() - t0) * 1000)
        
        # 5. Explainability
        t0 = time.time()
        weights = self.fusion.get_weights(phase=current_phase)
        importance = self.xai.extract_importance(self.detectors, x_normalized, weights)
        importance_smoothed = self.xcr.regularize(importance)
        explanation_change = self.xai.compute_explanation_change(importance_smoothed)
        stability_penalty = self.xcr.compute_stability_penalty(importance_smoothed)
        self.latencies['explainability'].append((time.time() - t0) * 1000)
        
        # 6. Update fusion weights
        prediction = 1 if alert else 0
        self.fusion.update(
            p_values, prediction, label,
            latencies=np.array([self.latencies['detection'][-1]] * len(self.detectors)),
            explanation_change=explanation_change,
            phase=current_phase
        )
        
        # 7. Update risk controller
        self.crc.update(prediction, label, fused_p_value)
        
        # 8. Store in replay memory
        threshold = self.crc.get_threshold()
        self.rdm.store(x_normalized, fused_p_value, threshold,
                      phase=current_phase, timestamp=timestamp)
        
        # 9. Handle drift
        if self.rdm.is_drift_detected():
            self.rdm.warm_start_detectors(self.detectors, phase=current_phase)
            self.rdm.clear_drift_flag()
        
        # Total latency
        total_latency = (time.time() - start_time) * 1000
        self.latencies['total'].append(total_latency)
        
        # Update statistics
        self.n_samples += 1
        if alert:
            self.n_anomalies += 1
        
        # Format results
        explanation = self.xai.format_explanation(
            x_normalized, importance_smoothed, current_phase,
            fused_p_value, threshold, timestamp
        )
        
        result = {
            'timestamp': timestamp,
            'phase': current_phase,
            'phase_name': self.phase_detector.get_phase_name(current_phase),
            'raw_scores': raw_scores.tolist(),
            'p_values': p_values.tolist(),
            'fused_p_value': float(fused_p_value),
            'threshold': float(threshold),
            'alert': bool(alert),
            'prediction': prediction,
            'label': label,
            'weights': weights.tolist(),
            'explanation': explanation,
            'latency_ms': float(total_latency)
        }
        
        if alert:
            self.alerts.append(result)
        
        return result
    
    def get_statistics(self) -> Dict:
        """Get pipeline statistics."""
        stats = {
            'n_samples': self.n_samples,
            'n_anomalies': self.n_anomalies,
            'anomaly_rate': self.n_anomalies / max(self.n_samples, 1),
            'latencies': {
                name: {
                    'mean': float(np.mean(times)) if times else 0.0,
                    'max': float(np.max(times)) if times else 0.0,
                    'p95': float(np.percentile(times, 95)) if times else 0.0
                }
                for name, times in self.latencies.items()
            },
            'fusion': self.fusion.get_statistics(),
            'crc': self.crc.get_statistics(),
            'rdm': self.rdm.get_statistics(),
            'xcr': self.xcr.get_statistics()
        }
        
        return stats
    
    def get_alerts(self) -> List[Dict]:
        """Get all alerts raised."""
        return self.alerts
