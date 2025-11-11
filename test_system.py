"""
Test script for U-TRAX-ICS system
Validates all components and integration.
"""

import numpy as np
import time
from u_trax_ics.data.loader import SWaTDataLoader
from u_trax_ics.data.preprocessor import DataPreprocessor, PhaseDetector
from u_trax_ics.detectors import (
    HSTQFDBDetector, IForestASDPPDetector,
    CluStreamQDetector, RRCFTIDetector
)
from u_trax_ics.calibration import ICADLiteCalibrator
from u_trax_ics.fusion import FOAFUFusion, CRCController, RDMUMemory
from u_trax_ics.explainability import XAIExtractor, XCRRegularizer
from u_trax_ics.pipeline import StreamingPipeline


def test_data_loading():
    """Test data loading and preprocessing."""
    print("Testing data loading...")
    loader = SWaTDataLoader()
    X, y, timestamps = loader.load()
    
    assert X.shape[0] > 0, "No data loaded"
    assert X.shape[1] == 51, f"Expected 51 features, got {X.shape[1]}"
    assert len(y) == len(X), "Labels and data length mismatch"
    
    print(f"  ✓ Loaded {len(X)} samples with {X.shape[1]} features")
    return X, y, timestamps


def test_preprocessing(X):
    """Test preprocessing and phase detection."""
    print("Testing preprocessing...")
    
    # Test preprocessor
    preprocessor = DataPreprocessor(n_features=51)
    X_normalized = preprocessor.fit_transform(X[:100])
    
    assert X_normalized.shape == X[:100].shape, "Shape mismatch after preprocessing"
    assert np.abs(np.mean(X_normalized)) < 1.0, "Normalization failed"
    
    # Test phase detector
    phase_detector = PhaseDetector(n_phases=6)
    phase_detector.fit(X_normalized)
    
    phase, changed = phase_detector.update(X_normalized[0])
    assert 0 <= phase < 6, f"Invalid phase: {phase}"
    
    print(f"  ✓ Preprocessing and phase detection working")
    return X_normalized


def test_detectors(X):
    """Test all four detectors."""
    print("Testing detectors...")
    
    detectors = [
        ("HST-QF-DB", HSTQFDBDetector(n_trees=10, max_depth=10)),
        ("iForest-ASD++", IForestASDPPDetector(n_trees=20, subsample_size=128)),
        ("CluStream-Q", CluStreamQDetector(n_micro_clusters=20)),
        ("RRCF-TI", RRCFTIDetector(n_trees=10, tree_size=128))
    ]
    
    for name, detector in detectors:
        # Fit detector
        detector.fit(X[:100], phase=0)
        
        # Score samples
        scores = []
        for x in X[100:110]:
            score = detector.score(x, phase=0)
            scores.append(score)
            assert 0 <= score <= 1, f"{name}: Score out of range: {score}"
        
        # Check feature importance
        importance = detector.get_feature_importance()
        assert len(importance) == 51, f"{name}: Wrong importance length"
        
        print(f"  ✓ {name} working (mean score: {np.mean(scores):.4f})")


def test_calibration():
    """Test ICAD-lite calibration."""
    print("Testing calibration...")
    
    calibrator = ICADLiteCalibrator(window_size=100)
    
    # Generate synthetic scores
    scores = np.random.beta(2, 5, 200)
    
    # Fit calibrator
    calibrator.fit(scores[:100], phase=0)
    
    # Calibrate scores
    p_values = []
    for score in scores[100:150]:
        p_value = calibrator.calibrate(score, phase=0)
        p_values.append(p_value)
        assert 0 <= p_value <= 1, f"P-value out of range: {p_value}"
    
    print(f"  ✓ Calibration working (mean p-value: {np.mean(p_values):.4f})")


def test_fusion():
    """Test FOAF-U fusion."""
    print("Testing fusion...")
    
    fusion = FOAFUFusion(n_detectors=4)
    
    # Generate synthetic p-values
    p_values = np.random.uniform(0, 1, 4)
    
    # Fuse p-values
    fused = fusion.fuse(p_values, phase=0)
    assert 0 <= fused <= 1, f"Fused p-value out of range: {fused}"
    
    # Update weights
    fusion.update(p_values, prediction=1, label=1, phase=0)
    
    weights = fusion.get_weights(phase=0)
    assert len(weights) == 4, "Wrong number of weights"
    assert np.abs(np.sum(weights) - 1.0) < 1e-6, "Weights don't sum to 1"
    
    print(f"  ✓ Fusion working (fused p-value: {fused:.4f})")


def test_risk_control():
    """Test CRC and RDM-U."""
    print("Testing risk control...")
    
    # Test CRC
    crc = CRCController(target_fpr=0.01)
    
    for i in range(50):
        p_value = np.random.uniform(0, 1)
        alert = crc.should_alert(p_value)
        label = 1 if np.random.rand() < 0.1 else 0
        crc.update(alert, label, p_value)
    
    threshold = crc.get_threshold()
    assert 0 < threshold < 1, f"Invalid threshold: {threshold}"
    
    # Test RDM-U
    rdm = RDMUMemory(capacity=100)
    
    for i in range(50):
        sample = np.random.randn(51)
        p_value = np.random.uniform(0, 1)
        rdm.store(sample, p_value, threshold=0.05, phase=0)
    
    samples, p_vals = rdm.get_replay_samples(phase=0)
    assert len(samples) > 0, "No samples stored in RDM-U"
    
    print(f"  ✓ Risk control working (threshold: {threshold:.4f}, stored: {len(samples)})")


def test_explainability():
    """Test XAI and XCR."""
    print("Testing explainability...")
    
    xai = XAIExtractor(n_features=51, top_k=5)
    xcr = XCRRegularizer(top_k=5)
    
    # Generate synthetic importance
    importance = np.random.dirichlet(np.ones(51))
    
    # Regularize
    smoothed = xcr.regularize(importance)
    assert len(smoothed) == 51, "Wrong importance length"
    
    # Get top features
    top_features = xai.get_top_features(importance)
    assert len(top_features) == 5, "Wrong number of top features"
    
    # Compute stability penalty
    penalty = xcr.compute_stability_penalty(importance)
    assert 0 <= penalty <= 1, f"Invalid penalty: {penalty}"
    
    print(f"  ✓ Explainability working (top feature: {top_features[0][0]})")


def test_pipeline():
    """Test complete streaming pipeline."""
    print("Testing streaming pipeline...")
    
    # Load data
    loader = SWaTDataLoader()
    X, y, timestamps = loader.load()
    
    # Initialize pipeline
    pipeline = StreamingPipeline()
    pipeline.fit(X[:500], y[:500])
    
    # Process samples
    results = []
    start_time = time.time()
    
    for i in range(500, 600):
        result = pipeline.process_sample(X[i], label=y[i], timestamp=float(timestamps[i]))
        results.append(result)
    
    elapsed = (time.time() - start_time) * 1000
    avg_latency = elapsed / 100
    
    # Validate results
    assert len(results) == 100, "Wrong number of results"
    assert all('alert' in r for r in results), "Missing alert field"
    assert all('explanation' in r for r in results), "Missing explanation field"
    
    # Check latency
    latencies = [r['latency_ms'] for r in results]
    mean_latency = np.mean(latencies)
    p95_latency = np.percentile(latencies, 95)
    
    print(f"  ✓ Pipeline working")
    print(f"    Mean latency: {mean_latency:.2f} ms")
    print(f"    P95 latency: {p95_latency:.2f} ms")
    print(f"    Alerts: {sum(r['alert'] for r in results)}/100")
    
    # Get statistics
    stats = pipeline.get_statistics()
    assert 'n_samples' in stats, "Missing statistics"
    
    return results, stats


def run_all_tests():
    """Run all tests."""
    print("=" * 80)
    print("U-TRAX-ICS System Tests")
    print("=" * 80)
    print()
    
    try:
        # Test individual components
        X, y, timestamps = test_data_loading()
        X_normalized = test_preprocessing(X)
        test_detectors(X_normalized)
        test_calibration()
        test_fusion()
        test_risk_control()
        test_explainability()
        
        # Test integrated pipeline
        results, stats = test_pipeline()
        
        print()
        print("=" * 80)
        print("All tests passed! ✓")
        print("=" * 80)
        print()
        print("System is ready for deployment.")
        
        return True
        
    except Exception as e:
        print()
        print("=" * 80)
        print(f"Test failed: {e}")
        print("=" * 80)
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)
