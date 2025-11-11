"""
U-TRAX-ICS: Unsupervised Online Learning IDS for Industrial Control Systems
Main entry point for running the system.
"""

import argparse
import numpy as np
from pathlib import Path

from u_trax_ics.data.loader import SWaTDataLoader
from u_trax_ics.pipeline.streaming_pipeline import StreamingPipeline
from u_trax_ics.utils.metrics import MetricsCalculator
from u_trax_ics.utils.visualization import Visualizer


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='U-TRAX-ICS: Unsupervised Online Learning IDS'
    )
    parser.add_argument(
        '--data', type=str, default=None,
        help='Path to SWaT dataset CSV file'
    )
    parser.add_argument(
        '--config', type=str, default='config/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--train-size', type=int, default=1000,
        help='Number of samples for initialization'
    )
    parser.add_argument(
        '--test-size', type=int, default=5000,
        help='Number of samples to process'
    )
    parser.add_argument(
        '--output-dir', type=str, default='./outputs',
        help='Directory for outputs'
    )
    parser.add_argument(
        '--visualize', action='store_true',
        help='Generate visualizations'
    )
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("U-TRAX-ICS: Unsupervised Online Learning IDS for SWaT")
    print("=" * 80)
    print()
    
    # Load data
    print("Loading data...")
    loader = SWaTDataLoader(args.data)
    X, y, timestamps = loader.load()
    print(f"Loaded {len(X)} samples with {X.shape[1]} features")
    print()
    
    # Initialize pipeline
    print("Initializing pipeline...")
    config_path = args.config if Path(args.config).exists() else None
    pipeline = StreamingPipeline(config_path=config_path)
    
    # Train on initial data
    train_size = min(args.train_size, len(X) // 2)
    X_train = X[:train_size]
    y_train = y[:train_size] if y is not None else None
    
    pipeline.fit(X_train, y_train)
    print()
    
    # Process test data
    print("Processing test data...")
    test_size = min(args.test_size, len(X) - train_size)
    X_test = X[train_size:train_size + test_size]
    y_test = y[train_size:train_size + test_size] if y is not None else None
    timestamps_test = timestamps[train_size:train_size + test_size]
    
    results = []
    metrics_calc = MetricsCalculator()
    
    for i, (x, label, ts) in enumerate(zip(X_test, y_test, timestamps_test)):
        # Process sample
        result = pipeline.process_sample(x, label=label, timestamp=float(ts))
        results.append(result)
        
        # Update metrics
        metrics_calc.add_result(
            result['prediction'],
            label,
            result['fused_p_value'],
            result['latency_ms'],
            result['phase']
        )
        
        # Progress update
        if (i + 1) % 500 == 0:
            print(f"  Processed {i + 1}/{test_size} samples...")
    
    print(f"Processing complete! Processed {len(results)} samples")
    print()
    
    # Compute metrics
    print("Computing metrics...")
    metrics = metrics_calc.compute_metrics()
    pipeline_stats = pipeline.get_statistics()
    
    # Print summary
    print("=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print()
    
    print("Overall Statistics:")
    print(f"  Total samples: {metrics['overall']['total_samples']}")
    print(f"  Total anomalies detected: {metrics['overall']['total_anomalies']}")
    print(f"  Anomaly rate: {metrics['overall']['anomaly_rate']:.2%}")
    print()
    
    if 'performance' in metrics:
        print("Performance Metrics:")
        print(f"  Precision: {metrics['performance']['precision']:.4f}")
        print(f"  Recall: {metrics['performance']['recall']:.4f}")
        print(f"  F1-Score: {metrics['performance']['f1_score']:.4f}")
        print(f"  FPR: {metrics['performance']['fpr']:.4f}")
        print(f"  Accuracy: {metrics['performance']['accuracy']:.4f}")
        print()
    
    print("Latency Metrics:")
    print(f"  Mean: {metrics['latency']['mean_ms']:.2f} ms")
    print(f"  Median: {metrics['latency']['median_ms']:.2f} ms")
    print(f"  P95: {metrics['latency']['p95_ms']:.2f} ms")
    print(f"  P99: {metrics['latency']['p99_ms']:.2f} ms")
    print(f"  Max: {metrics['latency']['max_ms']:.2f} ms")
    print()
    
    print("Pipeline Statistics:")
    print(f"  Edge latency (mean): {pipeline_stats['latencies']['detection']['mean']:.2f} ms")
    print(f"  Target edge budget: 10 ms")
    print(f"  End-to-end latency (mean): {pipeline_stats['latencies']['total']['mean']:.2f} ms")
    print(f"  Target E2E budget: 50 ms")
    print()
    
    # Detector weights
    print("Final Detector Weights:")
    detector_names = ['HST-QF-DB', 'iForest-ASD++', 'CluStream-Q', 'RRCF-TI']
    weights = pipeline_stats['fusion']['weights']
    for name, weight in zip(detector_names, weights):
        print(f"  {name}: {weight:.4f}")
    print()
    
    # Visualizations
    if args.visualize:
        print("Generating visualizations...")
        viz = Visualizer(output_dir=args.output_dir)
        
        viz.plot_anomaly_scores(results)
        viz.plot_phase_distribution(results)
        viz.plot_detector_weights(results, detector_names)
        viz.plot_latency_distribution(results)
        viz.generate_report(results, metrics)
        
        print(f"Visualizations saved to {args.output_dir}/")
        print()
    
    # Save alerts
    alerts = pipeline.get_alerts()
    if alerts:
        print(f"Total alerts raised: {len(alerts)}")
        print("Sample alerts:")
        for alert in alerts[:5]:
            print(f"  Time: {alert['timestamp']:.2f}, "
                  f"Phase: {alert['phase_name']}, "
                  f"Score: {alert['fused_p_value']:.4f}")
    
    print()
    print("=" * 80)
    print("U-TRAX-ICS execution complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
