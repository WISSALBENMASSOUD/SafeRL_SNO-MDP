"""
Visualizer
Creates visualizations for anomaly detection results.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional
import json


class Visualizer:
    """
    Creates visualizations for U-TRAX-ICS results.
    """
    
    def __init__(self, output_dir: str = "./outputs"):
        """
        Initialize visualizer.
        
        Args:
            output_dir: Directory for saving plots
        """
        self.output_dir = output_dir
        import os
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_anomaly_scores(self, results: List[Dict], 
                           save_path: Optional[str] = None):
        """
        Plot anomaly scores over time.
        
        Args:
            results: List of detection results
            save_path: Path to save plot (optional)
        """
        if not results:
            return
        
        timestamps = [r['timestamp'] for r in results]
        scores = [r['fused_p_value'] for r in results]
        thresholds = [r['threshold'] for r in results]
        alerts = [r['alert'] for r in results]
        
        plt.figure(figsize=(12, 6))
        plt.plot(timestamps, scores, label='Anomaly Score', alpha=0.7)
        plt.plot(timestamps, thresholds, 'r--', label='Threshold', alpha=0.7)
        
        # Mark alerts
        alert_times = [timestamps[i] for i, a in enumerate(alerts) if a]
        alert_scores = [scores[i] for i, a in enumerate(alerts) if a]
        plt.scatter(alert_times, alert_scores, color='red', 
                   marker='x', s=100, label='Alerts', zorder=5)
        
        plt.xlabel('Time')
        plt.ylabel('Score')
        plt.title('Anomaly Detection Over Time')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.savefig(f"{self.output_dir}/anomaly_scores.png", 
                       dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_phase_distribution(self, results: List[Dict],
                               save_path: Optional[str] = None):
        """
        Plot phase distribution and anomalies per phase.
        
        Args:
            results: List of detection results
            save_path: Path to save plot (optional)
        """
        if not results:
            return
        
        phases = [r['phase'] for r in results]
        alerts = [r['alert'] for r in results]
        
        # Count samples and anomalies per phase
        phase_counts = {}
        phase_anomalies = {}
        
        for phase, alert in zip(phases, alerts):
            phase_counts[phase] = phase_counts.get(phase, 0) + 1
            if alert:
                phase_anomalies[phase] = phase_anomalies.get(phase, 0) + 1
        
        phases_sorted = sorted(phase_counts.keys())
        counts = [phase_counts[p] for p in phases_sorted]
        anomalies = [phase_anomalies.get(p, 0) for p in phases_sorted]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Phase distribution
        ax1.bar(phases_sorted, counts, alpha=0.7)
        ax1.set_xlabel('Phase')
        ax1.set_ylabel('Number of Samples')
        ax1.set_title('Phase Distribution')
        ax1.set_xticks(phases_sorted)
        ax1.set_xticklabels([f'P{p+1}' for p in phases_sorted])
        ax1.grid(True, alpha=0.3)
        
        # Anomalies per phase
        ax2.bar(phases_sorted, anomalies, color='red', alpha=0.7)
        ax2.set_xlabel('Phase')
        ax2.set_ylabel('Number of Anomalies')
        ax2.set_title('Anomalies per Phase')
        ax2.set_xticks(phases_sorted)
        ax2.set_xticklabels([f'P{p+1}' for p in phases_sorted])
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.savefig(f"{self.output_dir}/phase_distribution.png",
                       dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_detector_weights(self, results: List[Dict],
                             detector_names: List[str],
                             save_path: Optional[str] = None):
        """
        Plot detector weight evolution over time.
        
        Args:
            results: List of detection results
            detector_names: Names of detectors
            save_path: Path to save plot (optional)
        """
        if not results:
            return
        
        timestamps = [r['timestamp'] for r in results]
        weights = np.array([r['weights'] for r in results])
        
        plt.figure(figsize=(12, 6))
        
        for i, name in enumerate(detector_names):
            plt.plot(timestamps, weights[:, i], label=name, alpha=0.7)
        
        plt.xlabel('Time')
        plt.ylabel('Weight')
        plt.title('Detector Weight Evolution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.savefig(f"{self.output_dir}/detector_weights.png",
                       dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_latency_distribution(self, results: List[Dict],
                                  save_path: Optional[str] = None):
        """
        Plot latency distribution.
        
        Args:
            results: List of detection results
            save_path: Path to save plot (optional)
        """
        if not results:
            return
        
        latencies = [r['latency_ms'] for r in results]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Histogram
        ax1.hist(latencies, bins=50, alpha=0.7, edgecolor='black')
        ax1.axvline(np.mean(latencies), color='r', linestyle='--',
                   label=f'Mean: {np.mean(latencies):.2f} ms')
        ax1.axvline(np.percentile(latencies, 95), color='g', linestyle='--',
                   label=f'P95: {np.percentile(latencies, 95):.2f} ms')
        ax1.set_xlabel('Latency (ms)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Latency Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Time series
        timestamps = [r['timestamp'] for r in results]
        ax2.plot(timestamps, latencies, alpha=0.5)
        ax2.axhline(10, color='r', linestyle='--', label='Edge Budget (10ms)')
        ax2.axhline(50, color='orange', linestyle='--', 
                   label='E2E Budget (50ms)')
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Latency (ms)')
        ax2.set_title('Latency Over Time')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.savefig(f"{self.output_dir}/latency_distribution.png",
                       dpi=150, bbox_inches='tight')
        plt.close()
    
    def generate_report(self, results: List[Dict], metrics: Dict,
                       save_path: Optional[str] = None):
        """
        Generate a comprehensive report.
        
        Args:
            results: List of detection results
            metrics: Computed metrics
            save_path: Path to save report (optional)
        """
        report_path = save_path or f"{self.output_dir}/report.txt"
        
        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("U-TRAX-ICS Detection Report\n")
            f.write("=" * 80 + "\n\n")
            
            # Overall statistics
            f.write("Overall Statistics:\n")
            f.write("-" * 80 + "\n")
            if 'overall' in metrics:
                for key, value in metrics['overall'].items():
                    f.write(f"  {key}: {value}\n")
            f.write("\n")
            
            # Performance metrics
            if 'performance' in metrics:
                f.write("Performance Metrics:\n")
                f.write("-" * 80 + "\n")
                for key, value in metrics['performance'].items():
                    f.write(f"  {key}: {value:.4f}\n")
                f.write("\n")
            
            # Latency metrics
            if 'latency' in metrics:
                f.write("Latency Metrics:\n")
                f.write("-" * 80 + "\n")
                for key, value in metrics['latency'].items():
                    f.write(f"  {key}: {value:.2f}\n")
                f.write("\n")
            
            # Phase distribution
            if 'phase_distribution' in metrics:
                f.write("Phase Distribution:\n")
                f.write("-" * 80 + "\n")
                for phase, stats in metrics['phase_distribution'].items():
                    f.write(f"  {phase}:\n")
                    for key, value in stats.items():
                        f.write(f"    {key}: {value}\n")
                f.write("\n")
        
        print(f"Report saved to {report_path}")
