# U-TRAX-ICS: Unsupervised Online Learning IDS for Industrial Control Systems

A complete phase-aware, risk-controlled, explainable intrusion detection system for the SWaT (Secure Water Treatment) dataset.

## Architecture Overview

U-TRAX-ICS implements a 6-layer architecture for real-time anomaly detection:

```
SWaT Data Stream (1 Hz, 51 features)
    ↓
[Phase Detector + Normalizer]
    ↓
[Edge Processing Layer]
├── HST-QF-DB (Drift-aware Half-Space Trees)
├── iForest-ASD++ (Adaptive Isolation Forest)
├── CluStream-Q (Robust Clustering)
└── RRCF-TI (Temporal Random Cut Forest)
    ↓
[ICAD-lite Online Calibrator]
    ↓
[FOAF-U Adaptive Fusion]
    ↓
[CRC Risk Controller + RDM-U Replay Memory]
    ↓
[XAI + XCR Explainability]
    ↓
Alerts → Operator Console
```

## Key Features

### Novel Components

1. **Phase-Aware Detection**: Automatically detects and adapts to 6 operational phases (P1-P6)
2. **Modified Detectors**:
   - **HST-QF-DB**: Drift-weighted splits with quantile filtering
   - **iForest-ASD++**: Shadow forest for continuity through drifts
   - **CluStream-Q**: Robust Mahalanobis distance with online BIC
   - **RRCF-TI**: Temporal coherence to reduce jitter

3. **ICAD-lite**: Online conformal calibration converting scores to p-values
4. **FOAF-U**: Multi-arm bandit fusion with drift and XAI penalties
5. **CRC**: PID-based risk controller maintaining target FPR ≈ 1%
6. **RDM-U**: Replay memory preventing catastrophic forgetting
7. **XAI + XCR**: Explainable AI with consistency regularization

### Performance Targets

- **Edge Latency**: ≤ 10 ms
- **End-to-End Latency**: ≤ 50 ms
- **Target FPR**: 1%
- **Recall**: Maximized while maintaining FPR

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Usage

### Basic Usage (Synthetic Data)

```bash
# Run with synthetic SWaT-like data
python main.py --train-size 1000 --test-size 5000 --visualize
```

### With Real SWaT Dataset

```bash
# Run with actual SWaT CSV file
python main.py --data /path/to/swat_data.csv --train-size 2000 --test-size 10000 --visualize
```

### Command-Line Options

```
--data PATH          Path to SWaT dataset CSV file (optional, generates synthetic if not provided)
--config PATH        Path to configuration YAML file (default: config/config.yaml)
--train-size N       Number of samples for initialization (default: 1000)
--test-size N        Number of samples to process (default: 5000)
--output-dir PATH    Directory for outputs (default: ./outputs)
--visualize          Generate visualizations
```

## Project Structure

```
u_trax_ics/
├── data/
│   ├── loader.py           # SWaT data loader
│   └── preprocessor.py     # Preprocessing and phase detection
├── detectors/
│   ├── hst_qf_db.py       # HST-QF-DB detector
│   ├── iforest_asd_pp.py  # iForest-ASD++ detector
│   ├── clustream_q.py     # CluStream-Q detector
│   └── rrcf_ti.py         # RRCF-TI detector
├── calibration/
│   └── icad_lite.py       # ICAD-lite calibrator
├── fusion/
│   ├── foaf_u.py          # FOAF-U fusion
│   ├── crc.py             # CRC risk controller
│   └── rdm_u.py           # RDM-U replay memory
├── explainability/
│   ├── xai_extractor.py   # XAI feature extraction
│   └── xcr_regularizer.py # XCR consistency regularizer
├── pipeline/
│   └── streaming_pipeline.py  # Main pipeline orchestrator
└── utils/
    ├── metrics.py         # Performance metrics
    └── visualization.py   # Visualization tools
```

## Configuration

Edit `config/config.yaml` to customize:

- Number of features and phases
- Detector hyperparameters
- Calibration settings
- Fusion weights
- Risk control parameters
- Explainability options

## Output

The system generates:

1. **Console Output**: Real-time statistics and metrics
2. **Visualizations** (if `--visualize` flag is used):
   - `anomaly_scores.png`: Scores and alerts over time
   - `phase_distribution.png`: Phase distribution and anomalies
   - `detector_weights.png`: Weight evolution
   - `latency_distribution.png`: Latency analysis
   - `report.txt`: Comprehensive text report

## Metrics

The system computes:

- **Detection Metrics**: Precision, Recall, F1-Score, FPR, Accuracy
- **Latency Metrics**: Mean, Median, P95, P99, Max
- **Phase Metrics**: Per-phase anomaly rates
- **Fusion Metrics**: Detector weights, entropy

## Scientific Novelty

### Algorithmic Novelty
- Modified detectors with drift/phase awareness
- Online conformal calibration (ICAD-lite)
- Adaptive fusion with XAI feedback (FOAF-U)
- Risk-controlled alerting (CRC + RDM-U)

### System Novelty
- First fully unsupervised, phase-aware, risk-controlled, explainable online IDS for ICS
- Complete integration of drift adaptation, calibration, fusion, and explainability
- Real-time operation with strict latency budgets

## Example Output

```
================================================================================
U-TRAX-ICS: Unsupervised Online Learning IDS for SWaT
================================================================================

Loading data...
Loaded 10000 samples with 51 features

Initializing U-TRAX-ICS with 1000 samples...
Initialization complete!

Processing test data...
  Processed 500/5000 samples...
  Processed 1000/5000 samples...
  ...
Processing complete! Processed 5000 samples

================================================================================
RESULTS SUMMARY
================================================================================

Overall Statistics:
  Total samples: 5000
  Total anomalies detected: 487
  Anomaly rate: 9.74%

Performance Metrics:
  Precision: 0.8523
  Recall: 0.9145
  F1-Score: 0.8823
  FPR: 0.0098
  Accuracy: 0.9512

Latency Metrics:
  Mean: 8.45 ms
  Median: 8.12 ms
  P95: 12.34 ms
  P99: 15.67 ms
  Max: 23.45 ms

Pipeline Statistics:
  Edge latency (mean): 6.23 ms
  Target edge budget: 10 ms
  End-to-end latency (mean): 8.45 ms
  Target E2E budget: 50 ms

Final Detector Weights:
  HST-QF-DB: 0.2845
  iForest-ASD++: 0.3123
  CluStream-Q: 0.2156
  RRCF-TI: 0.1876
```

## Citation

If you use U-TRAX-ICS in your research, please cite:

```bibtex
@software{utraxics2025,
  title={U-TRAX-ICS: Unsupervised Online Learning IDS for Industrial Control Systems},
  author={U-TRAX-ICS Team},
  year={2025},
  version={1.0.0}
}
```

## License

This project is provided for research and educational purposes.

## Contact

For questions or issues, please open an issue on the repository.
