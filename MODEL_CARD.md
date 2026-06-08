# Model Card: ResNet50 + Optical Flow Face Anti-Spoofing

## Model Details

- **Task**: Binary face anti-spoofing classification.
- **Classes**: `spoof` and `live`.
- **Architecture**: Dual-stream ResNet50 with RGB and optical-flow branches.
- **Fusion**: Feature concatenation followed by an MLP classifier.

## Intended Use

This project is intended for research, education, and defensive security prototyping. It can be used to study face anti-spoofing pipelines, compare feature-fusion approaches, and build reproducible experiments.

## Out-of-Scope Use

The model should not be used as the sole decision layer for high-risk identity verification without independent validation, privacy review, and robust monitoring.

## Data Requirements

The training data should include diverse live and spoof samples across lighting conditions, sensors, demographic groups, and attack media. Class imbalance should be measured and handled explicitly.

## Metrics

The repository supports Accuracy, EER, TPR, FPR, and confusion matrix counts.

## Limitations

Performance may degrade on unseen sensors, extreme illumination, low-resolution videos, or attack types that are absent from the training distribution. Optical-flow features require adjacent frames to provide full value.
