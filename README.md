# OQ-FERNet

PyTorch implementation of **OQ-FERNet: An Occlusion-aware Quantitative Facial Expression Recognition Network for Real-time Human-Computer Interaction**.

OQ-FERNet is a lightweight facial expression recognition framework designed for robust recognition under partial facial occlusion and fine-grained emotion prediction.

The model mainly consists of three components:

- MobileNetV4-Conv-S backbone
- Occlusion-aware Regional Reweighting module
- Quantitative Emotion Prediction Head

Experiments are conducted on RAF-DB and AffectNet-7 for facial expression classification and emotion intensity prediction.

## Requirements

- Python 3.10
- PyTorch 2.0
- CUDA 11.8

## Training

```bash
python train.py --config configs/rafdb.yaml