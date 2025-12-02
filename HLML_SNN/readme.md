# HLML-SNN: Fast Continual Learning in Spiking Neural Networks Achieved via Hebbian Learning-Driven Meta-Learning

## Environment Setup

The project requires the following dependencies:
- Python 3.9
- PyTorch
- NumPy
- Scikit-learn
- TensorBoard
- TQDM
- Matplotlib
- Seaborn
- Torchvision

Install dependencies using:
```bash
pip install torch numpy scikit-learn tensorboard tqdm matplotlib seaborn torchvision
```

## Usage

### 1. Feature Extraction

 extract features from CIFAR-10 using the pre-trained ResNet feature extractor:

```bash
python resnet_features_extractor/resnet_feature_extractor_cifar10.py
```

This will generate feature vectors for each task and save them in the `features/` directory.

### 2. Configure Experiment

Modify the configuration file `configs/cifar10_hlml.yaml` to set experiment parameters

### 3. Run Training

Start the continual learning training process:

```bash
python main_snn.py
```

## Key Components

- Spiking Neural Network 
- Meta-Learner
- Continual Training

## Results

Training results are saved in the directory specified by `output_root` in the configuration file. This includes:
- Configuration parameters
- Training and validation accuracies
- Training times

