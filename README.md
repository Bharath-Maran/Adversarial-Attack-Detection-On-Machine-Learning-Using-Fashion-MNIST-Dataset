# Adversarial Attack Detection in Machine Learning

## Project Structure

This project has been organized into multiple modules for better readability and maintainability:

```
Project/
├── main.py                 # Entry point - orchestrates the entire pipeline
├── config.py              # Configuration constants and hyperparameters
├── utils.py               # Utility functions (metrics, printing, setup)
├── data_loader.py         # Data loading and preprocessing
├── models.py              # Model architectures (CNN, Autoencoder, Detectors)
├── vae_model.py           # Variational Autoencoder implementation
├── adversarial_attack.py  # FGSM attack generation
├── training.py            # Training and evaluation functions
├── evaluation.py          # Grad-CAM visualization and model saving
└── visualization.py       # Grad-CAM visualization utilities
```

## Module Descriptions

### `config.py`
Contains all configuration constants including:
- Random seed for reproducibility
- Training hyperparameters (epochs, batch sizes)
- Adversarial attack parameters (epsilon)
- Model save directory
- Fashion-MNIST class labels

### `utils.py`
Utility functions for:
- Setting random seeds
- Setting up directories
- Printing formatted headers
- Calculating detection metrics (ROC-AUC, precision, recall, F1)

### `data_loader.py`
Handles:
- Loading Fashion-MNIST dataset
- Preprocessing (normalization, reshaping)
- Dataset visualization

### `models.py`
Contains model architecture definitions:
- Baseline CNN classifier
- Convolutional Autoencoder
- Binary CNN detector
- Hybrid CNN detector

### `vae_model.py`
Implements:
- Sampling layer for VAE
- VAE class with custom training step
- VAE creation function

### `adversarial_attack.py`
Implements:
- FGSM (Fast Gradient Sign Method) attack
- Adversarial pattern generation
- Batch-wise adversarial example generation

### `training.py`
Contains all training and evaluation functions:
- Baseline CNN training
- Autoencoder training and evaluation
- Binary detector training and evaluation
- VAE detector training and evaluation
- Adversarial training for robustness
- Hybrid detector training and evaluation

### `evaluation.py`
Handles:
- Grad-CAM visualization for model interpretability
- Model persistence (saving trained models)
- Final summary printing

### `visualization.py`
Provides:
- Grad-CAM heatmap generation
- Visualization display functions

### `main.py`
The entry point that orchestrates:
1. Data loading and preprocessing
2. Baseline CNN training
3. Adversarial attack generation
4. Multiple detection methods
5. Adversarial training
6. Visualization and model saving
7. Final results summary

## Running the Project

To run the entire pipeline:

```bash
python3 main.py
```

Or use the original monolithic script:

```bash
python3 ml_project_refactored.py
```

## Key Features

- **Modular Design**: Easy to understand, maintain, and extend
- **Clear Separation of Concerns**: Each module has a specific responsibility
- **Reusable Components**: Functions can be imported and used independently
- **Well-Documented**: Each module and function includes docstrings
- **Easy Testing**: Individual modules can be tested separately

## Dependencies

- TensorFlow/Keras
- NumPy
- Matplotlib
- scikit-learn
- Pandas

## Results

The project compares multiple adversarial detection approaches:
- Autoencoder-based detection
- Binary CNN detector
- VAE-based detection
- Hybrid detector
- Adversarial training for robustness

Final results include ROC-AUC scores, F1 scores, and accuracy metrics for all methods.
