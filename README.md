# PyTorch MNIST MLP

A beginner-friendly PyTorch implementation of a fully connected neural network (MLP) that classifies handwritten digits from the [MNIST](http://yann.lecun.com/exdb/mnist/) dataset.

## Results

| Metric | Value |
|---|---|
| Test accuracy | **97.76%** |
| Epochs | 10 |
| Final training loss | 0.0073 |

The notebook also plots training loss vs. epochs and shows sample test images with actual vs. predicted labels.

## Model Architecture

```
Input (1 x 28 x 28)
   │
Flatten            → 784
Linear + ReLU      → 128
Linear + ReLU      → 32
Linear             → 10 (digit classes 0–9)
```

## Training Setup

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Loss function | `CrossEntropyLoss` |
| Optimizer | Adam (lr = 1e-3) |
| Batch size | 64 |
| Epochs | 10 |
| Preprocessing | `ToTensor()` (pixel values scaled to [0, 1]) |

## What's Inside the Notebook

1. Download and load the MNIST dataset
2. Build the neural network with `nn.Sequential`
3. Define the loss function and optimizer
4. Train the model and track loss per epoch
5. Evaluate accuracy on the test set
6. Visualize the loss curve and sample predictions
7. Save the trained weights to `mnist_model.pth`

## Getting Started

### Prerequisites

- Python 3.8+
- PyTorch and torchvision
- scikit-learn
- matplotlib
- Jupyter Notebook or JupyterLab

### Installation

```bash
git clone https://github.com/<your-username>/pytorch-mnist-mlp.git
cd pytorch-mnist-mlp
pip install torch torchvision scikit-learn matplotlib jupyter
```

### Run

```bash
jupyter notebook MNIST_Model.ipynb
```

The MNIST dataset downloads automatically into a `data/` folder on the first run.

## Loading the Saved Model

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 32),
    nn.ReLU(),
    nn.Linear(32, 10),
)

model.load_state_dict(torch.load("mnist_model.pth"))
model.eval()
```

## Project Structure

```
.
├── MNIST_Model.ipynb   # Training, evaluation, and visualization
├── mnist_model.pth     # Saved model weights (generated after training)
├── data/               # MNIST dataset (auto-downloaded)
└── README.md
```

## Ideas for Improvement

- Replace the MLP with a CNN to push accuracy above 99%
- Add data augmentation (rotation, shifts)
- Add a validation split and early stopping
- Plot a confusion matrix
- Build a small demo app (Gradio or Streamlit) to draw and classify digits

## License

This project is licensed under the MIT License. Feel free to use and modify it.
