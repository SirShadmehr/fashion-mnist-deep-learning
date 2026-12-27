# Fashion-MNIST Deep Learning

A reproducible image-classification project built with **TensorFlow / Keras**. It compares a fully connected **MLP baseline** with a **Convolutional Neural Network (CNN)** on Fashion-MNIST.

## Project overview

Fashion-MNIST contains 70,000 grayscale images (28×28 pixels) across 10 clothing categories: 60,000 training images and 10,000 test images.

Workflow:
1. Dataset loading and exploratory data analysis
2. Pixel normalization and stratified validation split
3. MLP baseline implementation
4. CNN model implementation
5. Training with early stopping
6. Test-set evaluation, classification report, and confusion matrix
7. Error inspection and model export

> No accuracy score is claimed here. Run the notebook or training workflow to generate measured results.

## Models

| Model | Input | Main idea |
|---|---|---|
| MLP | 28×28 | Flattened pixels + dense layers |
| CNN | 28×28×1 | Convolutions learn spatial image features |

Both use sparse categorical cross-entropy and a 10-class softmax output.

## Structure

```text
fashion-mnist-deep-learning/
├── .github/workflows/ci.yml
├── notebooks/fashion_mnist.ipynb
├── src/
│   ├── __init__.py
│   ├── models.py
│   └── train.py
├── tests/test_models.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Quick start

Python 3.11 is recommended.

```bash
git clone https://github.com/SirShadmehr/fashion-mnist-deep-learning.git
cd fashion-mnist-deep-learning
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the notebook

```bash
jupyter notebook
```

Open `notebooks/fashion_mnist.ipynb` and run all cells from top to bottom.

## Train the CNN from the command line

```bash
python -m src.train --epochs 20 --batch-size 128
```

The best validation checkpoint is saved to `artifacts/fashion_mnist_cnn.keras`. Generated model files are excluded from Git.

## Tests

```bash
pytest -q
```

Tests verify model output dimensions and softmax probability behavior. GitHub Actions runs tests on pushes and pull requests to `main` and `develop`.

## Dataset

Loaded through `tensorflow.keras.datasets`; no manual download is required. Dataset details: https://github.com/zalandoresearch/fashion-mnist

## Future work

- Data augmentation and hyperparameter tuning
- Per-class error analysis and calibration
- FastAPI inference endpoint
- Docker deployment and live demo

## Branch strategy

- `main`: stable, review-ready project state
- `develop`: ongoing integration and experimentation

Feature work should be developed on a short-lived branch and merged into `develop` after review; stable releases can then be merged into `main`.

## Author

**Shadmehr** — [@SirShadmehr](https://github.com/SirShadmehr)
