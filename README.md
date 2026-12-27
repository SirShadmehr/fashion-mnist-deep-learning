# Fashion-MNIST Deep Learning

A reproducible image-classification project built with **TensorFlow / Keras**. It compares a fully connected **MLP baseline** with a **Convolutional Neural Network (CNN)** on Fashion-MNIST.

## Workflow
1. Dataset loading and exploratory data analysis
2. Pixel normalization and stratified validation split
3. MLP baseline and CNN implementation
4. Training with early stopping
5. Test-set evaluation, classification report, and confusion matrix
6. Error inspection and model export

> No accuracy score is claimed here. Run the notebook or training workflow to generate measured results.

## Repository structure
```text
fashion-mnist-deep-learning/
├── .github/workflows/ci.yml
├── notebooks/fashion_mnist.ipynb
├── src/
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

Run the notebook with `jupyter notebook`, then open `notebooks/fashion_mnist.ipynb`.

Train from the command line:
```bash
python -m src.train --epochs 20 --batch-size 128
```

The best validation checkpoint is saved under `artifacts/` (ignored by Git).

Run tests:
```bash
pytest -q
```

GitHub Actions runs tests on pushes and pull requests to `main` and `develop`.

## Models
| Model | Input | Main idea |
|---|---|---|
| MLP | 28×28 | Flattened pixels + dense layers |
| CNN | 28×28×1 | Convolutions learn spatial image features |

Both use sparse categorical cross-entropy and a 10-class softmax output.

## Dataset
Loaded through `tensorflow.keras.datasets`; no manual download is required. Dataset details: https://github.com/zalandoresearch/fashion-mnist

## Branch strategy
- `main`: stable, review-ready project state
- `develop`: ongoing integration and experimentation

Develop features on short-lived branches, merge into `develop` after review, then promote stable releases to `main`.

## Future work
- Data augmentation and hyperparameter tuning
- Per-class error analysis and calibration
- FastAPI inference endpoint and Docker deployment

## Author
**Shadmehr** — [@SirShadmehr](https://github.com/SirShadmehr)
