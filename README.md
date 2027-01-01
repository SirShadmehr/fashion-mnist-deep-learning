# Fashion-MNIST Deep Learning

A reproducible image-classification project built with **TensorFlow / Keras**. It compares a fully connected **MLP baseline** with a **Convolutional Neural Network (CNN)** on Fashion-MNIST.

> **Project status: In progress.** The repository contains the main MLP/CNN workflow and an additional MLP experiment notebook that is still being developed. Results and completeness should be reviewed as the work progresses.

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
├── notebooks/
│   ├── fashion_mnist.ipynb
│   └── fashion_mnist_mlp_experiment.ipynb  # work in progress
├── src/
│   ├── models.py
│   └── train.py
├── tests/test_models.py
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Notebooks

- [Main Fashion-MNIST workflow](notebooks/fashion_mnist.ipynb) — the repository's main MLP/CNN notebook.
- [MLP experiment notebook](notebooks/fashion_mnist_mlp_experiment.ipynb) — an additional notebook added from an ongoing experiment. **This notebook is a work in progress** and still needs cleanup, validation, and further analysis.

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

Run `jupyter notebook` and open `notebooks/fashion_mnist.ipynb`.

Train from the command line:
```bash
python -m src.train --epochs 20 --batch-size 128
```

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
