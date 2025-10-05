# TextGAN Lab

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg) ![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

TextGAN Lab is a production-ready toolkit for experimenting with advanced Generative Adversarial Network (GAN) techniques for text generation. It packages adaptive schedulers, enhanced feedback loops, semi-supervised training flows, checkpointing utilities, and evaluation helpers (Self-BLEU, MAUVE) into a cohesive project structure that is easy to extend and safe to share on GitHub.

## ✨ Features

- **Modular GAN utilities** – plug-and-play schedulers, feedback mechanisms, WGAN-GP helpers, and relational memory blocks under `src/textgan_lab`.
- **Training orchestration** – reference script (`scripts/train_textgan.py`) showing how to stitch the components into a robust pipeline.
- **Evaluation metrics** – MAUVE and Self-BLEU implementations for quality and diversity analysis.
- **Semi-supervised workflow** – mix generated and real samples via the included trainer to stabilize learning.
- **Notebook sandbox** – curated notebooks for exploratory research and rapid iteration.

## 📦 Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

> **Heads-up:** MAUVE and transformer models may require additional downloads the first time they are used. For Self-BLEU, download NLTK tokenizers once:
>
> ```powershell
> python -c "import nltk; nltk.download('punkt')"
> ```

## 🚀 Usage

### Dry-run training loop

```powershell
python scripts/train_textgan.py --dry-run
```

The dry run spins up a small synthetic dataset, wires the adaptive schedulers, feedback loop, and checkpointing, and exits quickly so you can validate your environment.

### Programmatic API

```python
from textgan_lab import (
    CosineWarmupScheduler,
    EnhancedFeedbackMechanism,
    ModelCheckpointer,
    MAUVEScorer,
    calculate_self_bleu,
)

# Continue with your GAN setup, then plug in the utilities above.
```

### Notebook workflow

All exploratory notebooks live under `notebooks/`. Launch them with Jupyter Lab/VS Code once dependencies are installed.

## 🗂️ Folder Structure

```
.
├─ src/
│  └─ textgan_lab/
│     ├─ __init__.py
│     ├─ checkpointing.py
│     ├─ diversity.py
│     ├─ feedback.py
│     ├─ learning_rate.py
│     ├─ mauve.py
│     ├─ relgan.py
│     ├─ semi_supervised.py
│     └─ wgan.py
├─ notebooks/
│  ├─ enhanced_gan_text_generation.ipynb
│  ├─ experimental_runs.ipynb
│  ├─ gan_text_generation.ipynb
│  └─ README.md
├─ scripts/
│  ├─ README.md
│  └─ train_textgan.py
├─ docs/
│  ├─ README.md
│  ├─ improvement_opportunities.md
│  ├─ project_todo.md
│  └─ research_background.md
├─ tests/
│  └─ test_imports.py
├─ assets/
│  └─ .gitkeep
├─ data/
│  └─ .gitkeep
├─ requirements.txt
├─ LICENSE
└─ .gitignore
```

## ⚙️ Dependencies & Environment

- Python 3.10+
- PyTorch and Hugging Face Transformers (CPU works for the dry-run script; GPUs recommended for full training)
- SciPy ecosystem (`numpy`, `scipy`, `scikit-learn`)
- NLP helpers (`nltk`, `tqdm`)

Set the project root on `PYTHONPATH` (or run with `python -m`) so the `src/` package resolves correctly.

## 🧪 Testing

```powershell
pytest
```

The bundled smoke tests ensure every module imports cleanly. Extend this suite with model-specific unit or integration tests as your project grows.

## 🤝 Contribution Guidelines

1. Fork the repository and create a feature branch.
2. Install dependencies with `pip install -r requirements.txt`.
3. Add or update tests alongside your changes.
4. Run `pytest` and ensure linting/formatting passes.
5. Submit a pull request with a clear summary and motivation.

Feel free to open issues for feature requests, questions, or bug reports.

## 📄 License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.
