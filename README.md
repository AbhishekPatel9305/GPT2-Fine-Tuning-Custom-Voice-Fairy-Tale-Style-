# FableForge — Custom-Voice Fairy-Tale Story Generation Studio

End-to-end story generation studio combining a **reproducible Hugging Face GPT-2 fine-tuning CLI** with a **zero-GPU interactive Streamlit app** and real NLP diversity/novelty evaluation metrics.

## Features
- **Reproducible GPT-2 Trainer (`src/fableforge/train.py`):** CLI fine-tuning script with configurable epochs, learning rate, batch size, block size, and checkpoint saving.
- **Instant Zero-GPU Story Studio (`app.py`):** Seeded Markov n-gram baseline trained on `ClassicFairyTales.txt` with temperature, repetition penalty, and downloadable `.md` stories.
- **NLP Evaluation Suite (`src/fableforge/metrics.py`):** `Distinct-1 / 2 / 3`, 3-gram repetition rate, and 4-gram corpus novelty score (checks verbatim memorization).
- **Corpus Explorer:** Vocabulary richness, sentence statistics, and top word frequency chart.
- **Original Colab Notebook & Samples:** `GPT2_Custom_Voice_Fine_Tuning.ipynb` and `sample_outputs.txt` preserved.
- **Automated Tests & CI:** Fast `pytest` suite running on GitHub Actions.

## Quickstart (Instant CPU Studio)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Fine-Tune GPT-2 (GPU Recommended)

```bash
pip install -r requirements-gpu.txt
python -m src.fableforge.train --corpus ClassicFairyTales.txt --epochs 3 --out checkpoints/gpt2-fairytale
```

## Run Tests

```bash
pytest -v
```

## Deployment

- **Streamlit Community Cloud (free):** [Deploy app.py](https://share.streamlit.io/deploy?repository=AbhishekPatel9305/GPT2-Fine-Tuning-Custom-Voice-Fairy-Tale-Style-&branch=main&mainModule=app.py)
- **Render (Docker):** [Deploy to Render](https://render.com/deploy?repo=https://github.com/AbhishekPatel9305/GPT2-Fine-Tuning-Custom-Voice-Fairy-Tale-Style-)
- **Notebook (Colab):** [Open in Google Colab](https://colab.research.google.com/github/AbhishekPatel9305/GPT2-Fine-Tuning-Custom-Voice-Fairy-Tale-Style-/blob/main/GPT2_Custom_Voice_Fine_Tuning.ipynb)
- **Local Docker:**

```bash
docker build -t fableforge-story-studio .
docker run --rm -p 8501:8501 fableforge-story-studio
```
