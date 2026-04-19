# GPT-2 Fine-Tuning for Custom Fairy Tale Style Generation

A natural language generation project focused on fine-tuning GPT-2 to produce text in a fairy-tale inspired storytelling voice. The goal is to adapt a general-purpose language model to a more specific tone, structure, and narrative style.

## Project Goal

This project explores how transformer-based language models can be adapted to generate stylistically consistent creative writing. The training corpus is based on classic fairy tale material, enabling GPT-2 to learn whimsical phrasing, narrative pacing, and fantasy-oriented language patterns.

## Dataset

The project uses a curated text file, `ClassicFairyTales.txt`, built from public-domain fairy tales such as Grimm and Andersen stories.

Dataset preparation includes:

- cleaning formatting noise and metadata
- preserving a consistent storytelling tone
- tokenizing text with the GPT-2 tokenizer

## Tech Stack

- Python
- Hugging Face Transformers
- PyTorch
- Jupyter Notebook

## Training Configuration

Typical settings used in the notebook:

- epochs: 3 to 5
- batch size: 8
- learning rate: 5e-5
- block size: 128

## How To Run

1. Open `GPT2_Custom_Voice_Fine_Tuning.ipynb` in Jupyter Notebook or Google Colab.
2. Upload or place `ClassicFairyTales.txt` in the working environment.
3. Run the notebook cells to tokenize, fine-tune, and generate sample output.

## Example Use Case

Prompt:

`In a quiet village where the sun never rose,`

The model is trained to continue the passage in a fairy-tale style with descriptive, imaginative language.

## Learning Focus

This project demonstrates:

- transformer fine-tuning fundamentals
- style transfer through domain-specific text data
- creative text generation with GPT-2
- practical experimentation with notebook-based NLP workflows

## Future Improvements

- evaluate output consistency more systematically
- compare GPT-2 with newer causal language models
- add configurable prompt sampling settings
- publish generated examples and qualitative analysis
