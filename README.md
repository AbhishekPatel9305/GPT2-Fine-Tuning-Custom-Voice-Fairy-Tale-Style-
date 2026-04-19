# GPT-2 Fine-Tuning for Custom Fairy Tale Style Generation

A natural language generation project focused on fine-tuning GPT-2 to produce text in a fairy-tale inspired storytelling voice. The goal is to adapt a general-purpose language model to a more specific tone, structure, and narrative style.

## About

This repository explores style-focused language model adaptation for creative writing. By training GPT-2 on a curated fairy-tale corpus, the project demonstrates how transformer models can be guided toward a recognizable narrative voice instead of generic text generation.

## Dataset

The project uses a curated text file, `ClassicFairyTales.txt`, built from public-domain fairy tales such as Grimm and Andersen stories.

Dataset preparation includes:

- cleaning formatting noise and metadata
- preserving a consistent storytelling tone
- tokenizing text with the GPT-2 tokenizer

## Repository Contents

- `GPT2_Custom_Voice_Fine_Tuning.ipynb` - notebook for fine-tuning and text generation
- `ClassicFairyTales.txt` - training corpus
- `sample_outputs.txt` - generated text samples
- `README.md` - project documentation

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
