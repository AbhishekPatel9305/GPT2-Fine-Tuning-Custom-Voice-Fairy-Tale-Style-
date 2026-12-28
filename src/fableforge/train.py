from __future__ import annotations

import argparse
from pathlib import Path

from .corpus import load_corpus


def generate_with_gpt2(
    prompt: str,
    checkpoint: str,
    max_new_tokens: int = 120,
    temperature: float = 0.85,
    top_k: int = 50,
    top_p: float = 0.92,
    repetition_penalty: float = 1.15,
    seed: int = 42,
) -> str:
    """Generate story continuation using a fine-tuned GPT-2 checkpoint."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    inputs = tokenizer(prompt, return_tensors="pt")
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def fine_tune_gpt2(
    corpus_path: Path,
    base_model: str = "gpt2",
    output_dir: Path = Path("checkpoints/gpt2-fairytale"),
    epochs: int = 3,
    batch_size: int = 2,
    learning_rate: float = 5e-5,
    block_size: int = 128,
) -> Path:
    """Reproducible Hugging Face Trainer pipeline for custom-voice GPT-2 fine-tuning."""
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    text = load_corpus(corpus_path)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ids = tokenizer(text, return_tensors="pt")["input_ids"][0]
    chunks = [ids[i : i + block_size] for i in range(0, max(len(ids) - block_size + 1, 1), block_size)]

    class ChunkDataset(Dataset):
        def __len__(self) -> int:
            return len(chunks)

        def __getitem__(self, idx: int) -> dict:
            item = chunks[idx]
            return {"input_ids": item, "labels": item.clone()}

    model = AutoModelForCausalLM.from_pretrained(base_model)
    output_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ChunkDataset(),
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 on a custom fairy-tale corpus.")
    parser.add_argument("--corpus", type=Path, default=Path("ClassicFairyTales.txt"))
    parser.add_argument("--model", type=str, default="gpt2")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/gpt2-fairytale"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--block-size", type=int, default=128)
    args = parser.parse_args()

    out = fine_tune_gpt2(
        corpus_path=args.corpus,
        base_model=args.model,
        output_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        block_size=args.block_size,
    )
    print(f"Saved fine-tuned GPT-2 checkpoint to {out.resolve()}")


if __name__ == "__main__":
    main()
