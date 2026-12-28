from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.fableforge import MarkovStoryModel, corpus_stats, evaluate_story, load_corpus

st.set_page_config(page_title="FableForge — Custom-Voice Story Studio", page_icon="📖", layout="wide")


@st.cache_resource
def init_studio():
    corpus_path = Path("ClassicFairyTales.txt")
    text = load_corpus(corpus_path)
    stats = corpus_stats(text)
    markov = MarkovStoryModel(order=2).fit(text)
    return text, stats, markov


corpus_text, stats, markov_model = init_studio()

st.title("FableForge")
st.caption("Custom-voice fairy-tale generator with lexical diversity & novelty evaluation + reproducible GPT-2 fine-tuning CLI.")

tab_gen, tab_corpus, tab_gpt2 = st.tabs(["Generate Story", "Corpus Explorer", "GPT-2 Fine-Tuning"])

with tab_gen:
    prompt = st.text_input("Story opening prompt", value="Once upon a time, in a quiet kingdom")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        max_tokens = st.slider("Max tokens", 30, 180, 90, step=10)
    with c2:
        temperature = st.slider("Temperature", 0.3, 1.6, 0.85, step=0.05)
    with c3:
        rep_penalty = st.slider("Repetition penalty", 1.0, 2.0, 1.2, step=0.05)
    with c4:
        seed = st.number_input("Seed", min_value=0, max_value=9999, value=42)

    if st.button("Generate Story (Zero-GPU Preview)", type="primary", use_container_width=True):
        story = markov_model.generate(
            prompt=prompt,
            max_tokens=max_tokens,
            seed=int(seed),
            temperature=temperature,
            repetition_penalty=rep_penalty,
        )
        metrics = evaluate_story(story, corpus_text)
        st.subheader("Generated Tale")
        st.write(story)
        st.download_button(
            "Download Story (.md)",
            data=f"# {prompt}\n\n{story}\n".encode("utf-8"),
            file_name="fableforge_story.md",
            mime="text/markdown",
        )

        st.divider()
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Words", metrics["word_count"])
        m2.metric("Distinct-1", f"{metrics['distinct_1']:.2f}")
        m3.metric("Distinct-2", f"{metrics['distinct_2']:.2f}")
        m4.metric("3-gram Rep.", f"{metrics['trigram_repetition']:.2%}")
        m5.metric("4-gram Novelty", f"{metrics['novelty_4gram']:.2%}")

    sample_path = Path("sample_outputs.txt")
    if sample_path.exists():
        with st.expander("View archived fine-tuned GPT-2 sample outputs"):
            st.text(sample_path.read_text(encoding="utf-8", errors="ignore"))

with tab_corpus:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Words", stats["words"])
    k2.metric("Unique Words", stats["unique_words"])
    k3.metric("Lexical Richness", stats["lexical_richness"])
    k4.metric("Avg Words / Sentence", stats["avg_sentence_words"])

    top_df = pd.DataFrame(stats["top_words"], columns=["Word", "Count"])
    st.subheader("Most Frequent Content Words")
    st.bar_chart(top_df.set_index("Word")["Count"])

with tab_gpt2:
    st.subheader("Reproducible Fine-Tuning CLI (GPU Recommended)")
    st.code(
        """pip install -r requirements-gpu.txt
python -m src.fableforge.train \\
  --corpus ClassicFairyTales.txt \\
  --model gpt2 \\
  --epochs 3 \\
  --batch-size 2 \\
  --lr 5e-5 \\
  --out checkpoints/gpt2-fairytale""",
        language="bash",
    )
    st.caption("Also check `GPT2_Custom_Voice_Fine_Tuning.ipynb` for the interactive Colab notebook walkthrough.")
