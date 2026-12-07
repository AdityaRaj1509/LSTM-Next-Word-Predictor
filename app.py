"""Streamlit UI for an LSTM next-word model trained with a Keras Tokenizer."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "lstm_model (1).h5"))
TOKENIZER_PATH = Path(os.environ.get("TOKENIZER_PATH", BASE_DIR / "tokenizer.pkl"))
MAX_LEN_PATH = Path(os.environ.get("MAX_LEN_PATH", BASE_DIR / "max_len.pkl"))


def _shape_tuple(shape: Any) -> tuple[Any, ...] | None:
    if isinstance(shape, list):
        if len(shape) != 1:
            raise ValueError("This app expects one model input and one model output.")
        shape = shape[0]
    try:
        return tuple(None if x is None else int(x) for x in shape)
    except (TypeError, ValueError):
        return None


@st.cache_resource(show_spinner="Loading model and tokenizer…")
def load_artifacts() -> tuple[Any, Any, int, int, int]:
    missing = [str(p) for p in (MODEL_PATH, TOKENIZER_PATH, MAX_LEN_PATH) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required artifact(s):\n" + "\n".join(missing))

    # Only load pickle files supplied by the model owner: pickle can execute code.
    with TOKENIZER_PATH.open("rb") as f:
        tokenizer = pickle.load(f)
    with MAX_LEN_PATH.open("rb") as f:
        max_len_value = pickle.load(f)
    if not isinstance(max_len_value, (int, np.integer)) or int(max_len_value) <= 0:
        raise ValueError("max_len.pkl must contain a positive integer sequence length.")
    max_len = int(max_len_value)
    if not hasattr(tokenizer, "word_index") or not isinstance(tokenizer.word_index, dict):
        raise ValueError("tokenizer.pkl does not contain a Keras-compatible tokenizer with word_index.")

    model = load_model(str(MODEL_PATH), compile=False)
    in_shape = _shape_tuple(model.input_shape)
    out_shape = _shape_tuple(model.output_shape)
    if in_shape is None or len(in_shape) != 2:
        raise ValueError(f"Expected model input shape (batch, sequence_length); found {model.input_shape!r}.")
    model_len = in_shape[1]
    if model_len is not None and model_len != max_len:
        raise ValueError(f"Model expects sequence length {model_len}, but max_len.pkl contains {max_len}.")
    if out_shape is None or len(out_shape) != 2 or out_shape[1] is None:
        raise ValueError(f"Expected model output shape (batch, vocabulary_size); found {model.output_shape!r}.")
    output_vocab = out_shape[1]
    max_token_id = max((int(i) for i in tokenizer.word_index.values()), default=0)
    if max_token_id >= output_vocab:
        raise ValueError(
            f"Tokenizer contains token ID {max_token_id}, but model output has {output_vocab} classes. "
            "The tokenizer and model may not match."
        )
    return model, tokenizer, max_len, output_vocab, max_token_id


def _predict_next(model: Any, tokenizer: Any, text: str, max_len: int, padding: str) -> tuple[str | None, float]:
    # Keras Tokenizer.texts_to_sequences honors its configured filters and OOV token.
    seq = tokenizer.texts_to_sequences([text])[0]
    if not seq:
        return None, 0.0
    x = pad_sequences([seq], maxlen=max_len, padding=padding, truncating="pre", value=0)
    probabilities = np.asarray(model.predict(x, verbose=0))
    if probabilities.ndim != 2 or probabilities.shape[0] != 1:
        raise ValueError(f"Expected one probability vector; model returned shape {probabilities.shape}.")
    token_id = int(np.argmax(probabilities[0]))
    confidence = float(probabilities[0, token_id])
    index_word = getattr(tokenizer, "index_word", None) or {int(i): w for w, i in tokenizer.word_index.items()}
    return index_word.get(token_id), confidence


st.set_page_config(page_title="Next Word Predictor", page_icon="✍️", layout="centered")
st.title("LSTM Next Word Predictor")
st.write("Enter a seed phrase and generate one word at a time with your trained model.")

try:
    model, tokenizer, max_len, output_vocab, max_token_id = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the model artifacts: {exc}")
    st.info(
        "Put `lstm_model (1).h5`, `tokenizer.pkl`, and `max_len.pkl` next to `app.py`. "
        "The pickle files must come from a trusted source."
    )
    st.stop()

st.caption(f"Sequence length: {max_len} · Model output classes: {output_vocab}")

seed = st.text_area("Seed text", placeholder="Type a few words…", height=100)
padding = st.selectbox(
    "Padding side",
    options=["pre", "post"],
    index=0,
    help="Keras pad_sequences defaults to pre-padding. Choose the side used when this model was trained.",
)
steps = st.slider("Words to generate", min_value=1, max_value=50, value=10)

if st.button("Generate", type="primary"):
    if not seed.strip():
        st.warning("Enter some seed text first.")
    else:
        try:
            current = seed.strip()
            generated: list[str] = []
            for _ in range(steps):
                next_word, confidence = _predict_next(model, tokenizer, current, max_len, padding)
                if next_word is None:
                    if not generated:
                        st.error("The seed text has no tokens recognized by this tokenizer.")
                    break
                generated.append(next_word)
                current = f"{current} {next_word}"
            if generated:
                st.subheader("Generated text")
                st.write(current)
                st.caption(f"Generated {len(generated)} word(s). The final step confidence was {confidence:.1%}.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

with st.expander("Artifact and preprocessing notes"):
    st.write(
        "The app checks that the model accepts a single sequence of the length saved in `max_len.pkl`, "
        "and that tokenizer token IDs fit the model output. Truncation keeps the most recent tokens "
        "(Keras `truncating='pre'`). Padding side is selectable because it cannot be inferred reliably "
        "from model input/output shapes alone; match the value used during training. If training used "
        "custom text cleaning or tokenization beyond the saved Keras Tokenizer, that preprocessing "
        "must also be reproduced here."
    )
