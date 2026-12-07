# LSTM Next Word Predictor

An interactive **Next Word Prediction** application powered by a Long Short-Term Memory (LSTM) neural network. Built using Python, TensorFlow/Keras, and Streamlit, this project predicts and generates text one word at a time based on a user-provided seed phrase.

## Features

- **LSTM-based prediction:** Uses a trained deep learning model to predict the next word.
- **Interactive interface:** Simple and user-friendly Streamlit web application.
- **Text generation:** Generates multiple consecutive words from an initial phrase.
- **Configurable padding:** Supports pre-padding and post-padding.
- **Adjustable generation length:** Generate between 1 and 50 words.
- **Prediction confidence:** Displays the confidence score for the final generated word.
- **Model validation:** Checks compatibility between the model, tokenizer, and sequence length.

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Streamlit
- Pickle

## Project Structure

```text
LSTM-Next-Word-Predictor/
│
├── app.py
├── lstm_model (1).h5
├── tokenizer.pkl
├── max_len.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/AdityaRaj1509/LSTM-Next-Word-Predictor.git
cd LSTM-Next-Word-Predictor
```

**2. Create and activate a virtual environment (recommended)**

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

The application will open in your browser.

## How to Use

1. Enter a seed phrase in the text input area.
2. Select the padding side (pre or post) used during model training.
3. Choose the number of words to generate.
4. Click the **Generate** button.
5. View the generated text and final prediction confidence.

## Model Artifacts

The application requires the following trained artifacts:

| File | Description |
|---|---|
| `lstm_model (1).h5` | Trained LSTM neural network |
| `tokenizer.pkl` | Saved Keras tokenizer for text preprocessing |
| `max_len.pkl` | Maximum input sequence length |

**Note:** The tokenizer and model must come from the same training process. Only load pickle files from trusted sources.

## Future Improvements

- Add temperature-based text generation.
- Display confidence scores for each predicted word.
- Improve text preprocessing and prediction quality.
- Deploy the application online.

## Author

**Aditya Raj**

GitHub: [AdityaRaj1509](https://github.com/AdityaRaj1509)

---

If you find this project interesting, consider giving the repository a ⭐!
