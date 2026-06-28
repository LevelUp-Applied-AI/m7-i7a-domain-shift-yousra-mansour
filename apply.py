"""
Module 7 Week A — Integration Task: Domain-Shift Analysis.

Load a fine-tuned classifier from Hugging Face Hub and apply it to a corpus
of tech / entertainment / digital-culture news articles. The model id is read
from the environment (MODEL_HUB_ID), so the same code runs against your real
model locally and a substitute public model in CI.

The model you trained in Lab 7A is an app-review sentiment classifier
(negative / neutral / positive). The news corpus is prose, not consumer
reviews — the gap between the two is the domain shift you analyze.

Reads label names from model.config.id2label — do NOT hard-code class names.
"""

import os

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv  # python-dotenv; provided in requirements.txt
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_classifier(model_hub_id: str):
    """
    Load model and tokenizer from Hugging Face Hub.

    Returns (model, tokenizer).
    """
    # TODO: AutoModelForSequenceClassification.from_pretrained(model_hub_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_hub_id)
    # TODO: AutoTokenizer.from_pretrained(model_hub_id)
    tokenizer = AutoTokenizer.from_pretrained(model_hub_id)
    # TODO: return both
    return model, tokenizer


def predict(text: str, model, tokenizer):
    """
    Predict label and probability for a single string.

    Read the label name from model.config.id2label — do not hard-code.

    Returns (predicted_label_name, predicted_probability).
    """
    # TODO: tokenize text with truncation, max_length=128, return_tensors="pt"
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    # TODO: forward pass under torch.no_grad()
    with torch.no_grad():
        outputs = model(**inputs)
    # TODO: softmax the logits along the last dim
    probabilities = torch.softmax(outputs.logits, dim=-1)
    # TODO: get argmax index and the probability at that index
    max_index = torch.argmax(probabilities, dim=-1)
    max_probability = probabilities[0, max_index].item()
    # TODO: convert the index to a label name using model.config.id2label
    label_name = model.config.id2label[max_index.item()]
    # TODO: return (label_name, float(probability))
    return label_name, float(max_probability)


def apply_to_corpus(csv_path: str, model_hub_id: str, output_path: str) -> None:
    """
    Read corpus CSV (columns: article_id, text, category_keyword, source),
    predict for every row using the `text` column as model input,
    write predictions to output_path.

    Output columns: article_id, text_excerpt, predicted_label, predicted_probability.
    text_excerpt is the first 200 characters of the article text.
    """
    # TODO: load model and tokenizer once (do not re-load per row)
    model, tokenizer = load_classifier(model_hub_id)
    # TODO: read the CSV with pandas
    df = pd.read_csv(csv_path)
    # TODO: iterate over rows, calling predict() on the `text` column
    predictions = []
    for _, row in df.iterrows():
        text = row["text"]
        predicted_label, predicted_probability = predict(text, model, tokenizer)
        predictions.append((row["article_id"], text[:200], predicted_label, predicted_probability))
    # TODO: build a DataFrame with the four output columns
    output_df = pd.DataFrame(predictions, columns=["article_id", "text_excerpt", "predicted_label", "predicted_probability"])
    # TODO: write to output_path with index=False
    output_df.to_csv(output_path, index=False)


def main() -> None:
    """Read env vars; orchestrate."""
    load_dotenv()  # loads .env if present

    model_hub_id = os.environ.get("MODEL_HUB_ID")
    if not model_hub_id:
        raise SystemExit(
            "MODEL_HUB_ID is not set. Either set it in your environment or copy "
            ".env.example to .env and fill in your Hugging Face Hub model id."
        )

    corpus_path = os.environ.get("CORPUS_PATH", "data/tech_news_articles.csv")
    output_path = os.environ.get("OUTPUT_PATH", "predictions.csv")

    apply_to_corpus(corpus_path, model_hub_id, output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
