from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM
)
from sentence_transformers import SentenceTransformer
import torch


class BhavyaModels:
    """
    Centralized model loader for all modules:
    - Zero-shot classifier (BART-MNLI)
    - Sentiment model (DistilRoBERTa)
    - Reasoning generator (FLAN-T5)
    - Embeddings (MiniLM-L12-v2)
    """

    def __init__(self):
        # ----- Part A -----
        self.tag_classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli"
        )

        # ----- Part B -----
        self.sentiment_pipe = pipeline(
            "sentiment-analysis",
            model="distilroberta-base"
        )

        # Generator for reasoning + RAG
        self.gen_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
        self.gen_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

        # ----- Part C -----
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L12-v2")

    def embed(self, text):
        """Return MiniLM embedding tensor."""
        return self.embedder.encode(text, convert_to_tensor=True)

    def generate(self, prompt: str, max_len=120):
        """Generate text using FLAN-T5."""
        inputs = self.gen_tokenizer(prompt, return_tensors="pt")
        output = self.gen_model.generate(**inputs, max_length=max_len)
        return self.gen_tokenizer.decode(output[0], skip_special_tokens=True)
