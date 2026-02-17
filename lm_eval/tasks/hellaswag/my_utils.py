"""Utility functions for prompt variants"""
import json
from pathlib import Path

_PARAPHRASE_FILE = Path(__file__).parent / "paraphrases.json"

def _load_paraphrases():
    if _PARAPHRASE_FILE.exists():
        with open(_PARAPHRASE_FILE) as f:
            data = json.load(f)
            variants = data.get("variants", data)
            indices = data.get("sampled_indices")
            return variants, indices
    return {}, None

_PARAPHRASES, _SAMPLED_INDICES = _load_paraphrases()

def process_docs(dataset):
    """Filter to only sampled questions if sampling was used"""
    if _SAMPLED_INDICES is not None:
        docs = list(dataset)
        filtered = [docs[i] for i in _SAMPLED_INDICES]
        return filtered
    return dataset

def formal_prompt(doc):
    """LLM-generated formal/academic variant"""
    question = doc["ctx"]  # ← HellaSwag uses "ctx" field
    paraphrases = _PARAPHRASES.get("formal", {})
    paraphrased = paraphrases.get(question, question)
    return f"Question: {paraphrased}\nAnswer:"

def scaffolded_prompt(doc):
    """LLM-generated with reasoning hints"""
    question = doc["ctx"]  # ← HellaSwag uses "ctx" field
    paraphrases = _PARAPHRASES.get("scaffolded", {})
    paraphrased = paraphrases.get(question, question)
    return f"{paraphrased}"

def simplified_prompt(doc):
    """LLM-generated simplified variant"""
    question = doc["ctx"]  # ← HellaSwag uses "ctx" field
    paraphrases = _PARAPHRASES.get("simplified", {})
    paraphrased = paraphrases.get(question, question)
    return f"Question: {paraphrased}\nAnswer:"
