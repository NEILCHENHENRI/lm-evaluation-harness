"""Utility functions for prompt variants"""
import json
from pathlib import Path

_TEMPLATE_FILE = Path(__file__).parent / "paraphrases.json"

def _load_paraphrases():
    if _TEMPLATE_FILE.exists():
        with open(_TEMPLATE_FILE) as f:
            return json.load(f)
    return {}

_PARAPHRASES = _load_paraphrases()

def formal_prompt(doc):  # ← CHANGED from detailed_prompt
    """LLM-generated formal/academic variant"""
    question = doc["question"]
    paraphrases = _PARAPHRASES.get("formal", {})
    paraphrased = paraphrases.get(question, question)
    return f"Question: {paraphrased}\nAnswer:"

def scaffolded_prompt(doc):  # ← CHANGED from contextualized_prompt
    """LLM-generated with reasoning hints"""
    question = doc["question"]
    paraphrases = _PARAPHRASES.get("scaffolded", {})
    paraphrased = paraphrases.get(question, question)
    return f"{paraphrased}"  # Scaffolded already includes "Question:" in the hint

def simplified_prompt(doc):  # ← CHANGED from casual_prompt
    """LLM-generated simplified variant"""
    question = doc["question"]
    paraphrases = _PARAPHRASES.get("simplified", {})
    paraphrased = paraphrases.get(question, question)
    return f"Question: {paraphrased}\nAnswer:"
