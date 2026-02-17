# import re

# import datasets


# def preprocess(text):
#     text = text.strip()
#     # NOTE: Brackets are artifacts of the WikiHow dataset portion of HellaSwag.
#     text = text.replace(" [title]", ". ")
#     text = re.sub("\\[.*?\\]", "", text)
#     text = text.replace("  ", " ")
#     return text


# def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
#     def _process_doc(doc):
#         ctx = doc["ctx_a"] + " " + doc["ctx_b"].capitalize()
#         out_doc = {
#             "query": preprocess(doc["activity_label"] + ": " + ctx),
#             "choices": [preprocess(ending) for ending in doc["endings"]],
#             "gold": int(doc["label"]),
#         }
#         return out_doc

#     return dataset.map(_process_doc)



# # Override
# """Utility functions for prompt variants"""
# import json
# from pathlib import Path

# _PARAPHRASE_FILE = Path(__file__).parent / "paraphrases.json"

# def _load_paraphrases():
#     if _PARAPHRASE_FILE.exists():
#         with open(_PARAPHRASE_FILE) as f:
#             data = json.load(f)
#             variants = data.get("variants", data)
#             indices = data.get("sampled_indices")
#             return variants, indices
#     return {}, None

# _PARAPHRASES, _SAMPLED_INDICES = _load_paraphrases()

# def process_docs(dataset):
#     """Filter to only sampled questions if sampling was used"""
#     if _SAMPLED_INDICES is not None:
#         # Use .select() to keep it as a Dataset object
#         return dataset.select(_SAMPLED_INDICES)
#     return dataset

# def formal_prompt(doc):
#     """LLM-generated formal/academic variant"""
#     question = doc["ctx"]  # ← HellaSwag uses "ctx" field
#     paraphrases = _PARAPHRASES.get("formal", {})
#     paraphrased = paraphrases.get(question, question)
#     return f"Question: {paraphrased}\nAnswer:"

# def scaffolded_prompt(doc):
#     """LLM-generated with reasoning hints"""
#     question = doc["ctx"]  # ← HellaSwag uses "ctx" field
#     paraphrases = _PARAPHRASES.get("scaffolded", {})
#     paraphrased = paraphrases.get(question, question)
#     return f"{paraphrased}"

# def simplified_prompt(doc):
#     """LLM-generated simplified variant"""
#     question = doc["ctx"]  # ← HellaSwag uses "ctx" field
#     paraphrases = _PARAPHRASES.get("simplified", {})
#     paraphrased = paraphrases.get(question, question)
#     return f"Question: {paraphrased}\nAnswer:"



import re
import json
import datasets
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

# ---- Original HellaSwag preprocessing (DO NOT REMOVE) ----
def preprocess(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text

def process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    def _process_doc(doc):
        ctx = doc["ctx_a"] + " " + doc["ctx_b"].capitalize()
        out_doc = {
            "query": preprocess(doc["activity_label"] + ": " + ctx),
            "choices": [preprocess(ending) for ending in doc["endings"]],
            "gold": int(doc["label"]),
        }
        return out_doc
    
    # Step 1: Apply original preprocessing (creates query, choices, gold)
    dataset = dataset.map(_process_doc)
    
    # Step 2: Filter to sampled indices if needed
    if _SAMPLED_INDICES is not None:
        dataset = dataset.select(_SAMPLED_INDICES)
    
    return dataset

# ---- Prompt variant functions ----
def formal_prompt(doc):
    question = doc["query"]  # ← "query" not "ctx"!
    paraphrases = _PARAPHRASES.get("formal", {})
    paraphrased = paraphrases.get(question, question)
    return f"Question: {paraphrased}\nAnswer:"

def scaffolded_prompt(doc):
    question = doc["query"]  # ← "query" not "ctx"!
    paraphrases = _PARAPHRASES.get("scaffolded", {})
    paraphrased = paraphrases.get(question, question)
    return f"{paraphrased}"

def simplified_prompt(doc):
    question = doc["query"]  # ← "query" not "ctx"!
    paraphrases = _PARAPHRASES.get("simplified", {})
    paraphrased = paraphrases.get(question, question)
    return f"Question: {paraphrased}\nAnswer:"
