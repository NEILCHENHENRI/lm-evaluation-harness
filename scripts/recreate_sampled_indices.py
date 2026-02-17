"""Recreate the sampled indices used during paraphrase generation"""
import random
from datasets import load_dataset
import json

# MUST match your generate_variants.py settings
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

DATASETS = {
    "hellaswag": {
        "path": "hellaswag",
        "split": "validation",
        "sample_size": 1111
    }
    # CommonsenseQA and ARC used all questions, no sampling
}

def recreate_indices(dataset_key, config):
    """Recreate the exact same indices that were used during generation"""
    
    # Load dataset the same way
    dataset = load_dataset(config["path"], split=config["split"])
    
    # Recreate the sampling with same seed
    # random.seed(RANDOM_SEED)  # Reset seed for this dataset
    indices = random.sample(range(len(dataset)), config["sample_size"])
    indices.sort()
    
    return indices

# Generate indices for HellaSwag
hellaswag_indices = recreate_indices("hellaswag", DATASETS["hellaswag"])

print(f"HellaSwag sampled indices: {len(hellaswag_indices)}")
print(f"First 10 indices: {hellaswag_indices[:10]}")

# Save to file
with open("sampled_indices.json", "w") as f:
    json.dump({
        "random_seed": RANDOM_SEED,
        "hellaswag": hellaswag_indices,
        "arc_challenge": None,  # Used all questions
        "commonsenseqa": None   # Used all questions
    }, f, indent=2)

print("✅ Saved to sampled_indices.json")
