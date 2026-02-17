"""Verify that recreated indices match the actual paraphrased questions"""
import random
from datasets import load_dataset
import json
from pathlib import Path

# Must match generate_variants.py exactly
RANDOM_SEED = 42

DATASETS = {
    "arc_challenge": {
        "path": "allenai/ai2_arc",
        "name": "ARC-Challenge",
        "split": "test",
        "question_field": "question",
        "sample_size": None,  # Used all questions
        "paraphrase_file": "arc_challenge_question_formal_paraphrase.json"
    },
    "hellaswag": {
        "path": "hellaswag",
        "name": None,
        "split": "validation",
        "question_field": "ctx",
        "sample_size": 1111,  # Sampled
        "paraphrase_file": "hellaswag_question_formal_paraphrase.json"
    },
    "commonsenseqa": {
        "path": "commonsense_qa",
        "name": None,
        "split": "validation",
        "question_field": "question",
        "sample_size": None,  # Used all questions
        "paraphrase_file": "commonsenseqa_question_formal_paraphrase.json"
    }
}

def verify_dataset(dataset_key, config):
    """Verify that recreated indices match actual paraphrased questions"""
    
    print(f"\n{'='*60}")
    print(f"Verifying {dataset_key}")
    print(f"{'='*60}")
    
    # Load the dataset
    if config["name"]:
        dataset = load_dataset(
            config["path"],
            config["name"],
            split=config["split"],
            trust_remote_code=True
        )
    else:
        dataset = load_dataset(
            config["path"],
            split=config["split"],
            trust_remote_code=True
        )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Load paraphrases
    paraphrase_file = config["paraphrase_file"]
    if not Path(paraphrase_file).exists():
        print(f"⚠️  Paraphrase file not found: {paraphrase_file}")
        print(f"   Skipping verification for {dataset_key}")
        return True
    
    with open(paraphrase_file) as f:
        data = json.load(f)
    
    paraphrases = data.get("variants", [])
    print(f"Paraphrases: {len(paraphrases)}")
    
    # If sampling was used, recreate indices
    if config["sample_size"]:
        print(f"Recreating sampled indices (seed={RANDOM_SEED})...")
        random.seed(RANDOM_SEED)
        
        # Recreate the exact sampling
        recreated_indices = random.sample(range(len(dataset)), config["sample_size"])
        recreated_indices.sort()
        
        print(f"Recreated indices: {len(recreated_indices)}")
        print(f"First 5 indices: {recreated_indices[:5]}")
    else:
        # No sampling - use all questions in order
        recreated_indices = list(range(len(dataset)))
        print(f"No sampling used - checking all {len(dataset)} questions")
    
    # Verify each paraphrased question
    mismatches = []
    question_field = config["question_field"]
    
    for i, paraphrase_item in enumerate(paraphrases):
        original_from_json = paraphrase_item["original"]
        
        # Get the actual question from dataset
        dataset_idx = recreated_indices[i]
        actual_question = dataset[dataset_idx][question_field]
        
        # Compare
        if original_from_json.strip() != actual_question.strip():
            mismatches.append({
                "paraphrase_index": i,
                "dataset_index": dataset_idx,
                "from_json": original_from_json[:100],
                "from_dataset": actual_question[:100]
            })
    
    # Report results
    if mismatches:
        print(f"\n❌ VERIFICATION FAILED!")
        print(f"Found {len(mismatches)} mismatches:")
        for mm in mismatches[:5]:  # Show first 5
            print(f"\n  Paraphrase #{mm['paraphrase_index']} (dataset idx {mm['dataset_index']}):")
            print(f"    JSON:    {mm['from_json']}")
            print(f"    Dataset: {mm['from_dataset']}")
        if len(mismatches) > 5:
            print(f"  ... and {len(mismatches) - 5} more")
        return False
    else:
        print(f"\n✅ VERIFICATION PASSED!")
        print(f"All {len(paraphrases)} questions match perfectly!")
        
        # Show a few examples
        print(f"\nSample matches:")
        for i in range(min(3, len(paraphrases))):
            dataset_idx = recreated_indices[i]
            question = dataset[dataset_idx][question_field]
            print(f"  [{i}] → dataset[{dataset_idx}]: {question[:80]}...")
        
        return True

def main():
    print("🔍 Verifying sampled questions match dataset")
    print("="*60)
    
    all_passed = True
    
    for dataset_key, config in DATASETS.items():
        passed = verify_dataset(dataset_key, config)
        all_passed = all_passed and passed
    
    print("\n" + "="*60)
    if all_passed:
        print("✅ ALL VERIFICATIONS PASSED!")
        print("\nConclusion: Recreated indices are correct.")
        print("Safe to use them for filtering during evaluation.")
    else:
        print("❌ SOME VERIFICATIONS FAILED!")
        print("\nAction needed: Check random seed or sampling logic.")
    print("="*60)

if __name__ == "__main__":
    main()
