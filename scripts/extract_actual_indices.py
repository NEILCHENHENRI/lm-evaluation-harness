"""Extract the actual indices from paraphrased questions by matching them to dataset"""
from datasets import load_dataset
import json

def extract_indices(dataset_key, config, paraphrase_file):
    """Find which dataset indices match the paraphrased questions"""
    
    print(f"\n{'='*60}")
    print(f"Extracting indices for {dataset_key}")
    print(f"{'='*60}")
    
    # Load dataset
    if config.get("name"):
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
    
    # Load paraphrases
    with open(paraphrase_file) as f:
        data = json.load(f)
    
    paraphrases = data.get("variants", [])
    question_field = config["question_field"]
    
    # Build lookup: question text → dataset index
    question_to_idx = {}
    for idx, item in enumerate(dataset):
        question = item[question_field].strip()
        question_to_idx[question] = idx
    
    # Find indices for paraphrased questions
    extracted_indices = []
    not_found = []
    
    for i, paraphrase_item in enumerate(paraphrases):
        original = paraphrase_item["original"].strip()
        
        if original in question_to_idx:
            dataset_idx = question_to_idx[original]
            extracted_indices.append(dataset_idx)
        else:
            not_found.append((i, original[:100]))
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Paraphrases: {len(paraphrases)}")
    print(f"Matched: {len(extracted_indices)}")
    print(f"Not found: {len(not_found)}")
    
    if not_found:
        print(f"\n⚠️  Warning: {len(not_found)} questions not found in dataset:")
        for i, q in not_found[:5]:
            print(f"  [{i}]: {q}")
    
    if len(extracted_indices) == len(paraphrases):
        print(f"\n✅ All questions matched!")
        print(f"First 5 indices: {extracted_indices[:5]}")
        return extracted_indices
    else:
        print(f"\n❌ Some questions not found!")
        return None

DATASETS = {
    # "arc_challenge": {
    #     "path": "allenai/ai2_arc",
    #     "name": "ARC-Challenge",
    #     "split": "test",
    #     "question_field": "question",
    #     "paraphrase_file": "question_variants_arc_challenge_formal.json"
    # },
    "hellaswag": {
        "path": "hellaswag",
        "name": None,
        "split": "validation",
        "question_field": "ctx",
        "paraphrase_file": "hellaswag_question_formal_paraphrase.json"
    }#,
    # "commonsenseqa": {
    #     "path": "commonsense_qa",
    #     "name": None,
    #     "split": "validation",
    #     "question_field": "question",
    #     "paraphrase_file": "question_variants_commonsenseqa_formal.json"
    # }
}

def main():
    print("🔍 Extracting actual indices from paraphrased questions")
    print("="*60)
    
    all_indices = {}
    
    for dataset_key, config in DATASETS.items():
        indices = extract_indices(dataset_key, config, config["paraphrase_file"])
        all_indices[dataset_key] = indices
    
    # Save
    with open("sampled_indices.json", "w") as f:
        json.dump(all_indices, f, indent=2)
    
    print("\n" + "="*60)
    print("✅ Saved to sampled_indices.json")
    print("="*60)

if __name__ == "__main__":
    main()
