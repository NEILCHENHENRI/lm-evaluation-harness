import json
from pathlib import Path

DATASETS = {
    "arc_challenge": {
        "dir": "arc_prompt_variants",
        "field": "question"
    },
    "hellaswag": {
        "dir": "hellaswag_prompt_variants",
        "field": "ctx"
    },
    "commonsenseqa": {
        "dir": "commonsenseqa_prompt_variants",
        "field": "question"
    }
}

def main():
    print("\n🔀 Merging paraphrases into task directories...")
    print("="*60)
    
    # Load the single combined file
    combined_file = "question_variants_for_all_datasets.json"
    
    if not Path(combined_file).exists():
        print(f"❌ Error: {combined_file} not found!")
        print("Make sure you've downloaded it from Colab to the repo root.")
        return
    
    with open(combined_file) as f:
        all_data = json.load(f)
    
    print(f"✅ Loaded {combined_file}")
    print(f"Random seed: {all_data['random_seed']}\n")
    
    # Process each dataset
    for dataset_key, config in DATASETS.items():
        print(f"Processing {dataset_key}...")
        
        # Get this dataset's variants from the combined file
        dataset_variants = all_data["datasets"].get(dataset_key, {})
        
        if not dataset_variants:
            print(f"  ⚠️  No data for {dataset_key}, skipping...")
            continue
        
        merged = {}
        
        # Process each variant (formal, scaffolded, simplified)
        for variant_name in ["formal", "scaffolded", "simplified"]:
            variant_list = dataset_variants.get(variant_name, [])
            
            if not variant_list:
                print(f"  ⚠️  No {variant_name} variants found, skipping...")
                continue
            
            # Build lookup dict: original → paraphrased
            variant_dict = {}
            for item in variant_list:
                original = item["original"].strip()
                paraphrased = item["paraphrased"].strip()
                if original in variant_dict.keys():
                    print('Overlap Found!')
                    print(original)
                variant_dict[original] = paraphrased
            
            merged[variant_name] = variant_dict
            print(f"  ✅ {variant_name}: {len(variant_dict)} questions")
        
        # Save merged file to task directory
        output_dir = Path(f"lm_eval/tasks/{config['dir']}")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "paraphrases.json"
        
        with open(output_file, "w") as f:
            json.dump(merged, f, indent=2)
        
        print(f"✅ Created {output_file}\n")
    
    print("="*60)
    print("✅ All paraphrases merged!")

if __name__ == "__main__":
    main()
