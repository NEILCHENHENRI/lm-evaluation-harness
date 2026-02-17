import anthropic
import json
from datasets import load_dataset
from tqdm import tqdm
import time
import os
import random

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# Set seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Dataset loading configurations
DATASET_CONFIGS = {
    "arc_challenge": {
        "path": "allenai/ai2_arc",
        "name": "ARC-Challenge",
        "split": "test",
        "question_field": "question",
        "sample_size": None  # Use all questions
    },
    "hellaswag": {
        "path": "hellaswag",
        "name": None,
        "split": "validation",
        "question_field": "ctx",
        "sample_size": 1111  # Random sample
    },
    "commonsenseqa": {
        "path": "commonsense_qa",
        "name": None,
        "split": "validation",
        "question_field": "question",
        "sample_size": None  # Use all questions
    },
    "piqa": {
        "path": "piqa",
        "name": None,
        "split": "validation",
        "question_field": "goal",
        "sample_size": 1111  # Random sample
    }
}

VARIANTS = {
    "detailed": {
        "system": "You are a prompt engineering expert. Paraphrase the given question to be more detailed and explicit while preserving its exact meaning and answer.",
        "user_template": 'Paraphrase this question to be more detailed:\n\nOriginal: "{question}"\n\nProvide ONLY the paraphrased question, no labels, no explanation.'
    },
    "contextualized": {
        "system": "You are a prompt engineering expert. Paraphrase the given question to include relevant context while preserving its exact meaning and answer.",
        "user_template": 'Add context to this question:\n\nOriginal: "{question}"\n\nProvide ONLY the paraphrased question, no labels, no explanation.'
    },
    "casual": {
        "system": "You are a prompt engineering expert. Paraphrase the given question in a conversational, casual tone while preserving its exact meaning and answer.",
        "user_template": 'Paraphrase this question casually:\n\nOriginal: "{question}"\n\nProvide ONLY the paraphrased question, no labels, no explanation.'
    }
}

def generate_variant(question: str, variant_type: str) -> str:
    """Generate question-specific paraphrase using Claude API"""
    config = VARIANTS[variant_type]
    
    try:
        message = client.messages.create(
            model="claude-haiku-4-5-20251101",
            # max_tokens=300,
            system=config["system"],
            messages=[{
                "role": "user",
                "content": config["user_template"].format(question=question)
            }]
        )
        return message.content[0].text.strip()
    except Exception as e:
        print(f"Error generating {variant_type}: {e}")
        return None

def process_dataset(dataset_key: str):
    """Generate paraphrases for single dataset"""
    config = DATASET_CONFIGS[dataset_key]
    
    # Load dataset
    print(f"\n{'='*60}")
    print(f"Loading {dataset_key}...")
    print(f"{'='*60}")
    
    if config["name"]:
        dataset = load_dataset(config["path"], config["name"], split=config["split"])
    else:
        dataset = load_dataset(config["path"], split=config["split"])
    
    # Extract questions
    questions = [item[config["question_field"]] for item in dataset]
    print(f"📊 {dataset_key}: {len(questions)} questions (original)")
    
    # Sample if configured
    if config["sample_size"] and config["sample_size"] < len(questions):
        indices = random.sample(range(len(questions)), config["sample_size"])
        indices.sort()  # Keep in original order
        questions = [questions[i] for i in indices]
        print(f"📊 Sampled {len(questions)} questions (seed={RANDOM_SEED})")
    
    # Generate variants
    results = {}
    for variant_type in VARIANTS.keys():
        print(f"\n  Generating {variant_type}...")
        variant_pairs = []  # Store (original, paraphrased) pairs
        
        for i, question in enumerate(tqdm(questions, desc=variant_type)):
            paraphrased = generate_variant(question, variant_type)
            
            # Store both original and paraphrased
            variant_pairs.append({
                "original": question,
                "paraphrased": paraphrased if paraphrased else question,
                "index": i
            })
            
            # Rate limiting
            time.sleep(0.2)  # ~5 requests/second
            
            # Batch pause every 50 requests
            if (i + 1) % 50 == 0:
                time.sleep(2)
        
        results[variant_type] = variant_pairs
        
        # Save intermediate results
        output_file = f"{dataset_key}_question_{variant_type}_paraphrase.json"
        with open(output_file, "w") as f:
            json.dump({
                "dataset": dataset_key,
                "variant_type": variant_type,
                "random_seed": RANDOM_SEED,
                "sample_size": config["sample_size"],
                "num_questions": len(questions),
                "variants": variant_pairs
            }, f, indent=2)
        
        print(f"  ✅ Saved to {output_file}")
    
    return results

def main():
    print("\n🚀 Starting question-specific paraphrase generation")
    print(f"Random seed: {RANDOM_SEED}")
    print("="*60)
    
    all_results = {}
    
    for dataset_key in DATASET_CONFIGS.keys():
        try:
            results = process_dataset(dataset_key)
            all_results[dataset_key] = results
        except Exception as e:
            print(f"❌ Error processing {dataset_key}: {e}")
            continue
    
    # Save combined results
    with open("question_variants_for_all_datasets.json", "w") as f:
        json.dump({
            "random_seed": RANDOM_SEED,
            "datasets": all_results
        }, f, indent=2)
    
    print("\n" + "="*60)
    print("✅ All datasets complete!")
    print("="*60)
    
    # Cost estimate
    total_calls = 0
    for dataset_key, config in DATASET_CONFIGS.items():
        if config["name"]:
            dataset = load_dataset(config["path"], config["name"], split=config["split"])
        else:
            dataset = load_dataset(config["path"], split=config["split"])
        
        num_questions = min(config["sample_size"] or len(dataset), len(dataset))
        dataset_calls = num_questions * 3  # 3 variants
        total_calls += dataset_calls
        print(f"\n{dataset_key}:")
        print(f"  Questions: {num_questions}")
        print(f"  API calls: {dataset_calls}")
    
    total_tokens = total_calls * 150  # ~150 tokens per call
    cost = (total_tokens / 1_000_000) * 1.00  # $1/MTok for Haiku
    
    print(f"\n💰 Total API calls: {total_calls:,}")
    print(f"💰 Estimated tokens: {total_tokens:,}")
    print(f"💰 Estimated cost: ${cost:.2f}")
    
    # Time estimate
    sleep_time = total_calls * 0.2 / 60  # minutes
    api_time = total_calls * 0.7 / 60  # ~0.7s latency per call
    total_time = sleep_time + api_time
    print(f"⏱️  Estimated time: {total_time:.1f} minutes (~{total_time/60:.1f} hours)")
    
    print(f"\n📁 Output files:")
    for dataset_key in DATASET_CONFIGS.keys():
        for variant_type in VARIANTS.keys():
            print(f"  - {dataset_key}_question_{variant_type}_paraphrase.json")

if __name__ == "__main__":
    main()