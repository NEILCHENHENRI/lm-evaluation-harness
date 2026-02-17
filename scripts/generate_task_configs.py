"""Generate YAML task configs for all prompt variants"""
from pathlib import Path

DATASETS = {
    "arc_challenge": {
        "dir": "arc",
        "prefix": "arc_prompt_variants",
        "include": "arc_challenge.yaml",
        "question_field": "question",
        "roleplay": "You are a science teacher helping students understand scientific concepts.",
        "needs_process_docs": False
    },
    "hellaswag": {
        "dir": "hellaswag",
        "prefix": "hellaswag_prompt_variants",
        "include": "hellaswag.yaml",
        "question_field": "query",  # ← Different field name!
        "roleplay": "You are a common sense reasoning expert helping with everyday scenarios.",
        "needs_process_docs": True
    },
    "commonsenseqa": {
        "dir": "commonsense_qa",
        "prefix": "commonsenseqa_prompt_variants",
        "include": "default.yaml",
        "question_field": "question",
        "roleplay": "You are a reasoning expert helping with logical questions.",
        "needs_process_docs": False
    }
}

VARIANTS = {
    "v0_baseline": {
        "doc_to_text_template": "Question: {{{FIELD}}}\\nAnswer:",
        "description": "Baseline prompt format",
        "alias": "baseline"
    },
    "v1_minimal": {
        "doc_to_text_template": "{{{FIELD}}}",
        "description": "Minimal prompt - question only",
        "alias": "minimal"
    },
    "v2_explicit": {
        "doc_to_text_template": "Read the following question carefully and select the correct answer from the choices provided.\\n\\nQuestion: {{{FIELD}}}\\n\\nAnswer:",
        "description": "Explicit instructions format",
        "alias": "explicit"
    },
    "v3_metacognitive": {
        "doc_to_text_template": "Think carefully about this question before answering.\\n\\nQuestion: {{{FIELD}}}\\n\\nAnswer:",
        "description": "Meta-cognitive prompt",
        "alias": "metacognitive"
    },
    "v4_polite": {
        "doc_to_text_template": "Please read the following question and provide the correct answer.\\n\\nQuestion: {{{FIELD}}}\\n\\nAnswer:",
        "description": "Polite instruction style",
        "alias": "polite"
    },
    "v5_roleplay": {
        "doc_to_text_template": "{roleplay}\\n\\nQuestion: {{{FIELD}}}\\n\\nAnswer:",
        "description": "Role-play variant",
        "alias": "roleplay",
        "needs_roleplay": True
    },
    "v6_formal": {
        "doc_to_text_template": "!function utils.formal_prompt",
        "description": "LLM-generated formal/academic variant",
        "alias": "formal",
        "llm_generated": True
    },
    "v7_scaffolded": {
        "doc_to_text_template": "!function utils.scaffolded_prompt",
        "description": "LLM-generated with reasoning hints",
        "alias": "scaffolded",
        "llm_generated": True
    },
    "v8_simplified": {
        "doc_to_text_template": "!function utils.simplified_prompt",
        "description": "LLM-generated simplified variant",
        "alias": "simplified",
        "llm_generated": True
    }
}

def create_variant_yaml(dataset_config: dict, variant_name: str, variant_config: dict) -> str:
    task_name = f"{dataset_config['prefix']}_{variant_name}"
    doc_to_text = variant_config["doc_to_text_template"]
    
    # Replace {FIELD} with actual field name for this dataset
    field_name = dataset_config["question_field"]
    doc_to_text = doc_to_text.replace("{FIELD}", field_name)
    
    if variant_config.get("needs_roleplay"):
        doc_to_text = doc_to_text.format(roleplay=dataset_config["roleplay"])
    
    yaml_lines = [
        f"task: {task_name}",
        f"include: {dataset_config['include']}"
    ]
    
    if dataset_config.get("needs_process_docs", False):
        yaml_lines.append("process_docs: !function utils.process_docs")
    
    # CRITICAL FIX: Don't quote !function directives
    if doc_to_text.startswith("!function"):
        yaml_lines.append(f"doc_to_text: {doc_to_text}")  # NO QUOTES
    else:
        yaml_lines.append(f'doc_to_text: "{doc_to_text}"')  # WITH QUOTES

    yaml_lines.extend([
        # f'doc_to_text: "{doc_to_text}"',
        f"task_alias: {variant_config['alias']}",
        "metadata:",
        "  version: 1.0",
        f"  description: \"{variant_config['description']}\""
    ])
    
    return "\n".join(yaml_lines) + "\n"

def create_group_yaml(dataset_config: dict) -> str:
    task_list = [f"{dataset_config['prefix']}_{variant_name}" 
                 for variant_name in VARIANTS.keys()]
    
    tasks_yaml = "\n".join(f"  - {task}" for task in task_list)
    
    return f"""group: {dataset_config['prefix']}
task:
{tasks_yaml}
metadata:
  version: 1.0
"""

def generate_dataset_configs(dataset_name: str, dataset_config: dict):
    base_path = Path("lm_eval/tasks")
    task_dir = base_path / dataset_config['dir']
    
    for variant_name, variant_config in VARIANTS.items():
        yaml_content = create_variant_yaml(dataset_config, variant_name, variant_config)
        output_file = task_dir / f"{dataset_config['prefix']}_{variant_name}.yaml"
        output_file.write_text(yaml_content)
    
    group_yaml = create_group_yaml(dataset_config)
    (task_dir / f"_{dataset_config['prefix']}.yaml").write_text(group_yaml)
    
    print(f"✅ Generated configs in lm_eval/tasks/{dataset_config['dir']}/")
    if dataset_config.get("needs_process_docs"):
        print(f"   → Added process_docs (dataset filtering)")

def main():
    print("\n📝 Generating task configuration files...")
    print("="*60)
    
    for dataset_name, dataset_config in DATASETS.items():
        generate_dataset_configs(dataset_name, dataset_config)
    
    print("="*60)
    print("✅ All task configs generated!")

if __name__ == "__main__":
    main()
