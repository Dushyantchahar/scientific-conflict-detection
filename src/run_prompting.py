import json
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# Initialize the Gemini client with your API key
GEMINI_API_KEY = "Add your Gemini API key here"
client = genai.Client(api_key=GEMINI_API_KEY)
MODEL_NAME = "gemini-3.5-flash-lite"

# Define strict output schema matching the assignment requirements
class ConflictOutput(BaseModel):
    conflicting_claim: str = Field(
        description="The main claim on which the two papers disagree."
    )
    conflict_type: Literal[
        "contradictory_results",
        "methodological_disagreement",
        "replication_failure",
        "definition_scope_mismatch",
        "effect_size_disagreement",
        "outdated_information",
    ] = Field(description="One of the six valid conflict categories.")
    explanation: str = Field(
        description="Two to four sentences explaining the scientific disagreement."
    )

CONFLICT_DEFINITIONS = """
Valid conflict_type categories (choose exactly one):
- contradictory_results: The studies report opposing findings for the same question.
- methodological_disagreement: Differences in methods, data, or experimental setups lead to different conclusions.
- replication_failure: A later study cannot reproduce a result reported by an earlier study.
- definition_scope_mismatch: The apparent conflict comes from different definitions, populations, or conditions.
- effect_size_disagreement: Both studies find an effect in the same direction but estimate very different magnitudes.
- outdated_information: A claim from an earlier paper is challenged by more recent evidence.
"""

def build_strategy_1_prompt(pair: dict) -> tuple[str, str]:
    """Strategy 1: Direct Zero-Shot Prompting."""
    system_instruction = (
        "You are a scientific literature analyst. Identify the core scientific disagreement "
        "between Paper A and Paper B. Return valid JSON matching the requested schema."
    )
    user_prompt = f"""{CONFLICT_DEFINITIONS}

Paper A ({pair['paper_a_title']}):
{pair['paper_a_text']}

Paper B ({pair['paper_b_title']}):
{pair['paper_b_text']}
"""
    return system_instruction, user_prompt

def build_strategy_2_prompt(pair: dict) -> tuple[str, str]:
    """Strategy 2: Few-Shot + Structured Evidence Comparison Prompting."""
    system_instruction = (
        "You are a scientific peer reviewer analyzing disagreements between two studies. "
        "Compare Paper A's claim, methodology, and evaluation setup against Paper B's before "
        "classifying the conflict. Return valid JSON matching the requested schema."
    )
    few_shot_example = """
Example Input:
Paper A (Neural Reranking Beats BM25): Reports a +12% NDCG gain on MS MARCO using cross-encoders.
Paper B (Revisiting Retrieval Baselines): Shows that tuning BM25 hyperparameters eliminates the gap on out-of-domain datasets.

Example Output:
{
  "conflicting_claim": "Cross-encoder neural rerankers substantially outperform lexical BM25 retrieval across search benchmarks.",
  "conflict_type": "methodological_disagreement",
  "explanation": "Paper A reports strong gains for neural rerankers against an untuned baseline on in-domain data. Paper B shows that this advantage disappears when BM25 is properly tuned and evaluated on out-of-domain benchmarks, indicating the disagreement stems from baseline configuration and evaluation setup."
}
"""
    user_prompt = f"""{CONFLICT_DEFINITIONS}

{few_shot_example}

Now analyze the following pair step by step internally (comparing claims, methods, and evidence) and return the final JSON object:

Paper A ({pair['paper_a_title']}):
{pair['paper_a_text']}

Paper B ({pair['paper_b_title']}):
{pair['paper_b_text']}
"""
    return system_instruction, user_prompt

def run_experiment():
    papers_path = Path("data/papers_text.json")
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = json.loads(papers_path.read_text(encoding="utf-8"))
    strategies = {
        "strategy1_zeroshot": build_strategy_1_prompt,
        "strategy2_fewshot_structured": build_strategy_2_prompt,
    }

    for pair in pairs:
        for strat_name, prompt_fn in strategies.items():
            sys_inst, user_prompt = prompt_fn(pair)
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=sys_inst,
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=ConflictOutput,
                ),
            )
            result = json.loads(response.text)
            out_file = output_dir / f"{pair['pair_id']}_{strat_name}.json"
            out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"Saved {out_file}: {result['conflict_type']}")

if __name__ == "__main__":
    run_experiment()