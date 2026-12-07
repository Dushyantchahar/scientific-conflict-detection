# Assignment 1: Detecting Scientific Conflicts with Prompting
# Add your Gemini API key to run the prompt
## Repository Structure
- `data/gold_labels/`: Reference JSON annotations for the three paper pairs.
- `data/papers_text.json`: Input abstracts/sections used across prompting experiments.
- `src/run_prompting.py`: Runs zero-shot and few-shot structured prompting strategies.
- `outputs/`: Generated JSON predictions from the LLM.

## Setup & Reproduction
1. Install dependencies:
   ```bash
   pip install openai