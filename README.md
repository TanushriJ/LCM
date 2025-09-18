# LCM Hybrid Summarization Pipeline

## Overview
This project implements a Large Concept Model (LCM)-inspired pipeline for summarizing long legal documents. It combines extractive summarization with a concept-aware sequence-to-sequence (Seq2Seq) model, and evaluates summaries using concept-based metrics.

## Training Data
- The model is trained on a small dataset of ~100 legal document-summary pairs.
- Training data should be in JSONL format, with each line containing:
  ```json
  {"doc": "<document text>", "summary": "<summary text>"}
  ```
- Example file: `summarizer_train.jsonl`

## Model Training
- The script `generative_summarizer.py` contains a training function and CLI.
- To train the LCM model:
  ```sh
  python generative_summarizer.py train --data summarizer_train.jsonl --out optimized_lcm.pt --epochs 50
  ```
- This will save the trained model as `optimized_lcm.pt`.

## How the Model is Trained
- The `train_lcm` function in `generative_summarizer.py`:
  - Loads document-summary pairs from the JSONL file.
  - Splits into train/validation sets.
  - Trains the ConceptSeq2Seq model to map document concepts to summary concepts.
  - Uses AdamW optimizer and saves the best model state.

## Running Summarization & Evaluation
- To generate and evaluate summaries, use `evaluate_hybrid_model.py`:
  ```sh
  python evaluate_hybrid_model.py --model optimized_lcm.pt --data summarizer_train.jsonl
  ```
- This script will:
  - Load the trained model and test data
  - Generate summaries using both the hybrid and naive LLM approaches
  - Evaluate with ROUGE and BERTScore

## Scripts
- `generative_summarizer.py`: Training and summarization pipeline (with CLI)
- `evaluate_hybrid_model.py`: Evaluation and comparison of hybrid vs naive summarization
- `compare_long_contexts.py`: (Optional) Additional evaluation/experiments

## Requirements
- Python 3.8+
- Install dependencies:
  ```sh
  pip install -r requirements.txt
  ```

## Notes
- AWS Bedrock access is required for LLM-based generation (set up credentials as needed).
- No external NLP dependencies (like NLTK) required.
- Modular codebase for LCM research and extension.

---
For more details, see code comments and example scripts.
