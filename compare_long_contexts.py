# compare_long_contexts.py
# Compare hybrid vs naive LLM summarization on long legal documents
# Usage: python compare_long_contexts.py --model optimized_lcm.pt

import argparse, json, os, re, random, numpy as np, torch, boto3
import torch.nn.functional as F
from typing import List
import nltk
from sentence_transformers import SentenceTransformer
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn

from nltk.util import ngrams
from nltk.tokenize import word_tokenize

# --- Import models from other script ---
from evaluate_hybrid_model import summarize_hybrid, summarize_naive, split_sents

# ---------------------------------------------------------------------------- #
#                              METRIC DEFINITIONS                              #
# ---------------------------------------------------------------------------- #

class ConceptEncoder:
    """A wrapper for the SentenceTransformer model."""
    def __init__(self):
        try:
            self.model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
        except Exception as e:
            print(f"[ERROR] Could not load SentenceTransformer: {e}")
            self.model = None

    def embed(self, texts: List[str]) -> torch.Tensor:
        if self.model is None: return torch.zeros(len(texts), 768)
        return self.model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)

def analyze_summary_provenance(summary_text: str, doc_sents: List[str], doc_embeds: torch.Tensor, encoder: ConceptEncoder, min_similarity_threshold: float = 0.5) -> List[float]:
    """Analyzes the provenance of a summary by finding the source of each sentence."""
    if not summary_text or not doc_sents: return []
    summary_sents = split_sents(summary_text)
    if not summary_sents: return []
    summary_embeds = encoder.embed(summary_sents)
    
    provenance_percents = []
    for summary_embed in summary_embeds:
        sims = F.cosine_similarity(summary_embed.unsqueeze(0), doc_embeds)
        best_match_idx = torch.argmax(sims).item()
        position_percent = best_match_idx / len(doc_sents) if len(doc_sents) > 0 else 0.0
        provenance_percents.append(position_percent)
    return provenance_percents

def calculate_abstractiveness(summary_text: str, source_text: str, n: int = 3) -> float:
    """Calculates abstractiveness by measuring n-gram overlap. Higher score = more abstractive."""
    try:
        summary_tokens = word_tokenize(summary_text.lower())
        source_tokens = word_tokenize(source_text.lower())
    except Exception:
        summary_tokens = summary_text.lower().split()
        source_tokens = source_text.lower().split()
    if not summary_tokens or not source_tokens: return 0.0
    summary_ngrams = set(ngrams(summary_tokens, n))
    source_ngrams = set(ngrams(source_tokens, n))
    if not summary_ngrams: return 0.0
    overlap = len(summary_ngrams.intersection(source_ngrams))
    return 1 - (overlap / len(summary_ngrams))

# ------------------ Hallucination Detection (LLM-based) ------------------ #




        



# ---------------------------------------------------------------------------- #
#                               MAIN EVALUATION                              #
# ---------------------------------------------------------------------------- #

def run_full_evaluation(doc_name: str, doc_text: str, ref_summary_text: str, model_path: str, max_src_sents: int, bedrock_client, encoder: ConceptEncoder):
    print(f"\n{'='*30}\nEVALUATING: {doc_name}\n{'='*30}")
    print(f"Document length: {len(doc_text.split())} words")

    # --- 1. Generate Summaries ---
    print("\n1. Generating summaries...")
    hybrid_result = summarize_hybrid(model_path, doc_text, max_src=max_src_sents)
    naive_summary = summarize_naive(doc_text)
    print("[Hybrid Summary]:", hybrid_result['summary'])
    print("[Naive LLM Summary]:", naive_summary)

    # --- 2b. Hallucination Score (if doc < 5000 words, after summaries generated) ---

    # --- 2. Run All Metrics ---
    print("\n2. Running evaluations...")
    
    # Pre-compute embeddings for efficiency (for Provenance)
    doc_sents = split_sents(doc_text)
    doc_embeds = encoder.embed(doc_sents)

    # Standard Metrics
    rouge = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    hybrid_rouge = rouge.score(ref_summary_text, hybrid_result['summary'])
    naive_rouge = rouge.score(ref_summary_text, naive_summary)
    _, _, hybrid_bertscore = bert_score_fn([hybrid_result['summary']], [ref_summary_text], lang="en")
    _, _, naive_bertscore = bert_score_fn([naive_summary], [ref_summary_text], lang="en")

    # Provenance Analysis
    hybrid_provenance = analyze_summary_provenance(hybrid_result['summary'], doc_sents, doc_embeds, encoder, min_similarity_threshold=0.5)
    naive_provenance = analyze_summary_provenance(naive_summary, doc_sents, doc_embeds, encoder, min_similarity_threshold=0.5)

    # Abstractiveness
    hybrid_abstract = calculate_abstractiveness(hybrid_result['summary'], doc_text)
    naive_abstract = calculate_abstractiveness(naive_summary, doc_text)

    # --- 3. Print Report ---
    def format_prov(p): return [f"{pct:.0%}" if pct is not None else "N/A" for pct in p]
    print(f"\n{'='*25} FINAL REPORT: {doc_name} {'='*25}")
    print(f"| {'Abstractiveness (1=High)':<30} | {hybrid_abstract:.3f}{' ':<20} | {naive_abstract:.3f}{' ':<20} |")
    print(f"| {'BERTScore F1 (Semantic Sim.)':<30} | {hybrid_bertscore[0]:.3f}{' ':<20} | {naive_bertscore[0]:.3f}{' ':<20} |")
    print("-" * 90)
    print("Document Coverage (Provenance):")
    print(f"  - Hybrid: {format_prov(hybrid_provenance)}")
    print(f"  - Naive:  {format_prov(naive_provenance)}")


# IMPORTANT: Always use max_len=2048 for SinusoidalPositional and max_sents to match the model checkpoint.

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="optimized_lcm.pt", help="Path to the LCM model file.")
    parser.add_argument("--max_sents", type=int, default=2048, help="Max source sentences for hybrid model. Must be <= 2048.")
    args = parser.parse_args()

    # Enforce max_sents <= 2048
    if args.max_sents > 2048:
        print("[WARNING] max_sents > 2048 is not supported by the model checkpoint. Setting max_sents=2048.")
        args.max_sents = 2048

    # --- Setup clients ---
    try:
        bedrock_client = boto3.client(service_name="bedrock-runtime", region_name="eu-central-1")
    except Exception as e:
        print(f"[FATAL] Could not create boto3 client: {e}. Exiting.")
        exit()
    
    # Download NLTK data if not present
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading NLTK punkt tokenizer data...")
        nltk.download('punkt')
    
    # Ensure NLTK data path is set for subsequent calls
    nltk.data.path.append(os.path.join(os.path.expanduser('~'), 'nltk_data'))

    encoder = ConceptEncoder()
    if encoder.model is None:
        print("[FATAL] Could not load SentenceTransformer model. Exiting.")
        exit()

    # --- Load data and run evaluations ---
    DOCS_TO_EVAL = [
        #("GDPR", "GDPR.txt", "summary_GDPR.txt"),
        ("Prohibited AI Practices", "AI_practises_prohibited.txt", "AI_practises_prohibited.txt")
    ]
    for name, doc_path, sum_path in DOCS_TO_EVAL:
        try:
            with open(doc_path, 'r', encoding='utf-8') as f: doc = f.read()
            with open(sum_path, 'r', encoding='utf-8') as f: ref_sum = f.read()
            run_full_evaluation(name, doc, ref_sum, args.model, args.max_sents, bedrock_client, encoder)
        except FileNotFoundError as e:
            print(f"\n[ERROR] Could not find file for {name}: {e}. Skipping.")

    print("\nDone.")
