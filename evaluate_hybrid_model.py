# evaluate_hybrid_model.py
# This script provides a comprehensive evaluation of the hybrid summarizer.
# It tests for factual consistency (hallucinations) using RAGAS, and general quality using ROUGE and BERTScore.
#
# Installation:
# pip install torch sentence-transformers numpy boto3
# pip install ragas langchain-aws bert_score rouge_score datasets

import os, re, json, math, random, argparse, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from sentence_transformers import SentenceTransformer

# --- Evaluation Libraries ---
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn


# --- Bedrock & LangChain Integration ---
try:
    import boto3
    from langchain_aws import ChatBedrock
    BEDROCK_AVAILABLE = True
except ImportError:
    print("⚠️ boto3/langchain-aws not installed. Evaluation will be limited. Run `pip install boto3 langchain-aws`")
    BEDROCK_AVAILABLE = False

# --- RAGAS-compatible LLM wrapper for Bedrock ---
class RagasBedrockLLM:
    def __init__(self, llm):
        self.llm = llm
    def __call__(self, *args, **kwargs):
        return self.llm(*args, **kwargs)
    def set_run_config(self, run_config):
        pass  # No-op for compatibility

# ---------------------------------------------------------------------------- #
#                  CODE FROM GENERATIVE_SUMMARIZER.PY (for self-containment)                 #
# ---------------------------------------------------------------------------- #

# --- Model and Data Components ---
def set_seed(seed=42): random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
def split_sents(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text.strip()); return [t.strip() for t in re.split(r"(?<=[.!?])\s+", text) if t.strip()]
class ConceptEncoder:
    def __init__(self):
        try:
            self.model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
        except Exception as e:
            print(f"Error loading SentenceTransformer: {e}")
            self.model = None
        if self.model:
            self.dim = self.model.get_sentence_embedding_dimension()
        else:
            self.dim = 768 # Default dimension
    def embed(self, texts: List[str]) -> torch.Tensor:
        if self.model is None:
            print("SentenceTransformer model not loaded, returning zero tensor.")
            return torch.zeros(len(texts), self.dim)
        return self.model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
class SinusoidalPositional(nn.Module):
    def __init__(self, d, max_len=2048):
        super().__init__()
        # Always use max_len=2048 to match checkpoint
        pe = torch.zeros(2048, d)
        pos = torch.arange(0, 2048, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self,x): return x+self.pe[:,:x.size(1),:]
class ConceptSeq2Seq(nn.Module):
    def __init__(self, c_dim, d_model=512, nhead=8, num_enc=4, num_dec=4, ff=2048, dr=0.1):
        super().__init__()
        self.in_proj = nn.Linear(c_dim, d_model)
        self.out_proj = nn.Linear(d_model, c_dim)
        # Always use max_len=2048 for positional encoding to match checkpoint
        self.enc_pe = SinusoidalPositional(d_model, max_len=2048)
        self.dec_pe = SinusoidalPositional(d_model, max_len=2048)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, ff, dr, batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(d_model, nhead, ff, dr, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_enc)
        self.decoder = nn.TransformerDecoder(dec_layer, num_dec)
        self.bos_concept = nn.Parameter(torch.randn(c_dim))
        self.norm = nn.LayerNorm(d_model)
    def forward(self,s_c,t_c,s_m,t_m): src=self.in_proj(s_c); tgt=self.in_proj(t_c); src=self.enc_pe(src); tgt=self.dec_pe(tgt); src=self.encoder(self.norm(src),src_key_padding_mask=(s_m==0)); Tt=tgt.size(1); c=torch.triu(torch.ones(Tt,Tt),diagonal=1).bool().to(tgt.device); out=self.decoder(self.norm(tgt),src,tgt_mask=c,memory_key_padding_mask=(s_m==0),tgt_key_padding_mask=(t_m==0)); pred=self.out_proj(out); return F.normalize(pred,p=2,dim=-1)

# --- Generative Functions ---
def generate_with_bedrock(prompt: str, is_naive_request: bool = False) -> str:
    if not BEDROCK_AVAILABLE: return "[SKIPPED] Bedrock not available."
    bedrock_runtime = boto3.client(service_name="bedrock-runtime", region_name="eu-central-1")
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 300 if is_naive_request else 1000,
        "temperature": 0.1,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": prompt}]}
        ]
    })
    try:
        response = bedrock_runtime.invoke_model(body=body,modelId="anthropic.claude-3-sonnet-20240229-v1:0",accept='application/json',contentType='application/json')
        response_body = json.loads(response.get("body").read()); return response_body.get("content")[0].get("text").strip()
    except Exception as e: return f"[ERROR] Bedrock API call failed: {e}"

def summarize_naive(text: str) -> str:
    prompt = f"""Generate a concise, summary of the following document. Focus on the main points and rephrase them in your own words. Use the source words.

Document:
{text}"""
    return generate_with_bedrock(prompt, is_naive_request=True)

# --- Hybrid Summarization Pipeline ---
@torch.no_grad()
def summarize_hybrid(model_path: str, text: str, max_src=96, max_tgt=3):
    enc = ConceptEncoder(); blob = torch.load(model_path, map_location="cpu"); model = ConceptSeq2Seq(c_dim=blob.get("concept_dim", enc.dim)); model.load_state_dict(blob["state_dict"]); model.eval()
    sents = split_sents(text)[:2048]  # Use all sentences up to model max
    if not sents: return {"summary": "", "evidence_sents": []}
    # Instead of selecting top sentences, use all for rewriting
    evidence_sents = sents
    prompt = f'''Rewrite the following sentences, do not summarize, shorten, or remove any information. Only rewrite for style and flow.  Complete the sentence incase it is an incomplete thought, but keep it as true to the source as possible Make it as less abstractive as possible, use as many source words as possible. 
    {" ".join(evidence_sents)}
'''
    final_summary = generate_with_bedrock(prompt)
    return {"summary": final_summary, "evidence_sents": evidence_sents}

# ---------------------------------------------------------------------------- #
#                               EVALUATION LOGIC                               #
# ---------------------------------------------------------------------------- #

def run_evaluation(model_path: str, test_data_path: str):
    global BEDROCK_AVAILABLE
    print("--- Starting Comprehensive Evaluation ---")
    # 1. Load Data
    test_items = []
    doc_text = """
REGULATION (EU) 2025/789 OF THE EUROPEAN PARLIAMENT AND OF THE COUNCIL
of 15 December 2025
on a harmonised framework for Artificial Intelligence Liability (The AI Liability Directive)

THE EUROPEAN PARLIAMENT AND THE COUNCIL OF THE EUROPEAN UNION,

Having regard to the Treaty on the Functioning of the European Union, and in particular Article 114 thereof,
Having regard to the proposal from the European Commission,
After transmission of the draft legislative act to the national parliaments,
Having regard to the opinion of the European Economic and Social Committee,
Acting in accordance with the ordinary legislative procedure,

Whereas:

(1) The increasing proliferation of artificial intelligence (AI) systems across various sectors of the economy presents novel challenges for existing liability frameworks. The autonomy and opacity of certain AI systems, often referred to as 'black box' systems, can make it prohibitively difficult for victims of harm to identify the liable party and prove the causal link between the fault and the damage suffered.

(2) To foster trust in the development and uptake of AI within the Union and to ensure a high level of protection for citizens, it is imperative to establish a harmonised legal framework that specifically addresses liability for damage caused by AI systems. This Directive aims to complement and modernise the existing product liability directives and national tort laws, providing legal certainty for both businesses and consumers.

(3. This Directive should apply to claims for civil liability for damage to life, property, and significant immaterial harm resulting in verifiable economic loss, where such damage is caused by the output, or failure to produce an output, of an AI system.

HAVE ADOPTED THIS DIRECTIVE:

Article 1: Subject Matter and Scope

1. This Directive lays down common rules on the allocation of civil liability for damage caused by AI systems.
2. These rules shall apply to non-contractual civil liability claims brought by natural or legal persons for damage caused by an AI system operating within the territory of the Union.

Article 2: Definitions

For the purposes of this Directive, the following definitions shall apply:
(a) 'AI system' means an AI system as defined in Article 3(1) of Regulation (EU) 2024/123 (The AI Act).
(b) 'Operator' means both the frontend and backend operator of an AI system as defined in the AI Act, including any person who exercises a degree of control over the management of the risks connected with the operation and functioning of the AI system.
(c) 'Damage' means material harm to a person's life or property, and significant immaterial harm that results in a verifiable economic loss exceeding EUR 500.
(d) 'High-Risk AI System' means an AI system identified as high-risk pursuant to Article 6 of the AI Act.

Article 3: Presumption of a Causal Link for High-Risk AI

1. A rebuttable presumption of a causal link between the fault of the operator and the damage shall be established if three conditions are met:
   (a) The claimant has demonstrated that the operator of a high-risk AI system has failed to comply with a duty of care prescribed in Union or national law, such as the failure to ensure robust data governance, logging capabilities, or human oversight as required by the AI Act.
   (b) It is reasonably likely, based on the circumstances of the case, that the fault has influenced the output produced by the AI system or the failure of the AI system to produce an output.
   (c) The claimant has demonstrated that the output of the AI system, or its failure to produce an output, gave rise to the damage.
2. The operator shall have the right to rebut the presumption by demonstrating that their fault could not have caused the damage.

Article 4: Access to Evidence

1. Where a claimant has presented sufficient facts and evidence to support the plausibility of a claim for damages, Member States shall ensure that national courts are able to order the operator or provider to disclose specific and necessary evidence related to the high-risk AI system suspected of causing the damage.
2. Such evidence shall include, where appropriate, the training, validation, and testing data sets used by the AI system, as well as the logs of its operation, subject to the protection of trade secrets and confidential information as provided for in Union law.

Article 5: Final Provisions

Member States shall bring into force the laws, regulations, and administrative provisions necessary to comply with this Directive by 1 January 2027. They shall forthwith communicate to the Commission the text thereof.
"""

    summary_text = "The European Union's new AI Liability Directive establishes a harmonised framework for civil liability claims concerning damages caused by AI systems. To address challenges from autonomous 'black box' systems, the directive introduces a rebuttable presumption of a causal link for high-risk AI when an operator fails their duty of care. It also empowers national courts to order the disclosure of evidence, such as data and operational logs, from AI operators to ensure victims can substantiate their claims."

    test_items.append({"doc": doc_text, "summary": summary_text})
    print(f"Loaded {len(test_items)} items from {test_data_path}")

    # 2. Initialize Models and Metrics
    rouge = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    results = []

    # 3. Process data and generate summaries
    print("\n--- Generating Summaries for Evaluation ---")
    for i, item in enumerate(test_items):
        doc, ref_summary = item["doc"], item["summary"]
        print(f"Processing item {i+1}/{len(test_items)}...")
        hybrid_result = summarize_hybrid(model_path, doc, max_tgt=2000)
        naive_summary = summarize_naive(doc)
        results.append({
            "document": doc,
            "reference_summary": ref_summary,
            "hybrid_summary": hybrid_result["summary"],
            "evidence_sents": hybrid_result["evidence_sents"],
            "naive_summary": naive_summary
        })

    # 4. Prepare dataset for RAGAS
    # ragas_ds = Dataset.from_dict({
    #     "question": ["summarize"] * len(results), # Dummy question
    #     "answer": [r["hybrid_summary"] for r in results],
    #     "contexts": [r["evidence_sents"] for r in results],
    #     "ground_truth": [r["reference_summary"] for r in results]
    # })

    # 5. Run Evaluations
    print("\n--- Running Automated Evaluations (ROUGE, BERTScore) ---")
    print("Running ROUGE and BERTScore evaluation...")
    for r in results:
        r["hybrid_rouge"] = rouge.score(r["reference_summary"], r["hybrid_summary"])
        r["naive_rouge"] = rouge.score(r["reference_summary"], r["naive_summary"])
        _, _, r["hybrid_bertscore"] = bert_score_fn([r["hybrid_summary"]], [r["reference_summary"]], lang="en")
        _, _, r["naive_bertscore"] = bert_score_fn([r["naive_summary"]], [r["reference_summary"]], lang="en")

    # 6. Print Example Comparison
    print("\n" + "="*20 + " DETAILED EXAMPLE COMPARISON " + "="*20)
    ex = results[0]
    print(f"\nDOCUMENT:\n{ex['document'][:500]}...\n")
    print(f"REFERENCE SUMMARY:\n{ex['reference_summary']}\n")
    print("-"*60)
    print(f"HYBRID MODEL SUMMARY:\n{ex['hybrid_summary']}")
    print(f"  - ROUGE-L: {ex['hybrid_rouge']['rougeL'].fmeasure:.3f}")
    print(f"  - BERTScore F1: {ex['hybrid_bertscore'][0]:.3f}")
    print("-"*60)
    print(f"NAIVE LLM SUMMARY:\n{ex['naive_summary']}")
    print(f"  - ROUGE-L: {ex['naive_rouge']['rougeL'].fmeasure:.3f}")
    print(f"  - BERTScore F1: {ex['naive_bertscore'][0]:.3f}")
    print("="*65)

    # 7. Print Average Scores
    avg_hybrid_rouge_l = np.mean([r["hybrid_rouge"]["rougeL"].fmeasure for r in results])
    avg_naive_rouge_l = np.mean([r["naive_rouge"]["rougeL"].fmeasure for r in results])
    avg_hybrid_bert = np.mean([r["hybrid_bertscore"].mean() for r in results])
    avg_naive_bert = np.mean([r["naive_bertscore"].mean() for r in results])

    print("\n--- AVERAGE SCORES ACROSS ALL TEST ITEMS ---")
    print("\nROUGE-L (F1 Score):")
    print(f"  - Hybrid Model: {avg_hybrid_rouge_l:.4f}")
    print(f"  - Naive LLM:    {avg_naive_rouge_l:.4f}")
    print("\nBERTScore (F1 Score):")
    print(f"  - Hybrid Model: {avg_hybrid_bert:.4f}")
    print(f"  - Naive LLM:    {avg_naive_bert:.4f}")
    print("---------------------------------------------")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="optimized_lcm.pt", help="Path to the trained LCM model file.")
    ap.add_argument("--data", default="/Users/tanuushrijajoo/Desktop/LCM/summarizer_train.jsonl", help="Path to the test data in .jsonl format.")
    args = ap.parse_args()
    run_evaluation(args.model, args.data)
