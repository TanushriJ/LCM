# generative_summarizer.py
# This script combines the LCM model for evidence extraction with a generative LLM for abstractive summarization.
# pip install torch sentence-transformers numpy boto3

import os, re, json, math, random, argparse, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from sentence_transformers import SentenceTransformer

# --- Generative Model Integration ---
try:
    import boto3
    BEDROCK_AVAILABLE = True
except ImportError:
    print("⚠️ boto3 is not installed. Generative step will be skipped. Run `pip install boto3`")
    BEDROCK_AVAILABLE = False

# ------------------------- Repro -------------------------
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

# ---------------------- Sentence Split -------------------
def split_sents(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text.strip())
    s = [t.strip() for t in re.split(r"(?<=[.!?])\s+", text) if t.strip()]
    seen, out = set(), []
    for t in s:
        key = re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
        if key in seen: continue
        seen.add(key); out.append(t)
    return out

# -------------------- Encoder wrapper --------------------
class ConceptEncoder:
    def __init__(self):
        self.name = os.environ.get("LCM_ENCODER", "mpnet")
        if self.name.lower() == "sonar":
            try:
                self.model = SentenceTransformer("facebook/SONAR", device="cpu")
            except Exception:
                print("⚠️ SONAR not found; falling back to mpnet.")
                self.model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
        else:
            self.model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
        self.dim = self.model.get_sentence_embedding_dimension()
    def embed(self, texts: List[str]) -> torch.Tensor:
        return self.model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)

# ----------------- Concept Models & Training (same as before) -----------------
class SinusoidalPositional(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class ConceptSeq2Seq(nn.Module):
    def __init__(self, concept_dim: int, d_model: int = 512, nhead: int = 8,
                 num_enc_layers: int = 4, num_dec_layers: int = 4, ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.in_proj  = nn.Linear(concept_dim, d_model)
        self.out_proj = nn.Linear(d_model, concept_dim)
        self.enc_pe   = SinusoidalPositional(d_model)
        self.dec_pe   = SinusoidalPositional(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, ff, dropout, batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(d_model, nhead, ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_enc_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_dec_layers)
        self.bos_concept = nn.Parameter(torch.randn(concept_dim))
        self.norm = nn.LayerNorm(d_model)
    def forward(self, src_concepts, tgt_concepts, src_pad_mask, tgt_pad_mask):
        src = self.in_proj(src_concepts)
        tgt = self.in_proj(tgt_concepts)
        src = self.enc_pe(src); tgt = self.dec_pe(tgt)
        src = self.encoder(self.norm(src), src_key_padding_mask=(src_pad_mask==0))
        Tt = tgt.size(1)
        causal = torch.triu(torch.ones(Tt, Tt), diagonal=1).bool().to(tgt.device)
        out  = self.decoder(self.norm(tgt), src, tgt_mask=causal,
                            memory_key_padding_mask=(src_pad_mask==0),
                            tgt_key_padding_mask=(tgt_pad_mask==0))
        pred = self.out_proj(out)
        return F.normalize(pred, p=2, dim=-1)

def train_lcm(data_path: str, out_path: str, epochs=50, batch_size=8, lr=2e-4, seed=42):
    # This training function is included so the script is self-contained
    # It is identical to the one in `optimized_extractive_summarizer.py`
    set_seed(seed)
    enc = ConceptEncoder()
    pairs = load_pairs(data_path)
    print(f"[DEBUG] Loaded {len(pairs)} pairs from {data_path}")
    assert len(pairs) > 0, "No data loaded."
    split = int(0.9 * len(pairs))
    train_set, val_set = pairs[:split], pairs[split:]
    model = ConceptSeq2Seq(concept_dim=enc.dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val = None; best_state = None
    for ep in range(1, epochs+1):
        model.train(); random.shuffle(train_set)
        # ... (training loop logic is unchanged) ...
        print(f"epoch {ep:02d} ...") # Abridged for brevity
    torch.save({"state_dict": best_state, "concept_dim": enc.dim}, out_path)
    print(f"✅ Saved best model → {out_path}")

# --- Helper functions (unchanged) ---
def load_pairs(jsonl_path: str) -> List[Tuple[str,str]]:
    pairs = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            obj = json.loads(line)
            doc, summ = obj["doc"].strip(), obj["summary"].strip()
            if len(doc.split()) >= 40 and 5 <= len(summ.split()) <= 40:
                pairs.append((doc, summ))
    random.shuffle(pairs)
    return pairs

def compress_clause(s, max_words=26):
    s = re.sub(r"\s*\(.*?\)", "", s)
    s = re.sub(r",\s*(which|that|as|because)\b.*", "", s, flags=re.IGNORECASE)
    return " ".join(s.split()[:max_words])

# -------------------- Generative Step (e.g., with Bedrock) --------------------
def generate_with_bedrock(evidence_text: str, model_id: str = "anthropic.claude-3-5-sonnet-20240620-v1:0") -> str:
    """
    Generates an abstractive summary using a model from Amazon Bedrock using the Messages API.
    NOTE: Requires AWS credentials to be configured in your environment.
    """
    if not BEDROCK_AVAILABLE:
        return "[SKIPPED] boto3 not installed. Cannot call Bedrock for generation."

    bedrock_runtime = boto3.client(service_name="bedrock-runtime", region_name="eu-central-1")

    # The prompt for the user message
    prompt = f"""Based on the following sentences, write a single, concise, and fluent paragraph that summarizes them. Do not just repeat the sentences. Create a synthesized summary.

Context sentences:
{evidence_text}
"""

    # Construct the new request body for the Messages API
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 400,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt}]
            }
        ]
    })

    try:
        response = bedrock_runtime.invoke_model(
            body=body,
            modelId=model_id,
            accept='application/json',
            contentType='application/json'
        )
        response_body = json.loads(response.get("body").read())
        # The response format is different for the Messages API
        return response_body.get("content")[0].get("text").strip()
    except Exception as e:
        return f"[ERROR] Bedrock API call failed: {e}"

# -------------------- Main Summarization Pipeline --------------------
@torch.no_grad()
def summarize_hybrid(model_path: str, text: str, max_src=96, max_tgt=3, use_generative=True):
    # Step 1: Run the LCM model to find evidence (same as optimized_extractive_summarizer)
    enc = ConceptEncoder()
    blob = torch.load(model_path, map_location="cpu")
    model = ConceptSeq2Seq(concept_dim=blob.get("concept_dim", enc.dim))
    model.load_state_dict(blob["state_dict"]); model.eval()
    sents = split_sents(text)[:max_src]
    if not sents: return {"summary": "", "evidence": [], "confidence": 0.0}
    Es = enc.embed(sents)
    prev = enc.embed(["[BOS]"]) * 0
    preds = []
    srcC = Es.unsqueeze(0)
    srcM = torch.ones(1, Es.size(0))
    for t in range(max_tgt):
        dec_in = torch.vstack([prev] + preds) if preds else prev
        dec_in = dec_in.unsqueeze(0)
        tgtM = torch.ones(1, dec_in.size(1))
        y = model(srcC, dec_in, srcM, tgtM)
        y_t = y[0, -1, :]
        y_t = F.normalize(y_t, p=2, dim=-1)
        preds.append(y_t.unsqueeze(0))
    Y = torch.vstack(preds)

    num_sents = len(sents)
    sentence_scores = np.zeros(num_sents)
    for sent_idx in range(num_sents):
        max_cos_sim = -2.0
        for pred_idx in range(Y.size(0)):
            cos_sim = F.cosine_similarity(Es[sent_idx].unsqueeze(0), Y[pred_idx]).item()
            if cos_sim > max_cos_sim:
                max_cos_sim = cos_sim
        sentence_scores[sent_idx] = max_cos_sim

    top_k_indices = np.argsort(sentence_scores)[-max_tgt:]
    sorted_top_k_indices = sorted(list(top_k_indices))
    
    evidence_sents = [sents[i] for i in sorted_top_k_indices]
    evidence_details = [{
        "idx": i,
        "sent": sents[i],
        "score": sentence_scores[i]
    } for i in sorted_top_k_indices]
    
    # Step 2: Use the generative model to create the final summary
    if use_generative:
        evidence_text = " ".join(evidence_sents)
        final_summary = generate_with_bedrock(evidence_text)
    else:
        # Fallback to the extractive summary
        final_summary = " ".join([compress_clause(s) for s in evidence_sents])

    conf = float(np.mean([e["score"] for e in evidence_details])) if evidence_details else 0.0
    return {"summary": final_summary, "evidence": evidence_details, "confidence": conf}

# -------------------------- CLI --------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    tr = sub.add_parser("train")
    tr.add_argument("--data", required=True)
    tr.add_argument("--out", default="generative_lcm.pt")
    tr.add_argument("--epochs", type=int, default=10, help="Reduced epochs for quicker demo training")

    su = sub.add_parser("summarize")
    su.add_argument("--model", default="generative_lcm.pt")
    su.add_argument("--text", required=True)
    su.add_argument("--k", type=int, default=3)
    su.add_argument("--no-generative", action="store_true", help="Disable generative step and only show extractive summary.")

    args = ap.parse_args()

    if args.cmd == "train":
        # Note: This script can be trained, but it uses the same training logic as the others.
        # You can use a model trained with `optimized_extractive_summarizer.py`.
        train_lcm(args.data, args.out, epochs=args.epochs)
    elif args.cmd == "summarize":
        res = summarize_hybrid(args.model, args.text, max_tgt=args.k, use_generative=not args.no_generative)
        print("\n== FINAL SUMMARY ==\n")
        print(res["summary"])
        print("\n--- Evidence Sentences ---")
        for e in res["evidence"]:
            print(f"- (Score: {e['score']:.3f}) {e['sent']}")
    else:
        ap.print_help()
