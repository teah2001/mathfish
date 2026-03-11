"""
Component 2: Run reranker (cross-encoder) inference.
Takes bi-encoder predictions (top-k per problem), scores each (problem, candidate_standard)
with the cross-encoder, and outputs re-ranked predictions (top-n by score).

Usage:
  python scripts/run_reranker_inference.py \
    --checkpoint_dir outputs/reranker/epoch_1 \
    --problems_file data/processed/problems_dev_full.jsonl \
    --predictions_file data/processed/predictions_biencoder.jsonl \
    --standards_path data/cache/achieve-the-core/standards.jsonl \
    --output_file data/processed/predictions_reranked.jsonl \
    --top_n 5 --device cpu
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    p = argparse.ArgumentParser(description="Reranker inference: re-rank bi-encoder top-k with cross-encoder")
    p.add_argument("--checkpoint_dir", type=str, required=True, help="Reranker checkpoint (saved with save_pretrained)")
    p.add_argument("--problems_file", type=str, required=True, help="JSONL: id, text, standard_ids")
    p.add_argument("--predictions_file", type=str, required=True, help="JSONL: id, standard_ids (bi-encoder top-k)")
    p.add_argument("--standards_path", type=str, required=True, help="ATC standards.jsonl (id -> description)")
    p.add_argument("--output_file", type=str, default=None)
    p.add_argument("--top_n", type=int, default=5, help="Number of standards to keep after re-ranking per problem")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    # Load standards: id -> text
    standard_text = {}
    with open(args.standards_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("level") != "Standard":
                continue
            standard_text[d["id"]] = d.get("description", "")
    print("Standards:", len(standard_text))

    # Load problems: id -> text
    problems = {}
    with open(args.problems_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            problems[d["id"]] = d["text"]
    print("Problems:", len(problems))

    # Load bi-encoder predictions: id -> list of candidate standard_ids
    preds = {}
    with open(args.predictions_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            preds[d["id"]] = d.get("standard_ids", [])
    print("Predictions (problems with candidates):", len(preds))

    # Build flat list of (problem_id, problem_text, standard_id, standard_text) for scoring
    pairs = []
    for pid, cand_ids in preds.items():
        text = problems.get(pid)
        if not text:
            continue
        for sid in cand_ids:
            if sid not in standard_text:
                continue
            pairs.append((pid, text, sid, standard_text[sid]))
    print("Pairs to score:", len(pairs))

    # Load reranker
    ckpt = args.checkpoint_dir
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=2)
    model.to(device)
    model.eval()

    # Score in batches; use logits for class 1 as relevance score
    scores_by_pair = []
    n_batches = (len(pairs) + args.batch_size - 1) // args.batch_size
    try:
        from tqdm import tqdm
        batch_iter = tqdm(range(0, len(pairs), args.batch_size), total=n_batches, desc="Scoring", unit="batch")
    except ImportError:
        batch_iter = range(0, len(pairs), args.batch_size)
    for i in batch_iter:
        batch = pairs[i : i + args.batch_size]
        texts_a = [p[1] for p in batch]
        texts_b = [p[3] for p in batch]
        enc = tokenizer(
            texts_a,
            texts_b,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            out = model(**enc)
        # logits (batch, 2); use index 1 as "relevant" score
        rel_scores = out.logits[:, 1].cpu().tolist()
        for j, (pid, _, sid, _) in enumerate(batch):
            scores_by_pair.append((pid, sid, rel_scores[j]))

    # Group by problem_id, sort by score descending, take top_n
    by_problem = defaultdict(list)
    for pid, sid, score in scores_by_pair:
        by_problem[pid].append((sid, score))
    results = {}
    for pid, cand_scores in by_problem.items():
        cand_scores.sort(key=lambda x: -x[1])
        top_ids = [sid for sid, _ in cand_scores[: args.top_n]]
        results[pid] = top_ids

    # Write output JSONL (same format as bi-encoder predictions for evaluate_alignment.py)
    out_path = args.output_file or args.predictions_file.replace(".jsonl", "_reranked.jsonl")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    # Preserve order of problem ids from problems_file so output is deterministic
    with open(out_path, "w") as fout:
        for pid in problems:
            if pid in results:
                fout.write(json.dumps({"id": pid, "standard_ids": results[pid]}) + "\n")
            else:
                fout.write(json.dumps({"id": pid, "standard_ids": []}) + "\n")
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
