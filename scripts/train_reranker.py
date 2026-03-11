"""
train cross-encoder re-ranker (component 2).
uses bi-encoder top-k predictions to build (problem, standard) pairs with binary labels.
"""
import argparse
import json
import os
import sys
from typing import List, Dict, Any

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class PairDataset(Dataset):
    """
    simple dataset of (problem_text, standard_text, label) for cross-encoder training
    """

    def __init__(self, pairs: List[Dict[str, Any]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.pairs[idx]


def build_pairs(
    problems_file: str,
    predictions_file: str,
    standards_path: str,
) -> List[Dict[str, Any]]:
    """
    build training pairs from:
      - problems_file: gold problem text + standard_ids
      - predictions_file: bi-encoder top-k standard_ids per problem
      - standards_path: atc standards.jsonl (for standard descriptions)
    """
    # load problems: id -> {text, standard_ids}
    problems: Dict[str, Dict[str, Any]] = {}
    with open(problems_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            problems[d["id"]] = {
                "text": d["text"],
                "standard_ids": set(d.get("standard_ids", [])),
            }

    # load predictions: id -> candidate standard_ids (top-k from bi-encoder)
    preds: Dict[str, List[str]] = {}
    with open(predictions_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            preds[d["id"]] = d.get("standard_ids", [])

    # load standard descriptions
    standard_text: Dict[str, str] = {}
    with open(standards_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("level") != "Standard":
                continue
            sid = d["id"]
            desc = d.get("description", "")
            standard_text[sid] = desc

    # build pairs
    pairs: List[Dict[str, Any]] = []
    n_pos = n_neg = 0
    for pid, info in problems.items():
        gold = info["standard_ids"]
        cand = preds.get(pid, [])
        if not cand:
            continue
        text = info["text"]
        for sid in cand:
            if sid not in standard_text:
                continue
            label = 1 if sid in gold else 0
            if label == 1:
                n_pos += 1
            else:
                n_neg += 1
            pairs.append(
                {
                    "problem_text": text,
                    "standard_id": sid,
                    "standard_text": standard_text[sid],
                    "label": label,
                }
            )

    print(f"built {len(pairs)} pairs ({n_pos} positive, {n_neg} negative)")
    return pairs


def collate_fn(batch: List[Dict[str, Any]], tokenizer, max_length: int = 256):
    problems = [b["problem_text"] for b in batch]
    standards = [b["standard_text"] for b in batch]
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    enc = tokenizer(
        problems,
        standards,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    enc["labels"] = labels
    return enc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--problems_file", type=str, required=True, help="train problems with gold standard_ids")
    p.add_argument("--predictions_file", type=str, required=True, help="bi-encoder predictions on the same problems")
    p.add_argument("--standards_path", type=str, required=True, help="ATC standards.jsonl (for descriptions)")
    p.add_argument("--output_dir", type=str, default=os.path.join(ROOT, "outputs", "reranker"))
    p.add_argument("--model_name", type=str, default="roberta-base")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_epochs", type=int, default=3)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint_every", type=int, default=100, help="save checkpoint every N steps (0 = disable)")
    p.add_argument("--max_steps", type=int, default=0, help="max training steps (0 = full epochs)")
    p.add_argument("--fp16", action="store_true", help="Use mixed precision (faster on GPU).")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    print("building training pairs...")
    pairs = build_pairs(args.problems_file, args.predictions_file, args.standards_path)
    dataset = PairDataset(pairs)

    print("loading cross-encoder model:", args.model_name)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda b: collate_fn(b, tokenizer, max_length=args.max_length),
    )
    model.to(device)

    total_steps = args.max_epochs * len(dataloader)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    use_amp = args.fp16 and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    os.makedirs(args.output_dir, exist_ok=True)
    model.train()
    step = 0
    done = False
    for epoch in range(args.max_epochs):
        if done:
            break
        print(f"epoch {epoch + 1}/{args.max_epochs}")
        for batch in dataloader:
            step += 1
            batch = {k: v.to(device) for k, v in batch.items()}
            if use_amp:
                with torch.cuda.amp.autocast():
                    out = model(**batch)
                    loss = out.loss
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = model(**batch)
                loss = out.loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            scheduler.step()
            # print every step so you can see progress continuously
            print(f"step {step}/{total_steps} loss {loss.item():.4f}", flush=True)
            # save checkpoint every N steps
            if args.checkpoint_every > 0 and step % args.checkpoint_every == 0:
                step_dir = os.path.join(args.output_dir, f"checkpoint_step_{step}")
                os.makedirs(step_dir, exist_ok=True)
                tokenizer.save_pretrained(step_dir)
                model.save_pretrained(step_dir)
                print(f"saved checkpoint to {step_dir}", flush=True)
            if args.max_steps > 0 and step >= args.max_steps:
                print(f"reached max_steps={args.max_steps}, stopping.", flush=True)
                done = True
                break
        print("")

        # save checkpoint at end of each epoch (so progress isn't lost)
        epoch_dir = os.path.join(args.output_dir, f"epoch_{epoch + 1}")
        os.makedirs(epoch_dir, exist_ok=True)
        tokenizer.save_pretrained(epoch_dir)
        model.save_pretrained(epoch_dir)
        print(f"saved epoch {epoch + 1} checkpoint to {epoch_dir}")

    # final save (latest model) in main output_dir
    print("saving final cross-encoder to", args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    model.save_pretrained(args.output_dir)
    print("done.")


if __name__ == "__main__":
    main()
