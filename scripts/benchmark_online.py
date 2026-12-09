"""Batch=1 held-out benchmark: parse -> cues -> encoding -> RL -> serialization.

No cross-email feature cache. Model loading, disk and network delivery are excluded.
The frozen behavior descriptions are precomputed constants, as in training.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from phishing_chain.common import prediction_output, read_json, read_jsonl, runtime_info, select_device, synchronize, write_json
from phishing_chain.data import DEFAULT_ROOT, load_folds, partition, split_report
from phishing_chain.evidence import VOCAB, VOCAB_HASH, extract
from phishing_chain.models import ChainClassifier, DuelingQ, legal_mask

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--dataset", default="Enron-Phishing_Pot")
p.add_argument("--data", default=str(DEFAULT_ROOT))
p.add_argument("--model", default="models/all-MiniLM-L6-v2")
p.add_argument("--encoder-device", default="cpu")
p.add_argument("--policy-device", default="cpu")
p.add_argument("--n", type=int, default=100)
p.add_argument("--output", required=True)
args = p.parse_args()
torch.set_num_threads(2)
run = Path(args.run)
config = read_json(run / "test.json")
if config["vocab_hash"] != VOCAB_HASH or config["dataset"] != args.dataset:
    raise ValueError("Checkpoint dataset or cue vocabulary mismatch")
train_rows, rows = partition(load_folds(args.data, args.dataset), config["held_out_fold"], config["config"]["seed"])
if split_report(train_rows, rows)["split_hash"] != config["split_hash"]:
    raise ValueError("Input fold files differ from model training")
budget = config["config"]["selection_budget"]
for name, expected in config["encoder_model_files"].items():
    import hashlib
    if hashlib.sha256((Path(args.model) / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Encoder file differs from training: {name}")
enc_device, policy_device = select_device(args.encoder_device), select_device(args.policy_device)
tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
encoder = AutoModel.from_pretrained(args.model, local_files_only=True, trust_remote_code=False, use_safetensors=True).eval().to(enc_device)
width, k = encoder.config.hidden_size, len(VOCAB)
f = ChainClassifier(width).eval().to(policy_device)
q = DuelingQ(width + 128 + k * 2 + 2, k + 1, dueling=not config["config"]["no_dueling"]).eval().to(policy_device)
f.load_state_dict(torch.load(run / "classifier.pt", map_location=policy_device, weights_only=True))
q.load_state_dict(torch.load(run / "q.pt", map_location=policy_device, weights_only=True))


@torch.inference_mode()
def encode(texts):
    output = []
    for start in range(0, len(texts), 128):
        batch = tokenizer(texts[start:start+128], padding=True, truncation=True, max_length=256, return_tensors="pt").to(enc_device)
        h = encoder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        vector = torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1).clamp_min(1), dim=1)
        output.append(vector.to(policy_device))
    return torch.cat(output)


descriptions = encode([d for _, d, _ in VOCAB])


@torch.inference_mode()
def predict(raw_json):
    synchronize(enc_device)
    synchronize(policy_device)
    t0 = time.perf_counter()
    item = json.loads(raw_json)
    body = item["body"]
    evidence = extract(body)
    offsets = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True, truncation=False,
                        verbose=False)["offset_mapping"]
    chunks = []
    for start in range(0, len(offsets), 208):
        end = min(start + 240, len(offsets))
        chunks.append(body[offsets[start][0]:offsets[end-1][1]])
        if end == len(offsets):
            break
    chunks = chunks or [""]
    texts = chunks + [span["text"] for e in evidence for span in e["spans"]]
    t1 = time.perf_counter()
    vectors = encode(texts)
    b = torch.nn.functional.normalize(vectors[:len(chunks)].mean(0)[None], dim=1)
    features = torch.zeros((1, k, width * 2 + 2), device=policy_device)
    features[0, :, :width] = descriptions
    available = torch.zeros((1, k), dtype=torch.bool, device=policy_device)
    offset = len(chunks)
    for e in evidence:
        index, count = e["type_id"], len(e["spans"])
        # Match the offline fp16 span/scalar cache representation.
        features[0, index, width:2*width] = vectors[offset:offset+count].mean(0).half().float()
        features[0, index, -2:] = torch.tensor([1., np.log1p(e["count"])], device=policy_device).half().float()
        available[0, index] = True
        offset += count
    synchronize(enc_device)
    synchronize(policy_device)
    t2 = time.perf_counter()
    h = torch.zeros((1, 128), device=policy_device)
    selected, length = torch.zeros_like(available), torch.zeros(1, dtype=torch.long, device=policy_device)
    probability = f.head(torch.cat([b, h], 1)).squeeze(-1).sigmoid()
    chain = []
    for _ in range(budget):
        state = torch.cat([b, h, available.float(), selected.float(), probability[:, None], length[:, None] / budget], 1)
        action = int(q(state).masked_fill(~legal_mask(available, selected, length, budget), -torch.inf).argmax(1).item())
        if action == k:
            break
        h = f.cell(features[:, action], h)
        selected[:, action] = True
        length += 1
        probability = f.head(torch.cat([b, h], 1)).squeeze(-1).sigmoid()
        chain.append(action)
        if not (available & ~selected).any():
            break
    output = json.dumps({"id": item["id"], **prediction_output(chain, float(probability.cpu()))})
    synchronize(policy_device)
    t3 = time.perf_counter()
    return [1000 * x for x in (t1-t0, t2-t1, t3-t2, t3-t0)], len(chain), output


rng = np.random.default_rng(42)
rows = [rows[i] for i in rng.permutation(len(rows))[:args.n]]
inputs = [json.dumps({"id": r["id"], "body": r["body"]}) for r in rows]
for raw in inputs[:min(10, len(inputs))]:
    predict(raw)
measurements, lengths, output_rows = [], [], []
for raw in inputs:
    times, length, serialized = predict(raw)
    measurements.append(times)
    lengths.append(length)
    output_rows.append(json.loads(serialized))
array = np.array(measurements)
reference = {r["id"]: r["probabilities"]["rl"] for r in read_jsonl(run / "test_predictions.jsonl")}
max_delta = max(abs(r["phishing_probability"] - reference[r["id"]]) for r in output_rows)
result = {"scope": "Sequential batch=1 held-out emails; no cross-email feature cache; excludes model load, disk and network ingress",
          "stage": "RULE_CUE_PROTOTYPE", "run": str(run), "n": len(inputs), "warmup": min(10, len(inputs)),
          "encoder_device": str(enc_device), "policy_device": str(policy_device), "runtime": runtime_info(),
          "mean_chain_length": float(np.mean(lengths)), "test_used": True,
          "online_vs_cached_probability_max_abs_delta": max_delta,
          "sequential_emails_per_second": 1000 / float(array[:, -1].mean()),
          "latency_ms": {name: {"mean": float(array[:, i].mean()), "p50": float(np.quantile(array[:, i], .5)),
                                "p95": float(np.quantile(array[:, i], .95))}
                         for i, name in enumerate(["parse_extract_chunk", "encode_transfer_assemble", "decision_serialize", "total"])}}
write_json(args.output, result)
from phishing_chain.common import write_jsonl
write_jsonl(Path(args.output).with_suffix(".predictions.jsonl"), output_rows)
print(json.dumps(result, ensure_ascii=False, indent=2))
