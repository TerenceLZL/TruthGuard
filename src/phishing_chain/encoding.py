import time
from pathlib import Path

import numpy as np

from .common import digest, runtime_info, select_device, synchronize, write_json, write_jsonl
from .data import load_folds
from .evidence import VOCAB, VOCAB_HASH, extract


def encode_corpus(args):
    rows = [r for fold in load_folds(args.data, args.dataset) for r in fold]
    return encode_rows(args, rows[:args.limit] if args.limit else rows, args.output)


def encode_rows(args, rows, output, extractor=extract):
    import torch
    from transformers import AutoModel, AutoTokenizer
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh cache path; never reuse a partially written cache.")
    output.mkdir(parents=True)
    begin = time.perf_counter()
    device = select_device(args.encoder_device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(args.model, local_files_only=True, trust_remote_code=False,
                                     use_safetensors=True).eval().to(device)
    if model.config.hidden_size != 384:
        raise ValueError("Expected a 384-dimensional all-MiniLM-L6-v2 encoder")
    model.requires_grad_(False)
    texts, index = [], {}

    def add(text):
        if text not in index:
            index[text] = len(texts)
            texts.append(text)
        return index[text]

    description_ids = [add(description) for _, description, _ in VOCAB]
    body_ids, evidence_ids, evidence_rows = [], [], []
    extraction_begin = time.perf_counter()
    for r in rows:
        body = r["body"]
        tokens = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True,
                           truncation=False, verbose=False)["offset_mapping"]
        chunk_ids = []
        for start in range(0, len(tokens), 208):
            end = min(start + 240, len(tokens))
            chunk_ids.append(add(body[tokens[start][0]:tokens[end - 1][1]]))
            if end == len(tokens):
                break
        body_ids.append(chunk_ids or [add("")])
        evidence = extractor(body)
        evidence_rows.append({"id": r["id"], "evidence": evidence})
        evidence_ids.append({e["type_id"]: [add(s["text"]) for s in e["spans"]] for e in evidence})
    extraction_seconds = time.perf_counter() - extraction_begin
    print(f"Encoding {len(texts)} unique text fragments for {len(rows)} emails", flush=True)
    encoded = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    synchronize(device)
    encoding_begin = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(texts), args.encode_batch_size):
            batch = tokenizer(texts[start:start + args.encode_batch_size], padding=True,
                              truncation=True, max_length=256, return_tensors="pt").to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            pooled = torch.nn.functional.normalize(pooled, dim=1)
            encoded[start:start + len(pooled)] = pooled.cpu().numpy()
            if start % (args.encode_batch_size * 50) == 0:
                print(f"encoded {start}/{len(texts)}", flush=True)
    synchronize(device)
    encoding_seconds = time.perf_counter() - encoding_begin
    width = encoded.shape[1]
    body_features = np.asarray([encoded[ids].mean(0) for ids in body_ids], dtype=np.float32).reshape(len(rows), width)
    body_features /= np.linalg.norm(body_features, axis=1, keepdims=True).clip(1e-8)
    # Cache span vectors once; descriptions are broadcast in the model loader.
    evidence_features = np.zeros((len(rows), len(VOCAB), width + 2), dtype=np.float16)
    available = np.zeros((len(rows), len(VOCAB)), dtype=bool)
    for i, (lookup, record) in enumerate(zip(evidence_ids, evidence_rows)):
        for e in record["evidence"]:
            k = e["type_id"]
            evidence_features[i, k, :width] = encoded[lookup[k]].mean(0)
            evidence_features[i, k, width:] = [e["support"], np.log1p(e["count"])]
            available[i, k] = True
    np.save(output / "body.npy", body_features)
    np.save(output / "evidence.npy", evidence_features)
    np.save(output / "available.npy", available)
    np.save(output / "descriptions.npy", encoded[description_ids])
    write_jsonl(output / "evidence.jsonl", evidence_rows)
    model_files = {p.name: __import__("hashlib").sha256(p.read_bytes()).hexdigest()
                   for p in Path(args.model).glob("*") if p.is_file()}
    manifest = {"ids": [r["id"] for r in rows], "ids_hash": digest("\n".join(r["id"] for r in rows)),
                "content_hash": digest("\n".join(r["id"] + ":" + r["body_hash"] for r in rows)),
                "vocab_hash": VOCAB_HASH, "extractor": extractor.__name__,
                "model_files": model_files, "device": str(device), "n_fragments": len(texts),
                "n_emails": len(rows), "embedding_size": width, "limit": getattr(args, "limit", 0),
                "extraction_and_chunking_seconds": extraction_seconds,
                "encoding_seconds": encoding_seconds, "total_seconds": time.perf_counter() - begin,
                "empty_evidence_emails": int((~available.any(1)).sum()),
                "runtime": runtime_info(),
                "latency_warning": "Offline deduplicated cache build, not online end-to-end latency."}
    write_json(output / "manifest.json", manifest)
    return {k: v for k, v in manifest.items() if k != "ids"}
