"""Train-only behavior grouping and conservative offline surface perturbations.

This module never follows links or executes email content. Whitespace-equivalent
variants are stress cases, not independently verified semantic behavior edits.
"""
from collections import deque
import re

import numpy as np
from sklearn.cluster import KMeans

from .common import digest
from .evidence import PATTERNS, VOCAB, extract

TRAIN_ROLES = frozenset({"detector", "rl"})
ARMS = ("clean_repeat", "random_mutation", "grouped_mutation", "hard_mutation", "grouped_hard_mutation")
TRAIN_OPERATORS = ("cue_double_space", "cue_nbsp")
STRESS_OPERATOR = "cue_tab"


def canonical_surface(text):
    """Preserve every non-whitespace character, its case, and its order."""
    return re.sub(r"\s+", " ", text).strip()


# RFC-style field names with a colon and field whitespace, including extension
# fields. Standard mail fields may also start their value immediately after ":".
HEADER = re.compile(
    r"^(?:[!-9;-~]+:(?=[ \t\r\n]|$)|(?:from|to|cc|bcc|subject|date|sent|sender|"
    r"reply-to|return-path|message-id|received|mime-version|content-type|"
    r"content-transfer-encoding|delivered-to|references|in-reply-to|"
    r"authentication-results|dkim-signature|list-[\w-]+|x-[\w-]+)\s*:)", re.I
)


def excluded_ranges(body):
    url_pattern = next(p for (name, _, _), p in zip(VOCAB, PATTERNS) if name == "web_address")
    blocked = [m.span() for m in url_pattern.finditer(body)]
    blocked.extend(m.span() for m in re.finditer(r"</?[a-zA-Z][^<>\n]*>", body))
    offset, fence, header_lines = 0, None, False
    for line in body.splitlines(keepends=True):
        trimmed = line.lstrip()
        marker = re.match(r"(`{3,}|~{3,})", trimmed)
        header_lines = bool(HEADER.match(trimmed) or
                            (header_lines and line.startswith((" ", "\t")) and trimmed.strip()))
        if fence or marker or trimmed.startswith(">") or header_lines:
            blocked.append((offset, offset + len(line)))
        if marker:
            mark = marker.group()
            if fence is None:
                fence = mark
            elif mark.startswith(fence) and not trimmed[len(mark):].strip():
                fence = None
        offset += len(line)
    return blocked


def mutate_surface(row, operator, seed=42, *, held_out_stress=False):
    if row["role"] not in TRAIN_ROLES | {"test"}:
        raise ValueError("Unknown parent role")
    if row["role"] == "test" and not (held_out_stress and operator == STRESS_OPERATOR):
        raise ValueError("The sealed test split is not available to this experiment")
    allowed = TRAIN_OPERATORS if row["role"] in TRAIN_ROLES else (STRESS_OPERATOR,)
    if operator not in allowed:
        raise ValueError("Unexpected operator for this parent role")
    body = row["body"]
    blocked = excluded_ranges(body)
    eligible = []
    for evidence in extract(body):
        if evidence["type"] == "web_address":
            continue
        for span in evidence["spans"]:
            for gap in re.finditer(r"(?<=\w) (?=\w)", span["text"]):
                pos = span["start"] + gap.start()
                if not any(a <= pos < b for a, b in blocked):
                    eligible.append((pos, evidence["type_id"]))
    if not eligible:
        return None
    rng = np.random.default_rng(int(digest(f"{seed}:{row['id']}:{operator}")[:16], 16))
    gap, type_id = eligible[int(rng.integers(len(eligible)))]
    replacement = {"cue_double_space": "  ", "cue_nbsp": "\u00a0", "cue_tab": "\t"}[operator]
    variant = body[:gap] + replacement + body[gap + 1:]
    if canonical_surface(body) != canonical_surface(variant) or body == variant:
        raise AssertionError("Mutation changed non-whitespace content or made no edit")
    return {**row, "id": digest(f"surface-v1:{row['id']}:{operator}:{gap}"),
            "parent_id": row["id"], "body": variant, "body_hash": digest(variant),
            "operator": operator, "target_type": type_id,
            "mutation": {"start": gap, "original": " ", "replacement": replacement,
                         "canonical_match": True, "human_reviewed": False}}


def fit_behavior_groups(corpus, n_groups=6, seed=1729):
    """Cluster type prototypes using original detector-training spans."""
    ids = corpus.ids({"detector"})
    if not len(ids) or any(corpus.rows[i]["role"] != "detector" or "parent_id" in corpus.rows[i] for i in ids):
        raise ValueError("Grouping requires original detector-training rows")
    available = corpus.available[ids].numpy()
    descriptions = corpus.descriptions.numpy()
    prototypes, counts = [], []
    for type_id in range(corpus.k):
        selected = corpus.spans[ids[available[:, type_id]], type_id, :corpus.width].float().numpy()
        count = len(selected)
        span_mean = selected.mean(0) if count else descriptions[type_id]
        prototype = .5 * descriptions[type_id] + .5 * span_mean
        prototypes.append(prototype / max(float(np.linalg.norm(prototype)), 1e-8))
        counts.append(count)
    prototypes = np.asarray(prototypes, dtype=np.float32)
    model = KMeans(n_clusters=n_groups, n_init=20, random_state=seed).fit(prototypes)
    return {"method": "KMeans on normalized description/span type prototypes",
            "n_groups": n_groups, "seed": seed, "type_to_group": model.labels_.tolist(),
            "centers": model.cluster_centers_.tolist(), "training_type_counts": counts,
            "fit_roles": ["detector"], "test_used": False,
            "fit_ids_hash": digest("\n".join(corpus.rows[i]["id"] for i in ids)),
            "groups": {str(g): [VOCAB[t][0] for t in range(corpus.k) if model.labels_[t] == g]
                       for g in range(n_groups)}}


def select_variants(rows, budget, type_to_group, seed, grouped=False, scores=None):
    """Equal per-label budgets; at most one variant per duplicate group.

    Grouped selection cycles through behavior clusters within each class.
    Feedback ranks candidates only within training pools. All arms share the exact same candidate pool.
    """
    if any(r["role"] not in TRAIN_ROLES for r in rows):
        raise ValueError("Augmentation selection may only inspect training variants")
    if len({r["role"] for r in rows}) > 1:
        raise ValueError("Select variants separately within each training pool")
    if scores is not None and len(scores) != len(rows):
        raise ValueError("Scores must align with candidate rows")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows)).tolist()
    if scores is not None:
        order.sort(key=lambda i: -float(scores[i]))
    chosen, seen = [], set()
    for label in (0, 1):
        quota = budget // 2 + int(label == 1 and budget % 2)
        buckets = {}
        for i in order:
            r = rows[i]
            if r["label"] == label:
                key = int(type_to_group[r["target_type"]]) if grouped else 0
                buckets.setdefault(key, deque()).append(i)
        keys = list(buckets)
        rng.shuffle(keys)
        count = 0
        while count < quota and any(buckets.values()):
            for key in keys:
                pool = buckets[key]
                while pool and rows[pool[0]]["group_id"] in seen:
                    pool.popleft()
                if pool and count < quota:
                    i = pool.popleft()
                    chosen.append(i)
                    seen.add(rows[i]["group_id"])
                    count += 1
        if count != quota:
            raise ValueError(f"Insufficient distinct training groups for class {label}")
    return np.asarray(chosen, dtype=np.int64)
