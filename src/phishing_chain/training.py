"""GRU classifiers, the cue-selection environment, replay and policy evaluation."""
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .common import digest, read_json, select_device, synchronize
from .evidence import VOCAB_HASH
from .metrics import classification_metrics
from .models import DuelingQ, double_dqn_target, legal_mask, terminal_reward


class Corpus:
    def __init__(self, rows, cache):
        cache = Path(cache)
        m = read_json(cache / "manifest.json")
        if m["vocab_hash"] != VOCAB_HASH or m["limit"]:
            raise ValueError("Vocabulary mismatch or partial smoke-test cache")
        self.rows = rows
        lookup = {key: i for i, key in enumerate(m["ids"])}
        if len(lookup) != len(m["ids"]):
            raise ValueError("Duplicate cache identities")
        indices = np.array([lookup[r["id"]] for r in rows], dtype=np.int64)
        self.body = torch.from_numpy(np.load(cache / "body.npy", mmap_mode="r")[indices]).float()
        self.spans = torch.from_numpy(np.load(cache / "evidence.npy", mmap_mode="r")[indices])
        self.descriptions = torch.from_numpy(np.load(cache / "descriptions.npy")).float()
        self.available = torch.from_numpy(np.load(cache / "available.npy", mmap_mode="r")[indices].copy())
        self.labels = torch.tensor([r["label"] for r in self.rows], dtype=torch.float32)
        self.roles = np.array([r["role"] for r in self.rows])
        self.manifest = m
        self.width = self.body.shape[1]
        self.k = self.available.shape[1]

    def ids(self, roles):
        return np.flatnonzero(np.isin(self.roles, list(roles)))

    def batch(self, indices, device):
        spans = self.spans[indices].float()
        features = torch.cat([self.descriptions.expand(len(indices), -1, -1), spans], dim=-1)
        return (self.body[indices].to(device), features.to(device),
                self.available[indices].to(device), self.labels[indices].to(device))


def sequences(available, rng, policy="mixed", budget=6):
    result = np.full((len(available), available.shape[1]), -1, dtype=np.int64)
    for i, mask in enumerate(available.cpu().numpy()):
        ids = np.flatnonzero(mask)
        if policy == "empty":
            ids = ids[:0]
        elif policy == "all":
            pass  # canonical vocabulary order
        elif policy == "random":
            ids = rng.permutation(ids)[:budget]
        else:
            mode = rng.random()
            ids = rng.permutation(ids)
            if mode < .2:
                ids = ids[:0]
            elif mode < .8:
                ids = ids[:rng.integers(0, min(budget, len(ids)) + 1)]
        result[i, :len(ids)] = ids
    # Trim all-padding suffix for efficient empty and short chains.
    length = max(0, int((result >= 0).sum(1).max()))
    return torch.from_numpy(result[:, :length]).to(available.device)


@torch.inference_mode()
def predict_text(model, corpus, ids, device, batch_size=128):
    model.eval()
    result = []
    for start in range(0, len(ids), batch_size):
        body = corpus.body[ids[start:start + batch_size]].to(device)
        logits = model(body)
        result.extend(logits.sigmoid().cpu().tolist())
    return np.array(result)


def fit_classifier(corpus, model, train_ids, args, chain=False):
    allowed = {"detector"} if chain else {"detector", "rl"}
    if not len(train_ids) or not set(corpus.roles[train_ids]).issubset(allowed):
        raise ValueError("Classifier training requires its assigned training pool")
    device = select_device(args.device)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(args.seed)
    history = []
    start_time = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        ids = rng.permutation(train_ids)
        total_loss = 0.
        for start in range(0, len(ids), args.batch_size):
            batch_ids = ids[start:start + args.batch_size]
            b, e, a, y = corpus.batch(batch_ids, device)
            optimizer.zero_grad()
            logits = model(b, e, sequences(a, rng)) if chain else model(b)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(y)
        history.append({"epoch": epoch + 1, "loss": total_loss / len(ids)})
        print("classifier", "GRU" if chain else "text", "epoch", epoch + 1, "loss", history[-1]["loss"], flush=True)
    return model.eval(), {"history": history, "seconds": time.perf_counter() - start_time,
                          "n_train": len(train_ids), "train_ids_hash": digest("\n".join(corpus.rows[i]["id"] for i in train_ids))}


class ChainEnvironment:
    def __init__(self, corpus, classifier, ids, device, rng, budget=6, cost=.02):
        self.corpus, self.f, self.device, self.rng = corpus, classifier, device, rng
        self.budget, self.cost = budget, cost
        self.b, self.e, self.a, self.y = corpus.batch(ids, device)
        self.h = torch.zeros((len(ids), classifier.hidden), device=device)
        self.selected = torch.zeros_like(self.a)
        self.length = torch.zeros(len(ids), dtype=torch.long, device=device)
        with torch.inference_mode():
            self.p = self.f.head(torch.cat([self.b, self.h], 1)).squeeze(-1).sigmoid()

    def state(self):
        return torch.cat([self.b, self.h, self.a.float(), self.selected.float(),
                          self.p[:, None], self.length[:, None] / self.budget], 1)

    def legal(self):
        return legal_mask(self.a, self.selected, self.length, self.budget)

    @torch.inference_mode()
    def step(self, actions):
        if not self.legal().gather(1, actions[:, None]).all():
            raise ValueError("Illegal, repeated or unsupported action")
        chosen = actions < self.corpus.k
        indices = torch.where(chosen)[0]
        if len(indices):
            self.h[indices] = self.f.cell(self.e[indices, actions[indices]], self.h[indices])
            self.selected[indices, actions[indices]] = True
            self.length[indices] += 1
            self.p[indices] = self.f.head(torch.cat([self.b[indices], self.h[indices]], 1)).squeeze(-1).sigmoid()
        done = ~chosen | (self.length >= self.budget) | ~(self.a & ~self.selected).any(1)
        reward = terminal_reward(self.p, self.y, done, chosen, self.cost)
        return self.state(), self.legal(), reward, done


class Replay:
    def __init__(self, capacity, width, k):
        self.s = np.empty((capacity, width), np.float32)
        self.next = np.empty_like(self.s)
        self.legal = np.empty((capacity, k + 1), bool)
        self.action = np.empty(capacity, np.int64)
        self.reward = np.empty(capacity, np.float32)
        self.done = np.empty(capacity, bool)
        self.capacity, self.size, self.position = capacity, 0, 0

    def add(self, s, action, reward, nxt, legal, done):
        arrays = [x.detach().cpu().numpy() for x in (s, action, reward, nxt, legal, done)]
        for i in range(len(action)):
            j = self.position
            for target, data in zip((self.s, self.action, self.reward, self.next, self.legal, self.done), arrays):
                target[j] = data[i]
            self.position = (j + 1) % self.capacity
            self.size = min(self.capacity, self.size + 1)

    def sample(self, n, rng, device):
        ix = rng.integers(self.size, size=n)
        return [torch.as_tensor(x[ix], device=device) for x in
                (self.s, self.action, self.reward, self.next, self.legal, self.done)]


def policy_settings(args):
    """Default D3QN training protocol and optional ablation settings."""
    settings = {
        "learning_rate": float(getattr(args, "q_lr", 1e-3)),
        "cost": float(getattr(args, "selection_cost", .02)),
        "budget": int(getattr(args, "selection_budget", 6)),
        "target_sync_updates": int(getattr(args, "target_sync_updates", 1000)),
        "exploration_transitions": int(getattr(args, "exploration_transitions", 60000)),
        "progress_interval": int(getattr(args, "progress_interval", 0)),
        "dueling": not getattr(args, "no_dueling", False),
        "double_q": not getattr(args, "no_double", False),
    }
    if not np.isfinite(settings["learning_rate"]) or settings["learning_rate"] <= 0:
        raise ValueError("Q learning rate must be finite and positive")
    if not np.isfinite(settings["cost"]) or settings["cost"] < 0:
        raise ValueError("Selection cost must be finite and nonnegative")
    if min(settings[k] for k in ("budget", "target_sync_updates", "exploration_transitions")) < 1:
        raise ValueError("Budget and schedule intervals must be positive")
    if settings["progress_interval"] < 0 or args.transitions < 1:
        raise ValueError("Invalid transition or logging budget")
    return settings


def exploration_rate(completed, decay_transitions=60000):
    if completed >= decay_transitions:
        return .05
    return 1. - .95 * completed / decay_transitions


def train_q(corpus, classifier, args):
    device = select_device(args.device)
    rng = np.random.default_rng(args.seed + 100)
    pool = corpus.ids({"rl"})
    if not len(pool):
        raise ValueError("Policy training requires RL training rows")
    settings = policy_settings(args)
    classifier.eval()
    state_width = corpus.width + classifier.hidden + corpus.k * 2 + 2
    q = DuelingQ(state_width, corpus.k + 1, dueling=settings["dueling"]).to(device)
    target = copy.deepcopy(q).eval()
    optimizer = torch.optim.Adam(q.parameters(), lr=settings["learning_rate"])
    replay = Replay(50000, state_width, corpus.k)
    count, updates, episodes, rewards_sum = 0, 0, 0, 0.
    start = time.perf_counter()
    losses = []
    completed_return_sum = 0.
    progress = []
    last_episodes, last_return_sum = 0, 0.
    next_progress = settings["progress_interval"]

    def record_progress(requested):
        nonlocal last_episodes, last_return_sum
        completed = episodes - last_episodes
        point = {"requested_transitions": requested, "transitions": count,
                 "updates": updates, "episodes": episodes,
                 "completed_episodes_in_window": completed,
                 "training_window_mean_return":
                     (completed_return_sum - last_return_sum) / completed if completed else None,
                 "training_cumulative_mean_return":
                     completed_return_sum / episodes if episodes else None}
        progress.append(point)
        last_episodes, last_return_sum = episodes, completed_return_sum

    if next_progress:
        record_progress(0)
    # Single batch of independent complete episodes; no transition crosses a reset.
    while count < args.transitions:
        size = min(32, args.transitions - count)
        ids = rng.choice(pool, size=size, replace=True)
        env = ChainEnvironment(corpus, classifier, ids, device, rng,
                               budget=settings["budget"], cost=settings["cost"])
        active = torch.ones(size, dtype=torch.bool, device=device)
        episode_returns = torch.zeros(size, device=device)
        for _ in range(settings["budget"] + 1):
            if not active.any() or count >= args.transitions:
                break
            with torch.no_grad():
                state, legal = env.state(), env.legal()
                values = q(state).masked_fill(~legal, -torch.inf)
                actions = values.argmax(1)
                active_indices = torch.where(active)[0][:args.transitions - count]
                masks = legal.cpu().numpy()
                for offset, i in enumerate(active_indices.cpu().tolist()):
                    epsilon = exploration_rate(count + offset, settings["exploration_transitions"])
                    if rng.random() < epsilon:
                        actions[i] = int(rng.choice(np.flatnonzero(masks[i])))
                actions[~active] = corpus.k
                nxt, next_legal, reward, done = env.step(actions)
                replay.add(state[active_indices], actions[active_indices], reward[active_indices],
                           nxt[active_indices], next_legal[active_indices], done[active_indices])
                added = len(active_indices)
                count += added
                episodes += int(done[active_indices].sum().cpu())
                episode_returns[active_indices] += reward[active_indices]
                completed = active_indices[done[active_indices]]
                completed_return_sum += float(episode_returns[completed].sum().cpu())
                rewards_sum += float(reward[active_indices].sum().cpu())
                active = active & ~done
            desired_updates = max(0, (count - 1000) // 4)
            while updates < desired_updates:
                s, a, r, ns, mask, done_batch = replay.sample(64, rng, device)
                with torch.no_grad():
                    target_values = target(ns)
                    if settings["double_q"]:
                        y = double_dqn_target(q(ns), target_values, mask, r, done_batch)
                    else:
                        future = target_values.masked_fill(~mask, -torch.inf).max(1).values
                        y = r + torch.where(done_batch, torch.zeros_like(future), future)
                predicted = q(s).gather(1, a[:, None]).squeeze(1)
                loss = nn.functional.smooth_l1_loss(predicted, y)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 5.)
                optimizer.step()
                updates += 1
                if updates % settings["target_sync_updates"] == 0:
                    target.load_state_dict(q.state_dict())
                if updates % 1000 == 0:
                    losses.append({"updates": updates, "transitions": count, "loss": float(loss.detach().cpu())})
                    print("DQN", count, "transitions", updates, "updates", flush=True)
            if next_progress and count >= next_progress:
                record_progress(next_progress)
                next_progress = (count // settings["progress_interval"] + 1) * settings["progress_interval"]
    if settings["progress_interval"] and progress[-1]["transitions"] != count:
        record_progress(count)
    return q.eval(), {"transitions": count, "updates": updates, "episodes": episodes,
                      "mean_completed_episode_return": completed_return_sum / max(episodes, 1),
                      "sum_transition_rewards": rewards_sum,
                      "seconds": time.perf_counter() - start, "loss_samples": losses,
                      "checkpoint_selection": "final transition budget",
                      "budget": settings["budget"], "cost": settings["cost"],
                      "gamma": 1., "replay_capacity": 50000, "replay_batch_size": 64,
                      "n_rl_train": len(pool),
                      "exploration_transitions": settings["exploration_transitions"],
                      "settings": settings, "progress": progress,
                      "logging_scope": "Returns from completed policy-training episodes"}


@torch.inference_mode()
def evaluate_policies(corpus, f, q, ids, device, seed=42, policies=None, budget=6, cost=.02, quiet=False):
    results, predictions = {}, {}
    y = corpus.labels[ids].numpy()
    policies = policies if policies is not None else ("empty", "all", "random", "entropy_greedy", "rl")
    if not set(policies) <= {"empty", "all", "random", "entropy_greedy", "rl"}:
        raise ValueError("Unknown selection policy")
    has_evidence = corpus.available[ids].any(1).cpu().numpy()
    for policy in policies:
        rng = np.random.default_rng(seed)
        p_all, lengths, calls = [], [], 0
        synchronize(device)
        begin = time.perf_counter()
        for start in range(0, len(ids), 128):
            batch_ids = ids[start:start + 128]
            b, e, a, _ = corpus.batch(batch_ids, device)
            if policy in {"empty", "all", "random"}:
                seq = sequences(a, rng, policy, budget=budget)
                p = f(b, e, seq).sigmoid()
                length = (seq >= 0).sum(1)
                calls += len(b)
            else:
                env = ChainEnvironment(corpus, f, batch_ids, device, rng, budget=budget, cost=cost)
                calls += len(b)  # Initial F evaluation, including immediate STOP.
                active = torch.ones(len(b), dtype=torch.bool, device=device)
                for _ in range(budget):
                    legal = env.legal()
                    if policy == "rl":
                        actions = q(env.state()).masked_fill(~legal, -torch.inf).argmax(1)
                    else:
                        # Probe each remaining candidate and count every F evaluation.
                        p0 = env.p.clamp(1e-7, 1 - 1e-7)
                        entropy = -(p0 * p0.log() + (1 - p0) * (1 - p0).log())
                        scores = torch.full((len(b), corpus.k + 1), -torch.inf, device=device)
                        scores[:, -1] = 0.
                        for k in range(corpus.k):
                            probe = torch.where(active & legal[:, k])[0]
                            if not len(probe):
                                continue
                            h = f.cell(env.e[probe, k], env.h[probe])
                            prob = f.head(torch.cat([env.b[probe], h], 1)).squeeze(-1).sigmoid().clamp(1e-7, 1-1e-7)
                            candidate_entropy = -(prob * prob.log() + (1-prob) * (1-prob).log())
                            scores[probe, k] = entropy[probe] - candidate_entropy
                            calls += len(probe)
                        actions = scores.argmax(1)
                        # A tie at zero gain chooses STOP, rather than an arbitrary cue.
                        actions[scores[:, :-1].max(1).values <= 0] = corpus.k
                    actions[~active] = corpus.k
                    chosen = active & (actions < corpus.k)
                    # step recomputes chosen F even in greedy; count this actual extra call.
                    calls += int(chosen.sum().cpu())
                    _, _, _, done = env.step(actions)
                    active = active & ~done
                    if not active.any():
                        break
                p, length = env.p, env.length
            p_all.extend(p.cpu().tolist())
            lengths.extend(length.cpu().tolist())
        synchronize(device)
        elapsed = time.perf_counter() - begin
        results[policy] = {**classification_metrics(y, p_all), "mean_selected_types": float(np.mean(lengths)),
                           "immediate_stop_rate": float(np.mean(np.asarray(lengths) == 0)),
                           "immediate_stop_rate_nonempty":
                               float(np.mean(np.asarray(lengths)[has_evidence] == 0)) if has_evidence.any() else None,
                           "nonempty_candidate_emails": int(has_evidence.sum()),
                           "mean_terminal_return": float(np.mean(2 * ((np.asarray(p_all) >= .5) == y) - 1 - cost * np.asarray(lengths))),
                           "classifier_email_evaluations": calls, "cached_eval_seconds": elapsed,
                           "cached_ms_per_email": elapsed / len(ids) * 1000,
                           "timing_scope": "batch<=128 cached features; excludes extraction/encoding; not online latency"}
        predictions[policy] = p_all
        if not quiet:
            print("policy", policy, "macro_f1", round(results[policy]["macro_f1"], 5), flush=True)
    return results, predictions

