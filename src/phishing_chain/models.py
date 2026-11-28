import torch
from torch import nn


class TextClassifier(nn.Module):
    def __init__(self, width=384):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Dropout(.1), nn.Linear(256, 1))

    def forward(self, body):
        return self.net(body).squeeze(-1)


class ChainClassifier(nn.Module):
    def __init__(self, width=384, hidden=128):
        super().__init__()
        self.hidden = hidden
        self.cell = nn.GRUCell(width * 2 + 2, hidden)
        self.head = nn.Sequential(nn.Linear(width + hidden, 256), nn.ReLU(), nn.Dropout(.1), nn.Linear(256, 1))

    def forward(self, body, evidence, sequence, return_hidden=False):
        # Padding is -1. Empty evidence produces h=0, never an implicit benign label.
        h = body.new_zeros((len(body), self.hidden))
        for t in range(sequence.shape[1]):
            actions = sequence[:, t]
            x = evidence[torch.arange(len(body), device=body.device), actions.clamp_min(0)]
            update = self.cell(x, h)
            h = torch.where((actions >= 0).unsqueeze(1), update, h)
        logit = self.head(torch.cat([body, h], dim=1)).squeeze(-1)
        return (logit, h) if return_hidden else logit


class DuelingQ(nn.Module):
    def __init__(self, state_size, n_actions, dueling=True):
        super().__init__()
        self.dueling = dueling
        self.features = nn.Sequential(nn.Linear(state_size, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU())
        self.advantage = nn.Linear(256, n_actions)
        self.value = nn.Linear(256, 1)

    def forward(self, state):
        z = self.features(state)
        a = self.advantage(z)
        return self.value(z) + a - a.mean(1, keepdim=True) if self.dueling else a


def legal_mask(available, selected, lengths, budget):
    allowed = available & ~selected & (lengths < budget).unsqueeze(1)
    # STOP is always legal, including empty-evidence and max-budget states.
    return torch.cat([allowed, torch.ones((len(allowed), 1), dtype=torch.bool, device=allowed.device)], dim=1)


def double_dqn_target(online_values, target_values, legal, rewards, done, gamma=1.0):
    if not legal.any(1).all():
        raise ValueError("Every next state must have a legal action, at least STOP")
    chosen = online_values.masked_fill(~legal, -torch.inf).argmax(1)
    future = target_values.gather(1, chosen[:, None]).squeeze(1)
    return rewards + gamma * torch.where(done, torch.zeros_like(future), future)


def terminal_reward(probability, labels, done, selected_action, cost=.02):
    correct = (probability >= .5) == labels.bool()
    outcome = torch.where(correct, 1., -1.)
    return -cost * selected_action.float() + torch.where(done, outcome, torch.zeros_like(outcome))
