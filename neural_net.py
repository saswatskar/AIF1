"""Policy network: 48 observations -> (throttle, brake, steer)."""
import torch
from torch import nn


class F1Net(nn.Module):
    def __init__(self, inputs=48, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 3))

    def forward(self, obs):
        """obs: (48,) or (batch, 48), array or tensor.
        Returns (..., 3): [throttle 0..1, brake 0..1, steer -1..1 (+1 = left)]."""
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.body[0].weight.device)
        raw = self.body(obs)
        return torch.cat([torch.sigmoid(raw[..., :2]), torch.tanh(raw[..., 2:])], dim=-1)
