import math
import torch


class Embedding(torch.nn.Module):
    def __init__(self, d_feature: int, d_timestep: int, d_model: int, wise: str = 'timestep'):
        super().__init__()
        assert wise in ('timestep', 'feature'), f"wise must be 'timestep' or 'feature', got '{wise}'"
        self.wise = wise
        if wise == 'timestep':
            self.embedding = torch.nn.Linear(d_feature, d_model)
        else:
            self.embedding = torch.nn.Linear(d_timestep, d_model)

    def forward(self, x: torch.Tensor):
        if self.wise == 'feature':
            return self.embedding(x), None
        else:
            x = self.embedding(x.transpose(-1, -2))
            return _positional_encode(x), None


def _positional_encode(x: torch.Tensor) -> torch.Tensor:
    pe = torch.ones_like(x[0])
    position = torch.arange(0, x.shape[1]).unsqueeze(-1)
    temp = torch.Tensor(range(0, x.shape[-1], 2))
    temp = temp * -(math.log(10000) / x.shape[-1])
    temp = torch.exp(temp).unsqueeze(0)
    temp = torch.matmul(position.float(), temp)
    pe[:, 0::2] = torch.sin(temp)
    pe[:, 1::2] = torch.cos(temp)
    return x + pe
