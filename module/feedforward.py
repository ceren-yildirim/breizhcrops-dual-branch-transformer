import torch


class PositionFeedforward(torch.nn.Module):
    def __init__(self, d_model: int, d_hidden: int = 2048):
        super().__init__()
        self.linear1 = torch.nn.Linear(d_model, d_hidden)
        self.linear2 = torch.nn.Linear(d_hidden, d_model)
        self.relu = torch.nn.ReLU()
        self.layernorm = torch.nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.relu(self.linear1(x))
        x = self.linear2(x)
        return self.layernorm(x + residual)
