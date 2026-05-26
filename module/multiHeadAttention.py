import torch


class MultiHeadAttention(torch.nn.Module):
    def __init__(self, d_model: int, q: int, v: int, h: int):
        super().__init__()
        self.h = h
        self.q = q
        self.W_Q = torch.nn.Linear(d_model, q * h)
        self.W_K = torch.nn.Linear(d_model, q * h)
        self.W_V = torch.nn.Linear(d_model, v * h)
        self.W_out = torch.nn.Linear(v * h, d_model)
        self.inf = -(2 ** 32) + 1

    def forward(self, x: torch.Tensor, stage: str):
        Q = torch.cat(self.W_Q(x).chunk(self.h, dim=-1), dim=0)
        K = torch.cat(self.W_K(x).chunk(self.h, dim=-1), dim=0)
        V = torch.cat(self.W_V(x).chunk(self.h, dim=-1), dim=0)

        score = torch.matmul(Q, K.transpose(-1, -2))
        heatmap_score = score

        if stage == 'train':
            mask = torch.ones_like(score[0]).tril(diagonal=0)
            score = torch.where(mask > 0, score, torch.full_like(score, self.inf))

        score = torch.nn.functional.softmax(score, dim=-1)
        out = self.W_out(torch.cat(torch.matmul(score, V).chunk(self.h, dim=0), dim=-1))
        return out, heatmap_score
