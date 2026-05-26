import torch
from .encoder import Encoder
from .embedding import Embedding


class Transformer(torch.nn.Module):
    def __init__(self, d_model: int, d_hidden: int, d_feature: int, d_timestep: int,
                 q: int, v: int, h: int, N: int, class_num: int, dropout: float = 0.2):
        super().__init__()
        self.timestep_embedding = Embedding(d_feature=d_feature, d_timestep=d_timestep,
                                            d_model=d_model, wise='timestep')
        self.feature_embedding = Embedding(d_feature=d_feature, d_timestep=d_timestep,
                                           d_model=d_model, wise='feature')
        encoder_kwargs = dict(d_model=d_model, d_hidden=d_hidden, q=q, v=v, h=h, dropout=dropout)
        self.timestep_encoders = torch.nn.ModuleList([Encoder(**encoder_kwargs) for _ in range(N)])
        self.feature_encoders = torch.nn.ModuleList([Encoder(**encoder_kwargs) for _ in range(N)])
        gate_in = d_timestep * d_model + d_feature * d_model
        self.gate = torch.nn.Linear(gate_in, 2)
        self.linear_out = torch.nn.Linear(gate_in, class_num)

    def _encode(self, x: torch.Tensor, stage: str):
        x_ts, _ = self.timestep_embedding(x)
        x_ft, _ = self.feature_embedding(x)
        for enc in self.timestep_encoders:
            x_ts, _ = enc(x_ts, stage=stage)
        for enc in self.feature_encoders:
            x_ft, _ = enc(x_ft, stage=stage)
        x_ts = x_ts.reshape(x_ts.shape[0], -1)
        x_ft = x_ft.reshape(x_ft.shape[0], -1)
        return x_ts, x_ft

    def _gate_and_classify(self, x_ts: torch.Tensor, x_ft: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([x_ts, x_ft], dim=-1)
        gate = torch.nn.functional.softmax(self.gate(combined), dim=-1)
        gate_out = torch.cat([x_ts * gate[:, 0:1], x_ft * gate[:, 1:2]], dim=-1)
        return self.linear_out(gate_out)

    def forward(self, x: torch.Tensor, stage: str = 'train') -> torch.Tensor:
        x_ts, x_ft = self._encode(x, stage)
        return self._gate_and_classify(x_ts, x_ft)


class DomainTransformer(Transformer):
    """Transformer variant that also returns intermediate features for domain adaptation."""

    def forward(self, x: torch.Tensor, stage: str = 'train'):
        x_ts, x_ft = self._encode(x, stage)
        out = self._gate_and_classify(x_ts, x_ft)
        return out, x_ts, x_ft

    def calculate_discrepancy_loss(self, features_source: torch.Tensor,
                                   features_target: torch.Tensor) -> torch.Tensor:
        return torch.mean((features_source - features_target) ** 2)
