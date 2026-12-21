"""40개 배치의 순서와 상태를 읽고 64개 값의 벡터와 분류 점수를 낸다."""

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 192)
        self.mix = nn.Linear(64, 64)
        self.ff = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 64)
        )
        self.drop = nn.Dropout(0.1)

    def forward(self, x, causal=False):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.l1(x)).reshape(b, t, 3, 4, 16).permute(2, 0, 3, 1, 4).unbind(0)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        x = x + self.drop(self.mix(z.transpose(1, 2).reshape(b, t, 64)))
        return x + self.drop(self.ff(x))


class PlayEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Linear(width, 64)
        angle = torch.arange(40)[:, None] * 10000 ** (-torch.arange(0, 64, 2) / 64)
        self.register_buffer("pos", torch.stack((angle.sin(), angle.cos()), -1).reshape(1, 40, 64))
        self.layers = nn.Sequential(Block(), Block(), nn.LayerNorm(64))
        self.pool = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1))
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        z = self.layers(self.embed(x) + self.pos)
        a = self.pool(z).softmax(1)
        v = (a * z).sum(1)
        return self.head(v).squeeze(1), v, a.squeeze(2)
