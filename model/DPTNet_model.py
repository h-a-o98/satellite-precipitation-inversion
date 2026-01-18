import torch
import torch.nn as nn
import torch.nn.functional as F

def gap2d(x: torch.Tensor) -> torch.Tensor:
    return x.mean(dim=(2, 3))

class ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.short = None
        if in_ch != out_ch:
            self.short = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        identity = x if self.short is None else self.short(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + identity)
        return out

class SatEncoder(nn.Module):
    def __init__(self, in_ch: int = 20, mid_ch: int = 32, out_ch: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        self.rb1 = ResBlock(mid_ch, mid_ch)
        self.rb2 = ResBlock(mid_ch, out_ch)
        self.rb3 = ResBlock(out_ch, out_ch)

    def forward(self, x):
        x = self.stem(x)
        x = self.rb1(x)
        x = self.rb2(x)
        x = self.rb3(x)
        return x

class CrossTimeAttention(nn.Module):
    def __init__(self, dim: int = 64, num_heads: int = 4):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.h = num_heads
        self.d = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.ln = nn.LayerNorm(dim)

    def forward(self, f0, f1):
        B, C, H, W = f0.shape
        N = H * W

        x0 = f0.view(B, C, N).transpose(1, 2)
        x1 = f1.view(B, C, N).transpose(1, 2)

        Q = self.q(x0)
        K = self.k(x1)
        V = self.v(x1)

        Q = Q.view(B, N, self.h, self.d).transpose(1, 2)
        K = K.view(B, N, self.h, self.d).transpose(1, 2)
        V = V.view(B, N, self.h, self.d).transpose(1, 2)

        attn = (Q @ K.transpose(-2, -1)) / (self.d ** 0.5)
        attn = attn.softmax(dim=-1)

        O = attn @ V

        O = O.transpose(1, 2).contiguous().view(B, N, C)
        O = self.proj(O)

        Y = self.ln(x0 + O)

        out = Y.transpose(1, 2).contiguous().view(B, C, H, W)
        return out

class DEMEncoder(nn.Module):
    def __init__(self, out_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, out_dim, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, dem):
        x = self.net(dem)
        x = gap2d(x)
        return x

class MetaEncoder(nn.Module):
    def __init__(self, in_dim: int = 7, out_dim: int = 16, dropout: float = 0.3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, meta_raw):
        return self.mlp(meta_raw)

class FiLM(nn.Module):
    def __init__(self, feat_dim: int = 64, dem_dim: int = 32, meta_dim: int = 16, dropout: float = 0.3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dem_dim + meta_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, feat_dim * 2),
        )

    def forward(self, F_s, d_s, m):
        cond = torch.cat([d_s, m], dim=1)
        gb = self.mlp(cond)
        gamma, beta = gb.chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta  = beta.unsqueeze(-1).unsqueeze(-1)
        return gamma * F_s + beta

class ScaleScorer(nn.Module):
    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(64 + 32 + 16, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, f_s, d_s, m):
        g = torch.cat([f_s, d_s, m], dim=1)
        return self.mlp(g)

class BinaryHead(nn.Module):
    def __init__(self, in_dim: int = 64, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        logit = self.net(x)
        prob = torch.sigmoid(logit)
        return logit, prob

class MultiClassHead(nn.Module):
    def __init__(self, in_dim: int = 64, K: int = 4, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, K),
        )

    def forward(self, x):
        logits = self.net(x)
        probs = torch.softmax(logits, dim=1)
        return logits, probs

class DualTimePrecipNetV2(nn.Module):
    def __init__(self, K: int = 4):
        super().__init__()
        self.enc9  = SatEncoder()
        self.enc15 = SatEncoder()
        self.enc21 = SatEncoder()

        self.attn9  = CrossTimeAttention(64, 4)
        self.attn15 = CrossTimeAttention(64, 4)
        self.attn21 = CrossTimeAttention(64, 4)

        self.dem9  = DEMEncoder(32)
        self.dem15 = DEMEncoder(32)
        self.dem21 = DEMEncoder(32)

        self.meta = MetaEncoder(in_dim=7, out_dim=16)

        self.film = FiLM(64, 32, 16)

        self.scorer = ScaleScorer()

        self.bin_head = BinaryHead(64)
        self.cls_head = MultiClassHead(64, K)

    def forward(self, x0_9, x1_9, x0_15, x1_15, x0_21, x1_21,
                dem_9, dem_15, dem_21, meta_raw):
        m = self.meta(meta_raw)

        d9  = self.dem9(dem_9)
        d15 = self.dem15(dem_15)
        d21 = self.dem21(dem_21)

        f0_9  = self.enc9(x0_9)
        f1_9  = self.enc9(x1_9)
        f0_15 = self.enc15(x0_15)
        f1_15 = self.enc15(x1_15)
        f0_21 = self.enc21(x0_21)
        f1_21 = self.enc21(x1_21)

        t9  = self.attn9(f0_9, f1_9)
        t15 = self.attn15(f0_15, f1_15)
        t21 = self.attn21(f0_21, f1_21)

        t9  = self.film(t9,  d9,  m)
        t15 = self.film(t15, d15, m)
        t21 = self.film(t21, d21, m)

        v9  = gap2d(t9)
        v15 = gap2d(t15)
        v21 = gap2d(t21)

        l9  = self.scorer(v9,  d9,  m)
        l15 = self.scorer(v15, d15, m)
        l21 = self.scorer(v21, d21, m)
        logits = torch.cat([l9, l15, l21], dim=1)
        w = torch.softmax(logits, dim=1)

        w9  = w[:, 0:1]
        w15 = w[:, 1:2]
        w21 = w[:, 2:3]
        fused = w9 * v9 + w15 * v15 + w21 * v21

        bin_logit, bin_prob = self.bin_head(fused)
        cls_logits, cls_prob = self.cls_head(fused)

        return {
            "fused": fused,
            "scale_w": w,
            "bin_logit": bin_logit,
            "bin_prob": bin_prob,
            "cls_logits": cls_logits,
            "cls_prob": cls_prob,
        }
