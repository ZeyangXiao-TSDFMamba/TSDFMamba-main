import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectionalTransition(nn.Module):

    def __init__(self, state_dim, rank=8, max_spectral_norm=0.95):
        super().__init__()
        self.U = nn.Parameter(torch.randn(state_dim, rank) * 0.02)
        self.V = nn.Parameter(torch.randn(state_dim, rank) * 0.02)
        self.max_spectral_norm = float(max_spectral_norm)

    def transition(self):
        T = self.U @ self.V.transpose(0, 1)
        sigma_max = torch.linalg.matrix_norm(T, ord=2)
        scale = torch.clamp(sigma_max / self.max_spectral_norm, min=1.0)
        return T / scale

    @staticmethod
    def parallel_scan(Bx, T):

        length = Bx.shape[-1]
        h = Bx
        T_power = T
        offset = 1
        while offset < length:
            shifted = F.pad(h[..., :-offset], (offset, 0))
            h = h + torch.einsum("ij,bjl->bil", T_power, shifted)
            T_power = T_power @ T_power
            offset *= 2
        return h


class ContentAdaptiveMask(nn.Module):
    def __init__(self, dim, directions):
        super().__init__()
        hidden = max(dim // 4, 1)
        self.proj = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, bias=False), nn.SiLU(),
            nn.Conv2d(hidden, directions, 1, bias=True),
        )

    def forward(self, x):
        return F.softmax(self.proj(x), dim=1)


class BidirectionalDirectionGate(nn.Module):
    def __init__(self, dim, directions, ema_momentum=0.99):
        super().__init__()
        hidden = max(dim // 4, 1)
        self.directions = directions
        self.score = nn.Sequential(
            nn.Linear(dim * 2, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        )
        self.ema_momentum = ema_momentum
        self.register_buffer("ema_mask", None, persistent=False)

    def forward(self, y_list, mask):
        scores = []
        for y in y_list:
            gap = y.mean(dim=(2, 3))
            gmp = y.amax(dim=(2, 3))
            scores.append(self.score(torch.cat([gap, gmp], dim=1)))
        scores = torch.cat(scores, dim=1)
        prior = mask.mean(dim=(2, 3))
        weights = F.softmax(prior.clamp_min(1e-6).log() + scores, dim=1)

        # EMA 仅在训练阶段更新；eval 时不再改变模块状态。
        if self.training:
            with torch.no_grad():
                cur = prior.detach()
                if self.ema_mask is None or self.ema_mask.shape != cur.shape:
                    self.ema_mask = cur.clone()
                else:
                    self.ema_mask.mul_(self.ema_momentum).add_(
                        cur, alpha=1.0 - self.ema_momentum
                    )

        fused = 0
        for k, y in enumerate(y_list):
            fused = fused + weights[:, k].view(-1, 1, 1, 1) * y
        return fused


class DSM(nn.Module):

    def __init__(self, dim, state_dim=64, directions=2, rank=8):
        super().__init__()
        if directions not in (2, 4):
            raise ValueError(f"directions must be 2 or 4, got {directions}")
        self.dim, self.S, self.K = dim, state_dim, directions
        self.base_proj = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, state_dim * 3, 1, bias=False),
        )
        self.trans = nn.ModuleList([
            DirectionalTransition(state_dim, rank) for _ in range(directions)
        ])
        self.mask_net = ContentAdaptiveMask(dim, directions)
        self.gate = BidirectionalDirectionGate(dim, directions)
        self.out_proj = nn.Conv2d(state_dim, dim, 1, bias=False)
        self.local = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
        )

        self.res_alpha = nn.Parameter(torch.tensor(-2.0))
        self.skip = nn.Parameter(torch.ones(state_dim))

    @staticmethod
    def _scan_horizontal(u, reverse, T):
        B, S, H, W = u.shape
        seq = u.permute(0, 2, 1, 3).reshape(B * H, S, W)
        if reverse:
            seq = torch.flip(seq, dims=[-1])
        states = DirectionalTransition.parallel_scan(seq, T)
        if reverse:
            states = torch.flip(states, dims=[-1])
        return states.reshape(B, H, S, W).permute(0, 2, 1, 3).contiguous()

    @staticmethod
    def _scan_vertical(u, reverse, T):
        B, S, H, W = u.shape

        seq = u.permute(0, 3, 1, 2).reshape(B * W, S, H)
        if reverse:
            seq = torch.flip(seq, dims=[-1])
        states = DirectionalTransition.parallel_scan(seq, T)
        if reverse:
            states = torch.flip(states, dims=[-1])
        return states.reshape(B, W, S, H).permute(0, 2, 3, 1).contiguous()

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(f"expected BCHW input, got {tuple(x.shape)}")
        _, _, _, _ = x.shape
        Bk, Ck, dtk = torch.split(self.base_proj(x), self.S, dim=1)

        dt = F.softplus(dtk).clamp(max=5.0)
        u = Bk * dt
        mask = self.mask_net(x)
        specs = [("h", False), ("v", False), ("h", True), ("v", True)][:self.K]

        outputs = []
        for k, (axis, reverse) in enumerate(specs):
            T = self.trans[k].transition()
            if axis == "h":
                state = self._scan_horizontal(u, reverse, T)
            else:
                state = self._scan_vertical(u, reverse, T)

            readout = state * torch.sigmoid(Ck)
            readout = readout + self.skip.view(1, -1, 1, 1) * u
            y = self.out_proj(readout)
            outputs.append(y * mask[:, k:k + 1])

        fused = self.gate(outputs, mask)
        return fused + torch.sigmoid(self.res_alpha) * self.local(x)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(2, 32, 32, 40, device=device, requires_grad=True)
    model = DSM(dim=32, state_dim=16, directions=4, rank=8).to(device)
    y = model(x)
    print("input :", tuple(x.shape))
    print("output:", tuple(y.shape))
    y.mean().backward()
    print("backward: OK")
