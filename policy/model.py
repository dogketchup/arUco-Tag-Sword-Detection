"""The imitation policy network (PyTorch) and device selection (CUDA / Intel XPU / CPU)."""
import torch
from torch import nn

from .features import ACT_DIM, H, OBS_DIM, RATE, W


class Policy(nn.Module):
    """MLP over the flattened observation window -> an action chunk (residual over constant velocity).
    Normalisation lives inside the model
    (buffers), so the exported model takes raw features (metres, m/s) and returns raw offsets (metres)."""

    def __init__(self, w=W, h=H, obs_dim=OBS_DIM, hidden=512, depth=3, dropout=0.1):
        super().__init__()
        self.cfg = dict(w=w, h=h, obs_dim=obs_dim, hidden=hidden, depth=depth, dropout=dropout)
        layers, d = [], w * obs_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, h * ACT_DIM))
        self.net = nn.Sequential(*layers)
        self.register_buffer('obs_mean', torch.zeros(obs_dim))
        self.register_buffer('obs_std', torch.ones(obs_dim))
        self.register_buffer('act_mean', torch.zeros(h, ACT_DIM))
        self.register_buffer('act_std', torch.ones(h, ACT_DIM))

        self.register_buffer('steps', torch.arange(1, h + 1, dtype=torch.float32).view(1, h, 1) / RATE)

    def baseline(self, obs):
        """Constant-velocity extrapolation of the current hilt / tip: the network predicts the residual."""
        v = obs[:, -1, 6:12]
        return v.unsqueeze(1) * self.steps

    def set_norm(self, obs, act):
        o = obs.reshape(-1, obs.shape[-1])
        self.obs_mean.copy_(o.mean(0))
        self.obs_std.copy_(o.std(0).clamp_min(1e-3))
        r = act - self.baseline(obs)
        self.act_mean.copy_(r.mean(0))
        self.act_std.copy_(r.std(0).clamp_min(1e-4))

    def forward_norm(self, obs):
        x = (obs - self.obs_mean) / self.obs_std
        return self.net(x.flatten(1)).view(-1, self.cfg['h'], ACT_DIM)

    def forward(self, obs):
        """obs [B, W, OBS_DIM] raw -> [B, H, 6] raw offsets of hilt / tip from the current step
        (constant-velocity extrapolation + the learned residual)."""
        return self.baseline(obs) + self.forward_norm(obs) * self.act_std + self.act_mean


def pick_device(spec='auto', purpose='training'):
    """'auto' -> cuda, then xpu (Intel Arc / B60, PyTorch >= 2.5 xpu wheels), then cpu; 'ask' -> list the devices and
    prompt (policy/devices.py); or e.g. 'cuda:0', 'xpu:0'."""
    from .devices import reexec, resolve, usable
    if spec in ('auto', 'ask'):
        spec = resolve(spec, 'torch', purpose)
    if spec not in ('cpu', 'cuda', 'xpu') and not usable(spec):
        reexec(spec)            # a GPU this PyTorch build cannot drive: same command in the matching venv
    return torch.device(spec)


def device_name(dev):
    if dev.type == 'cuda':
        return torch.cuda.get_device_name(dev)
    if dev.type == 'xpu':
        return torch.xpu.get_device_name(dev)
    return 'cpu'


def save(model, path, extra=None):
    torch.save({'cfg': model.cfg, 'state': model.state_dict(), 'extra': extra or {}}, path)


def load(path, device='cpu'):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = Policy(**ck['cfg'])
    m.load_state_dict(ck['state'])
    return m.to(device).eval(), ck.get('extra', {})
