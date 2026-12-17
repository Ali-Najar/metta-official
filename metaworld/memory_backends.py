# Mamba-derived equations/initialization: Copyright (c) 2023, Tri Dao, Albert Gu.
# Adapted for the supplied METTA interfaces; see THIRD_PARTY_NOTICES.md and MAMBA_LICENSE.txt.
"""Causal sequence backends and normalized linear cross-attention.

Mamba-1 equations/initialization follow state-spaces/mamba (Apache-2.0),
modules/mamba_simple.py. The CUDA path uses its official differentiable
selective_scan_fn; the explicitly selectable Torch path computes the SAME
recurrence (it is a slower reference implementation, not a smaller model).
Linear attention follows Katharopoulos et al., ICML 2020, with phi=ELU+1.
All training updates are functional; inference caches are episode-local.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


def positive_features(x):
    return F.elu(x) + 1.0


class LinearCrossAttention(nn.Module):
    """Multi-head normalized kernel cross attention, without QxK attention maps.

    build_state is O(K*d_head^2); read is O(T*d_head^2), for fixed heads.
    append allows O(1)-in-episode-count streaming updates of (sum phi(k)v, sum phi(k)).
    The caller applies the same current-state residual/LayerNorm as softmax attention.
    """
    def __init__(self, dim: int, heads: int = 1, eps: float = 1e-6):
        super().__init__()
        if dim % heads or heads < 1:
            raise ValueError("Attention width must be divisible by a positive head count")
        self.dim, self.heads, self.head_dim, self.eps = dim, heads, dim // heads, eps
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def _heads(self, x):
        return x.reshape(*x.shape[:-1], self.heads, self.head_dim)

    def build_state(self, memory):
        k = positive_features(self._heads(self.k_proj(memory))).float()
        v = self._heads(self.v_proj(memory)).float()
        return torch.einsum('bkhd,bkhv->bhdv', k, v), k.sum(1)

    def append(self, state, summary):
        update = self.build_state(summary[:, None] if summary.ndim == 2 else summary)
        return update if state is None else (state[0] + update[0], state[1] + update[1])

    def read(self, query, state):
        squeeze = query.ndim == 2
        x = query[:, None] if squeeze else query
        q = positive_features(self._heads(self.q_proj(x))).float()
        s, z = state
        numerator = torch.einsum('bthd,bhdv->bthv', q, s)
        denominator = torch.einsum('bthd,bhd->bth', q, z).unsqueeze(-1)
        out = numerator / denominator.clamp_min(self.eps)
        out = self.out_proj(out.reshape(*x.shape).to(x.dtype))
        return out[:, 0] if squeeze else out

    def forward(self, query, memory):
        return self.read(query, self.build_state(memory))


class LinearTransformerLayer(nn.Module):
    """Pre-norm causal linear attention + residual FFN, recurrent sufficient statistics."""
    def __init__(self, dim, heads, intermediate_size, eps=1e-6):
        super().__init__()
        self.attention = LinearCrossAttention(dim, heads, eps)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, intermediate_size), nn.GELU(),
                                 nn.Linear(intermediate_size, dim))

    def forward(self, x, state=None):
        a = self.attention
        u = self.norm1(x)
        q = positive_features(a._heads(a.q_proj(u))).float()
        k = positive_features(a._heads(a.k_proj(u))).float()
        v = a._heads(a.v_proj(u)).float()
        if state is None:
            s = torch.zeros(x.shape[0], a.heads, a.head_dim, a.head_dim,
                            device=x.device, dtype=torch.float32)
            z = torch.zeros(x.shape[0], a.heads, a.head_dim, device=x.device, dtype=torch.float32)
        else:
            s, z = state
        # Exact chunkwise causal kernel attention. Fixed chunk size bounds the
        # local triangular score matrices; there is no T-by-T allocation. The
        # inherited S,z account for *all* earlier chunks, without truncation.
        # Chunking changes evaluation order, not the attention kernel/model.
        outputs = []
        chunk_size = 64
        for start in range(0, x.shape[1], chunk_size):
            qc = q[:, start:start + chunk_size].transpose(1, 2)
            kc = k[:, start:start + chunk_size].transpose(1, 2)
            vc = v[:, start:start + chunk_size].transpose(1, 2)
            scores = (qc @ kc.transpose(-1, -2)).tril()
            numerator = qc @ s + scores @ vc
            denominator = (qc * (z[:, :, None, :] + kc.cumsum(-2))).sum(-1, keepdim=True)
            yc = numerator / denominator.clamp_min(a.eps)
            outputs.append(yc.transpose(1, 2).reshape(x.shape[0], -1, a.dim))
            s = s + kc.transpose(-1, -2) @ vc
            z = z + kc.sum(-2)
        out = a.out_proj(torch.cat(outputs, 1).to(x.dtype))
        x = x + out
        return x + self.ffn(self.norm2(x)), (s, z)


class LinearTransformer(nn.Module):
    def __init__(self, dim, layers, heads, intermediate_size):
        super().__init__()
        self.layers = nn.ModuleList([
            LinearTransformerLayer(dim, heads, intermediate_size) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, cache=None):
        # Standard sinusoidal position encoding. Offset belongs to this episode;
        # resetting cache=None resets positions as well as recurrent statistics.
        offset = 0 if cache is None else int(cache['offset'])
        pos = torch.arange(offset, offset + x.shape[1], device=x.device, dtype=torch.float32)
        freq = torch.exp(torch.arange(0, x.shape[-1], 2, device=x.device, dtype=torch.float32)
                         * (-math.log(10000.0) / x.shape[-1]))
        pe = torch.zeros(x.shape[1], x.shape[-1], device=x.device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos[:, None] * freq)
        pe[:, 1::2] = torch.cos(pos[:, None] * freq[:pe[:, 1::2].shape[-1]])
        x = x + pe.to(x.dtype)
        new_cache = []
        for i, layer in enumerate(self.layers):
            x, state = layer(x, None if cache is None else cache['layers'][i])
            new_cache.append(state)
        return self.norm(x), dict(layers=new_cache, offset=offset + x.shape[1])


class Mamba1Mixer(nn.Module):
    """Complete Mamba-1 selective SSM mixer, including conv, gating and dt initialization.

    The reference discretization is dA=exp(dt*A), dB=dt*B (as in official Mamba).
    Selective B,C and positive input-dependent dt are NOT replaced by constants.
    No hidden-state detach is performed on the training path.
    """
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, backend='auto'):
        super().__init__()
        if min(dim, d_state, d_conv, expand) <= 0:
            raise ValueError("Mamba dimensions must be positive")
        if backend not in {'auto', 'torch', 'cuda'}:
            raise ValueError("mamba_backend must be auto, torch or cuda")
        self.dim, self.d_state, self.d_conv = dim, d_state, d_conv
        self.d_inner, self.dt_rank = expand * dim, math.ceil(dim / 16)
        self.backend = backend
        self.in_proj = nn.Linear(dim, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner,
                                padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        dt = dt.clamp_min(1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.dt_proj.bias._no_reinit = True
        a = torch.arange(1, d_state + 1, dtype=torch.float32).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(a.log().clone())
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.A_log._no_weight_decay = True
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, dim, bias=False)

    def _scan_torch(self, u, dt, b, c, gate, state=None):
        if state is None:
            state = torch.zeros(u.shape[0], self.d_inner, self.d_state, device=u.device, dtype=torch.float32)
        a = -self.A_log.float().exp()
        dt = F.softplus(dt.float() + self.dt_proj.bias.float())
        outputs = []
        for t in range(u.shape[1]):
            delta = dt[:, t]
            state = state * torch.exp(delta.unsqueeze(-1) * a)
            state = state + delta.unsqueeze(-1) * b[:, t].float().unsqueeze(1) * u[:, t].float().unsqueeze(-1)
            y = (state * c[:, t].float().unsqueeze(1)).sum(-1) + self.D.float() * u[:, t].float()
            outputs.append(y * F.silu(gate[:, t].float()))
        return torch.stack(outputs, 1).to(u.dtype), state

    def forward(self, x, cache=None):
        xz = self.in_proj(x)
        u, gate = xz.chunk(2, -1)
        if cache is None:
            conv_history = F.pad(u.transpose(1, 2), (max(0, self.d_conv - x.shape[1]), 0))[:, :, -self.d_conv:]
            u = F.silu(self.conv1d(u.transpose(1, 2))[:, :, :x.shape[1]].transpose(1, 2))
            ssm = None
        else:
            # Streaming path supports one or many appended tokens and is differentiable.
            old_conv, ssm = cache
            joined = torch.cat([old_conv[:, :, -(self.d_conv - 1):] if self.d_conv > 1 else old_conv[:, :, :0],
                                u.transpose(1, 2)], -1)
            conv_history = joined[:, :, -self.d_conv:]
            if conv_history.shape[-1] < self.d_conv:
                conv_history = F.pad(conv_history, (self.d_conv - conv_history.shape[-1], 0))
            u = F.silu(F.conv1d(joined, self.conv1d.weight, self.conv1d.bias,
                               groups=self.d_inner).transpose(1, 2))
        dt_low, b, c = self.x_proj(u).split([self.dt_rank, self.d_state, self.d_state], -1)
        dt = F.linear(dt_low, self.dt_proj.weight)  # bias handled by scan, before softplus
        use_cuda = x.is_cuda and self.backend in {'auto', 'cuda'} and cache is None
        if self.backend == 'cuda' and not x.is_cuda:
            raise RuntimeError("mamba_backend=cuda requires a CUDA device; select torch for CPU checks")
        if use_cuda:
            try:
                from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
            except ImportError as exc:
                raise RuntimeError("Install the pinned mamba-ssm CUDA extension, or explicitly select --mamba_backend torch") from exc
            y, ssm = selective_scan_fn(
                u.transpose(1, 2).contiguous(), dt.transpose(1, 2).contiguous(),
                -self.A_log.float().exp(), b.transpose(1, 2).contiguous(), c.transpose(1, 2).contiguous(),
                self.D.float(), z=gate.transpose(1, 2).contiguous(), delta_bias=self.dt_proj.bias.float(),
                delta_softplus=True, return_last_state=True)
            y = y.transpose(1, 2)
        elif x.is_cuda and self.backend in {'auto', 'cuda'} and x.shape[1] == 1 and not torch.is_grad_enabled():
            try:
                from mamba_ssm.ops.triton.selective_state_update import selective_state_update
            except ImportError as exc:
                raise RuntimeError("The pinned official Mamba Triton step kernel is required for CUDA rollout") from exc
            y = selective_state_update(
                ssm, u[:, 0], dt[:, 0], -self.A_log.float().exp(), b[:, 0], c[:, 0], self.D,
                z=gate[:, 0], dt_bias=self.dt_proj.bias, dt_softplus=True)[:, None]
        else:
            y, ssm = self._scan_torch(u, dt, b, c, gate, ssm)
        return self.out_proj(y), (conv_history, ssm)


class MambaSequence(nn.Module):
    def __init__(self, dim, layers, d_state=16, d_conv=4, expand=2, backend='auto', eps=1e-5):
        super().__init__()
        self.norms = nn.ModuleList([RMSNorm(dim, eps) for _ in range(layers)])
        self.layers = nn.ModuleList([Mamba1Mixer(dim, d_state, d_conv, expand, backend) for _ in range(layers)])
        self.norm = RMSNorm(dim, eps)

    def forward(self, x, cache=None):
        new_cache = []
        for i, (norm, layer) in enumerate(zip(self.norms, self.layers)):
            y, state = layer(norm(x), None if cache is None else cache[i])
            x = x + y
            new_cache.append(state)
        return self.norm(x), new_cache


def extension_policy_kwargs(args):
    """Backward-compatible constructor settings for old config namespaces/checkpoints."""
    return dict(
        ttt_online_updates=getattr(args, 'ttt_online_updates', True),
        mamba_backend=getattr(args, 'mamba_backend', 'auto'),
        mamba_d_state=getattr(args, 'mamba_d_state', 16),
        mamba_d_conv=getattr(args, 'mamba_d_conv', 4),
        mamba_expand=getattr(args, 'mamba_expand', 2),
    )


def write_model_metadata(model, output_dir):
    """Record actual architecture and memory sizes without changing model state."""
    import json
    from pathlib import Path
    fast = {}
    if getattr(model, 'sequence_model', None) == 'ttt':
        for i, layer in enumerate(model.model.layers):
            block = layer.seq_modeling_block
            for name in ['W1', 'b1', 'W2', 'b2']:
                if hasattr(block, name):
                    value = getattr(block, name)
                    fast[f'layer_{i}.{name}'] = {'shape': list(value.shape), 'scalars': value.numel()}
    report = dict(sequence_model=model.sequence_model, aggregator=model.aggregator_type,
                  use_state_proj=model.use_state_proj, hidden_size=model.hidden_size,
                  total_parameters=sum(p.numel() for p in model.parameters()),
                  trainable_slow_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  ttt_online_updates=getattr(model.config, 'ttt_online_updates', None),
                  fast_memory_initializers=fast,
                  fast_memory_scalars_per_environment=sum(v['scalars'] for v in fast.values()),
                  note='Fast memory scalar count excludes gradient accumulators and activations. Initializers are also learned slow parameters. Original episode-summary buffer allocation remains for every aggregator.')
    destination=Path(output_dir)/'model_metadata.json'
    destination.write_text(json.dumps(report, indent=2)+'\n')
    return report
