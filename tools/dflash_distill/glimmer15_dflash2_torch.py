"""Muse Glimmer 1.5 DFlash-2 graph, native checkpoint I/O and G15T0001 traces.

The packed file uses HF half-split row order. MMA uses half operands and
float accumulators; stored K/V and unquantized checkpoint tensors are BF16.
Floating-point reductions are not bitwise portable across Metal and CUDA.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GS = 256
TAPS = (1, 13, 25, 37, 49)
ASSISTANT = Path.home() / 'Models/muse-glimmer-1.5-int4-assistant'
TARGET = Path.home() / 'Models/muse-glimmer-1.5-int4'
MAGIC = 'G15T0001'
SUFFIX = ('weight_packed', 'weight_scale', 'weight_offset')
EMBED = 'model.language_model.embed_tokens'


def _nibbles(packed):
    return torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)


def unpack_fractional_q4_gs256(packed, scale, offset, *, dtype=torch.bfloat16):
    """Checkpoint dequantization. Use dtype=float32 for the unrounded values."""
    if (packed.ndim != 2 or packed.dtype != torch.uint8 or packed.shape[1] % 128
            or scale.shape != (packed.shape[0], packed.shape[1] // 128)
            or offset.shape != scale.shape or scale.dtype != torch.float16 or offset.dtype != torch.float16):
        raise ValueError('invalid fractional_q4 gs256 tensors')
    q = _nibbles(packed).float().reshape(*scale.shape, GS)
    return ((q + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1)).flatten(-2).to(dtype)


@torch.no_grad()
def pack_fractional_q4_gs256(weight, scale=None, offset=None):
    """Round to nearest even; hold FP16 scale AND fractional zero point fixed for QAT.

    Without metadata this fits a new per-group affine grid. Passing original
    metadata with an FP32 decode preserves codes on distinguishable grids.
    """
    if weight.ndim != 2 or weight.shape[-1] % GS or (scale is None) != (offset is None):
        raise ValueError('expected [N,K] with K divisible by 256 and both or neither metadata tensors')
    w = weight.float().reshape(weight.shape[0], -1, GS)
    if scale is None:
        lo, hi = w.amin(-1), w.amax(-1)
        floor = torch.maximum(lo.abs(), hi.abs()) / 32768
        scale = torch.maximum((hi - lo) / 15, floor).clamp_min(2**-24).half()
        offset = (lo / scale.float()).half()
    if scale.dtype != torch.float16 or offset.dtype != torch.float16 or scale.shape != w.shape[:2] or offset.shape != scale.shape:
        raise ValueError('invalid FP16 group metadata')
    s = scale.float().unsqueeze(-1)
    # A degenerate zero grid cannot express any updates.
    q = torch.where(s != 0, (w / torch.where(s != 0, s, 1) - offset.float().unsqueeze(-1)).round().clamp(0, 15), 0)
    q = q.to(torch.uint8).reshape_as(weight)
    return (q[:, ::2] | (q[:, 1::2] << 4)).contiguous(), scale.contiguous(), offset.contiguous()


def fake_quant_fractional_q4_gs256_ste(weight, scale=None, offset=None, *, dtype=torch.bfloat16):
    quant = unpack_fractional_q4_gs256(*pack_fractional_q4_gs256(weight, scale, offset), dtype=dtype)
    return quant.float() + (weight.float() - weight.detach().float())


class _HalfMMA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        # CUDA mm out_dtype gives the native FP32 accumulator output (not a
        # half-rounded output subsequently cast to float). Both inputs are half.
        flat = x.reshape(-1, x.shape[-1])
        ctx.save_for_backward(weight, flat if ctx.needs_input_grad[1] else None)
        return torch.mm(flat, weight.T, out_dtype=torch.float32).reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        weight, flat = ctx.saved_tensors
        dx = F.linear(grad.half(), weight.T) if ctx.needs_input_grad[0] else None
        dw = (grad.reshape(-1, weight.shape[0]).T @ flat.float()).to(weight.dtype) if flat is not None else None
        return dx, dw


def mma(x, weight):
    if x.is_cuda:
        return _HalfMMA.apply(x.half(), weight.half())
    return F.linear(x.half().float(), weight.half().float())


def bf16_store(x):
    return x.bfloat16().float()


class FractionalLinear(nn.Module):
    """Frozen packed matrix; optional FP32 rank adaptation with fixed-grid STE."""
    def __init__(self, n, k):
        super().__init__()
        self.register_buffer('weight_packed', torch.zeros(n, k // 2, dtype=torch.uint8))
        self.register_buffer('weight_scale', torch.full((n, k // GS), 0.02, dtype=torch.float16))
        self.register_buffer('weight_offset', torch.full((n, k // GS), -7.5, dtype=torch.float16))
        self.register_parameter('a', None)
        self.register_parameter('b', None)
        self.alpha = 1.

    def packed(self):
        return tuple(getattr(self, name) for name in SUFFIX)

    def add_lora(self, rank):
        n, half_k = self.weight_packed.shape
        self.a = nn.Parameter(torch.empty(rank, 2 * half_k, device=self.weight_packed.device))
        nn.init.kaiming_uniform_(self.a, a=5**.5)
        self.b = nn.Parameter(self.a.new_zeros(n, rank))
        self.alpha = 1.0  # alpha/rank with alpha=rank

    @torch.no_grad()
    def effective_packed(self):
        if self.a is None:
            return self.packed()
        p, s, z = self.packed()
        parts = []
        for start in range(0, p.shape[0], 1024):
            sl = slice(start, start + 1024)
            # Quantize the delta in code space. Adding it to the original codes
            # avoids cancellation with the fractional zero point at Step 0.
            delta = (self.b[sl] @ self.a) * self.alpha
            scales = s[sl].float().unsqueeze(-1)
            q = _nibbles(p[sl]).float().reshape(*s[sl].shape, GS)
            q = torch.where(scales != 0, (q + delta.reshape_as(q) / scales).round().clamp(0, 15), q)
            q = q.to(torch.uint8).flatten(-2)
            parts.append(q[:, ::2] | q[:, 1::2] << 4)
        return torch.cat(parts), s, z

    @torch.no_grad()
    def merge_lora(self):
        if self.a is not None:
            self.weight_packed.copy_(self.effective_packed()[0])
            self.a = self.b = None

    def forward(self, x, *, single_row=False):
        w = getattr(self, '_eval_weight', None) if not single_row else None
        if w is None:
            w = unpack_fractional_q4_gs256(*self.effective_packed(), dtype=torch.float32 if single_row else torch.float16)
        y = F.linear(x.half().float(), w) if single_row else mma(x, w)
        if self.a is not None and torch.is_grad_enabled():
            # Algebraically the weight STE, without a dense dL/dW: the runtime
            # matmul owns dL/dx, while this zero-forward branch owns dL/d(A,B).
            delta = F.linear(F.linear(x.detach().half().float(), self.a), self.b) * self.alpha
            y = y + (delta - delta.detach())
        return y


class RMS(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, x):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight.float()


def dense(n, k):
    return nn.Linear(k, n, bias=False, dtype=torch.bfloat16)


class Conv(nn.Module):
    def __init__(self, h, group):
        super().__init__()
        self.group = group
        self.base_kernel = nn.Parameter(torch.zeros(2, 2, h, dtype=torch.bfloat16))
        self.base_kernel.data[:, 0].fill_(1)
        self.kernel_projection = dense(4 * (h // group), h)

    def coeff(self, x):
        return mma(x, self.kernel_projection.weight).unflatten(-1, (2, 2, -1))

    def forward(self, x, coeff, side):
        w = coeff[..., side, :, :].repeat_interleave(self.group, -1) + self.base_kernel[side].float()
        prev = F.pad(x[..., :-1, :], (0, 0, 1, 0))
        return w[..., 0, :] * x + w[..., 1, :] * prev


@dataclass(frozen=True)
class DraftConfig:
    hidden: int = 6656
    inter: int = 19968
    layers: int = 5
    q_heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    vocab: int = 202048
    rank: int = 256
    top_k: int = 16
    tap_layers: tuple = TAPS
    mask_id: int = 201818
    window: int = 2048
    theta: float = 500000.
    eps: float = 1e-5
    conv_group: int = 16
    max_block: int = 16

    def __post_init__(self):
        if (min(self.hidden, self.inter, self.layers, self.q_heads, self.kv_heads, self.head_dim,
                self.vocab, self.rank, self.top_k, self.window, self.conv_group) <= 0 or not self.tap_layers
                or self.hidden % GS or self.hidden % self.conv_group or self.inter % GS
                or (self.q_heads * self.head_dim) % GS or self.q_heads % self.kv_heads or self.head_dim % 2
                or not 0 <= self.mask_id < self.vocab or not 2 <= self.max_block <= 16 or self.top_k > self.vocab):
            raise ValueError('unsupported draft shape')

    @classmethod
    def from_json(cls, path):
        c = json.loads(Path(path).read_text())
        d = c['dflash_config']
        q = c['quantization_config']
        if (c['architectures'] != ['DFlash2DraftModel'] or c['is_causal'] or c['attention_bias']
                or c['hidden_act'] != 'silu' or not c['use_sliding_window']
                or c['layer_types'] != ['sliding_attention'] * c['num_hidden_layers']
                or d['conv_kernel_size'] != 2 or c['rope_parameters']['rope_type'] != 'default'
                or (q['quant_method'], q['group_size'], q['bits'], q['format']) != ('fractional_q4', 256, 4, 'packed')):
            raise ValueError('unsupported assistant graph or packed layout')
        return cls(c['hidden_size'], c['intermediate_size'], c['num_hidden_layers'], c['num_attention_heads'],
                   c['num_key_value_heads'], c['head_dim'], c['vocab_size'], d['selector_rank'], d['selector_top_k'],
                   tuple(d['target_layer_ids']), d['mask_token_id'], c['sliding_window'],
                   c['rope_parameters']['rope_theta'], c['rms_norm_eps'], d['conv_group_size'], d['block_size'])


def rope(x, positions, theta):
    freq = theta ** (-torch.arange(0, x.shape[-1], 2, device=x.device, dtype=torch.float32) / x.shape[-1])
    phase = (positions.float()[..., None] * freq).unsqueeze(-2)
    a, b = x.chunk(2, dim=-1)
    c, s = phase.cos(), phase.sin()
    return torch.cat((a*c - b*s, b*c + a*s), dim=-1)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.q_proj = FractionalLinear(c.q_heads*c.head_dim, c.hidden)
        self.k_proj = FractionalLinear(c.kv_heads*c.head_dim, c.hidden)
        self.v_proj = FractionalLinear(c.kv_heads*c.head_dim, c.hidden)
        self.o_proj = FractionalLinear(c.hidden, c.q_heads*c.head_dim)
        self.q_norm, self.k_norm = RMS(c.head_dim, c.eps), RMS(c.head_dim, c.eps)

    def kv(self, x, pos, *, context=False):
        s = context and x.shape[-2] == 1
        k = self.k_norm(self.k_proj(x, single_row=s).unflatten(-1, (self.c.kv_heads, -1)))
        v = self.v_proj(x, single_row=s).unflatten(-1, (self.c.kv_heads, -1))
        return bf16_store(rope(k, pos, self.c.theta)), bf16_store(v)

    def forward(self, x, ctx, pos, ctx_pos, mask):
        c = self.c
        q = self.q_norm(self.q_proj(x).unflatten(-1, (c.q_heads, -1)))
        q = rope(q, pos, c.theta).transpose(1, 2)
        nk, nv = self.kv(x, pos)
        if ctx.shape[1]:
            ck, cv = self.kv(ctx, ctx_pos, context=True)
            nk, nv = torch.cat((ck, nk), 1), torch.cat((cv, nv), 1)
        r = c.q_heads // c.kv_heads
        k, v = (t.transpose(1, 2).repeat_interleave(r, dim=1) for t in (nk, nv))
        # Match the 64-key Metal panels: round the local unnormalized
        # exponentials to half on the value path, but not on the mass path.
        panel = 64
        pad = (-k.shape[-2]) % panel
        q, k, v = (t.half().float() for t in (q, k, v))
        scores = (q @ k.transpose(-2, -1)) * (c.head_dim ** -.5)
        scores = F.pad(scores.masked_fill(~mask[:, None], -torch.inf), (0, pad), value=-torch.inf)
        scores = scores.unflatten(-1, (-1, panel))
        m = scores.amax(-1, keepdim=True)
        probs = (scores - m.masked_fill(m.isneginf(), 0)).exp()
        rescale = (m - m.amax(-2, keepdim=True)).exp()
        mass = (probs.sum(-1, keepdim=True) * rescale).sum(-2)
        v = F.pad(v, (0, 0, 0, pad)).unflatten(-2, (-1, panel))
        partial = probs.half().float().transpose(-3, -2) @ v
        attn = (partial.transpose(-3, -2) * rescale).sum(-2) / mass
        return self.o_proj(attn.transpose(1, 2).flatten(-2))


class MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = FractionalLinear(c.inter, c.hidden)
        self.up_proj = FractionalLinear(c.inter, c.hidden)
        self.down_proj = FractionalLinear(c.hidden, c.inter)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = RMS(c.hidden, c.eps), RMS(c.hidden, c.eps)
        self.self_attn, self.mlp = Attention(c), MLP(c)
        self.attention_conv, self.mlp_conv = Conv(c.hidden, c.conv_group), Conv(c.hidden, c.conv_group)

    def forward(self, x, ctx, pos, ctx_pos, mask):
        for norm, conv, fn, args in ((self.input_layernorm, self.attention_conv, self.self_attn, (ctx, pos, ctx_pos, mask)),
                                    (self.post_attention_layernorm, self.mlp_conv, self.mlp, ())):
            y = norm(x).half()
            coeff = conv.coeff(y)
            x = x + conv(fn(conv(y.float(), coeff, 0), *args), coeff, 1)
        return x


def stable_topk(logits, k):
    """Descending scores, lower token ID first on unary ties."""
    values, ids = logits.topk(k, dim=-1)
    cutoff = values[..., -1:]
    tied = logits == cutoff
    # Fast path avoids sorting the full vocabulary; repair boundary ties only.
    # Every candidate above the cutoff is guaranteed present in torch.topk.
    if (tied.sum(-1) > (values == cutoff).sum(-1)).any():
        vocab = torch.arange(logits.shape[-1], device=logits.device)
        boundary_ids = torch.where(tied, vocab, logits.shape[-1]).topk(k, largest=False).values
        slot = (values == cutoff).cumsum(-1).sub(1).clamp_min(0)
        ids = torch.where(values == cutoff, boundary_ids.gather(-1, slot), ids)
    ids = ids.sort(-1).values
    values = logits.gather(-1, ids)
    order = values.argsort(dim=-1, descending=True, stable=True)
    return values.gather(-1, order), ids.gather(-1, order)


class CandidateSelector(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.hidden_projection = dense(c.rank, c.hidden)
        self.predecessor_codebook = nn.Parameter(torch.zeros(c.vocab, c.rank, dtype=torch.bfloat16))
        self.successor_codebook = nn.Parameter(torch.zeros_like(self.predecessor_codebook))

    def gates(self, h):
        return mma(h, bf16_store(self.hidden_projection.weight) if self.hidden_projection.weight.requires_grad
                   else self.hidden_projection.weight)

    def edge_scores(self, previous, gate, ids):
        a = bf16_store(self.predecessor_codebook[previous])
        b = bf16_store(self.successor_codebook[ids])
        return (b * (a * gate).unsqueeze(-2)).sum(-1)

    def walk(self, anchor, gate, ids, values):
        selected = []
        for g, i, v in zip(gate.unbind(1), ids.unbind(1), values.unbind(1)):
            slot = (v + self.edge_scores(anchor, g, i)).argmax(-1)
            anchor = i.gather(-1, slot[:, None]).squeeze(-1)
            selected.append(anchor)
        return torch.stack(selected, dim=1)


class DFlash2DraftModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = c = config or DraftConfig()
        self.fc = FractionalLinear(c.hidden, c.hidden * len(c.tap_layers))
        self.hidden_norm, self.norm = RMS(c.hidden, c.eps), RMS(c.hidden, c.eps)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.candidate_selector = CandidateSelector(c)
        self.checkpoint_metadata = None
        self.requires_grad_(False)

    @classmethod
    def from_safetensors(cls, path=ASSISTANT / 'model.safetensors', *, config=None, device='cpu'):
        from safetensors import safe_open
        path = Path(path)
        c = config or DraftConfig.from_json(path.with_name('config.json'))
        with torch.device('meta'):
            model = cls(c)
        with safe_open(str(path), framework='pt', device='cpu') as src:
            state = {}
            expected = model.state_dict()
            if set(src.keys()) != set(expected):
                raise ValueError('checkpoint keys differ from native DFlash-2 graph')
            for k, v in expected.items():
                tensor = src.get_tensor(k)
                if tensor.shape != v.shape or tensor.dtype != v.dtype:
                    raise ValueError(f'wrong shape/dtype for {k}: {tensor.shape}, {tensor.dtype}')
                state[k] = tensor.to(device)
            model.load_state_dict(state, assign=True)
            model.checkpoint_metadata = src.metadata()
        return model

    def configure_training(self, mode, rank=16):
        if mode not in ('selector', 'lora_qat', 'both') or rank < 1:
            raise ValueError('invalid training mode or rank')
        self.requires_grad_(False)
        if mode in ('lora_qat', 'both'):
            for m in self.modules():
                if isinstance(m, FractionalLinear):
                    if m.a is None:
                        m.add_lora(rank)
                    elif m.a.shape[0] != rank:
                        raise ValueError('cannot change the rank of an existing adapter')
                    m.a.requires_grad_()
                    m.b.requires_grad_()
        if mode in ('selector', 'both'):
            sel = self.candidate_selector
            for m, name in ((sel.hidden_projection, 'weight'), (sel, 'predecessor_codebook'), (sel, 'successor_codebook')):
                p = getattr(m, name)
                if p.dtype != torch.float32:
                    setattr(m, name, nn.Parameter(p.detach().float()))
                else:
                    p.requires_grad_()

    @contextmanager
    def evaluation_weights(self):
        """Materialize the current packed MMA weights once per CUDA evaluation."""
        matrices = []
        try:
            with torch.no_grad():
                if self.fc.weight_packed.is_cuda:
                    for m in self.modules():
                        if isinstance(m, FractionalLinear):
                            m._eval_weight = unpack_fractional_q4_gs256(*m.effective_packed(), dtype=torch.float16)
                            matrices.append(m)
            yield
        finally:
            for m in matrices:
                del m._eval_weight

    @torch.no_grad()
    def export_safetensors(self, path):
        from safetensors.torch import save_file
        path = Path(path)
        temp = path.with_suffix(path.suffix + '.tmp')
        skip = set()
        state = {}
        for name, m in self.named_modules():
            if isinstance(m, FractionalLinear):
                state.update({f'{name}.{k}': t.cpu().contiguous() for k, t in zip(SUFFIX, m.effective_packed())})
                skip.update(f'{name}.{k}' for k in (*SUFFIX, 'a', 'b'))
        for k, v in self.state_dict().items():
            if k not in skip:
                state[k] = v.bfloat16().cpu().contiguous()
        try:
            save_file(state, str(temp), metadata=self.checkpoint_metadata)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    def forward_hidden(self, anchor, taps, embedding, *, block_size=8, anchor_pos=None):
        """Anchor index A: taps end at A-1; outputs predict A+1..A+M-1."""
        c = self.config
        if not (2 <= block_size <= c.max_block) or taps.ndim != 4 or taps.shape[0] != anchor.numel() or taps.shape[-2:] != (len(c.tap_layers), c.hidden):
            raise ValueError('expected anchors [B] and committed taps [B,T,tap,hidden]')
        t = taps.shape[1]
        if anchor_pos is None:
            anchor_pos = torch.full_like(anchor, t)
        trim = max(0, t - (c.window - 1))
        taps = taps[:, trim:]
        ctx_pos = anchor_pos[:, None] + torch.arange(trim-t, 0, device=anchor.device)
        pos = anchor_pos[:, None] + torch.arange(block_size, device=anchor.device)
        key_pos = torch.cat((ctx_pos, pos), 1)
        mask = key_pos[:, None, :] > (pos[:, :, None] - c.window)
        ids = torch.cat((anchor[:, None], anchor.new_full((len(anchor), block_size - 1), c.mask_id)), 1)
        x = embedding(ids) if callable(embedding) else F.embedding(ids, embedding).float()
        if taps.shape[1]:
            ctx = self.hidden_norm(self.fc(taps.flatten(-2), single_row=taps.shape[1] == 1))
        else:
            ctx = x[:, :0]
        for layer in self.layers:
            x = layer(x, ctx, pos, ctx_pos, mask)
        return self.norm(x[:, 1:]).half()

    def forward(self, anchor, taps, embedding, lm_head, *, block_size=8, anchor_pos=None):
        h = self.forward_hidden(anchor, taps, embedding, block_size=block_size, anchor_pos=anchor_pos)
        logits = lm_head(h) if callable(lm_head) else mma(h, lm_head)
        return logits, self.candidate_selector.gates(h)


class SharedIO(nn.Module):
    """Only the two frozen target matrices, in a standalone packed file."""
    def __init__(self, tensors, config, device='cpu'):
        super().__init__()
        for name, stem in (('embed', EMBED), ('head', 'lm_head')):
            for suffix, dtype, width in zip(SUFFIX, (torch.uint8, torch.float16, torch.float16),
                                            (config.hidden//2, config.hidden//GS, config.hidden//GS)):
                t = tensors[f'{stem}.{suffix}']
                if t.shape != (config.vocab, width) or t.dtype != dtype:
                    raise ValueError(f'invalid shared {stem}.{suffix}')
                self.register_buffer(f'{name}_{suffix}', t.to(device))
        self.register_buffer('dense_head', None)
        if torch.device(device).type == 'cuda':
            parts = self._packed('head')
            self.dense_head = torch.empty((config.vocab, config.hidden), dtype=torch.float16, device=device)
            for i in range(0, config.vocab, 2048):
                sl = slice(i, i + 2048)
                self.dense_head[sl] = unpack_fractional_q4_gs256(*(p[sl] for p in parts), dtype=torch.float16)
            for s in SUFFIX:
                setattr(self, 'head_' + s, None)

    def _packed(self, name):
        return tuple(getattr(self, f'{name}_{s}') for s in SUFFIX)

    def embedding(self, ids):
        parts = [p[ids.flatten()] for p in self._packed('embed')]
        return unpack_fractional_q4_gs256(*parts, dtype=torch.float32).reshape(*ids.shape, -1)

    def forward(self, hidden):
        if self.dense_head is not None:
            return mma(hidden, self.dense_head)
        parts = self._packed('head')
        return torch.cat([mma(hidden, unpack_fractional_q4_gs256(*(p[i:i+2048] for p in parts), dtype=torch.float16))
                          for i in range(0, parts[0].shape[0], 2048)], dim=-1)

    @classmethod
    def load(cls, path, config, device='cpu'):
        from safetensors.torch import load_file
        return cls(load_file(str(path)), config, device)


def extract_shared_io(target_dir, out):
    """Explicit opt-in: mmap only embed/head source shards, never instantiate the target."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    target_dir = Path(target_dir)
    index = json.loads((target_dir / 'model.safetensors.index.json').read_text())['weight_map']
    tensors = {}
    for key in (f'{stem}.{suffix}' for stem in (EMBED, 'lm_head') for suffix in SUFFIX):
        with safe_open(str(target_dir / index[key]), framework='pt', device='cpu') as src:
            tensors[key] = src.get_tensor(key)
    save_file(tensors, str(out))


@dataclass
class Trace:
    """One independent sequence. Teacher row g predicts tokens[prompt_len+g].

    Optional native IDs audit the first speculative round (anchor=prompt_len),
    with block size inferred from the number of captured proposals.
    """
    seq_id: str
    split: str
    tokens: np.ndarray
    prompt_len: int
    taps: np.ndarray
    top_ids: np.ndarray
    top_logits: np.ndarray
    tail_mass: np.ndarray
    tap_scale: np.ndarray | None = None
    native_first_draft: np.ndarray | None = None

    def validate(self, config=None):
        t = len(self.tokens)
        g = t - self.prompt_len
        if (not self.seq_id or self.split not in ('train', 'val') or not 0 < self.prompt_len < t - 1
                or self.tokens.shape != (t,) or self.tokens.dtype.kind not in 'iu' or (self.tokens < 0).any()
                or self.taps.ndim != 3 or self.taps.shape[0] != t
                or self.taps.dtype not in (np.dtype('float16'), np.dtype('int8'))
                or self.top_ids.shape != (g, 32) or self.top_ids.dtype.kind not in 'iu'
                or (self.top_ids < 0).any() or self.top_logits.shape != self.top_ids.shape
                or self.tail_mass.shape != (g,) or not np.isfinite(self.top_logits).all()
                or not np.isfinite(self.tail_mass).all() or ((self.tail_mass < 0) | (self.tail_mass >= 1)).any()
                or not (self.top_ids[:, 0] == self.tokens[self.prompt_len:]).all()
                or (np.diff(np.sort(self.top_ids, axis=1).astype('int64'), axis=1) == 0).any()):
            raise ValueError(f'invalid trace {self.seq_id}')
        if self.taps.dtype == np.int8:
            if (self.tap_scale is None or self.tap_scale.shape != self.taps.shape[-2:]
                    or not np.isfinite(self.tap_scale).all() or (self.tap_scale <= 0).any()):
                raise ValueError('invalid per-tap/channel int8 calibration')
        elif self.tap_scale is not None or not np.isfinite(self.taps).all():
            raise ValueError('invalid float16 taps')
        if self.native_first_draft is not None:
            ids = self.native_first_draft
            if ids.ndim != 1 or ids.dtype.kind not in 'iu' or not 1 <= ids.size <= 15 or (ids < 0).any():
                raise ValueError('invalid native first-draft evidence')
        if config is not None and (self.taps.shape[1:] != (len(config.tap_layers), config.hidden)
                                   or self.tokens.max() >= config.vocab or self.top_ids.max() >= config.vocab
                                   or (self.native_first_draft is not None and
                                       (self.native_first_draft.max() >= config.vocab or len(self.native_first_draft) >= config.max_block))):
            raise ValueError('trace incompatible with assistant config')
        return self

    def tap_tensor(self, start, end, device):
        data = torch.from_numpy(self.taps[start:end]).to(device)
        return data if self.tap_scale is None else data.float() * torch.from_numpy(self.tap_scale).to(device)

    def save(self, path, *, compress=True):
        self.validate()
        data = {k: v for k, v in vars(self).items() if v is not None}
        data['magic'] = MAGIC
        save = np.savez_compressed if compress else np.savez
        with Path(path).open('wb') as f:
            save(f, **data)

    @classmethod
    def load(cls, path, config=None):
        with np.load(path, allow_pickle=False) as data:
            if data['magic'].item() != MAGIC:
                raise ValueError('not a G15T0001 bundle')
            kwargs = {k: data[k] for k in data.files if k != 'magic'}
        for k in ('seq_id', 'split', 'prompt_len'):
            kwargs[k] = kwargs[k].item()
        return cls(**kwargs).validate(config)


def calibrate_taps(taps):
    scale = np.maximum(np.max(np.abs(taps), axis=0) / 127, 1e-12).astype('float32')
    return np.clip(np.rint(taps / scale), -127, 127).astype('int8'), scale


def trace_forward(model, seq, anchor, lm_head, embedding=None, block_size=8):
    device = model.fc.weight_packed.device
    if embedding is None:
        embedding = lm_head.embedding
    start = max(0, anchor - model.config.window + 1)
    tokens = torch.from_numpy(seq.tokens.astype('int64')).to(device)
    logits, gate = model(tokens[anchor:anchor+1], seq.tap_tensor(start, anchor, device)[None], embedding, lm_head,
                         block_size=block_size, anchor_pos=tokens.new_tensor([anchor]))
    return logits, gate, tokens
