import inspect
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import torch._dynamo

torch._dynamo.config.recompile_limit = 16
torch._dynamo.config.cache_size_limit = 32
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.enabled = True


def _detect_sdpa_gqa():
    sdpa = getattr(F, "scaled_dot_product_attention", None)
    if sdpa is None:
        return False
    try:
        sig = inspect.signature(sdpa)
        if "enable_gqa" in sig.parameters:
            return True
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            return False
    except (ValueError, TypeError):
        pass
    try:
        with torch.no_grad():
            q = torch.zeros((1, 2, 2, 8), device="cpu", dtype=torch.float32)
            k = torch.zeros((1, 1, 2, 8), device="cpu", dtype=torch.float32)
            v = torch.zeros((1, 1, 2, 8), device="cpu", dtype=torch.float32)
            sdpa(q, k, v, is_causal=True, enable_gqa=True)
        return True
    except TypeError:
        return False
    except Exception:
        return "enable_gqa" in (getattr(sdpa, "__doc__", None) or "")


_HAS_SDPA_GQA = _detect_sdpa_gqa()


def _str_to_dtype(s):
    if s is None:
        return None
    if isinstance(s, torch.dtype):
        return s
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    return mapping.get(str(s).lower(), None)


def _causal_mask(T_q, T_kv, past_len, device, window_size=None):
    q_pos = torch.arange(past_len, past_len + T_q, device=device)
    k_pos = torch.arange(T_kv, device=device)
    mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
    if window_size is not None:
        win = (q_pos.unsqueeze(1) - k_pos.unsqueeze(0)) <= window_size
        mask = mask & win
    return mask


def _seq_boundary_mask(seq_idx, T_q, T_kv, past_len, device, past_seq_idx=None):
    if seq_idx is None:
        return None
    if past_len == 0:
        if seq_idx.size(1) < T_q or seq_idx.size(1) < T_kv:
            return None
        q_seq = seq_idx[:, :T_q]
        k_seq = seq_idx[:, :T_kv]
    else:
        if past_seq_idx is None or seq_idx.size(1) < T_q:
            return None
        q_seq = seq_idx[:, :T_q]
        k_seq = torch.cat([past_seq_idx, q_seq], dim=1)
        if k_seq.size(1) != T_kv:
            return None
    same = (q_seq.unsqueeze(-1) == k_seq.unsqueeze(-2)) & (q_seq.unsqueeze(-1) >= 0) & (k_seq.unsqueeze(-2) >= 0)
    return same.unsqueeze(1)


def _safe_sdpa(q, k, v, attn_mask, mutate_mask=False):
    if attn_mask.size(-1) == 0:
        return torch.zeros_like(q)
    has_valid = attn_mask.any(dim=-1, keepdim=True)
    safe_mask = attn_mask if mutate_mask else attn_mask.clone()
    safe_mask[..., 0] = safe_mask[..., 0] | (~has_valid.squeeze(-1))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask, is_causal=False)
    return torch.where(has_valid, out, torch.zeros_like(out))


class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000.0):
        super().__init__()
        self.dim = dim
        self.base = float(base)
        if dim > 0:
            inv_freq = 1.0 / (self.base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        else:
            inv_freq = torch.empty(0, dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, pos_ids):
        if self.dim == 0:
            return None, None
        with torch.amp.autocast(device_type=pos_ids.device.type, enabled=False):
            freqs = pos_ids.float().unsqueeze(-1) * self.inv_freq.float().view(1, 1, -1)
            emb = torch.cat([freqs, freqs], dim=-1)
            return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)


class GQAAttention(nn.Module):
    def __init__(self, d_model, num_heads, num_kv_heads, head_dim, window_size=None,
                 rope_theta=10000.0, rope_partial_factor=1.0, use_checkpoint=False):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_groups = num_heads // num_kv_heads
        self.scale = head_dim ** -0.5
        self.window_size = window_size
        self.use_checkpoint = use_checkpoint

        r_dim = int(head_dim * rope_partial_factor)
        r_dim = r_dim - (r_dim % 2)
        self.rotary_dim = max(0, min(r_dim, head_dim))
        self.rotary = RotaryEmbedding(self.rotary_dim, base=rope_theta)

        self.q_proj = nn.Linear(d_model, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * head_dim, bias=False)
        self.out_proj = nn.Linear(num_heads * head_dim, d_model, bias=False)

    @staticmethod
    def _rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat([-x[..., half:], x[..., :half]], dim=-1)

    def _apply_rope(self, x, cos, sin):
        if self.rotary_dim == 0 or cos is None:
            return x
        if self.rotary_dim == self.head_dim:
            x_f = x.float()
            out = x_f * cos + self._rotate_half(x_f) * sin
            return out.to(x.dtype)
        x_rot = x[..., :self.rotary_dim].float()
        x_pass = x[..., self.rotary_dim:]
        x_rot = x_rot * cos + self._rotate_half(x_rot) * sin
        return torch.cat([x_rot.to(x.dtype), x_pass], dim=-1)

    def _expand_kv(self, k, v, B):
        if self.num_groups == 1:
            return k, v
        k_e = k.unsqueeze(2).expand(-1, -1, self.num_groups, -1, -1).reshape(
            B, self.num_heads, -1, self.head_dim)
        v_e = v.unsqueeze(2).expand(-1, -1, self.num_groups, -1, -1).reshape(
            B, self.num_heads, -1, self.head_dim)
        return k_e, v_e

    def _core(self, x, past_kv=None, seq_idx=None, attention_mask=None,
              past_seq_idx=None, q_pos=None, past_kv_pos=None, rope_pos=None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        past_len = past_kv[0].shape[2] if past_kv is not None else 0

        if self.rotary_dim > 0 and T > 0:
            if rope_pos is not None:
                r_pos = rope_pos.clamp(min=0)
            elif q_pos is not None:
                r_pos = q_pos.clamp(min=0)
            else:
                r_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(0)
            cos, sin = self.rotary(r_pos)
            q = self._apply_rope(q, cos, sin)
            k = self._apply_rope(k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_kv = (k, v)
        T_q, T_kv = q.shape[2], k.shape[2]

        fast_causal = (
            past_kv is None
            and seq_idx is None
            and attention_mask is None
            and q_pos is None
            and past_kv_pos is None
            and T_q > 0
            and (self.window_size is None or self.window_size >= T_q - 1)
        )
        if fast_causal:
            if _HAS_SDPA_GQA and self.num_groups > 1:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            else:
                k_e, v_e = self._expand_kv(k, v, B)
                out = F.scaled_dot_product_attention(q, k_e, v_e, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(B, T_q, self.num_heads * self.head_dim)
            return self.out_proj(out), new_kv

        k_e, v_e = self._expand_kv(k, v, B)
        if q_pos is not None or past_kv_pos is not None:
            if q_pos is None:
                q_pos_t = torch.arange(past_len, past_len + T_q, device=x.device).unsqueeze(0).expand(B, T_q)
            else:
                q_pos_t = q_pos
            if past_kv_pos is not None:
                k_pos_t = torch.cat([past_kv_pos, q_pos_t], dim=1)
            elif past_len == 0:
                k_pos_t = q_pos_t
            else:
                past_pos = torch.arange(past_len, device=x.device).unsqueeze(0).expand(B, past_len)
                k_pos_t = torch.cat([past_pos, q_pos_t], dim=1)
            causal = (k_pos_t.unsqueeze(1) >= 0) & (q_pos_t.unsqueeze(2) >= 0) & (k_pos_t.unsqueeze(1) <= q_pos_t.unsqueeze(2))
            if self.window_size is not None:
                causal = causal & ((q_pos_t.unsqueeze(2) - k_pos_t.unsqueeze(1)) <= self.window_size)
            attn_bool = causal.unsqueeze(1)
        else:
            causal = _causal_mask(T_q, T_kv, past_len, x.device, self.window_size)
            attn_bool = causal.unsqueeze(0).unsqueeze(0).expand(B, 1, -1, -1)

        sb = _seq_boundary_mask(seq_idx, T_q, T_kv, past_len, x.device, past_seq_idx=past_seq_idx)
        if sb is not None:
            attn_bool = attn_bool & sb
        if attention_mask is not None:
            if attention_mask.size(1) >= T_kv:
                attn_bool = attn_bool & attention_mask[:, None, None, :T_kv].bool()
            elif past_len > 0 and attention_mask.size(1) == T_q:
                past_ok = torch.ones(B, past_len, dtype=torch.bool, device=x.device)
                if past_kv_pos is not None:
                    past_ok = past_kv_pos >= 0
                full_am = torch.cat([past_ok, attention_mask[:, :T_q].bool()], dim=1)
                attn_bool = attn_bool & full_am[:, None, None, :]

        out = _safe_sdpa(q, k_e, v_e, attn_bool, mutate_mask=True)
        out = out.transpose(1, 2).contiguous().view(B, T_q, self.num_heads * self.head_dim)
        return self.out_proj(out), new_kv

    def forward(self, x, past_kv=None, seq_idx=None, attention_mask=None,
                past_seq_idx=None, q_pos=None, past_kv_pos=None, rope_pos=None):
        if self.use_checkpoint and self.training and torch.is_grad_enabled() and past_kv is None and x.requires_grad:
            def _fn(inp):
                return self._core(inp, None, seq_idx, attention_mask, None, q_pos, None, rope_pos=rope_pos)[0]
            return checkpoint(_fn, x, use_reentrant=True), None
        return self._core(x, past_kv=past_kv, seq_idx=seq_idx, attention_mask=attention_mask,
                          past_seq_idx=past_seq_idx, q_pos=q_pos, past_kv_pos=past_kv_pos,
                          rope_pos=rope_pos)


class RMSNormGated(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x, z):
        x_f = x.float()
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = (x_f * inv_rms) * self.weight.float()
        out = normed * F.silu(z.float())
        return out.to(x.dtype)


class GatedDeltaNet(nn.Module):
    def __init__(self, d_model, num_k_heads=8, num_v_heads=8, head_dim=64,
                 conv_size=4, chunk_size=64, state_dtype="float32", use_checkpoint=False):
        super().__init__()
        if num_v_heads % num_k_heads != 0:
            raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})")
        self.d_model = d_model
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.num_groups = num_v_heads // num_k_heads
        self.head_dim = head_dim
        self.key_dim = num_k_heads * head_dim
        self.val_dim = num_v_heads * head_dim
        self.qkv_dim = self.key_dim * 2 + self.val_dim
        self.conv_size = conv_size
        self.chunk_size = chunk_size
        self.state_dtype = _str_to_dtype(state_dtype) or torch.float32
        self.use_checkpoint = use_checkpoint

        self.qkv_proj = nn.Linear(d_model, self.qkv_dim, bias=False)
        self.z_proj = nn.Linear(d_model, self.val_dim, bias=False)
        self.a_proj = nn.Linear(d_model, num_v_heads, bias=False)
        self.b_proj = nn.Linear(d_model, num_v_heads, bias=False)

        if conv_size > 1:
            self.conv1d = nn.Conv1d(
                self.qkv_dim, self.qkv_dim, kernel_size=conv_size,
                groups=self.qkv_dim, padding=0, bias=False,
            )
        else:
            self.conv1d = None

        self.A_log = nn.Parameter(torch.log(torch.empty(num_v_heads).uniform_(1.0, 16.0)))
        self.dt_bias = nn.Parameter(torch.ones(num_v_heads))
        self.o_norm = RMSNormGated(head_dim)
        self.out_proj = nn.Linear(self.val_dim, d_model, bias=False)

    @staticmethod
    def _l2norm(x, eps=1e-6):
        return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)

    def _run_conv_with_seq(self, qkv, seq_ids):
        _, T, C = qkv.shape
        k = self.conv_size
        if k <= 1 or self.conv1d is None:
            valid = (seq_ids >= 0).unsqueeze(-1).to(qkv.dtype)
            return F.silu(qkv) * valid
        q_seq = seq_ids[:, :T].to(torch.int32)
        qkv_pad = F.pad(qkv, (0, 0, k - 1, 0))
        tap_seq = F.pad(q_seq, (k - 1, 0), value=-1)
        weight = self.conv1d.weight[:, 0, :].to(qkv.dtype)
        out = torch.zeros_like(qkv)
        for j in range(k):
            tap = qkv_pad[:, j:j + T, :]
            k_seq = tap_seq[:, j:j + T]
            m = (q_seq == k_seq) & (k_seq >= 0)
            out = out + tap * weight[:, j].view(1, 1, C) * m.unsqueeze(-1).to(qkv.dtype)
        return F.silu(out) * (q_seq >= 0).unsqueeze(-1).to(qkv.dtype)

    def _chunk_gated_delta_rule(self, q, k, v, g, beta, seq_ids=None, initial_state=None, init_seq_id=None):
        B, H, T, D = q.shape
        device = q.device
        S = (
            initial_state.float().clone()
            if initial_state is not None
            else torch.zeros(B, H, D, D, device=device, dtype=torch.float32)
        )
        cur_seq = (
            init_seq_id.clone()
            if init_seq_id is not None
            else (torch.full((B,), -1, device=device, dtype=torch.int32) if seq_ids is not None else None)
        )
        if T == 0:
            return torch.zeros(B, H, 0, D, device=device, dtype=torch.float32), S, cur_seq

        if seq_ids is not None:
            seq_ids = seq_ids[:, :T].to(torch.int32)
            v_mask = (seq_ids >= 0).unsqueeze(1).to(torch.float32)
            q = q * v_mask.unsqueeze(-1)
            k = k * v_mask.unsqueeze(-1)
            v = v * v_mask.unsqueeze(-1)
            g = g * v_mask
            beta = beta * v_mask

        if T == 1:
            if seq_ids is not None:
                q_s = seq_ids[:, 0]
                v1 = q_s >= 0
                same = (q_s == cur_seq) & v1
                S_eff = torch.where(same.view(B, 1, 1, 1), S, torch.zeros_like(S))
            else:
                v1 = None
                S_eff = S
            alpha = g[:, :, 0].exp()[:, :, None, None]
            S_dec = S_eff * alpha
            k0 = k[:, :, 0, :]
            v0 = v[:, :, 0, :]
            q0 = q[:, :, 0, :]
            b0 = beta[:, :, 0, None]
            pred = torch.einsum("bhkd,bhk->bhd", S_dec, k0)
            delta = (v0 - pred) * b0
            S_new = S_dec + k0.unsqueeze(-1) * delta.unsqueeze(-2)
            out0 = torch.einsum("bhkd,bhk->bhd", S_new, q0)
            if v1 is not None:
                S_new = torch.where(v1.view(B, 1, 1, 1), S_new, S)
                out0 = out0 * v1.view(B, 1, 1).to(torch.float32)
                cur_seq = torch.where(v1, seq_ids[:, 0], cur_seq)
            return out0.unsqueeze(2), S_new, cur_seq

        C = self.chunk_size
        pad_len = (C - T % C) % C
        if pad_len > 0:
            q = F.pad(q, (0, 0, 0, pad_len))
            k = F.pad(k, (0, 0, 0, pad_len))
            v = F.pad(v, (0, 0, 0, pad_len))
            g = F.pad(g, (0, pad_len), value=0.0)
            beta = F.pad(beta, (0, pad_len), value=0.0)
            if seq_ids is not None:
                seq_ids = F.pad(seq_ids, (0, pad_len), value=-1)

        T_pad = T + pad_len
        NC = T_pad // C
        q_c = q.view(B, H, NC, C, D)
        k_c = k.view(B, H, NC, C, D)
        v_c = v.view(B, H, NC, C, D)
        g_c = g.view(B, H, NC, C)
        beta_c = beta.view(B, H, NC, C)

        g_cum = g_c.cumsum(dim=-1)
        causal_mask = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool))
        strict_lower = torch.tril(torch.ones(C, C, device=device, dtype=torch.bool), diagonal=-1)
        g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)

        decay_strict = g_diff.masked_fill(~strict_lower, 0.0).exp() * strict_lower.to(torch.float32)
        decay_causal = g_diff.masked_fill(~causal_mask, 0.0).exp() * causal_mask.to(torch.float32)

        kk = torch.matmul(k_c, k_c.transpose(-1, -2))
        L = kk * decay_strict * beta_c.unsqueeze(-1)

        qk = torch.matmul(q_c, k_c.transpose(-1, -2))
        qk_causal = qk * decay_causal

        if seq_ids is not None:
            seq_c = seq_ids.view(B, NC, C)
            valid_seq_c = seq_c >= 0
            same_seq = (seq_c.unsqueeze(-1) == seq_c.unsqueeze(-2)) & valid_seq_c.unsqueeze(-1) & valid_seq_c.unsqueeze(-2)
            same_seq_f = same_seq.unsqueeze(1).to(torch.float32)
            L = L * same_seq_f
            qk_causal = qk_causal * same_seq_f
            pos_c = torch.arange(C, device=device).unsqueeze(0).expand(B, C)
            b_all = torch.arange(B, device=device)

        A = torch.eye(C, device=device, dtype=torch.float32) + L
        alpha_tilde = g_cum.exp()
        k_beta_alpha = k_c * (beta_c * alpha_tilde).unsqueeze(-1)
        v_beta = v_c * beta_c.unsqueeze(-1)
        rhs = torch.cat([k_beta_alpha, v_beta], dim=-1)
        solved = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)
        W_mat = solved[..., :D]
        U_mat = solved[..., D:]

        out_chunks = []
        for c_idx in range(NC):
            w_i = W_mat[:, :, c_idx]
            u_i = U_mat[:, :, c_idx]
            q_i = q_c[:, :, c_idx]
            k_i = k_c[:, :, c_idx]
            a_i = alpha_tilde[:, :, c_idx]
            g_c_i = g_cum[:, :, c_idx]
            qk_i = qk_causal[:, :, c_idx]

            if seq_ids is not None:
                sc = seq_c[:, c_idx]
                vc = valid_seq_c[:, c_idx]
                same_enter = (sc == cur_seq.unsqueeze(-1)) & vc & (cur_seq.unsqueeze(-1) >= 0)
                same_enter_f = same_enter[:, None, :, None].to(torch.float32)
                delta_i = u_i - torch.matmul(w_i * same_enter_f, S)
                o_i = torch.matmul(q_i * a_i.unsqueeze(-1) * same_enter_f, S) + torch.matmul(qk_i, delta_i)

                has_v = vc.any(dim=1)
                last_pos = torch.where(vc, pos_c, torch.zeros_like(pos_c)).max(dim=1).values
                exit_seq = torch.where(has_v, sc[b_all, last_pos], cur_seq)
                keep_prev = ((exit_seq == cur_seq) & (exit_seq >= 0)) | (~has_v)
                g_end = g_c_i[:, :, -1]
                exit_decay = torch.where(keep_prev[:, None], g_end.exp(), torch.zeros_like(g_end))
                is_exit_tok = ((sc == exit_seq.unsqueeze(-1)) & vc)[:, None, :, None].to(torch.float32)
                k_dec = k_i * (g_end.unsqueeze(-1) - g_c_i).exp().unsqueeze(-1) * is_exit_tok
                S = S * exit_decay[:, :, None, None] + torch.matmul(k_dec.transpose(-1, -2), delta_i)
                cur_seq = exit_seq
            else:
                delta_i = u_i - torch.matmul(w_i, S)
                o_i = torch.matmul(q_i * a_i.unsqueeze(-1), S) + torch.matmul(qk_i, delta_i)
                g_end = g_c_i[:, :, -1]
                k_dec = k_i * (g_end.unsqueeze(-1) - g_c_i).exp().unsqueeze(-1)
                S = S * g_end.exp()[:, :, None, None] + torch.matmul(k_dec.transpose(-1, -2), delta_i)
            out_chunks.append(o_i)

        out = torch.cat(out_chunks, dim=2)[:, :, :T, :]
        return out, S, cur_seq

    def _core(self, x, state=None, seq_idx=None, attention_mask=None, return_state=False, compact_needed=None):
        B, T, D = x.shape
        k_conv = self.conv_size
        if T == 0:
            out = torch.zeros_like(x)
            if not return_state:
                return out, None
            if state is not None:
                return out, state
            c_st = torch.zeros(B, max(k_conv - 1, 0), self.qkv_dim, device=x.device, dtype=x.dtype)
            r_st = torch.zeros(B, self.num_v_heads, self.head_dim, self.head_dim, device=x.device, dtype=self.state_dtype)
            c_sq = torch.full((B, max(k_conv - 1, 0)), -1, device=x.device, dtype=torch.int32) if seq_idx is not None else None
            s_sq = torch.full((B,), -1, device=x.device, dtype=torch.int32) if seq_idx is not None else None
            return out, (c_st, r_st, c_sq, s_sq)

        is_decode = state is not None
        if attention_mask is not None:
            if attention_mask.size(1) < T:
                raise ValueError(f"attention_mask length {attention_mask.size(1)} < input length {T}")
            am_cur = attention_mask[:, -T:].bool() if is_decode else attention_mask[:, :T].bool()
        else:
            am_cur = None
        seq_cur = seq_idx[:, :T].to(torch.int32) if seq_idx is not None else None

        if is_decode and T == 1:
            conv_state, recurrent_state, conv_seq_state, ssm_seq_id = state
            valid_1 = am_cur[:, 0] if am_cur is not None else None
            if seq_cur is not None:
                vs1 = seq_cur[:, 0] >= 0
                valid_1 = vs1 if valid_1 is None else (valid_1 & vs1)
            if valid_1 is not None and not valid_1.any().item():
                return torch.zeros_like(x), (state if return_state else None)

            qkv = self.qkv_proj(x)
            z = self.z_proj(x)
            a_raw = self.a_proj(x)
            b_raw = self.b_proj(x)

            if k_conv > 1 and self.conv1d is not None:
                cat_x = torch.cat([conv_state, qkv], dim=1)
                if conv_seq_state is not None and seq_cur is not None:
                    q_s = seq_cur[:, :1]
                    tap_s = torch.cat([conv_seq_state, q_s], dim=1)
                    m = (tap_s == q_s) & (tap_s >= 0)
                    conv_in = cat_x * m.unsqueeze(-1).to(cat_x.dtype)
                    new_seq_cand = tap_s[:, -(k_conv - 1):].detach()
                    new_conv_seq = torch.where(valid_1.unsqueeze(1), new_seq_cand, conv_seq_state) if valid_1 is not None else new_seq_cand
                else:
                    conv_in = cat_x
                    new_conv_seq = conv_seq_state
                w_c = self.conv1d.weight[:, 0, :].transpose(0, 1).unsqueeze(0).to(conv_in.dtype)
                qkv_conv = F.silu((conv_in * w_c).sum(dim=1, keepdim=True))
                new_conv_cand = cat_x[:, -(k_conv - 1):, :].detach()
                new_conv = torch.where(valid_1.view(B, 1, 1), new_conv_cand, conv_state) if valid_1 is not None else new_conv_cand
            else:
                qkv_conv = F.silu(qkv)
                new_conv = conv_state
                new_conv_seq = conv_seq_state

            q, k, v = torch.split(qkv_conv, [self.key_dim, self.key_dim, self.val_dim], dim=-1)
            q = q.view(B, self.num_k_heads, self.head_dim)
            k = k.view(B, self.num_k_heads, self.head_dim)
            v = v.view(B, self.num_v_heads, self.head_dim)
            if self.num_groups > 1:
                q = q.repeat_interleave(self.num_groups, dim=1)
                k = k.repeat_interleave(self.num_groups, dim=1)

            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                q_f = self._l2norm(q.float()) * (self.head_dim ** -0.5)
                k_f = self._l2norm(k.float())
                v_f = v.float()
                g_f = -self.A_log.float().exp().view(1, -1) * F.softplus(
                    a_raw[:, 0, :].float() + self.dt_bias.float().view(1, -1)
                )
                beta_f = torch.sigmoid(b_raw[:, 0, :].float())

                if ssm_seq_id is not None and seq_cur is not None:
                    q_s1 = seq_cur[:, 0]
                    same_ssm = (q_s1 == ssm_seq_id) & (q_s1 >= 0)
                    S_prev = torch.where(same_ssm.view(B, 1, 1, 1), recurrent_state.float(), torch.zeros_like(recurrent_state, dtype=torch.float32))
                    new_ssm_seq = torch.where(valid_1, q_s1, ssm_seq_id) if valid_1 is not None else q_s1
                else:
                    S_prev = recurrent_state.float()
                    new_ssm_seq = ssm_seq_id

                alpha = g_f.exp()[:, :, None, None]
                S_dec = S_prev * alpha
                pred = torch.einsum("bhkd,bhk->bhd", S_dec, k_f)
                delta = (v_f - pred) * beta_f.unsqueeze(-1)
                S_next = S_dec + k_f.unsqueeze(-1) * delta.unsqueeze(-2)
                out_core = torch.einsum("bhkd,bhk->bhd", S_next, q_f)

                if valid_1 is not None:
                    S_next = torch.where(valid_1.view(B, 1, 1, 1), S_next, recurrent_state.float())
                    out_core = out_core * valid_1.view(B, 1, 1).to(torch.float32)

            out_normed = self.o_norm(
                out_core.unsqueeze(1).to(x.dtype),
                z.view(B, 1, self.num_v_heads, self.head_dim),
            )
            out = self.out_proj(out_normed.reshape(B, 1, self.val_dim))
            if valid_1 is not None:
                out = out * valid_1.view(B, 1, 1).to(out.dtype)
            new_state = (new_conv, S_next.to(self.state_dtype).detach(), new_conv_seq, new_ssm_seq) if return_state else None
            return out, new_state

        valid = am_cur
        if seq_cur is not None:
            vs = seq_cur >= 0
            valid = vs if valid is None else (valid & vs)

        if compact_needed is None:
            need_compact = (valid is not None) and (not valid.all().item())
        else:
            need_compact = bool(compact_needed) and (valid is not None)

        if need_compact:
            real_pos = valid.long().cumsum(dim=1) - 1
            pos_safe = torch.where(valid, real_pos, torch.full_like(real_pos, T))
            x_masked = x * valid.unsqueeze(-1).to(x.dtype)
            x_in = torch.zeros(B, T + 1, D, device=x.device, dtype=x.dtype).scatter(
                1, pos_safe.unsqueeze(-1).expand(-1, -1, D), x_masked)[:, :T, :]
            if seq_cur is not None:
                seq_src = torch.where(valid, seq_cur, torch.full_like(seq_cur, -1))
                seq_in = torch.full((B, T + 1), -1, device=x.device, dtype=torch.int32).scatter(
                    1, pos_safe, seq_src)[:, :T]
            else:
                lengths = valid.long().sum(dim=1)
                valid_comp = torch.arange(T, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
                seq_in = torch.where(valid_comp, torch.zeros_like(valid_comp, dtype=torch.int32),
                                     torch.full_like(valid_comp, -1, dtype=torch.int32))
        else:
            x_in = x
            seq_in = seq_cur

        qkv = self.qkv_proj(x_in)
        z = self.z_proj(x_in)
        a_raw = self.a_proj(x_in)
        b_raw = self.b_proj(x_in)

        if seq_in is not None:
            qkv_conv = self._run_conv_with_seq(qkv, seq_in)
        elif k_conv > 1 and self.conv1d is not None:
            qkv_pad = F.pad(qkv.transpose(1, 2), (k_conv - 1, 0))
            qkv_conv = F.silu(self.conv1d(qkv_pad)[:, :, :T].transpose(1, 2))
        else:
            qkv_conv = F.silu(qkv)

        q, k, v = torch.split(qkv_conv, [self.key_dim, self.key_dim, self.val_dim], dim=-1)
        q = q.view(B, T, self.num_k_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_k_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_v_heads, self.head_dim).transpose(1, 2)
        if self.num_groups > 1:
            q = q.repeat_interleave(self.num_groups, dim=1)
            k = k.repeat_interleave(self.num_groups, dim=1)

        init_s = state[1] if state is not None else None
        init_seq = state[3] if state is not None else None

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q_f = self._l2norm(q.float()) * (self.head_dim ** -0.5)
            k_f = self._l2norm(k.float())
            v_f = v.float()
            g_f = -self.A_log.float().exp().view(1, -1, 1) * F.softplus(
                a_raw.transpose(1, 2).float() + self.dt_bias.float().view(1, -1, 1)
            )
            beta_f = torch.sigmoid(b_raw.transpose(1, 2).float())
            out_core, S_final, seq_final = self._chunk_gated_delta_rule(
                q_f, k_f, v_f, g_f, beta_f, seq_ids=seq_in,
                initial_state=init_s, init_seq_id=init_seq,
            )

        out_normed = self.o_norm(
            out_core.transpose(1, 2).to(x.dtype),
            z.view(B, T, self.num_v_heads, self.head_dim),
        )
        out_in = self.out_proj(out_normed.reshape(B, T, self.val_dim))

        if need_compact:
            out = F.pad(out_in, (0, 0, 0, 1)).gather(1, pos_safe.unsqueeze(-1).expand(-1, -1, D))
            out = out * valid.unsqueeze(-1).to(out.dtype)
        elif valid is not None:
            out = out_in * valid.unsqueeze(-1).to(out_in.dtype)
        else:
            out = out_in

        new_state = None
        if return_state:
            c_len = max(k_conv - 1, 0)
            if c_len == 0:
                new_conv = qkv[:, :0, :].detach()
                new_conv_seq = seq_in[:, :0].detach() if seq_in is not None else None
            elif need_compact:
                lengths = valid.long().sum(dim=1)
                offs = lengths.unsqueeze(1) - c_len + torch.arange(c_len, device=x.device).unsqueeze(0)
                valid_c = offs >= 0
                idx_c = offs.clamp(min=0, max=max(T - 1, 0))
                new_conv = qkv.gather(1, idx_c.unsqueeze(-1).expand(-1, -1, self.qkv_dim)).detach()
                new_conv = new_conv * valid_c.unsqueeze(-1).to(new_conv.dtype)
                if seq_in is not None:
                    new_conv_seq = torch.where(valid_c, seq_in.gather(1, idx_c).detach(),
                                               torch.full((B, c_len), -1, device=x.device, dtype=torch.int32))
                else:
                    new_conv_seq = None
            else:
                if T >= c_len:
                    new_conv = qkv[:, -c_len:, :].detach()
                    new_conv_seq = seq_in[:, -c_len:].detach() if seq_in is not None else None
                else:
                    pad_c = torch.zeros(B, c_len - T, self.qkv_dim, device=x.device, dtype=qkv.dtype)
                    new_conv = torch.cat([pad_c, qkv.detach()], dim=1)
                    if seq_in is not None:
                        pad_s = torch.full((B, c_len - T), -1, device=x.device, dtype=torch.int32)
                        new_conv_seq = torch.cat([pad_s, seq_in.detach()], dim=1)
                    else:
                        new_conv_seq = None
            new_state = (new_conv, S_final.to(self.state_dtype).detach(), new_conv_seq, seq_final)
        return out, new_state

    def forward(self, x, state=None, seq_idx=None, attention_mask=None, return_state=False, compact_needed=None):
        if self.use_checkpoint and self.training and torch.is_grad_enabled() and state is None and not return_state and x.requires_grad:
            def _fn(inp):
                return self._core(inp, None, seq_idx, attention_mask, False, compact_needed=compact_needed)[0]
            return checkpoint(_fn, x, use_reentrant=True), None
        return self._core(x, state=state, seq_idx=seq_idx, attention_mask=attention_mask,
                          return_state=return_state, compact_needed=compact_needed)


class Engram(nn.Module):
    def __init__(self, d_model=512, num_heads=4, table_size=50000, mem_dim=64, max_ngram=3):
        super().__init__()
        self.num_heads = num_heads
        self.mem_dim = mem_dim
        self.max_ngram = max_ngram
        self.tables = nn.ModuleDict()
        for n in range(2, max_ngram + 1):
            for h in range(num_heads):
                prime_size = self._next_prime(table_size + h * 997 + n * 7919)
                self.tables[f"n{n}_h{h}"] = nn.Embedding(prime_size, mem_dim)
        self.mem_proj = nn.Linear(mem_dim, d_model)
        self.gate = nn.Linear(d_model + d_model, 1)

    def _next_prime(self, n):
        def is_prime(x):
            if x < 2:
                return False
            for i in range(2, int(x ** 0.5) + 1):
                if x % i == 0:
                    return False
            return True
        while not is_prime(n):
            n += 1
        return n

    def _poly_hash(self, ngram_ids, table_size):
        base = 31
        ids = ngram_ids.long()
        h = torch.zeros_like(ids[..., 0])
        for i in range(ids.size(-1)):
            h = (h * base + ids[..., i]) % table_size
        return h

    def forward(self, x, input_ids, T_out=None, seq_idx=None, attention_mask=None, is_decode=False):
        B, T_in, _ = x.shape
        T_out = T_out if T_out is not None else T_in
        T_ng = input_ids.shape[1]
        use_compact = (not is_decode) and (attention_mask is not None) and (T_ng > 0)
        if use_compact:
            am_bool = attention_mask[:, :T_ng].bool()
            real_pos = am_bool.long().cumsum(dim=1) - 1
            pos_safe = torch.where(am_bool, real_pos, torch.full_like(real_pos, T_ng))
            ids_eff = torch.full((B, T_ng + 1), -1, device=input_ids.device, dtype=input_ids.dtype).scatter(
                1, pos_safe, input_ids)[:, :T_ng]
            seq_eff = (
                torch.full((B, T_ng + 1), -1, device=seq_idx.device, dtype=seq_idx.dtype).scatter(
                    1, pos_safe, seq_idx[:, :T_ng])[:, :T_ng]
                if seq_idx is not None else None
            )
            T_work = T_ng
        else:
            ids_eff = input_ids
            seq_eff = seq_idx
            T_work = T_out

        mem = torch.zeros(B, T_work, self.mem_dim, device=x.device, dtype=torch.float32)
        cnt = torch.zeros(B, T_work, 1, device=x.device, dtype=torch.float32)
        for n in range(2, self.max_ngram + 1):
            if T_ng < n:
                continue
            if is_decode:
                ngrams = ids_eff[:, -n:].unsqueeze(1)
                valid_dec = (ngrams >= 0).all(dim=-1)
                ngrams_safe = ngrams.clamp(min=0)
            else:
                ngrams = torch.stack([ids_eff[:, i:T_ng - n + 1 + i] for i in range(n)], dim=-1)
                ngrams_safe = ngrams.clamp(min=0)
                if seq_eff is not None or use_compact:
                    valid = (ngrams >= 0).all(dim=-1)
                    if seq_eff is not None:
                        ref = seq_eff[:, :T_ng - n + 1]
                        for i in range(n):
                            s_i = seq_eff[:, i:T_ng - n + 1 + i]
                            valid = valid & (s_i == ref) & (s_i >= 0)
                else:
                    valid = None
            for h in range(self.num_heads):
                table = self.tables[f"n{n}_h{h}"]
                hv = self._poly_hash(ngrams_safe, table.num_embeddings)
                if is_decode:
                    emb = table(hv).float()
                    v_f = valid_dec.to(torch.float32).unsqueeze(-1)
                    mem[:, -1:, :] += emb * v_f
                    cnt[:, -1:, :] += v_f
                else:
                    emb = table(hv).float()
                    if valid is not None:
                        v_f = valid.to(torch.float32).unsqueeze(-1)
                        mem[:, n - 1:, :] += emb * v_f
                        cnt[:, n - 1:, :] += v_f
                    else:
                        mem[:, n - 1:, :] += emb
                        cnt[:, n - 1:, :] += 1.0
        mem = mem / cnt.clamp(min=1.0)
        if use_compact:
            mem = F.pad(mem, (0, 0, 0, 1)).gather(
                1, pos_safe[:, :T_out].unsqueeze(-1).expand(-1, -1, self.mem_dim))
        mem = mem.to(x.dtype)
        mem = self.mem_proj(mem)
        gate = torch.sigmoid(self.gate(torch.cat([x, mem], dim=-1)))
        return x + gate * mem


class HybridMoELayer(nn.Module):
    def __init__(self, d_model=512, num_t1=3, t2_rank=32, num_t2_heads=4,
                 num_prototypes=8, use_checkpoint=False, config=None):
        super().__init__()
        self.num_t1 = num_t1
        self.num_t2_heads = num_t2_heads
        self.head_rank = t2_rank // num_t2_heads
        self.use_checkpoint = use_checkpoint
        self.t1_experts = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(num_t1)])
        self.t1_router = nn.Linear(d_model, num_t1, bias=False)
        self.hyper_a_all = nn.Linear(d_model, num_t2_heads * d_model * self.head_rank)
        self.hyper_b_all = nn.Linear(d_model, num_t2_heads * self.head_rank * d_model)
        self.shared_expert = nn.Linear(d_model, d_model, bias=False)
        self.G = nn.Parameter(torch.randn(num_prototypes, d_model) * 0.02)
        self.conv_query = nn.Linear(d_model, d_model, bias=False)
        self.conv_key = nn.Linear(d_model, d_model, bias=False)
        self.conv_value = nn.Linear(d_model, d_model, bias=False)
        self.conv_gate = nn.Linear(d_model, 1)
        self.conv_scale = math.sqrt(d_model)
        self.alpha = nn.Parameter(torch.full((1,), config.rezero_alpha_init if config else 1.0))
        self.gamma = nn.Parameter(torch.full((d_model,), config.layerscale_gamma_init if config else 1.0))

    @torch._dynamo.disable
    def _forward(self, h):
        B, T, D = h.shape
        t1_outs = torch.stack([e(h) for e in self.t1_experts], dim=2)
        t1_logits = self.t1_router(h)
        t1_w = F.softmax(t1_logits, dim=-1).unsqueeze(-1)
        out_t1 = (t1_outs * t1_w).sum(dim=2)
        A_all = self.hyper_a_all(h).view(B, T, self.num_t2_heads, D, self.head_rank)
        B_all = self.hyper_b_all(h).view(B, T, self.num_t2_heads, self.head_rank, D)
        inter = torch.einsum("btd,bthdr->bthr", h, A_all)
        inter = F.gelu(inter)
        head_outs = torch.einsum("bthr,bthrd->bthd", inter, B_all)
        out_t2 = head_outs.sum(dim=2)
        cur = (out_t1 + out_t2 + self.shared_expert(h)) * self.gamma
        q = self.conv_query(cur)
        k = self.conv_key(self.G)
        v = self.conv_value(self.G)
        attn_logits = (q @ k.t()) / self.conv_scale
        attn = torch.softmax(attn_logits, dim=-1)
        conv = attn @ v
        gate_conv = torch.sigmoid(self.conv_gate(cur))
        return self.alpha * (cur + gate_conv * conv)

    def forward(self, h):
        if self.use_checkpoint and self.training and torch.is_grad_enabled() and h.requires_grad:
            return checkpoint(self._forward, h, use_reentrant=True)
        return self._forward(h)


class LiquidCfCLayer(nn.Module):
    def __init__(self, d_model=512, hidden_dim=None, use_checkpoint=False, config=None):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        if hidden_dim is None:
            hidden_dim = d_model * (getattr(config, "ffn_expansion", 4) if config else 4)
        self.backbone = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model * 3),
        )
        self.w_tau = nn.Parameter(torch.full((d_model,), 1.0))
        self.alpha = nn.Parameter(torch.full((1,), config.rezero_alpha_init if config else 1.0))
        self.gamma = nn.Parameter(torch.full((d_model,), config.layerscale_gamma_init if config else 1.0))

    def _forward(self, x, t):
        B, T, D = x.shape
        fgh = self.backbone(x).view(B, T, 3, D)
        f, g, h = fgh[:, :, 0], fgh[:, :, 1], fgh[:, :, 2]
        decay = F.softplus(self.w_tau) * torch.sigmoid(f)
        gate = torch.exp(-decay * t)
        out = (gate * g + (1 - gate) * h) * self.gamma
        return self.alpha * out

    def forward(self, x, t=1.0):
        if self.use_checkpoint and self.training and torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(self._forward, x, t, use_reentrant=True)
        return self._forward(x, t)


class MultiDimLayer(nn.Module):
    def __init__(self, d_model=512, base_dim=None, curvature=1.0, use_checkpoint=False, config=None):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        if base_dim is None:
            base_dim = d_model * (getattr(config, "ffn_expansion", 4) if config else 4)
        mid_dim = max(d_model, base_dim // 2)
        self.base_dim = base_dim
        self.c = curvature
        self.sqrt_c = curvature ** 0.5
        self.eps = 1e-7
        self.euclid = nn.Sequential(nn.Linear(d_model, mid_dim), nn.GELU(), nn.Linear(mid_dim, base_dim))
        self.hyper = nn.Sequential(nn.Linear(d_model, mid_dim), nn.GELU(), nn.Linear(mid_dim, base_dim))
        self.sph = nn.Sequential(nn.Linear(d_model, mid_dim), nn.GELU(), nn.Linear(mid_dim, base_dim))
        self.to_ball = nn.Linear(d_model, base_dim)
        self.from_ball = nn.Linear(base_dim, d_model, bias=False)
        self.hyper_shift_raw = nn.Parameter(torch.zeros(base_dim))
        self.t_embed = nn.Embedding(32, 16)
        self.gate = nn.Sequential(
            nn.Linear(base_dim * 3 + 16, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, 3),
            nn.Softmax(dim=-1),
        )
        self.out_proj = nn.Linear(base_dim * 3, d_model)
        self.alpha = nn.Parameter(torch.full((1,), config.rezero_alpha_init if config else 1.0))
        self.gamma = nn.Parameter(torch.full((d_model,), config.layerscale_gamma_init if config else 1.0))

    def _safe_norm(self, v):
        return (v * v).sum(dim=-1, keepdim=True).clamp(min=self.eps * self.eps).sqrt()

    def _project_to_ball(self, v, max_norm=0.95):
        limit = max_norm / self.sqrt_c
        n = self._safe_norm(v)
        scale = torch.clamp(limit / n, max=1.0)
        return v * scale

    def _exp_0(self, v):
        n = self._safe_norm(v)
        scale = torch.tanh(self.sqrt_c * n) / (self.sqrt_c * n)
        return v * scale

    def _log_0(self, y):
        n = self._safe_norm(y)
        n_safe = n.clamp(min=self.eps, max=1.0 / self.sqrt_c - 1e-4)
        scale = torch.atanh(self.sqrt_c * n_safe) / (self.sqrt_c * n_safe)
        return y * scale

    def _mobius_add(self, x, y):
        c = self.c
        x2 = (x * x).sum(-1, keepdim=True).clamp(max=1.0 / c - 1e-4)
        y2 = (y * y).sum(-1, keepdim=True).clamp(max=1.0 / c - 1e-4)
        xy = (x * y).sum(-1, keepdim=True)
        num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
        den = (1 + 2 * c * xy + c * c * x2 * y2).clamp(min=self.eps)
        return self._project_to_ball(num / den)

    def _lambda_x(self, x):
        x2 = (x * x).sum(-1, keepdim=True).clamp(max=1.0 / self.c - 1e-4)
        return 2.0 / (1.0 - self.c * x2).clamp(min=self.eps)

    def _exp_x(self, x, v):
        lam = self._lambda_x(x)
        v_norm = self._safe_norm(v)
        scale = torch.tanh(self.sqrt_c * lam * v_norm / 2.0) / (self.sqrt_c * v_norm)
        return self._mobius_add(x, v * scale)

    def _parallel_transport_0_to_x(self, v, x):
        x2 = (x * x).sum(-1, keepdim=True).clamp(max=1.0 / self.c - 1e-4)
        return (1.0 - self.c * x2) * v

    def _forward(self, h, t_idx):
        e_raw = self.euclid(h)
        hyp_delta_raw = self.hyper(h)
        sph_raw = self.sph(h)
        h_ball = self._project_to_ball(self._exp_0(self.to_ball(h).float()))
        h_tan_0 = self._log_0(h_ball)
        hyp_delta = self._exp_0(hyp_delta_raw.float())
        hyper_shift = self._exp_0(self.hyper_shift_raw.float())
        hyp_ball = self._mobius_add(h_ball, hyp_delta)
        hyp_ball = self._mobius_add(hyp_ball, hyper_shift.unsqueeze(0).unsqueeze(0))
        hyp_tan = self._log_0(hyp_ball).to(h.dtype)
        sph = F.normalize(sph_raw.float(), dim=-1).to(h.dtype)
        B, T, _ = h.shape
        if t_idx.dim() == 0:
            t_idx = t_idx.unsqueeze(0)
        if t_idx.numel() == 1:
            t_vec = self.t_embed(t_idx).squeeze(0).unsqueeze(0).unsqueeze(0).expand(B, T, -1)
        elif t_idx.numel() == B:
            t_vec = self.t_embed(t_idx).unsqueeze(1).expand(-1, T, -1)
        else:
            t_vec = self.t_embed(t_idx[:1]).squeeze(0).unsqueeze(0).unsqueeze(0).expand(B, T, -1)
        comb = torch.cat([e_raw, hyp_tan, sph, t_vec], dim=-1)
        gw = self.gate(comb)
        gated = torch.cat([
            e_raw * gw[:, :, 0:1],
            hyp_tan * gw[:, :, 1:2],
            sph * gw[:, :, 2:3],
        ], dim=-1)
        out = self.out_proj(gated) * self.gamma
        delta = self.alpha * out
        delta_ball = self.to_ball(delta).float()
        delta_pt = self._parallel_transport_0_to_x(delta_ball, h_ball)
        h_new_ball = self._exp_x(h_ball, delta_pt)
        h_new_tan = self._log_0(h_new_ball)
        return self.from_ball((h_new_tan - h_tan_0).to(h.dtype))

    def forward(self, h, t_idx=None):
        if t_idx is None:
            t_idx = torch.zeros(1, device=h.device, dtype=torch.long)
        if self.use_checkpoint and self.training and torch.is_grad_enabled() and h.requires_grad:
            return checkpoint(self._forward, h, t_idx, use_reentrant=True)
        return self._forward(h, t_idx)


class HybridBlock(nn.Module):
    def __init__(self, block_idx, d_model, ffn_expansion=4,
                 num_heads=8, num_kv_heads=2, head_dim=64, window_size=512,
                 rope_theta=10000.0, rope_partial_factor=1.0,
                 delta_num_k_heads=8, delta_num_v_heads=8, delta_head_dim=64,
                 delta_conv_size=4, delta_chunk_size=64, delta_state_dtype="float32",
                 use_checkpoint=False, attention_checkpoint=False, config=None):
        super().__init__()
        self.block_idx = block_idx
        self.use_gqa = (block_idx % 4 == 0)
        self.ffn_kind = (block_idx // 4) % 3
        self.register_buffer("t_idx_buf", torch.tensor([block_idx % 32], dtype=torch.long), persistent=False)

        self.mixer_norm = nn.LayerNorm(d_model)
        if self.use_gqa:
            self.mixer = GQAAttention(
                d_model, num_heads, num_kv_heads, head_dim,
                window_size=window_size,
                rope_theta=rope_theta,
                rope_partial_factor=rope_partial_factor,
                use_checkpoint=attention_checkpoint,
            )
        else:
            self.mixer = GatedDeltaNet(
                d_model,
                num_k_heads=delta_num_k_heads,
                num_v_heads=delta_num_v_heads,
                head_dim=delta_head_dim,
                conv_size=delta_conv_size,
                chunk_size=delta_chunk_size,
                state_dtype=delta_state_dtype,
                use_checkpoint=attention_checkpoint,
            )

        self.ffn_norm = nn.LayerNorm(d_model)
        ffn_hidden = d_model * ffn_expansion
        if self.ffn_kind == 0:
            self.ffn = HybridMoELayer(
                d_model,
                num_prototypes=getattr(config, "moe_num_prototypes", 8) if config else 8,
                use_checkpoint=use_checkpoint,
                config=config,
            )
        elif self.ffn_kind == 1:
            self.ffn = LiquidCfCLayer(
                d_model,
                hidden_dim=ffn_hidden,
                use_checkpoint=use_checkpoint,
                config=config,
            )
        else:
            self.ffn = MultiDimLayer(
                d_model,
                base_dim=ffn_hidden,
                use_checkpoint=use_checkpoint,
                config=config,
            )

    def forward(self, x, mixer_state=None, seq_idx=None, attention_mask=None,
                past_seq_idx=None, q_pos=None, past_kv_pos=None, rope_pos=None,
                return_cache=False, valid_mask=None, compact_needed=None):
        h = x
        vm = valid_mask.unsqueeze(-1).to(h.dtype) if valid_mask is not None else None

        m_in = self.mixer_norm(h)
        if self.use_gqa:
            m_out, new_mixer_state = self.mixer(
                m_in,
                past_kv=mixer_state,
                seq_idx=seq_idx,
                attention_mask=attention_mask,
                past_seq_idx=past_seq_idx,
                q_pos=q_pos,
                past_kv_pos=past_kv_pos,
                rope_pos=rope_pos,
            )
            if not return_cache:
                new_mixer_state = None
        else:
            m_out, new_mixer_state = self.mixer(
                m_in,
                state=mixer_state,
                seq_idx=seq_idx,
                attention_mask=attention_mask,
                return_state=return_cache,
                compact_needed=compact_needed,
            )

        if vm is not None:
            m_out = m_out * vm
        h = h + m_out

        f_in = self.ffn_norm(h)
        if isinstance(self.ffn, LiquidCfCLayer):
            f_out = self.ffn(f_in, t=float((self.block_idx % 12) + 1))
        elif isinstance(self.ffn, MultiDimLayer):
            f_out = self.ffn(f_in, t_idx=self.t_idx_buf)
        else:
            f_out = self.ffn(f_in)

        if vm is not None:
            f_out = f_out * vm
        h = h + f_out

        return h, new_mixer_state


class CouncilBackbone(nn.Module):
    def __init__(self, d_model=512, num_layers=1, blocks_per_layer=12,
                 ffn_expansion=4, vocab_size=50257, use_checkpoint=False,
                 window_size=512, attention_checkpoint=None, config=None):
        super().__init__()
        if config is not None:
            d_model = config.d_model_backbone
            num_layers = getattr(config, "num_layers", 1)
            blocks_per_layer = getattr(config, "blocks_per_layer", 12)
            ffn_expansion = getattr(config, "ffn_expansion", 4)
            vocab_size = config.vocab_size
            window_size = getattr(config, "sliding_window", window_size)

        if blocks_per_layer % 12 != 0:
            raise ValueError(
                f"blocks_per_layer ({blocks_per_layer}) must be a multiple of 12 "
                "(4 blocks per special FFN type across 3 types, 1 GQA + 3 Delta per 4 blocks)"
            )

        self.d_model = d_model
        self.num_layers = num_layers
        self.blocks_per_layer = blocks_per_layer
        self.ffn_expansion = ffn_expansion
        self.total_blocks = num_layers * blocks_per_layer
        self.use_checkpoint = use_checkpoint
        self.attention_checkpoint = attention_checkpoint if attention_checkpoint is not None else use_checkpoint
        self.max_seqlen = getattr(config, "max_seq_len", 512) if config else 512

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.engram = Engram(
            d_model,
            table_size=getattr(config, "engram_table_size", 80000) if config else 80000,
            mem_dim=getattr(config, "engram_mem_dim", 64) if config else 64,
        )

        g_heads = getattr(config, "global_num_heads", 8) if config else 8
        g_kv = getattr(config, "global_num_kv_heads", 2) if config else 2
        hd = getattr(config, "head_dim", d_model // g_heads) if config else (d_model // g_heads)
        rope_theta = getattr(config, "rope_theta", 10000.0) if config else 10000.0
        rope_partial = getattr(config, "rope_partial_rotary_factor", 1.0) if config else 1.0

        d_k_heads = getattr(config, "delta_num_k_heads", g_heads) if config else g_heads
        d_v_heads = getattr(config, "delta_num_v_heads", g_heads) if config else g_heads
        d_hd = getattr(config, "delta_head_dim", hd) if config else hd
        d_conv = getattr(config, "delta_conv_size", 4) if config else 4
        d_chunk = getattr(config, "delta_chunk_size", 64) if config else 64
        d_state_dtype = getattr(config, "delta_state_dtype", "float32") if config else "float32"

        inner_ckpt = bool((not self.use_checkpoint) and self.attention_checkpoint)
        inner_sp_ckpt = False if self.use_checkpoint else bool(self.attention_checkpoint)

        self.blocks = nn.ModuleList([
            HybridBlock(
                block_idx=i,
                d_model=d_model,
                ffn_expansion=ffn_expansion,
                num_heads=g_heads,
                num_kv_heads=g_kv,
                head_dim=hd,
                window_size=window_size,
                rope_theta=rope_theta,
                rope_partial_factor=rope_partial,
                delta_num_k_heads=d_k_heads,
                delta_num_v_heads=d_v_heads,
                delta_head_dim=d_hd,
                delta_conv_size=d_conv,
                delta_chunk_size=d_chunk,
                delta_state_dtype=d_state_dtype,
                use_checkpoint=inner_sp_ckpt,
                attention_checkpoint=inner_ckpt,
                config=config,
            )
            for i in range(self.total_blocks)
        ])
        self.norm = nn.LayerNorm(d_model)

    def _build_seq_idx_from_cu_seqlens(self, cu_seqlens, T, attention_mask, device, target_batch=None):
        if cu_seqlens.dim() == 1:
            cu_seqlens = cu_seqlens.unsqueeze(0)
        B_cu, _ = cu_seqlens.shape
        seq_idx = torch.zeros(B_cu, T, dtype=torch.int32, device=device)
        positions = torch.arange(T, device=device)
        for b in range(B_cu):
            row = cu_seqlens[b].to(torch.long)
            valid_vals = row[row > 0]
            if valid_vals.numel() > 0:
                max_end = int(valid_vals.max().item())
                boundaries = valid_vals[valid_vals < min(max_end, T)]
                if boundaries.numel() > 0:
                    boundaries = torch.unique_consecutive(boundaries)
                    counts = (positions.unsqueeze(0) >= boundaries.unsqueeze(1)).sum(0)
                else:
                    counts = torch.zeros(T, dtype=torch.long, device=device)
                row_seq = (1 + counts).to(torch.int32)
                if max_end < T:
                    row_seq = torch.where(positions < max_end, row_seq, torch.full_like(row_seq, -1))
            elif (row >= 0).any() and row.numel() >= 2:
                row_seq = torch.full((T,), -1, dtype=torch.int32, device=device)
            else:
                row_seq = torch.ones(T, dtype=torch.int32, device=device)
            if attention_mask is not None and attention_mask.size(0) == B_cu and attention_mask.size(1) >= T:
                row_seq = torch.where(attention_mask[b, :T].bool(), row_seq, torch.full_like(row_seq, -1))
            seq_idx[b] = row_seq
        if target_batch is not None:
            if B_cu == 1 and target_batch > 1:
                seq_idx = seq_idx.expand(target_batch, -1).clone()
                if attention_mask is not None and attention_mask.size(0) == target_batch and attention_mask.size(1) >= T:
                    seq_idx = torch.where(attention_mask[:, :T].bool(), seq_idx, torch.full_like(seq_idx, -1))
            elif B_cu != target_batch:
                raise ValueError(f"cu_seqlens batch size {B_cu} does not match input batch size {target_batch}")
        return seq_idx

    def _extract_active_seq_ids(self, seq_idx, T):
        B = seq_idx.shape[0]
        device = seq_idx.device
        seq_t = seq_idx[:, :T].to(torch.int32)
        pos_grid = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        valid_seq = seq_t >= 0
        last_valid_pos = torch.where(valid_seq, pos_grid, torch.full_like(pos_grid, -1)).max(dim=1).values.clamp(min=0)
        active = seq_t[torch.arange(B, device=device), last_valid_pos]
        return torch.where(valid_seq.any(dim=1), active, torch.full_like(active, -1))

    def _compute_packed_rope_pos(self, seq_idx, valid_tok, T, device):
        B = seq_idx.shape[0]
        if T == 0:
            return torch.zeros(B, 0, device=device, dtype=torch.long)
        seq_t = seq_idx[:, :T].to(torch.int32)
        v_tok = valid_tok if valid_tok is not None else (seq_t >= 0)
        idx_t = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
        seq_eff = torch.where(v_tok, seq_t, torch.full_like(seq_t, -1))
        last_v_idx = torch.where(v_tok, idx_t, torch.zeros_like(idx_t)).cummax(dim=1).values
        ff_seq = seq_eff.gather(1, last_v_idx)
        prev_ff = F.pad(ff_seq[:, :-1], (1, 0), value=-999999)
        is_seq_start = v_tok & (ff_seq != prev_ff)
        start_idx = torch.where(is_seq_start, idx_t, torch.zeros_like(idx_t)).cummax(dim=1).values
        cnt_cs = v_tok.long().cumsum(dim=1)
        cnt_prev = F.pad(cnt_cs[:, :-1], (1, 0), value=0)
        base_cnt = cnt_prev.gather(1, start_idx)
        return torch.where(v_tok, cnt_cs - base_cnt - 1, torch.zeros_like(cnt_cs))

    def _extract_last_k_tokens(self, input_ids, token_mask, k, prev_last=None):
        B, _ = input_ids.shape
        device = input_ids.device
        if k <= 0:
            return input_ids.new_zeros(B, 0)
        if prev_last is not None:
            prev_mask = prev_last >= 0
            combined_ids = torch.cat([prev_last, input_ids], dim=1)
            combined_mask = torch.cat([prev_mask, token_mask.bool()], dim=1)
        else:
            combined_ids = input_ids
            combined_mask = token_mask.bool()
        out = torch.full((B, k), -1, device=device, dtype=input_ids.dtype)
        lengths = combined_mask.long().sum(dim=1)
        rank = combined_mask.long().cumsum(dim=1)
        valid_src = combined_mask & (rank > (lengths.unsqueeze(1) - k))
        if valid_src.any():
            b_idx, t_idx = valid_src.nonzero(as_tuple=True)
            dst_idx = rank[b_idx, t_idx] - lengths[b_idx] + (k - 1)
            out[b_idx, dst_idx] = combined_ids[b_idx, t_idx]
        return out

    def _forward_decode_chunk_stepwise(self, input_ids, cache, return_cache=False,
                                       cu_seqlens=None, attention_mask=None):
        B, T = input_ids.shape
        device = input_ids.device
        past_len = cache.get("seq_len", 0)
        outs = []
        cur_cache = cache
        for t in range(T):
            ids_t = input_ids[:, t:t + 1]
            if attention_mask is not None:
                if attention_mask.size(1) >= past_len + T:
                    am_t = attention_mask[:, :past_len + t + 1]
                elif attention_mask.size(1) >= T:
                    am_t = attention_mask[:, t:t + 1]
                else:
                    am_t = attention_mask[:, -1:]
            else:
                am_t = None
            out_t, cur_cache = self.forward(
                ids_t,
                cache=cur_cache,
                return_cache=True,
                cu_seqlens=cu_seqlens,
                attention_mask=am_t,
            )
            outs.append(out_t)
        x_out = torch.cat(outs, dim=1) if outs else torch.zeros(
            B, 0, self.d_model, device=device, dtype=self.embedding.weight.dtype
        )
        return x_out, (cur_cache if return_cache else None)

    def forward(self, input_ids, cache=None, return_cache=False,
                cu_seqlens=None, attention_mask=None):
        B, T = input_ids.shape
        device = input_ids.device
        is_decode = cache is not None
        want_cache = return_cache and not self.training
        k_ng = self.engram.max_ngram - 1

        if is_decode and T > 1:
            return self._forward_decode_chunk_stepwise(
                input_ids, cache, return_cache=return_cache,
                cu_seqlens=cu_seqlens, attention_mask=attention_mask,
            )

        if is_decode:
            if T == 0:
                raise ValueError("input_ids during decode must have non-zero sequence length")
            if attention_mask is not None:
                if attention_mask.size(1) < T:
                    raise ValueError(f"attention_mask length {attention_mask.size(1)} < decode chunk length {T}")
                am_cur = attention_mask[:, -T:].bool()
            else:
                am_cur = None

            active_seq_ids = cache.get("active_seq_ids", None)
            if active_seq_ids is not None:
                seq_idx = active_seq_ids.view(B, 1).expand(B, T)
                if am_cur is not None:
                    seq_idx = torch.where(am_cur, seq_idx, torch.full_like(seq_idx, -1))
            else:
                seq_idx = None

            valid_tok = am_cur
            if seq_idx is not None:
                vs = seq_idx >= 0
                valid_tok = vs if valid_tok is None else (valid_tok & vs)

            x = self.embedding(input_ids)
            prev_last_toks = cache.get("last_tokens", None)
            if prev_last_toks is not None and k_ng > 0:
                toks = torch.cat([prev_last_toks, input_ids], dim=1)
                x = self.engram(x, toks, T_out=1, is_decode=True)
            if valid_tok is not None:
                x = x * valid_tok.unsqueeze(-1).to(x.dtype)

            new_last_tokens = self._extract_last_k_tokens(
                input_ids,
                am_cur if am_cur is not None else torch.ones(B, T, dtype=torch.bool, device=device),
                k_ng,
                prev_last=prev_last_toks,
            )

            past_seq_len = cache.get("seq_len", 0)
            row_seq_lens_before = cache.get(
                "row_seq_lens",
                torch.full((B,), past_seq_len, device=device, dtype=torch.long),
            )
            rope_seq_lens_before = cache.get("rope_seq_lens", row_seq_lens_before)

            if am_cur is not None:
                cur_q_pos = torch.where(
                    am_cur,
                    row_seq_lens_before.unsqueeze(1) + am_cur.long().cumsum(dim=1) - 1,
                    torch.full((B, T), -1, device=device, dtype=torch.long),
                )
                cur_rope_pos = torch.where(
                    am_cur,
                    rope_seq_lens_before.unsqueeze(1) + am_cur.long().cumsum(dim=1) - 1,
                    torch.zeros((B, T), device=device, dtype=torch.long),
                )
                add_cnt = am_cur.long().sum(dim=1)
                row_seq_lens_after = row_seq_lens_before + add_cnt
                rope_seq_lens_after = rope_seq_lens_before + add_cnt
            else:
                offs = torch.arange(T, device=device).unsqueeze(0)
                cur_q_pos = row_seq_lens_before.unsqueeze(1) + offs
                cur_rope_pos = rope_seq_lens_before.unsqueeze(1) + offs
                row_seq_lens_after = row_seq_lens_before + T
                rope_seq_lens_after = rope_seq_lens_before + T

            past_kv_pos = cache.get("attn_kv_pos", None)
            if past_kv_pos is None:
                if past_seq_len > 0:
                    past_kv_pos = torch.arange(past_seq_len, device=device).unsqueeze(0).expand(B, past_seq_len)
                else:
                    past_kv_pos = torch.zeros(B, 0, device=device, dtype=torch.long)
            full_kv_pos = torch.cat([past_kv_pos, cur_q_pos], dim=1)

            past_seq_idx = cache.get("past_seq_idx", None)
            if past_seq_idx is not None and seq_idx is not None:
                new_past_seq_idx = torch.cat([past_seq_idx, seq_idx], dim=1)
            else:
                new_past_seq_idx = None

            mixer_states = list(cache["mixer_states"])
            new_seq_len = past_seq_len + T
            compact_needed = None
        else:
            seq_idx = None
            active_seq_ids = None
            if cu_seqlens is not None:
                seq_idx = self._build_seq_idx_from_cu_seqlens(cu_seqlens, T, attention_mask, device, target_batch=B)
                active_seq_ids = self._extract_active_seq_ids(seq_idx, T)

            valid_tok = attention_mask[:, :T].bool() if (attention_mask is not None and T > 0) else None
            if seq_idx is not None and T > 0:
                vs = seq_idx[:, :T] >= 0
                valid_tok = vs if valid_tok is None else (valid_tok & vs)

            x = self.embedding(input_ids)
            x = self.engram(x, input_ids, seq_idx=seq_idx, attention_mask=attention_mask, is_decode=False)
            if valid_tok is not None and T > 0:
                x = x * valid_tok.unsqueeze(-1).to(x.dtype)

            if want_cache:
                if cu_seqlens is not None and active_seq_ids is not None:
                    lt_mask = (seq_idx[:, :T] == active_seq_ids.view(B, 1)) & (active_seq_ids.view(B, 1) >= 0)
                    if attention_mask is not None:
                        lt_mask = lt_mask & attention_mask[:, :T].bool()
                elif attention_mask is not None:
                    lt_mask = attention_mask[:, :T].bool()
                else:
                    lt_mask = torch.ones(B, T, dtype=torch.bool, device=device)
                new_last_tokens = self._extract_last_k_tokens(input_ids, lt_mask, k_ng)
            else:
                new_last_tokens = None

            if attention_mask is not None:
                am_bool = attention_mask[:, :T].bool()
                cur_q_pos = torch.where(
                    am_bool,
                    am_bool.long().cumsum(dim=1) - 1,
                    torch.full((B, T), -1, device=device, dtype=torch.long),
                )
                row_seq_lens_after = am_bool.long().sum(dim=1)
                full_kv_pos = cur_q_pos
            else:
                cur_q_pos = None
                row_seq_lens_after = torch.full((B,), T, device=device, dtype=torch.long)
                full_kv_pos = torch.arange(T, device=device).unsqueeze(0).expand(B, T) if want_cache else None

            if seq_idx is not None:
                cur_rope_pos = self._compute_packed_rope_pos(seq_idx, valid_tok, T, device)
                if want_cache and active_seq_ids is not None:
                    act_mask = (seq_idx[:, :T] == active_seq_ids.view(B, 1)) & (active_seq_ids.view(B, 1) >= 0)
                    if valid_tok is not None:
                        act_mask = act_mask & valid_tok
                    rope_seq_lens_after = act_mask.long().sum(dim=1)
                else:
                    rope_seq_lens_after = row_seq_lens_after
            else:
                cur_rope_pos = cur_q_pos.clamp(min=0) if cur_q_pos is not None else None
                rope_seq_lens_after = row_seq_lens_after

            past_kv_pos = None
            past_seq_idx = None
            new_past_seq_idx = seq_idx[:, :T] if (want_cache and seq_idx is not None) else None
            mixer_states = [None] * self.total_blocks
            new_seq_len = T
            compact_needed = (valid_tok is not None) and (not valid_tok.all().item())

        track_cache = is_decode or want_cache
        use_block_ckpt = (
            self.use_checkpoint
            and self.training
            and torch.is_grad_enabled()
            and not track_cache
            and x.requires_grad
        )

        for i, block in enumerate(self.blocks):
            if use_block_ckpt:
                def _run_block(inp, _blk=block):
                    return _blk(
                        inp,
                        mixer_state=None,
                        seq_idx=seq_idx,
                        attention_mask=attention_mask,
                        past_seq_idx=None,
                        q_pos=cur_q_pos,
                        past_kv_pos=None,
                        rope_pos=cur_rope_pos,
                        return_cache=False,
                        valid_mask=valid_tok,
                        compact_needed=compact_needed,
                    )[0]
                x = checkpoint(_run_block, x, use_reentrant=True)
            else:
                x, new_ms_i = block(
                    x,
                    mixer_state=mixer_states[i],
                    seq_idx=seq_idx,
                    attention_mask=attention_mask,
                    past_seq_idx=past_seq_idx,
                    q_pos=cur_q_pos,
                    past_kv_pos=past_kv_pos,
                    rope_pos=cur_rope_pos,
                    return_cache=track_cache,
                    valid_mask=valid_tok,
                    compact_needed=compact_needed,
                )
                if track_cache:
                    mixer_states[i] = new_ms_i

        x = self.norm(x)

        new_cache = None
        if want_cache:
            new_cache = {
                "mixer_states": mixer_states,
                "last_tokens": new_last_tokens,
                "seq_len": new_seq_len,
                "row_seq_lens": row_seq_lens_after,
                "rope_seq_lens": rope_seq_lens_after,
                "attn_kv_pos": full_kv_pos,
                "active_seq_ids": active_seq_ids,
                "past_seq_idx": new_past_seq_idx,
            }
        return x, new_cache


class CouncilModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone = CouncilBackbone(
            d_model=config.d_model_backbone,
            num_layers=getattr(config, "num_layers", 1),
            blocks_per_layer=getattr(config, "blocks_per_layer", 12),
            ffn_expansion=getattr(config, "ffn_expansion", 4),
            vocab_size=config.vocab_size,
            use_checkpoint=getattr(config, "backbone_checkpoint", False),
            window_size=getattr(config, "sliding_window", 512),
            attention_checkpoint=getattr(config, "attention_checkpoint", None),
            config=config,
        )
        self.final_norm = nn.LayerNorm(config.d_model_backbone)
        self.lm_head = nn.Linear(config.d_model_backbone, config.vocab_size, bias=False)
        self.lm_head.weight = self.backbone.embedding.weight
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.backbone.embedding.weight, mean=0, std=0.02)

    def forward(self, input_ids, labels=None, num_recursion=None, cache=None,
                return_cache=False, force_full_recursion=False, cu_seqlens=None,
                attention_mask=None, return_loss_info=False):
        x, new_cache = self.backbone(
            input_ids,
            cache=cache,
            return_cache=return_cache,
            cu_seqlens=cu_seqlens,
            attention_mask=attention_mask,
        )
        x_out = self.final_norm(x)
        logits = self.lm_head(x_out)
        if labels is None:
            if return_cache:
                return logits, new_cache
            return logits

        shift_logits = logits[..., :-1, :]
        shift_labels = labels[..., 1:].clone()
        if cu_seqlens is not None:
            if cu_seqlens.dim() == 1:
                cu_seqlens = cu_seqlens.unsqueeze(0)
            B_labels = labels.size(0)
            B_cu = cu_seqlens.size(0)
            if B_cu == 1 and B_labels > 1:
                cu_eff = cu_seqlens.expand(B_labels, -1)
            elif B_cu == B_labels:
                cu_eff = cu_seqlens
            else:
                raise ValueError(f"cu_seqlens batch size {B_cu} does not match labels batch size {B_labels}")
            for b in range(B_labels):
                row = cu_eff[b].to(torch.long)
                valid_vals = row[row > 0]
                if valid_vals.numel() > 0:
                    max_end = int(valid_vals.max().item())
                    if max_end < labels.size(1):
                        shift_labels[b, max(max_end - 1, 0):] = -100
                elif (row >= 0).any() and row.numel() >= 2:
                    shift_labels[b, :] = -100
                pos = row[1:] - 1
                valid = (pos >= 0) & (pos < shift_labels.size(1))
                pos = pos[valid]
                shift_labels[b, pos] = -100

        if attention_mask is not None and attention_mask.size(1) == labels.size(1):
            shift_am_src = attention_mask[..., :-1]
            shift_am_tgt = attention_mask[..., 1:]
            shift_labels[shift_am_src == 0] = -100
            shift_labels[shift_am_tgt == 0] = -100

        B_, T_, V_ = shift_logits.shape
        chunk_size = 1024
        total_loss = torch.zeros((), device=shift_logits.device, dtype=torch.float32)
        total_valid = torch.zeros((), device=shift_logits.device, dtype=torch.float32)
        flat_logits = shift_logits.reshape(-1, V_)
        flat_labels = shift_labels.reshape(-1)
        for i in range(0, B_ * T_, chunk_size):
            cl = flat_logits[i:i + chunk_size].float()
            cla = flat_labels[i:i + chunk_size]
            chunk_loss = F.cross_entropy(cl, cla, ignore_index=-100, reduction="sum")
            total_loss = total_loss + chunk_loss
            total_valid = total_valid + (cla != -100).sum()
        loss = total_loss / total_valid.clamp(min=1)

        if return_loss_info:
            if return_cache:
                return logits, loss, total_valid, new_cache
            return logits, loss, total_valid
        if return_cache:
            return logits, loss, new_cache
        return logits, loss

    @torch.no_grad()
    def probe_recursion(self, input_ids, labels, max_rec=None, delta_loss_threshold=0.05):
        return None

    @staticmethod
    def _apply_repetition_penalty(logits, generated_ids, penalty, attention_mask=None):
        if penalty is None or penalty <= 1.0:
            return logits
        if attention_mask is None:
            score = torch.gather(logits, 1, generated_ids)
            score = torch.where(score < 0, score * penalty, score / penalty)
            return logits.scatter(1, generated_ids, score)
        logits = logits.clone()
        B = generated_ids.size(0)
        am = attention_mask.bool()
        for b in range(B):
            ids_b = generated_ids[b][am[b]]
            if ids_b.numel() == 0:
                continue
            ids_b = torch.unique(ids_b)
            score = logits[b, ids_b]
            score = torch.where(score < 0, score * penalty, score / penalty)
            logits[b, ids_b] = score
        return logits

    @staticmethod
    def _apply_no_repeat_ngram(logits, generated_ids, n, attention_mask=None):
        if n is None or n <= 0:
            return logits
        B = generated_ids.size(0)
        logits = logits.clone()
        am = attention_mask.bool() if attention_mask is not None else None
        for b in range(B):
            if am is not None:
                seq = generated_ids[b][am[b]].tolist()
            else:
                seq = generated_ids[b].tolist()
            if len(seq) < n:
                continue
            prefix = tuple(seq[-(n - 1):]) if n > 1 else ()
            banned = set()
            for i in range(len(seq) - n + 1):
                ng = tuple(seq[i:i + n])
                if ng[:n - 1] == prefix:
                    banned.add(ng[-1])
            if banned:
                idx = torch.tensor(sorted(banned), device=logits.device, dtype=torch.long)
                logits[b, idx] = float("-inf")
        return logits

    def _sample_next(self, nxt_logits, temperature):
        if temperature is None or temperature <= 0:
            return nxt_logits.argmax(dim=-1, keepdim=True)
        nxt_logits = nxt_logits.float() / max(temperature, 1e-6)
        probs = F.softmax(nxt_logits, dim=-1)
        probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
        row_sum = probs.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(probs, 1.0 / probs.shape[-1])
        probs = torch.where(row_sum > 0, probs / row_sum.clamp(min=1e-12), uniform)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, max_new_tokens=512,
                 temperature=0.8, eos_token_id=None, repetition_penalty=1.15,
                 no_repeat_ngram_size=0, cu_seqlens=None):
        was_training = self.training
        self.eval()
        try:
            B = input_ids.size(0)
            T_p = input_ids.size(1)
            device = input_ids.device
            if T_p == 0:
                raise ValueError("input_ids must have non-zero sequence length")
            if attention_mask is None:
                attention_mask = torch.ones(B, T_p, device=device, dtype=torch.long)
            else:
                attention_mask = attention_mask.long()
            am_bool = attention_mask[:, :T_p].bool()
            if cu_seqlens is not None:
                seq_idx_p = self.backbone._build_seq_idx_from_cu_seqlens(
                    cu_seqlens, T_p, attention_mask, device, target_batch=B)
                active_seq_p = self.backbone._extract_active_seq_ids(seq_idx_p, T_p)
                token_mask_p = am_bool & (seq_idx_p == active_seq_p.view(B, 1)) & (active_seq_p.view(B, 1) >= 0)
            else:
                token_mask_p = am_bool
            if not token_mask_p.any(dim=1).all().item():
                raise ValueError("Each prompt in generate() must contain at least one non-padding token")
            if max_new_tokens <= 0:
                return input_ids

            k = self.backbone.engram.max_ngram - 1
            logits, cache = self.forward(
                input_ids,
                attention_mask=attention_mask,
                cu_seqlens=cu_seqlens,
                return_cache=True,
            )

            pos_grid = torch.arange(T_p, device=device).unsqueeze(0).expand(B, T_p)
            masked_pos = torch.where(token_mask_p, pos_grid, torch.full_like(pos_grid, -1))
            last_pos = masked_pos.max(dim=1).values
            if k > 0:
                last_tokens = torch.full((B, k), -1, device=device, dtype=input_ids.dtype)
                lengths = token_mask_p.long().sum(dim=1)
                rank = token_mask_p.long().cumsum(dim=1)
                valid_src = token_mask_p & (rank > (lengths.unsqueeze(1) - k))
                if valid_src.any():
                    b_idx, t_idx = valid_src.nonzero(as_tuple=True)
                    dst_idx = rank[b_idx, t_idx] - lengths[b_idx] + (k - 1)
                    last_tokens[b_idx, dst_idx] = input_ids[b_idx, t_idx]
            else:
                last_tokens = input_ids.new_zeros(B, 0)

            out = input_ids
            penalty_mask = token_mask_p.long()
            finished = torch.zeros(B, dtype=torch.bool, device=device)

            nxt_logits = logits[torch.arange(B, device=device), last_pos, :]
            nxt_logits = self._apply_repetition_penalty(nxt_logits, out, repetition_penalty, attention_mask=penalty_mask)
            nxt_logits = self._apply_no_repeat_ngram(nxt_logits, out, no_repeat_ngram_size, attention_mask=penalty_mask)
            nxt = self._sample_next(nxt_logits, temperature)
            if eos_token_id is not None:
                nxt = torch.where(finished.unsqueeze(-1), torch.full_like(nxt, eos_token_id), nxt)
            out = torch.cat([out, nxt], dim=-1)
            if eos_token_id is not None:
                finished = finished | (nxt.squeeze(-1) == eos_token_id)
                if finished.all().item():
                    return out

            for _ in range(max_new_tokens - 1):
                cache["last_tokens"] = last_tokens
                attention_mask = torch.cat(
                    [attention_mask, torch.ones(B, 1, device=device, dtype=attention_mask.dtype)],
                    dim=1,
                )
                penalty_mask = torch.cat(
                    [penalty_mask, torch.ones(B, 1, device=device, dtype=penalty_mask.dtype)],
                    dim=1,
                )
                logits, cache = self.forward(
                    nxt,
                    attention_mask=attention_mask,
                    cache=cache,
                    return_cache=True,
                )
                if k > 0:
                    last_tokens = torch.cat([last_tokens, nxt], dim=1)[:, -k:]
                else:
                    last_tokens = input_ids.new_zeros(B, 0)
                nxt_logits = logits[:, -1, :]
                nxt_logits = self._apply_repetition_penalty(nxt_logits, out, repetition_penalty, attention_mask=penalty_mask)
                nxt_logits = self._apply_no_repeat_ngram(nxt_logits, out, no_repeat_ngram_size, attention_mask=penalty_mask)
                nxt = self._sample_next(nxt_logits, temperature)
                if eos_token_id is not None:
                    nxt = torch.where(finished.unsqueeze(-1), torch.full_like(nxt, eos_token_id), nxt)
                out = torch.cat([out, nxt], dim=-1)
                if eos_token_id is not None:
                    finished = finished | (nxt.squeeze(-1) == eos_token_id)
                    if finished.all().item():
                        break
            return out
        finally:
            self.train(was_training)
