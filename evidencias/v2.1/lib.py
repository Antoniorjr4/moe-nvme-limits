"""Forward do OLMoE camada a camada, lendo pesos em fluxo do safetensors.
Nada do modelo inteiro fica na RAM: so uma camada por vez (~0,85 GB em BF16).
"""
import json, math, os
import torch
import torch.nn.functional as F
from safetensors import safe_open

MD = os.environ.get("MODEL_DIR", "models/olmoe")
CFG = json.load(open(f"{MD}/config.json"))
D = CFG["hidden_size"]; NH = CFG["num_attention_heads"]; HD = D // NH
E = CFG["num_experts"]; K = CFG["num_experts_per_tok"]; FF = CFG["intermediate_size"]
NL = CFG["num_hidden_layers"]; EPS = CFG.get("rms_norm_eps", 1e-5)
_IDX = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
_H = {}
torch.set_num_threads(os.cpu_count())


def W(name):
    f = _IDX[name]
    if f not in _H:
        _H[f] = safe_open(f"{MD}/{f}", framework="pt")
    return _H[f].get_tensor(name)


def rms(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype) * w


def rope(T):
    inv = 1.0 / (CFG["rope_theta"] ** (torch.arange(0, HD, 2).float() / HD))
    fr = torch.outer(torch.arange(T).float(), inv)
    emb = torch.cat([fr, fr], -1)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


def rot_half(x):
    a, b = x.chunk(2, -1)
    return torch.cat([-b, a], -1)


def load_layer(i):
    p = f"model.layers.{i}."
    L = {k: W(p + k) for k in ["input_layernorm.weight", "post_attention_layernorm.weight",
                                "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                                "self_attn.o_proj.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                                "mlp.gate.weight"]}
    L["gate"] = torch.stack([W(f"{p}mlp.experts.{e}.gate_proj.weight") for e in range(E)])  # E,FF,D
    L["up"] = torch.stack([W(f"{p}mlp.experts.{e}.up_proj.weight") for e in range(E)])      # E,FF,D
    L["down"] = torch.stack([W(f"{p}mlp.experts.{e}.down_proj.weight") for e in range(E)])  # E,D,FF
    return L


def attn(L, h, cs):
    B, T, _ = h.shape
    x = rms(h, L["input_layernorm.weight"])
    q = rms(x @ L["self_attn.q_proj.weight"].T, L["self_attn.q_norm.weight"])
    k = rms(x @ L["self_attn.k_proj.weight"].T, L["self_attn.k_norm.weight"])
    v = x @ L["self_attn.v_proj.weight"].T
    q, k, v = (t.view(B, T, NH, HD).transpose(1, 2) for t in (q, k, v))
    cos, sin = cs[0][:T], cs[1][:T]
    q = q * cos + rot_half(q) * sin
    k = k * cos + rot_half(k) * sin
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return h + o.transpose(1, 2).reshape(B, T, D) @ L["self_attn.o_proj.weight"].T


def route(L, x):
    """x: [N,D] -> probs [N,E], topk idx [N,K], topk weights [N,K]"""
    logits = (x @ L["mlp.gate.weight"].T).float()
    p = logits.softmax(-1)
    w, idx = p.topk(K, -1)
    if CFG["norm_topk_prob"]:
        w = w / w.sum(-1, keepdim=True)
    return p, idx, w


def moe_dense(gate, up, down, x, idx, w, expert_fn=None):
    """Executa os especialistas escolhidos. expert_fn(e, xs, rows, slot) pode substituir o calculo."""
    out = torch.zeros(x.shape[0], D, dtype=torch.float32)
    for e in idx.unique().tolist():
        rows, slot = (idx == e).nonzero(as_tuple=True)
        xs = x[rows]
        if expert_fn is None:
            y = (F.silu(xs @ gate[e].T) * (xs @ up[e].T)) @ down[e].T
        else:
            y = expert_fn(e, xs, rows, slot)
        out.index_add_(0, rows, y.float() * w[rows, slot, None])
    return out.to(x.dtype)


def head(h):
    x = rms(h, W("model.norm.weight"))
    return (x @ W("lm_head.weight").T).float().log_softmax(-1)


def embed(ids):
    return W("model.embed_tokens.weight")[ids]
