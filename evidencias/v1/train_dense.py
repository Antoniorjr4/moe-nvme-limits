"""Baseline: Transformer denso padrao (GPT pre-LN), nivel de byte, salvo em FP16 (~10,7 MB).
Avaliado depois de recarregar o arquivo FP16 (o que esta em disco e o que e medido)."""
import os, sys, time, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import common
from common import DenseCfg as D, T, BATCH, SEED, Log, save_json, peak_rss_mb


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D.d), nn.LayerNorm(D.d)
        self.qkv = nn.Linear(D.d, 3 * D.d)
        self.proj = nn.Linear(D.d, D.d)
        self.fc1, self.fc2 = nn.Linear(D.d, 4 * D.d), nn.Linear(4 * D.d, D.d)

    def forward(self, x):
        B, Tn, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, Tn, 3, D.heads, d // D.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, Tn, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(D.V, D.d)
        self.pos = nn.Embedding(T, D.d)
        self.blocks = nn.ModuleList([Block() for _ in range(D.L)])
        self.lnf = nn.LayerNorm(D.d)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)
        for b in self.blocks:
            nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * D.L))
            nn.init.normal_(b.fc2.weight, std=0.02 / math.sqrt(2 * D.L))

    def forward(self, tok):
        x = self.tok(tok) + self.pos(torch.arange(tok.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.lnf(x) @ self.tok.weight.t()      # pesos de saida amarrados ao embedding


def save_fp16(model, path):
    with open(path, "wb") as f:
        for _, p in sorted(model.state_dict().items()):
            f.write(p.detach().numpy().astype("<f2").tobytes())


def load_fp16(model, path):
    buf = np.fromfile(path, dtype="<f2")
    pos = 0
    sd = model.state_dict()
    for name, p in sorted(sd.items()):
        n = p.numel()
        sd[name] = torch.from_numpy(buf[pos:pos + n].astype(np.float32)).view(p.shape)
        pos += n
    assert pos == len(buf)
    model.load_state_dict(sd)


@torch.no_grad()
def evaluate(model, windows, bs=64):
    tot, cnt, t0 = 0.0, 0, time.time()
    for a in range(0, windows.shape[0], bs):
        w = torch.from_numpy(windows[a:a + bs].astype(np.int64))
        tot += float(F.cross_entropy(model(w[:, :T]).reshape(-1, D.V), w[:, 1:].reshape(-1), reduction="sum"))
        cnt += w[:, 1:].numel()
    return tot / cnt / math.log(2), cnt / (time.time() - t0)


def main(n_tokens):
    torch.manual_seed(SEED)
    log = Log("dense")
    data = common.load_data()
    batches = common.train_batches(data["train"], n_tokens)
    model = GPT()
    n_par = sum(p.numel() for p in model.parameters())
    log("baseline denso: d=%d L=%d heads=%d  parametros=%d  passos=%d" % (D.d, D.L, D.heads, n_par, len(batches)))
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=2e-3, betas=(0.9, 0.95))
    steps = len(batches)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    val = common.eval_windows(data["valid"], common.CURVE_WINDOWS)
    ck = max(1, steps // common.CURVE_POINTS)
    curve = []
    t0 = time.time()
    for i in range(steps):
        w = torch.from_numpy(batches[i].astype(np.int64))
        loss = F.cross_entropy(model(w[:, :T]).reshape(-1, D.V), w[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if i % 100 == 0 or i == steps - 1:
            log("passo %5d  perda_treino_bpc %.4f" % (i, loss.item() / math.log(2)))
        if (i + 1) % ck == 0:
            model.eval(); v = evaluate(model, val)[0]; model.train()
            curve.append([(i + 1) * BATCH * T, v])
            log("   CURVA tokens %9d  valid bpc %.4f" % ((i + 1) * BATCH * T, v))
    train_s = time.time() - t0
    path = os.path.join(common.OUT_DIR, "dense.fp16")
    save_fp16(model, path)
    m2 = GPT(); load_fp16(m2, path); m2.eval()
    test_bpc, eval_tps = evaluate(m2, common.eval_windows(data["test"]))
    res = {"nome": "baseline_denso", "parametros": n_par, "bytes_em_disco": os.path.getsize(path),
           "tokens_de_treino": int(steps * BATCH * T), "test_bpc": test_bpc,
           "treino_tok_por_s": steps * BATCH * T / train_s, "inferencia_tok_por_s": eval_tps,
           "ram_pico_mb": peak_rss_mb(), "treino_segundos": train_s, "curva_valid": curve,
           "treino_bpc_amostra": evaluate(m2, common.eval_windows(data["train"], 256))[0]}
    log("RESULTADO", res)
    save_json("dense", res)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("SUBV_THREADS", os.cpu_count())))
    main(int(sys.argv[1]))
