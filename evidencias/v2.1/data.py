"""Monta os conjuntos de tokens do Milestone 1.
calib: 64 x 1024 tokens (WikiText-2 train)
eval_wiki, eval_code, eval_pt: 16 x 1024 tokens cada (dominios separados)
"""
import glob, os, random, sys
import torch
from transformers import AutoTokenizer

SEQ = 1024
OUT = "data"
os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained("models/olmoe")


def chunks(text, n, seed):
    ids = tok(text, return_tensors=None)["input_ids"]
    ids = torch.tensor(ids)
    nseq = len(ids) // SEQ
    assert nseq >= n, (nseq, n)
    rng = random.Random(seed)
    starts = sorted(rng.sample(range(nseq), n))
    return torch.stack([ids[s * SEQ:(s + 1) * SEQ] for s in starts])


from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

def parquet_text(repo, fname, col="text", limit_chars=6_000_000):
    p = hf_hub_download(repo, fname, repo_type="dataset")
    t = pq.read_table(p, columns=[col]).column(col).to_pylist()
    out, n = [], 0
    for s in t:
        out.append(s); n += len(s)
        if n > limit_chars: break
    return "\n\n".join(out)

wiki_train = parquet_text("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet")
wiki_test = parquet_text("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")
torch.save(chunks(wiki_train, 64, 0), f"{OUT}/calib.pt")
torch.save(chunks(wiki_test, 16, 1), f"{OUT}/eval_wiki.pt")

# codigo: arquivos .py reais das bibliotecas instaladas (fora do treino de calibracao)
files = sorted(glob.glob(os.path.join(os.path.dirname(torch.__file__), "..", "transformers", "models", "*", "modeling_*.py")))
random.Random(2).shuffle(files)
code = "\n\n".join(open(f, encoding="utf-8", errors="ignore").read() for f in files[:120])
torch.save(chunks(code, 16, 2), f"{OUT}/eval_code.pt")

pt = parquet_text("wikimedia/wikipedia", "20231101.pt/train-00000-of-00006.parquet", limit_chars=3_000_000)
torch.save(chunks(pt, 16, 3), f"{OUT}/eval_pt.pt")
print("ok")
