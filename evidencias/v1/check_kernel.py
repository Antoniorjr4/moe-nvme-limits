"""Duas verificacoes que impedem 'multiplicacao densa disfarcada':
1) estatica: int_kernel.py nao contem operadores de multiplicacao/divisao nem chamadas de produto;
2) dinamica: logits do forward PyTorch == logits do nucleo inteiro, bit a bit, lendo o mesmo arquivo."""
import io, os, sys, tokenize
import numpy as np

FORBIDDEN_OPS = {"*", "**", "/", "//", "@", "%", "*=", "/=", "//=", "@=", "%=", "**="}
FORBIDDEN_NAMES = {"dot", "matmul", "einsum", "multiply", "prod", "tensordot", "inner", "outer", "divide",
                   "true_divide", "floor_divide", "mod", "power", "vdot", "kron", "convolve", "torch"}


def static_check():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "int_kernel.py")
    src = open(path).read()
    bad = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.OP and tok.string in FORBIDDEN_OPS:
            bad.append((tok.start[0], tok.string))
        if tok.type == tokenize.NAME and tok.string in FORBIDDEN_NAMES:
            bad.append((tok.start[0], tok.string))
    return bad


def equivalence(model, path, windows):
    """windows: (S, T+1) uint8. Compara logits de todas as posicoes."""
    import torch
    from int_kernel import Kernel
    S, T1 = windows.shape
    T = T1 - 1
    with torch.no_grad():
        lt, _ = model(torch.from_numpy(windows[:, :T].astype(np.int64)))
    lt = lt.numpy().astype(np.int64).reshape(S, T, -1)
    kern = Kernel(path)
    kern.reset(S, backend="exact")
    diff = 0
    maxabs = 0
    for t in range(T):
        lk = kern.step(windows[:, t])
        dlt = np.abs(lk.astype(np.int64) - lt[:, t])
        diff += int((dlt != 0).sum())
        maxabs = max(maxabs, int(dlt.max()))
    return diff, maxabs, S * T * lt.shape[-1]


if __name__ == "__main__":
    bad = static_check()
    print("verificacao estatica do nucleo:", "OK (nenhum operador/funcao de produto)" if not bad else bad)
    sys.exit(1 if bad else 0)
