"""Roda o benchmark completo: baseline denso, Experimento A, Experimento B e o nucleo inteiro em fluxo.
Uso:  python3 run_all.py [tokens_de_treino] [tokens_em_fluxo]
Padrao: 1.048.576 tokens de treino (identicos para as 3 execucoes) e 131.072 tokens em fluxo.
Cada execucao roda em processo proprio (RAM de pico limpa) e grava out/<nome>.log e out/<nome>.json."""
import os, sys, subprocess
import common


def run(args):
    print(">>>", " ".join(args), flush=True)
    subprocess.run([sys.executable] + args, cwd=common.ROOT, check=True)


def main():
    n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 1_048_576
    n_stream = int(sys.argv[2]) if len(sys.argv) > 2 else 131_072
    common.load_data()
    run(["check_kernel.py"])
    run(["train_dense.py", str(n_train)])
    run(["train_a.py", str(n_train)])
    run(["train_b.py", str(n_train)])
    run(["kernel_eval.py", "exp_a", str(n_stream)])
    run(["kernel_eval.py", "exp_b", str(n_stream)])
    run(["report.py"])


if __name__ == "__main__":
    main()
