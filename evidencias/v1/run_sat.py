"""Teste de saturacao: denso vs Experimento A no perfil reduzido (~0,47 MB cada), mesmos tokens.
Uso:  python3 run_sat.py [tokens_de_treino]     (padrao: 21.594.112 = 2 x o tamanho do treino)"""
import os, sys, subprocess
import common


def main():
    n = sys.argv[1] if len(sys.argv) > 1 else "21594112"
    env = dict(os.environ, SUBV_CFG="small")
    for args in (["train_dense.py", n], ["train_a.py", n], ["report_sat.py"]):
        print(">>>", " ".join(args), flush=True)
        subprocess.run([sys.executable] + args, cwd=common.ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
