"""Intervalos de confiança do BER da Fig. 10 por realização (bootstrap) versus Wilson.

As bandas da Fig. 10 são intervalos de Wilson de 95% sobre os bits agregados das 12
realizações, o que supõe erros de bit independentes. Aqui o intervalo é recalculado por
bootstrap sobre as realizações (cada realização é reamostrada inteira) e as larguras são
comparadas, para verificar se os erros se concentram em poucas realizações.

Entrada: data/jamming/sjr.json.  Saída: data/jamming/ber_bootstrap.json
"""
import json, os
from collections import defaultdict
import numpy as np

DADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "jamming")
NBITS = 133
NBOOT = 20000


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def main():
    S = json.load(open(os.path.join(DADOS, "sjr.json")))
    grupos = defaultdict(list)
    for e in S["execucoes"]:
        if e["perturb"]:   # a Fig. 10 usa as execuções com perturbações
            grupos[(e["nome"], e["tipo"], e["alvo"], e["sjr"])].append(e["ber"])
    rng = np.random.default_rng(0)
    linhas = []
    for (nome, tipo, alvo, sjr), b in sorted(grupos.items()):
        b = np.asarray(b)
        k = int(round(b.sum() * NBITS)); n = len(b) * NBITS
        if k == 0:
            continue
        lo_w, hi_w = wilson(k, n)
        m = b[rng.integers(0, len(b), (NBOOT, len(b)))].mean(axis=1)
        lo_b, hi_b = np.percentile(m, [2.5, 97.5])
        linhas.append(dict(nome=nome, tipo=tipo, alvo=alvo, sjr=sjr, ber=k / n, erros=k,
                           wilson=[lo_w, hi_w], bootstrap=[float(lo_b), float(hi_b)],
                           razao_largura=float((hi_b - lo_b) / (hi_w - lo_w))))
    r_gp = np.array([l["razao_largura"] for l in linhas if l["tipo"] != "tom"])
    r_tom_hi = np.array([l["razao_largura"] for l in linhas if l["tipo"] == "tom" and l["sjr"] >= 30])
    r_tom_lo = np.array([l["razao_largura"] for l in linhas if l["tipo"] == "tom" and l["sjr"] < 30])
    resumo = dict(gauss_pulsado=dict(mediana=float(np.median(r_gp)), maximo=float(r_gp.max()), n=int(r_gp.size)),
                  tom_sjr_ge_30=dict(mediana=float(np.median(r_tom_hi)), maximo=float(r_tom_hi.max()), n=int(r_tom_hi.size)),
                  tom_sjr_lt_30=dict(mediana=float(np.median(r_tom_lo)), maximo=float(r_tom_lo.max()), n=int(r_tom_lo.size)))
    for chave, v in resumo.items():
        print("%-14s largura bootstrap/Wilson: mediana %.2f, máximo %.2f (%d pontos com erros)"
              % (chave, v["mediana"], v["maximo"], v["n"]))
    with open(os.path.join(DADOS, "ber_bootstrap.json"), "w") as fo:
        json.dump(dict(resumo=resumo, pontos=linhas), fo, indent=1, default=float)


if __name__ == "__main__":
    main()
