"""Taban modelin ölçümü: bit/bayt (dört metin) ve doğru/yanlış cümle çiftleri.
python olc.py <model.pt> <test klasörü> <tokenizer.ekt> <çıktı.json>"""
import json
import os
import sys
import numpy as np
import torch
from ag import yukle
from ekintok import Tokenizer
C = "cuda" if torch.cuda.is_available() else "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() and not os.environ.get("CPU") else "cpu"
m, t = yukle(sys.argv[1], C), Tokenizer(sys.argv[3])
T = m.ayar["T"]
bayt = np.array([len(t.coz_bayt([i])) for i in range(len(t))])


@torch.no_grad()
def nll(x, adm=T // 2, B=16):
    """her parçanın bedeli (nat), yarı örtüşen pencereler"""
    x, y = np.asarray(x, np.int64), np.zeros(len(x))
    W = [(s, min(s + T, len(x) - 1)) for s in range(0, max(1, len(x) - 1), adm)]
    for q in range(0, len(W), B):
        P = W[q:q + B]
        X, Y = np.zeros((len(P), T), np.int64), np.full((len(P), T), -100, np.int64)
        for i, (a, b) in enumerate(P):
            X[i, :b - a], Y[i, :b - a] = x[a:b], x[a + 1:b + 1]
        with torch.autocast(C, dtype=torch.bfloat16, enabled=C != "cpu"):
            l = m(torch.from_numpy(X).to(C), torch.from_numpy(Y).to(C)).float().cpu().numpy()
        for i, (a, b) in enumerate(P):
            s = 0 if a == 0 else T - adm
            y[a + 1 + s:b + 1] = l[i, s:b - a]
    return y


R = {}
for k in ("web", "wiki", "haber", "bozuk"):
    D = [x.decode() for x in open(f"{sys.argv[2]}/t_{k}.bin", "rb").read().split(b"\0") if x]
    z = np.concatenate([np.concatenate([[0], d]) for d in t.toplu(D)]).astype(np.int64)
    R[k] = float(nll(z).sum() / np.log(2) / bayt[z].sum())
    print(k, round(R[k], 4), "bit/bayt", flush=True)
for k in ("cift", "ek_sirasi"):
    Q = json.load(open(f"{sys.argv[2]}/{k}.json", encoding="utf-8"))
    Z = [np.concatenate([[0], z])[:T] for z in t.toplu([x[y] for x in Q for y in ("dogru", "yanlis")])]
    P = np.zeros(len(Z))
    S = sorted(range(len(Z)), key=lambda i: len(Z[i]))
    for q in range(0, len(S), 128):
        G = S[q:q + 128]
        n = max(len(Z[i]) for i in G)
        X, Y = np.zeros((len(G), n), np.int64), np.full((len(G), n), -100, np.int64)
        for j, i in enumerate(G):
            X[j, :len(Z[i])], Y[j, :len(Z[i]) - 1] = Z[i], Z[i][1:]
        with torch.no_grad(), torch.autocast(C, dtype=torch.bfloat16, enabled=C != "cpu"):
            P[G] = m(torch.from_numpy(X).to(C), torch.from_numpy(Y).to(C)).float().sum(1).cpu().numpy()
    R[k] = 100 * float(np.mean(P[::2] < P[1::2]))
    print(k, round(R[k], 2), "% doğru", flush=True)
json.dump(R, open(sys.argv[4], "w"), indent=1)
