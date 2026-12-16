"""Güçlendirilmiş zeyrek: aday = herhangi bir çözümdeki herhangi bir ek sınırı (ya da hiç bölmemek); seçimi UD eğitim bölümünden öğrenir."""
import collections, pickle, sys, zlib, time
import numpy as np, torch, torch.nn.functional as F
from veri import *; from olcu import *
ZB = pickle.load(open("zemberek.pkl", "rb")); B = bolum(); Z = pickle.load(open("zeyrek.pkl", "rb")); torch.manual_seed(0); np.random.seed(0)
def sinir(a):
    c, u = [], 0
    for _, s in a[:-1]:
        u += len(s)
        if s: c.append(u)
    n = u + len(a[-1][1]); return [x for x in dict.fromkeys(c) if x < n]
def uzun(w):                       # v1 kuralı: en uzun kök, sonra en az parça
    A = Z[kucuk(w)]
    if not A: return len(w)
    y = [tuple(len(s) for _, s in a if s) for a in A]; return max(y, key=lambda t: (t[0], -len(t), t))[0]
hafiza = collections.defaultdict(collections.Counter)
for c in B["egitim"]:
    for k in c.kelimeler: hafiza[kucuk(k.metin)][k.kok] += 1
def ezber(w): h = hafiza.get(kucuk(w)); return h.most_common(1)[0][0] if h else uzun(w)
H = 1 << 22; h = lambda s: zlib.crc32(s.encode()) % H
def adaylar(w):
    """{konum: özellik listesi}"""
    k = kucuk(w); D = collections.defaultdict(set); D[len(w)].add("bolme|" + k[-3:]); D[len(w)].add("bolme")
    for a in Z[k]:
        u = 0
        for i, (t, s) in enumerate(a):
            u += len(s)
            if u == len(w) and all(not x[1] for x in a[i + 1:]): 
                D[u].add("son|" + t); D[u].add("kok|" + k + "|" + a[0][0]); break
            if not s: continue
            kal = "+".join(x[0] for x in a[i + 1:]); D[u] |= {"kal|" + kal, "on|" + "+".join(x[0] for x in a[:i + 1]), "onkal|" + t + "|" + kal, "kok|" + k[:u] + "|" + a[0][0], "sonek|" + next(x[0] for x in a[i + 1:] if x[1])}
    for u, f in D.items(): f |= {f"koks|{k[:u]}", f"ek|{k[u:]}", f"kb|{k[max(0,u-3):u]}|{k[u:]}", f"boy|{u}", f"kel|{k}|{u}"}
    return D
bel = {}
KIM = {id(c): x for b in ZB for c, x in zip(B[b], ZB[b])}
def zem(c, j, k):
    x = KIM[id(c)]; x = x[j] if isinstance(x, list) else None
    if not x or x[1] is None or x[0] != k.metin or sum(len(q[1]) for q in x[1]) != len(k.metin): return None
    return x[1]
def ornek(C):
    for c in C:
        K = [kucuk(k.metin) for k in c.kelimeler]
        for i, k in enumerate(c.kelimeler):
            if k.metin not in bel: bel[k.metin] = adaylar(k.metin)
            D = {u: set(f) for u, f in bel[k.metin].items()}; on, so = K[i - 1] if i else "<", K[i + 1] if i + 1 < len(K) else ">"; buyuk = k.metin[0].isupper(); y = zem(c, i, k); ek = {}
            if y:
                u, ilk = 0, True
                for j, (t, e, d) in enumerate(y):
                    u += len(e)
                    if not e: continue
                    q = len(k.metin) if u == len(k.metin) else u; kal = "+".join(x[0] for x in y[j + 1:]); D.setdefault(q, set()); ek.setdefault(q, []).extend([f"Zilk{ilk}", f"Z{ilk}|{t}|{kal}", f"Zk|{ilk}|{K[i][:u]}|{y[0][0]}", f"Zt|{'+'.join(x[0] for x in y[:j + 1])}", f"Zd{ilk}|{any(x[2] and x[1] for x in y[j + 1:])}"]); ilk = False
            else: ek[len(k.metin)] = ["Zyok"]
            U = sorted(D); yield k, U, [[h(f) for f in D[u]] + [h(f) for f in ek.get(u, ["Zdegil"])] + [h(f"{x}|{u == len(k.metin)}|{K[i][u:]}") for x in ("o" + on[-3:], "s" + so[-3:], "O" + on, "S" + so)] + [h(f"B{buyuk}|{u == len(k.metin)}|{K[i][u:]}"), h(f"c{K[i]}|{u}|{on}"), h(f"d{K[i]}|{u}|{so}")] for u in U]
def hazirla(C):
    X, off, grup, hedef, konum, w = [], [], [], [], [], 0
    for k, U, f in ornek(C):
        for u, g in zip(U, f): off.append(len(X)); X += g; grup.append(w); hedef.append(u == k.kok); konum.append(u)
        w += 1
    return torch.tensor(X), torch.tensor(off), torch.tensor(grup), torch.tensor(hedef), np.array(konum), w
def tahmin(W, C):
    X, off, g, _, kon, w = hazirla(C)
    with torch.no_grad(): s = F.embedding_bag(X, W, off, mode="sum")[:, 0].numpy()
    g = g.numpy(); sira = np.lexsort((-s, g)); ilk = np.r_[True, np.diff(g[sira]) > 0]; P = iter(kon[sira[ilk]].tolist()); return [[next(P) for _ in c.kelimeler] for c in C]
def egit(C, dev, tur=8, parti=1500):
    W = torch.nn.Parameter(torch.zeros(H, 1)); st = torch.zeros(H, 1); en = (0, None); P = [hazirla(C[i:i + parti]) for i in range(0, len(C), parti // 10)] if False else None
    paket = [hazirla(C[i:i + 100]) for i in range(0, len(C), 100)]
    for t in range(tur):
        for j in np.random.permutation(len(paket)):
            X, off, g, hd, _, w = paket[j]; s = F.embedding_bag(X, W, off, mode="sum", sparse=True)[:, 0]
            mx = torch.full((w,), -1e9).scatter_reduce(0, g, s.detach(), "amax"); e = (s - mx[g]).exp(); Zt = torch.zeros(w).index_add(0, g, e); Zh = torch.zeros(w).index_add(0, g, e * hd); v = Zh > 0
            kay = -(Zh[v] / Zt[v]).log().sum(); W.grad = None; kay.backward(); G = W.grad.coalesce(); i = G.indices()[0]; q = G.values()
            with torch.no_grad(): st[i] += q * q; W[i] -= 0.15 * q / (st[i].sqrt() + 1e-6)
        r = olc(dev, tahmin(W.detach(), dev)); print("  tur", t, {k: round(v, 2) for k, v in r.items()}, flush=True)
        if r["tum"] > en[0]: en = (r["tum"], W.detach().clone())
    return en[1]
if __name__ == "__main__":
    W = egit(B["egitim"], B["dev"], tur=3); R = {}
    for b in ("dev", "test", "dis"):
        T = tahmin(W, B[b]); r = olc(B[b], T); satir(b + " güçlendirilmiş Zemberek + zeyrek (öğrenilmiş)", r); R[b] = (r, T)
    pickle.dump((R, W), open("rakip2.pkl", "wb"))
