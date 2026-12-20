"""Öğretmen kurulu: birden çok öğretmenin (BERTurk, ELECTRA, Cosmos) olasılıkları ortalanır; sözde etiketler kuruldan çıkar.
python -m ekin3.kurul olc                 dev'de tek tek ve kurul
python -m ekin3.kurul etiketle <ad>       500 bin cümle -> <ad>_<q>.pkl"""
import gc
import os
import pickle
import sys
import time
import numpy as np
import torch
from .ag import DERLEM
from .buyuk import Ogretmen
from .veri import ANA, BURASI, Bel, Ornek, ornek_yap, sozde_oku
sys.path.append(os.path.join(ANA, "tok", "hf_lib"))
from tokenizers import BertWordPieceTokenizer  # noqa: E402
torch.xpu.set_per_process_memory_fraction(.75)
OGR = {"bert": "ogretmen.pt", "electra": "ogretmen_electra.pt", "cosmos_large": "ogretmen_cosmos_large.pt"}


class Uye:
    def __init__(s, klasor):
        c = torch.load(os.path.join(ANA, "ogretmen", OGR[klasor]), map_location="cpu", weights_only=False)
        s.m = Ogretmen(c["siniflar"], c["baglar"], ayar=c.get("ayar"))
        s.m.load_state_dict({k: v.float() for k, v in c["m"].items()})
        s.m.to("xpu").eval()
        s.siniflar, s.baglar = c["siniflar"], c["baglar"]
        s.t = BertWordPieceTokenizer(os.path.join(ANA, "ogretmen", klasor, "vocab.txt"), lowercase=False, strip_accents=False, clean_text=True)
        s.cls, s.sep, s.on = s.t.token_to_id("[CLS]"), s.t.token_to_id("[SEP]"), {}

    def _no(s, w):
        if w not in s.on:
            s.on[w] = s.t.encode(w, add_special_tokens=False).ids[:24] or [1]
        return s.on[w]

    @torch.no_grad()
    def olasilik(s, C):
        """-> her cümle için (sınıf log olasılıkları [n, 2, toplam], baş log olasılıkları [n, n+1], bağ için ara değerler)"""
        P = []
        for c in C:
            I, B = [s.cls], []
            for t in c.belirtecler:
                B.append(len(I))
                I += s._no(t.metin)
            P.append((I[:511] + [s.sep], [min(b, 510) for b in B]))
        L, W = (max(len(i) for i, _ in P) + 15) // 16 * 16, (max(len(b) for _, b in P) + 7) // 8 * 8
        X, ILK, ORT = np.zeros((len(C), L), np.int64), np.zeros((len(C), W, L), np.float32), np.zeros((len(C), W, L), np.float32)
        for i, (I, B) in enumerate(P):
            X[i, :len(I)] = I
            for w, (a, z) in enumerate(zip(B, B[1:] + [len(I) - 1])):
                z = max(z, a + 1)
                ILK[i, w, a], ORT[i, w, a:z] = 1, 1 / (z - a)
        D = np.array([DERLEM.index(c.derlem) if c.derlem in DERLEM else 0 for c in C])
        X, ILK, ORT, D = (torch.from_numpy(v).to("xpu") for v in (X, ILK, ORT, D))
        with torch.autocast("xpu", dtype=torch.bfloat16):
            sin, bp, ara = s.m(X, D, ILK, ORT)
        sin = torch.cat([x.float().log_softmax(-1) for x in sin.split(s.m.boyut, -1)], -1)
        return sin, bp.float().log_softmax(-1), ara


@torch.no_grad()
def tahmin(U, C, parca=48):
    """kurul tahmini -> her cümle için (sınıflar [n, 2, N], baş, bağ)"""
    from .coz import agac
    m0 = U[0].m
    kokte = m0.baglar.index("root")
    R = [None] * len(C)
    sira = sorted(range(len(C)), key=lambda i: len(C[i].belirtecler))
    for q in range(0, len(sira), parca):
        I = sira[q:q + parca]
        K = [C[i] for i in I]
        O = [u.olasilik(K) for u in U]
        sin = sum(o[0] for o in O) / len(O)
        W = min(o[1].shape[1] for o in O)
        bp = (sum(o[1][:, :W, :W + 1] for o in O) / len(O)).cpu().numpy().astype(np.float64)
        BAS, H = np.zeros((len(K), W, W + 1), np.float32), []
        for j, c in enumerate(K):
            n = len(c.belirtecler)
            b = agac(bp[j, :n, :n + 1])
            H.append(b)
            BAS[j, range(n), b] = 1
        g = 0
        for u, o in zip(U, O):
            B = torch.from_numpy(BAS).to("xpu")
            ara = tuple(x[:, :W] for x in o[2][:1]) + (o[2][1][:, :W + 1],)
            g = g + u.m.bag(ara, B).float().log_softmax(-1)
        Bt = torch.from_numpy(BAS).to("xpu")
        g[..., kokte] += 1e4 * (2 * Bt[..., 0] - 1)
        g = g.argmax(-1).cpu().numpy()
        sn = torch.stack([x.argmax(-1) for x in sin.split(m0.boyut, -1)], -1).cpu().numpy()
        for j, i in enumerate(I):
            n = len(C[i].belirtecler)
            R[i] = (sn[j, :n].astype(np.int16), np.asarray(H[j]), g[j, :n])
    return R


def olc(U, C, ad):
    for d in ("boun", "kenet", "imst"):
        K = [c for c in C if c.derlem == d]
        t = np.zeros(5)
        for c, (s, b, g) in zip(K, tahmin(U, K)):
            for w, x in enumerate(c.belirtecler):
                t += [1, s[w, 0, 0] == x.sinif[0, 0], (s[w, 0] == x.sinif[0])[x.sinif[0] >= 0].all(), b[w] == x.bas_no, b[w] == x.bas_no and g[w] == x.bag]
        print(ad, d, "tür %.2f etiket %.2f UAS %.2f LAS %.2f" % tuple(100 * t[1:] / t[0]), flush=True)


def dev(siniflar, baglar):
    from .veri import UD, bloklar
    no, bno = {k: {v: i for i, v in enumerate(x)} for k, x in siniflar.items()}, {g: i for i, g in enumerate(baglar)}
    return [ornek_yap(d, m, T, no, bno) for d in ("boun", "kenet", "imst") for m, T in list(bloklar(os.path.join(UD, d + "-dev.conllu")))[:500]]


if __name__ == "__main__":
    adlar = os.environ.get("KURUL", "bert,electra,cosmos_large").split(",")
    U = [Uye(a) for a in adlar]
    assert all(u.siniflar == U[0].siniflar and u.baglar == U[0].baglar for u in U)
    if sys.argv[1] == "olc":
        DEV = dev(U[0].siniflar, U[0].baglar)
        if os.environ.get("TEK"):
            for a, u in zip(adlar, U):
                olc([u], DEV, a)
        olc(U, DEV, "kurul")
    else:
        cikti, PARCA = sys.argv[2], 8
        no = {k: {v: i for i, v in enumerate(x)} for k, x in U[0].siniflar.items()}
        eski = torch.load(os.path.join(ANA, "v3", "sozde3.pt"), map_location="cpu", weights_only=False)["siniflar"]
        for q in range(PARCA):
            if os.path.exists(os.path.join(BURASI, f"{cikti}_{q}.pkl")):
                continue
            t = time.time()
            C = sozde_oku(os.path.join(ANA, "v3", "sozde3.pkl"), no, eski, q, PARCA)
            R = tahmin(U, C)
            Y = [Ornek(c.metin, c.derlem, c.cumleler, [Bel(x.bas, x.metin, x.kok, x.lemma, s[w], int(b[w]), int(g[w])) for w, x in enumerate(c.belirtecler)]) for c, (s, b, g) in zip(C, R)]
            for y in Y:
                for x in y.belirtecler:
                    x.sinif[1, -1] = -100
                    if x.sinif[0, -1] <= 0:
                        x.sinif[1] = -100
            yol = os.path.join(BURASI, f"{cikti}_{q}.pkl")
            with open(yol + ".tmp", "wb") as f:
                pickle.dump(Y, f, protocol=5)
            os.replace(yol + ".tmp", yol)
            print(q, len(Y), round(time.time() - t), "sn", flush=True)
            del C, R, Y
            gc.collect()
