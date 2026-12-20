"""Öğretmen: hazır Türkçe BERT (dbmdz/bert-base-turkish-128k-cased, MIT) üstüne tür, ek etiketi ve cümle ögeleri. Yalnız UD eğitim cümleleriyle ince ayar.
Sonra 500 bin ham cümleyi etiketler; EKİN-3 bunlardan öğrenir. Yayımlanan model öğretmeni içermez.
python -m ekin3.ogretmen egit | ince | etiketle      ince: yalnız boun, kenet, imst ile kısa son eğitim -> buyuk.pt (büyük boyun kelime katmanı)"""
import os
import pickle
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .veri import ANA, BURASI, Bel, Ornek, egitim_bloklari, ornek_yap, siniflari_kur, sozde_oku
from .ag import DERLEM
from .buyuk import Ogretmen
sys.path.append(os.path.join(ANA, "tok", "hf_lib"))
from tokenizers import BertWordPieceTokenizer  # noqa: E402
OGR = os.environ.get("EKIN_OGR", "bert")                            # ogretmen/<klasör>: bert | cosmos_large | electra
YER, YOL = os.path.join(ANA, "ogretmen", OGR), os.path.join(ANA, "ogretmen", "ogretmen.pt" if OGR == "bert" else f"ogretmen_{OGR}.pt")
torch.xpu.set_per_process_memory_fraction(.75)
TOK = BertWordPieceTokenizer(os.path.join(YER, "vocab.txt"), lowercase=False, strip_accents=False, clean_text=True)
CLS, SEP = TOK.token_to_id("[CLS]"), TOK.token_to_id("[SEP]")


def parcala(C):
    """cümleler -> her biri için (parça numaraları, kelime başları)"""
    R = []
    ONB = parcala.__dict__.setdefault("o", {})
    for c in C:
        I, B = [CLS], []
        for t in c.belirtecler:
            B.append(len(I))
            if t.metin not in ONB:
                ONB[t.metin] = TOK.encode(t.metin, add_special_tokens=False).ids[:24] or [1]
            I += ONB[t.metin]
        R.append((I + [SEP], B))
    return R


def yigin(C, P, hedef, r=None):
    L, W = (max(len(i) for i, _ in P) + 15) // 16 * 16, (max(len(b) for _, b in P) + 7) // 8 * 8
    n = len(C)
    X, ILK, ORT = np.zeros((n, L), np.int64), np.zeros((n, W, L), np.float32), np.zeros((n, W, L), np.float32)
    p = {"X": X, "ILK": ILK, "ORT": ORT, "D": np.array([DERLEM.index(c.derlem) if r is None or r.random() > .15 else 0 for c in C])}
    if hedef:
        p |= {"SIN": np.full((n, W, 2, hedef), -100, np.int64), "BAS": np.full((n, W), -100, np.int64), "BAG": np.full((n, W), -100, np.int64), "BASM": np.zeros((n, W, W + 1), np.float32)}
    for i, (c, (I, B)) in enumerate(zip(C, P)):
        X[i, :len(I)] = I
        for w, (a, z) in enumerate(zip(B, B[1:] + [len(I) - 1])):
            ILK[i, w, a], ORT[i, w, a:z] = 1, 1 / (z - a)
        if hedef:
            for w, t in enumerate(c.belirtecler):
                p["SIN"][i, w], p["BAS"][i, w], p["BAG"][i, w] = t.sinif, t.bas_no, t.bag
                if t.bas_no >= 0:
                    p["BASM"][i, w, t.bas_no] = 1
    return p


def yiginla(P, cok, r=None):
    uz = np.array([len(i) for i, _ in P])
    R, y = [], []
    for i in np.argsort(uz + (r.random(len(uz)) * 6 if r is not None else 0)):
        if y and (max(uz[j] for j in y[-8:] + [i]) + 15) // 16 * 16 * (len(y) + 1) > cok:
            R.append(y)
            y = []
        y.append(int(i))
    return R + [y]


def ce(x, y):
    return F.cross_entropy(x.flatten(0, -2), y.flatten(), ignore_index=-100)


@torch.no_grad()
def tahmin(m, C):
    """-> her cümle için (sınıflar [W, 2, N], baş, bağ)"""
    from .coz import agac
    P, R = parcala(C), [None] * len(C)
    kokte = m.baglar.index("root")
    for I in yiginla(P, 8000):
        p = {k: torch.from_numpy(v).to("xpu") for k, v in yigin([C[i] for i in I], [P[i] for i in I], 0).items()}
        with torch.autocast("xpu", dtype=torch.bfloat16):
            sin, bp, ara = m(p["X"], p["D"], p["ILK"], p["ORT"])
        lp = bp.log_softmax(-1).cpu().numpy().astype(np.float64)
        BAS, H = np.zeros(lp.shape, np.float32), []
        for j, i in enumerate(I):
            n = len(C[i].belirtecler)
            b = lp[j, :n, :n + 1].argmax(1)                          # açgözlü cevap geçerli ağaçsa yeter
            gor = [0] + [-1] * n
            tamam = (b == 0).sum() == 1
            for k in range(1, n + 1):
                z = []
                while gor[k] == -1:
                    gor[k] = -2
                    z.append(k)
                    k = b[k - 1]
                tamam &= gor[k] != -2
                for q in z:
                    gor[q] = 0
            b = b if tamam else agac(lp[j, :n, :n + 1])
            H.append(b)
            BAS[j, range(n), b] = 1
        B = torch.from_numpy(BAS).to("xpu")
        g = m.bag(ara, B)
        g[..., kokte] += 1e4 * (2 * B[..., 0] - 1)
        g, sin = g.argmax(-1).cpu().numpy(), torch.stack([x.argmax(-1) for x in sin.split(m.boyut, -1)], -1).cpu().numpy()
        for j, i in enumerate(I):
            n = len(C[i].belirtecler)
            R[i] = (sin[j, :n].astype(np.int16), np.asarray(H[j]), g[j, :n])
    return R


def olc(m, C, ad):
    for d in ("boun", "kenet", "imst"):
        K = [c for c in C if c.derlem == d]
        t = np.zeros(5)
        for c, (s, b, g) in zip(K, tahmin(m, K)):
            for w, x in enumerate(c.belirtecler):
                t += [1, s[w, 0, 0] == x.sinif[0, 0], (s[w, 0] == x.sinif[0])[x.sinif[0] >= 0].all(), b[w] == x.bas_no, b[w] == x.bas_no and g[w] == x.bag]
        print(ad, d, "tür %.2f etiket %.2f UAS %.2f LAS %.2f" % tuple(100 * t[1:] / t[0]), flush=True)


def kur():
    H = egitim_bloklari()
    siniflar, baglar = siniflari_kur(H)
    no, bno = {k: {v: i for i, v in enumerate(x)} for k, x in siniflar.items()}, {g: i for i, g in enumerate(baglar)}
    return [ornek_yap(*x, no, bno) for x in H], siniflar, baglar, no, bno


COK = int(os.environ.get("EKIN_COK", 3600))
INCE = os.path.join(ANA, "ogretmen", "buyuk.pt" if OGR == "bert" else f"buyuk_{OGR}.pt")
KIYAS = ("boun", "kenet", "imst")


def yukle(yol, cihaz="xpu"):
    c = torch.load(yol, map_location="cpu", weights_only=False)
    m = Ogretmen(c["siniflar"], c["baglar"], ayar=c.get("ayar"))
    m.load_state_dict({k: v.float() for k, v in c["m"].items()})
    return m.to(cihaz).eval()


def egit(TUR=int(os.environ.get("EKIN_TUR", 6)), LR=float(os.environ.get("EKIN_LR", 5e-5)), LRK=1e-3, ince=False):
    from .veri import UD, bloklar
    C, siniflar, baglar, no, bno = kur()
    DEV = [ornek_yap(d, m, T, no, bno) for d in ("boun", "kenet", "imst") for m, T in list(bloklar(os.path.join(UD, d + "-dev.conllu")))[:500]]
    torch.manual_seed(0)
    r, m = np.random.default_rng(0), yukle(YOL) if ince else Ogretmen(siniflar, baglar, hazir=YER).to("xpu")
    if ince:
        assert m.siniflar == siniflar and m.baglar == baglar
        C = [c for c in C if c.derlem in KIYAS]
        olc(m, DEV, "başta")
    P = parcala(C)
    govde = list(m.bert.parameters())
    oteki = [p for p in m.parameters() if id(p) not in {id(q) for q in govde}]
    opt = torch.optim.AdamW([{"params": govde, "lr0": LR, "weight_decay": .01}, {"params": oteki, "lr0": LRK, "weight_decay": .01}], lr=LR, betas=(.9, .99))
    adim, toplam, t0 = 0, len(yiginla(P, COK)) * TUR, time.time()
    print(len(C), "cümle", toplam, "adım", flush=True)
    for tur in range(TUR):
        Y = yiginla(P, COK, r)
        r.shuffle(Y)
        m.train()
        for I in Y:
            p = {k: torch.from_numpy(v).to("xpu") for k, v in yigin([C[i] for i in I], [P[i] for i in I], sum(1 for _ in siniflar), None if ince else r).items()}
            for g in opt.param_groups:
                g["lr"] = g["lr0"] * min((adim + 1) / 400, 1) * max(.01, 1 - adim / toplam)
            with torch.autocast("xpu", dtype=torch.bfloat16):
                sin, bp, ara = m(p["X"], p["D"], p["ILK"], p["ORT"])
            k = .2 * sum(ce(x, p["SIN"][..., i]) for i, x in enumerate(sin.split(m.boyut, -1)) if (p["SIN"][..., i] >= 0).any())
            if (p["BAS"] >= 0).any():
                k = k + ce(bp, p["BAS"]) + ce(m.bag(ara, p["BASM"]), p["BAG"])
            k.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            adim += 1
            if adim % 200 == 0:
                v = k.item()
                print(f"adım {adim}/{toplam} {(time.time() - t0) / 60:.1f} dk kayıp {v:.3f} {torch.xpu.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                if not np.isfinite(v):
                    sys.exit("!! NaN")
        m.eval()
        olc(m, DEV, f"tur {tur}")
        torch.save({"m": {k: v.half().cpu() for k, v in m.state_dict().items()}, "siniflar": siniflar, "baglar": baglar, "ayar": m.ayar}, INCE if ince else YOL)


def etiketle(PARCA=8, CIKTI=os.environ.get("EKIN_CIKTI", "ogr")):
    import gc
    c = torch.load(YOL, map_location="cpu", weights_only=False)
    m = Ogretmen(c["siniflar"], c["baglar"], ayar=c.get("ayar"))
    m.load_state_dict({k: v.float() for k, v in c["m"].items()})
    m.to("xpu").eval()
    no = {k: {v: i for i, v in enumerate(x)} for k, x in c["siniflar"].items()}
    eski = torch.load(os.path.join(ANA, "v3", "sozde3.pt"), map_location="cpu", weights_only=False)["siniflar"]
    for q in range(PARCA):
        t = time.time()
        C = sozde_oku(os.path.join(ANA, "v3", "sozde3.pkl"), no, eski, q, PARCA)
        R = tahmin(m, C)
        Y = [Ornek(c.metin, c.derlem, c.cumleler, [Bel(x.bas, x.metin, x.kok, x.lemma, s[w], int(b[w]), int(g[w])) for w, x in enumerate(c.belirtecler)]) for c, (s, b, g) in zip(C, R)]
        for y in Y:
            for x in y.belirtecler:
                x.sinif[1, -1] = -100
                if x.sinif[0, -1] <= 0:
                    x.sinif[1] = -100
        pickle.dump(Y, open(os.path.join(BURASI, f"{CIKTI}_{q}.pkl"), "wb"), protocol=5)
        print(q, len(Y), round(time.time() - t), "sn", flush=True)
        del C, R, Y
        gc.collect()


if __name__ == "__main__":
    {"egit": egit, "etiketle": etiketle, "ince": lambda: egit(4, 2e-5, 2e-4, True)}[sys.argv[1]]()
