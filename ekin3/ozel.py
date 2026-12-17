"""Özel ad tanıma (kişi, yer, kurum). EKİN-3 gövdesi dondurulur, üstüne küçük bir katman eğitilir; öteki görevler değişmez.
Veri: WikiANN Türkçe (Vikipedi bağlantılarından çıkarılmış etiketler) + UD eğitim cümlelerinden özel isim (PROPN) geçmeyenler, hepsi "ad değil".
WikiANN'in neredeyse her cümlesinde ad var; ikinci küme olmadan model gündelik metinde ad uyduruyor.   python -m ekin3.ozel <model.pt>"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .ag import Blok, DERLEM
from .veri import ANA, girdi, maskeler
SINIF = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


class OzelAd(nn.Module):
    def __init__(s, d, kat=2, birak=.2):
        super().__init__()
        s.giris, s.cikis = nn.Sequential(nn.Dropout(birak), nn.Linear(3 * d, d)), nn.Linear(d, len(SINIF))
        s.kat = nn.ModuleList(Blok(d, d // 64, birak) for _ in range(kat))

    def forward(s, ag, h, K):
        ilk, son = K * (1 - F.pad(K, (1, 0))[..., :-1]), K * (1 - F.pad(K, (0, 1))[..., 1:])
        y = s.giris(torch.cat([a.to(h.dtype) @ h for a in (ilk, son, K / K.sum(-1, keepdim=True).clamp(min=1))], -1))
        f, bos = ag._donme(K.shape[1], K.device), (K.sum(-1) == 0)[:, None, None, :]
        for b in s.kat:
            y = b(y, f, bos)
        return s.cikis(y).float()


def ozel_yukle(yol, d, cihaz):
    q = torch.load(yol, map_location="cpu", weights_only=True)
    o = OzelAd(d, q["kat"])
    o.load_state_dict({k: v.float() for k, v in q["ozel"].items()})
    return o.to(cihaz).eval()


def oku(k):
    import pyarrow.parquet as pq
    R = []
    for r in pq.read_table(os.path.join(ANA, "ner", f"wikiann_{k}.parquet")).to_pylist():
        T, m, Y = r["tokens"], "", []
        for i, t in enumerate(T):                                    # noktalama önceki kelimeye yapışır
            if m and t not in (",", ".", ":", ";", "?", "!", ")", "''"):
                m += " "
            Y.append((len(m), len(m) + len(t)))
            m += t
        if 0 < len(m) < 600:
            R.append((m, Y, r["ner_tags"]))
    return R


def adsiz(dosyalar, en_cok=None):
    """UD'de hiç PROPN geçmeyen cümleler, hepsi O"""
    from .veri import UD, bloklar, egitim_bloklari
    H = [(m, T) for _, m, T in egitim_bloklari()] if dosyalar is None else [x for d in dosyalar for x in bloklar(os.path.join(UD, d + ".conllu"))]
    R = [(m, [(b, b + len(f)) for f, b, _ in T], [0] * len(T)) for m, T in H if 15 < len(m) < 400 and not any(p[3] == "PROPN" for _, _, P in T for p in P)]
    return [R[i] for i in np.random.default_rng(0).permutation(len(R))[:en_cok]]


def yanlis_alarm(Y, R):
    """1000 kelimede uydurulan ad"""
    return 1000 * sum(len(parcalar(y)) for y in Y) / sum(len(x[2]) for x in R)


def yiginla(R, cok, r=None):
    P, y = [], []
    for i in np.argsort([len(x[0]) + (r.random() * 8 if r else 0) for x in R]):
        if y and (len(R[i][0]) + 18) * (len(y) + 1) > cok:
            P.append(y)
            y = []
        y.append(int(i))
    return P + [y]


def parcalar(e):
    """BIO -> {(tür, baş, son)}"""
    S, i = set(), 0
    while i < len(e):
        if e[i]:
            t, j = (e[i] - 1) // 2, i + 1
            while j < len(e) and e[j] == 2 * t + 2:
                j += 1
            S.add((t, i, j))
            i = j
        else:
            i += 1
    return S


def f1(A, B):
    d, a, b = sum(len(x & y) for x, y in zip(A, B)), sum(map(len, A)), sum(map(len, B))
    return 200 * d / max(1, a + b)


def ver(ag, R, I, cihaz):
    X, D = girdi([R[i][0] for i in I], [DERLEM.index("boun")] * len(I))
    K, _ = maskeler([R[i][1] for i in I], [[len(R[i][1])] for i in I], X.shape[1])
    with torch.no_grad():
        return ag.harfler(torch.from_numpy(X).to(cihaz), torch.from_numpy(D).to(cihaz))[0], torch.from_numpy(K).to(cihaz)


@torch.no_grad()
def tahmin(ag, o, R, cihaz="xpu"):
    Y = [None] * len(R)
    for I in yiginla(R, 20000):
        with torch.autocast("xpu", dtype=torch.bfloat16, enabled=cihaz == "xpu"):
            p = o(ag, *ver(ag, R, I, cihaz)).argmax(-1).cpu().numpy()
        for j, i in enumerate(I):
            Y[i] = p[j, :len(R[i][1])]
    return Y


if __name__ == "__main__":
    from .ag import yukle
    torch.xpu.set_per_process_memory_fraction(.6)
    torch.manual_seed(0)
    ag, r, t0 = yukle(sys.argv[1], "xpu"), np.random.default_rng(0), time.time()
    for p in ag.parameters():
        p.requires_grad_(False)
    E, DV, TS = oku("train") + adsiz(None, 12000), oku("validation")[:4000], oku("test")
    AD, AT = adsiz(["boun-dev", "kenet-dev", "imst-dev"]), adsiz(["boun-test", "kenet-test", "imst-test"])
    print(len(E), "eğitim,", len(AD), "adsız dev,", len(AT), "adsız test", flush=True)
    o = OzelAd(ag.d).to("xpu")
    opt, TUR, en, iyi = torch.optim.AdamW(o.parameters(), lr=1e-3, weight_decay=.05), 10, 0, None
    adim, toplam = 0, len(yiginla(E, 12000)) * TUR
    for tur in range(TUR):
        o.train()
        P = yiginla(E, 12000, r)
        r.shuffle(P)
        for I in P:
            for g in opt.param_groups:
                g["lr"] = 1e-3 * min((adim + 1) / 100, 1) * max(.02, 1 - adim / toplam)
            with torch.autocast("xpu", dtype=torch.bfloat16):
                h, K = ver(ag, E, I, "xpu")
                s = o(ag, h, K)
            y = np.full(s.shape[:2], -100, np.int64)
            for j, i in enumerate(I):
                y[j, :len(E[i][2])] = E[i][2]
            F.cross_entropy(s.flatten(0, 1), torch.from_numpy(y).to("xpu").flatten(), ignore_index=-100).backward()
            torch.nn.utils.clip_grad_norm_(o.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            adim += 1
        o.eval()
        v = f1([parcalar(x) for x in tahmin(ag, o, DV)], [parcalar(x[2]) for x in DV])
        ya = yanlis_alarm(tahmin(ag, o, AD), AD)
        print(f"tur {tur} {(time.time() - t0) / 60:.1f} dk doğrulama F1 {v:.2f} yanlış alarm {ya:.2f}/1000", flush=True)
        v -= ya / 2
        if v > en:
            en, iyi = v, {k: x.detach().clone() for k, x in o.state_dict().items()}
    o.load_state_dict(iyi)
    print("test F1 %.2f" % f1([parcalar(x) for x in tahmin(ag, o, TS)], [parcalar(x[2]) for x in TS]))
    print("adsız test yanlış alarm %.2f/1000" % yanlis_alarm(tahmin(ag, o, AT), AT))
    torch.save({"ozel": {k: v.half().cpu() for k, v in iyi.items()}, "kat": 2}, os.path.join(os.path.dirname(os.path.abspath(__file__)), "ozel.pt"))
