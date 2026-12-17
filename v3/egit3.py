"""EKİN-3 eğitimi: EKİN-2'nin sözde etiketle eğitilmiş gövdesinden başlar (v2/sozde.pt), insan etiketleriyle bütün görevleri birlikte öğrenir.
Ayar ve model seçimi yalnız dev ile. Her turda kontrol noktası: aynı komut kaldığı yerden sürer."""
import argparse
import os
import pickle
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
import veri3
from veri3 import BURASI, V2, Belirtec, Cumle3
import olcu
from model3 import DERLEM, ONEK, Ekin3
from ortak3 import Sozde, boz, coz, eski_bozuk, kayiplar, olc3, paketle, sinif_listesi, sinif_no, yaz

ap = argparse.ArgumentParser()
ap.add_argument("--on", default=os.path.join(V2, "sozde.pt"))
ap.add_argument("--ad", default="ekin3")
ap.add_argument("--tur", type=int, default=8)
ap.add_argument("--karakter", type=int, default=9000, help="bir yığındaki en çok harf")
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--birak", type=float, default=.1)
ap.add_argument("--temiz", type=float, default=.45)
ap.add_argument("--w_etiket", type=float, default=.3)
ap.add_argument("--w_lemma", type=float, default=1.0)
ap.add_argument("--tohum", type=int, default=0)
ap.add_argument("--kat", type=int, default=0, help="kelime düzeyinde katman")
ap.add_argument("--sozde", default="", help="etiketle3.py çıktısı; insan etiketlerine eklenir")
ap.add_argument("--parca", type=int, default=1, help="veriyi bu kadar parçaya böl, her turda birini işle")
ap.add_argument("--dene", type=int, default=0, help="yalnız bu kadar adım (hız/bellek denemesi)")
a = ap.parse_args()

if a.ad == "ekin3_c":
    sys.exit(0)                                    # yerine ekin3 paketi geçti
torch.xpu.set_per_process_memory_fraction(.65)
torch.manual_seed(a.tohum)
r = np.random.default_rng(a.tohum)
B, ESKI = veri3.yukle3(), olcu.bolum()
C, DEV = B["egitim"], B["dev"]
YOL = os.path.join(BURASI, a.ad + ".pt")


def zemberek_ekleri():
    """Zemberek'in çözümündeki ek sınırları (öğretmen etiketi): cümle başına {belirteç no: [harf yerleri]}"""
    Z, R = pickle.load(open(os.path.join(V2, "zemberek.pkl"), "rb"))["egitim"], []
    for c, e, x in zip(C, ESKI["egitim"], Z):
        no, y = {t.bas: j for j, t in enumerate(c.belirtecler)}, {}
        for j, k in enumerate(e.kelimeler):
            z = x[j] if isinstance(x, list) else None
            if z and z[1] is not None and z[0] == k.metin and sum(len(q[1]) for q in z[1]) == len(k.metin):
                u = np.cumsum([len(q[1]) for q in z[1]])
                y[no[k.bas]] = sorted({int(v) for v in u if 0 < v < len(k.metin)})
        R.append(y)
    return R


EK = zemberek_ekleri()
siniflar = sinif_listesi(C)
no = sinif_no(siniflar)
if a.sozde:
    S = [Cumle3(t, [Belirtec(b, f, k, False, Sozde(l, s)) for b, f, k, l, s in T], d) for t, T, d in pickle.load(open(os.path.join(BURASI, a.sozde), "rb"))]
    C, EK = C + S, EK + [{}] * len(S)
c0 = torch.load(a.on, map_location="cpu", weights_only=False)
m = Ekin3(c0["ayar"]["d"], c0["ayar"]["n"], siniflar, a.birak, a.kat)
eksik = m.load_state_dict({k: v.float() for k, v in c0["model"].items() if k != "son"}, strict=False)
print("yeni katmanlar:", eksik.missing_keys, "| kullanılmayan:", eksik.unexpected_keys)
print({k: len(v) for k, v in siniflar.items()}, round(sum(p.numel() for p in m.parameters()) / 1e6, 2), "M parametre", flush=True)
m.to("xpu")

W1 = [p for p in m.parameters() if p.ndim >= 2]
W2 = [p for p in m.parameters() if p.ndim < 2]
opt = torch.optim.AdamW([{"params": W1, "weight_decay": .03}, {"params": W2, "weight_decay": 0.0}], lr=a.lr, betas=(.9, .98))
ema = {n: p.detach().clone() for n, p in m.state_dict().items()}
adim, bas_tur, iyi = 0, 0, -1.0
if os.path.exists(YOL + ".devam") and not a.dene:
    q = torch.load(YOL + ".devam", map_location="cpu", weights_only=False)
    m.load_state_dict(q["m"])
    opt.load_state_dict(q["o"])
    ema = {n: v.to("xpu") for n, v in q["ema"].items()}
    adim, bas_tur, iyi = q["adim"], q["tur"], q["iyi"]
    print("devam: tur", bas_tur, flush=True)

uzunluk = np.array([len(c.metin) for c in C])


def yiginlar(tur=0):
    """Benzer boydaki cümleler bir arada, yığın başına en çok a.karakter harf"""
    P, q, mx = [], [], 0
    I = np.arange(tur % a.parca, len(C), a.parca)
    for i in I[np.argsort(uzunluk[I] + r.normal(0, 4, len(I)) + r.random(len(I)))]:
        yeni = max(mx, uzunluk[i] + 18)
        if q and yeni * (len(q) + 1) > a.karakter:
            P.append(q)
            q, yeni = [], uzunluk[i] + 18
        q.append(i)
        mx = yeni
    return P + [q]


KIPLER = ["temiz", "ascii", "buyuk", "kucuk", "hata1", "hata"]
KIP_P = [a.temiz] + [(1 - a.temiz) * z for z in (.25, .05, .1, .25, .35)]


def hazirla(q):
    kip = r.choice(KIPLER, p=KIP_P, size=len(q))
    O = [boz(C[i], r, k) for i, k in zip(q, kip)]
    p = paketle(O, [DERLEM.index(C[i].derlem) if r.random() > .3 else 0 for i in q], [C[i] for i in q], no)
    E = np.full(p["X"].shape, -1.0, np.float32)
    for s, (i, k) in enumerate(zip(q, kip)):
        if k in ("hata1", "hata"):
            continue
        for j, yer in EK[i].items():
            b, z, _ = O[s][1][j]
            E[s, ONEK + b + 1:ONEK + z] = 0
            for u in yer:
                E[s, ONEK + b + u] = 1
    p["E"] = E
    return p


DEV_O = {"temiz": [(c.metin, [(t.bas, t.bas + len(t.metin), t.kok) for t in c.belirtecler]) for c in DEV]}
DEV_O["hata1"] = eski_bozuk(DEV, ESKI["dev"], "hata1")
DEV_O["ascii"] = eski_bozuk(DEV, ESKI["dev"], "ascii")


def dev_olc(ad, tam=False):
    m.eval()
    s = {"?": olc3(DEV, coz(m, DEV_O["temiz"])), "*": olc3(DEV, coz(m, DEV_O["temiz"], [c.derlem for c in DEV]))}
    yaz(ad + " dev", s["?"])
    yaz(ad + " dev (derlemi bilerek)", s["*"])
    if tam:
        for k in ("ascii", "hata1"):
            yaz(f"{ad} dev {k}", olc3(DEV, coz(m, DEV_O[k], [c.derlem for c in DEV])))
    m.train()
    return s["?"]["ekli_kok"] + s["*"]["hepsi"]


toplam = len(yiginlar()) * a.tur
t0, son5 = time.time(), []
print("adım/tur", toplam // a.tur, flush=True)
for tur in range(bas_tur, a.tur):
    P = yiginlar(tur)
    r.shuffle(P)
    for q in P:
        p = {k: torch.from_numpy(v).to("xpu") for k, v in hazirla(q).items()}
        lr = a.lr * min((adim + 1) / 300, 1) * max(.02, 1 - adim / toplam)
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast("xpu", dtype=torch.bfloat16):
            y = m(p["X"], p["D"], p["K"])
        kk, kl, ke, kt, ko = kayiplar(y, p, m.boyut)
        mm = (p["E"] >= 0).float()
        kz = (F.binary_cross_entropy_with_logits(y[1], p["E"].clamp(min=0), reduction="none") * mm).sum() / mm.sum().clamp(min=1)
        (kk + .3 * kz + a.w_lemma * (kl + ke) + a.w_etiket * (kt + ko)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        adim += 1
        if adim % 4 == 0:
            with torch.no_grad():
                for n, v in m.state_dict().items():
                    ema[n].lerp_(v.float(), .02)
        if adim % 50 == 0:
            son5.append([x.item() for x in (kk, kl, ke, kt, ko)])
            if not np.isfinite(son5[-1]).all():
                sys.exit("!! NaN")
        if adim % 250 == 0:
            o = np.mean(son5[-5:], 0)
            print(f"adım {adim}/{toplam} | {(time.time() - t0) / 60:.1f} dk | kök {o[0]:.3f} lemma {o[1]:.4f} ekle {o[2]:.4f} tür {o[3]:.3f} etiket {o[4]:.3f} | {torch.xpu.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if a.dene and adim >= a.dene:
            dev_olc("deneme")
            sys.exit(f"deneme bitti {time.time() - t0:.0f} sn")
    ham = {n: v.detach().clone() for n, v in m.state_dict().items()}
    for ad, w in (("ham", ham), ("ema", ema)):
        m.load_state_dict(w)
        s = dev_olc(f"tur {tur} {ad}", tam=ad == "ema")
        if s > iyi:
            iyi = s
            torch.save({"model": {n: v.half() for n, v in m.state_dict().items()}, "ayar": {**c0["ayar"], "kat": a.kat}, "siniflar": siniflar, "dev": s}, YOL)
    m.load_state_dict(ham)
    torch.save({"m": ham, "o": opt.state_dict(), "ema": ema, "adim": adim, "tur": tur + 1, "iyi": iyi}, YOL + ".devam.tmp")
    os.replace(YOL + ".devam.tmp", YOL + ".devam")
os.remove(YOL + ".devam")
print("bitti", iyi, flush=True)
