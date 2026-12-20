"""EKİN-3 eğitimi: bütün görevler birlikte.   python -m ekin3.egit --on <başlangıç ağırlığı> --ad <ad>
Ayar ve model seçimi yalnız dev ile. Tur sonunda kontrol noktası; aynı komut kaldığı yerden sürer."""
import argparse
import os
import pickle
import queue
import sys
import threading
import time
import numpy as np
import torch
import torch.nn.functional as F
from .ag import DERLEM, Ag, kaydet
from .coz import Ekin3
from .olc import dev_ozet
from .veri import BURASI, birlestir, boz, egitim_bloklari, hedefler, ornek_yap, siniflari_kur

ap = argparse.ArgumentParser()
ap.add_argument("--on", default="", help="başlangıç ağırlığı; boşsa sıfırdan")
ap.add_argument("--mimari", default="384,8,0,0,0,0", help="d,n,dw,nw,nb,dk  (kum saati, deneysel: 256,2,512,6,1,384)")
ap.add_argument("--sicak", type=int, default=300)
ap.add_argument("--ad", default="ekin3")
ap.add_argument("--tur", type=int, default=8)
ap.add_argument("--kat", type=int, default=3)
ap.add_argument("--karakter", type=int, default=9000)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--birak", type=float, default=.1)
ap.add_argument("--temiz", type=float, default=.45)
ap.add_argument("--sozde", type=int, default=0, help="öğretmenin etiketlediği ogr_<n>.pkl parçalarının sayısı; her turda bir parça")
ap.add_argument("--sozde_ad", default="ogr", help="sözde etiket dosyalarının öneki: ogr (BERTurk öğretmeni), ogrc (Cosmos)")
ap.add_argument("--sozde_oran", type=float, default=1.5, help="her turda insan etiketli cümle sayısının bu kadarı sözde etiketli cümle")
ap.add_argument("--derlem", default="", help="yalnız bu derlemler (virgüllü); üslup bilgisi hiç gizlenmez")
ap.add_argument("--komsu", type=float, default=.25, help="cümleler bu olasılıkla komşularıyla birleştirilir; --derlem ile birlikte komşular derlemdeki gerçek sıradadır")
ap.add_argument("--tohum", type=int, default=0)
ap.add_argument("--dene", type=int, default=0)
a = ap.parse_args()

torch.xpu.set_per_process_memory_fraction(.65)
torch.manual_seed(a.tohum)
r = np.random.default_rng(a.tohum)
YOL = os.path.join(BURASI, a.ad + ".pt")

HAM = egitim_bloklari()
siniflar, baglar = siniflari_kur(HAM)
no = {k: {v: i for i, v in enumerate(x)} for k, x in siniflar.items()}
bno = {g: i for i, g in enumerate(baglar)}
C = [ornek_yap(d, m, T, no, bno) for d, m, T in HAM]
del HAM
if a.derlem:
    C = [c for c in C if c.derlem in a.derlem.split(",")]
print(len(C), "cümle;", {k: len(v) for k, v in siniflar.items()}, len(baglar), "bağ türü", flush=True)


def agirlik_tasi(m, yol):
    """v3 modelinden ya da önceki bir EKİN-3'ten başlangıç; sınıf satırları ada göre eşlenir."""
    c = torch.load(yol, map_location="cpu", weights_only=False)
    W = {(k[2:] if k.startswith("g.") else k): v.float() for k, v in c["model"].items()}
    W = {k: v for k, v in W.items() if not k.startswith("harf.")}
    if "yaz.weight" not in W:
        W |= {f"{y}.{p}": W[f"{l}.{p}"].clone() for y, l in (("yaz", "lemma"), ("yaz_ekle", "ekle")) for p in ("weight", "bias")}
    eski, yeni = c["siniflar"], m.state_dict()
    for p in ("cikti.weight", "cikti.bias"):
        t, kay_e, kay_y = yeni[p].clone() * 0, sum(map(len, eski.values())), sum(m.boyut)
        e0 = y0 = 0
        for k in m.siniflar:
            for i, v in enumerate(m.siniflar[k]):
                if v in eski[k]:
                    for s in range(2):
                        t[s * kay_y + y0 + i] = W[p][s * kay_e + e0 + eski[k].index(v)]
            e0 += len(eski[k])
            y0 += len(m.siniflar[k])
        W[p] = t
    W = {k: v for k, v in W.items() if k in yeni and v.shape == yeni[k].shape}
    print("sıfırdan başlayan katmanlar:", sorted({k.split(".")[0] for k in yeni.keys() - W.keys()}), flush=True)
    m.load_state_dict(W, strict=False)
    return eski


d_, n_, dw_, nw_, nb_, dk_ = map(int, a.mimari.split(","))
m = Ag(d_, n_, a.kat, siniflar, baglar, a.birak, dw_, nw_, nb_, dk_)
if a.on:
    agirlik_tasi(m, a.on)
m.to("xpu")
print(round(sum(p.numel() for p in m.parameters()) / 1e6, 2), "M parametre", flush=True)

opt = torch.optim.AdamW([{"params": [p for p in m.parameters() if p.ndim >= 2], "weight_decay": .03},
                         {"params": [p for p in m.parameters() if p.ndim < 2], "weight_decay": 0.0}], lr=a.lr, betas=(.9, .98))
ema = {n: p.detach().clone() for n, p in m.state_dict().items()}
adim, bas_tur, iyi = 0, 0, -1.0
if os.path.exists(YOL + ".devam") and not a.dene:
    q = torch.load(YOL + ".devam", map_location="cpu", weights_only=False)
    m.load_state_dict(q["m"])
    opt.load_state_dict(q["o"])
    ema = {n: v.to("xpu") for n, v in q["ema"].items()}
    adim, bas_tur, iyi = q["adim"], q["tur"], q["iyi"]
    print("devam: tur", bas_tur, flush=True)

KIPLER, KIP_P = ["temiz", "ascii", "buyuk", "kucuk", "hata1", "hata"], [a.temiz] + [(1 - a.temiz) * z for z in (.25, .05, .1, .25, .35)]


def tur_verisi(tur):
    """İnsan etiketli bütün cümleler + sözde etiketlilerden bir pay; cümlelerin üçte biri komşu cümleyle birleştirilir."""
    q = np.random.default_rng((a.tohum, tur))
    D = list(C)
    if a.sozde:
        with open(os.path.join(BURASI, f"{a.sozde_ad}_{tur % a.sozde}.pkl"), "rb") as f:
            S = pickle.load(f)
        D += [S[i] for i in q.choice(len(S), min(len(S), int(a.sozde_oran * len(C))), replace=False)]
    if not a.derlem:
        q.shuffle(D)
    G = {}
    for c in D:
        G.setdefault(c.derlem, []).append(c)
    R = []
    for L in G.values():
        i = 0
        if a.derlem:
            u = int(q.integers(len(L)))
            L = L[u:] + L[:u]
        while i < len(L):
            n = int(q.integers(2, 7)) if q.random() < a.komsu else 1
            x = L[i:i + n]
            while len(x) > 1 and sum(len(c.metin) + 1 for c in x) > 430:
                x = x[:-1]
            R.append(birlestir(x) if len(x) > 1 else x[0])
            i += len(x)
    uz = np.array([len(c.metin) for c in R])
    P, y, mx = [], [], 0
    for i in np.argsort(uz + q.normal(0, 4, len(R)) + q.random(len(R))):
        yeni = max(mx, uz[i] + 18)
        if y and yeni * (len(y) + 1) > a.karakter:
            P.append([R[j] for j in y])
            y, yeni = [], uz[i] + 18
        y.append(i)
        mx = yeni
    P.append([R[j] for j in y])
    q.shuffle(P)
    return P


def hazirla(L, q):
    O = [boz(c, q, k) for c, k in zip(L, q.choice(KIPLER, p=KIP_P, size=len(L)))]
    return hedefler(L, O, [DERLEM.index(c.derlem) if a.derlem or q.random() > .3 else 0 for c in L])


def besle(P, tur):
    """Yığınlar ayrı iş parçacığında hazırlanır"""
    kuy = queue.Queue(8)

    def uret():
        q = np.random.default_rng((a.tohum, tur, 1))
        for L in P:
            kuy.put(hazirla(L, q))
        kuy.put(None)
    threading.Thread(target=uret, daemon=True).start()
    while (p := kuy.get()) is not None:
        yield p


def ce(x, y):
    return F.cross_entropy(x.flatten(0, -2), y.flatten(), ignore_index=-100) if (y >= 0).any() else x.sum() * 0


def kayiplar(p):
    h, o = m.harfler(p["X"], p["D"])
    sin, bp, ara = m.kelimeler(h, p["K"], p["AY"])
    MK = F.pad(p["K"], (1, 0))[..., :-1]                             # kök sonu adayları: bas+1 .. son
    lp = o["kok"][:, None].expand(-1, MK.shape[1], -1).masked_fill(MK < .5, -1e4).log_softmax(-1)
    bm = (p["BOL"] >= 0).float()
    k = {"kök": -(lp * MK * p["KOK"][:, None] * p["KV"][..., None]).sum() / p["KV"].sum().clamp(min=1),
         "bölme": (F.binary_cross_entropy_with_logits(o["bolme"], p["BOL"].clamp(min=0), reduction="none") * bm).sum() / bm.sum() * 5,
         "lemma": ce(o["lemma"], p["LEM"]) + ce(o["ekle"], p["EKLE"]), "yazım": ce(o["yaz"], p["YAZ"]) + ce(o["yaz_ekle"], p["YAZE"])}
    y = [ce(x, p["SIN"][..., i]) for i, x in enumerate(sin.split(m.boyut, -1))]
    k["etiket"] = .3 * sum(y)
    k["baş"] = 1.0 * ce(bp, p["BAS"])
    k["bağ"] = .5 * ce(m.bag(ara, p["BASM"]), p["BAG"])
    return k


toplam, t0, son = None, time.time(), []
for tur in range(bas_tur, a.tur):
    P = tur_verisi(tur)
    toplam = toplam or len(P) * a.tur
    if tur == bas_tur:
        print("adım/tur", len(P), flush=True)
    for p in besle(P, tur):
        p = {k: torch.from_numpy(v).to("xpu") for k, v in p.items()}
        for g in opt.param_groups:
            g["lr"] = a.lr * min((adim + 1) / a.sicak, 1) * max(.02, 1 - adim / toplam)
        with torch.autocast("xpu", dtype=torch.bfloat16):
            k = kayiplar(p)
        sum(k.values()).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        adim += 1
        if adim % 250 == 0 and os.environ.get("EKIN_BOSALT"):          # kapalı: kum saati modelinde A770 sürücüsünü çökertiyor (UR_RESULT_ERROR_UNKNOWN)
            torch.xpu.empty_cache()
        if adim % 4 == 0:
            with torch.no_grad():
                for n, v in m.state_dict().items():
                    ema[n].lerp_(v.float(), .02)
        if adim % 50 == 0:
            son.append([v.item() for v in k.values()])
            if not np.isfinite(son[-1]).all():
                sys.exit(f"!! NaN {dict(zip(k, son[-1]))}")
        if adim % 250 == 0 or a.dene and adim % 50 == 0:
            print(f"adım {adim}/{toplam} | {(time.time() - t0) / 60:.1f} dk | " + " ".join(f"{n} {v:.3f}" for n, v in zip(k, np.mean(son[-5:], 0))) + f" | {torch.xpu.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        if a.dene and adim >= a.dene:
            break
    ham = {n: v.detach().clone() for n, v in m.state_dict().items()}
    m.load_state_dict(ema)
    m.eval()
    s = dev_ozet(Ekin3(m, "xpu"), f"tur {tur}")
    if s > iyi:
        iyi = s
        kaydet(m, YOL, dev=s)
    m.load_state_dict(ham)
    m.train()
    if a.dene:
        break
    torch.save({"m": ham, "o": opt.state_dict(), "ema": ema, "adim": adim, "tur": tur + 1, "iyi": iyi}, YOL + ".devam.tmp")
    os.replace(YOL + ".devam.tmp", YOL + ".devam")
if os.path.exists(YOL + ".devam"):
    os.remove(YOL + ".devam")
print("bitti", iyi, flush=True)
