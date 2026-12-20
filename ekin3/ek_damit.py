"""Ek sınırı damıtma: öğrencinin "ek" başı (kökten sonraki ek|ek sınırları) öğretmenin (EKİN-3a) çıktısından öğrenilir.
egit.py bu başa kayıp vermiyor; EKİN-3a onu EKİN-2'den hazır aldı, sıfırdan eğitilen kum saati modeli (3h) ise hiç öğrenmedi.
    python -m ekin3.ek_damit --ogrenci ekin3/ekin3h.pt --ogretmen ekin3/ekin3a.pt --cikti ekin3/ekin3h_ek.pt
--govde 0: gövde donuk, yalnız ek başı eğitilir (öteki çıktılar hiç değişmez)."""
import argparse
import os
import pickle
import time
import numpy as np
import torch
import torch.nn.functional as F
from .ag import DERLEM, ONEK, yukle
from .veri import BURASI, girdi

ap = argparse.ArgumentParser()
ap.add_argument("--ogrenci", required=True)
ap.add_argument("--ogretmen", required=True)
ap.add_argument("--cikti", required=True)
ap.add_argument("--adim", type=int, default=6000)
ap.add_argument("--yigin", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--govde", type=float, default=0.0, help="gövdenin öğrenme oranı çarpanı; 0 = donuk")
ap.add_argument("--parca", default="0,1", help="ogrk_<n>.pkl dosyaları (metin kaynağı)")
a = ap.parse_args()
torch.xpu.set_per_process_memory_fraction(0.6)
torch.manual_seed(0)

M = []
for n in a.parca.split(","):
    with open(os.path.join(BURASI, f"ogrk_{n}.pkl"), "rb") as f:
        M += [(c.metin, DERLEM.index(c.derlem) if c.derlem in DERLEM else 1) for c in pickle.load(f) if 3 <= len(c.metin) <= 400]
q = np.random.default_rng(0)
q.shuffle(M)
SINA, M = M[:512], M[512:]
print(len(M), "cümle", flush=True)

ogr = yukle(a.ogretmen, "xpu")
m = yukle(a.ogrenci, "xpu")
for p in ogr.parameters():
    p.requires_grad_(False)
ek = list(m.ek.parameters())
ekid = {id(p) for p in ek}
govde = [p for p in m.parameters() if id(p) not in ekid]
for p in govde:
    p.requires_grad_(a.govde > 0)
gruplar = [{"params": ek, "lr": a.lr, "c": 1.0}] + ([{"params": govde, "lr": a.lr * a.govde, "c": a.govde}] if a.govde > 0 else [])
opt = torch.optim.AdamW(gruplar, weight_decay=0.01)
m.train() if a.govde > 0 else m.eval()


def yigin(S):
    X, D = girdi([s for s, _ in S], [d for _, d in S])
    harf = np.zeros(X.shape, bool)
    for i, (s, _) in enumerate(S):
        h = np.array([c.isalpha() for c in s], bool)
        harf[i, ONEK + 1:ONEK + len(s)] = h[1:] & h[:-1]                            # kelime içi: önceki ve bu harf
    return torch.from_numpy(X).to("xpu"), torch.from_numpy(D).to("xpu"), torch.from_numpy(harf).to("xpu")


def hedef(X, D):
    with torch.no_grad(), torch.autocast("xpu", dtype=torch.bfloat16):
        return ogr.harfler(X, D)[1]["ek"].sigmoid()


def sina():
    m.eval()
    uy = top = tam = n = 0
    with torch.no_grad():
        for i in range(0, len(SINA), a.yigin):
            X, D, harf = yigin(SINA[i:i + a.yigin])
            t = hedef(X, D) > .5
            with torch.autocast("xpu", dtype=torch.bfloat16):
                o = m.harfler(X, D)[1]["ek"] > 0
            uy += ((o == t) & harf).sum().item()
            top += harf.sum().item()
            tam += (((t | o) & harf) & (o != t)).sum().item()
            n += (t & harf).sum().item()
    if a.govde > 0:
        m.train()
    return 100 * uy / top, tam, n


print("başta: harf uyumu %%%.2f, ayrışan sınır %d / öğretmen sınırı %d" % sina(), flush=True)
t0, kay = time.time(), []
for adim in range(a.adim):
    S = [M[j] for j in q.integers(0, len(M), a.yigin)]
    X, D, harf = yigin(S)
    t = hedef(X, D)
    for g in opt.param_groups:
        g["lr"] = a.lr * g["c"] * min((adim + 1) / 200, 1) * max(.05, 1 - adim / a.adim)
    with torch.autocast("xpu", dtype=torch.bfloat16):
        o = m.harfler(X, D)[1]["ek"]
    k = (F.binary_cross_entropy_with_logits(o.float(), t.float(), reduction="none") * harf).sum() / harf.sum().clamp(min=1)
    k.backward()
    torch.nn.utils.clip_grad_norm_([p for g in gruplar for p in g["params"]], 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    kay.append(k.item())
    if (adim + 1) % 500 == 0:
        print("adım %d  kayıp %.4f  %.1f dk  | harf uyumu %%%.2f, ayrışan %d / %d" % ((adim + 1, np.mean(kay[-500:]), (time.time() - t0) / 60) + sina()), flush=True)

c = torch.load(a.ogrenci, map_location="cpu", weights_only=False)
c["model"] = {k: v.half().cpu() for k, v in m.state_dict().items()}
torch.save(c, a.cikti)
print("bitti", a.cikti, flush=True)
