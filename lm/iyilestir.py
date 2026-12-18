"""Sohbet eğitimi: \\1 soru \\2 cevap \\0. En iyi turun ağırlığı saklanır.
python iyilestir.py <koşu klasörü> <veri klasörü> <tokenizer.ekt> [tur]"""
import csv
import json
import os
import random
import sys
import time
import numpy as np
import torch
from ag import kaydet, uret, yukle
from ekintok import Tokenizer
KOSU, VERI, EKT = sys.argv[1:4]
TUR = int(sys.argv[4]) if len(sys.argv) > 4 else 3
CIHAZ = "cuda" if torch.cuda.is_available() else "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() and not os.environ.get("CPU") else "cpu"
BURASI = os.path.dirname(os.path.abspath(__file__))
r = random.Random(0)
KLAV = {"a": "sq", "e": "wr", "i": "uo", "n": "bm", "r": "et", "l": "kş", "k": "jl", "d": "sf", "m": "nö", "t": "ry", "s": "ad", "y": "tu", "u": "yı", "o": "ıp", "b": "vn"}
ASC = str.maketrans("ığşçöüİĞŞÇÖÜ", "igscouIGSCOU")


def boz(s, harfsiz=.5, oran=.12):
    """gündelik yazım: aksansız, küçük harf, noktasız, yer yer harf hatası"""
    K = []
    for w in s.split(" "):
        if len(w) > 3 and r.random() < oran:
            i, z = r.randrange(1, len(w) - 1), r.random()
            w = w[:i] + w[i + 1:] if z < .4 else w[:i] + w[i + 1] + w[i] + w[i + 2:] if z < .7 else w[:i] + r.choice(KLAV.get(w[i], w[i])) + w[i + 1:]
        K.append(w)
    s = " ".join(K)
    if r.random() < harfsiz:
        s = s.translate(ASC)
    if r.random() < .6:
        s = s.replace("I", "ı").replace("İ", "i").lower()
    return s.rstrip(" .?!") if r.random() < .5 else s


S = []
for x in csv.DictReader(open(VERI + "/merve.csv", encoding="utf-8")):
    a, b, c = ((x[k] or "").strip() for k in ("talimat", " giriş", " çıktı"))
    if len(a) > 5 and 1 < len(c) < 2500:
        S.append((a + ("\n" + b if b and b.lower() not in ("yok", "giriş yok", "<noinput>", "n/a") else ""), c))
n1 = len(S)
try:
    import pyarrow.parquet as pq
    A = [(x["inputs"].strip(), x["targets"].strip()) for x in pq.read_table(VERI + "/aya.parquet").to_pylist() if x["language_code"] == "tur"]
except Exception as e:
    print("aya okunamadı", e)
    A = []
r.shuffle(S)
r.shuffle(A)
S, A, DOG = S[400:], A[100:], S[:400] + A[:100]                       # doğrulama soruları eğitimde yok
C = sorted({c for _, c in S if 30 < len(c) < 160 and "\n" not in c and c[0].isupper() and c[-1] == "."})
r.shuffle(C)
DUZ = [(r.choice(["Şu cümleyi düzelt: ", "Yazım hatalarını düzelt: ", "Bunu doğru yaz: "]) + boz(c, .6, .3), c) for c in C[:6000]]
KOK = [x.split("\t") for x in open(BURASI + "/kokler.tsv", encoding="utf-8").read().split("\n") if x]
KOK = [(r.choice([f"{w} kelimesinin kökü nedir?", f"\"{w}\" kelimesinin kökü ne?", f"{w} kelimesini kökü ve ekleriyle ayır."]), f"Kökü \"{w[:int(n)]}\", aldığı ek \"-{w[int(n):]}\".") for w, n in KOK]
KIM = [tuple(x) for x in json.load(open(BURASI + "/kimlik.json", encoding="utf-8"))]
S += A * 2 + DUZ + KOK + KIM * 12
S = [(boz(a) if r.random() < .25 and not a.startswith(("Şu cümleyi", "Yazım", "Bunu")) else a, c) for a, c in S]
S = S[:int(os.environ.get("KISA", 10 ** 9))]
print(f"{len(S)} örnek (talimat {n1}, aya {len(A)}x2, düzeltme {len(DUZ)}, kök {len(KOK)}, tanışma {len(KIM)}x12)", flush=True)
t = Tokenizer(EKT)
m = yukle(KOSU + "/taban.pt", CIHAZ)
T, B = m.ayar["T"], 16 if CIHAZ == "cuda" else 4


def paket(L, karistir):
    """örnekler art arda dizilir; yalnız cevap parçaları öğretilir"""
    L = list(L)
    if karistir:
        r.shuffle(L)
    a, b = t.toplu([x for x, _ in L]), t.toplu([y for _, y in L])
    X, Y = [], []
    for p, q in zip(a, b):
        if len(p) + len(q) + 4 > T:
            continue
        X += [0, 1, *p, 2, *q, 0]
        Y += [-100] * (len(p) + 2) + [*q, 0, -100]
    X, Y = np.array(X, np.int64), np.array(Y, np.int64)
    n = len(X) // T * T
    return torch.from_numpy(X[:n]).view(-1, T), torch.from_numpy(Y[:n]).view(-1, T)


def bedel(x, y):
    with torch.autocast(CIHAZ, dtype=torch.bfloat16, enabled=CIHAZ != "cpu"):
        return m(x.to(CIHAZ), y.to(CIHAZ)).sum(), int((y >= 0).sum())


def dogrula():
    m.eval()
    with torch.no_grad():
        P = [bedel(x, y) for x, y in zip(*(z.split(B) for z in paket(DOG, False)))]
    return float(sum(p[0] for p in P)) / sum(p[1] for p in P)


o = torch.optim.AdamW(m.parameters(), lr=1e-4, betas=(.9, .95), weight_decay=.01)
en, adim, t0 = (dogrula(), 0), 0, time.time()
print(f"başlangıç doğrulama {en[0]:.4f}", flush=True)
P = [paket(S, True) for _ in range(TUR)]
N = sum(-(-len(x) // B) for x, _ in P)
for tur, (X, Y) in enumerate(P, 1):
    m.train()
    for x, y in zip(X.split(B), Y.split(B)):
        for g in o.param_groups:
            g["lr"] = 1e-4 * min((adim + 1) / 50, 1) * max(.05, 1 - adim / N)
        k, n = bedel(x, y)
        (k / max(n, 1)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        o.step()
        o.zero_grad(set_to_none=True)
        adim += 1
        if adim % 50 == 0:
            print(f"adım {adim}/{N} | kayıp {float(k) / max(n, 1):.3f} | {time.time() - t0:.0f} sn", flush=True)
    d = dogrula()
    print(f"== tur {tur}: doğrulama {d:.4f}", flush=True)
    if d < en[0]:
        en = (d, tur)
        kaydet(m, KOSU + "/sohbet.pt", bilgi=dict(tur=tur, dogrulama=d))
print("en iyi tur", en[1], flush=True)
if en[1]:
    m = yukle(KOSU + "/sohbet.pt", CIHAZ)
R = []
for s in ["Merhaba, sen kimsin?", "Türkiye'nin başkenti neresidir?", "sabah erken kalkmanin faydalari nelerdir", "Bana yağmur hakkında kısa bir şiir yaz.", "Şu cümleyi düzelt: cocuklar bahcede top oynyor", "kitaplarımızdan kelimesinin kökü nedir?", "Evde yapabileceğim üç spor hareketi söyle.", "Bir arkadaşıma doğum günü mesajı yaz."]:
    c = t.coz(list(uret(m, [0, 1, *t.kodla(s), 2], 160, isi=.5)))
    R.append((s, c))
    print(f"\nSEN : {s}\nEKİN: {c}", flush=True)
json.dump(R, open(KOSU + "/ornekler.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
