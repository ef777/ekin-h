"""Eşli testler, derlem kırılımı, insan-insan uyumu."""
import os, pickle, collections, json; os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch; import ince as I, rakip as R; from son_olc import *; from zemberek_puan_f import ilk
torch.xpu.set_per_process_memory_fraction(.5); m = yukle("son1.pt"); ZB = pickle.load(open("zemberek.pkl", "rb")); R2 = pickle.load(open("rakip2.pkl", "rb"))[0]; SON = {}; TP = {}
H = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
for c in B["egitim"]:
    for k in c.kelimeler: H[kucuk(k.metin)][c.derlem][k.kok] += 1
for b in ("test", "dis"):
    C = B[b]; T = {"EKİN-2": enb(I.puanla(m, C, "temiz")), "Zemberek": [[ilk(x[j] if isinstance(x, list) else None, k) for j, k in enumerate(c.kelimeler)] for c, x in zip(C, ZB[b])], "güçlü zeyrek": R.tahmin(Wz, C), "güçlü Zemberek+zeyrek": R2[b][1], "zeyrek": [[R.uzun(k.metin) for k in c.kelimeler] for c in C]}; TP[b] = T
    S = {a: tablo(C, t) for a, t in T.items()}; e = S["EKİN-2"][:, 1] == 1; n = len(C); cm = S["EKİN-2"][:, 0]; r = np.random.default_rng(0); Q = [r.integers(0, n, n) for _ in range(2000)]; t = np.bincount(cm[e], minlength=n)
    for a in T:
        if a == "EKİN-2": continue
        for ad, mask in (("ekli", e), ("tümü", e | ~e)):
            tt = np.bincount(cm[mask], minlength=n); d = np.bincount(cm[mask], S["EKİN-2"][mask, 2] - S[a][mask, 2].astype(float), n); z = [100 * d[q].sum() / tt[q].sum() for q in Q]; h0, h1 = 1 - S["EKİN-2"][mask, 2].mean(), 1 - S[a][mask, 2].mean(); g0, g1 = 1 - S["EKİN-2"][mask, 3].mean(), 1 - S[a][mask, 3].mean()
            SON[f"{b}|{ad}|{a}"] = dict(fark=100 * d.sum() / tt.sum(), alt=np.percentile(z, 2.5), ust=np.percentile(z, 97.5), kat=h1 / h0, kat_hosgoru=g1 / g0); print(f"{b} {ad:5s} EKİN-2 - {a:24s} {100*d.sum()/tt.sum():+.2f} puan [{np.percentile(z,2.5):+.2f}, {np.percentile(z,97.5):+.2f}]  hata {h1/h0:.2f} kat az (hoşgörülü {g1/g0:.2f})")
    for dr in sorted({c.derlem for c in C}):
        s = np.array([c.derlem == dr for c in C])[cm] & e; print("  ", dr, int(s.sum()), {a: round(100 * S[a][s, 2].mean(), 1) for a in S})
    # insan-insan: başka derlemin insanları aynı kelimeye (≥3 örnek) çoğunlukla hangi kökü vermiş?
    say = collections.Counter()
    for c, p in zip(C, T["EKİN-2"]):
        for k, q in zip(c.kelimeler, p):
            if len(k.metin) < 4 or k.kok == len(k.metin): continue
            top = collections.Counter()
            for d, s in H[kucuk(k.metin)].items():
                if d != c.derlem: top += s
            if sum(top.values()) >= 3: say["n"] += 1; say["insan"] += top.most_common(1)[0][0] == k.kok; say["ekin"] += q == k.kok
    print("  başka derlemin insan çoğunluğu, aynı kelimeler:", say["n"], "insan %.1f  EKİN-2 %.1f" % (100 * say["insan"] / say["n"], 100 * say["ekin"] / say["n"])); SON[f"{b}|insan"] = dict(say)
json.dump(SON, open("analiz.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float); pickle.dump(TP, open("tahmin.pkl", "wb"))
X = collections.Counter()
for c, p in zip(B["test"], TP["test"]["EKİN-2"]):
    for k, q in zip(c.kelimeler, p):
        if len(k.metin) >= 4 and k.kok < len(k.metin) and q != k.kok: w = kucuk(k.metin); X[(w[:q] + "|" + w[q:], w[:k.kok] + "|" + w[k.kok:], c.derlem)] += 1
print(X.most_common(25)); r = np.random.default_rng(1); L = list(X); print([L[i] for i in r.choice(len(L), 40, replace=False)])
