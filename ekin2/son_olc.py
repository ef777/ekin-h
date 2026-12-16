"""Bütün sistemler, aynı cümleler. python son_olc.py dev|son <model.pt> [...]   ('son' = test + dış test; ayarlar dev'de sabitlendikten sonra)
Ana ölçü KATI: o cümledeki insan etiketi. İkincil HOŞGÖRÜLÜ: bu kelimeye eğitim derlemlerinden birinde (en az 2 kez) verilmiş kök de kabul."""
import sys, pickle, collections, json, time, os; os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import ince as I, rakip as R; from veri import *; from olcu import *; from bolucu_kelime import yukle
B = R.B; Wz = pickle.load(open("rakip.pkl", "rb"))[1]; KAB = collections.defaultdict(collections.Counter); GOR = set()
for c in B["egitim"]:
    for k in c.kelimeler: KAB[kucuk(k.metin)][(c.derlem, k.kok)] += 1; GOR.add(kucuk(k.metin))
kabul = lambda w, p: any(q == p and n >= 2 for (_, q), n in KAB.get(w, {}).items())
def zey_puan(C):                                        # güçlü zeyrek: aday -> log olasılık
    X, off, g, _, kon, w = R.hazirla(C); 
    with torch.no_grad(): s = torch.nn.functional.embedding_bag(X, Wz, off, mode="sum")[:, 0].numpy()
    D = [{} for _ in range(w)]; [D[a].__setitem__(int(k), float(v)) for a, k, v in zip(g.numpy(), kon, s)]
    for d in D:
        m = max(d.values()); z = np.log(sum(np.exp(v - m) for v in d.values())) + m
        for k in d: d[k] -= z
    it = iter(D); return [[next(it) for _ in c.kelimeler] for c in C]
def karma(P, Z, lam): return [[int(np.argmax([v[i] + lam * max(z.get(i + 1, -9.0), -9.0) for i in range(len(v))])) + 1 for (v, _, _), z in zip(p, q)] for p, q in zip(P, Z)]
enb = lambda P: [[int(v.argmax()) + 1 for v, _, _ in p] for p in P]
def ort(L): return [[(np.mean([np.exp(x[i][j][0]) for x in L], 0).clip(1e-9), L[0][i][j][1], L[0][i][j][2]) for j in range(len(L[0][i]))] for i in range(len(L[0]))]
logla = lambda P: [[(np.log(v), w, g) for v, w, g in p] for p in P]
def tablo(C, T, boz=None):
    """satır: cümle no, ekli mi, katı, hoşgörülü, görülmüş mü"""
    S = []
    for i, (c, t) in enumerate(zip(C, T)):
        for j, (k, p) in enumerate(zip(c.kelimeler, t)):
            if len(k.metin) < 4: continue
            g = boz[i][j][2] if boz else k.kok; ok = p == g; S.append((i, k.kok < len(k.metin), ok, ok or (not boz and kabul(kucuk(k.metin), p)), kucuk(k.metin) in GOR))
    return np.array(S, dtype=np.int32)
def ozet(S, tek=200):
    e = S[:, 1] == 1; r = np.random.default_rng(0); n = S[:, 0].max() + 1; d, t = np.bincount(S[e, 0], S[e, 2], n), np.bincount(S[e, 0], minlength=n); b = [(lambda q: 100 * d[q].sum() / t[q].sum())(r.integers(0, n, n)) for _ in range(tek)]; f = lambda m, s=2: float(100 * S[m, s].mean()) if m.any() else None
    return dict(ekli=f(e), ekli_alt=float(np.percentile(b, 2.5)), ekli_ust=float(np.percentile(b, 97.5)), tum=f(S[:, 0] >= 0), yalin=f(~e), ekli_hosgoru=f(e, 3), tum_hosgoru=f(S[:, 0] >= 0, 3), ekli_yeni=f(e & (S[:, 4] == 0)), n_ekli=int(e.sum()), n_yeni=int((e & (S[:, 4] == 0)).sum()))
def yaz(ad, o): print(f"{ad:46s} ekli {o['ekli']:5.2f} [{o['ekli_alt']:.1f}-{o['ekli_ust']:.1f}] tümü {o['tum']:5.2f} yalın {o['yalin']:5.2f} | hoşgörülü ekli {o['ekli_hosgoru']:5.2f} | hiç görülmemiş {o['ekli_yeni']:5.2f} (n {o['n_yeni']})", flush=True)
if __name__ == "__main__":
    kip, yollar = sys.argv[1], sys.argv[2:]; torch.xpu.set_per_process_memory_fraction(.6); M = [yukle(y) for y in yollar]; SON = {}; ZB = pickle.load(open("zemberek.pkl", "rb")); from zemberek_puan_f import ilk
    R2 = pickle.load(open("rakip2.pkl", "rb"))[0]; lam = None
    for b in (["dev"] if kip == "dev" else ["dev", "test", "dis"]):
        C = B[b]; L = [I.puanla(m, C, "temiz") for m in M]; P = logla(ort(L)); Z = zey_puan(C)
        if lam is None: lam = max((0, .1, .2, .3, .5, .7, 1.0), key=lambda q: tablo(C, karma(P, Z, q))[:, 2].mean()); print("karma ağırlığı (dev):", lam)
        S = {"zeyrek (en uzun kök)": [[R.uzun(k.metin) for k in c.kelimeler] for c in C], "Zemberek (cümle çözümleyici)": [[ilk(x[j] if isinstance(x, list) else None, k) for j, k in enumerate(c.kelimeler)] for c, x in zip(C, ZB[b])], "güçlendirilmiş zeyrek": R.tahmin(Wz, C), "güçlendirilmiş Zemberek+zeyrek": R2[b][1]}
        for y, l in zip(yollar, L): S["EKİN-2 " + y] = enb(l)
        if len(M) > 1: S[f"EKİN-2 x{len(M)}"] = enb(P)
        S["EKİN-2 + güçlü zeyrek (karma)"] = karma(P, Z, lam); Q = [I.puanla(m, C, "temiz", "*") for m in M]; S["EKİN-2 (derlemi bilerek)"] = enb(logla(ort(Q))); print("==", b)
        for ad, T in S.items(): o = ozet(tablo(C, T)); SON[f"{b}|temiz|{ad}"] = o; yaz(ad, o)
        for k in ("ascii", "hata1"): X = logla(ort([I.puanla(m, C, k) for m in M])); o = ozet(tablo(C, enb(X), X)); SON[f"{b}|{k}|EKİN-2"] = o; yaz(f"{k}: EKİN-2", o)
    json.dump(SON, open(f"sonuc_{kip}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
