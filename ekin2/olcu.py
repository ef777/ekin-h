"""Ölçüler. tahmin: [[ilk sınır (harf), yoksa kelime boyu] ...] cümle x kelime. Yalnız 4+ harfli kelimeler sayılır."""
import pickle, os
from veri import Cumle, Kelime, BURASI
def bolum():
    return {b: [Cumle(m, [Kelime(*k) for k in K], d) for m, K, d in C] for b, C in pickle.load(open(os.path.join(BURASI, "bolumler.pkl"), "rb")).items()}
def olc(C, T, sec=None):
    n = d = e = ed = y = yd = 0
    for c, t in zip(C, T):
        for k, p in zip(c.kelimeler, t):
            if len(k.metin) < 4 or (sec and not sec(k, c)): continue
            ok = p == k.kok; n += 1; d += ok
            if k.kok < len(k.metin): e += 1; ed += ok
            else: y += 1; yd += ok
    return {"ekli": 100 * ed / max(e, 1), "yalin": 100 * yd / max(y, 1), "tum": 100 * d / max(n, 1), "n": n, "ekli_n": e}
def satir(ad, r): print(f"{ad:44s} ekli %{r['ekli']:5.2f} | yalın %{r['yalin']:5.2f} | tümü %{r['tum']:5.2f}  (n {r['n']}, ekli {r['ekli_n']})", flush=True)
