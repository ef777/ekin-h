"""Etiketsiz metni (wiki+forum) ikili öğretmenle (EKİN-2 + güçlü zeyrek) etiketler. Emin olunmayan kelime (<.7) atılır. Dev/test/dış test cümleleri hariç."""
import os, sys, re, time, pickle; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.getcwd())
import numpy as np, torch
from veri import *
def ana():
    import ince as I, rakip as R; from son_olc import zey_puan; from bolucu_kelime import yukle
    N = int(sys.argv[2]); r = np.random.default_rng(7); D = np.memmap("../veri/egitim.bin", np.uint8, "r"); duz = lambda m: re.sub(r"\W+", "", kucuk(m)); yasak = {duz(c.metin) for b in ("dev", "test", "dis") for c in R.B[b]}; C, gor = [], set(); t = time.time()
    while len(C) < N:
        o = int(r.integers(0, len(D) - 200_000)); p = D[o:o + 100_000].tobytes().decode("utf-8", "ignore").replace("\0", "\n")
        for s in re.split(r"(?<=[.!?…])\s+|\n+", p)[1:-1]:
            s = s.strip(); d = duz(s)
            if not 25 <= len(s) <= 220 or d in yasak or d in gor or sum(h in "çğıöşü " for h in s) < 3 or sum(h.isalpha() or h == " " for h in s) < .85 * len(s): continue
            K = [Kelime(m.start(), m.group(), len(m.group()), "", "") for m in re.finditer(f"(?<![\\w'’])[{HARF}]{{2,}}(?![\\w])", s)]
            if len(K) >= 3: gor.add(d); C.append(Cumle(s, K, "?"))
    C = C[:N]; print(len(C), "cümle", sum(len(c.kelimeler) for c in C), "kelime", round(time.time() - t), "sn", flush=True); R.Z.update(zeyrek_coz([k.metin for c in C for k in c.kelimeler], "zeyrek_buyuk.pkl")); print("zeyrek bitti", round(time.time() - t), flush=True)
    torch.xpu.set_per_process_memory_fraction(.6); m = yukle(sys.argv[1]); O, n, q = [], 0, 0
    for i in range(0, N, 20000):
        P = C[i:i + 20000]; A = I.puanla(m, P, "temiz", parti=64); Z = zey_puan(P)
        for c, p, z in zip(P, A, Z):
            K = []
            for k, (v, _, _), y in zip(c.kelimeler, p, z):
                s = np.array([v[j] + .5 * max(y.get(j + 1, -9.0), -9.0) for j in range(len(v))]); s = np.exp(s - s.max()); s /= s.sum(); n += 1
                if s.max() >= .7: q += 1; K.append(tuple(k._replace(kok=int(s.argmax()) + 1)))
            if K: O.append((c.metin, K, "?"))
        print(i + len(P), round(time.time() - t), "sn; tutulan %", round(100 * q / n, 1), flush=True)
    pickle.dump(O, open("sozde.pkl", "wb")); print("bitti", len(O))
if __name__ == "__main__": ana()
