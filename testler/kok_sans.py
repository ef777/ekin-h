import re, logging, random, collections, numpy as np, zeyrek
logging.disable(logging.WARNING); random.seed(0)
v = np.fromfile("veri/dogrulama.bin", dtype=np.uint8)
bel = [d[:2000].decode("utf-8", "ignore") for d in v.tobytes().split(b"\x00") if len(d) > 300][:300]
an = zeyrek.MorphAnalyzer(); C = {}
def altin(w):
    if w not in C:
        s = set()
        try:
            for p in an._parse(w):
                y = [x[1] for x in p.morphemes if x[1]]
                if "".join(y) == w.replace("İ", "i").replace("I", "ı").lower(): s.add((len(y[0]), tuple(np.cumsum([len(q) for q in y])[:-1].tolist())))
        except Exception: pass
        C[w] = s
    return C[w]
W = [w for d in bel for w in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşüâîû]+", d) if len(w) >= 4 and altin(w)]
yer = sum(len(w) - 1 for w in W) / len(W); print("kelime", len(W), "ic konum/kelime", round(yer, 2))
for ad, hedef in [("Bilge", .22), ("BPE32K", .38), ("a2", 1.11), ("a1", 2.59), ("a1 kaymis", 3.14), ("a2 kaymis", 1.59)]:
    c = collections.Counter()
    for w in W:
        ic = {i for i in range(1, len(w)) if random.random() < hedef / yer}; g = altin(w)
        b = max(g, key=lambda t: (2 * len(ic & set(t[1])) / max(len(ic) + len(t[1]), 1), -len(t[1])))
        c["kok"] += any(not any(0 < p < k for p in ic) for k, _ in g); c["tp"] += len(ic & set(b[1])); c["p"] += len(ic); c["r"] += len(b[1])
    P, R = c["tp"] / c["p"], c["tp"] / c["r"]; print(f"rastgele~{ad:10s} kok %{100*c['kok']/len(W):.1f} P {P:.3f} R {R:.3f} F1 {2*P*R/(P+R):.3f}")
