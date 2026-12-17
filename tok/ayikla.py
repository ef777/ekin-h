"""egitim.bin + web_egitim.bin -> egitim_tok.bin: aynı belge bir kez; test metinleriyle uzun paragraf paylaşan belge atılır."""
import hashlib
import random
h = lambda b: hashlib.blake2b(b, digest_size=8).digest()
test = set()
for t in ("t_web.bin", "t_wiki.bin", "t_haber.bin"):
    for d in open(t, "rb").read().split(b"\0"):
        test |= {h(p.strip()) for p in d.split(b"\n") if len(p) > 80}
print(len(test), "test paragrafı")
gor, n, tekrar, sizan, B = set(), 0, 0, 0, 0
r = random.Random(0)
with open("egitim_tok.bin", "wb") as o:
    K = []
    for y in ("../veri/egitim.bin", "web_egitim.bin"):
        kalan = b""
        with open(y, "rb") as f:
            while True:
                b = f.read(1 << 26)
                D = (kalan + b).split(b"\0")
                kalan = D.pop() if b else b""
                for d in D:
                    if len(d) < 200:
                        continue
                    k = h(d.strip())
                    if k in gor:
                        tekrar += 1
                        continue
                    gor.add(k)
                    P = [h(p.strip()) for p in d.split(b"\n") if len(p) > 80]
                    if any(p in test for p in P):
                        sizan += 1
                        continue
                    if P and P[0] in gor:                        # aynı uzun paragrafla başlayan kopya sayfa
                        tekrar += 1
                        continue
                    gor |= set(P[:1])
                    d = d.decode("utf-8", "ignore").encode()
                    o.write(d + b"\0")
                    n += 1
                    B += len(d)
                if not b:
                    break
print(n, "belge", B / 1e9, "GB; tekrar", tekrar, "; testle örtüşen", sizan)
