"""veri/kelime_say.tsv -> colab/ek_sozluk.tsv : kelime \t morfem uzunlukları (ilk = kök) \t H (eğitimden saklanan)"""
import logging, zlib, time
from multiprocessing import Pool
TR = str.maketrans({"İ": "i", "I": "ı"})
A = None
def kur():
    global A
    logging.disable(50); import zeyrek; A = zeyrek.MorphAnalyzer()
def coz(w):
    s = set()
    try:
        for p in A._parse(w):
            y = [x[1] for x in p.morphemes if x[1]]
            if y and "".join(y).translate(TR).lower() == w: s.add(tuple(len(q) for q in y))
    except Exception: pass
    return w, (max(s, key=lambda t: (t[0], -len(t), t)) if s else None)   # en uzun kök, sonra en az parça
if __name__ == "__main__":
    t = time.time(); W = [l.split("\t")[0] for l in open("veri/kelime_say.tsv", encoding="utf-8").read().split("\n")]
    with Pool(8, kur) as P: R = P.map(coz, W, chunksize=500)
    n = 0
    with open("colab/ek_sozluk.tsv", "w", encoding="utf-8", newline="\n") as f:
        for w, y in R:
            if y:
                n += 1; f.write(f"{w}\t{','.join(map(str, y))}\t{'H' if zlib.crc32(w.encode()) % 20 == 0 else ''}\n")
    print(n, "kelime", round(time.time() - t), "sn")
