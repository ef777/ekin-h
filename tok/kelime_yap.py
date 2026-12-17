"""Eğitim metnindeki (3,15 GB) bütün harf öbekleri, küçük harfle, en az 3 kez geçenler -> kelimeler.tsv"""
import collections, re, sys, multiprocessing as mp
sys.path.insert(0, "..")
def is_(a):
    from ekin3.veri import kucuk
    b, e = a
    with open("egitim_tok.bin", "rb") as f:
        f.seek(b); t = f.read(e - b).decode("utf-8", "ignore")
    c = collections.Counter(re.findall(r"[^\W\d_]+", t)); y = collections.Counter()
    for w, n in c.items():
        if 3 <= len(w) <= 40: y[kucuk(w)] += n
    return y
if __name__ == "__main__":
    import os
    n = os.path.getsize("egitim_tok.bin"); A = 1 << 25; P = [(i, min(i + A, n)) for i in range(0, n, A)]; T = collections.Counter()
    with mp.Pool(5) as p:
        for y in p.imap_unordered(is_, P): T.update(y)
    L = [(w, c) for w, c in T.most_common() if c >= 3]; print(len(T), len(L))
    open("kelimeler.tsv", "w", encoding="utf-8", newline="\n").writelines(f"{w}\t{c}\n" for w, c in L)
