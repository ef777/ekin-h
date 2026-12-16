"""Dil modeli deneyi verisi. 1) say: ham metin + kelime sayımı  2) (bolucu_kelime.py kelime -> kök boyu üretir)  3) kur: üç tokenizer + token dosyaları.
Üçünün sözlüğü, BPE eğitimi ve metni aynı; tek fark BPE'nin kelime içinde hangi sınırı aşamayacağı: yok | kök sonu | rastgele yer (aynı kelimelerde, aynı sayıda)."""
import sys, os, re, time, json, zlib, collections, random
import numpy as np
from veri import kucuk, HARF
os.makedirs("lm", exist_ok=True); KEL = re.compile(f"[{HARF}]+"); IS = "⁠"; NE, NT = 420_000_000, 6_000_000; SOZ = 16000
def metin(ad):
    if ad == "egitim": d = np.memmap("../veri/egitim.bin", np.uint8, "r")[:NE].tobytes()
    else: d = open("../veri/dogrulama.bin", "rb").read()[:NT]
    return d.decode("utf-8", "ignore").replace("\0", "\n").replace(IS, "")
def parcalar(m, n=2_000_000): return [m[i:i + n] for i in range(0, len(m), n)]
if __name__ == "__main__" and sys.argv[1] == "say":
    C = collections.Counter(); t = time.time()
    for p in parcalar(metin("egitim")): C.update(map(kucuk, KEL.findall(p)))
    ek = collections.Counter(map(kucuk, KEL.findall(metin("test")))); sayi = dict(C)
    with open("lm/kelime.tsv", "w", encoding="utf-8", newline="\n") as f:
        for w in C.keys() | ek.keys(): f.write(f"{w}\t{C.get(w, 0)}\n")
    print(len(C), "farklı,", sum(C.values()), "kelime; teste özgü", len(ek.keys() - C.keys()), round(time.time() - t), "sn")
if __name__ == "__main__" and sys.argv[1] == "kur":
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers as pt, decoders, Regex
    KOK = {w: int(k) for w, k in (s.rstrip("\n").split("\t") for s in open("lm/kok.tsv", encoding="utf-8"))}
    rast = lambda w: 1 + zlib.crc32(b"x" + w.encode()) % (len(w) - 1)
    sinir = {"bpe": lambda w: 0, "kok": lambda w: KOK.get(w, 0), "rast": lambda w: rast(w) if 0 < KOK.get(w, 0) < len(w) else 0}
    for ad, f in sinir.items():
        bel = {}
        def ayir(m):
            w = m.group(); y = bel.get(w)
            if y is None: k = f(kucuk(w)); y = bel[w] = w[:k] + IS + w[k:] if 0 < k < len(w) else w
            return y
        ver = {b: [KEL.sub(ayir, p) if ad != "bpe" else p for p in parcalar(metin(b))] for b in ("egitim", "test")}; t = time.time()
        T = Tokenizer(models.BPE()); T.pre_tokenizer = pt.Sequence([pt.Split(IS, "removed"), pt.Split(Regex(r" ?\p{L}+| ?\p{N}| ?[^\s\p{L}\p{N}]+|\s"), "isolated"), pt.ByteLevel(add_prefix_space=False, use_regex=False)]); T.decoder = decoders.ByteLevel()
        T.train_from_iterator((q for p in ver["egitim"][:100] for q in p.split("\n")), trainers.BpeTrainer(vocab_size=SOZ, initial_alphabet=pt.ByteLevel.alphabet(), show_progress=False)); T.save(f"lm/{ad}.json")
        for b in ver:
            X = [np.array(e.ids, np.uint16) for i in range(0, len(ver[b]), 16) for e in T.encode_batch(ver[b][i:i + 16])]; X = np.concatenate(X); X.tofile(f"lm/{ad}_{b}.bin"); bayt = sum(len(p.encode()) for p in ver[b]) - sum(p.count(IS) for p in ver[b]) * 3
            print(ad, b, len(X), "token", bayt, "bayt", f"{bayt/len(X):.3f} bayt/token", round(time.time() - t), "sn", flush=True)
        a = T.decode(T.encode(ver["test"][0][:20000]).ids); assert a == ver["test"][0][:20000].replace(IS, ""), "geri çevrim bozuk"
        print([T.decode([i]) for i in T.encode(KEL.sub(ayir, "Kitaplarımızdan bahsederken görevlilerin çalışmalarını gözlemledik.")).ids])
