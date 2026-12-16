"""Bilge tokenizeri ve düz BPE, v2 cetveliyle: kelime içindeki ilk sınır kök sonunda mı"""
import pickle; from tokenizers import Tokenizer; from veri import *; from olcu import *
B = bolum(); R = {}
for ad, y in (("Bilge tokenizer", "../veri/bilge_tokenizer.json"), ("BPE 32K (bizim)", "../veri/bpe32k.json")):
    t = Tokenizer.from_file(y)
    for b in ("test", "dis"):
        T = []
        for c in B[b]:
            S = sorted({x for p in t.encode(c.metin, add_special_tokens=False).offsets for x in p}); q = []
            for k in c.kelimeler:
                i = [s - k.bas for s in S if k.bas < s < k.bas + len(k.metin)]; q.append(i[0] if i else len(k.metin))
            T.append(q)
        R[f"{b}|{ad}"] = olc(B[b], T); satir(f"{b} {ad}", R[f"{b}|{ad}"])
pickle.dump(R, open("eski.pkl", "wb"))
