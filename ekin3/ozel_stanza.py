"""Stanza'nın Türkçe özel ad modeli, aynı WikiANN testinde (belirteçler verilmiş)"""
import os, sys
from .ozel import adsiz, f1, oku, parcalar
from .veri import ANA
sys.path.insert(0, os.path.join(ANA, "ekin2", "stanza_lib"))
import stanza
TS = oku("test")
n = stanza.Pipeline("tr", dir=os.path.join(ANA, "ekin2", "stanza_model"), package=None, processors={"tokenize": "imst_nocharlm", "ner": "starlang"}, tokenize_pretokenized=True, use_gpu=False, verbose=False)
AT, gor = adsiz(["boun-test", "kenet-test", "imst-test"]), {}


def bul(TS):
  A = []
  for q in range(0, len(TS), 500):
    P = TS[q:q + 500]
    d = n([[m[a:b].replace(" ", "_") for a, b in Y] for m, Y, _ in P])
    for s in d.sentences:
        S, i = set(), 0
        for k, t in enumerate(s.tokens):
            x = t.ner
            gor[x] = gor.get(x, 0) + 1
            if x[0] in "BS": i = k
            if x[0] in "ES":
                y = next((j for j, a in enumerate(("PER", "ORG", "LOC")) if x[2:].startswith(a)), None)
                if y is not None: S.add((y, i, k + 1))
        A.append(S)
  return A


A = bul(TS)
B = [parcalar(x[2]) for x in TS]
print("Stanza F1 %.2f" % f1(A, B), len(A), len(B), gor)
print("tür sayılmadan %.2f" % f1([{x[1:] for x in a} for a in A], [{x[1:] for x in b} for b in B]))

print("adsız test yanlış alarm (kişi, yer, kurum) %.2f/1000" % (1000 * sum(map(len, bul(AT))) / sum(len(x[2]) for x in AT)))
