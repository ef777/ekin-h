"""Rastgele ve kötü niyetli metinlerle gidiş-dönüş sınavı.  python tok/dene_kayipsiz.py <tokenizer.ekt>..."""
import random, sys
from ekintok import Tokenizer
r = random.Random(0)
W = open("dev_web.bin", "rb").read(3_000_000).decode("utf-8", "ignore").replace("\0", " ").split()
AB = "abcçdefgğhıijklmnoöprsştuüvyzABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZâîûÂÎÛßŉǰΐıİK̇́éñÉÑжЖδΔǆǅẞ" + " \t\n\r'’.,;:!?-_()[]{}\"/\\@#%&*0123456789" + "👍🏽👨‍👩‍👧中文あア한ｱ​﻿ \xff\x00\x01\x02"
def metin():
    k = r.random()
    if k < .3: return "".join(r.choice(AB) for _ in range(r.randrange(1, 60)))
    P = []
    for _ in range(r.randrange(1, 25)):
        w = r.choice(W); z = r.random()
        w = w.upper() if z < .15 else w.lower() if z < .25 else w.title() if z < .35 else w.replace("i", "İ").upper() if z < .45 else w.swapcase() if z < .5 else w
        if r.random() < .1: i = r.randrange(len(w) + 1); w = w[:i] + r.choice(AB) + w[i:]
        P.append(w)
    return r.choice([" ", " ", "  ", "\n", ""]).join(P)
M = [metin() for _ in range(200_000)]
for y in sys.argv[1:]:
    t = Tokenizer(y); Z = t.toplu(M)
    kotu = [(m, t.coz(z)) for m, z in zip(M, Z) if t.coz_bayt(z) != m.encode()]
    print(y, len(M), "metin, bozulan", len(kotu), kotu[:2])
