"""Ünlü uyumu çiftleri: UD dev+test cümlesinde bir kelimenin eki yanlış ünlüyle yazılır (evler -> evlar). Dil modeli doğru cümleye daha yüksek olasılık vermeli."""
import json, random
from veri import kucuk; from olcu import bolum
S = {w: int(n) for w, n in (s.rstrip("\n").split("\t") for s in open("lm/kelime.tsv", encoding="utf-8"))}; B = bolum(); r = random.Random(0); C = []; TERS = str.maketrans("aeıiuü", "eaiıüu")
for c in B["dev"] + B["test"]:
    u = [k for k in c.kelimeler if 0 < k.kok < len(k.metin) and k.metin == kucuk(k.metin) and len(k.metin) >= 4 and any(h in "aeıiuü" for h in k.metin[k.kok:])]
    if u:
        k = r.choice(u); y = k.metin[:k.kok] + k.metin[k.kok:].translate(TERS)
        if S.get(y, 0) == 0: C.append(dict(dogru=c.metin, yanlis=c.metin[:k.bas] + y + c.metin[k.bas + len(k.metin):], kelime=k.metin, bozuk=y, sayi=S.get(k.metin, 0)))
json.dump(C, open("lm/cift.json", "w", encoding="utf-8"), ensure_ascii=False); print(len(C), [(x["kelime"], x["bozuk"], x["sayi"]) for x in C[:12]], sum(x["sayi"] == 0 for x in C), sum(0 < x["sayi"] < 20 for x in C))
with open("lm/bolunecek.txt", "w", encoding="utf-8", newline="\n") as f: f.write("\n".join(sorted(S.keys() | {x["bozuk"] for x in C} | {kucuk(w) for x in C for w in __import__("re").findall("[^\\W\\d_]+", x["dogru"])})))
