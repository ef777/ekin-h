"""egitim.bin'den kelime türü sayımı -> veri/kelime_say.tsv"""
import re, collections, time
D = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşüâîûÂÎÛ]+")
C = collections.Counter(); t = time.time()
TR = str.maketrans({"İ": "i", "I": "ı"})
with open("veri/egitim.bin", "rb") as f:
    f.seek(0, 2); N = f.tell()
    for s in range(0, N, N // 60):          # 60 dilimden 8'er MB
        f.seek(s); C.update(w.translate(TR).lower() for w in D.findall(f.read(8_000_000).decode("utf-8", "ignore")) if 2 <= len(w) <= 40)
top = C.most_common(250000); T = sum(C.values())
print("tur", len(C), "token", T, "ilk 250k kapsama", round(sum(n for _, n in top) / T, 4), "ilk 120k", round(sum(n for _, n in top[:120000]) / T, 4), "son sayi", top[-1], round(time.time() - t), "sn")
open("veri/kelime_say.tsv", "w", encoding="utf-8").write("\n".join(f"{w}\t{n}" for w, n in top))
