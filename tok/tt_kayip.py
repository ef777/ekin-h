"""TurkishTokenizer: parça sayısı, hız ve encode -> decode kaybı (çözücü bazı metinlerde süreci çökertiyor; her parti ayrı süreçte)"""
import json, subprocess, sys, time
sys.path.insert(0, "../ekin2/tt_lib")
if len(sys.argv) > 1:
    from turkish_tokenizer import TurkishTokenizer
    t = TurkishTokenizer(); D = json.load(open("d2/tt_giris.json", encoding="utf-8"))
    for i in range(int(sys.argv[1]), len(D)):
        print(i, "basla", flush=True); y = t.decode(t.encode(D[i])); print(i, "ayni" if y == D[i] else "farkli\t" + json.dumps(y), flush=True)
    sys.exit()
from turkish_tokenizer import TurkishTokenizer
t = TurkishTokenizer()
for k in ("t_web", "t_wiki", "t_haber", "t_bozuk"):
    D = [x.decode() for x in open(k + ".bin", "rb").read().split(b"\0") if x]; B = sum(len(x.encode()) for x in D); s = time.time(); n = sum(len(t.encode(x)) for x in D); a = time.time() - s
    print(k, n, "parça", round(B / n, 3), "bayt/parça", round(B / a / 1e6, 2), "MB/s", flush=True)
D = [c for x in open("t_web.bin", "rb").read().decode().split("\0")[:400] for c in x.split("\n") if c.strip()][:2000]
json.dump(D, open("d2/tt_giris.json", "w", encoding="utf-8"))
i, S, coken, orn = 0, {"ayni": 0, "farkli": 0}, 0, []
while i < len(D):
    o = subprocess.run([sys.executable, __file__, str(i)], capture_output=True, encoding="utf-8").stdout.strip().split("\n"); son = i
    for x in o:
        p = x.split(" ", 1); son = int(p[0])
        if p[1] != "basla":
            S[p[1].split("\t")[0]] += 1
            if p[1][0] == "f" and len(orn) < 4: orn.append((D[son][:120], json.loads(p[1].split("\t")[1])[:120]))
            son += 1
    if son < len(D): coken += 1; son += 1
    i = son
    if coken > 150: break
print("paragraf", i, S, "çözücüyü çökerten", coken); print(*orn, sep="\n")
