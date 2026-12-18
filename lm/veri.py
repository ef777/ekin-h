"""Drive'daki ham metin -> yerel uint16 parça dizileri. Test metniyle örtüşen ve kalitesiz belgeler atılır.
python veri.py <ham klasörü> <çıktı> <tokenizer.ekt> <test klasörü>"""
import glob
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import time
import numpy as np
from ekintok import Tokenizer
HARF = re.compile(r"[^\W\d_]")
TR = re.compile(r"[ığşçöüİĞŞÇÖÜ]")
SPAM = re.compile(r"porn|escort|casino|bahis|bonus|slot oyun|iddaa|sikiş|rulet|jigolo", re.I)
NOKTA = re.compile(r"[.!?…:](?:\s|$)")
h = lambda b: hashlib.blake2b(b, digest_size=8).digest()


def iyi(d):
    """düzgün yazılmış Türkçe düzyazı mı?"""
    k = d[:6000]
    n = len(k)
    if n < 200 or len(SPAM.findall(k)) >= 3:
        return False
    harf = len(HARF.findall(k))
    if harf < .72 * n or not .04 < len(TR.findall(k)) / harf < .3:
        return False
    S = [s.strip() for s in k.split("\n") if s.strip()]
    return sum(len(s) for s in S if len(s) >= 80) >= .6 * sum(map(len, S)) and len(set(S)) >= .8 * len(S) and len(NOKTA.findall(k)) >= n / 400


def isle(a):
    yol, cikti, ekt, test = a
    hedef = os.path.join(cikti, os.path.basename(yol)[:-4] + ".npy")
    if os.path.exists(hedef):
        return yol, None
    t, sizan, kotu, n, ham = Tokenizer(ekt), 0, 0, 0, 0
    wiki, P, kalan = os.path.basename(yol).startswith("wiki"), [], b""
    with open(yol, "rb") as f:
        while True:
            b = f.read(1 << 25)
            D = (kalan + b).split(b"\0")
            kalan = D.pop() if b else b""
            M = []
            for d in D:
                ham += len(d)
                if any(h(p.strip()) in test for p in d.split(b"\n") if len(p) > 80):
                    sizan += 1
                    continue
                s = d.decode("utf-8", "ignore").replace("\1", " ").replace("\2", " ")
                if len(s) < 200 or not (wiki or iyi(s)):
                    kotu += 1
                    continue
                M.append(s)
            n += len(M)
            for d in t.toplu(M, cok=False):
                P += [np.zeros(1, np.uint16), d.astype(np.uint16)]      # 0: belge başı
            if not b:
                break
    y = np.concatenate(P) if P else np.zeros(0, np.uint16)
    np.save(hedef + ".tmp.npy", y)
    os.replace(hedef + ".tmp.npy", hedef)
    return yol, (len(y), n, kotu, sizan, ham)


if __name__ == "__main__":
    ham, cikti, ekt, testler = sys.argv[1:5]
    os.makedirs(cikti, exist_ok=True)
    test = set()
    for t in ("web", "wiki", "haber"):
        test |= {h(p.strip()) for p in open(f"{testler}/t_{t}.bin", "rb").read().replace(b"\0", b"\n").split(b"\n") if len(p) > 80}
    Y = sorted(glob.glob(ham + "/*.bin"))
    t0, T = time.time(), np.zeros(5, np.int64)
    print(len(Y), "dosya,", len(test), "test paragrafı", flush=True)
    with mp.get_context("spawn").Pool(min(len(Y), max(1, (os.cpu_count() or 2) - 1))) as p:
        for i, (y, r) in enumerate(p.imap_unordered(isle, [(y, cikti, ekt, test) for y in Y])):
            if r:
                T += r
            print(f"[veri] {i + 1}/{len(Y)} {os.path.basename(y)} | {T[0] / 1e6:.0f} M parça | {T[1]} belge, elenen {T[2]}, testle örtüşen {T[3]} | {T[4] / 1e9:.1f} GB | {time.time() - t0:.0f} sn", flush=True)
    json.dump(dict(parca=int(T[0]), belge=int(T[1]), elenen=int(T[2]), sizan=int(T[3]), ham=int(T[4])), open(cikti + "/ozet.json", "w"))
