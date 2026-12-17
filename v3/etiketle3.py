"""500 bin etiketsiz cümleyi (v2/sozde.pkl'deki wiki+forum cümleleri; dev/test cümleleri içermez) EKİN-3 modelleriyle etiketler.
   python etiketle3.py <model.pt> [<model.pt> ...]
Cümlelere rastgele bir derlem üslubu verilir ki etiketler kendi içinde tutarlı olsun. Emin olunmayan her karar ayrı ayrı atılır."""
import os
import pickle
import re
import sys
import time
import numpy as np
import torch
from veri3 import BURASI, V2
from model3 import DERLEM, ONEK, yukle3
from ortak3 import lemma_yaz, paketle

PARCA = re.compile(r"\w+(?:['’]\w+)*|\.{2,}|[^\w\s]")
USLUP = ["boun", "kenet", "imst", "penn", "tourism"]
USLUP_P = [.35, .3, .15, .1, .1]

if __name__ == "__main__":
    torch.xpu.set_per_process_memory_fraction(.6)
    M = [yukle3(y, "xpu") for y in sys.argv[1:]]
    assert all(m.siniflar == M[0].siniflar for m in M)
    ad, boyut, r = list(M[0].siniflar), M[0].boyut, np.random.default_rng(3)
    C = [x[0] for x in pickle.load(open(os.path.join(V2, "sozde.pkl"), "rb"))]
    C.sort(key=len)
    SON, t0, n, tutulan, kok_tut = [], time.time(), 0, 0, 0
    for q in range(0, len(C), 96):
        L = C[q:q + 96]
        O = [(m, [(x.start(), x.end(), 0) for x in PARCA.finditer(m)]) for m in L]
        U = r.choice(len(USLUP), p=USLUP_P, size=len(L))
        p = paketle(O, [DERLEM.index(USLUP[u]) for u in U])
        top = None
        with torch.no_grad(), torch.autocast("xpu", dtype=torch.bfloat16):
            girdi = [torch.from_numpy(p[k]).to("xpu") for k in "XDK"]
            for m in M:
                kok, _, lem, ekl, sin = m(*girdi)
                y = [kok.float(), lem[..., 1:].softmax(-1), ekl.softmax(-1)] + [s.softmax(-1) for s in sin.split(boyut, -1)]
                top = y if top is None else [a + b for a, b in zip(top, y)]
        kok = (top[0] / len(M)).cpu().numpy()
        lem, ekl = (top[1].argmax(-1) + 1).cpu().numpy(), top[2].argmax(-1).cpu().numpy()
        lg = torch.minimum(top[1].amax(-1), top[2].amax(-1)).cpu().numpy() / len(M)
        S = [(x.amax(-1).cpu().numpy() / len(M), x.argmax(-1).cpu().numpy()) for x in top[3:]]
        gv, sn = np.stack([x[0] for x in S], -1), np.stack([x[1] for x in S], -1)
        sn = np.where(gv >= .8, sn, -100)
        for i, (metin, Y) in enumerate(O):
            T = []
            for j, (a, z, _) in enumerate(Y):
                kel, o, s = metin[a:z], ONEK + a, sn[i, j].astype(np.int16)
                if s[0, -1] <= 0:                                               # ikinci sözcük yok ya da belirsiz
                    s[1] = -100
                harfli, k, l = any(h.isalpha() for h in kel), 0, ""
                if harfli:
                    v = kok[i, o + 1:ONEK + z + 1]
                    v = np.exp(v - v.max())
                    if v.max() / v.sum() >= .7:
                        k = int(v.argmax()) + 1
                        if lg[i, o:o + k].min() >= .6:
                            l = lemma_yaz(kel, k, lem[i, o:o + k], ekl[i, o:o + k], "")
                    n += 1
                    kok_tut += k > 0
                    tutulan += bool(l)
                T.append((a, kel, k, l, s))
            SON.append((metin, T, USLUP[U[i]]))
        if q // 96 % 500 == 0:
            print(f"{len(SON)}/{len(C)} {time.time() - t0:.0f} sn | kök tutulan %{100 * kok_tut / max(n, 1):.1f} lemma %{100 * tutulan / max(n, 1):.1f}", flush=True)
    pickle.dump(SON, open(os.path.join(BURASI, "sozde3.pkl"), "wb"))
    print("bitti", len(SON), [(k, l, z) for _, k, z, l, _ in SON[len(SON) // 2][1]])
