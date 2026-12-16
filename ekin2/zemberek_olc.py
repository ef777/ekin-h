"""Zemberek'in kendi cümle içi belirsizlik gidericisi. .venv_norm ile çalışır -> zemberek.pkl"""
import pickle, sys, logging, time
from multiprocessing import Pool
from veri import kucuk
M = None
def kur():
    global M
    logging.disable(50); from zemberek import TurkishMorphology; M = TurkishMorphology.create_with_defaults()
def yuzey(a): return [(m.morpheme.id_, m.surface, m.morpheme.derivational_ is True) for m in a.morpheme_data_list]
def f(x):
    metin, K = x; R = [None] * len(K)
    try:
        S = M.analyze_and_disambiguate(metin); kon = 0; P = []
        for sw in S.word_analyses:
            wa, b = sw.word_analysis, sw.best_analysis
            i = metin.find(wa.inp, kon)
            if i < 0: continue
            kon = i + len(wa.inp); P.append((i, wa.inp, None if b.is_unknown() else yuzey(b)))
        D = {i: (w, y) for i, w, y in P}
        for j, (a, w) in enumerate(K):
            if a in D: R[j] = D[a]
    except Exception as e: return repr(e)
    return R
if __name__ == "__main__":
    B = pickle.load(open("bolumler.pkl", "rb")); O = {}
    if len(sys.argv) > 1:
        kur(); print(f((B["dev"][0][0], [(k[0], k[1]) for k in B["dev"][0][1]]))); S = M.analyze_and_disambiguate("Bugün hava güzel."); print([x for x in dir(S) if x[0] != "_"], [x for x in dir(M.analyze("kitapçılar").analysis_results[0]) if x[0] != "_"]); sys.exit()
    for b in ("dev", "test", "dis", "egitim"):
        t = time.time()
        with Pool(8, kur) as p: O[b] = p.map(f, [(m, [(k[0], k[1]) for k in K]) for m, K, _ in B[b]], chunksize=20)
        print(b, len(O[b]), "hata", sum(isinstance(x, str) for x in O[b]), [x for x in O[b] if isinstance(x, str)][:2], round(time.time() - t), "sn", flush=True)
    pickle.dump(O, open("zemberek.pkl", "wb"))
