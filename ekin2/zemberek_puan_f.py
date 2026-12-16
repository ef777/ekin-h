def ilk(x, k):
    if not isinstance(x, tuple) or x[1] is None or x[0] != k.metin or sum(len(q[1]) for q in x[1]) != len(k.metin): return len(k.metin)
    for _, s, _ in x[1]:
        if s: return len(s)
