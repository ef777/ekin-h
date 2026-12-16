import pickle; from veri import *; from olcu import *
B=bolum(); O=pickle.load(open('zemberek.pkl','rb')); R={}
def ilk(x,k,tam):
    if not isinstance(x,tuple) or x[1] is None or x[0]!=k.metin: return len(k.metin)
    y=x[1]; u=0; n=sum(len(s) for _,s,_ in y)
    if n!=len(k.metin): return len(k.metin)
    if tam:                                     # kök = son yapım ekine kadar
        son=max([i for i,(_,s,d) in enumerate(y) if d and s] or [0]); return sum(len(s) for _,s,_ in y[:son+1])
    u=0
    for _,s,_ in y:
        u+=len(s)
        if u: return u
for b in O:
    for ad,t in (("Zemberek cümle çözümleyicisi (sözlük kökü)",0),("Zemberek cümle çözümleyicisi (yapım eki dahil)",1)):
        T=[[ilk(x[j] if isinstance(x,list) else None,k,t) for j,k in enumerate(c.kelimeler)] for c,x in zip(B[b],O[b])]; r=olc(B[b],T); satir(b+" "+ad,r); R[f"{b}|{ad}"]=r
pickle.dump(R,open('zemberek_puan.pkl','wb'))
