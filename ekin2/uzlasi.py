"""Keşif amaçlı (test açıldıktan sonra tasarlandı): eğitim derlemlerinin kökünde hemfikir olduğu / olmadığı kelimelerde hata oranları -> uzlasi.json
Gruplama yalnız eğitim etiketlerinden; testteki etikete bakılmaz."""
import pickle, json, collections, numpy as np
from veri import *; from olcu import *
B=bolum(); T=pickle.load(open('tahmin.pkl','rb')); K=collections.defaultdict(collections.Counter); D=collections.defaultdict(set)
for c in B['egitim']:
    for k in c.kelimeler: w=kucuk(k.metin); K[w][k.kok]+=1; D[w].add(c.derlem)
def grup(w):
    n=K.get(w)
    if not n: return 'hiç görülmemiş'
    if len(n)>1: return 'derlemler çelişkili'
    return 'hemfikir, en az 2 derlem' if len(D[w])>1 else 'tek derlem, tek kök'
R={}
for b in ('test','dis'):
    P=T[b]; print(b,list(P)); S=collections.defaultdict(list)
    for i,c in enumerate(B[b]):
        for j,k in enumerate(c.kelimeler):
            if len(k.metin)<4 or k.kok>=len(k.metin): continue
            S[grup(kucuk(k.metin))].append([P[a][i][j]==k.kok for a in P])
    for g,x in S.items():
        h=100-100*np.mean(x,0); R[f'{b}|{g}']=dict(n=len(x),hata=dict(zip(P,map(float,h)))); e=h[list(P).index('EKİN-2')]
        print(f'  {g} (n {len(x)})',{a:f'{v:.2f} ({v/e:.2f}x)' for a,v in zip(P,h)})
json.dump(R,open('uzlasi.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
