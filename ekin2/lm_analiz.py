"""Dil modeli yarışının özeti -> lm_ozet.json"""
import json, re, os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tokenizers import Tokenizer
from veri import kucuk, HARF
from math import gamma, sqrt, pi
def welch(a,b):                                                # iki yönlü Welch t sınaması, sayısal integral
    v,w=a.var(ddof=1)/len(a),b.var(ddof=1)/len(b); t=abs(a.mean()-b.mean())/sqrt(v+w); s=(v+w)**2/(v*v/(len(a)-1)+w*w/(len(b)-1))
    x=np.tan((np.arange(400000)+.5)/400000*(pi/2-np.arctan(t))+np.arctan(t)); y=(1+x*x/s)**(-(s+1)/2)*(1+x*x)
    return float(2*gamma((s+1)/2)/sqrt(s*pi)/gamma(s/2)*y.mean()*(pi/2-np.arctan(t)))
A=('bpe','kok','rast'); R={a:[json.load(open(f'lm/{a}_{t}.json',encoding='utf-8')) for t in range(3)] for a in A}
al=lambda a,f: np.array([f(r) for r in R[a]]); O={}
F={'bpb':lambda r:r['bpb'],'uyum':lambda r:r['uyum'],'uyum_nadir':lambda r:r['uyum_nadir'],'bayt':lambda r:r['egitim_bayt']/1e6}
F|={s:(lambda r,s=s:r['siklik'][s]['bit_bayt']) for s in list(R['bpe'][0]['siklik'])[:6]}
for k,f in F.items():
    v={a:al(a,f) for a in A}; O[k]={a:[float(v[a].mean()),float(v[a].std(ddof=1))] for a in A}
    for a in ('kok','rast'):
        fark=v[a]-v['bpe']; O[k][a+'-bpe']=dict(fark=float(fark.mean()),yuzde=float(100*fark.mean()/v['bpe'].mean()),welch_p=welch(v[a],v['bpe']),tohumlar=[float(x) for x in fark])
    print(k,{a:f'{v[a].mean():.4f}±{v[a].std(ddof=1):.4f}' for a in A},'kok-bpe %{:.2f} p={:.3f}'.format(O[k]['kok-bpe']['yuzde'],O[k]['kok-bpe']['welch_p']),'rast-bpe %{:.2f}'.format(O[k]['rast-bpe']['yuzde']))
# esit bayt: egriden ara degerleme (kucuk test parcasi)
for b in (100,150,200,230):
    print('bayt',b,{a:round(float(np.mean([np.interp(b,[e[1]/1e6 for e in r['egri']],[e[2] for e in r['egri']]) for r in R[a]])),4) for a in A})
O['egri']={a:[[e[0],e[1]/1e6,float(np.mean([r['egri'][i][2] for r in R[a]]))] for i,e in enumerate(R[a][0]['egri'])] for a in A}
H={}
for a in A:
    E=np.fromfile(f'lm/{a}_test.bin',np.uint16); t=Tokenizer.from_file(f'lm/{a}.json'); H[a]=sum(len(t.id_to_token(int(i))) for i in E); print(a,'test bayt',H[a],'token',len(E))
json.dump(O,open('lm_ozet.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
