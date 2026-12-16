"""3 kat mümkün mü? (1) kusursuz hakem: sistemlerden biri bile doğruysa doğru say. (2) öğrenilmiş birleştirici, yalnız dev, 5 katlı çapraz sınama."""
import pickle, json, collections, numpy as np, torch
import son_olc as S, ince as I, rakip as R
from veri import *; from zemberek_puan_f import ilk
torch.xpu.set_per_process_memory_fraction(.5); m=S.yukle('son1.pt'); B=S.B; ZB=pickle.load(open('zemberek.pkl','rb')); R2=pickle.load(open('rakip2.pkl','rb'))[0]; O={}
K=collections.defaultdict(collections.Counter)
for c in B['egitim']:
    for k in c.kelimeler: K[kucuk(k.metin)][k.kok]+=1
G={}
for b in ('dev','test','dis'):
    C=B[b]; P=S.logla(S.ort([I.puanla(m,C,'temiz')])); Z=S.zey_puan(C); z2=R2[b][1]; sat=[]
    for i,c in enumerate(C):
        for j,k in enumerate(c.kelimeler):
            n=len(k.metin)
            if n<4: continue
            x=ZB[b][i]; zb=ilk(x[j] if isinstance(x,list) else None,k); v=P[i][j][0]; e=int(v.argmax())+1; gz=max(Z[i][j],key=Z[i][j].get); w=kucuk(k.metin); cnt=K.get(w,{}); top=sum(cnt.values())
            aday=sorted({e,zb,z2[i][j],gz,R.uzun(k.metin),n}|{a+1 for a in np.argsort(-v)[:3]})
            F=[[v[a-1] if a<=len(v) else -20, max(Z[i][j].get(a,-9.),-9.), a==zb, a==zb and zb==n, a==z2[i][j], a==n, np.log((cnt.get(a,0)+.1)/(top+.5)) if top else 0, top==0, (a==zb)*(top==0), (a==zb)*(len(cnt)>1), (v[a-1] if a<=len(v) else -20)*(len(cnt)>1), (a==zb)*float(np.exp(v.max()))] for a in aday]
            sat.append((i,k.kok<n,k.kok,e,zb,z2[i][j],gz,R.uzun(k.metin),aday,F))
    G[b]=sat; q=[s for s in sat if s[1]]; h=lambda f:100*np.mean([not f(s) for s in q])
    O[b]=dict(ekin=h(lambda s:s[3]==s[2]),zemberek=h(lambda s:s[4]==s[2]),hakem_ekin_zemberek=h(lambda s:s[2] in(s[3],s[4])),hakem_hepsi=h(lambda s:s[2] in s[3:8]),hakem_genis=h(lambda s:s[2] in s[8])); print(b,{a:round(float(x),2) for a,x in O[b].items()},flush=True)
def egit(D,gizli=32):
    torch.manual_seed(0); N=max(len(s[8]) for s in D); ag=torch.nn.Sequential(torch.nn.Linear(12,gizli),torch.nn.SiLU(),torch.nn.Linear(gizli,1)); X,M,Y=tens(D,N); ok=Y>=0; op=torch.optim.AdamW(ag.parameters(),lr=1e-2,weight_decay=1e-2)
    for _ in range(300): l=torch.nn.functional.cross_entropy(ag(X)[...,0].masked_fill(~M,-1e4)[ok],Y[ok]); op.zero_grad(); l.backward(); op.step()
    return ag
def tens(D,N):
    X=torch.zeros(len(D),N,12); M=torch.zeros(len(D),N,dtype=torch.bool); Y=torch.full((len(D),),-1)
    for i,s in enumerate(D):
        n=len(s[8]); X[i,:n]=torch.tensor(np.array(s[9],dtype=np.float32)); M[i,:n]=True
        if s[2] in s[8]: Y[i]=s[8].index(s[2])
    X[...,0]/=5; X[...,1]/=5; X[...,10]/=5; return X,M,Y
def sec(ag,D):
    X,M,_=tens(D,max(len(s[8]) for s in D))
    with torch.no_grad(): t=ag(X)[...,0].masked_fill(~M,-1e4).argmax(1).tolist()
    return [s[8][a] for s,a in zip(D,t)]
D=G['dev']; ok=[]; 
for f in range(5):
    tr=[s for s in D if s[0]%5!=f]; te=[s for s in D if s[0]%5==f]; ok+=[(s[1],a==s[2],s[4]==s[2],s[3]==s[2]) for s,a in zip(te,sec(egit(tr),te))]
a=np.array(ok); a=a[a[:,0]]; h=100-100*a[:,1:].mean(0); O['dev']['birlestirici_capraz']=float(h[0]); print('dev çapraz sınama, hata: birleştirici %.2f | Zemberek %.2f (%.2f kat) | EKİN-2 %.2f'%(h[0],h[1],h[1]/h[0],h[2]))
json.dump(O,open('tavan.json','w',encoding='utf-8'),indent=1,default=float)
