import collections,re,sys,numpy as np
from ekintok import Tokenizer
M=[x.decode() for x in open("dev_web.bin","rb").read().split(b"\0") if x]; B=sum(len(m.encode()) for m in M); print(len(M),B/1e6,"MB")
tr=str.maketrans("Iİ","ıi")
for yol in ("t3/H64.ekt","t3/H128.ekt"):
    t=Tokenizer(yol); Y=np.concatenate(t.toplu(M)); c=np.bincount(Y,minlength=len(t)); P=[t.coz_bayt([i]).decode("utf-8","replace") for i in range(len(t))]
    def tur(p):
        if "�" in p: return "bayt"
        s=p[1:] if p[:1]==" " else p
        if " " in s.strip(): return "öbek"
        if re.fullmatch(r"[^\W\d_]+",s): return "kelime başı/bütün" if p[0]==" " else "kelime içi/boşluksuz"
        if re.fullmatch(r"\d+",s): return "rakam"
        if re.search(r"[^\W\d_]",s): return "işaret+harf"
        if not s.strip(): return "boşluk"
        return "noktalama"
    T=collections.Counter(); V=collections.Counter()
    for p,n in zip(P,c): k=tur(p); T[k]+=n; V[k]+=1
    print(yol,len(Y)); [print(f"   {k:24} metinde %{100*T[k]/len(Y):5.1f}   sözlükte %{100*V[k]/len(P):5.1f}") for k,_ in T.most_common()]
    tm=collections.defaultdict(list)
    for p,n in zip(P,c):
        if re.search(r"[^\W\d_]",p): tm[p.strip().translate(tr).lower()].append((p,n))
    fazla=sum(len(x)-1 for x in tm.values()); print("   aynı kelimenin büyük/küçük/boşluklu kopyası: sözlüğün %",round(100*fazla/len(P),1),"| dev'de hiç geçmeyen parça %",round(100*(c==0).mean(),1))
    # kelime başına parça dağılımı
    W=collections.Counter(re.findall(r" ?[^\W\d_]+"," ".join(M))); D=collections.Counter(); bol=collections.Counter()
    L=list(W); 
    for w,z in zip(L,t.toplu(L)): D[min(len(z),6)]+=W[w]; bol[w]=(len(z)-1)*W[w]
    n=sum(D.values()); print("   kelime başına parça:",{k:round(100*v/n,1) for k,v in sorted(D.items())}, "ort",round(sum(len(z)*W[w] for w,z in zip(L,t.toplu(L)))/n,3))
    u=[w for w,z in zip(L,t.toplu(L)) if len(z)>=4][:0]
    r=np.random.default_rng(0); S=[w for w,z in zip(L,t.toplu(L)) if len(z)>=3]; print("   3+ parça:",["|".join(t.parcala(S[i])) for i in r.integers(0,len(S),28)])
# noktalamadan sonra gelen
X=re.findall(r"[^\w\s]+ [^\W\d_]+"," ".join(M)); c=collections.Counter(X); print(len(X),c.most_common(25), "ilk 2000 pay",sum(n for _,n in c.most_common(2000))/len(X))
R=re.findall(r"\d+"," ".join(M)); c=collections.Counter(map(len,R)); print("rakam boyları",c, "yıl",sum(bool(re.fullmatch("(19|20)\\d\\d",x)) for x in R)/len(R))
