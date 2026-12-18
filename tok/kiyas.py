"""python tok/kiyas.py <taban> <aday>...   aynı tohumlarda yüzde fark (eksi iyi)"""
import glob, json, os, sys
K = os.path.dirname(os.path.abspath(__file__)); B = os.environ.get("BOY_", "h")
oku = lambda a: {y[-6]: json.load(open(y, encoding="utf-8")) for y in glob.glob(os.path.join(K, "lm", f"{glob.escape(a)}_{B}_[0-9].json"))}
t0 = oku(sys.argv[1])
for a in sys.argv[2:]:
    d = oku(a); o = sorted(set(d) & set(t0))
    if o: print(f"{a:8s} n={len(o)}", " ".join(f"{t} {sum(d[i]['bpb'][t] for i in o) / len(o):.4f} ({100 * (sum(d[i]['bpb'][t] for i in o) / sum(t0[i]['bpb'][t] for i in o) - 1):+.2f}%)" for t in ("web", "wiki", "haber", "bozuk")), f"| {sum(d[i]['egitim_bayt'] for i in o) / len(o) / 1e6:.0f} MB uyum {sum(d[i]['uyum'] for i in o) / len(o):.2f}")
