"""Kelime listesini bağlamsız böler: lm/bolunecek.txt -> lm/kok.tsv"""
import os, sys, time; os.chdir(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, ince as I, model as M
def yukle(yol, cihaz="xpu"):
    c = torch.load(yol, map_location="cpu", weights_only=False); m = I.Bolucu2(c["ayar"]["d"], c["ayar"]["n"], 0.0); m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c["model"].items()}); return m.to(cihaz).eval()
if __name__ == "__main__":
    torch.xpu.set_per_process_memory_fraction(.6); m = yukle(sys.argv[1]); W = [w for w in open("lm/bolunecek.txt", encoding="utf-8").read().split("\n") if w]; W.sort(key=len); t = time.time(); f = open("lm/kok.tsv", "w", encoding="utf-8", newline="\n"); n = 0
    with torch.no_grad():
        for q in range(0, len(W), 1024):
            P = [w[:60] for w in W[q:q + 1024]]; L = (max(map(len, P)) + 3 + 7) // 8 * 8; X = np.zeros((1024, L), np.int64); X[:, 0] = M.BILINMEYEN; X[:, 1] = M.SOZLUK[" "]; g = np.full((1024, L), -np.inf, np.float32)
            for i, w in enumerate(P): X[i, 2:2 + len(w)] = M.kodla(w); X[i, 2 + len(w)] = M.SOZLUK["\n"]; g[i, 3:3 + len(w)] = 0
            with torch.autocast("xpu", dtype=torch.bfloat16): p, _ = m(torch.from_numpy(X).to("xpu"), torch.zeros(1024, dtype=torch.long, device="xpu"))
            k = (p.float().cpu().numpy() + g)[:len(P)].argmax(1) - 2
            for w, a, z in zip(P, k, W[q:q + 1024]): a = len(z) if a >= len(w) else a; f.write(f"{z}\t{a}\n"); n += a < len(z)
    f.close(); print(len(W), "kelime", round(time.time() - t), "sn; bölünen %", round(100 * n / len(W), 1))
