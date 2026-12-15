"""rapor/kiyas.json -> rapor/kok_ayirma.png, rapor/bpb.png"""
import json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
K = os.path.dirname(os.path.abspath(__file__)); d = json.load(open(f"{K}/kiyas.json", encoding="utf-8"))
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#191919"})
MAVI, TUR = "#257de0", "#f47230"; v = lambda x: f"%{x:.1f}".replace(".", ",")
o = json.load(open(f"{K}/kiyas_duzeltici.json", encoding="utf-8")); t = lambda k: o[k]["temiz"]
S = [("Temiz metin", t("temiz | EKIN"), t("temiz | zeyrek"), None, d["genel"]["Bilge"]["temiz"]),
     ("Aksansız yazım\n(cok guzel)", t("aksansiz | EKIN"), t("aksansiz | zeyrek"), t("aksansiz | deasciifier + zeyrek"), d["bozuk"]["aksansiz"]["Bilge"]["temiz"]),
     ("Her kelimede\nbir yazım hatası", t("hatali | EKIN"), t("hatali | zeyrek"), t("hatali | zemberek + zeyrek"), d["bozuk"]["yazim_hatasi"]["Bilge"]["temiz"])]
D = [("EKİN", MAVI), ("zeyrek", "#00b894"), ("Ön düzeltici + zeyrek", "#f2a600"), ("Bilge-9B", TUR)]
f, ax = plt.subplots(figsize=(8.2, 4.6), dpi=220); y = 0; yer = []
for ad, *x in S:
    bas = y
    for (etiket, r), u in zip(D, x):
        if u is None: continue
        ax.barh(y, u, .84, color=r); ax.text(u + 1, y, v(u), va="center", fontsize=10); y += 1
    yer.append((bas + y - 1) / 2); y += .7
ax.set_yticks(yer, [s[0] for s in S]); ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100], ["%0", "%25", "%50", "%75", "%100"])
ax.set_title("Ekli kelimede kökü bozmadan, tam yerinden ayırma", loc="left", fontsize=14, fontweight="bold", pad=30)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=r) for _, r in D], [e for e, _ in D], loc="lower left", bbox_to_anchor=(-.01, 1.0), ncol=4, frameon=False, handlelength=1, handleheight=1, columnspacing=1.4)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(length=0)
f.text(.99, .005, "33.914 ekli kelime (UD BOUN, Kenet, IMST). Bozulmalar yapay.", ha="right", fontsize=8.5, color="#666666")
f.tight_layout(rect=(0, .02, 1, 1)); f.savefig(f"{K}/kok_ayirma.png"); plt.close(f)
B = [(0, 1.0859), (.213, 1.3687), (.461, 1.2564), (.708, 1.2256), (.956, 1.2079), (1.203, 1.1973), (1.45, 1.1882), (1.697, 1.178), (1.945, 1.1637), (2.0, 1.1627)]
f, ax = plt.subplots(figsize=(8.2, 2.9), dpi=220); ax.axhline(1.0859, color="#999999", lw=1); ax.plot(*zip(*B), color=MAVI, lw=2, marker="o", ms=5)
for x, y, s, dx, dy, ha in ((.213, 1.3687, "1,369", .04, .008, "left"), (2.0, 1.1627, "1,163", .03, 0, "left"), (2.0, 1.0859, "başlangıç 1,086", 0, -.03, "right")): ax.text(x + dx, y + dy, s, ha=ha, va="center")
ax.set_xlim(-.05, 2.2); ax.set_ylim(1.03, 1.41); ax.set_xticks([0, .5, 1, 1.5, 2], ["0", "0,5", "1", "1,5", "2 saat"]); ax.set_yticks([1.1, 1.2, 1.3, 1.4], ["1,1", "1,2", "1,3", "1,4"]); ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
ax.set_title("Kök düzeltmesi sırasında BPB (düşük iyi)", loc="left", fontsize=13, fontweight="bold")
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(length=0); f.tight_layout(); f.savefig(f"{K}/bpb.png")
