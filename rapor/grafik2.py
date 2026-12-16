"""rapor/ekin2.json -> rapor/ekin2_kok.png, rapor/ekin2_dil_modeli.png"""
import json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
K = os.path.dirname(os.path.abspath(__file__)); d = json.load(open(f"{K}/ekin2.json", encoding="utf-8")); T, E = d["temiz"], d["ekin2_tek_model"]
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#191919", "axes.unicode_minus": False})
MAVI, TUR, YES, GRI = "#257de0", "#f47230", "#00b894", "#9a9a9a"; tr = lambda x, n=1: f"{x:.{n}f}".replace(".", ",")
def sade(ax, *gizli):
    for s in ("top", "right", *gizli): ax.spines[s].set_visible(False)
    for s in ax.spines.values(): s.set_color("#cccccc")
    ax.tick_params(length=0)
t = lambda b, ad: T[f"{b}|temiz|{ad}"]["ekli"]; Z, G = d["duzeltici_zemberek"], d["duzeltici_guclu_zeyrek"]
S = [("Temiz metin", E["test|temiz"]["ekli"], t("test", "Zemberek (cümle çözümleyici)"), t("test", "güçlendirilmiş zeyrek")),
     ("Başka ekiplerin\nderlemleri", E["dis|temiz"]["ekli"], t("dis", "Zemberek (cümle çözümleyici)"), t("dis", "güçlendirilmiş zeyrek")),
     ("Aksansız yazım\n(cok guzel)", E["test|ascii"]["ekli"], Z["test|ascii"]["ekli"], G["test|ascii"]["ekli"]),
     ("Her kelimede\nbir harf hatası", E["test|hata1"]["ekli"], Z["test|hata1"]["ekli"], G["test|hata1"]["ekli"])]
D = [("EKİN-2", MAVI), ("Zemberek", TUR), ("Güçlendirilmiş zeyrek", YES)]
f, ax = plt.subplots(figsize=(8.2, 5), dpi=220); y = 0; yer = []
for ad, *x in S:
    for i, ((_, r), u) in enumerate(zip(D, x)): ax.barh(y, u, .86, color=r); ax.text(u + 1, y, "%" + tr(u), va="center", fontsize=10, fontweight="bold" if i == 0 else "normal"); y += 1
    yer.append(y - 2); y += .7
ax.set_yticks(yer, [s[0] for s in S]); ax.invert_yaxis(); ax.set_xlim(0, 101); ax.set_xticks([0, 25, 50, 75, 100], ["%0", "%25", "%50", "%75", "%100"]); sade(ax, "left")
ax.set_title("Ekli kelimede kökü tam yerinden ayırma", loc="left", fontsize=14, fontweight="bold", pad=30)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=r) for _, r in D], [e for e, _ in D], loc="lower left", bbox_to_anchor=(-.01, 1.0), ncol=3, frameon=False, handlelength=1, handleheight=1, columnspacing=1.4)
f.text(.99, .005, "Bozuk yazımda iki klasik araca da önce yazım düzeltici uygulandı, EKİN-2'ye uygulanmadı.", ha="right", fontsize=8.5, color="#666666")
f.tight_layout(rect=(0, .02, 1, 1)); f.savefig(f"{K}/ekin2_kok.png"); plt.close(f)

L = d["dil_modeli"]; f, (a, b) = plt.subplots(1, 2, figsize=(8.2, 3.5), dpi=220, gridspec_kw={"width_ratios": [1, 1.15]})
bpe = L["bpb"]["bpe"][0]
for i, (k, ad, r) in enumerate((("kok", "Kök sınırlı BPE", MAVI), ("bpe", "Düz BPE", GRI), ("rast", "Rastgele sınırlı", TUR))):
    o = L["bpb"][k][0]; a.plot([o], [i], "o", ms=10, color=r); s = L["bpb"][k][1]; a.plot([o - s, o + s], [i, i], color=r, lw=2); a.text(o, i - .22, tr(o, 3), ha="center", fontsize=10.5, fontweight="bold")
a.set_yticks([0, 1, 2], ["Kök sınırlı\nBPE", "Düz BPE", "Rastgele\nsınırlı BPE"]); a.set_ylim(2.5, -.6); a.set_xlim(1.21, 1.37); a.set_xticks([1.25, 1.30, 1.35], ["1,25", "1,30", "1,35"]); a.grid(axis="x", color="#eeeeee"); a.set_axisbelow(True); sade(a, "left"); a.set_title("Bit/bayt (düşük iyi)", loc="left", fontsize=12, fontweight="bold")
A = ["hiç", "1-9", "10-99", "100-999", "1000-9999", "10000+"]; u = [L[k]["kok-bpe"]["yuzde"] for k in A]
for i, v in enumerate(u): b.bar(i, v, .72, color=MAVI if v < 0 else GRI); b.text(i, v + (.07 if v > 0 else -.07), ("+" if v > 0 else "−") + "%" + tr(abs(v)), ha="center", va="bottom" if v > 0 else "top", fontsize=9.5)
b.axhline(0, color="#999999", lw=1); b.set_ylim(-1.9, 1.6); b.set_yticks([]); b.set_xticks(range(6), ["hiç", "1-9", "10-99", "100-\n999", "1.000-\n9.999", "10.000+"], fontsize=9); sade(b, "left", "bottom"); b.set_title("Kök sınırının kayba etkisi, kelimenin\neğitimde görülme sayısına göre", loc="left", fontsize=12, fontweight="bold")
f.tight_layout(w_pad=2); f.savefig(f"{K}/ekin2_dil_modeli.png")
