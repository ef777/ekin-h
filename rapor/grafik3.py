"""Rapor grafikleri: rapor/ekin_tok_parca.png, ekin_tok_lm.png, ekin_lm_egri.png (sayılar README ve tok/lm ile aynı)"""
import os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
K = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#191919", "axes.unicode_minus": False})
MAVI, TUR, YES, GRI = "#257de0", "#f47230", "#00b894", "#9a9a9a"; tr = lambda x, n=1: f"{x:+.{n}f}".replace(".", ",").replace("-", "−")
def sade(ax, *gizli):
    for s in ("top", "right", *gizli): ax.spines[s].set_visible(False)
    for s in ax.spines.values(): s.set_color("#cccccc")
    ax.tick_params(length=0)
TEST = ["Web", "Vikipedi", "Haber ve\nedebiyat", "Bozuk yazı"]

def gruplu(veri, renk, baslik, alt, ad, xmin, xmax):
    f, ax = plt.subplots(figsize=(8.2, 5), dpi=220); y, yer = 0, []
    for j, t in enumerate(TEST):
        for i, ((e, D), r) in enumerate(zip(veri, renk)):
            u = D[j]; ax.barh(y, u, .86, color=r)
            ax.text(u + (-.35 if u < 0 else .35), y, tr(u)[0] + "%" + tr(u)[1:], va="center", ha="right" if u < 0 else "left", fontsize=9.5)
            y += 1
        yer.append(y - (len(veri) + 1) / 2); y += .7
    ax.axvline(0, color="#191919", lw=.8); ax.set_yticks(yer, TEST); ax.invert_yaxis(); ax.set_xlim(xmin, xmax); sade(ax, "left")
    ax.set_title(baslik, loc="left", fontsize=14, fontweight="bold", pad=30)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=r) for r in renk], [e for e, _ in veri], loc="lower left", bbox_to_anchor=(-.01, 1.0), ncol=len(veri), frameon=False, handlelength=1, handleheight=1, columnspacing=1.4)
    f.text(.99, .005, alt, ha="right", fontsize=8.5, color="#666666"); f.tight_layout(rect=(0, .02, 1, 1)); f.savefig(f"{K}/{ad}"); plt.close(f)

gruplu([("32 bin", [3.1, -0.7, 2.7, 3.9]), ("64 bin", [-7.6, -10.8, -7.7, -5.0]), ("128 bin", [-16.6, -19.2, -16.3, -13.3])], [GRI, MAVI, YES],
       "Bilge-9B'nin tokenizer'ına göre parça sayısı", "Aynı test metni, toplam parça sayısındaki fark. Eksi: daha az parça. Bilge'nin sözlüğü 144 bin parça.", "ekin_tok_parca.png", -24, 9)
gruplu([("EKİN tokenizer 1", [-1.4, -1.4, -0.9, -2.6]), ("Bilge + akrabalık tablosu", [-5.5, -5.1, -2.7, -5.2]), ("EKİN tokenizer 2 + tablo", [-6.9, -6.0, -3.5, -7.4])], [GRI, TUR, MAVI],
       "Küçük dil modelinde bit/bayt, tablosuz Bilge'ye göre", "Gövdesi 10,6M parametre, 1000 adım, her çubuk 3 koşunun ortalaması. Eksi: daha iyi.", "ekin_tok_lm.png", -9.5, 1.5)

E = [(0, 0), (0.5, 1.0672), (0.998, 1.0134), (1.496, 0.9842), (1.995, 0.9606), (2.491, 0.9434), (2.989, 0.927), (3.486, 0.9131), (4.0, 0.9026)][1:]
f, ax = plt.subplots(figsize=(8.2, 3.6), dpi=220)
ax.plot([e[0] for e in E], [e[1] for e in E], "o-", color=MAVI, lw=2, ms=6)
for x, y in (E[0], E[-1]): ax.text(x, y + .012, f"{y:.3f}".replace(".", ","), ha="center", fontsize=10.5, fontweight="bold")
ax.set_xlabel("A100'de eğitim süresi (saat)"); ax.set_ylabel("bit/bayt, doğrulama metni"); ax.set_xticks([0.5, 1, 2, 3, 4], ["0,5", "1", "2", "3", "4"]); ax.set_ylim(.88, 1.09); ax.set_yticks([.9, .95, 1, 1.05], ["0,90", "0,95", "1,00", "1,05"]); sade(ax)
ax.grid(axis="y", color="#eeeeee"); ax.set_title("EKİN-LM 150M ön eğitimi", loc="left", fontsize=14, fontweight="bold")
f.tight_layout(); f.savefig(f"{K}/ekin_lm_egri.png"); plt.close(f)
