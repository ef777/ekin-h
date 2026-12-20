"""Yerel web arayüzü ve JSON API (yalnız standart kütüphane).
    python -m ekin3 --sunucu 8000        ->  http://127.0.0.1:8000
    POST /coz   {"metin": "...", "bicim": "json" | "conllu" | "duzelt" | "bol"}
Yalnız bu bilgisayardan erişilir (127.0.0.1); başka adres için --adres verin."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SAYFA = """<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>EKİN-3</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1d2329;background:#fafaf8}
h1{font-size:1.4rem;margin:0 0 .25rem}p.alt{margin:0 0 1rem;color:#5b6470}
textarea{width:100%;min-height:7rem;font:inherit;padding:.6rem;border:1px solid #c9ced4;border-radius:6px;box-sizing:border-box}
.dugmeler{margin:.6rem 0 1.2rem;display:flex;gap:.5rem;flex-wrap:wrap}
button{font:inherit;padding:.45rem .9rem;border:1px solid #2f5d8a;background:#2f5d8a;color:#fff;border-radius:6px;cursor:pointer}
button.ikincil{background:#fff;color:#2f5d8a}
table{border-collapse:collapse;width:100%;margin-bottom:1.2rem;font-size:14px}
th,td{border-bottom:1px solid #e2e5e8;padding:.3rem .5rem;text-align:left;vertical-align:top}
th{color:#5b6470;font-weight:600}
td.ek{font-family:ui-monospace,monospace}
pre{background:#fff;border:1px solid #e2e5e8;padding:.8rem;overflow:auto;border-radius:6px}
.durum{color:#5b6470;font-size:.9rem}
</style></head><body>
<h1>EKİN-3</h1>
<p class="alt">Türkçe metin çözümleme: kök, ekler, sözlük hâli, sözcük türü, ek etiketleri, cümle ögeleri, yazım düzeltme. Metin bu bilgisayarda işlenir.</p>
<label for="m">Metin</label>
<textarea id="m">Kitaplarımızı evlerinden getirdiler. Yarın ankaraya gidecekmisin?</textarea>
<div class="dugmeler">
<button onclick="git('json')">Çözümle</button>
<button class="ikincil" onclick="git('duzelt')">Yazımı düzelt</button>
<button class="ikincil" onclick="git('conllu')">CoNLL-U</button>
<span class="durum" id="d" role="status"></span>
</div>
<div id="s"></div>
<script>
function kac(x){return String(x).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
async function git(b){
  const d=document.getElementById('d'), s=document.getElementById('s'); d.textContent='çalışıyor...'; const t0=performance.now();
  try{
    const r=await fetch('/coz',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({metin:document.getElementById('m').value,bicim:b})});
    const j=await r.json(); if(!r.ok) throw new Error(j.hata||r.status);
    d.textContent=((performance.now()-t0)/1000).toFixed(2)+' sn';
    if(b==='json'){
      s.innerHTML=j.sonuc.map(c=>'<table><thead><tr><th>#</th><th>kelime</th><th>parçalar</th><th>sözlük hâli</th><th>tür</th><th>öge</th><th>baş</th><th>ek etiketleri</th></tr></thead><tbody>'+
        c.map((k,i)=>'<tr><td>'+(i+1)+'</td><td>'+kac(k.form)+(k.duzgun!==k.form?' <span class="durum">→ '+kac(k.duzgun)+'</span>':'')+'</td><td class="ek">'+kac(k.parcalar.join(' | '))+'</td><td>'+kac(k.lemma)+'</td><td>'+kac(k.tur)+'</td><td>'+kac(k.bag)+'</td><td>'+(k.bas_no?kac(c[k.bas_no-1].form):'(kök)')+'</td><td class="ek">'+kac(k.etiket)+'</td></tr>').join('')+'</tbody></table>').join('');
    } else { s.innerHTML='<pre>'+kac(j.sonuc)+'</pre>'; }
  }catch(e){ d.textContent='hata: '+e.message; }
}
</script></body></html>"""


def calistir(e, port=8000, adres="127.0.0.1", hizli=False):
    kilit = threading.Lock()                                          # model aynı anda tek isteği işler

    class Isleyici(BaseHTTPRequestHandler):
        def _yaz(s, kod, govde, tur="application/json; charset=utf-8"):
            b = govde.encode() if isinstance(govde, str) else govde
            s.send_response(kod)
            s.send_header("Content-Type", tur)
            s.send_header("Content-Length", str(len(b)))
            s.end_headers()
            s.wfile.write(b)

        def do_GET(s):
            if s.path in ("/", "/index.html"):
                return s._yaz(200, SAYFA, "text/html; charset=utf-8")
            s._yaz(404, json.dumps({"hata": "yok"}))

        def do_POST(s):
            if s.path != "/coz":
                return s._yaz(404, json.dumps({"hata": "yok"}))
            try:
                n = int(s.headers.get("Content-Length") or 0)
                if n > 2_000_000:
                    return s._yaz(413, json.dumps({"hata": "metin 2 MB'tan uzun"}))
                q = json.loads(s.rfile.read(n) or b"{}")
                metin, bicim = str(q.get("metin", "")), q.get("bicim", "json")
                with kilit:
                    if bicim == "conllu":
                        r = e.conllu(metin, hizli=hizli)
                    elif bicim == "duzelt":
                        r = e.duzelt(metin, hizli=hizli)
                    elif bicim == "bol":
                        r = "\n".join(" ".join("|".join(k.parcalar) for k in c) for c in e(metin, hizli=hizli))
                    else:
                        r = e.sozluk(metin, hizli=hizli)
                s._yaz(200, json.dumps({"sonuc": r}, ensure_ascii=False))
            except Exception as h:                                     # noqa: BLE001  (istemciye hata metni döner)
                s._yaz(400, json.dumps({"hata": str(h)}, ensure_ascii=False))

        def log_message(s, *a):
            pass

    print(f"EKİN-3 sunucusu: http://{adres}:{port}   (durdurmak için Ctrl+C)", flush=True)
    ThreadingHTTPServer((adres, port), Isleyici).serve_forever()
