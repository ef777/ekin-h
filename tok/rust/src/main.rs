use ekintok::{egit, kur2, Tokenizer};
use std::time::Instant;

fn belgeler(yol: &str) -> Vec<u8> {
    std::fs::read(yol).unwrap_or_else(|e| { eprintln!("{yol}: {e}"); std::process::exit(1) })
}
fn ayir(b: &[u8]) -> Vec<&str> {
    b.split(|&x| x == 0).filter_map(|x| std::str::from_utf8(x).ok()).filter(|x| !x.is_empty()).collect()
}

/// ekintok egit <kok.tsv> <kip:boy:obek:cikti>[,...] <metin>...     kip: B düz | E kök sınırlı | H kök hizalı | HR rastgele | HB köksüz
/// ekintok olc <metin> <tokenizer>...
/// ekintok goster <tokenizer> <cümle>...
fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("egit") => {
            let ham: Vec<Vec<u8>> = a[4..].iter().map(|y| belgeler(y)).collect();
            let m: Vec<&str> = ham.iter().flat_map(|b| ayir(b)).collect();
            let t = Instant::now();
            let k = egit::say(&m, 3, false);
            eprintln!("{} belge, {} ayrı ön parça, {:.0} sn", m.len(), k.len(), t.elapsed().as_secs_f32());
            for x in a[3].split(',') {
                let p: Vec<&str> = x.splitn(4, ':').collect();
                let ay = egit::Ayar { boy: p[1].parse().unwrap(), obek: p[2].parse().unwrap(), kok: ["E", "H", "HR"].contains(&p[0]), rastgele: p[0] == "HR", butun: p[0].starts_with('H') };
                let kok = if ay.kok { egit::kok_oku(&a[2], ay.rastgele).unwrap() } else { Default::default() };
                let t = Instant::now();
                let tok = egit::egit(&k, &m, kok, &ay);
                tok.kaydet(p[3]).unwrap();
                eprintln!("{} {} parça, {} birleşme, {} kök kaydı, {:.0} sn", p[3], tok.parcalar.len(), tok.birlesme.len(), tok.kokler.len(), t.elapsed().as_secs_f32());
            }
        }
        // ekintok kur2 <kok.tsv> <boy:öbek:işaret 0|1:kök 0|1:büyük harf işareti 0|1:çıktı>[,...] <metin>...
        Some("kur2") => {
            let ham: Vec<Vec<u8>> = a[4..].iter().map(|y| belgeler(y)).collect();
            let m: Vec<&str> = ham.iter().flat_map(|b| ayir(b)).collect();
            let t = Instant::now();
            let k = egit::say(&m, 3, true);
            eprintln!("{} belge, {} ayrı ön parça, {:.0} sn", m.len(), k.len(), t.elapsed().as_secs_f32());
            let kok = egit::kok_oku(&a[2], false).unwrap();
            for x in a[3].split(',') {
                let p: Vec<&str> = x.splitn(6, ':').collect();
                let t = Instant::now();
                let tok = kur2::kur(&k, &m, kok.clone(), &kur2::Ayar { boy: p[0].parse().unwrap(), obek: p[1].parse().unwrap(), isaret: p[2] == "1", kok: p[3] == "1", buyuk: p[4] == "1", egim: 0.002 });
                tok.kaydet(p[5]).unwrap();
                eprintln!("{} {} parça, {} kök kaydı, {:.0} sn", p[5], tok.parcalar.len(), tok.kokler.len(), t.elapsed().as_secs_f32());
            }
        }
        Some("olc") => {
            let ham = belgeler(&a[2]);
            let m = ayir(&ham);
            let bayt: usize = m.iter().map(|x| x.len()).sum();
            for y in &a[3..] {
                let t = Tokenizer::yukle(y).unwrap();
                let (mut v, s) = (Vec::with_capacity(bayt / 3), Instant::now());
                for x in &m { t.kodla(x, &mut v); }
                let tek = bayt as f64 / s.elapsed().as_secs_f64() / 1e6;
                let s = Instant::now();
                let c = t.toplu(&m);
                let cok = bayt as f64 / s.elapsed().as_secs_f64() / 1e6;
                let ayni = m.iter().zip(&c).all(|(x, v)| t.coz(v) == x.as_bytes()) && c.iter().map(|v| v.len()).sum::<usize>() == v.len();
                for (x, v) in m.iter().zip(&c) { let d = t.coz(v); if d != x.as_bytes() {
                    let i = d.iter().zip(x.as_bytes()).position(|(a, b)| a != b).unwrap_or(0).saturating_sub(20);
                    eprintln!("BOZUK: {:?} != {:?}", String::from_utf8_lossy(&x.as_bytes()[i..(i + 60).min(x.len())]), String::from_utf8_lossy(&d[i.min(d.len())..(i + 60).min(d.len())]));
                    break;
                } }
                println!("{y:32} sözlük {:6}  {:10} parça  {:.3} bayt/parça  tek çekirdek {tek:.0} MB/s  hepsi {cok:.0} MB/s  kayıpsız: {}", t.parcalar.len(), v.len(), bayt as f64 / v.len() as f64, if ayni { "evet" } else { "HAYIR" });
            }
        }
        Some("goster") => {
            let t = Tokenizer::yukle(&a[2]).unwrap();
            for c in &a[3..] {
                let mut v = Vec::new();
                t.kodla(c, &mut v);
                println!("{:3}  {}", v.len(), v.iter().map(|&i| String::from_utf8_lossy(&t.parcalar[i as usize]).into_owned()).collect::<Vec<_>>().join("|"));
            }
        }
        _ => eprintln!("kullanım: ekintok egit|olc|goster ..."),
    }
}
