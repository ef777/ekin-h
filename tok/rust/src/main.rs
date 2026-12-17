use ekintok::{egit, Tokenizer};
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
            let k = egit::say(&m, 3);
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
