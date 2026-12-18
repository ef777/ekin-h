//! İkinci nesil sözlük: adaylar BPE ile üretilir, sonra her parçanın yokluğunun metne kaç parça ekleyeceği tek tek hesaplanır
//! ve en değersizler turlar hâlinde atılır. Bölme, birleşme sırasıyla değil, en az parça verecek biçimde yapılır.
use crate::{egit, harf_basi, kucuk, Esle, Tokenizer};
use rayon::prelude::*;

pub struct Ayar { pub boy: usize, pub obek: usize, pub isaret: bool, pub kok: bool, pub buyuk: bool, pub egim: f32 }

/// Metinde geçmese de yeri ayrılan parçalar: girinti ve satır sonları (kod ve düzenli metin için)
fn sabitler() -> Vec<Vec<u8>> {
    let mut y: Vec<Vec<u8>> = [2, 3, 4, 7, 8, 11, 12, 15, 16].iter().map(|&n| vec![b' '; n]).collect();
    y.extend([1, 2, 3, 4].iter().skip(1).map(|&n| vec![b'\t'; n]));
    y.extend([&b"\n\n"[..], b"\r\n", b"\n\n\n"].iter().map(|x| x.to_vec()));
    for yil in 1980..=2035 { y.push(format!("{yil}").into()); y.push(format!(" {yil}").into()); }            // metinde seyrek olan yeni yıllar da tek parça
    y
}

pub fn kur(kelimeler: &[(Box<[u8]>, u32, bool)], metinler: &[&str], kokler: Esle<u8>, a: &Ayar) -> Tokenizer {
    let hedef = a.boy - a.obek;
    let on = egit::egit(kelimeler, metinler, kokler.clone(), &egit::Ayar { boy: hedef * 3 / 2, obek: 0, kok: a.kok, rastgele: false, butun: true });
    let mut p: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let mut sabit = sabitler();
    if a.buyuk { sabit.splice(0..0, [vec![0xFF, 1], vec![0xFF, 2]]); }                          // hiçbir metinde geçemeyecek baytlar
    p.extend(sabit.iter().cloned());
    let sabit_n = p.len();
    p.extend(on.parcalar.into_iter().skip(256).filter(|x| std::str::from_utf8(x).is_ok() && !sabit.contains(x)));
    // harf olmayan ön parçalar (noktalama, sayı) da bütün aday olur
    let var: crate::Kume = p.iter().map(|x| x.clone().into_boxed_slice()).collect();
    p.extend(kelimeler.iter().filter(|k| !k.2 && k.0.len() > 1 && k.0.len() < 24 && !var.contains(&k.0)).take(hedef / 8).map(|k| k.0.to_vec()));
    let mut kokler = if a.kok { kokler } else { Esle::default() };
    let mut bedel = vec![1.0f32; p.len()];
    const TUR: usize = 9;
    for tur in 0..=TUR {
        let t = Tokenizer::kur2(p.clone(), bedel.clone(), std::mem::take(&mut kokler), Esle::default(), true, a.buyuk);
        // (kullanım, yokluğunda eklenecek parça)
        let d = kelimeler.par_iter().fold(|| vec![(0u64, 0f64); p.len()], |mut d, (w, n, h)| {
            let (mut y, mut ara) = (Vec::new(), Vec::new());
            t.kelime2(w, *h, YOK, &mut ara, &mut y);
            let n0 = y.len();
            for (i, &x) in y.iter().enumerate() { if !y[..i].contains(&x) {
                d[x as usize].0 += *n as u64;
                if x as usize >= sabit_n {
                    let mut z = Vec::new();
                    t.kelime2(w, *h, x, &mut ara, &mut z);
                    d[x as usize].1 += *n as f64 * (z.len() - n0) as f64;
                }
            } }
            d
        }).reduce(|| vec![(0, 0.0); p.len()], |mut a, b| { for (x, y) in a.iter_mut().zip(b) { x.0 += y.0; x.1 += y.1; } a });
        kokler = t.kokler;
        for (b, x) in bedel.iter_mut().zip(&d) { *b = 1.0 + a.egim * (34.0 - ((x.0 + 1) as f32).log2()); }
        if tur == TUR { break; }
        let kalacak = if tur + 1 == TUR { hedef } else { hedef + (p.len() - hedef) * 6 / 10 };
        let mut o: Vec<usize> = (sabit_n..p.len()).collect();
        o.par_sort_unstable_by(|&x, &y| d[y].1.total_cmp(&d[x].1).then(x.cmp(&y)));
        o.truncate(kalacak.min(p.len()) - sabit_n);
        if tur + 1 < TUR { o.sort_unstable(); }
        let s: Vec<usize> = (0..sabit_n).chain(o).collect();
        p = s.iter().map(|&i| std::mem::take(&mut p[i])).collect();
        bedel = s.iter().map(|&i| bedel[i]).collect();
    }
    let t = Tokenizer::kur2(p.clone(), bedel.clone(), kokler, Esle::default(), true, a.buyuk);
    let dizi: Vec<(Vec<u32>, usize)> = kelimeler.par_iter().map_init(Vec::new, |ara, (w, _, h)| { let mut y = Vec::new(); t.kelime2(w, *h, YOK, ara, &mut y); (y, 0) }).collect();
    let mut kokler = t.kokler;
    let basi = if a.obek > 0 { egit::obekler(kelimeler, &dizi, metinler, a.obek, &mut p, a.isaret) } else { Esle::default() };
    bedel.resize(p.len(), 1.0);
    let mut k = Vec::new();
    let gecen: crate::Kume = kelimeler.iter().zip(&dizi).filter(|(w, d)| w.2 && d.0.len() > 1).filter_map(|(w, _)| {
        kucuk(&w.0[harf_basi(&w.0)..], &mut k).then(|| k.clone().into_boxed_slice())
    }).collect();
    kokler.retain(|w, _| gecen.contains(w));
    Tokenizer::kur2(p, bedel, kokler, basi, a.isaret, a.buyuk)
}
const YOK: u32 = u32::MAX;
