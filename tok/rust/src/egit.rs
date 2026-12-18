//! Sözlük eğitimi. Tek açgözlü döngü: her adımda metni en çok kısaltan parça eklenir.
//!   çift   : kelimenin içindeki iki komşu parça birleşir (BPE)
//!   bütün  : sık bir kelime doğrudan tek parça olur
//!   öbek   : sonda, tek parça olmuş kelimelerin sık yan yana gelişleri tek parça olur
use crate::{harf_basi, kok_sonu, kucuk, parca::Siniflar, Esle, Tokenizer};
use ahash::AHashMap;
use rayon::prelude::*;
use std::collections::BinaryHeap;

pub struct Ayar { pub boy: usize, pub obek: usize, pub kok: bool, pub rastgele: bool, pub butun: bool }

/// Her ön parça -> (sayı, harf öbeği mi); sık olandan seyreğe
pub fn say(metinler: &[&str], en_az: u32, iki: bool) -> Vec<(Box<[u8]>, u32, bool)> {
    let s = if iki { Siniflar::yeni2() } else { Siniflar::yeni() };
    let t = metinler.par_chunks(metinler.len() / 96 + 1).map(|b| {
        let mut t: Esle<(u32, bool)> = Esle::default();
        for m in b {
            let (m, mut i) = (m.as_bytes(), 0);
            while i < m.len() {
                let (j, h) = s.sonraki(m, i);
                match t.get_mut(&m[i..j]) { Some(x) => x.0 += 1, None => { t.insert(m[i..j].into(), (1, h)); } }
                i = j;
            }
        }
        t
    }).reduce(Esle::default, |mut a, mut b| {
        if a.len() < b.len() { std::mem::swap(&mut a, &mut b); }
        for (w, (n, h)) in b { a.entry(w).or_insert((0, h)).0 += n; }
        a
    });
    let mut v: Vec<_> = t.into_iter().filter(|(w, (n, _))| *n >= en_az && w.len() < 200).map(|(w, (n, h))| (w, n, h)).collect();
    v.par_sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v
}

/// küçük harfli kelime -> kökün bayt boyu (dosyada harf sayısı olarak)
pub fn kok_oku(yol: &str, rastgele: bool) -> std::io::Result<Esle<u8>> {
    let mut t = Esle::default();
    for x in std::fs::read_to_string(yol)?.lines() {
        let Some((w, k)) = x.split_once('\t') else { continue };
        let (n, mut k) = (w.chars().count(), k.trim().parse::<usize>().unwrap_or(0));
        if k == 0 || k >= n || w.len() > 250 { continue; }
        if rastgele {
            let h = w.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
            k = 1 + ((h ^ (h >> 29)) % (n as u64 - 1)) as usize;
        }
        t.insert(w.as_bytes().into(), w.chars().take(k).map(char::len_utf8).sum::<usize>() as u8);
    }
    Ok(t)
}

pub fn egit(kelimeler: &[(Box<[u8]>, u32, bool)], metinler: &[&str], kokler: Esle<u8>, a: &Ayar) -> Tokenizer {
    let mut ara = Vec::new();
    let mut parcalar: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let mut no: Esle<u32> = parcalar.iter().enumerate().map(|(i, p)| (p.clone().into_boxed_slice(), i as u32)).collect();
    // her kelime: kök ve ek dilimi ayrı tutulur; `sinir` = kök dilimindeki parça sayısı (0 = bölünmez)
    let mut dizi: Vec<(Vec<u32>, usize)> = kelimeler.iter().map(|(w, _, h)| {
        let k = if a.kok && *h { kok_sonu(w, &kokler, &mut ara) } else { 0 };
        (w.iter().map(|&b| b as u32).collect(), k)
    }).collect();
    let mut sayi: AHashMap<(u32, u32), i64> = AHashMap::new();
    let mut yer: AHashMap<(u32, u32), Vec<u32>> = AHashMap::new();
    for (i, (d, k)) in dizi.iter().enumerate() {
        for j in 0..d.len().saturating_sub(1) {
            if j + 1 == *k { continue; }
            let p = (d[j], d[j + 1]);
            *sayi.entry(p).or_default() += kelimeler[i].1 as i64;
            let y = yer.entry(p).or_default();
            if y.last() != Some(&(i as u32)) { y.push(i as u32); }
        }
    }
    // öncelik: kazanç, sonra çift > bütün, sonra küçük numara (aynı girdi -> aynı sözlük)
    type Aday = (i64, bool, std::cmp::Reverse<(u32, u32)>);
    let mut yigin: BinaryHeap<Aday> = sayi.iter().map(|(&p, &n)| (n, true, std::cmp::Reverse(p))).collect();
    if a.butun {
        yigin.extend(kelimeler.iter().enumerate().filter(|(_, k)| k.2 && k.0.len() > 1).map(|(i, k)| (k.1 as i64 * (k.0.len() as i64 - 1), false, std::cmp::Reverse((i as u32, 0)))));
    }
    let (hedef, mut birlesmeler) = (a.boy - a.obek, Vec::new());
    while parcalar.len() < hedef {
        let Some((n, cift, std::cmp::Reverse(p))) = yigin.pop() else { break };
        if n < 2 { break; }
        if !cift {
            let i = p.0 as usize;
            let g = kelimeler[i].1 as i64 * (dizi[i].0.len() as i64 - 1);
            if g < n { if g > 0 { yigin.push((g, false, std::cmp::Reverse(p))); } continue; }
            let w = &kelimeler[i].0;
            if !no.contains_key(w) { no.insert(w.clone(), parcalar.len() as u32); parcalar.push(w.to_vec()); }
            let (d, k) = std::mem::replace(&mut dizi[i], (vec![no[w]], 0));
            for j in 0..d.len() - 1 {
                if j + 1 != k { *sayi.get_mut(&(d[j], d[j + 1])).unwrap() -= kelimeler[i].1 as i64; }
            }
            continue;
        }
        let g = sayi.get(&p).copied().unwrap_or(0);
        if g < n { if g > 0 { yigin.push((g, true, std::cmp::Reverse(p))); } continue; }
        let w: Box<[u8]> = [&parcalar[p.0 as usize][..], &parcalar[p.1 as usize][..]].concat().into();
        let c = *no.entry(w.clone()).or_insert_with(|| { parcalar.push(w.to_vec()); parcalar.len() as u32 - 1 });
        birlesmeler.push((p.0, p.1, c));
        let mut yeni: AHashMap<(u32, u32), i64> = AHashMap::new();
        for i in yer.remove(&p).unwrap_or_default() {
            let f = kelimeler[i as usize].1 as i64;
            let (d, k) = &mut dizi[i as usize];
            let (mut y, mut yk, mut j) = (Vec::with_capacity(d.len()), 0, 0);
            while j < d.len() {
                if j == *k { yk = y.len(); }
                if j + 1 < d.len() && j + 1 != *k && (d[j], d[j + 1]) == p { y.push(c); j += 2; } else { y.push(d[j]); j += 1; }
            }
            if y.len() == d.len() { continue; }
            for j in 0..d.len() - 1 { if j + 1 != *k { *sayi.entry((d[j], d[j + 1])).or_default() -= f; } }
            for j in 0..y.len() - 1 {
                if j + 1 == yk { continue; }
                let q = (y[j], y[j + 1]);
                *sayi.entry(q).or_default() += f;
                if q.0 == c || q.1 == c {
                    *yeni.entry(q).or_default() += f;
                    let l = yer.entry(q).or_default();
                    if l.last() != Some(&i) { l.push(i); }
                }
            }
            *d = y;
            *k = yk;
        }
        sayi.remove(&p);
        for q in yeni.into_keys() { if let Some(&n) = sayi.get(&q) { if n > 0 { yigin.push((n, true, std::cmp::Reverse(q))); } } }
    }
    let obek_basi = if a.obek > 0 { obekler(kelimeler, &dizi, metinler, a.obek, &mut parcalar, false) } else { Esle::default() };
    // bütünü zaten sözlükte olan kelime için kök kaydı gerekmez; ötekiler, metinde bir kez bile geçse, kökünden bölünür
    let mut kokler = if a.kok { kokler } else { Esle::default() };
    let _ = a.rastgele;
    let mut k = Vec::new();
    let gecen: crate::Kume = kelimeler.iter().zip(&dizi).filter(|(w, d)| w.2 && d.0.len() > 1).filter_map(|(w, _)| {
        kucuk(&w.0[harf_basi(&w.0)..], &mut k).then(|| k.clone().into_boxed_slice())
    }).collect();
    kokler.retain(|w, _| gecen.contains(w));
    Tokenizer::kur(parcalar, &birlesmeler, kokler, obek_basi)
}

/// Yan yana sık gelen tek parçalık kelimeler öbek olur. Turlar hâlinde: her turda metin o ana kadarki öbeklerle yazılır,
/// komşu çiftler yeniden sayılır; böylece çakışan öbekler iki kez sayılmaz. Sonunda gerçekte az kullanılan öbekler atılır.
pub fn obekler(kelimeler: &[(Box<[u8]>, u32, bool)], dizi: &[(Vec<u32>, usize)], metinler: &[&str], adet: usize, parcalar: &mut Vec<Vec<u8>>, isaret: bool) -> Esle<u8> {
    const TUR: usize = 10;
    const EN_UZUN: usize = 5;                                                                  // kelime
    const ORNEK: usize = 900_000_000;                                                          // bayt; bellek sınırı
    let tek: Vec<usize> = (0..kelimeler.len()).filter(|&i| Tokenizer::obeklik(&kelimeler[i].0, kelimeler[i].2, isaret) && dizi[i].0.len() == 1).collect();
    let no: Esle<u32> = tek.iter().enumerate().map(|(n, &i)| (kelimeler[i].0.clone(), n as u32 + 1)).collect();
    let s = if isaret { Siniflar::yeni2() } else { Siniflar::yeni() };
    let toplam: usize = metinler.iter().map(|m| m.len()).sum();
    let adim = toplam / ORNEK + 1;
    let secili: Vec<&str> = metinler.iter().copied().step_by(adim).collect();
    // metin, kelime numaralarıyla; 0 = öbeğe giremeyen parça
    let ham: Vec<Vec<u32>> = secili.par_iter().map(|m| {
        let (m, mut i, mut y) = (m.as_bytes(), 0, Vec::with_capacity(m.len() / 5));
        while i < m.len() {
            let (j, h) = s.sonraki(m, i);
            let w = if h || isaret { no.get(&m[i..j]).copied().unwrap_or(0) } else { 0 };
            if w != 0 || y.last() != Some(&0) { y.push(w); }
            i = j;
        }
        y
    }).collect();
    let mut m = ham.clone();
    let mut birim: Vec<Vec<u32>> = std::iter::once(vec![]).chain((1..=tek.len() as u32).map(|i| vec![i])).collect();
    let mut var: AHashMap<Vec<u32>, u32> = AHashMap::new();
    for tur in 0..TUR {
        let mut v: Vec<u64> = m.par_iter().flat_map_iter(|d| d.windows(2).filter(|x| x[0] != 0 && x[1] != 0).map(|x| (x[0] as u64) << 32 | x[1] as u64)).collect();
        v.par_sort_unstable();
        let mut a: Vec<(usize, u64)> = v.chunk_by(|a, b| a == b).filter(|g| g.len() >= 4).map(|g| (g.len(), g[0])).collect();
        drop(v);
        a.par_sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let (hedef, mut eklenen) = (adet * 5 / 4 * (tur + 1) / TUR, 0);                        // dörtte bir fazla seçilir, sonra budanır
        for (_, k) in a {
            if var.len() >= hedef { break; }
            let y: Vec<u32> = birim[(k >> 32) as usize].iter().chain(&birim[k as u32 as usize]).copied().collect();
            if y.len() > EN_UZUN || var.contains_key(&y) { continue; }
            var.insert(y.clone(), birim.len() as u32);
            birim.push(y);
            eklenen += 1;
        }
        if eklenen == 0 { break; }
        m = ham.par_iter().map(|d| yaz(d, &var, EN_UZUN)).collect();
    }
    // budama: gerçek kullanım × kazandırdığı parça
    let mut kul = vec![0usize; birim.len()];
    for d in &m { for &x in d { kul[x as usize] += 1; } }
    let mut o: Vec<u32> = var.values().copied().collect();
    o.sort_unstable_by_key(|&x| (std::cmp::Reverse(kul[x as usize] * (birim[x as usize].len() - 1)), x));
    let mut bas: Esle<u8> = Esle::default();
    for x in o.into_iter().take(adet) {
        let b = &birim[x as usize];
        parcalar.push(b.iter().flat_map(|&w| kelimeler[tek[w as usize - 1]].0.iter().copied()).collect());
        let e = bas.entry(kelimeler[tek[b[0] as usize - 1]].0.clone()).or_insert(0);
        *e = (*e).max(b.len() as u8);
    }
    bas
}

/// Kodlayıcıyla aynı kural: her yerde en uzun öbek
fn yaz(d: &[u32], var: &AHashMap<Vec<u32>, u32>, en: usize) -> Vec<u32> {
    let (mut y, mut i) = (Vec::with_capacity(d.len()), 0);
    while i < d.len() {
        let n = if d[i] == 0 { 1 } else { (2..=en.min(d.len() - i)).rev().find(|&n| var.contains_key(&d[i..i + n])).unwrap_or(1) };
        y.push(if n > 1 { var[&d[i..i + n]] } else { d[i] });
        i += n;
    }
    y
}
