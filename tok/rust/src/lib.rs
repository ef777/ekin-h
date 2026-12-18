//! EKİN tokenizer: kök hizalı, kayıpsız, bayt temelli.
pub mod egit;
pub mod kur2;
pub mod parca;

use ahash::{AHashMap, AHashSet};
use parca::Siniflar;
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

pub type Esle<V> = AHashMap<Box<[u8]>, V>;

pub struct Tokenizer {
    pub parcalar: Vec<Vec<u8>>,
    /// parça -> numara
    pub sozluk: Esle<u32>,
    /// (sol, sağ) -> yeni parça; küçük numara = önce öğrenilmiş birleşme
    pub birlesme: AHashMap<(u32, u32), u32>,
    /// küçük harfli kelime -> kökün bayt boyu
    pub kokler: Esle<u8>,
    /// öbek başlatan ön parça -> o öbeklerin en çok kaç ön parça sürdüğü
    pub obek_basi: Esle<u8>,
    pub sinif: Box<Siniflar>,
    /// öbek ağacı: (düğüm, sonraki kelimenin parça numarası) -> (alt düğüm, burada biten öbeğin numarası ya da YOK)
    agac: AHashMap<u64, (u32, u32)>,
    /// iki baytın birleşmesi, doğrudan adresli
    ikili: Vec<u32>,
    /// ikinci nesil: parça bedelleri (doluysa en az parçalı bölme kullanılır) ve en uzun parça
    pub bedel: Vec<f32>,
    ara_agac: BaytAgaci,
    isaret: bool,
    /// büyük harf işaretleri (parça 256 ve 257) kullanılıyor mu
    pub buyuk: bool,
    kimlik: u64,
}

static SAYAC: AtomicU64 = AtomicU64::new(1);
const SIHIR: &[u8; 8] = b"EKINTOK1";
const SIHIR2: &[u8; 8] = b"EKINTOK2";

/// Küçük harfe çevirir (Türkçe I/İ); bayt boyu değişebilen harflerde None: o kelime bölünmez.
pub fn kucuk(w: &[u8], y: &mut Vec<u8>) -> bool {
    y.clear();
    let mut i = 0;
    while i < w.len() {
        let b = w[i];
        match b {
            b'I' => { y.extend("ı".as_bytes()); i += 1; }
            b'A'..=b'Z' => { y.push(b + 32); i += 1; }
            0..=0x7F => { y.push(b); i += 1; }
            0xC4 if w[i + 1] == 0xB0 => { y.push(b'i'); i += 2; }                              // İ
            0xC3 if (0x80..=0x9E).contains(&w[i + 1]) && w[i + 1] != 0x97 => { y.extend([0xC3, w[i + 1] + 32]); i += 2; } // Ç Ö Ü Â Î Û
            0xC4 if w[i + 1] == 0x9E => { y.extend([0xC4, 0x9F]); i += 2; }                    // Ğ
            0xC5 if w[i + 1] == 0x9E => { y.extend([0xC5, 0x9F]); i += 2; }                    // Ş
            0xC2..=0xDF => { y.extend(&w[i..i + 2]); i += 2; }
            0xE0..=0xEF => { y.extend(&w[i..i + 3]); i += 3; }
            _ => return false,
        }
    }
    true
}

/// Büyük harf işaretleri: sonraki kelimenin ilk harfi / bütün harfleri büyük
pub const ILK: u32 = 256;
pub const HEPSI: u32 = 257;

/// `kucuk`un tersi: ilk harfi ya da bütün harfleri büyütür (Türkçe i/ı)
pub fn buyut(w: &[u8], hepsi: bool, y: &mut Vec<u8>) {
    let mut i = 0;
    let mut bitti = false;
    while i < w.len() {
        let b = w[i];
        let n = if b < 0x80 { 1 } else if b < 0xE0 { 2 } else if b < 0xF0 { 3 } else { 4 }.min(w.len() - i);
        if bitti { y.extend(&w[i..i + n]); i += n; continue; }
        let x = if n == 2 { w[i + 1] } else { 0 };
        let harf = match b {
            b'i' => { y.extend("İ".as_bytes()); true }
            b'a'..=b'z' => { y.push(b - 32); true }
            0xC4 if x == 0xB1 => { y.push(b'I'); true }                                        // ı
            0xC3 if (0xA0..=0xBE).contains(&x) && x != 0xB7 => { y.extend([0xC3, x - 32]); true }
            0xC4 if x == 0x9F => { y.extend([0xC4, 0x9E]); true }                              // ğ
            0xC5 if x == 0x9F => { y.extend([0xC5, 0x9E]); true }                              // ş
            _ => { y.extend(&w[i..i + n]); std::str::from_utf8(&w[i..i + n]).is_ok_and(|s| s.chars().all(char::is_alphabetic)) }
        };
        i += n;
        bitti = harf && !hepsi;
    }
}

/// Ön parçanın harf kısmının başladığı yer
#[inline]
pub fn harf_basi(w: &[u8]) -> usize {
    match w[0] {
        b'a'..=b'z' | b'A'..=b'Z' => 0,
        0..=0x7F => 1,
        b => {
            let s = std::str::from_utf8(w).unwrap();
            let c = s.chars().next().unwrap();
            if c.is_alphabetic() { 0 } else if b < 0xE0 { 2 } else if b < 0xF0 { 3 } else { 4 }
        }
    }
}

/// Kökün w içinde bittiği bayt (0 = bölme). Harf sayısı korunduğu için büyük harfli yazımda da doğru yere düşer.
pub fn kok_sonu(w: &[u8], kokler: &Esle<u8>, ara: &mut Vec<u8>) -> usize {
    let h = harf_basi(w);
    if !kucuk(&w[h..], ara) {
        return 0;
    }
    let Some(&k) = kokler.get(ara.as_slice()) else { return 0 };
    let harf = |s: &[u8]| s.iter().filter(|b| **b & 0xC0 != 0x80).count();
    let (hedef, mut i, mut n) = (harf(&ara[..k as usize]), h, 0);
    while i < w.len() && n < hedef {
        i += 1;
        while i < w.len() && w[i] & 0xC0 == 0x80 { i += 1; }
        n += 1;
    }
    if i < w.len() { i } else { 0 }
}

/// Parçaların bayt ağacı; dallar açık adresli tek tabloda: anahtar = düğüm << 8 | bayt
#[derive(Default)]
struct BaytAgaci { dal: Vec<(u32, u32)>, biten: Vec<u32> }
impl BaytAgaci {
    #[inline(always)]
    fn yer(a: u32) -> usize { (a as u64).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(26) as usize }
    fn kur(p: &[Vec<u8>]) -> Self {
        let toplam: usize = p.iter().map(|x| x.len()).sum();
        let mut t = BaytAgaci { dal: vec![(YOK, 0); (toplam * 2).next_power_of_two()], biten: vec![YOK] };
        let m = t.dal.len() - 1;
        for (no, x) in p.iter().enumerate() {
            let mut d = 0u32;
            for &b in x {
                let a = d << 8 | b as u32;
                let mut i = Self::yer(a) & m;
                while t.dal[i].0 != a && t.dal[i].0 != YOK { i = (i + 1) & m; }
                if t.dal[i].0 == YOK { t.dal[i] = (a, t.biten.len() as u32); t.biten.push(YOK); }
                d = t.dal[i].1;
            }
            t.biten[d as usize] = no as u32;
        }
        t
    }
    #[inline(always)]
    fn in_(&self, d: u32, b: u8) -> u32 {
        let (a, m) = (d << 8 | b as u32, self.dal.len() - 1);
        let mut i = Self::yer(a) & m;
        loop {
            let e = self.dal[i];
            if e.0 == a { return e.1; }
            if e.0 == YOK { return YOK; }
            i = (i + 1) & m;
        }
    }
}

impl Tokenizer {
    pub fn kur(parcalar: Vec<Vec<u8>>, birlesmeler: &[(u32, u32, u32)], kokler: Esle<u8>, obek_basi: Esle<u8>) -> Self {
        let sozluk = parcalar.iter().enumerate().map(|(i, p)| (p.clone().into_boxed_slice(), i as u32)).collect();
        let birlesme = birlesmeler.iter().map(|&(a, b, c)| ((a, b), c)).collect();
        let mut ikili = vec![YOK; 65536];
        for &(a, b, c) in birlesmeler { if a < 256 && b < 256 { ikili[(a << 8 | b) as usize] = c; } }
        let mut t = Tokenizer { ikili, parcalar, sozluk, birlesme, kokler, obek_basi, bedel: vec![], ara_agac: BaytAgaci::default(), isaret: false, buyuk: false, sinif: Siniflar::yeni(), agac: AHashMap::new(), kimlik: SAYAC.fetch_add(1, Ordering::Relaxed) };
        t.agac_kur();
        t
    }

    pub fn kur2(parcalar: Vec<Vec<u8>>, bedel: Vec<f32>, kokler: Esle<u8>, obek_basi: Esle<u8>, isaret: bool, buyuk: bool) -> Self {
        let sozluk = parcalar.iter().enumerate().map(|(i, p)| (p.clone().into_boxed_slice(), i as u32)).collect();
        let ara_agac = BaytAgaci::kur(&parcalar);
        let mut t = Tokenizer { ikili: vec![], parcalar, sozluk, birlesme: AHashMap::new(), kokler, obek_basi, ara_agac, bedel, isaret, buyuk, sinif: Siniflar::yeni2(), agac: AHashMap::new(), kimlik: SAYAC.fetch_add(1, Ordering::Relaxed) };
        t.agac_kur();
        t
    }

    /// Kelimeyi olduğu gibi ya da "büyük harf işareti + küçük yazılışı" olarak böler; hangisi kısaysa
    pub fn kelime2(&self, w: &[u8], harfli: bool, yasak: u32, ara: &mut Vec<u8>, cikti: &mut Vec<u32>) {
        if let Some(&i) = self.sozluk.get(w) { if i != yasak { cikti.push(i); return; } }
        let kok = |w: &[u8], ara: &mut Vec<u8>| if harfli && !self.kokler.is_empty() { kok_sonu(w, &self.kokler, ara) } else { 0 };
        let bas = cikti.len();
        self.enaz(w, kok(w, ara), yasak, cikti);
        let n = cikti.len() - bas;
        if !self.buyuk || !harfli || n < 3 { return; }
        let h = harf_basi(w);
        if !kucuk(&w[h..], ara) { return; }
        let mut k = w[..h].to_vec();
        k.extend_from_slice(ara);
        if k == w { return; }
        let mut y = Vec::with_capacity(w.len() + 2);
        let mut isaret = YOK;
        for (no, hepsi) in [(ILK, false), (HEPSI, true)] {
            y.clear();
            buyut(&k, hepsi, &mut y);
            if y == w { isaret = no; break; }
        }
        if isaret == YOK || isaret == yasak { return; }
        let mut z = Vec::new();
        let kk = kok(&k, ara);
        self.enaz(&k, kk, yasak, &mut z);
        if z.len() + 1 < n && z.iter().all(|&i| !(128..258).contains(&i)) {
            cikti.truncate(bas);
            cikti.push(isaret);
            cikti.extend(z);
        }
    }

    /// En düşük bedelli bölünüş. k > 0 ise önce k'de kesilir (kökün bittiği yer). `yasak` parça yokmuş gibi davranılır.
    pub fn enaz(&self, w: &[u8], k: usize, yasak: u32, cikti: &mut Vec<u32>) {
        if let Some(&i) = self.sozluk.get(w) { if i != yasak { cikti.push(i); return; } }
        if k > 0 && k < w.len() {
            self.dilim(&w[..k], yasak, cikti);
            return self.dilim(&w[k..], yasak, cikti);
        }
        self.dilim(w, yasak, cikti)
    }

    fn dilim(&self, w: &[u8], yasak: u32, cikti: &mut Vec<u32>) {
        if let Some(&i) = self.sozluk.get(w) { if i != yasak { cikti.push(i); return; } }
        let n = w.len();
        if n > 250 {                                                                           // olağan dışı uzun dizi
            let k = (1..=240).rev().find(|&k| w[k] & 0xC0 != 0x80).unwrap_or(240);
            self.dilim(&w[..k], yasak, cikti);
            return self.dilim(&w[k..], yasak, cikti);
        }
        let mut en = [(f32::INFINITY, 0u32, 0u8); 256];                                        // [son]: (bedel, parça, parçanın başı)
        en[0].0 = 0.0;
        for i in 0..n {
            let b = en[i].0;
            if b == f32::INFINITY { continue; }
            let y = b + self.bedel[w[i] as usize] + 0.5;                                       // çıplak bayt: son çare
            if y < en[i + 1].0 { en[i + 1] = (y, w[i] as u32, i as u8); }
            if w[i] & 0xC0 == 0x80 { continue; }
            let mut d = 0;
            for j in i + 1..=n {
                d = self.ara_agac.in_(d, w[j - 1]);
                if d == YOK { break; }
                let p = self.ara_agac.biten[d as usize];
                if p != YOK && p != yasak {
                    let y = b + self.bedel[p as usize];
                    if y < en[j].0 { en[j] = (y, p, i as u8); }
                }
            }
        }
        let (bas, mut j) = (cikti.len(), n);
        while j > 0 { cikti.push(en[j].1); j = en[j].2 as usize; }
        cikti[bas..].reverse();
    }

    /// Öbeğe girebilir mi: kelime ya da (izin varsa) satır sonu içermeyen noktalama
    pub fn obeklik(w: &[u8], harfli: bool, isaret: bool) -> bool {
        harfli || isaret && w.iter().all(|b| !b.is_ascii_digit() && *b != b'\n' && *b != b'\r') && w.iter().any(|b| !b.is_ascii_whitespace())
    }

    /// Kelimenin düğümü kendi parça numarasıdır; daha derin düğümler sözlüğün bittiği yerden sayılır
    fn agac_kur(&mut self) {
        let mut sonraki = self.parcalar.len() as u32;
        for (no, p) in self.parcalar.iter().enumerate() {
            let (mut i, mut k) = (0, Vec::new());
            while i < p.len() && std::str::from_utf8(p).is_ok() {
                let (j, h) = self.sinif.sonraki(p, i);
                match self.sozluk.get(&p[i..j]) { Some(&x) if Self::obeklik(&p[i..j], h, self.isaret) => k.push(x), _ => { k.clear(); break } }
                i = j;
            }
            if k.len() < 2 || !self.obek_basi.contains_key(self.parcalar[k[0] as usize].as_slice()) { continue; }
            let mut d = k[0];
            for (n, &x) in k[1..].iter().enumerate() {
                let e = self.agac.entry((d as u64) << 32 | x as u64).or_insert_with(|| { sonraki += 1; (sonraki - 1, YOK) });
                if n + 2 == k.len() { e.1 = no as u32; }
                d = e.0;
            }
        }
    }

    /// Birleşmeler öğrenildikleri sırayla uygulanır (en küçük numaralı yeni parça önce)
    fn bpe(&self, w: &[u8], cikti: &mut Vec<u32>) {
        if w.is_empty() { return; }
        if let Some(&i) = self.sozluk.get(w) {
            cikti.push(i);
            return;
        }
        let mut p = [0u32; 256];                                                               // ilk 256 parça = baytlar
        let mut r = [YOK; 256];                                                                // r[i]: p[i] ile p[i+1] birleşirse çıkan parça
        if w.len() > 255 {                                                                     // olağan dışı uzun harf dizisi
            let k = (1..=250).rev().find(|&k| w[k] & 0xC0 != 0x80).unwrap_or(250);
            self.bpe(&w[..k], cikti);
            return self.bpe(&w[k..], cikti);
        }
        let mut n = w.len();
        for (i, &b) in w.iter().enumerate() { p[i] = b as u32; }
        for i in 0..n - 1 { r[i] = self.ikili[(w[i] as usize) << 8 | w[i + 1] as usize]; }
        let bul = |a: u32, b: u32| self.birlesme.get(&(a, b)).copied().unwrap_or(YOK);
        while n > 1 {
            let (mut i, mut c) = (0, YOK);
            for (j, &x) in r[..n - 1].iter().enumerate() { if x < c { c = x; i = j; } }
            if c == YOK { break; }
            p[i] = c;
            p.copy_within(i + 2..n, i + 1);
            r.copy_within(i + 1..n - 1, i);
            n -= 1;
            r[n - 1] = YOK;
            if i + 1 < n { r[i] = bul(c, p[i + 1]); }
            if i > 0 { r[i - 1] = bul(p[i - 1], c); }
        }
        cikti.extend_from_slice(&p[..n]);
    }

    pub fn kelime(&self, w: &[u8], harfli: bool, ara: &mut Vec<u8>, cikti: &mut Vec<u32>) {
        if let Some(&i) = self.sozluk.get(w) {
            cikti.push(i);
            return;
        }
        if !self.bedel.is_empty() { return self.kelime2(w, harfli, YOK, ara, cikti); }
        let k = if harfli && !self.kokler.is_empty() { kok_sonu(w, &self.kokler, ara) } else { 0 };
        self.bpe(&w[..k], cikti);
        self.bpe(&w[k..], cikti);
    }

    pub fn kodla(&self, s: &str, cikti: &mut Vec<u32>) {
        ONBELLEK.with(|o| {
            let mut o = o.borrow_mut();
            if o.kimlik != self.kimlik {
                *o = Onbellek { kimlik: self.kimlik, ..Default::default() };
            }
            self.kodla_ic(s.as_bytes(), cikti, &mut o)
        })
    }

    /// i'deki ön parçanın sonu ve kaydı
    #[inline(always)]
    fn bak(&self, s: &[u8], i: usize, o: &mut Onbellek) -> (usize, Kayit) {
        let (j, harfli) = self.sinif.sonraki(s, i);
        let kisa = j - i < 16;
        let k = if kisa { o.kisa.bul(anahtar(s, i, j)) } else { o.uzun.get(&s[i..j]).copied() };
        (j, match k { Some(k) => k, None => self.yeni_kayit(&s[i..j], harfli, kisa.then(|| anahtar(s, i, j)), o) })
    }

    #[cold]
    fn yeni_kayit(&self, w: &[u8], harfli: bool, a: Option<u128>, o: &mut Onbellek) -> Kayit {
        if o.havuz.len() > 1 << 24 || o.uzun.len() > 1 << 20 {                                 // bellek sınırı: baştan başla
            o.kisa = Kisa::default();
            o.uzun.clear();
            o.havuz.clear();
        }
        let (mut ara, yer) = (std::mem::take(&mut o.ara), o.havuz.len());
        self.kelime(w, harfli, &mut ara, &mut o.havuz);
        o.ara = ara;
        let n = o.havuz.len() - yer;
        let k = if n == 1 { Kayit { n: 1, yer: o.havuz.pop().unwrap(), obek: Self::obeklik(w, harfli, self.isaret) as u32 } } else { Kayit { n: n as u32, yer: yer as u32, obek: 0 } };
        let k = Kayit { obek: if k.obek == 1 { if self.obek_basi.contains_key(w) { 2 } else { 1 } } else { 0 }, ..k };
        match a { Some(a) => o.kisa.ekle(a, k), None => { o.uzun.insert(w.into(), k); } }
        k
    }

    fn kodla_ic(&self, s: &[u8], cikti: &mut Vec<u32>, o: &mut Onbellek) {
        if s.is_empty() { return; }
        // ileri bakılan kelimeler: yeniden taranmaz
        let mut ileri = [(0usize, Kayit::default()); 8];
        let (mut bas, mut dolu) = (0usize, 0usize);
        let (mut son, mut k) = self.bak(s, 0, o);
        loop {
            let mut atla = 0;                                                                  // öbeğe giren ek kelime sayısı
            if k.obek == 2 {
                let (mut d, mut m, mut parca, mut q) = (k.yer, 0, YOK, if dolu > 0 { ileri[(bas + dolu - 1) & 7].0 } else { son });
                while m < 7 {
                    if m == dolu {
                        if q >= s.len() { break; }
                        let x = self.bak(s, q, o);
                        ileri[(bas + m) & 7] = x;
                        q = x.0;
                        dolu += 1;
                    }
                    let x = ileri[(bas + m) & 7].1;
                    if x.obek == 0 { break; }
                    let Some(&(alt, t)) = self.agac.get(&((d as u64) << 32 | x.yer as u64)) else { break };
                    m += 1;
                    if t != YOK { parca = t; atla = m; }
                    d = alt;
                }
                if atla > 0 { cikti.push(parca); }
            }
            if atla == 0 {
                if k.n == 1 { cikti.push(k.yer) } else { cikti.extend_from_slice(&o.havuz[k.yer as usize..(k.yer + k.n) as usize]) }
            } else {
                son = ileri[(bas + atla - 1) & 7].0;
                bas += atla;
                dolu -= atla;
            }
            if dolu > 0 {
                (son, k) = ileri[bas & 7];
                bas += 1;
                dolu -= 1;
            } else {
                if son >= s.len() { break; }
                (son, k) = self.bak(s, son, o);
            }
        }
    }

    pub fn coz(&self, ids: &[u32]) -> Vec<u8> {
        let mut y = Vec::with_capacity(ids.len() * 5);
        if !self.buyuk {
            for &i in ids { y.extend(&self.parcalar[i as usize]); }
            return y;
        }
        let mut kip = 0;                                                                       // 1: ilk harf büyüyecek, 2: kelimenin ilk parçası, 3: sonraki parçaları
        for &i in ids {
            if i == ILK { kip = 1; continue; }
            if i == HEPSI { kip = 2; continue; }
            let p = &self.parcalar[i as usize];
            if kip == 3 && (p[0] == 0 || std::str::from_utf8(p).map_or(true, |s| !s.chars().next().is_some_and(char::is_alphabetic))) { kip = 0; }
            match kip {
                0 => y.extend(p),
                1 => { buyut(p, false, &mut y); if std::str::from_utf8(p).is_ok_and(|s| s.chars().any(char::is_alphabetic)) { kip = 0; } }
                _ => { buyut(p, true, &mut y); kip = 3; }
            }
        }
        y
    }

    pub fn toplu(&self, metinler: &[&str]) -> Vec<Vec<u32>> {
        metinler.par_iter().map(|m| { let mut v = Vec::with_capacity(m.len() / 4); self.kodla(m, &mut v); v }).collect()
    }

    pub fn kaydet(&self, yol: &str) -> std::io::Result<()> {
        let mut y = if self.bedel.is_empty() { SIHIR } else { SIHIR2 }.to_vec();
        let u = |y: &mut Vec<u8>, v: usize| y.extend((v as u32).to_le_bytes());
        u(&mut y, self.parcalar.len());
        for p in &self.parcalar { y.extend((p.len() as u16).to_le_bytes()); y.extend(p); }
        if !self.bedel.is_empty() { y.push(self.isaret as u8 | (self.buyuk as u8) << 1); for b in &self.bedel { y.extend(b.to_le_bytes()); } }
        let mut b: Vec<_> = self.birlesme.iter().map(|(&(a, b), &c)| (c, a, b)).collect();
        b.sort_unstable();
        u(&mut y, b.len());
        for (c, a, d) in b { u(&mut y, a as usize); u(&mut y, d as usize); u(&mut y, c as usize); }
        for t in [&self.kokler, &self.obek_basi] {
            let mut k: Vec<_> = t.iter().collect();
            k.sort_unstable();
            u(&mut y, k.len());
            for (w, &n) in k { y.extend((w.len() as u16).to_le_bytes()); y.extend(w.iter()); y.push(n); }
        }
        std::fs::write(yol, y)
    }

    pub fn yukle(yol: &str) -> std::io::Result<Self> {
        let y = std::fs::read(yol)?;
        let hata = || std::io::Error::new(std::io::ErrorKind::InvalidData, "geçersiz tokenizer dosyası");
        let iki = y.get(..8) == Some(SIHIR2);
        if !iki && y.get(..8) != Some(SIHIR) { return Err(hata()); }
        let mut i = 8;
        let mut al = |n: usize| -> std::io::Result<&[u8]> { let p = y.get(i..i + n).ok_or_else(hata)?; i += n; Ok(p) };
        macro_rules! u32_al { () => { u32::from_le_bytes(al(4)?.try_into().unwrap()) } }
        macro_rules! dizi_al { () => {{ let n = u16::from_le_bytes(al(2)?.try_into().unwrap()) as usize; al(n)? }} }
        let n = u32_al!();
        let mut p = Vec::with_capacity(n as usize);
        for _ in 0..n { p.push(dizi_al!().to_vec()); }
        let (mut isaret, mut bedel) = (0, vec![]);
        if iki { isaret = al(1)?[0]; for _ in 0..n { bedel.push(f32::from_le_bytes(al(4)?.try_into().unwrap())); } }
        let n = u32_al!();
        let mut b = Vec::with_capacity(n as usize);
        for _ in 0..n { b.push((u32_al!(), u32_al!(), u32_al!())); }
        let mut t = [Esle::default(), Esle::default()];
        for e in t.iter_mut() {
            let n = u32_al!();
            e.reserve(n as usize);
            for _ in 0..n { let w: Box<[u8]> = dizi_al!().into(); let v = al(1)?[0]; e.insert(w, v); }
        }
        let [k, o] = t;
        Ok(if iki { Self::kur2(p, bedel, k, o, isaret & 1 != 0, isaret & 2 != 0) } else { Self::kur(p, &b, k, o) })
    }
}

/// obek: 0 öbeğe giremez, 1 öbekte geçebilir, 2 öbek başlatabilir. n == 1 ise `yer` parçanın kendisi, değilse havuzdaki başlangıç
#[derive(Clone, Copy, Default)]
struct Kayit { obek: u32, n: u32, yer: u32 }

const YOK: u32 = u32::MAX;

/// 15 bayta kadar olan kelime tek sayıya sığar: içerik + en üst baytta boyu
#[inline(always)]
fn anahtar(s: &[u8], i: usize, j: usize) -> u128 {
    let n = j - i;
    let v = if i + 16 <= s.len() {
        u128::from_le_bytes(s[i..i + 16].try_into().unwrap()) & ((1u128 << (8 * n)) - 1)
    } else {
        let mut b = [0u8; 16];
        b[..n].copy_from_slice(&s[i..j]);
        u128::from_le_bytes(b)
    };
    v | (n as u128) << 120
}

/// Açık adresli tablo; anahtar 0 = boş (boy baytı hiçbir zaman 0 değil)
struct Kisa { t: Vec<(u128, Kayit)>, n: usize }
impl Default for Kisa { fn default() -> Self { Kisa { t: vec![(0, Kayit::default()); 1 << 14], n: 0 } } }
impl Kisa {
    #[inline(always)]
    fn yer(a: u128) -> usize {
        let m = (a as u64 ^ 0x9E3779B97F4A7C15) as u128 * ((a >> 64) as u64 ^ 0xD6E8FEB86659FD93) as u128;
        (m as u64 ^ (m >> 64) as u64) as usize
    }
    #[inline(always)]
    fn bul(&self, a: u128) -> Option<Kayit> {
        let m = self.t.len() - 1;
        let mut i = Self::yer(a) & m;
        loop {
            let e = &self.t[i];
            if e.0 == a { return Some(e.1); }
            if e.0 == 0 { return None; }
            i = (i + 1) & m;
        }
    }
    fn ekle(&mut self, a: u128, k: Kayit) {
        if self.n * 2 >= self.t.len() {
            let eski = std::mem::replace(&mut self.t, vec![(0, Kayit::default()); 0]);
            self.t = vec![(0, Kayit::default()); eski.len() * 2];
            self.n = 0;
            for (a, k) in eski { if a != 0 { self.ekle(a, k); } }
        }
        let m = self.t.len() - 1;
        let mut i = Self::yer(a) & m;
        while self.t[i].0 != 0 { i = (i + 1) & m; }
        self.t[i] = (a, k);
        self.n += 1;
    }
}

#[derive(Default)]
struct Onbellek { kimlik: u64, kisa: Kisa, uzun: Esle<Kayit>, havuz: Vec<u32>, ara: Vec<u8> }
thread_local!(static ONBELLEK: RefCell<Onbellek> = RefCell::new(Onbellek::default()));

pub type Kume = AHashSet<Box<[u8]>>;

// ------------------------------------------------------------------ C arayüzü (Python ctypes)
/// # Safety
/// yol UTF-8 ve `n` bayt olmalı.
#[no_mangle]
pub unsafe extern "C" fn ekintok_yukle(yol: *const u8, n: usize) -> *mut Tokenizer {
    let y = std::slice::from_raw_parts(yol, n);
    match std::str::from_utf8(y).ok().and_then(|y| Tokenizer::yukle(y).ok()) { Some(t) => Box::into_raw(Box::new(t)), None => std::ptr::null_mut() }
}
/// # Safety
/// t, ekintok_yukle'den gelmiş olmalı.
#[no_mangle]
pub unsafe extern "C" fn ekintok_birak(t: *mut Tokenizer) { if !t.is_null() { drop(Box::from_raw(t)); } }
/// # Safety
/// t geçerli olmalı.
#[no_mangle]
pub unsafe extern "C" fn ekintok_boy(t: *const Tokenizer) -> u32 { (*t).parcalar.len() as u32 }
/// Metinler art arda `s` içinde, `sinir[k]..sinir[k+1]`. Parçalar `cikti`ya (en az toplam bayt kadar yer), her metnin parça sayısı `boy`a yazılır.
/// `cok` != 0 ise bütün çekirdekler kullanılır. -> toplam parça; geçersiz UTF-8'de usize::MAX
/// # Safety
/// Gösterilen alanlar yeterli boyda olmalı.
#[no_mangle]
pub unsafe extern "C" fn ekintok_kodla(t: *const Tokenizer, s: *const u8, sinir: *const u64, m: usize, cikti: *mut u32, boy: *mut u64, cok: u32) -> usize {
    let (t, sinir) = (&*t, std::slice::from_raw_parts(sinir, m + 1));
    let s = std::slice::from_raw_parts(s, sinir[m] as usize);
    let boy = std::slice::from_raw_parts_mut(boy, m);
    let mut metin = Vec::with_capacity(m);
    for k in 0..m {
        match std::str::from_utf8(&s[sinir[k] as usize..sinir[k + 1] as usize]) { Ok(x) => metin.push(x), Err(_) => return usize::MAX }
    }
    let cikti = std::slice::from_raw_parts_mut(cikti, s.len());
    let mut y = 0;
    if cok != 0 {
        for (k, v) in t.toplu(&metin).iter().enumerate() { cikti[y..y + v.len()].copy_from_slice(v); boy[k] = v.len() as u64; y += v.len(); }
    } else {
        let mut v = Vec::new();
        for (k, x) in metin.iter().enumerate() { v.clear(); t.kodla(x, &mut v); cikti[y..y + v.len()].copy_from_slice(&v); boy[k] = v.len() as u64; y += v.len(); }
    }
    y
}
/// # Safety
/// `cikti` en az `yer` bayt. -> gereken bayt (yer yetmezse yazılmaz)
#[no_mangle]
pub unsafe extern "C" fn ekintok_coz(t: *const Tokenizer, ids: *const u32, n: usize, cikti: *mut u8, yer: usize) -> usize {
    let ids = std::slice::from_raw_parts(ids, n);
    if ids.iter().any(|&i| i as usize >= (*t).parcalar.len()) { return usize::MAX; }
    let y = (*t).coz(ids);
    if y.len() <= yer { std::ptr::copy_nonoverlapping(y.as_ptr(), cikti, y.len()); }
    y.len()
}
