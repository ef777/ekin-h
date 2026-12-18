//! Metni ön parçalara ayırır. Kurallar (soldan sağa, ilk uyan):
//!   1. harf öbeği, önünde en çok bir tane harf/rakam/satır sonu olmayan karakter (" kitap", "'nin", "(bu")
//!   2. en çok üç rakam, önünde isteğe bağlı boşluk
//!   3. noktalama öbeği, önünde isteğe bağlı boşluk, arkasında satır sonları
//!   4. satır sonuyla biten boşluk; öteki boşluk (son boşluk sonraki kelimeye kalır)

pub const DIGER: u8 = 0;
pub const HARF: u8 = 1;
pub const RAKAM: u8 = 2;
pub const BOSLUK: u8 = 3;
pub const SATIR: u8 = 4;

/// İkinci alan: 1900-2099 arası yıllar tek ön parça mı
pub struct Siniflar([u8; 65536], bool);

impl Siniflar {
    pub fn yeni() -> Box<Self> {
        let mut t = Box::new(Siniflar([0; 65536], false));
        for i in 0..65536u32 {
            if let Some(c) = char::from_u32(i) {
                t.0[i as usize] = Self::hesapla(c);
            }
        }
        t
    }
    pub fn yeni2() -> Box<Self> {
        let mut t = Self::yeni();
        t.1 = true;
        t
    }
    fn hesapla(c: char) -> u8 {
        if c == '\n' || c == '\r' { SATIR }
        else if c.is_alphabetic() { HARF }
        else if c.is_numeric() { RAKAM }
        else if c.is_whitespace() { BOSLUK }
        else { DIGER }
    }
    /// s[i]'deki karakterin sınıfı ve bayt boyu
    #[inline(always)]
    pub fn bak(&self, s: &[u8], i: usize) -> (u8, usize) {
        let b = s[i];
        if b < 0x80 {
            return (self.0[b as usize], 1);
        }
        if b < 0xE0 {
            let c = ((b as usize & 0x1F) << 6) | (s[i + 1] as usize & 0x3F);
            return (self.0[c], 2);
        }
        if b < 0xF0 {
            let c = ((b as usize & 0x0F) << 12) | ((s[i + 1] as usize & 0x3F) << 6) | (s[i + 2] as usize & 0x3F);
            return (self.0[c], 3);
        }
        let c = ((b as u32 & 7) << 18) | ((s[i + 1] as u32 & 0x3F) << 12) | ((s[i + 2] as u32 & 0x3F) << 6) | (s[i + 3] as u32 & 0x3F);
        (char::from_u32(c).map_or(DIGER, Self::hesapla), 4)
    }

    /// Bir sonraki ön parçanın sonu ve harf öbeği mi. `i < s.len()` olmalı; s geçerli UTF-8.
    #[inline]
    pub fn sonraki(&self, s: &[u8], i: usize) -> (usize, bool) {
        let n = s.len();
        let (k, u) = self.bak(s, i);
        let mut j = i + u;
        match k {
            HARF => (self.harfler(s, j), true),
            RAKAM => (if self.yil(s, i) { i + 4 } else { self.rakamlar(s, j, 2) }, false),
            SATIR => (self.bosluklar(s, i), false),
            _ => {
                if j < n {
                    let (k2, u2) = self.bak(s, j);
                    if k2 == HARF {
                        return (self.harfler(s, j + u2), true);
                    }
                    if s[i] == b' ' {
                        if k2 == RAKAM {
                            return (if self.yil(s, j) { j + 4 } else { self.rakamlar(s, j + u2, 2) }, false);
                        }
                        if k2 == DIGER {
                            j += u2;
                            return (self.noktalar(s, j), false);
                        }
                    }
                }
                if k == BOSLUK { (self.bosluklar(s, i), false) } else { (self.noktalar(s, j), false) }
            }
        }
    }
    fn yil(&self, s: &[u8], i: usize) -> bool {
        self.1 && i + 4 <= s.len() && (s[i..i + 2] == *b"19" || s[i..i + 2] == *b"20") && s[i + 2..i + 4].iter().all(u8::is_ascii_digit)
            && s.get(i + 4).is_none_or(|b| !b.is_ascii_digit()) && (i == 0 || !s[i - 1].is_ascii_digit())
    }
    #[inline(always)]
    fn harfler(&self, s: &[u8], mut j: usize) -> usize {
        while j < s.len() {
            let (k, u) = self.bak(s, j);
            if k != HARF { break; }
            j += u;
        }
        j
    }
    fn rakamlar(&self, s: &[u8], mut j: usize, mut kalan: u32) -> usize {
        while j < s.len() && kalan > 0 {
            let (k, u) = self.bak(s, j);
            if k != RAKAM { break; }
            j += u;
            kalan -= 1;
        }
        j
    }
    fn noktalar(&self, s: &[u8], mut j: usize) -> usize {
        while j < s.len() {
            let (k, u) = self.bak(s, j);
            if k != DIGER { break; }
            j += u;
        }
        while j < s.len() && (s[j] == b'\n' || s[j] == b'\r') { j += 1; }
        j
    }
    fn bosluklar(&self, s: &[u8], i: usize) -> usize {
        let (mut j, mut satir, mut son) = (i, 0, i);
        while j < s.len() {
            let (k, u) = self.bak(s, j);
            if k != BOSLUK && k != SATIR { break; }
            son = j;
            j += u;
            if k == SATIR { satir = j; }
        }
        if satir > 0 { satir } else if j == s.len() || son == i { j } else { son }
    }
}
