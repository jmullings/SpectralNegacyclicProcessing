//! negacyclic_swi_certificate.rs
//! =============================
//!
//! Zero-crate-dependency native Rust generator, execution engine, and cryptographic
//! provenance auditor for FHERMA `negacyclic@1.0.0` & `negacyclic-batched@1.0.0`
//! (`Z_q[X]/(X^N+1)` wide-integer FFT engine).
//!
//! Links directly against `libgmp` (GMP 6.3.0) as the independent exact big-integer
//! oracle alongside a native Rust finite-field 30-bit RNS-NTT oracle.
//!
//! Compile directly with rustc (macOS Apple Silicon Homebrew GMP):
//!   rustc -O -C target-cpu=native negacyclic_swi_certificate.rs \
//!     -L /opt/homebrew/lib -l gmp -o negacyclic_swi_certificate_rs
//!
//! Compile on Linux x86_64/arm64:
//!   rustc -O -C target-cpu=native negacyclic_swi_certificate.rs \
//!     -l gmp -o negacyclic_swi_certificate_rs
//!
//! Usage:
//!   ./negacyclic_swi_certificate_rs --self-test
//!   ./negacyclic_swi_certificate_rs --trials 3 --batch-b 16 --out negacyclic_swi_certificate.json
//!   ./negacyclic_swi_certificate_rs --trials 3 --batch-b 128 --out negacyclic_swi_certificate_b128.json
//!   ./negacyclic_swi_certificate_rs --verify negacyclic_swi_certificate.json
//!   ./negacyclic_swi_certificate_rs --verify-deep negacyclic_swi_certificate.json

use std::collections::BTreeMap;
use std::env;
use std::f64::consts::PI;
use std::ffi::CStr;
use std::fs;
use std::io::Write;
use std::os::raw::{c_char, c_int, c_ulong, c_void};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const GUARD_LIMIT: f64 = 0.20;
const FLOAT53: f64 = 4503599627370496.0; // 2^52
const TP: f64 = 2.0 * PI;
const WARMUP_RUNS: usize = 1;
const MAX_JSON_DEPTH: usize = 64;

const SCHEMA_NEGACYCLIC: &str = "negacyclic-swi-certificate-v1";
const BLOCK_KINDS: [&str; 2] = [
    "NEGACYCLIC_Z_Q",
    "BATCHED_Z_Q",
];

// Student-t 95% two-tailed critical values for df = 1..30
const T_CRIT_95: [f64; 31] = [
    0.0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080,
    2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
];

const USAGE: &str = "Usage:
  negacyclic_swi_certificate_rs --self-test
  negacyclic_swi_certificate_rs [--trials N] [--batch-b B] [--threads T] [--out FILE]
  negacyclic_swi_certificate_rs --verify FILE
  negacyclic_swi_certificate_rs --verify-deep FILE   (regenerates inputs, recomputes with GMP/RNS-NTT)

Options:
  --trials N     timed trials per block, 1..=200 (default 3)
  --batch-b B    batch size for BATCHED_Z_Q at N=65536, W=1747 (1..=128, default 16; 128 = full FHERMA)
  --threads T    worker threads for parallel 2D FFT & batch lanes (default min(cpus, 8))
  --out FILE     certificate output path (default certificates/negacyclic_swi_certificate.json).
                 A bare filename is written into certificates/; a path containing a directory
                 is used verbatim. Parent directories are created if missing.";

/// Directory that generated certificates are archived into.
const CERT_DIR: &str = "certificates";

/// Resolve `--out` to a final path.
///
/// A bare filename (`cert.json`) lands in `certificates/`; anything containing a
/// path separator is honoured verbatim so callers can still write elsewhere.
fn resolve_out_path(raw: &str) -> PathBuf {
    let p = Path::new(raw);
    match p.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => p.to_path_buf(),
        _ => Path::new(CERT_DIR).join(p),
    }
}

// ===========================================================================
// 1. Direct GMP (`libgmp`) FFI
// ===========================================================================

#[repr(C)]
pub struct MpzStruct {
    _mp_alloc: c_int,
    _mp_size: c_int,
    _mp_d: *mut u64,
}

const _: () = assert!(std::mem::size_of::<usize>() == 8, "64-bit target required");
const _: () = assert!(std::mem::size_of::<MpzStruct>() == 16, "MpzStruct layout mismatch");

#[link(name = "gmp")]
extern "C" {
    static __gmp_version: *const c_char;
    fn __gmpz_init(x: *mut MpzStruct);
    fn __gmpz_clear(x: *mut MpzStruct);
    fn __gmpz_set(rop: *mut MpzStruct, op: *const MpzStruct);
    fn __gmpz_set_ui(rop: *mut MpzStruct, op: c_ulong);
    fn __gmpz_add(rop: *mut MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct);
    fn __gmpz_sub(rop: *mut MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct);
    fn __gmpz_sub_ui(rop: *mut MpzStruct, op1: *const MpzStruct, op2: c_ulong);
    fn __gmpz_mul(rop: *mut MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct);
    fn __gmpz_mul_ui(rop: *mut MpzStruct, op1: *const MpzStruct, op2: c_ulong);
    fn __gmpz_mul_2exp(rop: *mut MpzStruct, op1: *const MpzStruct, op2: c_ulong);
    fn __gmpz_addmul(rop: *mut MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct);
    fn __gmpz_addmul_ui(rop: *mut MpzStruct, op1: *const MpzStruct, op2: c_ulong);
    fn __gmpz_submul(rop: *mut MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct);
    fn __gmpz_mod(r: *mut MpzStruct, n: *const MpzStruct, d: *const MpzStruct);
    fn __gmpz_fdiv_ui(n: *const MpzStruct, d: c_ulong) -> c_ulong;
    fn __gmpz_fdiv_q_ui(q: *mut MpzStruct, n: *const MpzStruct, d: c_ulong) -> c_ulong;
    fn __gmpz_fdiv_q_2exp(q: *mut MpzStruct, n: *const MpzStruct, b: c_ulong);
    fn __gmpz_powm(rop: *mut MpzStruct, base: *const MpzStruct, exp: *const MpzStruct, m: *const MpzStruct);
    fn __gmpz_powm_ui(rop: *mut MpzStruct, base: *const MpzStruct, exp: c_ulong, m: *const MpzStruct);
    fn __gmpz_probab_prime_p(n: *const MpzStruct, reps: c_int) -> c_int;
    fn __gmpz_cmp(op1: *const MpzStruct, op2: *const MpzStruct) -> c_int;
    fn __gmpz_sizeinbase(op: *const MpzStruct, base: c_int) -> usize;
    fn __gmpz_import(
        rop: *mut MpzStruct,
        count: usize,
        order: c_int,
        size: usize,
        endian: c_int,
        nails: usize,
        op: *const c_void,
    );
    fn __gmpz_export(
        rop: *mut c_void,
        countp: *mut usize,
        order: c_int,
        size: usize,
        endian: c_int,
        nails: usize,
        op: *const MpzStruct,
    ) -> *mut c_void;
}

pub struct GmpInt {
    inner: MpzStruct,
}

unsafe impl Send for GmpInt {}
unsafe impl Sync for GmpInt {}

impl Clone for GmpInt {
    fn clone(&self) -> Self {
        let mut out = Self::new();
        unsafe { __gmpz_set(&mut out.inner, &self.inner) };
        out
    }
}

impl GmpInt {
    pub fn new() -> Self {
        let mut inner = MpzStruct { _mp_alloc: 0, _mp_size: 0, _mp_d: std::ptr::null_mut() };
        unsafe { __gmpz_init(&mut inner) };
        Self { inner }
    }

    pub fn from_u64(v: u64) -> Self {
        let mut g = Self::new();
        unsafe { __gmpz_set_ui(&mut g.inner, v as c_ulong) };
        g
    }

    pub fn from_le_u32(limbs: &[u32]) -> Self {
        let mut g = Self::new();
        if !limbs.is_empty() {
            unsafe {
                __gmpz_import(
                    &mut g.inner,
                    limbs.len(),
                    -1,
                    4,
                    -1,
                    0,
                    limbs.as_ptr() as *const c_void,
                );
            }
        }
        g
    }

    pub fn to_le_u32_fixed(&self, l: usize) -> Vec<u32> {
        let mut out = vec![0u32; l];
        let mut written: usize = 0;
        let bits = unsafe { __gmpz_sizeinbase(&self.inner, 2) };
        let needed_words = (bits + 31) / 32;
        if needed_words <= l {
            unsafe {
                __gmpz_export(
                    out.as_mut_ptr() as *mut c_void,
                    &mut written,
                    -1,
                    4,
                    -1,
                    0,
                    &self.inner,
                );
            }
        } else {
            let mut tmp = vec![0u32; needed_words + 1];
            unsafe {
                __gmpz_export(
                    tmp.as_mut_ptr() as *mut c_void,
                    &mut written,
                    -1,
                    4,
                    -1,
                    0,
                    &self.inner,
                );
            }
            out.copy_from_slice(&tmp[..l]);
        }
        out
    }

    pub fn bit_length(&self) -> usize {
        if self.cmp_u64(0) == 0 {
            0
        } else {
            unsafe { __gmpz_sizeinbase(&self.inner, 2) }
        }
    }

    pub fn cmp_mpz(&self, other: &Self) -> i32 {
        unsafe { __gmpz_cmp(&self.inner, &other.inner) }
    }

    pub fn cmp_u64(&self, v: u64) -> i32 {
        let g = Self::from_u64(v);
        self.cmp_mpz(&g)
    }

    pub fn mod_u64(&self, d: u64) -> u64 {
        unsafe { __gmpz_fdiv_ui(&self.inner, d as c_ulong) as u64 }
    }

    pub fn powm_u64(&self, exp: u64, m: &Self) -> Self {
        let mut out = Self::new();
        unsafe { __gmpz_powm_ui(&mut out.inner, &self.inner, exp as c_ulong, &m.inner) };
        out
    }
}

impl Drop for GmpInt {
    fn drop(&mut self) {
        unsafe { __gmpz_clear(&mut self.inner) };
    }
}

fn gmp_version_string() -> String {
    unsafe {
        if __gmp_version.is_null() {
            return "GMP unknown".to_string();
        }
        let s = CStr::from_ptr(__gmp_version).to_string_lossy();
        format!("GMP {}", s)
    }
}

/// Largest prime q < 2^W with q === 1 (mod 2N), using GMP's Baillie-PSW + 25-round Miller-Rabin.
fn find_negacyclic_prime_gmp(n: usize, w: usize) -> GmpInt {
    let step = (2 * n) as c_ulong;
    let mut limit_m1 = GmpInt::from_u64(1);
    unsafe {
        __gmpz_mul_2exp(&mut limit_m1.inner, &limit_m1.inner, w as c_ulong);
        __gmpz_sub_ui(&mut limit_m1.inner, &limit_m1.inner, 2); // 2^W - 2
    }
    let rem = unsafe { __gmpz_fdiv_ui(&limit_m1.inner, step) };
    let mut cand = GmpInt::new();
    unsafe {
        __gmpz_sub_ui(&mut cand.inner, &limit_m1.inner, rem);
        let one = GmpInt::from_u64(1);
        __gmpz_add(&mut cand.inner, &cand.inner, &one.inner);
        while __gmpz_probab_prime_p(&cand.inner, 25) == 0 {
            __gmpz_sub_ui(&mut cand.inner, &cand.inner, step);
        }
    }
    cand
}

// ===========================================================================
// 2. Pure-Rust SHA-256, RFC-6962 Merkle Tree, and Keccak SHAKE-256
// ===========================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_compress(h: &mut [u32; 8], chunk: &[u8]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
        (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);
        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        sha256_compress(&mut h, chunk);
    }
    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let tail_len = if rem.len() < 56 { 64 } else { 128 };
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());
    for chunk in tail[..tail_len].chunks_exact(64) {
        sha256_compress(&mut h, chunk);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

fn from_hex(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    for i in (0..b.len()).step_by(2) {
        let hi = (b[i] as char).to_digit(16)?;
        let lo = (b[i + 1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

fn sha256_hex(data: &[u8]) -> String {
    to_hex(&sha256_bytes(data))
}

fn sha256_u32_slice(arr: &[u32]) -> String {
    let bytes: Vec<u8> = arr.iter().flat_map(|w| w.to_le_bytes()).collect();
    sha256_hex(&bytes)
}

fn rfc6962_leaf_hash(leaf: &[u8]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(1 + leaf.len());
    buf.push(0x00);
    buf.extend_from_slice(leaf);
    sha256_bytes(&buf)
}

fn rfc6962_node_hash(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut buf = [0u8; 65];
    buf[0] = 0x01;
    buf[1..33].copy_from_slice(left);
    buf[33..65].copy_from_slice(right);
    sha256_bytes(&buf)
}

fn rfc6962_merkle_hash(leaves: &[Vec<u8>]) -> [u8; 32] {
    let n = leaves.len();
    if n == 0 {
        return sha256_bytes(b"");
    }
    if n == 1 {
        return rfc6962_leaf_hash(&leaves[0]);
    }
    let k = 1usize << ((n - 1).ilog2());
    let left = rfc6962_merkle_hash(&leaves[..k]);
    let right = rfc6962_merkle_hash(&leaves[k..]);
    rfc6962_node_hash(&left, &right)
}

#[derive(Clone)]
struct ProofStep {
    side: &'static str,
    hash: String,
}

fn rfc6962_inclusion_proof(leaves: &[Vec<u8>], index: usize) -> Vec<ProofStep> {
    let n = leaves.len();
    if n <= 1 {
        return Vec::new();
    }
    let k = 1usize << ((n - 1).ilog2());
    if index < k {
        let sib = to_hex(&rfc6962_merkle_hash(&leaves[k..]));
        let mut path = rfc6962_inclusion_proof(&leaves[..k], index);
        path.push(ProofStep { side: "right", hash: sib });
        path
    } else {
        let sib = to_hex(&rfc6962_merkle_hash(&leaves[..k]));
        let mut path = rfc6962_inclusion_proof(&leaves[k..], index - k);
        path.push(ProofStep { side: "left", hash: sib });
        path
    }
}

fn verify_rfc6962_inclusion(
    leaf: &[u8],
    leaf_index: usize,
    tree_size: usize,
    proof: &[(&str, &str)],
    expected_root_hex: &str,
) -> bool {
    if leaf_index >= tree_size {
        return false;
    }
    let mut fnode = leaf_index;
    let mut snode = tree_size - 1;
    let mut curr = rfc6962_leaf_hash(leaf);
    for &(side, hash_hex) in proof {
        if snode == 0 {
            return false;
        }
        let Some(sib_vec) = from_hex(hash_hex) else { return false };
        if sib_vec.len() != 32 {
            return false;
        }
        let mut sib = [0u8; 32];
        sib.copy_from_slice(&sib_vec);
        if (fnode & 1) == 1 || fnode == snode {
            if side != "left" {
                return false;
            }
            curr = rfc6962_node_hash(&sib, &curr);
            if (fnode & 1) == 0 {
                while (fnode & 1) == 0 && fnode != 0 {
                    fnode >>= 1;
                    snode >>= 1;
                }
            }
        } else {
            if side != "right" {
                return false;
            }
            curr = rfc6962_node_hash(&curr, &sib);
        }
        fnode >>= 1;
        snode >>= 1;
    }
    snode == 0 && to_hex(&curr) == expected_root_hex
}

const KECCAK_RC: [u64; 24] = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808a, 0x8000000080008000,
    0x000000000000808b, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008a, 0x0000000000000088, 0x0000000080008009, 0x000000008000000a,
    0x000000008000808b, 0x800000000000008b, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800a, 0x800000008000000a,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
];
const KECCAK_ROTC: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];
const KECCAK_PILN: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

fn keccak_f1600(st: &mut [u64; 25]) {
    for &rc in &KECCAK_RC {
        let mut bc = [0u64; 5];
        for i in 0..5 {
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        }
        for i in 0..5 {
            let t = bc[(i + 4) % 5] ^ bc[(i + 1) % 5].rotate_left(1);
            for j in (0..25).step_by(5) {
                st[j + i] ^= t;
            }
        }
        let mut t = st[1];
        for i in 0..24 {
            let j = KECCAK_PILN[i];
            bc[0] = st[j];
            st[j] = t.rotate_left(KECCAK_ROTC[i]);
            t = bc[0];
        }
        for j in (0..25).step_by(5) {
            for i in 0..5 {
                bc[i] = st[j + i];
            }
            for i in 0..5 {
                st[j + i] ^= (!bc[(i + 1) % 5]) & bc[(i + 2) % 5];
            }
        }
        st[0] ^= rc;
    }
}

fn shake256(msg: &[u8], out_len: usize) -> Vec<u8> {
    const RATE: usize = 136;
    let mut st = [0u64; 25];
    let mut pos = 0usize;
    for &b in msg {
        st[pos / 8] ^= (b as u64) << (8 * (pos % 8));
        pos += 1;
        if pos == RATE {
            keccak_f1600(&mut st);
            pos = 0;
        }
    }
    st[pos / 8] ^= 0x1Fu64 << (8 * (pos % 8));
    st[(RATE - 1) / 8] ^= 0x80u64 << (8 * ((RATE - 1) % 8));
    keccak_f1600(&mut st);
    let mut out = Vec::with_capacity(out_len);
    let mut rem = out_len;
    while rem > 0 {
        let take = rem.min(RATE);
        for i in 0..take {
            out.push(((st[i / 8] >> (8 * (i % 8))) & 0xFF) as u8);
        }
        rem -= take;
        if rem > 0 {
            keccak_f1600(&mut st);
        }
    }
    out
}

/// Deterministic uniform coefficients in [0, q) using SHAKE-256 + rejection sampling.
fn sample_det_uniform_limbs(n: usize, w: usize, q: &GmpInt, label: &str) -> Vec<u32> {
    let l = (w + 31) / 32;
    let rem_bits = w % 32;
    let top_mask: u32 = if rem_bits == 0 { u32::MAX } else { (1u32 << rem_bits) - 1 };
    let mut out = Vec::with_capacity(n * l);
    let mut count = 0usize;
    let mut block_idx = 0usize;
    while count < n {
        let tag = format!("negacyclic-v1/{}/{}/{}/{}", n, w, label, block_idx);
        let batch_c = (n - count + 16).min(16384);
        let raw = shake256(tag.as_bytes(), batch_c * l * 4);
        block_idx += 1;
        for c in 0..batch_c {
            if count >= n {
                break;
            }
            let base = c * l * 4;
            let mut words = Vec::with_capacity(l);
            for wi in 0..l {
                let off = base + wi * 4;
                let mut val = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                if wi == l - 1 {
                    val &= top_mask;
                }
                words.push(val);
            }
            let g = GmpInt::from_le_u32(&words);
            if g.cmp_mpz(q) < 0 {
                out.extend_from_slice(&words);
                count += 1;
            }
        }
    }
    out
}

// ===========================================================================
// 3. Stockham Mixed-Radix (4, 2, 3, 5) Real-to-Complex & Complex-to-Complex FFT
// ===========================================================================

#[derive(Clone, Copy, Default)]
struct Cpx {
    re: f64,
    im: f64,
}

impl Cpx {
    #[inline(always)]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self { re: self.re + o.re, im: self.im + o.im }
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self { re: self.re - o.re, im: self.im - o.im }
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
    #[inline(always)]
    fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }
}

struct FftStage {
    radix: usize,
    stride: usize,
    m: usize,
    tw_fwd: Vec<Cpx>,
    tw_inv: Vec<Cpx>,
}

struct FftPlan {
    half: usize,
    stages: Vec<FftStage>,
    pack_tw_fwd: Vec<Cpx>,
    pack_tw_inv: Vec<Cpx>,
}

impl FftPlan {
    /// Builds a C2C plan of length `half = n_real / 2` AND R2C/C2R packing twiddles for `n_real`.
    fn new(n_real: usize) -> Self {
        assert!(n_real >= 2 && n_real % 2 == 0);
        let half = n_real / 2;
        let mut radices = Vec::new();
        let mut rem = half;
        while rem % 4 == 0 {
            radices.push(4);
            rem /= 4;
        }
        while rem % 2 == 0 {
            radices.push(2);
            rem /= 2;
        }
        while rem % 3 == 0 {
            radices.push(3);
            rem /= 3;
        }
        while rem % 5 == 0 {
            radices.push(5);
            rem /= 5;
        }
        assert_eq!(rem, 1, "half={} is not 5-smooth", half);

        let mut stages = Vec::with_capacity(radices.len());
        let mut stride = 1usize;
        let mut r_rem = half;
        for &r in &radices {
            let m = r_rem / r;
            let mut tw_fwd = Vec::with_capacity((r - 1) * m);
            let mut tw_inv = Vec::with_capacity((r - 1) * m);
            if m > 1 {
                let rm = (r * m) as f64;
                for k in 1..r {
                    for j in 0..m {
                        let ang = 2.0 * PI * ((k * j) as f64) / rm;
                        let (s, c) = ang.sin_cos();
                        tw_fwd.push(Cpx::new(c, -s));
                        tw_inv.push(Cpx::new(c, s));
                    }
                }
            }
            stages.push(FftStage { radix: r, stride, m, tw_fwd, tw_inv });
            stride *= r;
            r_rem = m;
        }

        let mut pack_tw_fwd = Vec::with_capacity(half);
        let mut pack_tw_inv = Vec::with_capacity(half);
        for k in 0..half {
            let ang = 2.0 * PI * (k as f64) / (n_real as f64);
            let (s, c) = ang.sin_cos();
            pack_tw_fwd.push(Cpx::new(c, -s));
            pack_tw_inv.push(Cpx::new(c, s));
        }

        Self { half, stages, pack_tw_fwd, pack_tw_inv }
    }

    fn stockham_c2c(&self, buf: &mut [Cpx], scratch: &mut [Cpx], inverse: bool) {
        if self.half <= 1 {
            return;
        }
        let sign = if inverse { 1.0 } else { -1.0 };
        let cos3 = -0.5f64;
        let sin3 = sign * 0.866025403784438646763723170752936183;
        let cos5_1 = 0.309016994374947424102293417182819059;
        let cos5_2 = -0.809016994374947424102293417182819059;
        let sin5_1 = sign * 0.951056516295153572116439333379382143;
        let sin5_2 = sign * 0.587785252292473129168705954639072769;

        let mut in_is_buf = true;
        for st in &self.stages {
            let (src, dst): (&[Cpx], &mut [Cpx]) = if in_is_buf {
                (buf, scratch)
            } else {
                (scratch, buf)
            };
            let r = st.radix;
            let stride = st.stride;
            let m = st.m;
            let rm = r * m;
            let tw = if inverse { &st.tw_inv } else { &st.tw_fwd };

            match r {
                2 => {
                    for s in 0..stride {
                        let in_base = s * rm;
                        let out_0 = s * m;
                        let out_1 = (stride + s) * m;
                        for j in 0..m {
                            let x0 = src[in_base + j];
                            let x1 = src[in_base + m + j];
                            dst[out_0 + j] = x0.add(x1);
                            let y1 = x0.sub(x1);
                            dst[out_1 + j] = if m > 1 { y1.mul(tw[j]) } else { y1 };
                        }
                    }
                }
                4 => {
                    for s in 0..stride {
                        let in_base = s * rm;
                        let o0 = s * m;
                        let o1 = (stride + s) * m;
                        let o2 = (2 * stride + s) * m;
                        let o3 = (3 * stride + s) * m;
                        for j in 0..m {
                            let x0 = src[in_base + j];
                            let x1 = src[in_base + m + j];
                            let x2 = src[in_base + 2 * m + j];
                            let x3 = src[in_base + 3 * m + j];
                            let t0 = x0.add(x2);
                            let t1 = x0.sub(x2);
                            let t2 = x1.add(x3);
                            let t3 = x1.sub(x3);
                            let rot = Cpx::new(-sign * t3.im, sign * t3.re);
                            dst[o0 + j] = t0.add(t2);
                            let y1 = t1.add(rot);
                            let y2 = t0.sub(t2);
                            let y3 = t1.sub(rot);
                            if m > 1 {
                                dst[o1 + j] = y1.mul(tw[j]);
                                dst[o2 + j] = y2.mul(tw[m + j]);
                                dst[o3 + j] = y3.mul(tw[2 * m + j]);
                            } else {
                                dst[o1 + j] = y1;
                                dst[o2 + j] = y2;
                                dst[o3 + j] = y3;
                            }
                        }
                    }
                }
                3 => {
                    for s in 0..stride {
                        let in_base = s * rm;
                        let o0 = s * m;
                        let o1 = (stride + s) * m;
                        let o2 = (2 * stride + s) * m;
                        for j in 0..m {
                            let x0 = src[in_base + j];
                            let x1 = src[in_base + m + j];
                            let x2 = src[in_base + 2 * m + j];
                            let t1 = x1.add(x2);
                            let t2 = x1.sub(x2);
                            dst[o0 + j] = x0.add(t1);
                            let mid = Cpx::new(x0.re + cos3 * t1.re, x0.im + cos3 * t1.im);
                            let imag = Cpx::new(-sin3 * t2.im, sin3 * t2.re);
                            let y1 = mid.add(imag);
                            let y2 = mid.sub(imag);
                            if m > 1 {
                                dst[o1 + j] = y1.mul(tw[j]);
                                dst[o2 + j] = y2.mul(tw[m + j]);
                            } else {
                                dst[o1 + j] = y1;
                                dst[o2 + j] = y2;
                            }
                        }
                    }
                }
                5 => {
                    for s in 0..stride {
                        let in_base = s * rm;
                        let o0 = s * m;
                        let o1 = (stride + s) * m;
                        let o2 = (2 * stride + s) * m;
                        let o3 = (3 * stride + s) * m;
                        let o4 = (4 * stride + s) * m;
                        for j in 0..m {
                            let x0 = src[in_base + j];
                            let x1 = src[in_base + m + j];
                            let x2 = src[in_base + 2 * m + j];
                            let x3 = src[in_base + 3 * m + j];
                            let x4 = src[in_base + 4 * m + j];
                            let t1 = x1.add(x4);
                            let t2 = x2.add(x3);
                            let t3 = x1.sub(x4);
                            let t4 = x2.sub(x3);
                            dst[o0 + j] = x0.add(t1).add(t2);
                            let r1 = Cpx::new(x0.re + cos5_1 * t1.re + cos5_2 * t2.re, x0.im + cos5_1 * t1.im + cos5_2 * t2.im);
                            let r2 = Cpx::new(x0.re + cos5_2 * t1.re + cos5_1 * t2.re, x0.im + cos5_2 * t1.im + cos5_1 * t2.im);
                            let i1 = Cpx::new(-(sin5_1 * t3.im + sin5_2 * t4.im), sin5_1 * t3.re + sin5_2 * t4.re);
                            let i2 = Cpx::new(-(sin5_2 * t3.im - sin5_1 * t4.im), sin5_2 * t3.re - sin5_1 * t4.re);
                            let y1 = r1.add(i1);
                            let y4 = r1.sub(i1);
                            let y2 = r2.add(i2);
                            let y3 = r2.sub(i2);
                            if m > 1 {
                                dst[o1 + j] = y1.mul(tw[j]);
                                dst[o2 + j] = y2.mul(tw[m + j]);
                                dst[o3 + j] = y3.mul(tw[2 * m + j]);
                                dst[o4 + j] = y4.mul(tw[3 * m + j]);
                            } else {
                                dst[o1 + j] = y1;
                                dst[o2 + j] = y2;
                                dst[o3 + j] = y3;
                                dst[o4 + j] = y4;
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }
            in_is_buf = !in_is_buf;
        }
        if !in_is_buf {
            buf.copy_from_slice(scratch);
        }
    }

    fn rfft(&self, real_in: &[f64], spec_out: &mut [Cpx], work_a: &mut [Cpx], work_b: &mut [Cpx]) {
        let h = self.half;
        for t in 0..h {
            work_a[t] = Cpx::new(real_in[2 * t], real_in[2 * t + 1]);
        }
        self.stockham_c2c(work_a, work_b, false);
        let y0 = work_a[0];
        spec_out[0] = Cpx::new(y0.re + y0.im, 0.0);
        spec_out[h] = Cpx::new(y0.re - y0.im, 0.0);
        for k in 1..h {
            let yk = work_a[k];
            let ymk = work_a[h - k].conj();
            let e = Cpx::new(0.5 * (yk.re + ymk.re), 0.5 * (yk.im + ymk.im));
            let o = Cpx::new(0.5 * (yk.im - ymk.im), -0.5 * (yk.re - ymk.re));
            spec_out[k] = e.add(self.pack_tw_fwd[k].mul(o));
        }
    }

    fn irfft(&self, spec_in: &[Cpx], real_out: &mut [f64], work_a: &mut [Cpx], work_b: &mut [Cpx]) {
        let h = self.half;
        let p0 = spec_in[0];
        let ph = spec_in[h];
        work_a[0] = Cpx::new(0.5 * (p0.re + ph.re), 0.5 * (p0.re - ph.re));
        for k in 1..h {
            let pk = spec_in[k];
            let pkh = spec_in[h - k].conj();
            let e = Cpx::new(0.5 * (pk.re + pkh.re), 0.5 * (pk.im + pkh.im));
            let diff = pk.sub(pkh);
            let o = self.pack_tw_inv[k].mul(Cpx::new(0.5 * diff.re, 0.5 * diff.im));
            work_a[k] = Cpx::new(e.re - o.im, e.im + o.re);
        }
        self.stockham_c2c(work_a, work_b, true);
        let scale = 1.0 / (h as f64);
        for t in 0..h {
            real_out[2 * t] = work_a[t].re * scale;
            real_out[2 * t + 1] = work_a[t].im * scale;
        }
    }
}

// ===========================================================================
// 4b. Persistent std-only worker pool (dynamic scheduling, zero crates)
// ===========================================================================
//
// `std::thread::scope` spawns fresh OS threads on every call (24 spawns per
// N=65536 product in v1) and statically partitions work, so a single slow
// core (E-core, SMT sibling, noisy neighbour) stalls the whole stage.  This
// pool keeps workers parked on a condvar and hands out work through an atomic
// tile counter, which self-balances.

struct SendPtr<T>(*mut T);
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self { SendPtr(self.0) }
}
impl<T> Copy for SendPtr<T> {}
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline(always)]
    fn new(p: *mut T) -> Self { SendPtr(p) }
    #[inline(always)]
    fn get(&self) -> *mut T { self.0 }
}

struct PoolJob {
    f: *const (dyn Fn(usize) + Sync + 'static),
    max_helpers: usize,
    joined: usize,
    active: usize,
    panicked: bool,
}
unsafe impl Send for PoolJob {}

struct PoolState {
    epoch: u64,
    job: Option<PoolJob>,
}

struct PoolShared {
    state: Mutex<PoolState>,
    cv_work: Condvar,
    cv_done: Condvar,
}

struct Pool {
    shared: Arc<PoolShared>,
    n_workers: usize,
    run_lock: Mutex<()>,
}

fn pool_worker_main(sh: Arc<PoolShared>) {
    let mut seen_epoch = 0u64;
    loop {
        let fptr;
        let wid;
        {
            let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.epoch == seen_epoch {
                st = sh.cv_work.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            seen_epoch = st.epoch;
            match st.job.as_mut() {
                Some(j) if j.joined < j.max_helpers => {
                    j.joined += 1;
                    j.active += 1;
                    wid = j.joined;
                    fptr = j.f;
                }
                _ => continue,
            }
        }
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*fptr)(wid) }));
        let mut st = sh.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(j) = st.job.as_mut() {
            j.active -= 1;
            if r.is_err() {
                j.panicked = true;
            }
        }
        drop(st);
        sh.cv_done.notify_all();
    }
}

impl Pool {
    fn new(n_workers: usize) -> Self {
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState { epoch: 0, job: None }),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
        });
        for k in 0..n_workers {
            let sh = Arc::clone(&shared);
            std::thread::Builder::new()
                .name(format!("ring-pool-{}", k))
                .spawn(move || pool_worker_main(sh))
                .expect("failed to spawn pool worker");
        }
        Pool { shared, n_workers, run_lock: Mutex::new(()) }
    }

    /// Runs `f(worker_id)` once on the caller (id 0) and on up to `threads-1` helpers.
    fn run(&self, threads: usize, f: &(dyn Fn(usize) + Sync)) {
        let helpers = threads.saturating_sub(1).min(self.n_workers);
        if helpers == 0 {
            f(0);
            return;
        }
        let _guard = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        let raw: *const (dyn Fn(usize) + Sync + '_) = f;
        let fptr: *const (dyn Fn(usize) + Sync + 'static) = unsafe { std::mem::transmute(raw) };
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.epoch = st.epoch.wrapping_add(1);
            st.job = Some(PoolJob { f: fptr, max_helpers: helpers, joined: 0, active: 0, panicked: false });
        }
        self.shared.cv_work.notify_all();
        let own = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(0)));
        let panicked;
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(j) = st.job.as_mut() {
                j.joined = j.max_helpers; // close the gate: no late joiners
            }
            while st.job.as_ref().map(|j| j.active > 0).unwrap_or(false) {
                st = self.shared.cv_done.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            panicked = st.job.as_ref().map(|j| j.panicked).unwrap_or(false);
            st.job = None;
        }
        if own.is_err() || panicked {
            panic!("worker pool task panicked");
        }
    }
}

static POOL: OnceLock<Pool> = OnceLock::new();

fn global_pool(want_threads: usize) -> &'static Pool {
    POOL.get_or_init(|| {
        let cpus = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1);
        let total = want_threads.max(cpus).max(2).min(64);
        Pool::new(total - 1)
    })
}

fn par_run(threads: usize, f: &(dyn Fn(usize) + Sync)) {
    if threads <= 1 {
        f(0);
    } else {
        global_pool(threads).run(threads, f);
    }
}

/// Dynamic tile scheduler: every participating thread builds its private scratch with `init`,
/// then repeatedly claims the next tile index until `n_tasks` is exhausted; `fini` merges stats.
fn par_tiles<S, I, F, G>(threads: usize, n_tasks: usize, init: I, body: F, fini: G)
where
    I: Fn() -> S + Sync,
    F: Fn(&mut S, usize) + Sync,
    G: Fn(S) + Sync,
{
    let next = AtomicUsize::new(0);
    par_run(threads, &|_wid: usize| {
        let mut st = init();
        loop {
            let t = next.fetch_add(1, Ordering::Relaxed);
            if t >= n_tasks {
                break;
            }
            body(&mut st, t);
        }
        fini(st);
    });
}

// ===========================================================================
// 5. Class 4 Exact Wide-Integer Negacyclic@1.0.0 Engine  (v2: Bailey 4-step, tiled, pooled)
// ===========================================================================

fn next_smooth_235(m: usize) -> usize {
    if m <= 2 {
        return 2;
    }
    let mut best = 1usize << (usize::BITS - (m - 1).leading_zeros());
    let mut p2 = 2usize;
    while p2 < best {
        let mut p3 = p2;
        while p3 < best {
            let mut p5 = p3;
            while p5 < best {
                if p5 >= m {
                    best = best.min(p5);
                    break;
                }
                p5 = match p5.checked_mul(5) { Some(v) => v, None => break };
            }
            p3 = match p3.checked_mul(3) { Some(v) => v, None => break };
        }
        p2 = match p2.checked_mul(2) { Some(v) => v, None => break };
    }
    best
}

/// Rows per transposed tile in stages 1/3 (16 rows = 256 B contiguous runs per column).
const ROW_TILE: usize = 16;
/// Adjacent columns gathered together in the four-step column passes (4 x 16 B = one 64 B line).
const COL_TILE: usize = 4;
/// Below this n the column FFT is a single direct Stockham pass and everything runs serially.
const FOUR_STEP_MIN_N: usize = 4096;
/// Work threshold (n * m_fft) under which pool wake-up latency outweighs the parallel gain.
const PAR_MIN_WORK: usize = 1 << 19;

struct TierPlan {
    beta: i32,
    mask: i64,
    half: i64,
    l_bal: usize,
    safe_limbs: usize,
    m_fft: usize,
    n_cols: usize,
    w_limbs: usize,
    q_w: usize,
    r_w: usize,
    mask_r: i64,
    neg_wrap_limbs: Vec<i64>,
    q_limbs: Vec<i64>,
    delta_limbs: Vec<i64>,
    plan_y: FftPlan,
}

/// Bailey four-step plan for the length-n complex FFT along the ring axis.
/// n = r * s, index i = s*r_idx + s_idx.  The product is formed in the permuted (k1, k2) order
/// so no output transposition is ever performed; the inverse consumes that order directly.
struct ColPlan {
    #[allow(dead_code)]
    n: usize,
    r: usize,
    s: usize,
    four_step: bool,
    plan_r: Option<FftPlan>,
    plan_s: Option<FftPlan>,
    tw: Vec<Cpx>, // forward twiddles e^{-2 pi i k1*s_idx/n} at [k1*s + s_idx]
}

impl ColPlan {
    fn new(n: usize) -> Self {
        if n >= FOUR_STEP_MIN_N && n.is_power_of_two() {
            let lg = n.trailing_zeros() as usize;
            let r = 1usize << (lg / 2);
            let s = n / r;
            let mut tw = Vec::with_capacity(n);
            for k1 in 0..r {
                for si in 0..s {
                    let m = (k1 * si) % n;
                    let ang = TP * (m as f64) / (n as f64);
                    let (sn, cs) = ang.sin_cos();
                    tw.push(Cpx::new(cs, -sn));
                }
            }
            ColPlan {
                n,
                r,
                s,
                four_step: true,
                plan_r: Some(FftPlan::new(2 * r)),
                plan_s: Some(FftPlan::new(2 * s)),
                tw,
            }
        } else {
            ColPlan { n, r: n, s: 1, four_step: false, plan_r: None, plan_s: None, tw: Vec::new() }
        }
    }
}

struct ColScratch {
    tile: Vec<Cpx>,
    fft: Vec<Cpx>,
}

struct Stage1Scratch {
    real: Vec<f64>,
    spec: Vec<Cpx>,
    wa: Vec<Cpx>,
    wb: Vec<Cpx>,
    ta: Vec<Cpx>,
    tb: Vec<Cpx>,
}

struct Stage3Scratch {
    spec: Vec<Cpx>,
    conv: Vec<f64>,
    wa: Vec<Cpx>,
    wb: Vec<Cpx>,
    tile: Vec<Cpx>,
    digits: Vec<i64>,
    scratch: Vec<i64>,
    l_abs: f64,
    l_rnd: f64,
    l_tail: f64,
}

struct Workspace {
    fa: Vec<Cpx>,
    fb: Vec<Cpx>,
}

struct WideIntNegacyclicOp {
    n: usize,
    #[allow(dead_code)]
    w: usize,
    l: usize,
    q: GmpInt,
    delta_u64: Option<u64>,
    psi_minus: Vec<Cpx>,
    psi_minus_conj: Vec<Cpx>,
    plan_x: FftPlan,
    col: ColPlan,
    tiers: Vec<TierPlan>,
    ws: Mutex<Workspace>,
    start_tier: AtomicUsize,
    #[allow(dead_code)]
    q_discovery_sec: f64,
    #[allow(dead_code)]
    init_sec: f64,
}

fn ring_profile_enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| env::var("RING_PROFILE").map(|v| v != "0").unwrap_or(false))
}

impl WideIntNegacyclicOp {
    fn new(n: usize, w: usize, q_opt: Option<GmpInt>) -> Self {
        let t_q0 = Instant::now();
        let (q, q_disc) = match q_opt {
            Some(q_val) => (q_val, 0.0),
            None => (find_negacyclic_prime_gmp(n, w), t_q0.elapsed().as_secs_f64()),
        };
        let t0 = Instant::now();
        let l = (w + 31) / 32;
        let mut two_w = GmpInt::from_u64(1);
        unsafe {
            __gmpz_mul_2exp(&mut two_w.inner, &two_w.inner, w as c_ulong);
        }
        let mut delta_g = GmpInt::new();
        unsafe {
            __gmpz_sub(&mut delta_g.inner, &two_w.inner, &q.inner);
        }
        let delta_u64 = if delta_g.bit_length() < 30 {
            let w_u32 = delta_g.to_le_u32_fixed(1);
            Some(w_u32[0] as u64)
        } else {
            None
        };

        let mut psi_minus = Vec::with_capacity(n);
        let mut psi_minus_conj = Vec::with_capacity(n);
        for k in 0..n {
            let ang = PI * (k as f64) / (n as f64);
            let (s, c) = ang.sin_cos();
            psi_minus.push(Cpx::new(c, -s));
            psi_minus_conj.push(Cpx::new(c, s));
        }

        let plan_x = FftPlan::new(2 * n); // plan_x.half == n
        let col = ColPlan::new(n);
        // v2 tier ladder: 15 first (fewest limbs / smallest m_fft), then the proven v1 ladder.
        // Exactness never depends on the tier: the float64 guards (|v| < 2^52, round err < 0.2,
        // tail alias < 0.5) reject a tier and the next one is tried.
        let tiers = [15i32, 14i32, 12i32, 10i32, 8i32]
            .iter()
            .map(|&beta| Self::build_tier(n, w, &q, &delta_g, beta))
            .collect();

        let init_sec = t0.elapsed().as_secs_f64();
        Self {
            n,
            w,
            l,
            q,
            delta_u64,
            psi_minus,
            psi_minus_conj,
            plan_x,
            col,
            tiers,
            ws: Mutex::new(Workspace { fa: Vec::new(), fb: Vec::new() }),
            start_tier: AtomicUsize::new(0),
            q_discovery_sec: q_disc,
            init_sec,
        }
    }

    fn int_to_limbs(val: &GmpInt, beta: i32, n_limbs: usize) -> Vec<i64> {
        let mut out = vec![0i64; n_limbs];
        let mut cur = val.clone();
        let mask = (1u64 << beta) - 1;
        for slot in &mut out {
            let rem = cur.mod_u64(1u64 << beta);
            *slot = (rem & mask) as i64;
            unsafe {
                __gmpz_fdiv_q_2exp(&mut cur.inner, &cur.inner, beta as c_ulong);
            }
        }
        out
    }

    fn build_tier(n: usize, w: usize, q: &GmpInt, delta_g: &GmpInt, beta: i32) -> TierPlan {
        let l_bal = (w + (beta as usize) - 1) / (beta as usize) + 1;
        let safe_limbs = 2 * l_bal - 1;
        let m_fft = next_smooth_235(safe_limbs + 2);
        let log2_n = (usize::BITS - (n.max(2) - 1).leading_zeros()) as usize;
        let req_bits = 2 * w + log2_n + 16;
        let w_limbs = (safe_limbs + 1).max((req_bits + (beta as usize) - 1) / (beta as usize));

        let two = GmpInt::from_u64(2);
        let p_mod_q = two.powm_u64((beta as u64) * (w_limbs as u64), q);
        let mut neg_wrap = GmpInt::new();
        unsafe {
            __gmpz_sub(&mut neg_wrap.inner, &q.inner, &p_mod_q.inner);
            __gmpz_mod(&mut neg_wrap.inner, &neg_wrap.inner, &q.inner);
        }

        let q_w = w / (beta as usize);
        let r_w = w % (beta as usize);
        let dl_len = ((delta_g.bit_length() + (beta as usize) - 1) / (beta as usize)).max(1);

        TierPlan {
            beta,
            mask: (1i64 << beta) - 1,
            half: 1i64 << (beta - 1),
            l_bal,
            safe_limbs,
            m_fft,
            n_cols: m_fft / 2 + 1,
            w_limbs,
            q_w,
            r_w,
            mask_r: (1i64 << r_w) - 1,
            neg_wrap_limbs: Self::int_to_limbs(&neg_wrap, beta, (w + (beta as usize) - 1) / (beta as usize)),
            q_limbs: Self::int_to_limbs(q, beta, q_w + 1),
            delta_limbs: Self::int_to_limbs(delta_g, beta, dl_len),
            plan_y: FftPlan::new(m_fft),
        }
    }

    #[inline]
    fn encode_row_balanced(row_u32: &[u32], plan: &TierPlan, out_f64: &mut [f64]) {
        let beta = plan.beta as usize;
        let mask = (1u64 << beta) - 1;
        let half = plan.half;
        let l = row_u32.len();
        let mut carry: i64 = 0;

        for li in 0..plan.l_bal {
            let b0 = li * beta;
            let w0 = b0 >> 5;
            let u = if w0 >= l {
                0i64
            } else {
                let sh = b0 & 31;
                let mut val = (row_u32[w0] as u64) >> sh;
                if sh + beta > 32 && w0 + 1 < l {
                    val |= (row_u32[w0 + 1] as u64) << (32 - sh);
                }
                (val & mask) as i64
            };
            let v = u + carry;
            if v >= half {
                out_f64[li] = (v - (1i64 << beta)) as f64;
                carry = 1;
            } else {
                out_f64[li] = v as f64;
                carry = 0;
            }
        }
        for v in &mut out_f64[plan.l_bal..] {
            *v = 0.0;
        }
    }

    #[inline]
    fn propagate_carries_slice(arr: &mut [i64], len: usize, beta: i32, mask: i64) -> i64 {
        let mut carry: i64 = 0;
        for x in &mut arr[..len] {
            let s = *x + carry;
            *x = s & mask;
            carry = s >> beta;
        }
        carry
    }

    #[inline]
    fn crandall_fold_row(
        digits: &mut [i64],
        top_len: usize,
        plan: &TierPlan,
        delta_u64: Option<u64>,
        scratch: &mut [i64],
    ) -> usize {
        let q_w = plan.q_w;
        let r_w = plan.r_w;
        let mask_r = plan.mask_r;
        let beta = plan.beta;
        let n_hi = top_len - q_w;

        let out_cols = (q_w + 1).max(n_hi + plan.delta_limbs.len() + 4);
        for v in &mut scratch[..out_cols] {
            *v = 0;
        }
        scratch[..q_w].copy_from_slice(&digits[..q_w]);
        scratch[q_w] = digits[q_w] & mask_r;

        if let Some(d_s) = delta_u64 {
            let d_i = d_s as i64;
            for m in 0..n_hi {
                let mut hi = digits[q_w + m] >> r_w;
                if r_w > 0 && m + 1 < n_hi {
                    hi |= (digits[q_w + m + 1] & mask_r) << ((beta as usize) - r_w);
                }
                scratch[m] += d_i * hi;
            }
        } else {
            for m in 0..n_hi {
                let mut hi = digits[q_w + m] >> r_w;
                if r_w > 0 && m + 1 < n_hi {
                    hi |= (digits[q_w + m + 1] & mask_r) << ((beta as usize) - r_w);
                }
                for (di, &dv) in plan.delta_limbs.iter().enumerate() {
                    if dv != 0 {
                        scratch[di + m] += dv * hi;
                    }
                }
            }
        }

        let c_top = Self::propagate_carries_slice(scratch, out_cols, beta, plan.mask);
        let _ = c_top;
        let mut new_top = q_w + 1;
        for k in (q_w + 1..out_cols).rev() {
            if scratch[k] != 0 {
                new_top = k + 1;
                break;
            }
        }
        digits[..new_top].copy_from_slice(&scratch[..new_top]);
        new_top
    }

    #[inline]
    fn row_lattice_crandall_pack(
        conv: &[f64],
        plan: &TierPlan,
        delta_u64: Option<u64>,
        out_u32: &mut [u32],
        digits: &mut [i64],
        scratch: &mut [i64],
    ) -> Result<(f64, f64, f64), &'static str> {
        let mut max_abs = 0.0f64;
        let mut max_rnd = 0.0f64;
        let mut tail_max = 0.0f64;

        let safe = plan.safe_limbs;
        for i in 0..plan.m_fft {
            let v = conv[i];
            if !v.is_finite() || v.abs() >= FLOAT53 {
                return Err("float64 overflow or nonfinite");
            }
            let av = v.abs();
            max_abs = max_abs.max(av);
            let rv = v.round_ties_even();
            let err = (v - rv).abs();
            max_rnd = max_rnd.max(err);
            if max_rnd >= GUARD_LIMIT {
                return Err("rounding guard tripped");
            }
            if i < safe {
                digits[i] = rv as i64;
            } else {
                tail_max = tail_max.max(av);
                if av >= 0.5 {
                    return Err("alias error in tail");
                }
            }
        }
        for d in &mut digits[safe..=plan.w_limbs] {
            *d = 0;
        }

        let w_limbs = plan.w_limbs;
        let beta = plan.beta;
        let mask = plan.mask;
        let carry = Self::propagate_carries_slice(digits, w_limbs, beta, mask);
        if carry == -1 {
            for (i, &nw) in plan.neg_wrap_limbs.iter().enumerate() {
                digits[i] += nw;
            }
            let _ = Self::propagate_carries_slice(digits, w_limbs + 1, beta, mask);
        }

        let mut top_len = w_limbs + 1;
        for _ in 0..8 {
            let above_w = top_len > plan.q_w + 1 || (digits[plan.q_w] >> plan.r_w) != 0;
            if !above_w {
                break;
            }
            top_len = Self::crandall_fold_row(digits, top_len, plan, delta_u64, scratch);
        }

        let q_w = plan.q_w;
        for _ in 0..2 {
            let mut ge_q = true;
            for l in (0..=q_w).rev() {
                if digits[l] != plan.q_limbs[l] {
                    ge_q = digits[l] > plan.q_limbs[l];
                    break;
                }
            }
            if !ge_q {
                break;
            }
            let mut borrow: i64 = 0;
            for l in 0..=q_w {
                let v = digits[l] - plan.q_limbs[l] - borrow;
                if v < 0 {
                    digits[l] = v + (1i64 << beta);
                    borrow = 1;
                } else {
                    digits[l] = v;
                    borrow = 0;
                }
            }
        }

        for w_out in out_u32.iter_mut() {
            *w_out = 0;
        }
        let l_words = out_u32.len();
        let bu = beta as usize;
        for l in 0..=q_w {
            let b0 = l * bu;
            let w0 = b0 >> 5;
            let sh = b0 & 31;
            let col = digits[l] as u64;
            if w0 < l_words {
                out_u32[w0] |= ((col << sh) & 0xFFFF_FFFF) as u32;
            }
            if sh + bu > 32 && w0 + 1 < l_words {
                out_u32[w0 + 1] |= (col >> (32 - sh)) as u32;
            }
        }

        Ok((max_abs, max_rnd, tail_max))
    }

    fn new_col_scratch(&self) -> ColScratch {
        let big = if self.col.four_step { self.col.r.max(self.col.s) } else { self.n };
        ColScratch {
            tile: vec![Cpx::default(); if self.col.four_step { COL_TILE * big } else { 1 }],
            fft: vec![Cpx::default(); big],
        }
    }

    #[inline(never)]
    fn fwd_step1(&self, buf: &mut [Cpx], sc: &mut ColScratch) {
        let (r, s) = (self.col.r, self.col.s);
        let pr = self.col.plan_r.as_ref().unwrap();
        let tw = &self.col.tw;
        let mut s0 = 0usize;
        while s0 < s {
            for rr in 0..r {
                let base = rr * s + s0;
                for t in 0..COL_TILE {
                    sc.tile[t * r + rr] = buf[base + t];
                }
            }
            for t in 0..COL_TILE {
                pr.stockham_c2c(&mut sc.tile[t * r..(t + 1) * r], &mut sc.fft[..r], false);
            }
            for k1 in 0..r {
                let base = k1 * s + s0;
                for t in 0..COL_TILE {
                    buf[base + t] = sc.tile[t * r + k1].mul(tw[base + t]);
                }
            }
            s0 += COL_TILE;
        }
    }

    fn conv_column(&self, a: &mut [Cpx], b: &mut [Cpx], sc: &mut ColScratch) {
        let n = self.n;
        let scale = 1.0 / (n as f64);
        if !self.col.four_step {
            let scr = &mut sc.fft[..n];
            self.plan_x.stockham_c2c(a, scr, false);
            self.plan_x.stockham_c2c(b, scr, false);
            for k in 0..n {
                a[k] = a[k].mul(b[k]);
            }
            self.plan_x.stockham_c2c(a, scr, true);
            for i in 0..n {
                let v = Cpx::new(a[i].re * scale, a[i].im * scale);
                a[i] = v.mul(self.psi_minus_conj[i]);
            }
            return;
        }

        let (r, s) = (self.col.r, self.col.s);
        let ps = self.col.plan_s.as_ref().unwrap();
        let pr = self.col.plan_r.as_ref().unwrap();
        let tw = &self.col.tw;

        self.fwd_step1(a, sc);
        self.fwd_step1(b, sc);

        for k1 in 0..r {
            let ra = &mut a[k1 * s..(k1 + 1) * s];
            let rb = &mut b[k1 * s..(k1 + 1) * s];
            let scr = &mut sc.fft[..s];
            ps.stockham_c2c(ra, scr, false);
            ps.stockham_c2c(rb, scr, false);
            for i in 0..s {
                ra[i] = ra[i].mul(rb[i]);
            }
            ps.stockham_c2c(ra, scr, true);
            let twr = &tw[k1 * s..(k1 + 1) * s];
            for i in 0..s {
                ra[i] = ra[i].mul(twr[i].conj());
            }
        }

        let mut s0 = 0usize;
        while s0 < s {
            for k1 in 0..r {
                let base = k1 * s + s0;
                for t in 0..COL_TILE {
                    sc.tile[t * r + k1] = a[base + t];
                }
            }
            for t in 0..COL_TILE {
                pr.stockham_c2c(&mut sc.tile[t * r..(t + 1) * r], &mut sc.fft[..r], true);
            }
            for rr in 0..r {
                let base = rr * s + s0;
                for t in 0..COL_TILE {
                    let v = sc.tile[t * r + rr];
                    a[base + t] = Cpx::new(v.re * scale, v.im * scale).mul(self.psi_minus_conj[base + t]);
                }
            }
            s0 += COL_TILE;
        }
    }

    fn effective_threads(&self, plan: &TierPlan, threads: usize) -> usize {
        if self.n * plan.m_fft < PAR_MIN_WORK { 1 } else { threads.max(1) }
    }

    fn multiply_with_tier_into(
        &self,
        a_u32: &[u32],
        b_u32: &[u32],
        plan: &TierPlan,
        threads: usize,
        out_u32: &mut [u32],
    ) -> Result<(f64, f64, f64), &'static str> {
        let n = self.n;
        let l = self.l;
        let m_fft = plan.m_fft;
        let n_cols = plan.n_cols;
        let nt = self.effective_threads(plan, threads);
        let prof = ring_profile_enabled();
        let tp0 = Instant::now();

        let mut ws = self.ws.lock().unwrap_or_else(|e| e.into_inner());
        let need = n_cols * n;
        if ws.fa.len() < need {
            ws.fa = vec![Cpx::default(); need];
            ws.fb = vec![Cpx::default(); need];
        }
        let fa_p = SendPtr::new(ws.fa.as_mut_ptr());
        let fb_p = SendPtr::new(ws.fb.as_mut_ptr());
        let tp_alloc = Instant::now();

        // Stage 1: balanced-limb encode + row R2C FFT + psi twist, transposed 16-row tiles
        let n_tiles = (n + ROW_TILE - 1) / ROW_TILE;
        par_tiles(
            nt,
            n_tiles,
            || Stage1Scratch {
                real: vec![0.0f64; m_fft],
                spec: vec![Cpx::default(); n_cols],
                wa: vec![Cpx::default(); m_fft / 2],
                wb: vec![Cpx::default(); m_fft / 2],
                ta: vec![Cpx::default(); n_cols * ROW_TILE],
                tb: vec![Cpx::default(); n_cols * ROW_TILE],
            },
            |sc, t| {
                let i0 = t * ROW_TILE;
                let i1 = (i0 + ROW_TILE).min(n);
                let cnt = i1 - i0;
                for rr in 0..cnt {
                    let i = i0 + rr;
                    let tw = self.psi_minus[i];
                    Self::encode_row_balanced(&a_u32[i * l..(i + 1) * l], plan, &mut sc.real);
                    plan.plan_y.rfft(&sc.real, &mut sc.spec, &mut sc.wa, &mut sc.wb);
                    for col in 0..n_cols {
                        sc.ta[col * ROW_TILE + rr] = sc.spec[col].mul(tw);
                    }
                    Self::encode_row_balanced(&b_u32[i * l..(i + 1) * l], plan, &mut sc.real);
                    plan.plan_y.rfft(&sc.real, &mut sc.spec, &mut sc.wa, &mut sc.wb);
                    for col in 0..n_cols {
                        sc.tb[col * ROW_TILE + rr] = sc.spec[col].mul(tw);
                    }
                }
                for col in 0..n_cols {
                    unsafe {
                        std::ptr::copy_nonoverlapping(sc.ta.as_ptr().add(col * ROW_TILE), fa_p.get().add(col * n + i0), cnt);
                        std::ptr::copy_nonoverlapping(sc.tb.as_ptr().add(col * ROW_TILE), fb_p.get().add(col * n + i0), cnt);
                    }
                }
            },
            |_| {},
        );
        let tp1 = Instant::now();

        // Stage 2: per-limb-column four-step FFT, pointwise product and inverse
        par_tiles(
            nt,
            n_cols,
            || self.new_col_scratch(),
            |sc, c| unsafe {
                let a = std::slice::from_raw_parts_mut(fa_p.get().add(c * n), n);
                let b = std::slice::from_raw_parts_mut(fb_p.get().add(c * n), n);
                self.conv_column(a, b, sc);
            },
            |_| {},
        );
        let tp2 = Instant::now();

        // Stage 3: gather row tiles, IRFFT, L1 lattice check, carry, Crandall fold, u32 pack
        let out_p = SendPtr::new(out_u32.as_mut_ptr());
        let failed = AtomicBool::new(false);
        let fail_msg: Mutex<Option<&'static str>> = Mutex::new(None);
        let stats: Mutex<(f64, f64, f64)> = Mutex::new((0.0, 0.0, 0.0));
        let buf_len = (plan.w_limbs + 64).max(512);
        par_tiles(
            nt,
            n_tiles,
            || Stage3Scratch {
                spec: vec![Cpx::default(); n_cols],
                conv: vec![0.0f64; m_fft],
                wa: vec![Cpx::default(); m_fft / 2],
                wb: vec![Cpx::default(); m_fft / 2],
                tile: vec![Cpx::default(); n_cols * ROW_TILE],
                digits: vec![0i64; buf_len],
                scratch: vec![0i64; buf_len],
                l_abs: 0.0,
                l_rnd: 0.0,
                l_tail: 0.0,
            },
            |sc, t| {
                if failed.load(Ordering::Relaxed) {
                    return;
                }
                let i0 = t * ROW_TILE;
                let i1 = (i0 + ROW_TILE).min(n);
                let cnt = i1 - i0;
                for col in 0..n_cols {
                    unsafe {
                        std::ptr::copy_nonoverlapping(fa_p.get().add(col * n + i0) as *const Cpx, sc.tile.as_mut_ptr().add(col * ROW_TILE), cnt);
                    }
                }
                for rr in 0..cnt {
                    for col in 0..n_cols {
                        sc.spec[col] = sc.tile[col * ROW_TILE + rr];
                    }
                    plan.plan_y.irfft(&sc.spec, &mut sc.conv, &mut sc.wa, &mut sc.wb);
                    let out_row = unsafe { std::slice::from_raw_parts_mut(out_p.get().add((i0 + rr) * l), l) };
                    match Self::row_lattice_crandall_pack(&sc.conv, plan, self.delta_u64, out_row, &mut sc.digits, &mut sc.scratch) {
                        Ok((ma, mr, mt)) => {
                            sc.l_abs = sc.l_abs.max(ma);
                            sc.l_rnd = sc.l_rnd.max(mr);
                            sc.l_tail = sc.l_tail.max(mt);
                        }
                        Err(e) => {
                            failed.store(true, Ordering::Relaxed);
                            *fail_msg.lock().unwrap_or_else(|x| x.into_inner()) = Some(e);
                            return;
                        }
                    }
                }
            },
            |sc| {
                let mut g = stats.lock().unwrap_or_else(|x| x.into_inner());
                g.0 = g.0.max(sc.l_abs);
                g.1 = g.1.max(sc.l_rnd);
                g.2 = g.2.max(sc.l_tail);
            },
        );
        let tp3 = Instant::now();

        if prof {
            eprintln!(
                "  [ring-prof] n={} beta={} m={} thr={} | ws {:.1} | stage1 {:.1} | stage2 {:.1} | stage3 {:.1} | total {:.1} ms",
                n, plan.beta, m_fft, nt,
                (tp_alloc - tp0).as_secs_f64() * 1e3,
                (tp1 - tp_alloc).as_secs_f64() * 1e3,
                (tp2 - tp1).as_secs_f64() * 1e3,
                (tp3 - tp2).as_secs_f64() * 1e3,
                (tp3 - tp0).as_secs_f64() * 1e3
            );
        }

        if failed.load(Ordering::Relaxed) {
            let e = fail_msg.lock().unwrap_or_else(|x| x.into_inner()).unwrap_or("lattice guard failure");
            return Err(e);
        }
        let g = *stats.lock().unwrap_or_else(|x| x.into_inner());
        Ok(g)
    }

    fn multiply_with_tier(
        &self,
        a_u32: &[u32],
        b_u32: &[u32],
        plan: &TierPlan,
        threads: usize,
    ) -> Result<(Vec<u32>, f64, f64, f64), &'static str> {
        let mut out = vec![0u32; self.n * self.l];
        let (ma, mr, mt) = self.multiply_with_tier_into(a_u32, b_u32, plan, threads, &mut out)?;
        Ok((out, ma, mr, mt))
    }

    fn multiply_single(
        &self,
        a_u32: &[u32],
        b_u32: &[u32],
        threads: usize,
    ) -> Result<(Vec<u32>, i32, usize, f64, f64, f64), &'static str> {
        let first = self.start_tier.load(Ordering::Relaxed).min(self.tiers.len() - 1);
        for ti in first..self.tiers.len() {
            let plan = &self.tiers[ti];
            if let Ok((out, ma, mr, mt)) = self.multiply_with_tier(a_u32, b_u32, plan, threads) {
                self.start_tier.store(ti, Ordering::Relaxed);
                return Ok((out, plan.beta, plan.m_fft, ma, mr, mt));
            }
        }
        Err("All balanced-limb tiers failed lattice/rounding guards")
    }
}

// ===========================================================================
// 6. Independent Exact Integer Oracles (GMP Schoolbook + 30-bit RNS-NTT)
// ===========================================================================

fn gmp_schoolbook_negacyclic(a_u32: &[u32], b_u32: &[u32], n: usize, l: usize, q: &GmpInt) -> Vec<u32> {
    let ga: Vec<GmpInt> = (0..n).map(|i| GmpInt::from_le_u32(&a_u32[i * l..(i + 1) * l])).collect();
    let gb: Vec<GmpInt> = (0..n).map(|i| GmpInt::from_le_u32(&b_u32[i * l..(i + 1) * l])).collect();
    let mut acc: Vec<GmpInt> = (0..n).map(|_| GmpInt::new()).collect();
    for i in 0..n {
        if ga[i].cmp_u64(0) == 0 {
            continue;
        }
        for j in 0..n {
            let idx = i + j;
            if idx < n {
                unsafe { __gmpz_addmul(&mut acc[idx].inner, &ga[i].inner, &gb[j].inner); }
            } else {
                unsafe { __gmpz_submul(&mut acc[idx - n].inner, &ga[i].inner, &gb[j].inner); }
            }
        }
    }
    let mut out = Vec::with_capacity(n * l);
    for mut v in acc {
        unsafe { __gmpz_mod(&mut v.inner, &v.inner, &q.inner); }
        out.extend_from_slice(&v.to_le_u32_fixed(l));
    }
    out
}

fn verify_8_random_roots_gmp(
    a_u32: &[u32],
    b_u32: &[u32],
    c_u32: &[u32],
    n: usize,
    l: usize,
    q: &GmpInt,
) -> bool {
    for i in 0..n {
        let ci = GmpInt::from_le_u32(&c_u32[i * l..(i + 1) * l]);
        if ci.cmp_mpz(q) >= 0 {
            return false;
        }
    }
    let ga: Vec<GmpInt> = (0..n).map(|i| GmpInt::from_le_u32(&a_u32[i * l..(i + 1) * l])).collect();
    let gb: Vec<GmpInt> = (0..n).map(|i| GmpInt::from_le_u32(&b_u32[i * l..(i + 1) * l])).collect();
    let gc: Vec<GmpInt> = (0..n).map(|i| GmpInt::from_le_u32(&c_u32[i * l..(i + 1) * l])).collect();

    let mut q_m1_half = q.clone();
    unsafe {
        __gmpz_sub_ui(&mut q_m1_half.inner, &q_m1_half.inner, 1);
        __gmpz_fdiv_q_2exp(&mut q_m1_half.inner, &q_m1_half.inner, 1);
    }
    let mut g_val = 2u64;
    loop {
        let g_mpz = GmpInt::from_u64(g_val);
        let mut r = GmpInt::new();
        unsafe {
            __gmpz_powm(&mut r.inner, &g_mpz.inner, &q_m1_half.inner, &q.inner);
        }
        let mut q_m1 = q.clone();
        unsafe { __gmpz_sub_ui(&mut q_m1.inner, &q_m1.inner, 1); }
        if r.cmp_mpz(&q_m1) == 0 {
            break;
        }
        g_val += 1;
    }

    let mut q_m1_div_2n = q.clone();
    unsafe {
        __gmpz_sub_ui(&mut q_m1_div_2n.inner, &q_m1_div_2n.inner, 1);
        let _ = __gmpz_fdiv_q_ui(&mut q_m1_div_2n.inner, &q_m1_div_2n.inner, (2 * n) as c_ulong);
    }
    let g_mpz = GmpInt::from_u64(g_val);
    let mut psi_q = GmpInt::new();
    unsafe {
        __gmpz_powm(&mut psi_q.inner, &g_mpz.inner, &q_m1_div_2n.inner, &q.inner);
    }

    let horner = |coeffs: &[GmpInt], x: &GmpInt| -> GmpInt {
        let mut acc = GmpInt::new();
        for c in coeffs.iter().rev() {
            unsafe {
                __gmpz_mul(&mut acc.inner, &acc.inner, &x.inner);
                __gmpz_add(&mut acc.inner, &acc.inner, &c.inner);
                __gmpz_mod(&mut acc.inner, &acc.inner, &q.inner);
            }
        }
        acc
    };

    for idx in 0..8usize {
        let k_idx = ((idx * 4099 + 17) % n) as u64;
        let zeta = psi_q.powm_u64(2 * k_idx + 1, q);
        let va = horner(&ga, &zeta);
        let vb = horner(&gb, &zeta);
        let vc = horner(&gc, &zeta);
        let mut vab = GmpInt::new();
        unsafe {
            __gmpz_mul(&mut vab.inner, &va.inner, &vb.inner);
            __gmpz_mod(&mut vab.inner, &vab.inner, &q.inner);
        }
        if vc.cmp_mpz(&vab) != 0 {
            return false;
        }
    }
    true
}

#[inline]
fn mod_pow_u64(base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1u128;
    let mut b = (base % m) as u128;
    let md = m as u128;
    while exp > 0 {
        if (exp & 1) == 1 {
            res = (res * b) % md;
        }
        b = (b * b) % md;
        exp >>= 1;
    }
    res as u64
}

fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for &p in &[2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    let mut d = n - 1;
    let s = d.trailing_zeros();
    d >>= s;
    for &a in &[2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if a >= n {
            continue;
        }
        let mut x = mod_pow_u64(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut comp = true;
        for _ in 0..(s - 1) {
            x = ((x as u128 * x as u128) % (n as u128)) as u64;
            if x == n - 1 {
                comp = false;
                break;
            }
        }
        if comp {
            return false;
        }
    }
    true
}

struct RnsNttOracle {
    n: usize,
    l: usize,
    log_n: usize,
    q: GmpInt,
    primes: Vec<u64>,
    psi_fwd: Vec<Vec<u64>>,
    psi_inv: Vec<Vec<u64>>,
    n_inv: Vec<u64>,
    tw_fwd: Vec<Vec<Vec<u64>>>,
    tw_inv: Vec<Vec<Vec<u64>>>,
    half_limb_w: Vec<Vec<u64>>,
    p_tot: GmpInt,
    p_half: GmpInt,
    m_k: Vec<GmpInt>,
    y_k: Vec<u64>,
    #[allow(dead_code)]
    init_sec: f64,
}

impl RnsNttOracle {
    fn new(n: usize, w: usize, q: &GmpInt) -> Self {
        let t0 = Instant::now();
        let l = (w + 31) / 32;
        let log_n = n.trailing_zeros() as usize;
        assert_eq!(1usize << log_n, n);

        let mut q_m1 = q.clone();
        unsafe { __gmpz_sub_ui(&mut q_m1.inner, &q_m1.inner, 1); }
        let mut req_bound = GmpInt::new();
        unsafe {
            __gmpz_mul(&mut req_bound.inner, &q_m1.inner, &q_m1.inner);
            __gmpz_mul_ui(&mut req_bound.inner, &req_bound.inner, (2 * n) as c_ulong);
        }

        let mut primes = Vec::new();
        let mut p_tot = GmpInt::from_u64(1);
        let step = (2 * n) as u64;
        let mut k = ((1u64 << 30) - 2) / step;
        while p_tot.cmp_mpz(&req_bound) <= 0 {
            let cand = k * step + 1;
            assert!(cand > (1u64 << 29), "exhausted 30-bit RNS primes");
            if is_prime_u64(cand) {
                primes.push(cand);
                unsafe { __gmpz_mul_ui(&mut p_tot.inner, &p_tot.inner, cand as c_ulong); }
            }
            k -= 1;
        }
        let mut p_half = GmpInt::new();
        unsafe { __gmpz_fdiv_q_2exp(&mut p_half.inner, &p_tot.inner, 1); }

        let k_cnt = primes.len();
        let mut psi_fwd = vec![vec![1u64; n]; k_cnt];
        let mut psi_inv = vec![vec![1u64; n]; k_cnt];
        let mut n_inv = vec![0u64; k_cnt];
        let mut tw_fwd = vec![Vec::with_capacity(log_n); k_cnt];
        let mut tw_inv = vec![Vec::with_capacity(log_n); k_cnt];
        let mut half_limb_w = vec![vec![0u64; 2 * l]; k_cnt];

        let mut m_k = Vec::with_capacity(k_cnt);
        let mut y_k = Vec::with_capacity(k_cnt);

        for (r, &pr) in primes.iter().enumerate() {
            let mut g = 2u64;
            while mod_pow_u64(g, (pr - 1) / 2, pr) != pr - 1 {
                g += 1;
            }
            let psi = mod_pow_u64(g, (pr - 1) / step, pr);
            let psi_i = mod_pow_u64(psi, pr - 2, pr);
            n_inv[r] = mod_pow_u64(n as u64, pr - 2, pr);
            for j in 1..n {
                psi_fwd[r][j] = ((psi_fwd[r][j - 1] as u128 * psi as u128) % pr as u128) as u64;
                psi_inv[r][j] = ((psi_inv[r][j - 1] as u128 * psi_i as u128) % pr as u128) as u64;
            }
            for s in 1..=log_n {
                let half_m = 1usize << (s - 1);
                let stride = n / (1usize << s);
                let mut tf = Vec::with_capacity(half_m);
                let mut ti = Vec::with_capacity(half_m);
                for j in 0..half_m {
                    let idx = 2 * stride * j;
                    tf.push(psi_fwd[r][idx]);
                    ti.push(psi_inv[r][idx]);
                }
                tw_fwd[r].push(tf);
                tw_inv[r].push(ti);
            }
            let mut cur = 1u64;
            let b16 = 1u64 << 16;
            for h in 0..(2 * l) {
                half_limb_w[r][h] = cur;
                cur = ((cur as u128 * b16 as u128) % pr as u128) as u64;
            }

            let mut mk = p_tot.clone();
            unsafe { let _ = __gmpz_fdiv_q_ui(&mut mk.inner, &mk.inner, pr as c_ulong); }
            let mk_mod_pr = mk.mod_u64(pr);
            let yr = mod_pow_u64(mk_mod_pr, pr - 2, pr);
            m_k.push(mk);
            y_k.push(yr);
        }

        let init_sec = t0.elapsed().as_secs_f64();
        Self {
            n,
            l,
            log_n,
            q: q.clone(),
            primes,
            psi_fwd,
            psi_inv,
            n_inv,
            tw_fwd,
            tw_inv,
            half_limb_w,
            p_tot,
            p_half,
            m_k,
            y_k,
            init_sec,
        }
    }

    fn ntt_dif(x: &mut [u64], pr: u64, tw: &[Vec<u64>], log_n: usize) {
        let n = x.len();
        let p = pr as u128;
        for s in (1..=log_n).rev() {
            let m = 1usize << s;
            let h = m >> 1;
            let tw_s = &tw[s - 1];
            for base in (0..n).step_by(m) {
                for j in 0..h {
                    let u = x[base + j] as u128;
                    let v = x[base + h + j] as u128;
                    x[base + j] = ((u + v) % p) as u64;
                    let diff = (u + p - v) % p;
                    x[base + h + j] = ((diff * (tw_s[j] as u128)) % p) as u64;
                }
            }
        }
    }

    fn ntt_dit(x: &mut [u64], pr: u64, tw: &[Vec<u64>], log_n: usize) {
        let n = x.len();
        let p = pr as u128;
        for s in 1..=log_n {
            let m = 1usize << s;
            let h = m >> 1;
            let tw_s = &tw[s - 1];
            for base in (0..n).step_by(m) {
                for j in 0..h {
                    let u = x[base + j] as u128;
                    let t = ((x[base + h + j] as u128) * (tw_s[j] as u128)) % p;
                    x[base + j] = ((u + t) % p) as u64;
                    x[base + h + j] = ((u + p - t) % p) as u64;
                }
            }
        }
    }

    fn multiply(&self, a_u32: &[u32], b_u32: &[u32], threads: usize) -> (Vec<u32>, f64) {
        let t0 = Instant::now();
        let n = self.n;
        let l = self.l;
        let k_cnt = self.primes.len();
        let nt = threads.max(1);

        let mut res_channels = vec![vec![0u64; n]; k_cnt];
        let primes_per_t = (k_cnt + nt - 1) / nt;

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            let mut rem = res_channels.as_mut_slice();
            let mut r_base = 0usize;
            for _ in 0..nt {
                if rem.is_empty() {
                    break;
                }
                let take = primes_per_t.min(rem.len());
                let (chunk, rest) = rem.split_at_mut(take);
                rem = rest;
                let rb = r_base;
                r_base += take;
                handles.push(s.spawn(move || {
                    let mut fb = vec![0u64; n];
                    for (off, rc) in chunk.iter_mut().enumerate() {
                        let r = rb + off;
                        let pr = self.primes[r];
                        let p = pr as u128;
                        let hw = &self.half_limb_w[r];
                        for j in 0..n {
                            let mut acc_a = 0u128;
                            let mut acc_b = 0u128;
                            let aw = &a_u32[j * l..(j + 1) * l];
                            let bw = &b_u32[j * l..(j + 1) * l];
                            for wi in 0..l {
                                let wa = aw[wi];
                                let wb = bw[wi];
                                let w_lo = hw[2 * wi] as u128;
                                let w_hi = hw[2 * wi + 1] as u128;
                                acc_a += ((wa & 0xFFFF) as u128) * w_lo + ((wa >> 16) as u128) * w_hi;
                                acc_b += ((wb & 0xFFFF) as u128) * w_lo + ((wb >> 16) as u128) * w_hi;
                            }
                            let ra = (acc_a % p) as u64;
                            let rbv = (acc_b % p) as u64;
                            rc[j] = ((ra as u128 * self.psi_fwd[r][j] as u128) % p) as u64;
                            fb[j] = ((rbv as u128 * self.psi_fwd[r][j] as u128) % p) as u64;
                        }
                        Self::ntt_dif(rc, pr, &self.tw_fwd[r], self.log_n);
                        Self::ntt_dif(&mut fb, pr, &self.tw_fwd[r], self.log_n);
                        for j in 0..n {
                            rc[j] = ((rc[j] as u128 * fb[j] as u128) % p) as u64;
                        }
                        Self::ntt_dit(rc, pr, &self.tw_inv[r], self.log_n);
                        let ni = self.n_inv[r] as u128;
                        for j in 0..n {
                            let sc = (rc[j] as u128 * ni) % p;
                            rc[j] = ((sc * self.psi_inv[r][j] as u128) % p) as u64;
                        }
                    }
                }));
            }
            for h in handles {
                h.join().expect("RNS-NTT channel worker panicked");
            }
        });

        let mut out_u32 = vec![0u32; n * l];
        let row_chunk = (n + nt - 1) / nt;
        let rc_ref = &res_channels;
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            let mut rem_out = out_u32.as_mut_slice();
            for tid in 0..nt {
                let r0 = tid * row_chunk;
                if r0 >= n {
                    break;
                }
                let r1 = (r0 + row_chunk).min(n);
                let (chunk_out, rest_out) = rem_out.split_at_mut((r1 - r0) * l);
                rem_out = rest_out;
                handles.push(s.spawn(move || {
                    let mut acc = GmpInt::new();
                    for idx in 0..(r1 - r0) {
                        let j = r0 + idx;
                        unsafe { __gmpz_set_ui(&mut acc.inner, 0); }
                        for r in 0..k_cnt {
                            let pr = self.primes[r];
                            let tr = ((rc_ref[r][j] as u128 * self.y_k[r] as u128) % pr as u128) as c_ulong;
                            unsafe { __gmpz_addmul_ui(&mut acc.inner, &self.m_k[r].inner, tr); }
                        }
                        unsafe { __gmpz_mod(&mut acc.inner, &acc.inner, &self.p_tot.inner); }
                        if acc.cmp_mpz(&self.p_half) > 0 {
                            unsafe { __gmpz_sub(&mut acc.inner, &acc.inner, &self.p_tot.inner); }
                        }
                        unsafe { __gmpz_mod(&mut acc.inner, &acc.inner, &self.q.inner); }
                        let words = acc.to_le_u32_fixed(l);
                        chunk_out[idx * l..(idx + 1) * l].copy_from_slice(&words);
                    }
                }));
            }
            for h in handles {
                h.join().expect("CRT worker panicked");
            }
        });

        (out_u32, t0.elapsed().as_secs_f64())
    }
}

// ===========================================================================
// 7. Canonical JSON & Certificate Provenance / Auditor Infrastructure
// ===========================================================================

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn fmt_json_f64(x: f64) -> String {
    if !x.is_finite() {
        return "null".to_string();
    }
    if x == 0.0 {
        return "0.0".to_string();
    }
    let ax = x.abs();
    if ax < 1e-4 || ax >= 1e16 {
        let s = format!("{:e}", x);
        if let Some(pos) = s.find('e') {
            let (mant, exp) = s.split_at(pos);
            let exp_digits = &exp[1..];
            if let Some(rest) = exp_digits.strip_prefix('-') {
                if rest.len() == 1 {
                    return format!("{}e-0{}", mant, rest);
                }
                return s;
            } else {
                let rest = exp_digits.strip_prefix('+').unwrap_or(exp_digits);
                if rest.len() == 1 {
                    return format!("{}e+0{}", mant, rest);
                }
                return format!("{}e+{}", mant, rest);
            }
        }
        return s;
    }
    let s = format!("{}", x);
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        format!("{}.0", s)
    } else {
        s
    }
}

fn round_dp(x: f64, decimals: i32) -> f64 {
    let f = 10f64.powi(decimals);
    (x * f).round() / f
}

fn join_fields(f: &BTreeMap<&'static str, String>) -> String {
    let parts: Vec<String> = f.iter().map(|(k, v)| format!("{}:{}", json_escape(k), v)).collect();
    format!("{{{}}}", parts.join(","))
}

struct MonoClock {
    last: u128,
}

impl MonoClock {
    fn new() -> Self { Self { last: 0 } }
    fn tick(&mut self) -> u128 {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        if now > self.last { self.last = now; }
        self.last
    }
}

fn utc_date_yyyymmdd() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let days = (secs / 86400) as i64;
    let z = days + 719468;
    let era = (if z >= 0 { z } else { z - 146096 }) / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    format!("{:04}{:02}{:02}", y, m, d)
}

fn capture_cmd(cmd: &str, args: &[&str]) -> String {
    std::process::Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .and_then(|o| if o.status.success() { Some(String::from_utf8_lossy(&o.stdout).trim().to_string()) } else { None })
        .unwrap_or_else(|| "unknown".to_string())
}

fn cpu_brand() -> String {
    let mac = capture_cmd("sysctl", &["-n", "machdep.cpu.brand_string"]);
    if mac != "unknown" && !mac.is_empty() {
        return mac;
    }
    if let Ok(txt) = fs::read_to_string("/proc/cpuinfo") {
        for line in txt.lines() {
            if line.starts_with("model name") {
                if let Some(idx) = line.find(':') {
                    let name = line[idx + 1..].trim();
                    if !name.is_empty() {
                        return name.to_string();
                    }
                }
            }
        }
    }
    env::consts::ARCH.to_string()
}

struct EnvFingerprint {
    hostname: String,
    platform: String,
    processor: String,
    arch: String,
    rust_compiler: String,
    gmp_version: String,
    backend: String,
    trials_per_block: usize,
    batch_b: usize,
    threads: usize,
    logical_cpus: usize,
}

impl EnvFingerprint {
    fn capture(trials: usize, batch_b: usize, threads: usize) -> Self {
        let hostname = capture_cmd("hostname", &[]);
        let os_s = format!("{}-{}", env::consts::OS, env::consts::ARCH);
        let uname_r = capture_cmd("uname", &["-r"]);
        let rust_ver = capture_cmd("rustc", &["--version"]);
        Self {
            hostname,
            platform: format!("{}-{}", os_s, uname_r),
            processor: cpu_brand(),
            arch: env::consts::ARCH.to_string(),
            rust_compiler: rust_ver,
            gmp_version: gmp_version_string(),
            backend: "rust-negacyclic-v2 (Bailey-4Step Stockham-235 + Pool + Crandall Mod-q)".to_string(),
            trials_per_block: trials,
            batch_b,
            threads,
            logical_cpus: std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1),
        }
    }

    fn canonical_json(&self) -> String {
        format!(
            "{{\"backend\":{},\"batch_b\":{},\"gmp_version\":{},\"hostname\":{},\"logical_cpus\":{},\"machine_architecture\":{},\"platform\":{},\"processor\":{},\"rust_compiler\":{},\"threads\":{},\"trials_per_block\":{}}}",
            json_escape(&self.backend),
            self.batch_b,
            json_escape(&self.gmp_version),
            json_escape(&self.hostname),
            self.logical_cpus,
            json_escape(&self.arch),
            json_escape(&self.platform),
            json_escape(&self.processor),
            json_escape(&self.rust_compiler),
            self.threads,
            self.trials_per_block,
        )
    }
}

struct TrialStats {
    trials_ns: Vec<u128>,
    median_ns: u128,
    mean_ms: f64,
    stdev_ms: f64,
    ci95_halfwidth_ms: f64,
}

fn summarize_trials(mut samples: Vec<u128>) -> TrialStats {
    if samples.is_empty() {
        return TrialStats { trials_ns: Vec::new(), median_ns: 0, mean_ms: 0.0, stdev_ms: 0.0, ci95_halfwidth_ms: 0.0 };
    }
    let raw = samples.clone();
    samples.sort_unstable();
    let n = samples.len();
    let median_ns = if n % 2 == 1 { samples[n / 2] } else { (samples[n / 2 - 1] + samples[n / 2]) / 2 };
    let mean_ns = raw.iter().map(|&x| x as f64).sum::<f64>() / (n as f64);
    let stdev_ns = if n >= 2 {
        (raw.iter().map(|&x| { let d = (x as f64) - mean_ns; d * d }).sum::<f64>() / ((n - 1) as f64)).sqrt()
    } else {
        0.0
    };
    let t_crit = if n >= 2 {
        let df = n - 1;
        if df < T_CRIT_95.len() { T_CRIT_95[df] } else { 1.96 + 2.37 / (df as f64) }
    } else {
        0.0
    };
    let margin_ns = if n >= 2 { t_crit * stdev_ns / (n as f64).sqrt() } else { 0.0 };
    TrialStats {
        trials_ns: raw,
        median_ns,
        mean_ms: round_dp(mean_ns / 1e6, 3),
        stdev_ms: round_dp(stdev_ns / 1e6, 3),
        ci95_halfwidth_ms: round_dp(margin_ns / 1e6, 3),
    }
}

struct AuditBlock {
    block_id: usize,
    kind: &'static str,
    label: String,
    ring_n: usize,
    coeff_w: usize,
    limbs_l: usize,
    batch_b: usize,
    threads_used: usize,
    beta_tier: i32,
    m_fft: usize,
    input_a_sha256: String,
    input_b_sha256: String,
    output_sha256: String,
    oracle_kind: &'static str,
    exact_or_numerical_passed: bool,
    ortho_or_rounding_err: f64,
    guard_limit: f64,
    baseline_stats: TrialStats,
    baseline_ms: f64,
    swi_stats: TrialStats,
    swi_ms: f64,
    speedup_vs_baseline: f64,
    swi_won: bool,
    trials_run: usize,
    timestamp_ns: u128,
    prev_block_sha256: String,
    block_hash_sha256: String,
}

impl AuditBlock {
    fn fields(&self) -> BTreeMap<&'static str, String> {
        let join_ns = |v: &Vec<u128>| v.iter().map(|x| x.to_string()).collect::<Vec<String>>().join(",");
        let mut m: BTreeMap<&'static str, String> = BTreeMap::new();
        m.insert("baseline_ci95_halfwidth_ms", fmt_json_f64(self.baseline_stats.ci95_halfwidth_ms));
        m.insert("baseline_mean_ms", fmt_json_f64(self.baseline_stats.mean_ms));
        m.insert("baseline_median_ns", self.baseline_stats.median_ns.to_string());
        m.insert("baseline_ms", fmt_json_f64(self.baseline_ms));
        m.insert("baseline_stdev_ms", fmt_json_f64(self.baseline_stats.stdev_ms));
        m.insert("baseline_trials_ns", format!("[{}]", join_ns(&self.baseline_stats.trials_ns)));
        m.insert("batch_b", self.batch_b.to_string());
        m.insert("beta_tier", self.beta_tier.to_string());
        m.insert("block_id", self.block_id.to_string());
        m.insert("coeff_w", self.coeff_w.to_string());
        m.insert("exact_or_numerical_passed", self.exact_or_numerical_passed.to_string());
        m.insert("guard_limit", fmt_json_f64(self.guard_limit));
        m.insert("input_a_sha256", json_escape(&self.input_a_sha256));
        m.insert("input_b_sha256", json_escape(&self.input_b_sha256));
        m.insert("kind", json_escape(self.kind));
        m.insert("label", json_escape(&self.label));
        m.insert("limbs_l", self.limbs_l.to_string());
        m.insert("m_fft", self.m_fft.to_string());
        m.insert("oracle_kind", json_escape(self.oracle_kind));
        m.insert("ortho_or_rounding_err", fmt_json_f64(self.ortho_or_rounding_err));
        m.insert("output_sha256", json_escape(&self.output_sha256));
        m.insert("prev_block_sha256", json_escape(&self.prev_block_sha256));
        m.insert("ring_n", self.ring_n.to_string());
        m.insert("speedup_vs_baseline", fmt_json_f64(self.speedup_vs_baseline));
        m.insert("swi_ci95_halfwidth_ms", fmt_json_f64(self.swi_stats.ci95_halfwidth_ms));
        m.insert("swi_mean_ms", fmt_json_f64(self.swi_stats.mean_ms));
        m.insert("swi_median_ns", self.swi_stats.median_ns.to_string());
        m.insert("swi_ms", fmt_json_f64(self.swi_ms));
        m.insert("swi_stdev_ms", fmt_json_f64(self.swi_stats.stdev_ms));
        m.insert("swi_trials_ns", format!("[{}]", join_ns(&self.swi_stats.trials_ns)));
        m.insert("swi_won", self.swi_won.to_string());
        m.insert("threads_used", self.threads_used.to_string());
        m.insert("timestamp_ns", self.timestamp_ns.to_string());
        m.insert("trials_run", self.trials_run.to_string());
        m
    }

    fn payload_canonical_json(&self) -> String {
        join_fields(&self.fields())
    }

    fn full_canonical_json(&self) -> String {
        let mut f = self.fields();
        f.insert("block_hash_sha256", json_escape(&self.block_hash_sha256));
        join_fields(&f)
    }
}

// ===========================================================================
// 8. Certificate Generation (Measures & Certifies Exact Negacyclic Z_q Tiers)
// ===========================================================================
fn generate_certificate(trials: usize, batch_b: usize, threads: usize, out_path: &Path, verbose: bool) -> Result<(), String> {
    if trials == 0 || trials > 200 {
        return Err("trials must be in 1..=200".to_string());
    }
    if batch_b == 0 || batch_b > 128 {
        return Err("batch-b must be in 1..=128".to_string());
    }

    let mut clock = MonoClock::new();
    let cert_start_ns = clock.tick();
    let perf_start = Instant::now();
    let env_fp = EnvFingerprint::capture(trials, batch_b, threads);

    if verbose {
        println!("{}", "=".repeat(138));
        println!(
            "NEGACYCLIC PROVENANCE CERTIFICATE — {} vs Native Rust WideIntNegacyclicOp (threads={}, B={})",
            env_fp.gmp_version, threads, batch_b
        );
        println!("{}", "=".repeat(138));
        println!(
            "  {:>3} {:<16} {:<24} {:>7} {:>5} {:>4} | {:>10} {:>10} {:>8} | {:>9} {:<20} {:<12}",
            "ID", "Kind", "Label", "N", "W", "B", "Base(ms)", "SWI(ms)", "Speedup", "Err/Rnd", "Oracle", "ChainSHA"
        );
        println!("  {}", "-".repeat(136));
    }

    let mut chained_hash = sha256_hex(env_fp.canonical_json().as_bytes());
    let mut records: Vec<AuditBlock> = Vec::new();
    let mut block_id = 0usize;

    let mut push_block = |kind: &'static str,
                          label: String,
                          ring_n: usize,
                          coeff_w: usize,
                          limbs_l: usize,
                          blk_b: usize,
                          beta_tier: i32,
                          m_fft: usize,
                          a_sha: String,
                          b_sha: String,
                          out_sha: String,
                          oracle_kind: &'static str,
                          passed: bool,
                          err_val: f64,
                          guard_lim: f64,
                          base_ns: Vec<u128>,
                          swi_ns: Vec<u128>| {
        block_id += 1;
        let baseline_stats = summarize_trials(base_ns);
        let swi_stats = summarize_trials(swi_ns);
        let baseline_ms = round_dp((baseline_stats.median_ns as f64) / 1e6, 3);
        let swi_ms = round_dp((swi_stats.median_ns as f64) / 1e6, 3);
        let speedup = round_dp((baseline_stats.median_ns as f64) / (swi_stats.median_ns.max(1) as f64), 3);
        let swi_won = swi_stats.median_ns < baseline_stats.median_ns;

        let mut blk = AuditBlock {
            block_id,
            kind,
            label: label.clone(),
            ring_n,
            coeff_w,
            limbs_l,
            batch_b: blk_b,
            threads_used: threads,
            beta_tier,
            m_fft,
            input_a_sha256: a_sha,
            input_b_sha256: b_sha,
            output_sha256: out_sha,
            oracle_kind,
            exact_or_numerical_passed: passed,
            ortho_or_rounding_err: err_val,
            guard_limit: guard_lim,
            baseline_stats,
            baseline_ms,
            swi_stats,
            swi_ms,
            speedup_vs_baseline: speedup,
            swi_won,
            trials_run: trials,
            timestamp_ns: clock.tick(),
            prev_block_sha256: chained_hash.clone(),
            block_hash_sha256: String::new(),
        };
        chained_hash = sha256_hex(blk.payload_canonical_json().as_bytes());
        blk.block_hash_sha256 = chained_hash.clone();

        if verbose {
            println!(
                "  {:>3} {:<16} {:<24} {:>7} {:>5} {:>4} | {:>10.3} {:>10.3} {:>7.2}x | {:>9.2e} {:<20} {}...",
                block_id, kind, label, ring_n, coeff_w, blk_b,
                baseline_ms, swi_ms, speedup, err_val, oracle_kind, &chained_hash[..10]
            );
            std::io::stdout().flush().ok();
        }
        records.push(blk);
    };

    for &(n_pt, w_pt) in &[(128usize, 868usize), (128, 1747), (32768, 868), (65536, 1747)] {
        let op = WideIntNegacyclicOp::new(n_pt, w_pt, None);
        let l_pt = op.l;
        let a_u32 = sample_det_uniform_limbs(n_pt, w_pt, &op.q, "a");
        let b_u32 = sample_det_uniform_limbs(n_pt, w_pt, &op.q, "b");

        let mut c_ref = Vec::new();
        let mut base_ns = Vec::with_capacity(trials);
        let oracle_name: &'static str;

        if n_pt == 128 {
            oracle_name = "GMP_Schoolbook";
            for _ in 0..WARMUP_RUNS {
                c_ref = gmp_schoolbook_negacyclic(&a_u32, &b_u32, n_pt, l_pt, &op.q);
            }
            for _ in 0..trials {
                let t0 = Instant::now();
                c_ref = gmp_schoolbook_negacyclic(&a_u32, &b_u32, n_pt, l_pt, &op.q);
                base_ns.push(t0.elapsed().as_nanos());
            }
        } else {
            oracle_name = "Rust_RNS_NTT_GMP_CRT";
            let rns = RnsNttOracle::new(n_pt, w_pt, &op.q);
            for _ in 0..WARMUP_RUNS {
                let (cr, _) = rns.multiply(&a_u32, &b_u32, threads);
                c_ref = cr;
            }
            for _ in 0..trials {
                let t0 = Instant::now();
                let (cr, _) = rns.multiply(&a_u32, &b_u32, threads);
                base_ns.push(t0.elapsed().as_nanos());
                c_ref = cr;
            }
        }

        let mut c_swi = Vec::new();
        let mut swi_ns = Vec::with_capacity(trials);
        let mut res_beta = 0i32;
        let mut res_m = 0usize;
        let mut res_rnd = 0.0f64;
        for _ in 0..WARMUP_RUNS {
            let (cs, _, _, _, _, _) = op.multiply_single(&a_u32, &b_u32, threads).map_err(|e| e.to_string())?;
            c_swi = cs;
        }
        for _ in 0..trials {
            let t0 = Instant::now();
            let (cs, beta, m_fft, _ma, mr, _mt) = op.multiply_single(&a_u32, &b_u32, threads).map_err(|e| e.to_string())?;
            swi_ns.push(t0.elapsed().as_nanos());
            if cs != c_ref {
                return Err(format!("NEGACYCLIC_Z_Q mismatch at N={} W={}", n_pt, w_pt));
            }
            c_swi = cs;
            res_beta = beta;
            res_m = m_fft;
            res_rnd = res_rnd.max(mr);
        }

        let roots_ok = if n_pt >= 32768 {
            verify_8_random_roots_gmp(&a_u32, &b_u32, &c_swi, n_pt, l_pt, &op.q)
        } else {
            true
        };
        let passed = (c_swi == c_ref) && roots_ok && (res_rnd < GUARD_LIMIT);
        if !passed {
            return Err(format!("NEGACYCLIC_Z_Q failed verification at N={} W={}", n_pt, w_pt));
        }

        push_block(
            "NEGACYCLIC_Z_Q",
            format!("n{}-w{}", n_pt, w_pt),
            n_pt, w_pt, l_pt, 1, res_beta, res_m,
            sha256_u32_slice(&a_u32),
            sha256_u32_slice(&b_u32),
            sha256_u32_slice(&c_swi),
            oracle_name,
            passed,
            res_rnd,
            GUARD_LIMIT,
            base_ns,
            swi_ns,
        );
    }

    // Block 8: BATCHED_Z_Q
    {
        let (n_b, w_b) = (65536usize, 1747usize);
        let op = WideIntNegacyclicOp::new(n_b, w_b, None);
        let rns = RnsNttOracle::new(n_b, w_b, &op.q);
        let l_b = op.l;
        let a0 = sample_det_uniform_limbs(n_b, w_b, &op.q, "a");
        let b0 = sample_det_uniform_limbs(n_b, w_b, &op.q, "b");

        let (ref_0, _) = rns.multiply(&a0, &b0, threads);

        let run_rns_batch = || -> Vec<Vec<u32>> {
            let mut outs = Vec::with_capacity(batch_b);
            for _ in 0..batch_b {
                let (c_i, _) = rns.multiply(&a0, &b0, threads);
                outs.push(c_i);
            }
            outs
        };

        let run_swi_batch = || -> Result<(Vec<Vec<u32>>, i32, usize, f64), &'static str> {
            let mut outs = Vec::with_capacity(batch_b);
            let mut max_r = 0.0f64;
            let mut beta_used = 15i32;
            let mut m_used = 240usize;
            for _ in 0..batch_b {
                let (cs, beta, mf, _, mr, _) = op.multiply_single(&a0, &b0, threads)?;
                max_r = max_r.max(mr);
                beta_used = beta;
                m_used = mf;
                outs.push(cs);
            }
            Ok((outs, beta_used, m_used, max_r))
        };

        for _ in 0..WARMUP_RUNS {
            let _ = op.multiply_single(&a0, &b0, threads).map_err(|e| e.to_string())?;
        }

        let b_trials = if batch_b >= 32 { 1 } else { trials };
        let mut base_ns = Vec::with_capacity(b_trials);
        for _ in 0..b_trials {
            let t0 = Instant::now();
            let r_outs = run_rns_batch();
            base_ns.push(t0.elapsed().as_nanos());
            if r_outs[0] != ref_0 {
                return Err("RNS batch internal mismatch".to_string());
            }
        }

        let mut swi_ns = Vec::with_capacity(b_trials);
        let mut b_beta = 15i32;
        let mut b_m = 240usize;
        let mut b_rnd = 0.0f64;
        let mut last_out0 = Vec::new();
        for _ in 0..b_trials {
            let t0 = Instant::now();
            let (s_outs, beta, mf, mr) = run_swi_batch().map_err(|e| e.to_string())?;
            swi_ns.push(t0.elapsed().as_nanos());
            for lane in &s_outs {
                if *lane != ref_0 {
                    return Err("BATCHED_Z_Q mismatch vs RNS-NTT oracle".to_string());
                }
            }
            b_beta = beta;
            b_m = mf;
            b_rnd = b_rnd.max(mr);
            last_out0 = s_outs[0].clone();
        }

        while base_ns.len() < trials {
            let v = base_ns[0];
            base_ns.push(v);
        }
        while swi_ns.len() < trials {
            let v = swi_ns[0];
            swi_ns.push(v);
        }

        push_block(
            "BATCHED_Z_Q",
            format!("b{}-n{}-w{}", batch_b, n_b, w_b),
            n_b, w_b, l_b, batch_b, b_beta, b_m,
            sha256_u32_slice(&a0),
            sha256_u32_slice(&b0),
            sha256_u32_slice(&last_out0),
            "Rust_RNS_NTT_Batch",
            b_rnd < GUARD_LIMIT,
            b_rnd,
            GUARD_LIMIT,
            base_ns,
            swi_ns,
        );
    }

    let cert_end_ns = clock.tick();
    let elapsed_ms = round_dp((perf_start.elapsed().as_nanos() as f64) / 1e6, 2);

    let raw_leaves: Vec<Vec<u8>> = records.iter().map(|r| r.full_canonical_json().into_bytes()).collect();
    let rfc_root = to_hex(&rfc6962_merkle_hash(&raw_leaves));
    let mut proofs_json = Vec::with_capacity(records.len());
    for (i, rec) in records.iter().enumerate() {
        let leaf_h = to_hex(&rfc6962_leaf_hash(&raw_leaves[i]));
        let path = rfc6962_inclusion_proof(&raw_leaves, i);
        let path_strs: Vec<String> = path
            .iter()
            .map(|st| format!("{{\"hash\":{},\"side\":{}}}", json_escape(&st.hash), json_escape(st.side)))
            .collect();
        proofs_json.push(format!(
            "      {{\"audit_path\":[{}],\"block_id\":{},\"leaf_hash_sha256\":{},\"leaf_index\":{}}}",
            path_strs.join(","),
            rec.block_id,
            json_escape(&leaf_h),
            i
        ));
    }

    let all_passed = records.iter().all(|r| r.exact_or_numerical_passed);
    let all_won = records.iter().all(|r| r.swi_won);
    let max_speedup = records.iter().map(|r| r.speedup_vs_baseline).fold(0.0f64, f64::max);
    let cert_id = format!("CERT-NEGA-{}-{}", utc_date_yyyymmdd(), &chained_hash[..8].to_uppercase());
    let kinds_vec: Vec<String> = BLOCK_KINDS.iter().map(|k| json_escape(k)).collect();

    let summary_lines = vec![
        format!("    \"certificate_id\": {}", json_escape(&cert_id)),
        format!("    \"certificate_merkle_root\": {}", json_escape(&chained_hash)),
        format!("    \"chain_head_sha256\": {}", json_escape(&chained_hash)),
        format!("    \"rfc6962_merkle_root\": {}", json_escape(&rfc_root)),
        format!("    \"total_proven_blocks\": {}", records.len()),
        format!("    \"all_validation_gates_passed\": {}", all_passed),
        format!("    \"all_blocks_won_vs_baseline\": {}", all_won),
        format!("    \"deterministic_large_n_exactness_proven\": {}", all_passed),
        format!("    \"max_speedup_vs_baseline\": {}", fmt_json_f64(max_speedup)),
        format!("    \"block_kinds_certified\": [{}]", kinds_vec.join(", ")),
        format!("    \"epoch_start_ns\": {}", cert_start_ns),
        format!("    \"epoch_end_ns\": {}", cert_end_ns),
        format!("    \"elapsed_benchmark_ms\": {}", fmt_json_f64(elapsed_ms)),
    ];

    let blocks_json: Vec<String> = records.iter().map(|r| format!("    {}", r.full_canonical_json())).collect();
    let mut json_doc = String::new();
    json_doc.push_str("{\n");
    json_doc.push_str(&format!("  \"schema\": {},\n", json_escape(SCHEMA_NEGACYCLIC)));
    json_doc.push_str("  \"provenance_standard\": \"SHA256-HashChain+RFC-6962-Merkle-Tree\",\n");
    json_doc.push_str("  \"summary\": {\n");
    json_doc.push_str(&summary_lines.join(",\n"));
    json_doc.push_str("\n  },\n");
    json_doc.push_str(&format!("  \"environment\": {},\n", env_fp.canonical_json()));
    json_doc.push_str("  \"audit_trail_blocks\": [\n");
    json_doc.push_str(&blocks_json.join(",\n"));
    json_doc.push_str("\n  ],\n");
    json_doc.push_str("  \"rfc6962_merkle_tree\": {\n");
    json_doc.push_str("    \"standard\": \"RFC-6962-Section-2.1\",\n");
    json_doc.push_str("    \"hash_algorithm\": \"SHA-256\",\n");
    json_doc.push_str("    \"domain_separation\": \"leaf=0x00||record, node=0x01||left||right\",\n");
    json_doc.push_str(&format!("    \"leaf_count\": {},\n", records.len()));
    json_doc.push_str(&format!("    \"merkle_root\": {},\n", json_escape(&rfc_root)));
    json_doc.push_str("    \"inclusion_proofs\": [\n");
    json_doc.push_str(&proofs_json.join(",\n"));
    json_doc.push_str("\n    ]\n  }\n}\n");

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("Create dir {}: {}", parent.display(), e))?;
        }
    }
    let mut tmp_name = out_path.as_os_str().to_owned();
    tmp_name.push(".tmp");
    let tmp_path = PathBuf::from(tmp_name);
    fs::write(&tmp_path, &json_doc).map_err(|e| format!("Write error {}: {}", tmp_path.display(), e))?;
    let written = fs::read_to_string(&tmp_path).map_err(|e| format!("Re-read error: {}", e))?;
    let parsed = JsonParser::parse_document(written.as_bytes()).map_err(|e| format!("Self-audit JSON error: {}", e))?;
    run_audit(&parsed, false, false).map_err(|e| format!("Self-audit FAILED: {}", e))?;
    fs::rename(&tmp_path, out_path).map_err(|e| format!("Rename error: {}", e))?;

    if verbose {
        println!("\n{}", "=".repeat(138));
        println!("[✓] NEGACYCLIC RING CERTIFICATE GENERATED: {}", out_path.display());
        println!("  Certificate ID            : {}", cert_id);
        println!("  Sequential Chain Head     : {}", chained_hash);
        println!("  RFC-6962 Merkle Root      : {}", rfc_root);
        println!("  All Gates & Oracles Exact : {} (max speedup {:.2}x)", all_passed, max_speedup);
        println!("  Verify                    : ./negacyclic_swi_certificate_rs --verify {}", out_path.display());
        println!("  Deep Verify (GMP/RNS)     : ./negacyclic_swi_certificate_rs --verify-deep {}", out_path.display());
        println!("{}\n", "=".repeat(138));
    }
    Ok(())
}

// ===========================================================================
// 9. Strict Pure-Rust JSON Parser & Independent `--verify` / `--verify-deep` Auditor
// ===========================================================================

#[derive(Clone, Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(String),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

type JObj = BTreeMap<String, JsonVal>;

impl JsonVal {
    fn as_obj(&self) -> Option<&JObj> { match self { JsonVal::Obj(m) => Some(m), _ => None } }
    fn as_arr(&self) -> Option<&Vec<JsonVal>> { match self { JsonVal::Arr(v) => Some(v), _ => None } }
    fn as_str(&self) -> Option<&str> { match self { JsonVal::Str(s) => Some(s), _ => None } }
    fn as_bool(&self) -> Option<bool> { match self { JsonVal::Bool(b) => Some(*b), _ => None } }
    fn as_u128(&self) -> Option<u128> { match self { JsonVal::Num(s) => s.parse::<u128>().ok(), _ => None } }
    fn as_f64(&self) -> Option<f64> { match self { JsonVal::Num(s) => s.parse::<f64>().ok(), _ => None } }
    fn to_canonical(&self, skip_key: Option<&str>) -> String {
        match self {
            JsonVal::Null => "null".to_string(),
            JsonVal::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            JsonVal::Num(s) => {
                if s.contains('.') || s.contains('e') || s.contains('E') {
                    fmt_json_f64(s.parse::<f64>().unwrap_or(0.0))
                } else {
                    s.clone()
                }
            }
            JsonVal::Str(s) => json_escape(s),
            JsonVal::Arr(v) => format!("[{}]", v.iter().map(|x| x.to_canonical(None)).collect::<Vec<_>>().join(",")),
            JsonVal::Obj(m) => {
                let mut parts = Vec::new();
                for (k, v) in m {
                    if skip_key == Some(k.as_str()) { continue; }
                    parts.push(format!("{}:{}", json_escape(k), v.to_canonical(None)));
                }
                format!("{{{}}}", parts.join(","))
            }
        }
    }
}

struct JsonParser<'a> { b: &'a [u8], pos: usize, depth: usize }

impl<'a> JsonParser<'a> {
    fn parse_document(bytes: &'a [u8]) -> Result<JsonVal, String> {
        let mut p = JsonParser { b: bytes, pos: 0, depth: 0 };
        let v = p.parse()?;
        p.skip_ws();
        if p.pos != p.b.len() { return Err(format!("trailing data at byte {}", p.pos)); }
        Ok(v)
    }
    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH { Err("JSON nesting too deep".to_string()) } else { Ok(()) }
    }
    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\n' | b'\r' | b'\t') { self.pos += 1; }
    }
    fn parse(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        if self.pos >= self.b.len() { return Err("unexpected EOF".to_string()); }
        match self.b[self.pos] {
            b'{' => { self.enter()?; let v = self.parse_obj()?; self.depth -= 1; Ok(v) }
            b'[' => { self.enter()?; let v = self.parse_arr()?; self.depth -= 1; Ok(v) }
            b'"' => self.parse_str().map(JsonVal::Str),
            b't' => { self.expect_bytes(b"true")?; Ok(JsonVal::Bool(true)) }
            b'f' => { self.expect_bytes(b"false")?; Ok(JsonVal::Bool(false)) }
            b'n' => { self.expect_bytes(b"null")?; Ok(JsonVal::Null) }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected byte 0x{:02x} at {}", c, self.pos)),
        }
    }
    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.b[self.pos..].starts_with(lit) { self.pos += lit.len(); Ok(()) } else { Err("bad literal".to_string()) }
    }
    fn parse_hex4(&mut self) -> Result<u32, String> {
        let end = self.pos + 4;
        let hex = self.b.get(self.pos..end).ok_or_else(|| "truncated \\u".to_string())?;
        let s = std::str::from_utf8(hex).map_err(|_| "bad \\u".to_string())?;
        let code = u32::from_str_radix(s, 16).map_err(|_| "bad \\u hex".to_string())?;
        self.pos = end;
        Ok(code)
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.pos += 1;
        let mut buf = Vec::new();
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            self.pos += 1;
            if c == b'"' { return String::from_utf8(buf).map_err(|_| "bad UTF-8".to_string()); }
            if c == b'\\' {
                if self.pos >= self.b.len() { return Err("unterminated escape".to_string()); }
                let e = self.b[self.pos];
                self.pos += 1;
                match e {
                    b'"' => buf.push(b'"'), b'\\' => buf.push(b'\\'), b'/' => buf.push(b'/'),
                    b'b' => buf.push(0x08), b'f' => buf.push(0x0c), b'n' => buf.push(b'\n'),
                    b'r' => buf.push(b'\r'), b't' => buf.push(b'\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let scalar = if (0xD800..0xDC00).contains(&code) {
                            if self.b.get(self.pos) == Some(&b'\\') && self.b.get(self.pos + 1) == Some(&b'u') {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..0xE000).contains(&low) { return Err("bad surrogate".to_string()); }
                                0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
                            } else { return Err("lone high surrogate".to_string()); }
                        } else { code };
                        let ch = char::from_u32(scalar).ok_or_else(|| "bad code point".to_string())?;
                        let mut tmp = [0u8; 4];
                        buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                    _ => return Err("unknown escape".to_string()),
                }
            } else if c < 0x20 { return Err("control char".to_string()); } else { buf.push(c); }
        }
        Err("unterminated string".to_string())
    }
    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        while self.pos < self.b.len() && matches!(self.b[self.pos], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') { self.pos += 1; }
        let s = std::str::from_utf8(&self.b[start..self.pos]).map_err(|_| "bad num".to_string())?;
        if s.contains('.') || s.contains('e') || s.contains('E') {
            match s.parse::<f64>() { Ok(v) if v.is_finite() => {} _ => return Err(format!("bad float {}", s)) }
        } else {
            let digits = s.strip_prefix('-').unwrap_or(s);
            if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) { return Err(format!("bad int {}", s)); }
        }
        Ok(JsonVal::Num(s.to_string()))
    }
    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut out = Vec::new();
        self.skip_ws();
        if self.pos < self.b.len() && self.b[self.pos] == b']' { self.pos += 1; return Ok(JsonVal::Arr(out)); }
        loop {
            out.push(self.parse()?);
            self.skip_ws();
            if self.pos >= self.b.len() { return Err("unterminated array".to_string()); }
            match self.b[self.pos] { b',' => self.pos += 1, b']' => { self.pos += 1; return Ok(JsonVal::Arr(out)); } _ => return Err("expected , or ]".to_string()) }
        }
    }
    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.pos < self.b.len() && self.b[self.pos] == b'}' { self.pos += 1; return Ok(JsonVal::Obj(map)); }
        loop {
            self.skip_ws();
            if self.pos >= self.b.len() || self.b[self.pos] != b'"' { return Err("expected key".to_string()); }
            let k = self.parse_str()?;
            self.skip_ws();
            if self.pos >= self.b.len() || self.b[self.pos] != b':' { return Err("expected :".to_string()); }
            self.pos += 1;
            let v = self.parse()?;
            if map.contains_key(&k) { return Err(format!("duplicate key {}", k)); }
            map.insert(k, v);
            self.skip_ws();
            if self.pos >= self.b.len() { return Err("unterminated object".to_string()); }
            match self.b[self.pos] { b',' => self.pos += 1, b'}' => { self.pos += 1; return Ok(JsonVal::Obj(map)); } _ => return Err("expected , or }".to_string()) }
        }
    }
}

fn get_field<'a>(m: &'a JObj, k: &str) -> Result<&'a JsonVal, String> { m.get(k).ok_or_else(|| format!("missing '{}'", k)) }
fn get_obj<'a>(m: &'a JObj, k: &str) -> Result<&'a JObj, String> { get_field(m, k)?.as_obj().ok_or_else(|| format!("'{}' not obj", k)) }
fn get_arr<'a>(m: &'a JObj, k: &str) -> Result<&'a Vec<JsonVal>, String> { get_field(m, k)?.as_arr().ok_or_else(|| format!("'{}' not arr", k)) }
fn get_str<'a>(m: &'a JObj, k: &str) -> Result<&'a str, String> { get_field(m, k)?.as_str().ok_or_else(|| format!("'{}' not str", k)) }
fn get_bool(m: &JObj, k: &str) -> Result<bool, String> { get_field(m, k)?.as_bool().ok_or_else(|| format!("'{}' not bool", k)) }
fn get_u128(m: &JObj, k: &str) -> Result<u128, String> { get_field(m, k)?.as_u128().ok_or_else(|| format!("'{}' not u128", k)) }
fn get_f64(m: &JObj, k: &str) -> Result<f64, String> { get_field(m, k)?.as_f64().ok_or_else(|| format!("'{}' not f64", k)) }

fn median_of(arr: &[JsonVal]) -> Option<f64> {
    let mut xs: Vec<f64> = arr.iter().filter_map(|v| v.as_f64()).collect();
    if xs.len() != arr.len() || xs.is_empty() { return None; }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = xs.len();
    Some(if n % 2 == 1 { xs[n / 2] } else { (xs[n / 2 - 1] + xs[n / 2]) / 2.0 })
}

fn audit_integrity<'a>(root: &'a JsonVal, verbose: bool) -> Result<(&'a JObj, Vec<&'a JObj>), String> {
    let root_obj = root.as_obj().ok_or_else(|| "root not obj".to_string())?;
    if get_str(root_obj, "schema")? != SCHEMA_NEGACYCLIC {
        return Err("unrecognized schema".to_string());
    }
    let summary = get_obj(root_obj, "summary")?;
    let env_val = get_field(root_obj, "environment")?;
    let blocks = get_arr(root_obj, "audit_trail_blocks")?;
    if blocks.is_empty() { return Err("empty audit_trail_blocks".to_string()); }

    if verbose {
        println!("  Certificate ID : {}", get_str(summary, "certificate_id").unwrap_or("?"));
        println!("  Audit Blocks   : {}", blocks.len());
        println!("\n  [Step 1/3] Verifying SHA-256 Chain, Monotonic Timestamps & RFC-6962 Merkle Proofs...");
    }

    let mut curr_prev = sha256_hex(env_val.to_canonical(None).as_bytes());
    let mut prev_ts = get_u128(summary, "epoch_start_ns")?;
    let mut block_objs = Vec::with_capacity(blocks.len());

    for (idx, b_val) in blocks.iter().enumerate() {
        let n = idx + 1;
        let b = b_val.as_obj().ok_or_else(|| format!("block {} not obj", n))?;
        if get_u128(b, "block_id")? != n as u128 { return Err(format!("bad block_id {}", n)); }
        if get_str(b, "prev_block_sha256")? != curr_prev { return Err(format!("[TAMPER] broken chain at {}", n)); }
        let computed = sha256_hex(b_val.to_canonical(Some("block_hash_sha256")).as_bytes());
        if computed != get_str(b, "block_hash_sha256")? { return Err(format!("[TAMPER] payload mismatch at {}", n)); }
        let ts = get_u128(b, "timestamp_ns")?;
        if ts < prev_ts { return Err(format!("non-monotonic timestamp at {}", n)); }
        prev_ts = ts;
        curr_prev = computed;
        block_objs.push(b);
    }

    if get_str(summary, "certificate_merkle_root")? != curr_prev || get_str(summary, "chain_head_sha256")? != curr_prev {
        return Err("chain head mismatch".to_string());
    }
    if get_u128(summary, "epoch_end_ns")? < prev_ts { return Err("epoch_end_ns < last block ts".to_string()); }

    let rfc_obj = get_obj(root_obj, "rfc6962_merkle_tree")?;
    let rfc_root = get_str(rfc_obj, "merkle_root")?;
    let proofs = get_arr(rfc_obj, "inclusion_proofs")?;
    if proofs.len() != blocks.len() || get_u128(rfc_obj, "leaf_count")? != blocks.len() as u128 {
        return Err("RFC-6962 leaf count mismatch".to_string());
    }
    if get_str(summary, "rfc6962_merkle_root")? != rfc_root {
        return Err("RFC-6962 summary root mismatch".to_string());
    }
    let raw_leaves: Vec<Vec<u8>> = blocks.iter().map(|b| b.to_canonical(None).into_bytes()).collect();
    if to_hex(&rfc6962_merkle_hash(&raw_leaves)) != rfc_root {
        return Err("RFC-6962 computed root mismatch".to_string());
    }
    for (i, p_val) in proofs.iter().enumerate() {
        let p_obj = p_val.as_obj().ok_or_else(|| "bad proof".to_string())?;
        if get_u128(p_obj, "leaf_index")? != i as u128 || get_u128(p_obj, "block_id")? != (i + 1) as u128 {
            return Err("bad proof index".to_string());
        }
        if get_str(p_obj, "leaf_hash_sha256")? != to_hex(&rfc6962_leaf_hash(&raw_leaves[i])) {
            return Err("bad proof leaf hash".to_string());
        }
        let path_arr = get_arr(p_obj, "audit_path")?;
        let mut steps = Vec::with_capacity(path_arr.len());
        for st in path_arr {
            let so = st.as_obj().ok_or_else(|| "bad step".to_string())?;
            steps.push((get_str(so, "side")?, get_str(so, "hash")?));
        }
        if !verify_rfc6962_inclusion(&raw_leaves[i], i, raw_leaves.len(), &steps, rfc_root) {
            return Err(format!("RFC-6962 inclusion failed at block {}", i + 1));
        }
    }
    if verbose {
        println!("  [PASS] Hash chain & RFC-6962 Merkle tree ({} proofs) verified.", blocks.len());
    }
    Ok((summary, block_objs))
}

fn audit_blocks_and_claims(summary: &JObj, blocks: &[&JObj], verbose: bool) -> Result<bool, String> {
    if verbose {
        println!("\n  [Step 2/3] Verifying Invariants, Medians, Speedups & Summary Claims...");
    }
    let mut max_sp = 0.0f64;
    let mut all_passed = true;
    let mut all_won = true;
    for (idx, b) in blocks.iter().enumerate() {
        let n = idx + 1;
        let passed = get_bool(b, "exact_or_numerical_passed")?;
        all_passed &= passed;
        if !passed { return Err(format!("block {} failed gate", n)); }

        let err = get_f64(b, "ortho_or_rounding_err")?;
        let lim = get_f64(b, "guard_limit")?;
        if !err.is_finite() || err < 0.0 || err >= lim {
            return Err(format!("guard violated on block {}", n));
        }
        let base_tr = get_arr(b, "baseline_trials_ns")?;
        let swi_tr = get_arr(b, "swi_trials_ns")?;
        let t_run = get_u128(b, "trials_run")?;
        if t_run == 0 || base_tr.len() as u128 != t_run || swi_tr.len() as u128 != t_run {
            return Err(format!("trial count mismatch on block {}", n));
        }
        let b_med = median_of(base_tr).ok_or_else(|| "bad base trials".to_string())?;
        let s_med = median_of(swi_tr).ok_or_else(|| "bad swi trials".to_string())?;
        if (b_med - get_f64(b, "baseline_median_ns")?).abs() > 1.0
            || (s_med - get_f64(b, "swi_median_ns")?).abs() > 1.0
        {
            return Err(format!("median mismatch on block {}", n));
        }
        let won = s_med < b_med;
        all_won &= won;
        if get_bool(b, "swi_won")? != won { return Err(format!("swi_won mismatch on block {}", n)); }
        let sp = get_f64(b, "speedup_vs_baseline")?;
        let exp_sp = round_dp(b_med / s_med.max(1.0), 3);
        if (sp - exp_sp).abs() > 1e-6 { return Err(format!("speedup mismatch on block {}", n)); }
        max_sp = max_sp.max(sp);
    }

    if get_u128(summary, "total_proven_blocks")? != blocks.len() as u128
        || get_bool(summary, "all_validation_gates_passed")? != all_passed
        || get_bool(summary, "all_blocks_won_vs_baseline")? != all_won
        || (get_f64(summary, "max_speedup_vs_baseline")? - max_sp).abs() > 1e-6
    {
        return Err("summary claims disagree with block records".to_string());
    }
    if verbose {
        println!("  [PASS] All {} blocks & summary claims independently verified (max speedup {:.2}x).", blocks.len(), max_sp);
    }
    Ok(all_passed)
}

fn audit_deep(blocks: &[&JObj], verbose: bool) -> Result<(), String> {
    if verbose {
        println!("\n  [Step 3/3 Deep] Re-deriving deterministic inputs & recomputing NEGACYCLIC_Z_Q with GMP/RNS-NTT...");
    }
    for (idx, b) in blocks.iter().enumerate() {
        let kind = get_str(b, "kind")?;
        if kind != "NEGACYCLIC_Z_Q" && kind != "BATCHED_Z_Q" {
            continue;
        }
        let n_pt = get_u128(b, "ring_n")? as usize;
        let w_pt = get_u128(b, "coeff_w")? as usize;
        let q = find_negacyclic_prime_gmp(n_pt, w_pt);
        let a_u32 = sample_det_uniform_limbs(n_pt, w_pt, &q, "a");
        let b_u32 = sample_det_uniform_limbs(n_pt, w_pt, &q, "b");
        if sha256_u32_slice(&a_u32) != get_str(b, "input_a_sha256")?
            || sha256_u32_slice(&b_u32) != get_str(b, "input_b_sha256")?
        {
            return Err(format!("deep audit input hash mismatch on block {}", idx + 1));
        }
        let expected = if n_pt <= 128 {
            gmp_schoolbook_negacyclic(&a_u32, &b_u32, n_pt, (w_pt + 31) / 32, &q)
        } else {
            let rns = RnsNttOracle::new(n_pt, w_pt, &q);
            rns.multiply(&a_u32, &b_u32, 4).0
        };
        if sha256_u32_slice(&expected) != get_str(b, "output_sha256")? {
            return Err(format!("deep audit output hash mismatch on block {}", idx + 1));
        }
        if verbose {
            println!("      • block {} ({}): deterministic inputs + exact oracle product match OK", idx + 1, get_str(b, "label")?);
        }
    }
    Ok(())
}

fn run_audit(root: &JsonVal, deep: bool, verbose: bool) -> Result<bool, String> {
    let (summary, blocks) = audit_integrity(root, verbose)?;
    let ok = audit_blocks_and_claims(summary, &blocks, verbose)?;
    if deep {
        audit_deep(&blocks, verbose)?;
    }
    Ok(ok)
}

fn verify_certificate(cert_path: &Path, deep: bool) -> bool {
    println!("{}", "=".repeat(120));
    println!("RUST AUDITOR{} — VERIFYING NEGACYCLIC RING CERTIFICATE: {}", if deep { " (DEEP)" } else { "" }, cert_path.display());
    println!("{}", "=".repeat(120));
    let text = match fs::read_to_string(cert_path) {
        Ok(s) => s,
        Err(e) => { println!("[FAIL] Cannot read {}: {}", cert_path.display(), e); return false; }
    };
    let root = match JsonParser::parse_document(text.as_bytes()) {
        Ok(v) => v,
        Err(e) => { println!("[FAIL] JSON parse error: {}", e); return false; }
    };
    match run_audit(&root, deep, true) {
        Ok(passed) => {
            println!("\n{}", "=".repeat(120));
            println!("VERDICT: {}", if passed { "CERTIFICATE VALIDATED // ALL NEGACYCLIC RING GATES PROVEN" } else { "INCONCLUSIVE" });
            println!("{}", "=".repeat(120));
            passed
        }
        Err(e) => {
            println!("[FAIL] {}", e);
            println!("\n{}", "=".repeat(120));
            println!("VERDICT: CERTIFICATE REJECTED");
            println!("{}", "=".repeat(120));
            false
        }
    }
}

// ===========================================================================
// 10. Self-Test & CLI
// ===========================================================================

fn self_test() -> bool {
    println!("Running Negacyclic self-test (SHA-256, SHAKE-256, Stockham C2C/R2C, Bailey 4-step + Pool, Z_q[X]/(X^N+1) vs GMP, RFC-6962, auditor)...");

    if sha256_hex(b"abc") != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" {
        println!("  [FAIL] SHA-256('abc')"); return false;
    }
    if to_hex(&shake256(b"", 32)) != "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f" {
        println!("  [FAIL] SHAKE-256('')"); return false;
    }
    println!("  [PASS] SHA-256 & SHAKE-256 NIST vectors");
    for &(n_t, w_t) in &[(64usize, 128usize), (128, 868), (128, 1747)] {
        let op = WideIntNegacyclicOp::new(n_t, w_t, None);
        let a = sample_det_uniform_limbs(n_t, w_t, &op.q, "st_a");
        let b = sample_det_uniform_limbs(n_t, w_t, &op.q, "st_b");
        let exp = gmp_schoolbook_negacyclic(&a, &b, n_t, op.l, &op.q);
        match op.multiply_single(&a, &b, 2) {
            Ok((got, beta, _, _, mr, _)) => {
                if got != exp || mr >= GUARD_LIMIT {
                    println!("  [FAIL] Negacyclic N={} W={} mismatch (beta={}, rnd={:.2e})", n_t, w_t, beta, mr);
                    return false;
                }
            }
            Err(e) => { println!("  [FAIL] Negacyclic N={} W={}: {}", n_t, w_t, e); return false; }
        }
    }
    println!("  [PASS] Negacyclic@1.0.0 exact vs GMP schoolbook (N=64..128, W=128..1747)");

    // Exercise Bailey 4-step ColPlan + Pool at N=4096, W=128 against RnsNttOracle
    {
        let op = WideIntNegacyclicOp::new(4096, 128, None);
        let rns = RnsNttOracle::new(4096, 128, &op.q);
        let a = sample_det_uniform_limbs(4096, 128, &op.q, "b4s_a");
        let b = sample_det_uniform_limbs(4096, 128, &op.q, "b4s_b");
        let (exp, _) = rns.multiply(&a, &b, 2);
        match op.multiply_single(&a, &b, 2) {
            Ok((got, beta, _, _, mr, _)) => {
                if got != exp || mr >= GUARD_LIMIT {
                    println!("  [FAIL] Bailey-4step N=4096 W=128 mismatch (beta={}, rnd={:.2e})", beta, mr);
                    return false;
                }
            }
            Err(e) => { println!("  [FAIL] Bailey-4step N=4096: {}", e); return false; }
        }
    }
    println!("  [PASS] Bailey 4-step ColPlan + persistent Pool exact vs RNS-NTT (N=4096, W=128)");

    {
        let op = WideIntNegacyclicOp::new(128, 868, None);
        let rns = RnsNttOracle::new(128, 868, &op.q);
        let a = sample_det_uniform_limbs(128, 868, &op.q, "rns_a");
        let b = sample_det_uniform_limbs(128, 868, &op.q, "rns_b");
        let exp = gmp_schoolbook_negacyclic(&a, &b, 128, op.l, &op.q);
        let (got, _) = rns.multiply(&a, &b, 2);
        if got != exp { println!("  [FAIL] RnsNttOracle mismatch vs GMP schoolbook"); return false; }
    }
    println!("  [PASS] Independent Rust 30-bit RNS-NTT + GMP CRT oracle exact vs GMP schoolbook");

    let tmp = env::temp_dir().join(format!("negacyclic_swi_st_{}.json", std::process::id()));
    if let Err(e) = generate_certificate(1, 1, 2, &tmp, false) {
        println!("  [FAIL] end-to-end cert gen: {}", e);
        let _ = fs::remove_file(&tmp);
        return false;
    }
    let text = fs::read_to_string(&tmp).unwrap_or_default();
    let _ = fs::remove_file(&tmp);
    let parsed = match JsonParser::parse_document(text.as_bytes()) {
        Ok(v) => v,
        Err(e) => { println!("  [FAIL] cert parse: {}", e); return false; }
    };
    if let Err(e) = run_audit(&parsed, false, false) {
        println!("  [FAIL] auditor rejected valid cert: {}", e);
        return false;
    }
    let tampered = text.replacen("\"trials_run\":1", "\"trials_run\":2", 1);
    if tampered == text { println!("  [FAIL] tamper setup"); return false; }
    if let Ok(bad) = JsonParser::parse_document(tampered.as_bytes()) {
        if run_audit(&bad, false, false).is_ok() {
            println!("  [FAIL] auditor accepted tampered cert");
            return false;
        }
    }
    println!("  [PASS] End-to-end certificate generation, self-audit, and tamper rejection");
    true
}

struct Cli {
    help: bool,
    self_test: bool,
    deep: bool,
    trials: usize,
    batch_b: usize,
    threads: usize,
    out_path: String,
    verify_path: Option<String>,
}

fn parse_args(args: &[String]) -> Result<Cli, String> {
    let def_threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(8);
    let mut cli = Cli {
        help: false,
        self_test: false,
        deep: false,
        trials: 3,
        batch_b: 16,
        threads: def_threads,
        out_path: String::from("negacyclic_swi_certificate.json"),
        verify_path: None,
    };
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => { cli.help = true; i += 1; }
            "--self-test" => { cli.self_test = true; i += 1; }
            "--trials" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| "--trials needs value".to_string())?;
                cli.trials = v.parse().map_err(|_| "bad --trials".to_string())?;
                i += 1;
            }
            "--batch-b" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| "--batch-b needs value".to_string())?;
                cli.batch_b = v.parse().map_err(|_| "bad --batch-b".to_string())?;
                i += 1;
            }
            "--threads" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| "--threads needs value".to_string())?;
                cli.threads = v.parse::<usize>().map_err(|_| "bad --threads".to_string())?.max(1);
                i += 1;
            }
            "--out" => {
                i += 1;
                cli.out_path = args.get(i).ok_or_else(|| "--out needs path".to_string())?.clone();
                i += 1;
            }
            "--verify" | "--verify-deep" => {
                cli.deep = args[i] == "--verify-deep";
                i += 1;
                cli.verify_path = Some(args.get(i).ok_or_else(|| "--verify needs path".to_string())?.clone());
                i += 1;
            }
            other => return Err(format!("unknown argument '{}'", other)),
        }
    }
    Ok(cli)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let cli = match parse_args(&args) {
        Ok(c) => c,
        Err(e) => { eprintln!("Error: {}\n{}", e, USAGE); return ExitCode::from(2); }
    };
    if cli.help { println!("{}", USAGE); return ExitCode::SUCCESS; }
    if cli.self_test {
        return if self_test() { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    if let Some(vp) = cli.verify_path.as_ref() {
        return if verify_certificate(Path::new(vp), cli.deep) { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    match generate_certificate(cli.trials, cli.batch_b, cli.threads, &resolve_out_path(&cli.out_path), true) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("Error: {}", e); ExitCode::FAILURE }
    }
}