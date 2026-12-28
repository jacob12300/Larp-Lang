//! M9 tests: closing the remaining gap vs `gcc -O2`.
//!
//! * Part 1 (bench_scalar): dominated bounds-check dedup
//!   (x86-64 codegen now carries the seen-set down the dominator
//!   tree; trap 103 stays exact) and dense dispatch lowering
//!   (optimizer turns a dense integer tag chain into a
//!   bounds-checked jump table; a64 mirrors the emission).
//! * Part 2 (bench_step): register pinning in the SIMD vector
//!   cycle (induction variable, column pointers, bound, invariant
//!   broadcasts), a masked-induction (`(and i mask)`) SIMD leaf
//!   so the init loop vectorizes too, and opt-in `--avx2`
//!   (256-bit VEX forms; default build stays SSE2, bit-exact).
//!
//! The AVX2 parity cases execute only on hosts reporting AVX2;
//! the encoding assertions (256-bit VEX mul/add, vzeroupper) run
//! everywhere.

use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmp(tag: &str, ext: &str) -> std::path::PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!("larp-m9-{}-{}-{}.{}", std::process::id(), n, tag, ext))
}

fn larp() -> Command {
    Command::new(env!("CARGO_BIN_EXE_larp"))
}

fn manifest() -> String {
    env!("CARGO_MANIFEST_DIR").to_string()
}

fn imp(rel: &str) -> String {
    format!("(import \"{}\")\n", manifest() + "/" + rel)
}

fn with_core(body: &str) -> String {
    format!("{}{}", imp("lib/core.lrp"), body)
}

fn text(o: &Output) -> String {
    format!(
        "code={:?}\nstdout:\n{}\nstderr:\n{}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// Build `src` natively with extra flags; returns (binary path, bytes).
fn build_native(src: &str, extra: &[&str]) -> (std::path::PathBuf, Vec<u8>) {
    let srcp = tmp("src", "lrp");
    let binp = tmp("bin", "");
    std::fs::write(&srcp, src).unwrap();
    let mut cmd = larp();
    cmd.arg("build");
    for a in extra {
        cmd.arg(a);
    }
    cmd.arg(&srcp).arg("-o").arg(&binp);
    let o = cmd.output().unwrap();
    let _ = std::fs::remove_file(&srcp);
    assert_eq!(o.status.code(), Some(0), "native build failed:\n{}", text(&o));
    let bytes = std::fs::read(&binp).unwrap();
    (binp, bytes)
}

/// Build an existing source file (e.g. an example) natively.
fn build_file(srcp: &std::path::Path, extra: &[&str]) -> (std::path::PathBuf, Vec<u8>) {
    let binp = tmp("bin", "");
    let mut cmd = larp();
    cmd.arg("build");
    for a in extra {
        cmd.arg(a);
    }
    cmd.arg(srcp).arg("-o").arg(&binp);
    let o = cmd.output().unwrap();
    assert_eq!(o.status.code(), Some(0), "native build failed:\n{}", text(&o));
    let bytes = std::fs::read(&binp).unwrap();
    (binp, bytes)
}

fn status_code(o: &Output) -> i32 {
    use std::os::unix::process::ExitStatusExt;
    if let Some(c) = o.status.code() {
        c
    } else if let Some(s) = o.status.signal() {
        -s
    } else {
        -999
    }
}

fn exec_bin(path: &std::path::Path) -> (i32, String) {
    let o = Command::new(path).output().unwrap();
    (status_code(&o), String::from_utf8_lossy(&o.stdout).to_string())
}

/// Run through the interpreter oracle. Returns (status, text).
fn c_status(src: &str) -> (i32, String) {
    let srcp = tmp("src", "lrp");
    std::fs::write(&srcp, src).unwrap();
    let o = larp().arg("run").arg(&srcp).output().unwrap();
    let _ = std::fs::remove_file(&srcp);
    (status_code(&o), text(&o))
}

/// Differential case: oracle and native (--opt and --no-opt) exit 0.
fn diff_ok_both(src: &str) {
    let (cc, ctxt) = c_status(src);
    assert_eq!(cc, 0, "oracle failed:\n{}", ctxt);
    for mode in ["--opt", "--no-opt"] {
        let (binp, _) = build_native(src, &[mode]);
        let (nc, nout) = exec_bin(&binp);
        let _ = std::fs::remove_file(&binp);
        assert_eq!(nc, 0, "native {} nonzero exit for:\n{}\nstdout:\n{}", mode, src, nout);
    }
}

/// Native-only case: both modes must exit with `want`.
fn assert_native_code(src: &str, want: i32) {
    for mode in ["--opt", "--no-opt"] {
        let (binp, _) = build_native(src, &[mode]);
        let (nc, _) = exec_bin(&binp);
        let _ = std::fs::remove_file(&binp);
        assert_eq!(nc, want, "native {} for:\n{}", mode, src);
    }
}

/// Count emitted bounds checks in a sectionless x86-64 ELF: the
/// `jae __trap_bounds` sites (`0F 83 rel32`) whose target is the
/// bounds trap stub (`mov edi, 103`).
fn count_bounds_checks(bytes: &[u8]) -> usize {
    let rd16 = |o: usize| u16::from_le_bytes([bytes[o], bytes[o + 1]]);
    let rd64 = |o: usize| {
        let mut b = [0u8; 8];
        b.copy_from_slice(&bytes[o..o + 8]);
        u64::from_le_bytes(b)
    };
    let stub_pat = [0xBFu8, 103, 0, 0, 0]; // mov edi, 103
    let stub_off = (0..bytes.len() - 4)
        .find(|&i| bytes[i..i + 5] == stub_pat)
        .expect("bounds trap stub not found");
    let phoff = rd64(0x20) as usize;
    let phentsize = rd16(0x36) as usize;
    let phnum = rd16(0x38) as usize;
    let mut count = 0usize;
    for i in 0..phnum {
        let p = phoff + i * phentsize;
        let p_type = u32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]);
        let p_flags = u32::from_le_bytes([bytes[p + 4], bytes[p + 5], bytes[p + 6], bytes[p + 7]]);
        if p_type != 1 || p_flags & 1 == 0 {
            continue; // PT_LOAD exec segment only
        }
        let p_offset = rd64(p + 8) as usize;
        let p_vaddr = rd64(p + 16);
        let p_filesz = rd64(p + 32) as usize;
        if stub_off < p_offset || stub_off >= p_offset + p_filesz {
            continue;
        }
        let stub_vaddr = (p_vaddr as i64) + (stub_off - p_offset) as i64;
        let end = p_offset + p_filesz;
        let mut off = p_offset;
        while off + 6 <= end {
            if bytes[off] == 0x0F && bytes[off + 1] == 0x83 {
                let rel = i32::from_le_bytes([
                    bytes[off + 2],
                    bytes[off + 3],
                    bytes[off + 4],
                    bytes[off + 5],
                ]) as i64;
                let insn_va = p_vaddr as i64 + (off - p_offset) as i64;
                if insn_va + 6 + rel == stub_vaddr {
                    count += 1;
                }
            }
            off += 1;
        }
    }
    count
}

/// True when the binary contains an indirect register jump
/// (`FF /4`, mod=3 reg=4) — the jump-table dispatch.
fn has_indirect_jump(bytes: &[u8]) -> bool {
    bytes.windows(2).any(|w| w[0] == 0xFF && (0xE0..=0xE7).contains(&w[1]))
}

/// Count 3-byte-VEX 256-bit ops with the given opcode byte
/// (byte3 L-bit set): `C4 Rx W<vvvv>Lpp opc`.
fn count_vex256(bytes: &[u8], opc: u8) -> usize {
    bytes
        .windows(4)
        .filter(|w| w[0] == 0xC4 && w[3] == opc && w[2] & 0x04 != 0)
        .count()
}

fn host_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ---------------------------------------------------------------------------
// Jump-table lowering (Part 1)
// ---------------------------------------------------------------------------

/// Dense opcode dispatch mirroring bench_scalar's shape: a
/// `when`-chain on one SSA scrutinee with dense tags 0..5 (lowered
/// to a jump table under --opt), an empty fallthrough arm (tag 2),
/// a nested dispatch inside arm 3, side-effecting arms, and
/// out-of-range tags (6, 7) reaching the default continuation.
/// Expected acc computed by hand: 107438.
const JT_DENSE_BODY: &str = r#"(fn run [] i64
  (let [n (as 700 usize) acc (as 0 i64)]
    (do
      (for i n
        (let [op (and i (as 7 usize))]
          (do
            (when (= op (as 0 usize)) (do (set acc (+ acc 3))))
            (when (= op (as 1 usize)) (do (set acc (+ acc (* 2 (as i i64))))))
            (when (= op (as 2 usize)) (do))
            (when (= op (as 3 usize)) (do (when (= (and i (as 16 usize)) (as 16 usize)) (set acc (+ acc 1000))) (set acc (+ acc 7))))
            (when (= op (as 4 usize)) (do (set acc (- acc 5))))
            (when (= op (as 5 usize)) (do (set acc (+ acc 11))))
            (when (!= op (as 0 usize)) (do (set acc (+ acc 1)))))))
      acc)))
(check (= (run) 107438))
(fn main [] i32 0)"#;

/// Sparse tags (0, 17, 300, 4000 over op = i & 4095): not dense,
/// so no jump table — the cmp chain must still be exact.
const JT_SPARSE_BODY: &str = r#"(fn run [] i64
  (let [n (as 700 usize) acc (as 0 i64)]
    (do
      (for i n
        (let [op (and i (as 4095 usize))]
          (do
            (when (= op (as 0 usize)) (do (set acc (+ acc 1))))
            (when (= op (as 17 usize)) (do (set acc (+ acc 10))))
            (when (= op (as 300 usize)) (do (set acc (+ acc 100))))
            (when (= op (as 4000 usize)) (do (set acc (+ acc 10000))))
            (when (!= op (as 0 usize)) (do (set acc (+ acc 2)))))))
      acc)))
(check (= (run) 1509))
(fn main [] i32 0)"#;

/// Five-variant sum dispatch: tag-chain lowering (jump table when
/// dense) must preserve every arm, payloads included.
const SUM_MATCH_BODY: &str = r#"(fn mk [(x i64)] (i64 | u32 | u8 | i32 | ())
  (if (= x 0) (ok x) (err)))
(fn f [(x i64)] i64
  (match (mk x)
    (ok v (+ v 100))
    (u32 v (+ (as v i64) 200))
    (u8 v (+ (as v i64) 300))
    (i32 v (+ (as v i64) 400))
    (none _ 500)))
(check (= (f 0) 100))
(check (= (f 1) 500))
(check (= (f 7) 500))
(fn main [] i32 0)"#;

#[test]
fn jump_table_dense_dispatch() {
    let src = with_core(JT_DENSE_BODY);
    diff_ok_both(&src);
    // The lowering must actually fire under --opt: an indirect
    // register jump (FF /4) appears, and does not under --no-opt.
    let (_, opt_bytes) = build_native(&src, &["--opt"]);
    assert!(
        has_indirect_jump(&opt_bytes),
        "dense dispatch did not lower to a jump table under --opt"
    );
    let (_, noopt_bytes) = build_native(&src, &["--no-opt"]);
    assert!(
        !has_indirect_jump(&noopt_bytes),
        "jump table unexpectedly present under --no-opt"
    );
}

#[test]
fn jump_table_sparse_dispatch() {
    let src = with_core(JT_SPARSE_BODY);
    diff_ok_both(&src);
    let (_, opt_bytes) = build_native(&src, &["--opt"]);
    assert!(
        !has_indirect_jump(&opt_bytes),
        "sparse dispatch must not lower to a jump table"
    );
}

#[test]
fn sum_match_many_variants() {
    diff_ok_both(&with_core(SUM_MATCH_BODY));
}

// ---------------------------------------------------------------------------
// Bounds-check dedup (Part 1)
// ---------------------------------------------------------------------------

/// Same (array, index) checked in a dominating block and reused in
/// the dominated branch: --opt emits one bounds check, --no-opt
/// emits two (verified by scanning for jae-to-trap sites).
const BOUNDS_DEDUP_BODY: &str = r#"(fn f [(a (soa 64 u32)) (i usize) (x u32)] u32
  (let [s (a i)] (if (< x 10) (+ s (a i)) s)))
(fn main [] i32
  (let [n (as 64 usize) a (soa 64 u32)]
    (do (for i n (set (a i) (as i u32)))
        (as (f a (as 3 usize) (as 5 u32)) i32))))"#;

const BOUNDS_TRAP_BRANCH: &str = r#"(fn f [(a (soa 64 u32)) (i usize) (x u32)] u32
  (if (< x 10) (+ (a i) (a i)) 7))
(fn main [] i32 (let [a (soa 64 u32)] (as (f a (as 64 usize) (as 5 u32)) i32)))"#;

const BOUNDS_TRAP_DOMINATING: &str = r#"(fn f [(a (soa 64 u32)) (i usize) (x u32)] u32
  (let [s (a i)] (if (< x 10) (+ s (a i)) s)))
(fn main [] i32 (let [a (soa 64 u32)] (as (f a (as 99 usize) (as 5 u32)) i32)))"#;

#[test]
fn bounds_dedup_reduces_checks() {
    let src = with_core(BOUNDS_DEDUP_BODY);
    let (binp, opt_bytes) = build_native(&src, &["--opt"]);
    let (nc, _) = exec_bin(&binp);
    let _ = std::fs::remove_file(&binp);
    assert_eq!(nc, 6, "valid program must compute 3+3");
    let opt_count = count_bounds_checks(&opt_bytes);
    let (_, noopt_bytes) = build_native(&src, &["--no-opt"]);
    let noopt_count = count_bounds_checks(&noopt_bytes);
    // Whole-binary counts: fill-loop store check (1, both modes)
    // plus f's index checks (deduped to 1 under --opt, 2 under
    // --no-opt).
    assert_eq!(opt_count, 2, "--opt should emit two bounds checks, got {}", opt_count);
    assert_eq!(noopt_count, 3, "--no-opt should emit three bounds checks, got {}", noopt_count);
}

#[test]
fn bounds_dedup_still_traps_103() {
    // Out-of-bounds in the dominating position and in the
    // dominated branch both keep trap code 103 exactly.
    assert_native_code(&with_core(BOUNDS_TRAP_DOMINATING), 103);
    assert_native_code(&with_core(BOUNDS_TRAP_BRANCH), 103);
}

// ---------------------------------------------------------------------------
// bench_step tightening + --avx2 (Part 2)
// ---------------------------------------------------------------------------

/// f32 SoA loop with an iota-cast fill (masked induction) and a
/// mul-add-update over two columns: vectorizes under both SSE2
/// and --avx2. Result is the exact scaled checksum
/// n*(n-1)/2 + n (all values dyadic, every step exact).
fn avx2_program(n: usize) -> String {
    let expected = (n as i64) * (n as i64 - 1) / 2 + n as i64;
    format!(
        r#"(fn run [] i64
  (let [n (as {n} usize) a (soa n f32) b (soa n f32) acc (as 0.0 f64)]
    (do
      (for i n (do (set (a i) (as (* (as i f32) (as 0.5 f32)) f32))
                   (set (b i) (as 0.25 f32))))
      (for i n (set (a i) (+ (* (a i) (b i)) (as 0.125 f32))))
      (for i n (set acc (+ acc (as (a i) f64))))
      (as (* acc (as 8.0 f64)) i64))))
(check (= (run) {expected}))
(fn main [] i32 0)"#
    )
}

#[test]
fn avx2_parity_and_encoding() {
    for n in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 1023] {
        let src = with_core(&avx2_program(n));
        let (cc, ctxt) = c_status(&src);
        assert_eq!(cc, 0, "oracle failed for n={}:\n{}", n, ctxt);

        let (binp, sse_bytes) = build_native(&src, &["--opt"]);
        let (nc, _) = exec_bin(&binp);
        let _ = std::fs::remove_file(&binp);
        assert_eq!(nc, 0, "SSE2 build failed check for n={}", n);

        let (binp, avx_bytes) = build_native(&src, &["--opt", "--avx2"]);
        if n >= 8 {
            // Wide loop: 256-bit VEX mulps/addps present, SSE2 has none.
            assert!(count_vex256(&avx_bytes, 0x59) >= 1, "no vmulps ymm for n={}", n);
            assert!(count_vex256(&avx_bytes, 0x58) >= 1, "no vaddps ymm for n={}", n);
            assert_eq!(count_vex256(&sse_bytes, 0x59), 0, "SSE2 build has vmulps ymm for n={}", n);
        }
        assert!(
            avx_bytes.windows(3).any(|w| w == [0xC5, 0xF8, 0x77]),
            "no vzeroupper in --avx2 build for n={}",
            n
        );
        if host_avx2() {
            let (nc, _) = exec_bin(&binp);
            assert_eq!(nc, 0, "AVX2 build failed check for n={}", n);
        }
        let _ = std::fs::remove_file(&binp);
    }
}

#[test]
fn bench_checksums_unchanged() {
    let step = std::path::PathBuf::from(manifest()).join("examples/bench_step.lrp");
    let scalar = std::path::PathBuf::from(manifest()).join("examples/bench_scalar.lrp");

    let (binp, _) = build_file(&step, &["--opt"]);
    let (nc, out) = exec_bin(&binp);
    let _ = std::fs::remove_file(&binp);
    assert_eq!(nc, 0);
    assert_eq!(out.trim(), "16684148032", "bench_step --opt checksum changed");

    if host_avx2() {
        let (binp, _) = build_file(&step, &["--opt", "--avx2"]);
        let (nc, out) = exec_bin(&binp);
        let _ = std::fs::remove_file(&binp);
        assert_eq!(nc, 0);
        assert_eq!(out.trim(), "16684148032", "bench_step --avx2 checksum changed");
    }

    let (binp, _) = build_file(&scalar, &["--opt"]);
    let (nc, out) = exec_bin(&binp);
    let _ = std::fs::remove_file(&binp);
    assert_eq!(nc, 0);
    assert_eq!(out.trim(), "1937659783", "bench_scalar --opt checksum changed");
}
