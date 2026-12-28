//! M8 tests: differential parity for the M8 backend fixes.
//!
//! * Fix 1: byte-aligned packed SoA columns (direct scaled
//!   loads/stores on x86-64, scaled `ldst` + clean on AArch64,
//!   typed direct access in emit-C), including the scalar
//!   `:tight` odd-width columns whose dynamic bit extraction had
//!   off-by-one shifts in both native backends.
//! * Fix 2: IR-level SoA field projection (`ColLd`/`ColSt`): one
//!   column per field load/store instead of materialising whole
//!   elements (and the SIMD planner arms that keep the
//!   vectoriser recognising the projected shapes).
//! * Fix 3 (def-site cmp fusion): an integer `Cmp` feeding a
//!   block-final `Br`, or a following `Sel`, is emitted once at
//!   its definition and consumed via live flags. (The first
//!   version fused at the consumer by reloading operands and
//!   broke `match` on `(err 9)` shapes; the regression shapes
//!   are pinned here.)
//!
//! Writing these tests also exposed three pre-existing bugs,
//! each now covered by the differential cases below:
//! emit-C casts to odd packed widths did not mask to the value
//! width; emit-C loads of signed `Slot` columns did not
//! sign-extend; and the x86-64 SIMD iota vector was built as
//! `[0,2,1,3]` (a `punpckldq` interleave misunderstanding),
//! silently permuting vectorised fill loops that use the
//! induction variable.

use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmp(tag: &str, ext: &str) -> std::path::PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!("larp-m8-{}-{}-{}.{}", std::process::id(), n, tag, ext))
}

fn larp() -> Command {
    Command::new(env!("CARGO_BIN_EXE_larp"))
}

fn manifest() -> String {
    env!("CARGO_MANIFEST_DIR").to_string()
}

fn imp(rel: &str) -> String {
    format!("(import \"{}/{}\")\n", manifest(), rel)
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

/// Build `src` natively with extra flags before the source path;
/// returns (binary path, bytes). Panics on build failure.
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

fn exec_bin(path: &std::path::Path) -> i32 {
    let o = Command::new(path).output().unwrap();
    status_code(&o)
}

/// Run through the C oracle. Returns the (signal-aware) status code.
fn c_status(src: &str) -> (i32, String) {
    let srcp = tmp("src", "lrp");
    std::fs::write(&srcp, src).unwrap();
    let o = larp().arg("run").arg(&srcp).output().unwrap();
    let _ = std::fs::remove_file(&srcp);
    (status_code(&o), text(&o))
}

/// Differential case: C oracle and native (--opt and --no-opt)
/// must all exit 0; inline `(check ...)` forms fail loudly (104
/// natively) on any divergence.
fn diff_ok_both(src: &str) {
    let (cc, ctxt) = c_status(src);
    assert_eq!(cc, 0, "C oracle failed:\n{}", ctxt);
    for mode in ["--opt", "--no-opt"] {
        let (binp, _) = build_native(src, &[mode]);
        let nc = exec_bin(&binp);
        let _ = std::fs::remove_file(&binp);
        assert_eq!(nc, 0, "native {} nonzero exit for:\n{}\nC text:\n{}", mode, src, ctxt);
    }
}

/// Native-only case: both modes must exit with `want`.
fn assert_native_code(src: &str, want: i32) {
    for mode in ["--opt", "--no-opt"] {
        let (binp, _) = build_native(src, &[mode]);
        let nc = exec_bin(&binp);
        let _ = std::fs::remove_file(&binp);
        assert_eq!(nc, want, "native {} for:\n{}", mode, src);
    }
}

const SCALAR_BODY: &str = r#"(fn run [] i64
  (let [n (as 500 usize)
        a (soa n u8) b (soa n u16) c (soa n u32) d (soa n u64)
        e (soa n i8) f (soa n i16) g (soa n i32) h (soa n i64)
        t (soa n u9 :tight) q (soa n u9) r (soa n u24 :tight)
        bad (as 0 i64)]
    (do
      (for i n
        (do (set (a i) (as (+ i 200) u8))
            (set (b i) (as (+ (* i 37) 50000) u16))
            (set (c i) (as (+ (* i 2654435761) 12345) u32))
            (set (d i) (as (+ (* i 1099511628211) 999) u64))
            (set (e i) (as (- (as i i64) 500) i8))
            (set (f i) (as (- (* (as i i64) 33) 2000) i16))
            (set (g i) (as (- (* (as i i64) 1000003) 700000) i32))
            (set (h i) (- (* (as i i64) 123456789) 5000000000))
            (set (t i) (as (+ i 300) u9))
            (set (q i) (as (+ i 301) u9))
            (set (r i) (as (+ (* i 99991) 777) u24))))
      (for i n
        (do (when (!= (as (a i) i64) (as (as (+ i 200) u8) i64)) (set bad (+ bad 1)))
            (when (!= (as (b i) i64) (as (as (+ (* i 37) 50000) u16) i64)) (set bad (+ bad 1)))
            (when (!= (as (c i) i64) (as (as (+ (* i 2654435761) 12345) u32) i64)) (set bad (+ bad 1)))
            (when (!= (as (d i) i64) (as (as (+ (* i 1099511628211) 999) u64) i64)) (set bad (+ bad 1)))
            (when (!= (as (e i) i64) (as (as (- (as i i64) 500) i8) i64)) (set bad (+ bad 1)))
            (when (!= (as (f i) i64) (as (as (- (* (as i i64) 33) 2000) i16) i64)) (set bad (+ bad 1)))
            (when (!= (as (g i) i64) (as (as (- (* (as i i64) 1000003) 700000) i32) i64)) (set bad (+ bad 1)))
            (when (!= (h i) (- (* (as i i64) 123456789) 5000000000)) (set bad (+ bad 1)))
            (when (!= (as (t i) i64) (as (as (+ i 300) u9) i64)) (set bad (+ bad 1)))
            (when (!= (as (q i) i64) (as (as (+ i 301) u9) i64)) (set bad (+ bad 1)))
            (when (!= (as (r i) i64) (as (as (+ (* i 99991) 777) u24) i64)) (set bad (+ bad 1)))))
      bad)))
(check (= (run) 0))
(fn main [] i32 0)"#;

const STRUCT_BODY: &str = r#"(type wrec (d u64) (h i64) (l f64) (i usize) (j isize) (c u32) (g i32) (k f32) (b u16) (f i16) (a u8) (e i8))
(type trec :tight (o u1) (m u9) (nn u24) (p u33) (q i40) (a u8) (b u16))
(fn run [] i64
  (let [n (as 500 usize) t (soa n wrec) u (soa n trec) bad (as 0 i64)]
    (do
      (for i n
        (do (set (get (t i) d) (as (+ (* i 1099511628211) 999) u64))
            (set (get (t i) h) (- (* (as i i64) 123456789) 5000000000))
            (set (get (t i) l) (+ (as i f64) (as 0.25 f64)))
            (set (get (t i) i) (+ (* i 97) 12345))
            (set (get (t i) j) (- (* (as i isize) 7919) 300000))
            (set (get (t i) c) (as (+ (* i 2654435761) 12345) u32))
            (set (get (t i) g) (as (- (* (as i i64) 1000003) 700000) i32))
            (set (get (t i) k) (as (+ (as i f32) (as 0.5 f32)) f32))
            (set (get (t i) b) (as (+ (* i 37) 50000) u16))
            (set (get (t i) f) (as (- (* (as i i64) 33) 2000) i16))
            (set (get (t i) a) (as (+ i 200) u8))
            (set (get (t i) e) (as (- (as i i64) 500) i8))
            (set (get (u i) o) (as (and i (as 1 usize)) u1))
            (set (get (u i) m) (as (+ i 300) u9))
            (set (get (u i) nn) (as (+ (* i 99991) 777) u24))
            (set (get (u i) p) (as (+ (* i 1234567) 42424242) u33))
            (set (get (u i) q) (as (- (* (as i i64) 999983) 123456789) i40))
            (set (get (u i) a) (as (+ i 55) u8))
            (set (get (u i) b) (as (+ (* i 131) 7777) u16))))
      (for i n
        (do (when (!= (as (get (t i) d) i64) (as (as (+ (* i 1099511628211) 999) u64) i64)) (set bad (+ bad 1)))
            (when (!= (get (t i) h) (- (* (as i i64) 123456789) 5000000000)) (set bad (+ bad 1)))
            (when (!= (get (t i) l) (+ (as i f64) (as 0.25 f64))) (set bad (+ bad 1)))
            (when (!= (get (t i) i) (+ (* i 97) 12345)) (set bad (+ bad 1)))
            (when (!= (get (t i) j) (- (* (as i isize) 7919) 300000)) (set bad (+ bad 1)))
            (when (!= (as (get (t i) c) i64) (as (as (+ (* i 2654435761) 12345) u32) i64)) (set bad (+ bad 1)))
            (when (!= (as (get (t i) g) i64) (as (as (- (* (as i i64) 1000003) 700000) i32) i64)) (set bad (+ bad 1)))
            (when (!= (get (t i) k) (as (+ (as i f32) (as 0.5 f32)) f32)) (set bad (+ bad 1)))
            (when (!= (as (get (t i) b) i64) (as (as (+ (* i 37) 50000) u16) i64)) (set bad (+ bad 1)))
            (when (!= (as (get (t i) f) i64) (as (as (- (* (as i i64) 33) 2000) i16) i64)) (set bad (+ bad 1)))
            (when (!= (as (get (t i) a) i64) (as (as (+ i 200) u8) i64)) (set bad (+ bad 1)))
            (when (!= (as (get (t i) e) i64) (as (as (- (as i i64) 500) i8) i64)) (set bad (+ bad 1)))
            (when (!= (as (get (u i) o) i64) (as (as (and i (as 1 usize)) u1) i64)) (set bad (+ bad 1)))
            (when (!= (as (get (u i) m) i64) (as (as (+ i 300) u9) i64)) (set bad (+ bad 1)))
            (when (!= (as (get (u i) nn) i64) (as (as (+ (* i 99991) 777) u24) i64)) (set bad (+ bad 1)))
            (when (!= (as (get (u i) p) i64) (as (as (+ (* i 1234567) 42424242) u33) i64)) (set bad (+ bad 1)))
            (when (!= (get (u i) q) (as (- (* (as i i64) 999983) 123456789) i40)) (set bad (+ bad 1)))
            (when (!= (as (get (u i) a) i64) (as (as (+ i 55) u8) i64)) (set bad (+ bad 1)))
            (when (!= (as (get (u i) b) i64) (as (as (+ (* i 131) 7777) u16) i64)) (set bad (+ bad 1)))))
      bad)))
(check (= (run) 0))
(fn main [] i32 0)"#;

const CMP_BODY: &str = r#"(fn f [(x u32)] (u32 | u8) (if (= x 0) (err 9) (ok x)))
(fn g [(x u32)] u32 (match (f x) (ok v v) (err e (as e u32))))
(fn h [(x u32)] (u32 | ()) (if (= x 0) (none) (some x)))
(fn k [(x u32)] u32 (match (h x) (some v v) (none _ 77)))
(fn sel [(x i32)] i32 (if (< x 10) 111 222))
(fn sel2 [(x u64)] u64 (if (>= x (as 1000000000000 u64)) 7 8))
(fn dispatch [(n usize)] i64
  (let [acc (as 0 i64) pc (as 0 usize)]
    (do (for i n
          (do (when (= pc (as 0 usize)) (do (set acc (+ acc 1)) (set pc (as 1 usize))))
              (when (= pc (as 1 usize)) (do (set acc (+ acc 10)) (set pc (as 2 usize))))
              (when (= pc (as 2 usize)) (do (set acc (+ acc 100)) (set pc (as 0 usize))))))
        acc)))
(check (= (g 0) 9))
(check (= (g 5) 5))
(check (= (k 0) 77))
(check (= (k 3) 3))
(check (= (sel (as 5 i32)) 111))
(check (= (sel (as 10 i32)) 222))
(check (= (sel (- (as 0 i32) (as 3 i32))) 111))
(check (= (sel2 (as 999999999999 u64)) 8))
(check (= (sel2 (as 1000000000000 u64)) 7))
(check (= (dispatch 30) 3330))
(fn main [] i32 0)"#;

const F32_IOTA_BODY: &str = r#"(fn run [] i64
  (let [n (as 500 usize) a (soa n f32) bad (as 0 i64)]
    (do (for i n (set (a i) (as (+ (as i f32) (as 0.5 f32)) f32)))
        (for i n (when (!= (a i) (as (+ (as i f32) (as 0.5 f32)) f32)) (set bad (+ bad 1))))
        bad)))
(check (= (run) 0))
(fn main [] i32 0)"#;

const TRAP_FIELD_LOAD_OOB: &str = r#"(type rec (a i32) (b i32))
(fn main [] i32
  (let [n (as 4 usize) t (soa n rec) i (as 10 usize) x (as 0 i32)]
    (do (set (get (t (as 0 usize)) a) (as 5 i32))
        (set x (+ x (get (t i) a)))
        x)))"#;

const TRAP_FIELD_STORE_OOB: &str = r#"(type rec (a i32) (b i32))
(fn main [] i32
  (let [n (as 4 usize) t (soa n rec) i (as 10 usize)]
    (do (set (get (t i) a) (as 5 i32)) 0)))"#;

const TRAP_SCALAR_LOAD_OOB: &str = r#"(fn main [] i32
  (let [n (as 4 usize) a (soa n u32) i (as 9 usize)]
    (as (a i) i32)))"#;

const VALID_LAST_INDEX: &str = r#"(type rec (a i32) (b i32))
(fn main [] i32
  (let [n (as 4 usize) t (soa n rec)]
    (do (set (get (t (as 3 usize)) a) (as 7 i32))
        (get (t (as 3 usize)) a))))"#;


#[test]
fn scalar_soa_widths_differential() {
    // Every scalar SoA width: byte-aligned fast widths, odd-width
    // fast (u9) and tight (u9/u24) columns. Fill then verify each
    // element against the recomputed formula (per-element parity
    // is stricter than the accumulator hashes used in ad-hoc
    // bisecting, which masked the emit-C cast-masking bug).
    diff_ok_both(&with_core(SCALAR_BODY));
}

#[test]
fn soa_field_projection_differential() {
    // Struct SoA field projection: a descending-width fast
    // struct and a :tight struct (u1/u9/u24/u33/i40/u8/u16),
    // every field filled and verified per element.
    diff_ok_both(&with_core(STRUCT_BODY));
}

#[test]
fn f32_iota_vectorized_fill() {
    // Regression for the x86-64 SIMD iota bug: this fill loop
    // vectorises in --opt mode using the induction variable, and
    // the [0,2,1,3] iota permuted every block of four elements.
    diff_ok_both(&with_core(F32_IOTA_BODY));
}

#[test]
fn cmp_fusion_shapes_differential() {
    // Def-site cmp fusion shapes: Cmp feeding a block-final Br
    // (match/if dispatch, including the err-payload case Fix 3
    // v1 broke) and Cmp feeding Sels in if-expressions, plus a
    // `when`-chain dispatch loop.
    diff_ok_both(&with_core(CMP_BODY));
}

#[test]
fn soa_bounds_traps() {
    // Projected loads/stores carry the same bounds trap (103)
    // as the whole-element paths, in both modes.
    assert_native_code(TRAP_FIELD_LOAD_OOB, 103);
    assert_native_code(TRAP_FIELD_STORE_OOB, 103);
    assert_native_code(TRAP_SCALAR_LOAD_OOB, 103);
    // The last in-bounds index is fine and returns the value.
    assert_native_code(VALID_LAST_INDEX, 7);
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn cross_targets_build() {
    // The projected-column program cross-builds for every
    // non-host target (build-only; cannot execute here).
    let src = with_core(STRUCT_BODY);
    for tgt in ["linux-arm64", "win-x64", "win-arm64", "mac-arm64"] {
        let (binp, bytes) = build_native(&src, &["--target", tgt, "--opt"]);
        let _ = std::fs::remove_file(&binp);
        assert!(!bytes.is_empty(), "{} build produced no bytes", tgt);
    }
}

