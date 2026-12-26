//! M3 mandatory acceptance tests: the whole-program optimizer must be
//! behaviour-preserving (differential opt vs no-opt vs C oracle), typed
//! holes are E026, variable-indexed const arrays work, the SSE2 vectorizer
//! must be observationally identical to the scalar loop, and the agent
//! surface (`xray` / `ctx` / `patch`) behaves per spec.

use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmp(tag: &str, ext: &str) -> std::path::PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!("larp-m3-{}-{}-{}.{}", std::process::id(), n, tag, ext))
}

fn larp() -> Command {
    Command::new(env!("CARGO_BIN_EXE_larp"))
}

fn text(o: &Output) -> String {
    format!(
        "code={:?}\nstdout:\n{}\nstderr:\n{}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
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

fn write_src(src: &str) -> std::path::PathBuf {
    let p = tmp("src", "lrp");
    std::fs::write(&p, src).unwrap();
    p
}

fn exec_bin(path: &std::path::Path) -> i32 {
    let o = Command::new(path).output().unwrap();
    status_code(&o)
}

/// Build natively with `extra` flags; returns (bin path, bytes).
fn build_native(src: &str, extra: &[&str]) -> (std::path::PathBuf, Vec<u8>) {
    let srcp = write_src(src);
    let binp = tmp("bin", "");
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

fn oracle_status(src: &str) -> (i32, String) {
    let srcp = write_src(src);
    let o = larp().arg("run").arg(&srcp).output().unwrap();
    let _ = std::fs::remove_file(&srcp);
    (status_code(&o), text(&o))
}

/// Full differential: oracle, optimized native and --no-opt native must
/// all exit with the same code `want`. For trap codes (101..=104) the C
/// oracle aborts instead (128+SIGABRT = 134), which is accepted.
fn diff_all(src: &str, want: i32) {
    let (oc, ot) = oracle_status(src);
    if (101..=104).contains(&want) {
        assert!(
            oc == want || oc == 134,
            "C oracle mismatch (want trap {} or abort 134, got {}):\n{}",
            want, oc, ot
        );
    } else {
        assert_eq!(oc, want, "C oracle mismatch:\n{}", ot);
    }
    let (b1, _) = build_native(src, &[]);
    let c1 = exec_bin(&b1);
    let _ = std::fs::remove_file(&b1);
    assert_eq!(c1, want, "optimized native mismatch for:\n{}", src);
    let (b2, _) = build_native(src, &["--no-opt"]);
    let c2 = exec_bin(&b2);
    let _ = std::fs::remove_file(&b2);
    assert_eq!(c2, want, "no-opt native mismatch for:\n{}", src);
}

fn run_cli(src: &str, args: &[&str]) -> Output {
    let srcp = write_src(src);
    let mut cmd = larp();
    for a in args {
        cmd.arg(a);
    }
    cmd.arg(&srcp);
    let o = cmd.output().unwrap();
    let _ = std::fs::remove_file(&srcp);
    o
}

// ---------------------------------------------------------------------------
// Differential programs exercising optimization passes and regression shapes
// ---------------------------------------------------------------------------

#[test]
fn diff_step_particle() {
    diff_all(
        r#"
(type part (x f32) (y f32))
(fn step [(n u32) (~p (soa n part)) (v (soa n part)) (dt f32)] ()
  (for i n (do (set (get (p i) x) (+ (get (p i) x) (* (get (v i) x) dt)))
               (set (get (p i) y) (+ (get (p i) y) (* (get (v i) y) dt))))))
(fn main [] i32
  (let [n (as 3 u32) p (soa n part) v (soa n part)]
    (set (get (p 0) x) 1.0) (set (get (p 0) y) 2.0)
    (set (get (p 1) x) 0.5) (set (get (p 1) y) -1.0)
    (set (get (p 2) x) 4.0) (set (get (p 2) y) 0.25)
    (set (get (v 0) x) 2.0) (set (get (v 0) y) 4.0)
    (set (get (v 1) x) 1.0) (set (get (v 1) y) 2.0)
    (set (get (v 2) x) -8.0) (set (get (v 2) y) 1.0)
    (step n ~p v 0.5)
    (if (= (get (p 0) x) 2.0) (if (= (get (p 0) y) 4.0) (if (= (get (p 1) x) 1.0)
      (if (= (get (p 1) y) 0.0) (if (= (get (p 2) x) 0.0) (if (= (get (p 2) y) 0.75) 0 6) 5) 4) 3) 2) 1)))
"#,
        0,
    );
}

#[test]
fn diff_trapping_dead_code() {
    // A division whose result is unused must still trap (102) under the
    // optimizer: trapping ops are never deleted by DCE.
    diff_all(
        r#"
(fn f [(x u32)] u32 (let [a (as 10 u32) b (as 0 u32)] (+ a (/ a b))))
(fn main [] i32 (let [r (f 1)] 0))
"#,
        102,
    );
    // Overflow in dead code must still trap (101).
    diff_all(
        r#"
(fn f [(x u32)] u32 (let [b (+ x x)] (as 7 u32)))
(fn main [] i32 (let [r (f (as 3000000000 u32))] 0))
"#,
        101,
    );
}

#[test]
fn diff_inliner_calls() {
    // Small helper inlined at several sites, including inside a loop.
    diff_all(
        r#"
(fn sq [(x u32)] u32 (* x x))
(fn sum [(n u32)] u32 (let [acc (as 0 u32)] (for i n (set acc (+ acc (sq (as i u32))))) acc))
(fn main [] i32 (if (and (= (sum (as 5 u32)) 30) (= (sq (as 7 u32)) 49)) 0 1))
"#,
        0,
    );
}

#[test]
fn diff_const_array_variable_index() {
    diff_all(
        r#"
(const TAB [5]u32 ((as 10 u32) (as 20 u32) (as 30 u32) (as 40 u32) (as 50 u32)))
(fn pick [(i u32)] u32 (TAB i))
(fn main [] i32 (if (and (= (pick (as 0 u32)) 10) (and (= (pick (as 4 u32)) 50) (= (+ (pick (as 2 u32)) (pick (as 3 u32))) 70))) 0 1))
"#,
        0,
    );
    // Variable out-of-range index traps 103 under optimization too.
    diff_all(
        r#"
(const TAB [2]u32 ((as 10 u32) (as 20 u32)))
(fn pick [(i u32)] u32 (TAB i))
(fn main [] i32 (let [r (pick (as 5 u32))] (as r i32)))
"#,
        103,
    );
}

#[test]
fn diff_loop_carried_accumulator() {
    diff_all(
        r#"
(fn sumn [(n u32)] u32 (let [a (as 0 u32)] (for i n (set a (+ a (as i u32)))) a))
(fn main [] i32 (if (and (= (sumn (as 10 u32)) 45) (= (sumn (as 100 u32)) 4950)) 0 1))
"#,
        0,
    );
}

#[test]
fn diff_containers() {
    // Slice creation inside an inlined loop helper must not clobber the
    // loop counter (Slice internally calls the allocator stub).
    diff_all(
        r#"
(fn w [(n u32)] u32
  (let [a (as 0 u32)]
    (for i n (let [arr [(as 3 u32) (as 4 u32) (as 5 u32)] s (slice arr)] (set a (+ a (as (len s) u32)))))
    a))
(fn main [] i32 (if (= (w (as 5 u32)) 15) 0 1))
"#,
        0,
    );
}

#[test]
fn diff_fib_opt() {
    diff_all(
        r#"
(fn fib [(n u64)] u64 (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2)))))
(fn main [] i32 (if (= (fib 15) 610) 0 1))
"#,
        0,
    );
}

// ---------------------------------------------------------------------------
// SIMD: optimized build must vectorize the canonical step loop and stay
// observationally identical to the scalar (--no-opt) build.
// ---------------------------------------------------------------------------

const SIMD_SRC: &str = r#"
(type part (x f32) (y f32))
(fn step [(n u32) (~p (soa n part)) (v (soa n part)) (dt f32)] ()
  (for i n (do (set (get (p i) x) (+ (get (p i) x) (* (get (v i) x) dt)))
               (set (get (p i) y) (+ (get (p i) y) (* (get (v i) y) dt))))))
(fn main [] i32
  (let [n (as 10 u32) p (soa n part) v (soa n part)]
    (for i n (do (set (get (p i) x) (as i f32)) (set (get (v i) x) 2.0) (set (get (v i) y) 1.0)))
    (step n ~p v 0.25)
    (if (= (get (p 0) x) 0.5) (if (= (get (p 3) x) 3.5) (if (= (get (p 4) x) 4.5)
      (if (= (get (p 7) x) 7.5) (if (= (get (p 9) x) 9.5) (if (= (get (p 9) y) 0.25) 0 6) 5) 4) 3) 2) 1)))
"#;

#[test]
fn simd_f32_step_and_stats() {
    diff_all(SIMD_SRC, 0);
    // xray must report the vectorized loop only under optimization.
    let o = run_cli(SIMD_SRC, &["xray"]);
    let t = text(&o);
    assert_eq!(o.status.code(), Some(0), "xray failed:\n{}", t);
    assert!(t.contains("fn=step"), "xray missing step:\n{}", t);
    assert!(t.contains("simd_loops=1"), "expected vectorized step:\n{}", t);
    let o2 = run_cli(SIMD_SRC, &["--no-opt", "xray"]);
    let t2 = text(&o2);
    // --no-opt before the subcommand is not the documented order; accept
    // either rejection or simd_loops=0.
    if o2.status.code() == Some(0) {
        assert!(t2.contains("simd_loops=0"), "no-opt must not vectorize:\n{}", t2);
    }
}

#[test]
fn simd_f64_step() {
    diff_all(
        r#"
(type part (x f64) (y f64))
(fn step [(n u32) (~p (soa n part)) (v (soa n part)) (dt f64)] ()
  (for i n (do (set (get (p i) x) (+ (get (p i) x) (* (get (v i) x) dt))))))
(fn main [] i32
  (let [n (as 7 u32) p (soa n part) v (soa n part)]
    (for i n (do (set (get (p i) x) (as i f64)) (set (get (v i) x) (as 4 f64))))
    (step n ~p v 0.5)
    (if (= (get (p 0) x) 2.0) (if (= (get (p 1) x) 3.0) (if (= (get (p 2) x) 4.0)
      (if (= (get (p 5) x) 7.0) (if (= (get (p 6) x) 8.0) 0 5) 4) 3) 2) 1)))
"#,
        0,
    );
}

// ---------------------------------------------------------------------------
// Typed holes: E026
// ---------------------------------------------------------------------------

#[test]
fn e026_typed_hole() {
    let o = run_cli(
        "(type res (a u32))\n(fn helper [(x u32)] u32 x)\n(fn f [(^r res)] u32 (let [x (as 3 u32)] _?))\n(fn main [] i32 0)\n",
        &["check"],
    );
    let t = text(&o);
    assert_ne!(o.status.code(), Some(0), "hole must be an error:\n{}", t);
    assert!(t.contains("|E026|"), "expected E026:\n{}", t);
    assert!(t.contains("typed-hole"), "expected typed-hole kind:\n{}", t);
    assert!(t.contains("typed hole _?"), "expected hole mention:\n{}", t);
    assert!(t.contains("expected u32"), "expected expected-type:\n{}", t);
    assert!(t.contains("x:u32"), "expected scope local:\n{}", t);
    assert!(t.contains("r:res"), "expected scope param:\n{}", t);
    assert!(t.contains("fns returning u32: helper, f"), "expected candidate fns:\n{}", t);
}

// ---------------------------------------------------------------------------
// Agent surface: spec / xray / ctx / patch
// ---------------------------------------------------------------------------

#[test]
fn agent_spec() {
    let o = larp().arg("spec").output().unwrap();
    let t = text(&o);
    assert_eq!(o.status.code(), Some(0), "spec failed:\n{}", t);
    assert!(t.contains("larp"), "spec should name the tool:\n{}", t);
}

#[test]
fn agent_xray_fields() {
    let src = "(fn main [] i32 0)\n";
    let o = run_cli(src, &["xray"]);
    let t = text(&o);
    assert_eq!(o.status.code(), Some(0), "xray failed:\n{}", t);
    assert!(t.contains("elf_bytes="), "xray missing elf_bytes:\n{}", t);
    assert!(t.contains("fn=main"), "xray missing main:\n{}", t);
    assert!(t.contains("insns="), "xray missing insns:\n{}", t);
    assert!(t.contains("simd_loops="), "xray missing simd_loops:\n{}", t);
    assert!(t.contains("reachable="), "xray missing reachable:\n{}", t);
}

#[test]
fn agent_ctx_sig_parens() {
    let src = "(type part (x f32) (y f32))\n(fn step [(n u32) (~p (soa n part)) (dt f32)] ())\n(fn main [] i32 0)\n";
    let srcp = write_src(src);
    let o = larp().arg("ctx").arg(&srcp).arg("step").output().unwrap();
    let _ = std::fs::remove_file(&srcp);
    let t = text(&o);
    assert_eq!(o.status.code(), Some(0), "ctx failed:\n{}", t);
    assert!(t.contains("sym=step"), "ctx missing sym:\n{}", t);
    assert!(t.contains("kind=fn"), "ctx missing kind:\n{}", t);
    assert!(
        t.contains("sig=(fn step [(n u32) (~p (soa n part)) (dt f32)] ())"),
        "ctx sig shape wrong:\n{}",
        t
    );
    assert!(t.contains("layout="), "ctx missing layout:\n{}", t);
    assert!(t.contains("param_bytes=[4,8,4]"), "symbolic SoA param must be pointer-sized:\n{}", t);
}

#[test]
fn agent_patch_rebuild() {
    let src = "(fn helper [(x u32)] u32 (+ x 1))\n(fn main [] i32 (as (helper (as 41 u32)) i32))\n";
    let srcp = write_src(src);
    let binp = tmp("bin", "");
    // Baseline behaviour: 42.
    let o = larp().arg("build").arg(&srcp).arg("-o").arg(&binp).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "baseline build failed:\n{}", text(&o));
    assert_eq!(exec_bin(&binp), 42, "baseline must exit 42");
    // Patch helper +1 -> +2. The candidate file carries only the form.
    let newsrc = "(fn helper [(x u32)] u32 (+ x 2))\n";
    let newp = write_src(newsrc);
    let o = larp()
        .arg("patch")
        .arg(&srcp)
        .arg("helper")
        .arg("--from")
        .arg(&newp)
        .output()
        .unwrap();
    let t = text(&o);
    assert_eq!(o.status.code(), Some(0), "patch failed:\n{}", t);
    assert!(t.contains("ok helper"), "patch must print ok <sym>:\n{}", t);
    let o = larp().arg("build").arg(&srcp).arg("-o").arg(&binp).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "patched build failed:\n{}", text(&o));
    assert_eq!(exec_bin(&binp), 43, "patched behaviour must exit 43");
    let _ = std::fs::remove_file(&srcp);
    let _ = std::fs::remove_file(&newp);
    let _ = std::fs::remove_file(&binp);
}

#[test]
fn agent_patch_rejects_broken_candidate() {
    let src = "(fn helper [(x u32)] u32 (+ x 1))\n(fn main [] i32 (as (helper (as 41 u32)) i32))\n";
    let srcp = write_src(src);
    // Candidate with a type error: patch must refuse and leave file intact.
    let bad = "(fn helper [(x u32)] u32 (+ x true))\n";
    let badp = write_src(bad);
    let o = larp()
        .arg("patch")
        .arg(&srcp)
        .arg("helper")
        .arg("--from")
        .arg(&badp)
        .output()
        .unwrap();
    assert_ne!(o.status.code(), Some(0), "broken candidate must be rejected");
    let after = std::fs::read_to_string(&srcp).unwrap();
    assert_eq!(after, src, "rejected patch must not modify the source");
    let _ = std::fs::remove_file(&srcp);
    let _ = std::fs::remove_file(&badp);
}
