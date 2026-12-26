//! M2 mandatory acceptance tests: the native x86-64 backend must produce
//! differential-identical behaviour to the C11 oracle (`larp run`) on
//! ordinary programs, exact trap exit codes, sane static ELF64 output,
//! and agree with the oracle on >=1000 generated arithmetic programs.

use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmp(tag: &str, ext: &str) -> std::path::PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!("larp-m2-{}-{}-{}.{}", std::process::id(), n, tag, ext))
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

/// Build `src` natively; returns (binary path, bytes).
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

/// Exit code if the process exited normally, else -signal.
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

/// Differential case: C oracle and native binary must both exit 0
/// (inline `(check ...)` forms also run natively and fail with 104).
fn diff_ok(src: &str) {
    let (cc, ctxt) = c_status(src);
    assert_eq!(cc, 0, "C oracle failed:\n{}", ctxt);
    let (binp, _) = build_native(src, &[]);
    let nc = exec_bin(&binp);
    let _ = std::fs::remove_file(&binp);
    assert_eq!(nc, 0, "native binary nonzero exit for:\n{}\nC text:\n{}", src, ctxt);
}

/// Differential case expecting an arbitrary (equal) exit code 0..=255.
fn diff_code(src: &str, want: i32) {
    let (cc, ctxt) = c_status(src);
    assert_eq!(cc, want, "C oracle mismatch:\n{}", ctxt);
    let (binp, _) = build_native(src, &[]);
    let nc = exec_bin(&binp);
    let _ = std::fs::remove_file(&binp);
    assert_eq!(nc, want, "native exit mismatch for:\n{}", src);
}

// ---- Group 1: ELF structure, entry points, size limits --------------------

fn check_elf(bytes: &[u8]) -> u64 {
    assert!(bytes.len() >= 64, "ELF too small: {} bytes", bytes.len());
    assert_eq!(&bytes[0..4], b"\x7fELF");
    assert_eq!(bytes[4], 2, "EI_CLASS must be ELFCLASS64");
    assert_eq!(bytes[5], 1, "EI_DATA must be little-endian");
    let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    assert_eq!(e_type, 2, "ET_EXEC expected");
    assert_eq!(e_machine, 62, "EM_X86_64 expected");
    let entry = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
    let base = 0x4000_00u64;
    assert!(entry >= base && entry < base + bytes.len() as u64, "entry {:#x} outside image", entry);
    entry
}

#[test]
fn elf_minimal_static() {
    let (binp, bytes) = build_native("(fn main [] i32 0)\n", &[]);
    check_elf(&bytes);
    assert!(bytes.len() < 512, "minimal ELF too large: {} bytes", bytes.len());
    assert_eq!(exec_bin(&binp), 0);
    let _ = std::fs::remove_file(&binp);

    let (binp, bytes) = build_native("(fn main [] u32 42)\n", &[]);
    check_elf(&bytes);
    assert!(bytes.len() < 512, "minimal ELF too large: {} bytes", bytes.len());
    assert_eq!(exec_bin(&binp), 42);
    let _ = std::fs::remove_file(&binp);
}

#[test]
fn elf_entry_and_freestanding() {
    // --entry selects a non-default entry point.
    let (binp, bytes) = build_native("(fn kernel [] i32 3)\n", &["--entry", "kernel"]);
    check_elf(&bytes);
    assert_eq!(exec_bin(&binp), 3);
    let _ = std::fs::remove_file(&binp);

    // Freestanding: no _start/checks wrapper; entry is the kernel itself.
    let (binp, bytes) = build_native("(fn kernel [] i32 3)\n", &["--freestanding", "--entry", "kernel"]);
    let entry = check_elf(&bytes);
    assert!(bytes.len() < 512, "freestanding ELF too large: {}", bytes.len());
    assert!(entry >= 0x4000_00);
    let _ = std::fs::remove_file(&binp);

    // Missing entry function is a hard error (E900).
    let srcp = tmp("src", "lrp");
    std::fs::write(&srcp, "(fn kernel [] i32 3)\n").unwrap();
    let o = larp().arg("build").arg(&srcp).output().unwrap();
    let _ = std::fs::remove_file(&srcp);
    assert_ne!(o.status.code(), Some(0), "missing entry must fail");
    assert!(text(&o).contains("|E900|"), "expected E900:\n{}", text(&o));
}

#[test]
fn native_gc_unreachable_dropped() {
    let sets: Vec<String> = (0..400).map(|_| "(set a (+ a (as 1 u32)))".to_string()).collect();
    let big = format!("(fn big [] u32 (let [a (as 0 u32)] (do {}) a))\n", sets.join(" "));
    let with_dead = format!("{}{}", big, "(fn main [] i32 0)\n");
    let plain = "(fn main [] i32 0)\n";
    let (p1, b1) = build_native(&with_dead, &[]);
    let (p2, b2) = build_native(plain, &[]);
    assert_eq!(b1.len(), b2.len(), "unreachable fn must be GC'd out");
    assert_eq!(exec_bin(&p1), 0);
    let _ = std::fs::remove_file(&p1);
    let _ = std::fs::remove_file(&p2);

    // ...but the same body reachable does emit code and run correctly.
    let live = format!("{}(fn main [] i32 (as (big) i32))\n", big);
    let (p3, b3) = build_native(&live, &[]);
    assert!(b3.len() > b1.len() * 4, "reachable fn missing: {} vs {}", b3.len(), b1.len());
    assert_eq!(exec_bin(&p3), 400 & 0xff);
    let _ = std::fs::remove_file(&p3);
}

// ---- Group 2: core differential semantics ----------------------------------

#[test]
fn diff_fib_and_recursion() {
    diff_ok(
        r#"
(fn fib [(n u64)] u64 (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2)))))
(check (= (fib 20) 6765))
(fn main [] i32 0)
"#,
    );
    diff_code(
        r#"
(fn fib [(n u64)] u64 (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2)))))
(fn main [] i32 (as (fib 10) i32))
"#,
        55,
    );
    // Deep-ish recursion + many live temporaries across calls.
    diff_ok(
        r#"
(fn sumto [(n u32) (acc u32)] u32 (if (= n 0) acc (sumto (- n 1) (+ acc n))))
(check (= (sumto 500 0) 125250))
(fn main [] i32 0)
"#,
    );
}

#[test]
fn diff_arith_widths() {
    diff_code("(fn main [] i32 (let [a (as 200 u8)] (as (+% a (as 100 u8)) i32)))\n", 44);
    diff_code("(fn main [] i32 (let [a (as 200 u8)] (as (+| a (as 100 u8)) i32)))\n", 255);
    diff_code("(fn main [] i32 (as (shl (as 1 u32) (as 3 u32)) i32))\n", 8);
    diff_code("(fn main [] i32 (as (lsr (as 256 u32) (as 4 u32)) i32))\n", 16);
    diff_code(
        "(fn main [] i32 (let [x (as (- (as 0 i64) 3) i32)] (as (asr (as (- (as 0 i64) 256) i32) (as 4 u32)) i32)))\n",
        (-256 >> 4) & 0xff,
    );
    diff_ok(
        r#"
(check (= (as (/ (as 100 u32) (as 7 u32)) u32) 14))
(check (= (as (and (as 12 u32) (as 10 u32)) u32) 8))
(check (= (as (or (as 12 u32) (as 10 u32)) u32) 14))
(check (= (as (xor (as 12 u32) (as 10 u32)) u32) 6))
(fn main [] i32 0)
"#,
    );
}

#[test]
fn diff_floats() {
    diff_code("(fn main [] i32 (if (= 1.0 1.0) 0 1))\n", 0);
    diff_code("(fn main [] i32 (if (= 1.0 2.0) 0 1))\n", 1);
    diff_ok(
        r#"
(check (< 1.5 2.5))
(check (> 3.25 3.0))
(check (= (+ 0.5 0.25) 0.75))
(check (= (* 2.0 1.5) 3.0))
(fn main [] i32 0)
"#,
    );
}

#[test]
fn diff_sums_and_match() {
    diff_ok(
        r#"
(fn f [(x u32)] (u32 | u8) (if (= x 0) (err 9) (ok x)))
(fn g [(x u32)] u32 (match (f x) (ok v v) (err e (as e u32))))
(fn h [(x u32)] (u32 | ()) (if (= x 0) (none) (some x)))
(fn k [(x u32)] u32 (match (h x) (some v v) (none _ 77)))
(check (= (g 5) 5))
(check (= (g 0) 9))
(check (= (k 0) 77))
(check (= (k 3) 3))
(fn main [] i32 0)
"#,
    );
}

#[test]
fn diff_defer_macro_lifo() {
    diff_ok(
        r#"
(meta with [(name expr) & body] `(do (def $name $expr) (defer (close ^$name ~s)) $@body))
(type st (acc u32))
(fn close [(x u32) (~s st)] () (set (get s acc) (+ (* (get s acc) 10) x)))
(fn work [(~s st) (fail bool)] u32
  (with (a (as 1 u32))
    (with (b (as 2 u32))
      (if fail (return 7) (as 0 u32)))
    (return 5))
  0)
(fn main [] i32
  (let [s (st 0)]
    (def r1 (work ~s (= 1 2)))
    (def r2 (work ~s (= 1 1)))
    (if (= (get s acc) 2121)
      (if (= (+ r1 r2) 12) 0 1)
      2)))
"#,
    );
}

// ---- Group 3: trap exit codes ----------------------------------------------

fn native_exit(src: &str) -> i32 {
    let (binp, _) = build_native(src, &[]);
    let c = exec_bin(&binp);
    let _ = std::fs::remove_file(&binp);
    c
}

#[test]
fn trap_exit_codes() {
    // 101 overflow (checked add), 102 div-by-zero, 103 bounds, 104 (check).
    assert_eq!(
        native_exit("(fn main [] i32 (let [a (as 200 u8)] (as (+ a (as 100 u8)) i32)))\n"),
        101
    );
    assert_eq!(
        native_exit("(fn main [] i32 (let [z (as 0 u32)] (as (/ (as 10 u32) z) i32)))\n"),
        102
    );
    assert_eq!(
        native_exit("(fn main [] i32 (let [a [(as 1 u32) (as 2 u32) (as 3 u32)] i (as 5 u32)] (as (a i) i32)))\n"),
        103
    );
    assert_eq!(native_exit("(check (= 1 2))\n(fn main [] i32 7)\n"), 104);
    // Passing checks do not disturb the entry result.
    assert_eq!(native_exit("(check (= 1 1))\n(fn main [] i32 7)\n"), 7);
}

// ---- Group 4: aggregates, layout, containers -------------------------------

#[test]
fn diff_wire_and_tight_structs() {
    diff_ok(
        r#"
(type pkt (magic u32le) (kind u8) (_ u8) (len u16le) (ts u64le))
(check (= (get (pkt 16909060 3 4660 2) magic) 16909060))
(check (= (get (pkt 16909060 3 4660 2) len) 4660))
(fn main [] i32 0)
"#,
    );
    diff_ok(
        r#"
(type ent :tight (kind u8) (hp u16) (mp u16))
(check (= (get (ent 3 100 50) hp) 100))
(check (= (get (ent 3 100 50) mp) 50))
(fn main [] i32 0)
"#,
    );
    diff_ok(
        r#"
(type flags (lo u1) (hi u3) (n u4))
(check (= (get (flags 1 5 9) hi) 5))
(check (= (get (flags 1 5 9) n) 9))
(check (= (get (flags 1 5 9) lo) 1))
(fn main [] i32 0)
"#,
    );
}

#[test]
fn diff_containers() {
    // Fixed arrays + slice views + scalar SoA (fast and tight bit columns).
    diff_ok(
        r#"
(fn sum [(s [u32])] u32 (let [a (as 0 u32)] (for i (len s) (set a (+ a (s i)))) a))
(fn main [] i32 (let [arr [(as 10 u32) (as 20 u32) (as 12 u32)] s (slice arr)] (if (= (sum s) 42) 0 1)))
"#,
    );
    diff_ok(
        r#"
(fn fill64 [(~p (soa 64 u1))] u32 (for i 64 (set (p i) 1)) 0)
(fn count64 [(p (soa 64 u1))] u32
  (let [s (as 0 u32)] (for i 64 (set s (+ s (as (p i) u32)))) s))
(fn main [] i32 (let [p (soa 64 u1)] (fill64 ~p) (if (= (count64 p) 64) 0 1)))
"#,
    );
    diff_ok(
        r#"
(fn probe-fast [(~p (soa 4 u9))] u32 (set (p 0) 1023) (set (p 1) 511) (as (p 0) u32))
(fn probe-tight [(~p (soa 4 u9 :tight))] u32 (set (p 3) 1023) (as (p 3) u32))
(fn main [] i32 (let [p (soa 4 u9)] (if (= (probe-fast ~p) 511)
  (let [q (soa 4 u9 :tight)] (if (= (probe-tight ~q) 511) 0 1)) 2)))
"#,
    );
    // AoS with scalar elements, read back through the same container.
    diff_ok(
        r#"
(fn main [] i32
  (let [a (aos 3 u32)]
    (set (a 0) 10) (set (a 1) 20) (set (a 2) 12)
    (if (= (+ (+ (a 0) (a 1)) (a 2)) 42) 0 1)))
"#,
    );
}

#[test]
fn diff_mut_params_soa_struct() {
    // Mut SoA-of-struct parameter; element field read/modify/write via ~(p i).
    diff_ok(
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
    );
}

// ---- Group 5: many-argument calls & register pressure ----------------------

#[test]
fn diff_wide_calls() {
    // 10 params: spills into stack slots on both ABIs.
    diff_code(
        r#"
(fn f [(a u32) (b u32) (c u32) (d u32) (e u32) (g u32) (h u32) (i u32) (j u32) (k u32)] u32
  (let [s1 (+ a b) s2 (+ s1 c) s3 (+ s2 d) s4 (+ s3 e) s5 (+ s4 g) s6 (+ s5 h) s7 (+ s6 i) s8 (+ s7 j)] (+ s8 k)))
(fn main [] i32 (as (f 1 2 3 4 5 6 7 8 9 10) i32))
"#,
        55,
    );
    // Live values held across nested calls (callee-saved discipline).
    diff_ok(
        r#"
(fn g [(x u32)] u32 (* x 3))
(fn f [(x u32)] u32 (let [a (g x) b (g (+ a 1)) c (g (+ b 2))] (+ (+ a b) c)))
(check (= (f 10) 408))
(fn main [] i32 0)
"#,
    );
    // Mixed int/float argument registers.
    diff_ok(
        r#"
(fn mix [(a u32) (x f32) (b u32) (y f32) (c u32)] f32 (let [s1 (+ (as a f32) x) s2 (+ s1 (as b f32)) s3 (+ s2 y)] (if (= (+ s3 (as c f32)) 15.0) 0.0 1.0)))
(check (= (mix 1 2.0 3 4.0 5) 0.0))
(fn main [] i32 0)
"#,
    );
}

// ---- Group 6: >=1000-case differential fuzz vs the C oracle ----------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Random u32 expression. Plain (trapping) ops are included on purpose:
/// the oracle then dies by signal and the native side must report a trap
/// exit code instead of a value.
fn gen_expr(rng: &mut Rng, depth: u32) -> String {
    if depth == 0 || rng.below(4) == 0 {
        return match rng.below(5) {
            0 => format!("(as {} u32)", rng.below(10)),
            1 => "a".to_string(),
            2 => "b".to_string(),
            3 => "c".to_string(),
            _ => format!("(as {} u32)", rng.below(256)),
        };
    }
    let x = gen_expr(rng, depth - 1);
    let y = gen_expr(rng, depth - 1);
    match rng.below(13) {
        0 => format!("(+ {} {})", x, y),
        1 => format!("(+% {} {})", x, y),
        2 => format!("(* {} {})", x, y),
        3 => format!("(*% {} {})", x, y),
        4 => format!("(- {} {})", x, y),
        5 => format!("(and {} {})", x, y),
        6 => format!("(or {} {})", x, y),
        7 => format!("(xor {} {})", x, y),
        8 => format!("(shl {} (as {} u32))", x, rng.below(5)),
        9 => format!("(lsr {} (as {} u32))", x, rng.below(5)),
        10 => format!("(/ {} (+% {} (as 1 u32)))", x, y),
        11 => format!("(if (< {} {}) (as 1 u32) (as 0 u32))", x, y),
        _ => format!("(if (= {} {}) (as 7 u32) (as 0 u32))", x, y),
    }
}

/// C-oracle status via direct emit+cc (unlike `larp run`, which maps
/// signal deaths to exit 1, so traps stay distinguishable here).
fn c_status_direct(src: &str) -> Result<i32, String> {
    let srcp = tmp("src", "lrp");
    let cpath = tmp("prog", "c");
    let exe = tmp("cexe", "");
    std::fs::write(&srcp, src).unwrap();
    let o = larp().arg("emit-c").arg(&srcp).output().unwrap();
    if o.status.code() != Some(0) {
        let _ = std::fs::remove_file(&srcp);
        return Err(text(&o));
    }
    std::fs::write(&cpath, &o.stdout).unwrap();
    let cc = Command::new("cc")
        .args(["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
        .arg(&cpath)
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&srcp);
    let _ = std::fs::remove_file(&cpath);
    if cc.status.code() != Some(0) {
        return Err(text(&cc));
    }
    let o = Command::new(&exe).output().unwrap();
    let s = status_code(&o);
    let _ = std::fs::remove_file(&exe);
    Ok(s)
}

fn fuzz_one(seed: u64) -> Result<(), String> {
    let mut rng = Rng(seed);
    let (av, bv, cv) = (rng.below(21), rng.below(21), rng.below(21));
    let e = gen_expr(&mut rng, 3);
    let src = format!(
        "(fn main [] i32 (let [a (as {} u32) b (as {} u32) c (as {} u32)] (as (and {} (as 255 u32)) i32)))\n",
        av, bv, cv, e
    );
    let cc = match c_status_direct(&src) {
        Ok(cc) => cc,
        Err(ctxt) => {
            return Err(format!("oracle rejected generated program (seed {}):\n{}\n{}", seed, src, ctxt));
        }
    };
    let (binp, _) = build_native(&src, &[]);
    let nc = exec_bin(&binp);
    let _ = std::fs::remove_file(&binp);
    if cc < 0 {
        // Oracle aborted (trap): native must report a trap exit code.
        if ![101, 102, 103].contains(&nc) {
            return Err(format!(
                "seed {}: oracle trapped (signal {}), native exited {}:\n{}",
                seed, cc, nc, src
            ));
        }
    } else if nc != cc {
        return Err(format!(
            "seed {}: C exit {} != native exit {}:\n{}",
            seed, cc, nc, src
        ));
    }
    Ok(())
}

#[test]
fn fuzz_differential_1000() {
    let total: u64 = 1200;
    let threads: u64 = 4;
    let chunk = total / threads;
    let mut handles = Vec::new();
    for t in 0..threads {
        let first = t * chunk + 1;
        handles.push(std::thread::spawn(move || {
            let mut errs = Vec::new();
            for i in 0..chunk {
                let seed = 0x9E3779B97F4A7C15u64.wrapping_mul(first + i) | 1;
                if let Err(e) = fuzz_one(seed) {
                    errs.push(e);
                    if errs.len() >= 3 {
                        break;
                    }
                }
            }
            errs
        }));
    }
    let mut all = Vec::new();
    for h in handles {
        all.extend(h.join().unwrap());
    }
    assert!(all.is_empty(), "{} fuzz failures:\n{}", all.len(), all.join("\n---\n"));
}
