//! M6 mandatory acceptance tests: the standard library dogfood.
//!
//! Covers the lib contracts end to end, in all four execution
//! modes (native `--opt`, native `--no-opt`, emit-C via
//! `larp run`, plus a linux-arm64 build-only check):
//!   * core Reader/Writer endian round-trips and raw bytes
//!   * Err codes (Eof 1 / Invalid 2 / Full 3 / Io 4 / Oob 5 /
//!     Stale 6) reported as values, never traps
//!   * wr-bytes/rd-bytes/rd-skip/rd-seek/remaining + subslice
//!   * arena bump allocation + aliasing through subslices
//!   * define-pool puts/gets/frees with generational handles
//!   * sim clock, SplitMix64 determinism + exact first draw,
//!     SimFs store/commit/reader/writer round-trip
//!   * sys_linux real file write/read, bad-path Io error,
//!     clock monotonicity, getrandom
//!   * slice-literal escape regression (sum payload + direct
//!     return must not dangle in any backend)
//!   * `larp xray` over an importing program
//!   * examples/core_demo.lrp: rc 0, exact stdout, < 8KB ELF

use std::io::Write;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmp(tag: &str, ext: &str) -> std::path::PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!("larp-m6-{}-{}-{}.{}", std::process::id(), n, tag, ext))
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
    let mut f = std::fs::File::create(&p).unwrap();
    f.write_all(src.as_bytes()).unwrap();
    p
}

fn exec_bin(path: &std::path::Path) -> (i32, String) {
    let o = Command::new(path).output().unwrap();
    (status_code(&o), String::from_utf8_lossy(&o.stdout).to_string())
}

fn manifest() -> String {
    env!("CARGO_MANIFEST_DIR").to_string()
}

fn imp(rel: &str) -> String {
    format!("(import \"{}/{}\")\n", manifest(), rel)
}

/// Build `srcp` natively with `extra` flags; returns (bin, bytes).
fn build_native_path(srcp: &std::path::Path, extra: &[&str]) -> (std::path::PathBuf, Vec<u8>) {
    let binp = tmp("bin", "");
    let mut cmd = larp();
    cmd.arg("build");
    for a in extra {
        cmd.arg(a);
    }
    cmd.arg(srcp).arg("-o").arg(&binp);
    let o = cmd.output().unwrap();
    assert_eq!(o.status.code(), Some(0), "native build failed {}:\n{}", srcp.display(), text(&o));
    let bytes = std::fs::read(&binp).unwrap();
    (binp, bytes)
}

/// Full mode matrix for one source text: check ok, native
/// opt/no-opt, emit-C run, arm64 build. Every mode must exit
/// with `want`.
fn run_modes(src: &str, want: i32) {
    let srcp = write_src(src);
    let o = larp().arg("check").arg(&srcp).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "check failed:\n{}", text(&o));
    assert!(
        String::from_utf8_lossy(&o.stdout).starts_with("ok"),
        "check output not ok:\n{}",
        text(&o)
    );
    let (b1, _) = build_native_path(&srcp, &[]);
    let (c1, _) = exec_bin(&b1);
    let _ = std::fs::remove_file(&b1);
    assert_eq!(c1, want, "native --opt mismatch:\n{}", src);
    let (b2, _) = build_native_path(&srcp, &["--no-opt"]);
    let (c2, _) = exec_bin(&b2);
    let _ = std::fs::remove_file(&b2);
    assert_eq!(c2, want, "native --no-opt mismatch:\n{}", src);
    let o = larp().arg("run").arg(&srcp).output().unwrap();
    assert_eq!(status_code(&o), want, "emit-C mismatch:\n{}", text(&o));
    let binp = tmp("a64", "");
    let o = larp()
        .arg("build")
        .arg(&srcp)
        .arg("-o")
        .arg(&binp)
        .arg("--target")
        .arg("linux-arm64")
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&binp);
    assert_eq!(o.status.code(), Some(0), "arm64 build failed:\n{}", text(&o));
    let _ = std::fs::remove_file(&srcp);
}

fn zero_buf(n: usize) -> String {
    let z: Vec<&str> = (0..n).map(|_| "(as 0 u8)").collect();
    format!("[{}]", z.join(" "))
}

/// `(slice [(as B u8) ...])` literal source for raw bytes.
fn slice_lit(bytes: &[u8]) -> String {
    let parts: Vec<String> = bytes.iter().map(|b| format!("(as {} u8)", b)).collect();
    format!("(slice [{}])", parts.join(" "))
}

// ---------------------------------------------------------------------------
// core: endian round-trips + raw byte layout
// ---------------------------------------------------------------------------

#[test]
fn core_endian_roundtrip() {
    let src = format!(
        r#"{IMP}
(fn main [] i32
  (let [st (as 0 i32) buf {BUF16}]
    (do
      (let [w (Writer (slice buf) 0)]
        (do (match (wr-u16le ~w (as 4660 u16)) (ok n (unless (= n 2) (set st 1))) (err e (set st 2)))
            (match (wr-u16be ~w (as 4660 u16)) (ok n (unless (= n 2) (set st 3))) (err e (set st 4)))
            (match (wr-u32le ~w (as 305419896 u32)) (ok n (unless (= n 4) (set st 5))) (err e (set st 6)))
            (match (wr-u32be ~w (as 305419896 u32)) (ok n (unless (= n 4) (set st 7))) (err e (set st 8)))))
      (when (!= (buf 0) 52) (set st 9))
      (when (!= (buf 1) 18) (set st 10))
      (when (!= (buf 2) 18) (set st 11))
      (when (!= (buf 3) 52) (set st 12))
      (when (!= (buf 4) 120) (set st 13))
      (when (!= (buf 5) 86) (set st 14))
      (when (!= (buf 6) 52) (set st 15))
      (when (!= (buf 7) 18) (set st 16))
      (when (!= (buf 8) 18) (set st 17))
      (when (!= (buf 9) 52) (set st 18))
      (when (!= (buf 10) 86) (set st 19))
      (when (!= (buf 11) 120) (set st 20))
      (let [r (Reader (slice buf) 0)]
        (do (match (rd-u16le ~r) (ok v (unless (= v 4660) (set st 21))) (err e (set st 22)))
            (match (rd-u16be ~r) (ok v (unless (= v 4660) (set st 23))) (err e (set st 24)))
            (match (rd-u32le ~r) (ok v (unless (= v 305419896) (set st 25))) (err e (set st 26)))
            (match (rd-u32be ~r) (ok v (unless (= v 305419896) (set st 27))) (err e (set st 28)))))
      (if (= st 0) 40 st))))
"#,
        IMP = imp("lib/core.lrp"),
        BUF16 = zero_buf(16)
    );
    run_modes(&src, 40);
}

// ---------------------------------------------------------------------------
// core: Err codes are values (1 Eof, 2 Invalid, 3 Full, 5 Oob)
// ---------------------------------------------------------------------------

#[test]
fn core_error_codes() {
    let src = format!(
        r#"{IMP}
(fn main [] i32
  (let [st (as 0 i32) buf {BUF4}]
    (do
      (let [r (Reader (slice buf) 0)]
        (do (match (rd-seek ~r 5) (ok v (set st 1)) (err e (unless (= (err-code e) 5) (set st 2))))
            (match (rd-seek ~r 4) (ok v (unless (= v 4) (set st 3))) (err e (set st 4)))
            (match (rd-byte ~r) (ok v (set st 5)) (err e (unless (= (err-code e) 1) (set st 6))))))
      (match (hex-val (as 103 u8)) (ok v (set st 7)) (err e (unless (= (err-code e) 2) (set st 8))))
      (let [w (Writer (slice buf) 0)]
        (do (match (wr-byte ~w (as 1 u8)) (ok n (unless (= n 1) (set st 9))) (err e (set st 10)))
            (match (wr-byte ~w (as 2 u8)) (ok n () ) (err e (set st 11)))
            (match (wr-byte ~w (as 3 u8)) (ok n () ) (err e (fail-code e)))
            (match (wr-byte ~w (as 4 u8)) (ok n () ) (err e (fail-code e)))
            (match (wr-byte ~w (as 5 u8)) (ok n (set st 12)) (err e (unless (= (err-code e) 3) (set st 13))))
            (match (wr-u16le ~w (as 1 u16)) (ok n (set st 14)) (err e (unless (= (err-code e) 3) (set st 15))))))
      (if (= st 0) 40 st))))
"#,
        IMP = imp("lib/core.lrp"),
        BUF4 = zero_buf(4)
    );
    // `fail-code` placeholder replaced below: helper attr not needed;
    // the two middle wr-byte matches use plain ok arms instead.
    let src = src.replace("(fail-code e)", "(unless (= (err-code e) 3) (set st 16))");
    run_modes(&src, 40);
}

// ---------------------------------------------------------------------------
// core: wr-bytes / rd-bytes / skip / seek / remaining / subslice
// ---------------------------------------------------------------------------

#[test]
fn core_bytes_cursor() {
    let src = format!(
        r#"{IMP}
(fn main [] i32
  (let [st (as 0 i32) buf {BUF4}]
    (do
      (let [w (Writer (slice buf) 0)]
        (do (match (wr-bytes ~w (slice [(as 97 u8) (as 98 u8) (as 99 u8) (as 100 u8)]))
              (ok n (unless (= n 4) (set st 1))) (err e (set st 2)))
            (unless (= (wr-remaining w) 0) (set st 3))))
      (let [r (Reader (slice buf) 0)]
        (do (match (rd-skip ~r 1) (ok n () ) (err e (set st 4)))
            (unless (= (rd-remaining r) 3) (set st 5))
            (match (rd-bytes ~r 2)
              (ok s (do (when (!= (s 0) 98) (set st 6)) (when (!= (s 1) 99) (set st 7))))
              (err e (set st 8)))
            (match (rd-byte ~r) (ok b (unless (= b 100) (set st 9))) (err e (set st 10)))
            (match (rd-byte ~r) (ok b (set st 11)) (err e (unless (= (err-code e) 1) (set st 12))))))
      (let [sub (subslice (slice buf) 1 2)]
        (do (unless (= (len sub) 2) (set st 13))
            (when (!= (sub 0) 98) (set st 14))
            (when (!= (sub 1) 99) (set st 15))))
      (if (= st 0) 40 st))))
"#,
        IMP = imp("lib/core.lrp"),
        BUF4 = zero_buf(4)
    );
    run_modes(&src, 40);
}

// ---------------------------------------------------------------------------
// core: arena bump allocation, bounds, aliasing through subslices
// ---------------------------------------------------------------------------

#[test]
fn core_arena() {
    let src = format!(
        r#"{IMP}
(fn main [] i32
  (let [st (as 0 i32) buf {BUF8} a (arena-new (slice buf))]
    (do
      (match (arena-alloc ~a 3)
        (ok s (do (set (s 0) (as 65 u8)) (set (s 1) (as 66 u8)) (set (s 2) (as 67 u8))))
        (err e (set st 1)))
      (unless (= (arena-used a) 3) (set st 2))
      (unless (= (arena-left a) 5) (set st 3))
      (match (arena-alloc ~a 6) (ok s (set st 4)) (err e (unless (= (err-code e) 3) (set st 5))))
      (when (!= (buf 0) 65) (set st 6))
      (when (!= (buf 1) 66) (set st 7))
      (when (!= (buf 2) 67) (set st 8))
      (if (= st 0) 40 st))))
"#,
        IMP = imp("lib/core.lrp"),
        BUF8 = zero_buf(8)
    );
    run_modes(&src, 40);
}

// ---------------------------------------------------------------------------
// core: define-pool generational handles (put/get/free/stale/full)
// ---------------------------------------------------------------------------

#[test]
fn core_define_pool() {
    let src = format!(
        r#"{IMP}
(define-pool P H C u32 4 p-new p-put p-get p-free)
(fn main [] i32
  (let [st (as 0 i32) cells (soa 4 C) p (p-new) h1 (H 0 0 0) h2 (H 0 0 0) h3 (H 0 0 0)]
    (do
      (match (p-put ~p ~cells 77) (ok h (set h1 h)) (err e (set st 1)))
      (match (p-get p cells h1) (ok v (unless (= v 77) (set st 2))) (err e (set st 3)))
      (match (p-put ~p ~cells 88) (ok h (set h2 h)) (err e (set st 4)))
      (match (p-get p cells h2) (ok v (unless (= v 88) (set st 5))) (err e (set st 6)))
      (match (p-free p ~cells h1) (ok n ()) (err e (set st 7)))
      (match (p-get p cells h1) (ok v (set st 8)) (err e (unless (= (err-code e) 6) (set st 9))))
      (match (p-put ~p ~cells 99) (ok h (set h3 h)) (err e (set st 10)))
      (match (p-get p cells h3) (ok v (unless (= v 99) (set st 11))) (err e (set st 12)))
      (match (p-get p cells h1) (ok v (set st 13)) (err e (unless (= (err-code e) 6) (set st 14))))
      (match (p-put ~p ~cells 55) (ok h (set h1 h)) (err e (set st 15)))
      (match (p-put ~p ~cells 66) (ok h (set h1 h)) (err e (set st 16)))
      (match (p-get p cells h1) (ok v (unless (= v 66) (set st 17))) (err e (set st 18)))
      (match (p-put ~p ~cells 77) (ok h (set st 19)) (err e (unless (= (err-code e) 3) (set st 20))))
      (if (= st 0) 40 st))))
"#,
        IMP = imp("lib/core.lrp")
    );
    run_modes(&src, 40);
}

// ---------------------------------------------------------------------------
// sim: clock, SplitMix64 (exact first draw, determinism, range),
//      SimFs reader/writer round-trip
// ---------------------------------------------------------------------------

#[test]
fn sim_contracts() {
    let src = format!(
        r#"{CORE}{SIM}
(fn main [] i32
  (let [st (as 0 i32)]
    (do
      (with [clk (sim-clk-new)] (sim-clk-advance ~clk 5) (sim-clk-advance ~clk 7) (unless (= (sim-clk-now clk) 12) (set st 1)))
      (let [r0 (sim-rng-new 0)]
        (unless (= (sim-rng-next ~r0) (+ (shl (as 3793791033 u64) 32) (as 2065550767 u64))) (set st 2)))
      (let [ra (sim-rng-new 42) rb (sim-rng-new 42) eq (as 1 i32)]
        (do (for i 20 (when (= eq 1) (unless (= (sim-rng-next ~ra) (sim-rng-next ~rb)) (set eq 0))))
            (unless (= eq 1) (set st 3))))
      (let [r1 (sim-rng-new 42) r2 (sim-rng-new 43)]
        (when (= (sim-rng-next ~r1) (sim-rng-next ~r2)) (set st 4)))
      (let [rb2 (sim-rng-new 7)]
        (for i 10 (when (>= (sim-rng-below ~rb2 10) 10) (set st 5))))
      (let [fbuf {BUF8} f (sim-fs-new (slice fbuf))]
        (do (let [w (sim-writer ~f)]
              (do (match (wr-u32be ~w (as 305419896 u32)) (ok n () ) (err e (set st 6)))
                  (sim-fs-commit ~f w)))
            (let [r (sim-reader f)]
              (match (rd-u32be ~r) (ok v (unless (= v 305419896) (set st 7))) (err e (set st 8))))
            (match (sim-fs-store ~f (slice [(as 120 u8) (as 121 u8)])) (ok n (unless (= n 2) (set st 9))) (err e (set st 10)))
            (let [b (sim-fs-bytes f)]
              (do (unless (= (len b) 2) (set st 11))
                  (when (!= (b 0) 120) (set st 12))
                  (when (!= (b 1) 121) (set st 13))))))
      (if (= st 0) 40 st))))
"#,
        CORE = imp("lib/core.lrp"),
        SIM = imp("lib/sim.lrp"),
        BUF8 = zero_buf(8)
    );
    run_modes(&src, 40);
}

// ---------------------------------------------------------------------------
// sys_linux: real file write/read round-trip + bad-path Io error
// ---------------------------------------------------------------------------

#[test]
fn sys_linux_file() {
    let path = tmp("m6file", "txt");
    let path_lit = slice_lit(path.to_string_lossy().as_bytes());
    let bad_lit = slice_lit(b"/nonexistent-xyzzy-dir-12345/f");
    let src = format!(
        r#"{CORE}{SYS}
(fn main [] i32
  (let [s (Sys 0) st (as 0 i32) path {PATH} rbuf {BUF8}]
    (do
      (match (sys-open ~s path 577 420)
        (ok fd (do
          (match (sys-write ~s fd (slice [(as 104 u8) (as 101 u8) (as 108 u8) (as 108 u8) (as 111 u8)]))
            (ok n (unless (= n 5) (set st 1))) (err e (set st 2)))
          (match (sys-close ~s fd) (ok n () ) (err e (set st 3)))
          (match (sys-open ~s path 0 0)
            (ok fd2 (do
              (match (sys-read ~s fd2 (slice rbuf))
                (ok n (do (unless (= n 5) (set st 4))
                          (when (!= (rbuf 0) 104) (set st 5))
                          (when (!= (rbuf 4) 111) (set st 6))))
                (err e (set st 7)))
              (match (sys-close ~s fd2) (ok n () ) (err e (set st 8)))))
            (err e (set st 9)))))
        (err e (set st 10)))
      (match (sys-open ~s {BAD} 0 0) (ok fd (set st 11)) (err e (unless (= (err-code e) 4) (set st 12))))
      (match (sys-stdout-write ~s (slice [(as 120 u8)])) (ok n (unless (= n 1) (set st 13))) (err e (set st 14)))
      (if (= st 0) 40 st))))
"#,
        CORE = imp("lib/core.lrp"),
        SYS = imp("lib/sys_linux.lrp"),
        PATH = path_lit,
        BAD = bad_lit,
        BUF8 = zero_buf(8)
    );
    run_modes(&src, 40);
    let _ = std::fs::remove_file(&path);
}

// ---------------------------------------------------------------------------
// sys_linux: monotonic clock reads + getrandom draw
// ---------------------------------------------------------------------------

#[test]
fn sys_linux_clock_rand() {
    let src = format!(
        r#"{CORE}{SYS}
(fn main [] i32
  (let [s (Sys 0) st (as 0 i32)]
    (do
      (match (sys-clock-ms ~s)
        (ok t1 (match (sys-clock-ms ~s)
                 (ok t2 (unless (>= t2 t1) (set st 1)))
                 (err e (set st 2))))
        (err e (set st 3)))
      (match (sys-rand-u64 ~s) (ok v () ) (err e (set st 4)))
      (if (= st 0) 40 st))))
"#,
        CORE = imp("lib/core.lrp"),
        SYS = imp("lib/sys_linux.lrp")
    );
    run_modes(&src, 40);
}

// ---------------------------------------------------------------------------
// Regression: slice literals escaping their frame must not dangle
// (sum payload and direct return), in every backend.
// ---------------------------------------------------------------------------

#[test]
fn slice_literal_escape() {
    let src = r#"
(type Err (code u32))
(fn mkslice [] ([u8] | Err) (ok (slice [(as 7 u8) (as 8 u8)])))
(fn mkdirect [] [u8] (slice [(as 9 u8) (as 10 u8)]))
(fn churn [(n i32)] i32 (if (= n 0) 0 (+ n (churn (- n 1)))))
(fn main [] i32
  (match (mkslice)
    (ok s (let [d (mkdirect)]
            (do (churn 50)
                (if (= (+ (as (s 0) i32) (as (s 1) i32)) 15)
                    (if (= (+ (as (d 0) i32) (as (d 1) i32)) 19) 40 41)
                    42))))
    (err e 43)))
"#;
    run_modes(src, 40);
}

// ---------------------------------------------------------------------------
// Regression: subslice computed in a callee must keep its len
// (gen_slice's offset math once clobbered a register-resident len
// operand on x86-64, producing len == off under --no-opt).
// ---------------------------------------------------------------------------

#[test]
fn subslice_in_callee() {
    let src = format!(
        r#"{IMP}
(fn sub2 [(s [u8])] [u8] (subslice s 0 2))
(fn sub4 [(s [u8])] [u8] (subslice s 1 2))
(fn main [] i32
  (let [buf [(as 0 u8) (as 1 u8) (as 2 u8) (as 3 u8)] st (as 0 i32)]
    (do (let [b (sub2 (slice buf))]
          (do (unless (= (len b) 2) (set st 1))
              (when (!= (b 0) 0) (set st 2))
              (when (!= (b 1) 1) (set st 3))))
        (let [c (sub4 (slice buf))]
          (do (unless (= (len c) 2) (set st 4))
              (when (!= (c 0) 1) (set st 5))
              (when (!= (c 1) 2) (set st 6))))
        (if (= st 0) 40 st))))
"#,
        IMP = imp("lib/core.lrp")
    );
    run_modes(&src, 40);
}

// ---------------------------------------------------------------------------
// Regression: `larp xray` resolves imports (used to E010 on Sys)
// ---------------------------------------------------------------------------

#[test]
fn xray_resolves_imports() {
    let src = format!(
        "{}{}",
        imp("lib/core.lrp"),
        "(fn main [] i32 40)\n"
    );
    let srcp = write_src(&src);
    let o = larp().arg("xray").arg(&srcp).output().unwrap();
    let _ = std::fs::remove_file(&srcp);
    assert_eq!(o.status.code(), Some(0), "xray failed:\n{}", text(&o));
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(out.contains("elf_bytes="), "xray missing elf_bytes:\n{}", out);
    assert!(out.contains("fn=main"), "xray missing main:\n{}", out);
}

// ---------------------------------------------------------------------------
// Demo: examples/core_demo.lrp in place — rc 0, exact stdout,
// freestanding ELF under the 8KB budget, arm64 + emit-C too.
// ---------------------------------------------------------------------------

#[test]
fn demo_end_to_end() {
    let demo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/core_demo.lrp");
    let (bin, bytes) = build_native_path(&demo, &[]);
    let (code, stdout) = exec_bin(&bin);
    let _ = std::fs::remove_file(&bin);
    assert_eq!(code, 0, "demo exit code");
    assert_eq!(stdout, "core_demo ok\n", "demo stdout");
    assert!(bytes.len() < 8192, "demo ELF {} bytes exceeds 8KB budget", bytes.len());

    let binp = tmp("a64", "");
    let o = larp()
        .arg("build")
        .arg(&demo)
        .arg("-o")
        .arg(&binp)
        .arg("--target")
        .arg("linux-arm64")
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&binp);
    assert_eq!(o.status.code(), Some(0), "demo arm64 build failed:\n{}", text(&o));

    let o = larp().arg("run").arg(&demo).output().unwrap();
    assert_eq!(status_code(&o), 0, "demo emit-C failed:\n{}", text(&o));
    assert_eq!(String::from_utf8_lossy(&o.stdout), "core_demo ok\n", "demo emit-C stdout");
}

// ---------------------------------------------------------------------------
// M6.1: slice-escape soundness (E025) + .rodata constant slices.
// A slice of a named local fixed array (or of a constant array,
// whose header is a frame temp) is second-class: returning it or
// storing it where it outlives the frame is E025. Constant slice
// literals that stay local live in .rodata with a stack header —
// no heap allocation, no loop leak, freestanding-safe.
// ---------------------------------------------------------------------------

fn check_rejected(src: &str, code: &str) {
    let srcp = write_src(src);
    let o = larp().arg("check").arg(&srcp).output().unwrap();
    let _ = std::fs::remove_file(&srcp);
    assert_ne!(o.status.code(), Some(0), "rejected program accepted:\n{}\n{}", text(&o), src);
    let both = format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(both.contains(code), "expected {} in:\n{}", code, both);
}

#[test]
fn escape_local_slice_rejected() {
    // Returning a slice of a named local fixed array: the backing
    // store dies with the frame.
    check_rejected(
        r#"
(fn bad [] [i32]
  (let [a [(as 3 i32) (as 4 i32)]]
    (slice a)))
(fn main [] i32 (as (len (bad)) i32))
"#,
        "E025",
    );
    // Storing it into a returned aggregate escapes the same way.
    check_rejected(
        r#"
(type Wrap (data [i32]))
(fn bad [] Wrap
  (let [a [(as 3 i32) (as 4 i32)]]
    (Wrap (slice a))))
(fn main [] i32 (as (len (get (bad) data)) i32))
"#,
        "E025",
    );
    // Mutating a constant-array slice writes into .rodata.
    check_rejected(
        r#"
(fn main [] i32
  (let [s (slice [(as 7 i32) (as 8 i32)])]
    (do (set (s 0) 9)
        (s 0))))
"#,
        "E025",
    );
}

#[test]
fn rodata_const_slice_loop() {
    // (slice [7 8]) plus a subslice inside a 100k loop: correct in
    // every mode, and the constant bytes are in the ELF image.
    let src = r#"
(fn main [] i32
  (let [acc (as 0 i32)]
    (do
      (for i 100000
        (do
          (let [s (slice [(as 7 i32) (as 8 i32)])]
            (set acc (+ acc (s 0))))
          (set acc (+ acc ((subslice [(as 7 i32) (as 8 i32)] 1 1) 0)))))
      (if (= acc 1500000) 40 99))))
"#;
    run_modes(src, 40);
    let srcp = write_src(src);
    let (binp, bytes) = build_native_path(&srcp, &[]);
    assert!(
        bytes.windows(8).any(|w| w == [7, 0, 0, 0, 8, 0, 0, 0]),
        "constant slice bytes missing from ELF rodata"
    );
    let _ = std::fs::remove_file(&binp);
    let _ = std::fs::remove_file(&srcp);
}

#[test]
fn rodata_const_slice_no_growth() {
    // 20M iterations constructing `(slice [7 8])`: under the old
    // hidden-Alloc lowering this bump-allocated ~320MB. Peak RSS
    // must stay flat (the data is .rodata; the header is a stack
    // temp rewritten in place).
    let src = r#"
(fn main [] i32
  (let [acc (as 0 i64)]
    (do
      (for i 20000000
        (let [s (slice [(as 7 i32) (as 8 i32)])]
          (set acc (+ acc (as (s 0) i64)))))
      (if (= acc 140000000) 40 99))))
"#;
    let srcp = write_src(src);
    let (binp, _) = build_native_path(&srcp, &[]);
    let mut child = Command::new(&binp).spawn().unwrap();
    let mut peak_kib: u64 = 0;
    loop {
        if let Ok(st) = std::fs::read_to_string(format!("/proc/{}/status", child.id())) {
            for line in st.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    let num = rest.trim().trim_end_matches("kB").trim();
                    if let Ok(k) = num.parse::<u64>() {
                        peak_kib = peak_kib.max(k);
                    }
                }
            }
        }
        match child.try_wait().unwrap() {
            Some(st) => {
                assert_eq!(st.code(), Some(40), "loop program result wrong");
                break;
            }
            None => std::thread::sleep(std::time::Duration::from_millis(1)),
        }
    }
    assert!(
        peak_kib < 32 * 1024,
        "peak RSS {} KiB over 20M const-slice iterations suggests heap growth",
        peak_kib
    );
    let _ = std::fs::remove_file(&binp);
    let _ = std::fs::remove_file(&srcp);
}

#[test]
fn rodata_const_slice_freestanding() {
    // No allocator is linked in freestanding mode: constant slices
    // must not reference the allocation stub at all.
    let src = r#"
(fn kernel [] i32
  (let [acc (as 0 i32)]
    (do
      (for i 100000
        (do
          (let [s (slice [(as 7 i32) (as 8 i32)])]
            (set acc (+ acc (s 0))))
          (set acc (+ acc ((subslice [(as 7 i32) (as 8 i32)] 1 1) 0)))))
      (if (= acc 1500000) 40 99))))
"#;
    let srcp = write_src(src);
    for extra in [&["--opt"][..], &["--no-opt"][..]] {
        let mut args: Vec<&str> = extra.to_vec();
        args.push("--freestanding");
        let (binp, _) = build_native_path(&srcp, &args);
        let (code, _) = exec_bin(&binp);
        assert_eq!(code, 40, "freestanding {:?} mismatch", extra);
        let _ = std::fs::remove_file(&binp);
    }
    let _ = std::fs::remove_file(&srcp);
}
