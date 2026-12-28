//! M7 tests: zero-alloc `.rodata` slice returns (Part 3), the
//! portable CI programs under `examples/ci/` (Part 1), and the two
//! pre-existing backend bugs those programs exposed while being
//! written: stack-passed float parameters homed in XMM registers
//! by regalloc (prologue stored them via the GPR word path), and
//! inverted f32<->f64 conversion direction in `gen_cast` on both
//! x86-64 (prefix by target instead of source) and AArch64
//! (fcvt arms swapped).

use std::io::Write;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmp(tag: &str, ext: &str) -> std::path::PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!("larp-m7-{}-{}-{}.{}", std::process::id(), n, tag, ext))
}

fn larp() -> Command {
    Command::new(env!("CARGO_BIN_EXE_larp"))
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

fn manifest() -> String {
    env!("CARGO_MANIFEST_DIR").to_string()
}

/// Build srcp with `larp build extra...`, return (bin path, bytes).
/// Panics with compiler output on failure.
fn build(srcp: &std::path::Path, extra: &[&str]) -> (std::path::PathBuf, Vec<u8>) {
    let binp = tmp("bin", "");
    let mut cmd = larp();
    cmd.arg("build").arg(srcp).arg("-o").arg(&binp);
    for a in extra {
        cmd.arg(a);
    }
    let o = cmd.output().unwrap();
    assert!(
        o.status.success(),
        "build failed for {:?} {:?}:\nstdout:\n{}\nstderr:\n{}",
        srcp,
        extra,
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    let bytes = std::fs::read(&binp).unwrap();
    (binp, bytes)
}

fn run_bin(path: &std::path::Path) -> i32 {
    let o = Command::new(path).output().unwrap();
    status_code(&o)
}

/// Build `src` natively in both modes and assert the exit code.
fn assert_runs(src: &str, expect: i32) {
    let srcp = write_src(src);
    for mode in ["--opt", "--no-opt"] {
        let (binp, _) = build(&srcp, &[mode]);
        let rc = run_bin(&binp);
        assert_eq!(rc, expect, "{} mode for source:\n{}", mode, src);
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn host_native() -> bool {
    true
}
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn host_native() -> bool {
    false
}

/// Part 3: returning a constant slice must not emit the heap
/// alloc stub (mmap on SysV, VirtualAlloc import on Win64).
#[test]
fn rodata_slice_return_zero_alloc() {
    let src = "(fn get-s [] [i32] (slice [(as 7 i32) (as 8 i32)]))\n\
               (fn main [] i32 (let [s (get-s)] (+ (s 0) (s 1))))\n";
    let srcp = write_src(src);
    for mode in ["--opt", "--no-opt"] {
        let (binp, bytes) = build(&srcp, &[mode]);
        assert_eq!(run_bin(&binp), 15, "{} mode", mode);
        // SysV alloc stub signature: mov rax, 9 (SYS_mmap); syscall.
        let sig: &[u8] = &[0x48, 0xC7, 0xC0, 0x09, 0x00, 0x00, 0x00, 0x0F, 0x05];
        assert!(
            !bytes.windows(sig.len()).any(|w| w == sig),
            "{} mode: mmap alloc stub present in rodata-slice ELF",
            mode
        );
    }
    // Windows: no VirtualAlloc import either.
    let (_, pe) = build(&srcp, &["--target", "win-x64", "--opt"]);
    assert!(
        !pe.windows(12).any(|w| w == b"VirtualAlloc"),
        "win-x64: VirtualAlloc import present for rodata-slice return"
    );
    // Positive control: an allocating program DOES carry the stub,
    // proving the signature scan above is meaningful.
    let alloc_src = "(type cell (v i64))\n\
                     (fn main [] i32 (let [n (as 4 u32) t (soa n cell)] \
                     (do (set (get (t 2) v) (as 9 i64)) (as (get (t 2) v) i32))))\n";
    let ap = write_src(alloc_src);
    let (_, ab) = build(&ap, &["--opt"]);
    let sig: &[u8] = &[0x48, 0xC7, 0xC0, 0x09, 0x00, 0x00, 0x00, 0x0F, 0x05];
    assert!(
        ab.windows(sig.len()).any(|w| w == sig),
        "control: allocating program must contain the mmap stub"
    );
}

/// Part 1: every examples/ci/*.lrp executes with the expected
/// exit code on the host (linux-x64), in both opt modes.
#[test]
fn ci_programs_execute_on_host() {
    if !host_native() {
        return;
    }
    let dir = std::path::Path::new(&manifest()).join("examples/ci");
    let ok_programs = ["exit0", "fib20", "soa_step", "fence_ok", "alloc_ok", "wide_abi"];
    let trap_programs = ["trap_ovf", "trap_div0"];
    for name in ok_programs {
        let srcp = dir.join(format!("{}.lrp", name));
        for mode in ["--opt", "--no-opt"] {
            let (binp, _) = build(&srcp, &[mode]);
            assert_eq!(run_bin(&binp), 0, "{} {} must exit 0", name, mode);
        }
    }
    for name in trap_programs {
        let srcp = dir.join(format!("{}.lrp", name));
        for mode in ["--opt", "--no-opt"] {
            let (binp, _) = build(&srcp, &[mode]);
            let rc = run_bin(&binp);
            assert!(rc != 0, "{} {} must trap (non-zero), got {}", name, mode, rc);
        }
    }
}

/// Part 1: the CI programs cross-build for all five targets
/// (build-only here; native execution is covered by GHA jobs).
#[test]
fn ci_programs_cross_build_all_targets() {
    let dir = std::path::Path::new(&manifest()).join("examples/ci");
    for name in ["exit0", "alloc_ok", "wide_abi"] {
        let srcp = dir.join(format!("{}.lrp", name));
        for tgt in ["linux-x64", "linux-arm64", "win-x64", "win-arm64", "mac-arm64"] {
            let (_, bytes) = build(&srcp, &["--target", tgt, "--opt"]);
            assert!(!bytes.is_empty(), "{} {} produced no output", name, tgt);
        }
    }
}

/// Regression: >8 float params are stack-passed on SysV but may be
/// homed in XMM registers by regalloc; the prologue must load them
/// into the register home (previously stored via the GPR path, so
/// reads hit garbage — masked in --no-opt by the caller leaving
/// values in xmm8+).
#[test]
fn wide_float_params_opt() {
    // 11 x f64 params (3 stack-passed), left-deep sum == 5.5.
    let src11 = "(fn wide [(f1 f64) (f2 f64) (f3 f64) (f4 f64) (f5 f64) (f6 f64) \
                 (f7 f64) (f8 f64) (f9 f64) (f10 f64) (f11 f64)] i32 \
                 (if (= (+ (+ (+ (+ (+ (+ (+ (+ (+ (+ f1 f2) f3) f4) f5) f6) f7) f8) f9) f10) f11) \
                 (as 5.5 f64)) 0 2))\n\
                 (fn main [] i32 (wide 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5))\n";
    assert_runs(src11, 0);
    // 12 x f32 params summed in f32 == 6.0.
    let srcf32 = "(fn wide [(f1 f32) (f2 f32) (f3 f32) (f4 f32) (f5 f32) (f6 f32) \
                  (f7 f32) (f8 f32) (f9 f32) (f10 f32) (f11 f32) (f12 f32)] i32 \
                  (if (= (+ (+ (+ (+ (+ (+ (+ (+ (+ (+ (+ f1 f2) f3) f4) f5) f6) f7) \
                  f8) f9) f10) f11) f12) (as 6.0 f32)) 0 2))\n\
                  (fn main [] i32 (wide 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5))\n";
    assert_runs(srcf32, 0);
    // 10 x i64 + 10 x f64 mixed (both counters exhausted).
    let mut params = String::new();
    let mut args = String::new();
    for i in 1..=10 {
        params.push_str(&format!("(a{} i64) (f{} f64) ", i, i));
        args.push_str(&format!("{} {}.5 ", i, i));
    }
    let mut body = "0".to_string();
    for i in (1..=10).rev() {
        body = format!(
            "(if (= a{} (as {} i64)) (if (= f{} (as {}.5 f64)) {} {}) {})",
            i, i, i, i, body, 100 + i, i
        );
    }
    let srcmix = format!(
        "(fn wide [{}] i32 {})\n(fn main [] i32 (wide {}))\n",
        params.trim_end(),
        body,
        args.trim_end()
    );
    assert_runs(&srcmix, 0);
}

/// Regression: f32->f64 cast of a loaded (non-constant) value was
/// emitted as cvtsd2ss/fcvt_d_s (direction inverted), yielding ~0.
#[test]
fn f32_to_f64_loaded_cast() {
    let src = "(type part (x f32) (y f32) (vx f32) (vy f32))\n\
               (fn main [] i32\n\
                 (let [n (as 3 u32) p (soa n part) acc (as 0.0 f64)]\n\
                   (do (set (get (p 0) x) (as 0.25 f32)) \
                        (set (get (p 1) x) (as 0.25 f32)) \
                        (set (get (p 2) x) (as 0.25 f32))\n\
                       (for i n (set acc (+ acc (as (get (p i) x) f64))))\n\
                       (as (* acc (as 32.0 f64)) i32))))\n";
    assert_runs(src, 24);
}
