//! M4A mandatory acceptance tests.
//!
//! Covers: strict PE32+ structure + Win64 codegen patterns (header /
//! disassembly verified — no Windows runtime is available in CI, so the
//! `.exe` is never executed), top-level `(check ...)` execution on the
//! Win64 entry path, the `larp live` JIT line protocol, Part-0 regressions
//! (ext E902, INT_MIN/-1 trap, exact freestanding size, native sin-lut
//! rodata), and the embedded evaluator (`--with-eval`): semantics, fuel,
//! GC reclamation, gating and binary-size delta.

use std::io::Write;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmp(tag: &str, ext: &str) -> std::path::PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!("larp-m4a-{}-{}-{}.{}", std::process::id(), n, tag, ext))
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

/// Build a PE32+ (Win64) executable; returns (exe path, bytes).
fn build_win(src: &str, extra: &[&str]) -> (std::path::PathBuf, Vec<u8>) {
    let srcp = write_src(src);
    let binp = tmp("bin", "exe");
    let mut cmd = larp();
    cmd.arg("build").arg("--target=win-x64");
    for a in extra {
        cmd.arg(a);
    }
    cmd.arg(&srcp).arg("-o").arg(&binp);
    let o = cmd.output().unwrap();
    let _ = std::fs::remove_file(&srcp);
    assert_eq!(o.status.code(), Some(0), "win build failed:\n{}", text(&o));
    let bytes = std::fs::read(&binp).unwrap();
    (binp, bytes)
}

fn contains_bytes(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

// ---- minimal PE32+ reader ---------------------------------------------------

fn u16le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn u64le(b: &[u8], o: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[o..o + 8]);
    u64::from_le_bytes(a)
}
fn cstr(b: &[u8], o: usize) -> String {
    let end = b[o..].iter().position(|&c| c == 0).map(|p| o + p).unwrap_or(b.len());
    String::from_utf8_lossy(&b[o..end]).into_owned()
}

struct Section {
    name: String,
    va: u32,
    vsize: u32,
    raw_ptr: u32,
    raw_size: u32,
}

struct Pe {
    machine: u16,
    opt_magic: u16,
    image_base: u64,
    entry_rva: u32,
    sect_align: u32,
    file_align: u32,
    subsystem: u16,
    dll_chars: u16,
    sections: Vec<Section>,
    imports: Vec<String>,
}

impl Pe {
    fn section(&self, name: &str) -> &Section {
        self.sections.iter().find(|s| s.name == name).expect("section present")
    }
    fn text<'a>(&self, b: &'a [u8]) -> &'a [u8] {
        let s = self.section(".text");
        &b[s.raw_ptr as usize..(s.raw_ptr + s.raw_size) as usize]
    }
    fn rva_off(&self, rva: u32) -> usize {
        for s in &self.sections {
            let span = s.vsize.max(s.raw_size);
            if rva >= s.va && rva < s.va + span {
                return (s.raw_ptr + (rva - s.va)) as usize;
            }
        }
        panic!("rva {:#x} not in any section", rva);
    }
}

fn parse_pe(b: &[u8]) -> Pe {
    assert!(b.len() > 0x40 && &b[0..2] == b"MZ", "missing MZ header");
    let pe = u32le(b, 0x3c) as usize;
    assert_eq!(&b[pe..pe + 4], b"PE\0\0", "missing PE signature");
    let machine = u16le(b, pe + 4);
    let nsec = u16le(b, pe + 6) as usize;
    let optsz = u16le(b, pe + 20) as usize;
    let opt = pe + 24;
    let opt_magic = u16le(b, opt);
    assert_eq!(opt_magic, 0x20b, "expected PE32+ optional header");
    let entry_rva = u32le(b, opt + 16);
    let image_base = u64le(b, opt + 24);
    let sect_align = u32le(b, opt + 32);
    let file_align = u32le(b, opt + 36);
    let subsystem = u16le(b, opt + 68);
    let dll_chars = u16le(b, opt + 70);
    let imp_rva = u32le(b, opt + 112 + 8);
    let mut sections = Vec::new();
    for i in 0..nsec {
        let off = opt + optsz + i * 40;
        let rawname = &b[off..off + 8];
        let end = rawname.iter().position(|&c| c == 0).unwrap_or(8);
        sections.push(Section {
            name: String::from_utf8_lossy(&rawname[..end]).into_owned(),
            vsize: u32le(b, off + 8),
            va: u32le(b, off + 12),
            raw_size: u32le(b, off + 16),
            raw_ptr: u32le(b, off + 20),
        });
    }
    let mut pe2 = Pe {
        machine,
        opt_magic,
        image_base,
        entry_rva,
        sect_align,
        file_align,
        subsystem,
        dll_chars,
        sections,
        imports: Vec::new(),
    };
    assert_eq!(pe2.opt_magic, 0x20b, "PE32+ optional header magic");
    if imp_rva != 0 {
        let mut io = pe2.rva_off(imp_rva);
        loop {
            let oft = u32le(b, io);
            let name_rva = u32le(b, io + 12);
            let ft = u32le(b, io + 16);
            if oft == 0 && name_rva == 0 && ft == 0 {
                break;
            }
            let _dll = cstr(b, pe2.rva_off(name_rva));
            let mut to = pe2.rva_off(if oft != 0 { oft } else { ft });
            loop {
                let v = u64le(b, to);
                to += 8;
                if v == 0 {
                    break;
                }
                if v & (1u64 << 63) == 0 {
                    let no = pe2.rva_off((v & 0x7fff_ffff) as u32);
                    pe2.imports.push(cstr(b, no + 2));
                }
            }
            io += 20;
        }
    }
    pe2
}

// ---- PE structure -----------------------------------------------------------

#[test]
fn pe_structure_and_imports() {
    // Trivial program: ExitProcess import only (no allocation).
    let (_p, bytes) = build_win("(fn main [] i32 7)\n", &[]);
    let pe = parse_pe(&bytes);
    assert_eq!(pe.machine, 0x8664, "x86-64 machine");
    assert_eq!(pe.image_base, 0x1400_0000, "preferred image base (pe.rs IMAGE_BASE)");
    assert_eq!(pe.sect_align, 0x1000, "section alignment");
    assert_eq!(pe.file_align, 512, "file alignment");
    assert_eq!(pe.subsystem, 3, "WINDOWS_CUI subsystem");
    assert_eq!(pe.dll_chars & 0x40, 0, "DYNAMIC_BASE must be clear (no relocations)");
    for s in &pe.sections {
        assert_eq!(s.raw_size % 512, 0, "section {} raw size not 512-aligned", s.name);
        assert_eq!(s.va % 0x1000, 0, "section {} VA not page-aligned", s.name);
    }
    let text_sec = pe.section(".text");
    assert_eq!(pe.entry_rva, text_sec.va, "entry point is the stub at .text start");
    let _ = pe.section(".rdata");
    let _ = pe.section(".idata");
    assert_eq!(pe.imports, ["ExitProcess"], "trivial program imports");

    // Entry stub: call entry; mov rcx,rax; jmp [rip+IAT ExitProcess].
    let t = pe.text(&bytes);
    assert_eq!(t[0], 0xE8, "stub starts with call rel32");
    assert_eq!(&t[5..8], [0x48, 0x89, 0xC1], "mov rcx,rax");
    assert_eq!(&t[8..10], [0xFF, 0x25], "jmp [rip+..]");

    // Allocating program: VirtualAlloc joins the imports.
    let (_p, bytes) = build_win(
        "(fn main [] i32 (let [a [(as 1 u8) (as 2 u8)] s (slice a)] (as (s 0) i32)))\n",
        &[],
    );
    let pe = parse_pe(&bytes);
    let mut got = pe.imports.clone();
    got.sort();
    assert_eq!(got, ["ExitProcess", "VirtualAlloc"], "allocating program imports");

    // `--target win-x64` (space form) is accepted too.
    let srcp = write_src("(fn main [] i32 0)\n");
    let binp = tmp("bin", "exe");
    let o = larp()
        .arg("build")
        .arg("--target")
        .arg("win-x64")
        .arg(&srcp)
        .arg("-o")
        .arg(&binp)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&srcp);
    let _ = std::fs::remove_file(&binp);
    assert_eq!(o.status.code(), Some(0), "space-form --target failed:\n{}", text(&o));
}

// ---- Win64 codegen patterns -------------------------------------------------

#[test]
fn win64_codegen_patterns() {
    // Six integer args: args 5/6 come from the caller's stack slots at
    // [rbp+0x30]/[rbp+0x38] (above the shadow space) and the caller stores
    // them at [rsp+0x20]/[rsp+0x28]. --no-opt keeps the calls materialized.
    let src = "(fn f6 [(a i64) (b i64) (c i64) (d i64) (e i64) (g i64)] i64 (+ (+ (+ (+ (+ a b) c) d) e) g))\n\
               (fn g6 [(x i64)] i64 (f6 x (+ x 1) (+ x 2) (+ x 3) (+ x 4) (+ x 5)))\n\
               (fn main [] i32 (as (g6 10) i32))\n";
    let (_p, bytes) = build_win(src, &["--no-opt"]);
    let pe = parse_pe(&bytes);
    let t = pe.text(&bytes);
    assert!(contains_bytes(t, &[0x8B, 0x55, 0x30]), "arg5 load [rbp+0x30]");
    assert!(contains_bytes(t, &[0x8B, 0x55, 0x38]), "arg6 load [rbp+0x38]");
    assert!(contains_bytes(t, &[0x89, 0x54, 0x24, 0x20]), "caller store [rsp+0x20]");
    assert!(contains_bytes(t, &[0x89, 0x54, 0x24, 0x28]), "caller store [rsp+0x28]");

    // Win64 callee-saved xmm6..xmm15 are saved in every prologue.
    assert!(
        contains_bytes(t, &[0x0F, 0x11, 0x75]) || contains_bytes(t, &[0x0F, 0x11, 0xB5]),
        "xmm6 save in prologue"
    );
    // Traps tail-jump through the ExitProcess IAT with code in ecx.
    assert!(
        contains_bytes(t, &[0xB9, 0x65, 0, 0, 0, 0xFF, 0x25]),
        "overflow trap (101) -> ExitProcess"
    );
    assert!(
        contains_bytes(t, &[0xB9, 0x68, 0, 0, 0, 0xFF, 0x25]),
        "check trap (104) stub present"
    );
    // No allocation in this program: no VirtualAlloc call stub.
    assert!(!contains_bytes(t, &[0xFF, 0x15]), "unexpected alloc call stub");

    // With allocation, the VirtualAlloc call-through-IAT stub appears.
    let (_p, bytes) = build_win(
        "(fn main [] i32 (let [a [(as 1 u8) (as 2 u8)] s (slice a)] (as (s 0) i32)))\n",
        &[],
    );
    let pe = parse_pe(&bytes);
    assert!(contains_bytes(pe.text(&bytes), &[0xFF, 0x15]), "VirtualAlloc call stub");
}

#[test]
fn win64_checks_wrapper() {
    // The Win64 entry wrapper (__win_entry) runs top-level checks before
    // tail-jumping to main: `sub rsp,40; call <check>` at its head.
    let (_p, bytes) = build_win("(fn main [] i32 7)\n(check (= 1 2))\n", &[]);
    let pe = parse_pe(&bytes);
    let t = pe.text(&bytes);
    assert!(
        contains_bytes(t, &[0x48, 0x83, 0xEC, 0x28, 0xE8]),
        "wrapper: sub rsp,40 followed by check call"
    );

    // Without checks the wrapper still exists but makes no call.
    let (_p, bytes) = build_win("(fn main [] i32 7)\n", &[]);
    let pe = parse_pe(&bytes);
    let t = pe.text(&bytes);
    assert!(contains_bytes(t, &[0x48, 0x83, 0xEC, 0x28]), "wrapper sub rsp,40");
    assert!(
        !contains_bytes(t, &[0x48, 0x83, 0xEC, 0x28, 0xE8]),
        "no check call without (check ...)"
    );
}

// ---- live JIT protocol ------------------------------------------------------

#[test]
fn live_protocol() {
    let srcp = write_src("(fn helper [(x i64)] i64 (+ x 1))\n(fn main [] i32 (as (helper 0) i32))\n");
    let script = "\
CALL helper 41
PATCH (fn helper [(x i64)] i64 (+ x 100))
CALL helper 41
XRAY helper
PATCH (fn helper [(x i64)] i64 (+ x y))
CALL helper 41
QUIT
";
    let mut child = larp()
        .arg("live")
        .arg(&srcp)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.as_mut().unwrap().write_all(script.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    let _ = std::fs::remove_file(&srcp);
    assert_eq!(status_code(&out), 0, "live session must exit 0:\n{}", text(&out));
    let body = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = body.lines().collect();
    assert_eq!(lines.len(), 6, "expected 6 replies:\n{}", body);
    assert_eq!(lines[0], "OK|42", "initial CALL");
    assert!(lines[1].starts_with("OK|") && lines[1][3..].parse::<usize>().is_ok(), "PATCH ack: {}", lines[1]);
    assert_eq!(lines[2], "OK|141", "CALL after PATCH");
    assert!(lines[3].starts_with("OK|fn=helper"), "XRAY: {}", lines[3]);
    assert!(lines[3].contains("insns="), "XRAY stats: {}", lines[3]);
    assert!(lines[4].starts_with("ERR|"), "bad PATCH is pipe ERR: {}", lines[4]);
    assert!(lines[4].contains("|E0"), "bad PATCH carries an E-code: {}", lines[4]);
    assert_eq!(lines[5], "OK|141", "failed PATCH leaves old code running");
}

// ---- Part-0 regressions -----------------------------------------------------

#[test]
fn ext_link_errors() {
    // Reachable ext: clean E902 diagnostic, no panic.
    let srcp = write_src("(ext foo [(x i64)] i64)\n(fn main [] i32 (as (foo 41) i32))\n");
    let o = larp()
        .arg("build")
        .arg(&srcp)
        .arg("-o")
        .arg(tmp("bin", ""))
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&srcp);
    assert_eq!(o.status.code(), Some(1), "reachable ext must fail:\n{}", text(&o));
    let t = text(&o);
    assert!(t.contains("|E902|"), "E902 expected:\n{}", t);
    assert!(t.contains("cannot be linked"), "message:\n{}", t);
    assert!(!t.contains("panicked"), "must not panic:\n{}", t);

    // Unreachable ext: builds and runs.
    let (binp, _b) = build_native("(ext foo [(x i64)] i64)\n(fn main [] i32 0)\n", &[]);
    assert_eq!(exec_bin(&binp), 0);
    let _ = std::fs::remove_file(&binp);
}

#[test]
fn int_min_div_trap() {
    // INT_MIN / -1 overflows: trap 101 on the native path (opt and no-opt).
    let src = "(fn main [] i32 (let [x (as -2147483648 i32) y (as -1 i32)] (as (/ x y) i32)))\n";
    let (binp, _b) = build_native(src, &[]);
    assert_eq!(exec_bin(&binp), 101, "optimized INT_MIN/-1 must trap 101");
    let _ = std::fs::remove_file(&binp);
    let (binp, _b) = build_native(src, &["--no-opt"]);
    assert_eq!(exec_bin(&binp), 101, "no-opt INT_MIN/-1 must trap 101");
    let _ = std::fs::remove_file(&binp);
}

#[test]
fn freestanding_exact_size() {
    // The minimal freestanding kernel is exactly 239 bytes, opt or not.
    // (Not executed: the entry point is the kernel itself with no exit
    // path, hence no meaningful exit status.)
    for extra in [&["--freestanding", "--entry", "kernel"][..], &["--freestanding", "--entry", "kernel", "--no-opt"][..]] {
        let (_p, bytes) = build_native("(fn kernel [] i32 3)\n", extra);
        assert_eq!(&bytes[0..4], b"\x7fELF", "ELF magic");
        assert_eq!(bytes.len(), 239, "freestanding kernel size (flags {:?})", extra);
    }
}

#[test]
fn sin_lut_native_rodata() {
    // The stage-0 spliced const table must appear byte-for-byte in the
    // native binary (256 f32 values, contiguous, in rodata).
    let src = r#"
(def spoly (fn [z] (let [z2 (* z z)] (* z (+ 1.0 (* z2 (+ -0.16666666666666666 (* z2 (+ 0.008333333333333333 (* z2 (+ -0.0001984126984126984 (* z2 (+ 0.0000027557319223985893 (* z2 (+ -0.00000002505210838544172 (* z2 0.00000000016059043836821613))))))))))))))))
(def sred (fn [a] (if (> a 1.5707963267948966) (spoly (- 3.141592653589793 a)) (spoly a))))
(def sin1 (fn [i] (let [x (* i 0.024543692606170259)] (if (> x 3.141592653589793) (- (sred (- x 3.141592653589793))) (sred x)))))
(def tab (fn [i acc] (if (= i 256) acc (tab (+ i 1) (append acc (list (sin1 i)))))))
(def build-sin-table (fn [n] (tab 0 ())))
(const sin-lut [256]f32 :section ".rodata" #(build-sin-table 256))
(fn main [] i32 0)
"#;
    // Reference values from the C emitter (same spliced const).
    let srcp = write_src(src);
    let o = larp().arg("emit-c").arg(&srcp).output().unwrap();
    assert_eq!(o.status.code(), Some(0), "emit-c failed:\n{}", text(&o));
    let c = String::from_utf8_lossy(&o.stdout).into_owned();
    let start = c.find("larp_sin_lut").expect("sin-lut decl");
    let init = &c[start..];
    let open = init.find('{').unwrap();
    let close = init[open..].find('}').unwrap() + open;
    let vals: Vec<f64> = init[open + 1..close]
        .split(',')
        .map(|s| s.trim().trim_end_matches('f').parse::<f64>().expect("float literal"))
        .collect();
    assert_eq!(vals.len(), 256);
    let mut seq: Vec<u8> = Vec::with_capacity(1024);
    for v in &vals {
        seq.extend_from_slice(&(*v as f32).to_le_bytes());
    }

    let binp = tmp("bin", "");
    let o = larp().arg("build").arg(&srcp).arg("-o").arg(&binp).output().unwrap();
    let _ = std::fs::remove_file(&srcp);
    assert_eq!(o.status.code(), Some(0), "native build failed:\n{}", text(&o));
    let bytes = std::fs::read(&binp).unwrap();
    assert!(
        contains_bytes(&bytes, &seq),
        "256-entry f32 sin table must appear contiguously in native rodata (bin {} bytes)",
        bytes.len()
    );
    assert_eq!(exec_bin(&binp), 0);
    let _ = std::fs::remove_file(&binp);
}

// ---- embedded evaluator (--with-eval) ---------------------------------------

/// User program whose main evaluates `embedded` with `__rt_eval`.
fn eval_user_src(embedded: &str, fuel: u64) -> String {
    let bytes: Vec<String> = embedded.bytes().map(|b| format!("(as {} u8)", b)).collect();
    format!(
        "(fn main [] i32 (let [src [{}] s (slice src)] (as (__rt_eval s {}) i32)))\n",
        bytes.join(" "),
        fuel
    )
}

fn eval_rc(embedded: &str, fuel: u64) -> i32 {
    let (binp, _b) = build_native(&eval_user_src(embedded, fuel), &["--with-eval"]);
    let rc = exec_bin(&binp);
    let _ = std::fs::remove_file(&binp);
    rc
}

#[test]
fn eval_embedded_language() {
    // Error returns are -9000000-err (err: 1 fuel, 2 oom, 3 unbound,
    // 4 type/arity, 5 parse, 6 div0) and -9000100 for non-integer results;
    // the assertions see the low byte of those values.
    let cases: &[(&str, i32)] = &[
        ("(+ 1 2)", 3),
        ("(quote 7)", 7),
        ("42", 42),
        ("(if 1 7 8)", 7),
        ("(if 0 7 8)", 8),
        ("(car (cons 7 8))", 7),
        ("(cdr (cons 7 8))", 8),
        ("(car (cdr (cons 1 (cons 2 3))))", 2),
        ("(let x 5 x)", 5),
        ("(let x 5 (let x 6 x))", 6),
        ("((fn (x) x) 5)", 5),
        ("((fn (x) ((fn (y) (+ x y)) 3)) 4)", 7), // closure capture
        ("(- 5 3)", 2),
        ("(* 6 7)", 42),
        ("(/ 84 2)", 42),
        ("(< 1 2)", 1),
        ("(= 3 3)", 1),
        ("(eval (quote (+ 20 22)))", 42),
        ("((fn (fib) (fib fib 10)) (fn (f n) (if (< n 2) n (+ (f f (- n 1)) (f f (- n 2))))))", 55),
        ("(/ 1 0)", 186),                          // err 6 div-by-zero: -9000006
        ("undefinedsym", 189),                     // err 3 unbound: -9000003
        ("(+ 1)", 188),                            // err 4 arity: -9000004
        ("(quote (1 2))", 92),                     // non-integer: -9000100
    ];
    for (src, want) in cases {
        assert_eq!(eval_rc(src, 100000), *want, "embedded program {:?} ", src);
    }
}

#[test]
fn eval_fuel_exhaustion() {
    // Omega with a small fuel budget hits the fuel wall (err 1).
    assert_eq!(eval_rc("((fn (x) (x x)) (fn (x) (x x)))", 500), 191, "fuel err1");
    // Even a trivial program fails with (almost) no fuel.
    assert_eq!(eval_rc("(+ 1 2)", 0), 191, "zero fuel err1");
}

fn cons_tree(k: u32) -> String {
    if k == 0 {
        "(cons n 0)".to_string()
    } else {
        let t = cons_tree(k - 1);
        format!("(cons {} {})", t, t)
    }
}

#[test]
fn eval_gc_stress() {
    // Each of 150 iterations allocates a 511-cell cons tree and discards
    // it (only its car survives in a let binding): ~77k allocations with a
    // tiny live set against a 65536-cell pool — impossible without GC
    // reclamation. Must still return 7.
    let prog = format!(
        "((fn (s) (s s 150)) (fn (self n) (if (= n 0) 7 (let s (car {}) (self self (- n 1))))))",
        cons_tree(8)
    );
    assert_eq!(eval_rc(&prog, 100_000_000), 7, "GC stress countdown");
}

#[test]
fn with_eval_gating_and_size() {
    let evalsrc = eval_user_src("(+ 40 2)", 100000);

    // Without the flag the evaluator is absent: clean E010.
    let srcp = write_src(&evalsrc);
    let o = larp()
        .arg("build")
        .arg(&srcp)
        .arg("-o")
        .arg(tmp("bin", ""))
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&srcp);
    assert_eq!(o.status.code(), Some(1), "eval call without flag must fail");
    assert!(
        text(&o).contains("undefined function __rt_eval"),
        "E010 expected:\n{}",
        text(&o)
    );

    // Uncalled evaluator is pruned: identical size with and without flag.
    let plain = "(fn main [] i32 (as (+ 40 2) i32))\n";
    let (_p1, b_no) = build_native(plain, &[]);
    let (_p2, b_yes) = build_native(plain, &["--with-eval"]);
    assert_eq!(b_no.len(), b_yes.len(), "uncalled evaluator must not change size");

    // Called evaluator links in: much larger binary, correct result.
    let (binp, b_eval) = build_native(&evalsrc, &["--with-eval"]);
    assert!(
        b_eval.len() > b_no.len() * 8,
        "linked evaluator should dwarf the plain program ({} vs {})",
        b_eval.len(),
        b_no.len()
    );
    assert_eq!(exec_bin(&binp), 42);
    let _ = std::fs::remove_file(&binp);
}
