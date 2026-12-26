//! M4B mandatory acceptance tests.
//!
//! Covers: Part-1 pop-clobber regressions (depth-10 scalar-SoA chain
//! through mutating helpers, executed natively on linux-x64);
//! AArch64 codegen pins verified against a disassembler at
//! development time (zero x18 usage, `dmb ish`, NEON vector ops,
//! `rev` for wire types, Darwin packed stack arguments vs Linux
//! 8-byte slots, SP 16-byte alignment, branch-target sanity — the
//! PcRel19 regression); and strict structural parsing of the
//! linux-arm64 ELF, win-arm64 PE32+ and mac-arm64 Mach-O outputs
//! (chained-fixup chain walk, exports-trie walk, symtab/dysymtab
//! consistency, independent SHA-256 verification of every code
//! slot). Non-x86 targets are never executed here: this host has
//! no arm64 runtime, so they are header/encoding-verified only.

use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn tmp(tag: &str, ext: &str) -> std::path::PathBuf {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    std::env::temp_dir().join(format!("larp-m4b-{}-{}-{}.{}", std::process::id(), n, tag, ext))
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

/// CLI build; returns (out path, bytes). Panics on failure.
fn build_cli(src: &str, target: Option<&str>, extra: &[&str]) -> (std::path::PathBuf, Vec<u8>) {
    let srcp = write_src(src);
    let outp = tmp("bin", "");
    let mut args: Vec<String> = vec!["build".to_string()];
    if let Some(t) = target {
        args.push(format!("--target={}", t));
    }
    for e in extra {
        args.push(e.to_string());
    }
    args.push("-o".to_string());
    args.push(outp.to_string_lossy().into_owned());
    args.push(srcp.to_string_lossy().into_owned());
    let o = larp().args(&args).output().unwrap();
    assert!(o.status.success(), "build failed: {}", text(&o));
    let bytes = std::fs::read(&outp).unwrap();
    (outp, bytes)
}

fn run_native(src: &str, extra: &[&str]) -> i32 {
    let (p, _b) = build_cli(src, None, extra);
    exec_bin(&p)
}

/// In-process AArch64 object for `src` (exact code bytes, no writer).
fn compile_a64(src: &str, os: larp::a64::A64Os, opt: bool) -> larp::elf::ObjectFile {
    let mut ctx = larp::Ctx::new();
    let forms = larp::sexpr::parse_file(&mut ctx, "test.lrp", src).unwrap();
    let mut fuel = larp::Fuel::default();
    let mut module = larp::check::compile(&mut ctx, &forms, &mut fuel).unwrap();
    if opt {
        larp::opt::optimize_module(&ctx, &mut module);
    }
    larp::a64::compile_aarch64_entry(&ctx, &module, "main", os, opt).unwrap().0
}

// ---------------------------------------------------------------------------
// little-endian readers + word scans
// ---------------------------------------------------------------------------

fn u16r(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
fn u32r(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64r(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn u32be(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(b[o..o + 4].try_into().unwrap())
}

fn words(code: &[u8]) -> impl Iterator<Item = u32> + '_ {
    code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()))
}

fn has_masked(code: &[u8], mask: u32, val: u32) -> bool {
    words(code).any(|w| w & mask == val)
}

fn count_word(code: &[u8], val: u32) -> usize {
    words(code).filter(|&w| w == val).count()
}

fn sext(v: u32, bits: u32) -> i64 {
    let shift = 32 - bits;
    ((v << shift) as i32 >> shift) as i64
}

/// Words that use register 18 (x18/w18 — reserved by both the
/// Darwin and Windows arm64 ABIs) in a genuine register field.
fn x18_words(code: &[u8]) -> Vec<u32> {
    let mut bad = Vec::new();
    for w in words(code) {
        let rd = w & 31;
        let rn = (w >> 5) & 31;
        let rm = (w >> 16) & 31;
        let mut hit = false;
        // ADD/SUB imm (bits28:24=10001) and logical imm (bits28:23=100100)
        if (w >> 24) & 0x1F == 0x11 || (w >> 23) & 0x3F == 0x24 {
            hit = rn == 18 || rd == 18;
        }
        // MOVZ/MOVN/MOVK (both widths): top byte selects the family
        if [0xD2u8, 0x92, 0xF2, 0x52, 0xB2, 0x72, 0x12, 0x32].contains(&((w >> 24) as u8)) {
            hit = hit || rd == 18;
        }
        // data-processing (shifted/extended reg): bits28:24 = 01011
        if (w >> 24) & 0x1F == 0x0B {
            hit = hit || rn == 18 || rd == 18 || rm == 18;
        }
        // FP scalar class (FMOV/FCVT/FP2/FCMP): top byte & 0x7F == 0x1E
        if (w >> 24) & 0x7F == 0x1E {
            hit = hit || rn == 18 || rd == 18;
        }
        // LDR/STR unsigned imm (64-bit and SIMD/q forms): bits29:24
        if (w >> 24) & 0x3F == 0x39 || (w >> 24) & 0x3F == 0x3D {
            hit = hit || rn == 18 || rd == 18;
        }
        // LDR/STR unscaled / register-offset: bits29:24 = 111000
        if (w >> 24) & 0x3F == 0x38 {
            hit = hit || rn == 18 || rd == 18;
            if (w >> 21) & 1 == 1 {
                hit = hit || rm == 18;
            }
        }
        // STP/LDP 64-bit: bits31:25 = 1010100
        if (w >> 25) & 0x7F == 0x54 {
            let rt2 = (w >> 10) & 31;
            hit = hit || rn == 18 || rd == 18 || rt2 == 18;
        }
        // CBZ/CBNZ (64- and 32-bit): rt field
        let top = (w >> 24) & 0x7F;
        if top == 0x34 || top == 0x35 || top == 0x74 || top == 0x75 {
            hit = hit || rd == 18;
        }
        // BR/BLR (RET has rn=30, never 18)
        if w & 0xFFC0_0000 == 0xD61F_0000 || w & 0xFFC0_0000 == 0xD63F_0000 {
            hit = hit || rn == 18;
        }
        // NEON templates we emit (fadd/fmul 2d, dup): rm/rn/rd fields
        if w & 0xFFE0_FC00 == 0x4E60_D400
            || w & 0xFFE0_FC00 == 0x6E60_DC00
            || w & 0xFFE0_FC00 == 0x4E00_0400
        {
            hit = hit || rn == 18 || rd == 18 || rm == 18;
        }
        if hit {
            bad.push(w);
        }
    }
    bad
}

/// Every conditional/unconditional branch target must land inside
/// the code blob; cbz/cbnz/b.cond must never target themselves
/// (the PcRel19 regression made them branch-to-self with rt=x18).
fn branch_problems(code: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, w) in words(code).enumerate() {
        let at = (i * 4) as i64;
        let top = (w >> 24) as u8;
        if top == 0x54 || top == 0xB4 || top == 0xB5 || top == 0x34 || top == 0x35 {
            let imm = sext((w >> 5) & 0x7_FFFF, 19);
            if imm == 0 {
                out.push(format!("self-branch at {at:#x}: {w:08x}"));
            }
            let t = at + imm * 4;
            if t < 0 || t as usize >= code.len() {
                out.push(format!("branch out of range at {at:#x}: {w:08x}"));
            }
        } else if (w >> 26) == 0x05 || (w >> 26) == 0x25 {
            let imm = sext(w & 0x03FF_FFFF, 26);
            let t = at + imm * 4;
            if t < 0 || t as usize >= code.len() {
                out.push(format!("b/bl out of range at {at:#x}: {w:08x}"));
            }
        }
    }
    out
}

/// Immediates of `add/sub sp, sp, #imm` (the only legal SP adjusts).
fn sp_adjustments(code: &[u8]) -> Vec<u32> {
    words(code)
        .filter(|&w| (w >> 24) & 0x1F == 0x11 && (w >> 5) & 31 == 31 && w & 31 == 31)
        .map(|w| ((w >> 10) & 0xFFF) << (12 * ((w >> 22) & 1)))
        .collect()
}

// ---------------------------------------------------------------------------
// probe sources
// ---------------------------------------------------------------------------

const FENCE_SRC: &str = "(fn main [] i32 (do (fence) (fence acq) (fence rel) (fence seq) 42))\n";

const SIMD_SRC: &str = r#"
(type part (x f64) (y f64))
(fn step [(n u32) (~p (soa n part)) (v (soa n part)) (dt f64)] ()
  (for i n (do (set (get (p i) x) (+ (get (p i) x) (* (get (v i) x) dt))))))
(fn main [] i32
  (let [n (as 7 u32) p (soa n part) v (soa n part)]
    (for i n (do (set (get (p i) x) (as i f64)) (set (get (v i) x) (as 4 f64))))
    (step n ~p v 0.5)
    (as (get (p 0) x) i32)))
"#;

const WIRE_SRC: &str = "(type w (a u32be))\n(fn main [] i32 (let [x (w (as 16909060 u32be))] (as (get x a) i32)))\n";

const PACK_SRC: &str = "(fn f10 [(a i64) (b i64) (c i64) (d i64) (e i64) (g i64) (h i64) (k i64) (x i32) (y i32)] i32 (+ x y))\n(fn main [] i32 (f10 1 2 3 4 5 6 7 8 30 12))\n";

const LOOP_SRC: &str = "(fn main [] i32 (let [a (as 5 i64)] (do (for i (as 10 usize) (set a (+ a 1))) (as a i32))))\n";

const DIV_SRC: &str = "(fn main [] i32 (let [a (as 100 i64) b (as 3 i64)] (as (/ a b) i32)))\n";

const DEPTH10_SRC: &str = "\
(fn w9 [(~s (soa 8 i64))] () (set (s 0) 42))
(fn w8 [(~s (soa 8 i64))] () (w9 ~s))
(fn w7 [(~s (soa 8 i64))] () (w8 ~s))
(fn w6 [(~s (soa 8 i64))] () (w7 ~s))
(fn w5 [(~s (soa 8 i64))] () (w6 ~s))
(fn w4 [(~s (soa 8 i64))] () (w5 ~s))
(fn w3 [(~s (soa 8 i64))] () (w4 ~s))
(fn w2 [(~s (soa 8 i64))] () (w3 ~s))
(fn w1 [(~s (soa 8 i64))] () (w2 ~s))
(fn w0 [(~s (soa 8 i64))] () (w1 ~s))
(fn main [] i32 (let [s (soa 8 i64)] (do (w0 ~s) (as (s 0) i32))))
";

const PROBE61_SRC: &str =
    "(fn main [] i32 (let [big (soa 16384 i64)] (do (set (big 0) 5) (as (+ 28 (big 0)) i32))))\n";

const PROBE33_SRC: &str = "\
(fn bump3 [(~st (soa 32 i64))] () (for i (as 3 u32) (set (st 2) (+ (st 2) 1))))
(fn main [] i32 (let [st (soa 32 i64)] (do (set (st 2) 0) (bump3 ~st) (as (st 2) i32))))
";

// ---------------------------------------------------------------------------
// Part 1 regressions (native linux-x64 execution)
// ---------------------------------------------------------------------------

#[test]
fn part1_depth10_scalar_soa() {
    // Mutating scalar-SoA writes through a 10-deep helper chain were
    // lost (rc0) before the bitld_dyn/col_load pop fixes.
    assert_eq!(run_native(DEPTH10_SRC, &["--no-opt"]), 42);
    assert_eq!(run_native(DEPTH10_SRC, &[]), 42);
    // Large-column variant: rc33 = 28 + read-back 5.
    assert_eq!(run_native(PROBE61_SRC, &["--no-opt"]), 33);
    assert_eq!(run_native(PROBE61_SRC, &[]), 33);
    // Loop-carried read-modify-write through a ~ param: rc3.
    assert_eq!(run_native(PROBE33_SRC, &["--no-opt"]), 3);
    assert_eq!(run_native(PROBE33_SRC, &[]), 3);
}

// ---------------------------------------------------------------------------
// AArch64 codegen pins (lib-level object code)
// ---------------------------------------------------------------------------

#[test]
fn arm64_fence_dmb() {
    let obj = compile_a64(FENCE_SRC, larp::a64::A64Os::Linux, false);
    assert_eq!(count_word(&obj.code, 0xD503_3BBF), 4, "expected 4x dmb ish");
    // The wrong constant from chunk 1 (decodes as MSR) must be gone.
    assert_eq!(count_word(&obj.code, 0xD503_3FBB), 0);
    for form in ["(fence)", "(fence acq)", "(fence rel)", "(fence seq)"] {
        let src = format!("(fn main [] i32 (do {} 42))\n", form);
        let o = compile_a64(&src, larp::a64::A64Os::Darwin, false);
        assert_eq!(count_word(&o.code, 0xD503_3BBF), 1, "{}", form);
    }
}

#[test]
fn arm64_neon_simd() {
    let obj = compile_a64(SIMD_SRC, larp::a64::A64Os::Linux, true);
    // fadd/fmul v.2d templates (register fields masked out).
    assert!(has_masked(&obj.code, 0xFFE0_FC00, 0x4E60_D400), "NEON fadd 2d missing");
    assert!(has_masked(&obj.code, 0xFFE0_FC00, 0x6E60_DC00), "NEON fmul 2d missing");
    // Without optimisation the vector entry must not appear.
    let plain = compile_a64(SIMD_SRC, larp::a64::A64Os::Linux, false);
    assert!(!has_masked(&plain.code, 0xFFE0_FC00, 0x4E60_D400));
    assert!(!has_masked(&plain.code, 0xFFE0_FC00, 0x6E60_DC00));
}

#[test]
fn arm64_wire_rev() {
    let obj = compile_a64(WIRE_SRC, larp::a64::A64Os::Linux, false);
    // rev w (masked): BE wire field load must byte-swap.
    assert!(has_masked(&obj.code, 0xFFE0_FC00, 0x5AC0_0800), "rev w missing");
}

#[test]
fn arm64_no_x18_anywhere() {
    for (src, opt) in [
        (FENCE_SRC, false),
        (SIMD_SRC, true),
        (SIMD_SRC, false),
        (WIRE_SRC, false),
        (PACK_SRC, false),
        (LOOP_SRC, false),
        (DIV_SRC, false),
    ] {
        for os in [larp::a64::A64Os::Linux, larp::a64::A64Os::Darwin, larp::a64::A64Os::Windows] {
            let obj = compile_a64(src, os, opt);
            let bad = x18_words(&obj.code);
            assert!(bad.is_empty(), "x18 used: {:08x?}", bad);
        }
    }
}

#[test]
fn arm64_branch_sanity_and_pins() {
    for (src, opt) in [(SIMD_SRC, true), (LOOP_SRC, false), (DIV_SRC, false), (FENCE_SRC, false)] {
        let obj = compile_a64(src, larp::a64::A64Os::Linux, opt);
        let probs = branch_problems(&obj.code);
        assert!(probs.is_empty(), "branch problems: {:?}", probs);
    }
    // Division emits a cbz x17 (divisor in S2) guard with nonzero offset.
    let div = compile_a64(DIV_SRC, larp::a64::A64Os::Linux, false);
    let cbz_ok = words(&div.code).any(|w| {
        (w >> 24) & 0x7F == 0x34 && w & 31 == 17 && sext((w >> 5) & 0x7_FFFF, 19) != 0
    });
    assert!(cbz_ok, "div cbz guard missing/misencoded");
    // Checked i64 add emits b.vs (cond 6) with a clean cond field.
    let lp = compile_a64(LOOP_SRC, larp::a64::A64Os::Linux, false);
    assert!(
        has_masked(&lp.code, 0xFF00_001F, 0x5400_0006),
        "b.vs overflow branch missing or cond-corrupted"
    );
}

#[test]
fn arm64_sp_alignment() {
    let obj = compile_a64(SIMD_SRC, larp::a64::A64Os::Linux, true);
    let adjs = sp_adjustments(&obj.code);
    assert!(!adjs.is_empty(), "no sp adjustments found (vacuous scan)");
    for a in adjs {
        assert_eq!(a % 16, 0, "sp adjustment {a} not 16-byte aligned");
    }
}

#[test]
fn arm64_darwin_packing() {
    // 10th parameter (i32) is the 2nd stack argument. Linux passes
    // stack args in uniform 8-byte slots: callee loads it from
    // [x29,#24]. Darwin packs at natural size: [x29,#20] as w.
    let la = compile_a64(PACK_SRC, larp::a64::A64Os::Linux, false);
    let mac = compile_a64(PACK_SRC, larp::a64::A64Os::Darwin, false);
    assert!(words(&la.code).any(|w| w == 0xF940_0FB0), "linux ldr x16,[x29,#24] missing");
    assert!(!words(&la.code).any(|w| w == 0xB940_17B0), "linux must not pack");
    assert!(words(&mac.code).any(|w| w == 0xB940_17B0), "darwin ldr w16,[x29,#20] missing");
    assert!(!words(&mac.code).any(|w| w == 0xF940_0FB0), "darwin must not slot");
}

// ---------------------------------------------------------------------------
// CLI-level ELF / PE structure
// ---------------------------------------------------------------------------

#[test]
fn elf_arm64_structure() {
    let (_p, b) = build_cli(FENCE_SRC, Some("linux-arm64"), &[]);
    assert_eq!(&b[0..4], b"\x7fELF");
    assert_eq!(b[4], 2, "ELFCLASS64");
    assert_eq!(b[5], 1, "ELFDATA2LSB");
    assert_eq!(u16r(&b, 16), 2, "ET_EXEC");
    assert_eq!(u16r(&b, 18), 183, "EM_AARCH64");
    let entry = u64r(&b, 24);
    let phoff = u64r(&b, 32) as usize;
    let phentsize = u16r(&b, 54) as usize;
    let phnum = u16r(&b, 56) as usize;
    assert!(phnum >= 1);
    let mut found = false;
    for i in 0..phnum {
        let p = phoff + i * phentsize;
        if u32r(&b, p) != 1 {
            continue; // PT_LOAD
        }
        let flags = u32r(&b, p + 4);
        let off = u64r(&b, p + 8);
        let va = u64r(&b, p + 16);
        let filesz = u64r(&b, p + 32);
        let memsz = u64r(&b, p + 40);
        assert_eq!(va % 0x1000, off % 0x1000, "load congruence");
        assert!(filesz <= memsz);
        assert!((off + filesz) as usize <= b.len());
        if flags & 1 != 0 && entry >= va && entry < va + filesz {
            found = true;
            // _start begins with movz x29, #0.
            let foff = (off + (entry - va)) as usize;
            assert_eq!(u32r(&b, foff), 0xD280_001D);
        }
    }
    assert!(found, "entry not inside an executable PT_LOAD");
    // dmb ish x4 in the code region.
    let lo = 0x78usize;
    let dmb = (lo..b.len() - 3).step_by(4).filter(|&o| u32r(&b, o) == 0xD503_3BBF).count();
    assert_eq!(dmb, 4);
}

#[test]
fn pe_arm64_structure() {
    let (_p, b) = build_cli(FENCE_SRC, Some("win-arm64"), &[]);
    assert_eq!(&b[0..2], b"MZ");
    let pe = u32r(&b, 0x3c) as usize;
    assert_eq!(&b[pe..pe + 4], b"PE\0\0");
    assert_eq!(u16r(&b, pe + 4), 0xAA64, "IMAGE_FILE_MACHINE_ARM64");
    let nsects = u16r(&b, pe + 6) as usize;
    let opt = pe + 24;
    assert_eq!(u16r(&b, opt), 0x20B, "PE32+");
    assert_eq!(u64r(&b, opt + 24), 0x1400_0000, "image base");
    let entry_rva = u32r(&b, opt + 16);
    // Sections.
    let mut text: Option<(u32, u32, u32, u32)> = None; // va, vsz, rawptr, rawsz
    let mut names = Vec::new();
    for i in 0..nsects {
        let s = opt + 240 + i * 40;
        let name = b[s..s + 8].split(|&c| c == 0).next().unwrap();
        let name = String::from_utf8_lossy(name).into_owned();
        let vsz = u32r(&b, s + 8);
        let va = u32r(&b, s + 12);
        let rawsz = u32r(&b, s + 16);
        let rawptr = u32r(&b, s + 20);
        assert_eq!(va % 0x1000, 0);
        assert!((rawptr + rawsz) as usize <= b.len());
        if name == ".text" {
            text = Some((va, vsz, rawptr, rawsz));
        }
        names.push(name);
    }
    assert_eq!(names, [".text", ".rdata", ".idata"]);
    let (text_va, text_vsz, text_raw, _text_rawsz) = text.unwrap();
    assert_eq!(entry_rva, text_va);
    // Entry stub: bl entry; mov x0,x0; adrp x16; add x16; ldr x16,[x16]; br x16
    let s0 = text_raw as usize;
    let w0 = u32r(&b, s0);
    assert_eq!(w0 >> 26, 0x25, "bl opcode");
    let bl_target = text_va as i64 + sext(w0 & 0x03FF_FFFF, 26) * 4;
    assert!(bl_target >= text_va as i64 && bl_target < (text_va + text_vsz) as i64);
    assert_eq!(u32r(&b, s0 + 4), 0xAA00_03E0, "mov x0, x0");
    let wad = u32r(&b, s0 + 8);
    assert_eq!(wad & 31, 16, "adrp rd = x16");
    assert_eq!(wad & 0x9F00_001F, 0x9000_0010, "adrp class (op=1, 10000, rd=16)");
    assert_eq!(u32r(&b, s0 + 12) & 0xFFE0_03FF, 0x9100_0210 & 0xFFE0_03FF, "add x16,x16");
    assert_eq!(u32r(&b, s0 + 16), 0xF940_0210, "ldr x16,[x16]");
    assert_eq!(u32r(&b, s0 + 20), 0xD61F_0200, "br x16");
    // adrp+add must resolve to the IAT slot of import descriptor 0.
    let immlo = (wad >> 29) & 3;
    let immhi = (wad >> 5) & 0x7FFFF;
    let imm = sext(immlo | (immhi << 2), 21);
    let page = ((text_va + 8) & !0xFFF) as i64 + imm * 4096;
    let slot = page + ((u32r(&b, s0 + 12) >> 10) & 0xFFF) as i64;
    // Import directory.
    let idir_rva = u32r(&b, opt + 112 + 8);
    let idir_off = rva_to_off(&b, &text, opt, idir_rva, nsects).unwrap();
    let ilt_rva = u32r(&b, idir_off);
    let iat_rva = u32r(&b, idir_off + 16);
    assert_eq!(slot as u32, iat_rva, "stub targets IAT[0]");
    let mut imported = Vec::new();
    let mut k = 0usize;
    loop {
        let eoff = rva_to_off(&b, &text, opt, ilt_rva, nsects).unwrap() + k * 8;
        let v = u64r(&b, eoff);
        if v == 0 {
            break;
        }
        let noff = rva_to_off(&b, &text, opt, v as u32, nsects).unwrap();
        let end = b[noff + 2..].iter().position(|&c| c == 0).unwrap() + noff + 2;
        imported.push(String::from_utf8_lossy(&b[noff + 2..end]).into_owned());
        k += 1;
    }
    assert_eq!(imported, ["ExitProcess"]);
    assert!(
        !b.windows(12).any(|w| w == b"VirtualAlloc"),
        "fence program must not import VirtualAlloc"
    );
}

fn rva_to_off(
    b: &[u8],
    _text: &Option<(u32, u32, u32, u32)>,
    opt: usize,
    rva: u32,
    nsects: usize,
) -> Option<usize> {
    for i in 0..nsects {
        let s = opt + 240 + i * 40;
        let vsz = u32r(b, s + 8);
        let va = u32r(b, s + 12);
        let rawsz = u32r(b, s + 16);
        let rawptr = u32r(b, s + 20);
        if rva >= va && rva < va + vsz.max(rawsz) {
            return Some((rawptr + (rva - va)) as usize);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Mach-O strict parse + independent SHA-256
// ---------------------------------------------------------------------------

fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bitlen = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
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
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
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
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[i * 4..i * 4 + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{:02x}", x)).collect()
}

fn cstr(b: &[u8], at: usize) -> String {
    let end = b[at..].iter().position(|&c| c == 0).unwrap() + at;
    String::from_utf8_lossy(&b[at..end]).into_owned()
}

struct Seg {
    name: String,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    initprot: u32,
    maxprot: u32,
    sects: Vec<Sect>,
}
struct Sect {
    name: String,
    addr: u64,
    size: u64,
    offset: u32,
    flags: u32,
}

#[test]
fn macho_strict_parse() {
    // Pin the test-local SHA-256 against known answers first.
    assert_eq!(
        hex(&sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex(&sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    let (_p, b) = build_cli(FENCE_SRC, Some("mac-arm64"), &[]);
    assert_eq!(u32r(&b, 0), 0xFEED_FACF, "MH_MAGIC_64");
    assert_eq!(u32r(&b, 4), 0x0100_000C, "CPU_TYPE_ARM64");
    assert_eq!(u32r(&b, 8), 0, "CPU_SUBTYPE_ARM64_ALL");
    assert_eq!(u32r(&b, 12), 2, "MH_EXECUTE");
    let ncmds = u32r(&b, 16) as usize;
    let sizeofcmds = u32r(&b, 20) as usize;

    let mut segs: Vec<Seg> = Vec::new();
    let mut lcs: Vec<(u32, usize)> = Vec::new(); // (cmd, offset)
    let mut off = 32usize;
    for _ in 0..ncmds {
        let cmd = u32r(&b, off);
        let cmdsize = u32r(&b, off + 4) as usize;
        lcs.push((cmd, off));
        if cmd == 0x19 {
            // LC_SEGMENT_64
            let name = cstr(&b, off + 8);
            let vmaddr = u64r(&b, off + 24);
            let vmsize = u64r(&b, off + 32);
            let fileoff = u64r(&b, off + 40);
            let filesize = u64r(&b, off + 48);
            let maxprot = u32r(&b, off + 56);
            let initprot = u32r(&b, off + 60);
            let nsects = u32r(&b, off + 64) as usize;
            let mut sects = Vec::new();
            for j in 0..nsects {
                let s = off + 72 + j * 80;
                sects.push(Sect {
                    name: cstr(&b, s),
                    addr: u64r(&b, s + 32),
                    size: u64r(&b, s + 40),
                    offset: u32r(&b, s + 48),
                    flags: u32r(&b, s + 64),
                });
            }
            segs.push(Seg { name, vmaddr, vmsize, fileoff, filesize, initprot, maxprot, sects });
        }
        off += cmdsize;
    }
    assert_eq!(off, 32 + sizeofcmds, "load commands must tile the header exactly");

    let seg_names: Vec<&str> = segs.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(seg_names, ["__PAGEZERO", "__TEXT", "__DATA", "__LINKEDIT"]);
    assert_eq!(segs[0].vmaddr, 0);
    assert_eq!(segs[0].vmsize, 0x1_0000_0000);
    assert_eq!(segs[1].fileoff, 0);
    for s in &segs {
        if s.name == "__PAGEZERO" {
            continue;
        }
        assert_eq!(s.vmaddr % 0x4000, s.fileoff % 0x4000, "{} congruence", s.name);
        assert!((s.fileoff + s.filesize) as usize <= b.len(), "{} in file", s.name);
        assert_eq!(s.initprot & !s.maxprot, 0, "{} initprot subset", s.name);
        assert!(s.filesize <= s.vmsize, "{} filesize<=vmsize", s.name);
    }
    let textseg = &segs[1];
    let dataseg = &segs[2];
    let linkseg = &segs[3];
    let text_sect = &textseg.sects[0];
    assert_eq!(text_sect.name, "__text");
    assert_eq!(text_sect.flags & 0x8000_0400, 0x8000_0400, "pure+s_some instructions");
    // File-backed sections: addr agrees with segment VM/file mapping.
    for seg in [textseg, dataseg] {
        for sect in &seg.sects {
            if sect.flags & 0xFF != 1 {
                assert_eq!(sect.addr, seg.vmaddr + (sect.offset as u64 - seg.fileoff), "{}", sect.name);
            }
        }
    }
    let la_sect = &dataseg.sects[0];
    assert_eq!(la_sect.name, "__la_symbol_ptr");
    assert_eq!(la_sect.flags & 0xFF, 7, "S_LAZY_SYMBOL_POINTERS");
    assert_eq!(la_sect.size, 8);
    // lazy slot initial content: chained bind, ordinal 0, next 0.
    assert_eq!(u64r(&b, la_sect.offset as usize), 0x4000_0000_0000_0000);

    let lcfind = |cmd: u32| -> usize {
        lcs.iter().find(|&&(c, _)| c == cmd).map(|&(_, o)| o).unwrap_or(usize::MAX)
    };

    // LC_MAIN
    let main_lc = lcfind(0x8000_0028);
    assert_ne!(main_lc, usize::MAX);
    let entryoff = u64r(&b, main_lc + 8);
    assert!(entryoff >= text_sect.offset as u64);
    assert!(entryoff < text_sect.offset as u64 + text_sect.size);
    let entry_vmaddr = textseg.vmaddr + (entryoff - textseg.fileoff);

    // LC_BUILD_VERSION: platform macOS(1), minos/sdk 14.0.0, no tools
    let bv = lcfind(0x32);
    assert_ne!(bv, usize::MAX);
    assert_eq!(u32r(&b, bv + 8), 1);
    assert_eq!(u32r(&b, bv + 12), 0x000E_0000);
    assert_eq!(u32r(&b, bv + 16), 0x000E_0000);
    assert_eq!(u32r(&b, bv + 20), 0);

    // LC_DYLD_CHAINED_FIXUPS: header + starts + walk the DATA chain
    let cf = lcfind(0x8000_0034);
    assert_ne!(cf, usize::MAX);
    let cf_off = u32r(&b, cf + 8) as usize;
    let cf_size = u32r(&b, cf + 12) as usize;
    assert!(cf_off >= linkseg.fileoff as usize && cf_off + cf_size <= (linkseg.fileoff + linkseg.filesize) as usize);
    assert_eq!(u32r(&b, cf_off), 0, "fixups_version");
    let starts_off = u32r(&b, cf_off + 4) as usize;
    let imports_off = u32r(&b, cf_off + 8) as usize;
    let symbols_off = u32r(&b, cf_off + 12) as usize;
    let imports_count = u32r(&b, cf_off + 16);
    assert_eq!(imports_count, 1);
    assert_eq!(u32r(&b, cf_off + 20), 1, "DYLD_CHAINED_IMPORT");
    assert_eq!(u32r(&b, cf_off + 24), 0, "uncompressed symbols");
    let si = cf_off + starts_off;
    let seg_count = u32r(&b, si) as usize;
    assert_eq!(seg_count, segs.len());
    let mut data_starts_rel = 0u32;
    for k in 0..seg_count {
        let rel = u32r(&b, si + 4 + 4 * k);
        if segs[k].name == "__DATA" {
            data_starts_rel = rel;
        } else {
            assert_eq!(rel, 0, "no fixups expected in {}", segs[k].name);
        }
    }
    assert_ne!(data_starts_rel, 0);
    let ss = si + data_starts_rel as usize;
    assert_eq!(u32r(&b, ss) % 8, 0, "starts size 8-aligned");
    assert_eq!(u16r(&b, ss + 4), 0x1000, "chain page size");
    assert_eq!(u16r(&b, ss + 6), 1, "DYLD_CHAINED_PTR_ARM64E");
    assert_eq!(u64r(&b, ss + 8), dataseg.vmaddr - textseg.vmaddr, "segment_offset");
    assert_eq!(u32r(&b, ss + 16), 0, "max_valid_pointer");
    let page_count = u16r(&b, ss + 20) as usize;
    assert_eq!(page_count as u64, dataseg.vmsize / 0x1000);
    assert_eq!(u16r(&b, ss + 22), 0, "page 0 chain starts at 0");
    for k in 1..page_count {
        assert_eq!(u16r(&b, ss + 22 + 2 * k), 0xFFFF);
    }
    // Walk the chain: one bind (ordinal 0), terminating.
    let mut poff = u16r(&b, ss + 22) as usize;
    let mut steps = 0;
    loop {
        let w = u64r(&b, dataseg.fileoff as usize + poff);
        assert_eq!((w >> 62) & 3, 1, "bind=1 auth=0");
        assert_eq!(w & 0xFFFF, 0, "ordinal 0");
        assert_eq!((w >> 32) & 0x7FFFF, 0, "addend 0");
        let next = (w >> 51) & 0x7FF;
        steps += 1;
        if next == 0 {
            break;
        }
        poff += (next as usize) * 8;
        assert!(steps < 16);
    }
    assert_eq!(steps, 1);
    // Import entry 0: lib ordinal 1, not weak, name "_exit".
    let imp = u32r(&b, cf_off + imports_off);
    assert_eq!(imp & 0xFF, 1);
    assert_eq!((imp >> 8) & 1, 0);
    assert_eq!((imp >> 9) & 0x7F_FFFF, 0);
    assert_eq!(cstr(&b, cf_off + symbols_off), "_exit");

    // LC_DYLD_EXPORTS_TRIE: walk to _main
    let et = lcfind(0x8000_0033);
    assert_ne!(et, usize::MAX);
    let trie_off = u32r(&b, et + 8) as usize;
    let trie_size = u32r(&b, et + 12) as usize;
    assert!(trie_off >= linkseg.fileoff as usize && trie_off + trie_size <= (linkseg.fileoff + linkseg.filesize) as usize);
    let trie = &b[trie_off..trie_off + trie_size];
    let read_uleb = |bb: &[u8], p: &mut usize| -> u64 {
        let mut r: u64 = 0;
        let mut s = 0;
        loop {
            let x = bb[*p];
            *p += 1;
            r |= ((x & 0x7F) as u64) << s;
            s += 7;
            if x & 0x80 == 0 {
                break;
            }
        }
        r
    };
    fn walk_trie(trie: &[u8], node: usize, prefix: &str, found: &mut Vec<(String, u64, u64)>, read: &dyn Fn(&[u8], &mut usize) -> u64) {
        let mut p = node;
        let tsz = read(trie, &mut p);
        if tsz > 0 {
            let flags = read(trie, &mut p);
            let addr = read(trie, &mut p);
            found.push((prefix.to_string(), flags, addr));
            return;
        }
        let nch = trie[p];
        p += 1;
        for _ in 0..nch {
            let end = trie[p..].iter().position(|&c| c == 0).unwrap() + p;
            let label = String::from_utf8_lossy(&trie[p..end]).into_owned();
            p = end + 1;
            let child = read(trie, &mut p) as usize;
            walk_trie(trie, child, &format!("{}{}", prefix, label), found, read);
        }
    }
    let mut exports = Vec::new();
    walk_trie(trie, 0, "", &mut exports, &read_uleb);
    assert_eq!(exports.len(), 1);
    assert_eq!(exports[0].0, "_main");
    assert_eq!(exports[0].1, 0, "regular symbol flags");
    assert_eq!(exports[0].2, entry_vmaddr - textseg.vmaddr, "trie addr = image offset");

    // LC_SYMTAB + LC_DYSYMTAB
    let st = lcfind(0x2);
    assert_ne!(st, usize::MAX);
    let symoff = u32r(&b, st + 8) as usize;
    let nsyms = u32r(&b, st + 12) as usize;
    let stroff = u32r(&b, st + 16) as usize;
    let strsize = u32r(&b, st + 20) as usize;
    assert_eq!(nsyms, 2);
    assert!(symoff >= linkseg.fileoff as usize && symoff + nsyms * 16 <= (linkseg.fileoff + linkseg.filesize) as usize);
    assert!(stroff + strsize <= b.len());
    let str_name = |idx: u32| cstr(&b, stroff + idx as usize);
    // _main: N_SECT|N_EXT, section 1 (__text), value = entry vmaddr
    assert_eq!(str_name(u32r(&b, symoff)), "_main");
    assert_eq!(b[symoff + 4], 0x0F);
    assert_eq!(b[symoff + 5], 1);
    assert_eq!(u16r(&b, symoff + 6), 0);
    assert_eq!(u64r(&b, symoff + 8), entry_vmaddr);
    // _exit: N_UNDF|N_EXT, desc = lib 1 << 8 | lazy ref type 1
    assert_eq!(str_name(u32r(&b, symoff + 16)), "_exit");
    assert_eq!(b[symoff + 20], 0x01);
    assert_eq!(b[symoff + 21], 0);
    assert_eq!(u16r(&b, symoff + 22), 0x0101);
    assert_eq!(u64r(&b, symoff + 24), 0);
    let dy = lcfind(0xB);
    assert_ne!(dy, usize::MAX);
    let f: Vec<u32> = (0..18).map(|k| u32r(&b, dy + 8 + 4 * k)).collect();
    assert_eq!(f[0], 0);
    assert_eq!(f[1], 0);
    assert_eq!(f[3], 1, "nextdefsym");
    assert_eq!(f[4], 1, "iundefsym");
    assert_eq!(f[5], 1, "nundefsym");
    assert_eq!(f[13], 1, "nindirectsyms");
    for k in [6, 7, 8, 9, 10, 11, 14, 15, 16, 17] {
        assert_eq!(f[k], 0, "dysymtab[{}]", k);
    }
    let ind = f[12] as usize;
    assert!(ind >= linkseg.fileoff as usize && ind + 4 <= (linkseg.fileoff + linkseg.filesize) as usize);
    assert_eq!(u32r(&b, ind), 1, "indirect[0] -> _exit symtab index");

    // LC_CODE_SIGNATURE: SuperBlob + CodeDirectory + slot hashes
    let cs = lcfind(0x1D);
    assert_ne!(cs, usize::MAX);
    let sigoff = u32r(&b, cs + 8) as usize;
    let sigsize = u32r(&b, cs + 12) as usize;
    assert_eq!(sigoff % 16, 0, "signature 16-byte aligned");
    assert!(sigoff + sigsize <= (linkseg.fileoff + linkseg.filesize) as usize);
    assert_eq!(u32be(&b, sigoff), 0xFADE_0CC0, "CSMAGIC_EMBEDDED_SIGNATURE");
    assert_eq!(u32be(&b, sigoff + 4) as usize, sigsize);
    assert_eq!(u32be(&b, sigoff + 8), 1, "one blob");
    assert_eq!(u32be(&b, sigoff + 12), 0, "CSSLOT_CODEDIRECTORY");
    assert_eq!(u32be(&b, sigoff + 16), 20);
    let cd = sigoff + 20;
    assert_eq!(u32be(&b, cd), 0xFADE_0C02, "CSMAGIC_CODEDIRECTORY");
    assert_eq!(u32be(&b, cd + 4) as usize, sigsize - 20);
    assert_eq!(u32be(&b, cd + 8), 0x0002_0100, "version 2.1");
    assert_eq!(u32be(&b, cd + 12), 0x0002_0002, "CS_LINKER_SIGNED|CS_ADHOC");
    let hash_off = u32be(&b, cd + 16) as usize;
    let ident_off = u32be(&b, cd + 20) as usize;
    assert_eq!(u32be(&b, cd + 24), 0, "nSpecialSlots");
    let ncode = u32be(&b, cd + 28) as usize;
    let limit = u32be(&b, cd + 32) as usize;
    assert_eq!(limit, sigoff, "codeLimit = signature offset");
    assert_eq!(b[cd + 36], 32, "hashSize SHA-256");
    assert_eq!(b[cd + 37], 2, "hashType SHA256");
    assert_eq!(b[cd + 39], 12, "pageSize 2^12");
    assert_eq!(cstr(&b, cd + ident_off), "_main");
    assert_eq!(ncode, (limit + 4095) / 4096);
    for i in 0..ncode {
        let want = &b[cd + hash_off + i * 32..cd + hash_off + i * 32 + 32];
        let start = i * 4096;
        let end = ((i + 1) * 4096).min(limit);
        let got = sha256(&b[start..end]);
        assert_eq!(&got[..], want, "code slot {} hash", i);
    }

    // LC_UUID == sha256(__text bytes)[0..16]
    let uu = lcfind(0x1B);
    assert_ne!(uu, usize::MAX);
    let code = &b[text_sect.offset as usize..text_sect.offset as usize + text_sect.size as usize];
    let expect = sha256(code);
    assert_eq!(&b[uu + 8..uu + 24], &expect[..16]);
}

// ---------------------------------------------------------------------------
// target dispatch
// ---------------------------------------------------------------------------

#[test]
fn target_dispatch_and_sizes() {
    // All five targets build the fence probe.
    let mut sizes: Vec<(String, usize)> = Vec::new();
    for t in ["linux-x64", "win-x64", "linux-arm64", "win-arm64", "mac-arm64"] {
        let (_p, b) = build_cli(FENCE_SRC, Some(t), &[]);
        assert!(b.len() > 200, "{} size {}", t, b.len());
        sizes.push((t.to_string(), b.len()));
    }
    let get = |t: &str| sizes.iter().find(|(n, _)| n == t).unwrap().1;
    assert!(get("mac-arm64") > get("linux-arm64") * 10, "16 KiB alignment dominates");
    assert!(get("linux-arm64") < 4096);

    // Default (no --target) is linux-x64 and executes.
    let (p, _b) = build_cli(FENCE_SRC, None, &[]);
    assert_eq!(exec_bin(&p), 42);

    // Unknown target is a usage error.
    let srcp = write_src(FENCE_SRC);
    let o = larp()
        .args(["build", "--target=plan9", &srcp.to_string_lossy()])
        .output()
        .unwrap();
    assert!(!o.status.success());
    assert!(text(&o).contains("unknown --target plan9"), "{}", text(&o));
}

#[test]
fn fence_native_linux_x64_still_42() {
    // Sanity: the fence source executes on the host target.
    assert_eq!(run_native(FENCE_SRC, &[]), 42);
    assert_eq!(run_native(FENCE_SRC, &["--no-opt"]), 42);
}
