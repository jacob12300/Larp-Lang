//! AArch64 native code generation (M4B): direct machine-code emission
//! from checked IR, mirroring `x64.rs` semantics on the AAPCS64 /
//! Windows ARM64 ABIs. The register allocator (`regalloc.rs`) is
//! reused unchanged via `RegSet::aarch64`; SIMD loop detection
//! (`detect_simd`) is likewise shared with the x86-64 backend — only
//! instruction selection differs (NEON instead of SSE2).
//!
//! Encoding notes (all words little-endian, verified against a
//! disassembler during development):
//! * `x18` is NEVER emitted (platform-reserved on macOS/Windows);
//!   `x16`/`x17` are the only GPR scratches, `v30`/`v31` the only
//!   SIMD scratches (mirroring r10/r11 + xmm14/15 on x86-64).
//! * `x29` is the frame pointer; variable homes live at negative
//!   offsets from it and are addressed by materialising the home
//!   address into a scratch register (AArch64 unsigned-immediate
//!   loads cannot encode negative offsets from x29).
//! * A `fence` form lowers to `dmb ish` (full system-level ordering
//!   is an over-approximation of acq/rel/seq — always safe).
//! * Darwin (macOS) stack arguments smaller than 8 bytes are packed
//!   at natural alignment; Linux/Windows ARM64 use one 8-byte slot
//!   per stack argument.
use crate::check::*;
use crate::elf::{Fixup, FixupKind, ObjectFile, SymVal};
use crate::ir::*;
use crate::regalloc::*;
use crate::x64::{detect_simd, ArgLoc, BaseSrc, ColKind, CompileStats, FnStats, SimdPlan, VExpr};
use crate::{Ctx, LResult, TypeId};
use std::collections::HashMap;

/// Operating-system flavour of an AArch64 target. Linux and Darwin
/// share AAPCS64 (modulo Darwin stack packing); Windows uses the
/// positional Windows ARM64 arg rules.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum A64Os {
    Linux,
    Darwin,
    Windows,
}

impl A64Os {
    pub fn abi(&self) -> Abi {
        match self {
            A64Os::Linux | A64Os::Darwin => Abi::AAPCS64,
            A64Os::Windows => Abi::WinArm64,
        }
    }
    pub fn is_darwin(&self) -> bool {
        matches!(self, A64Os::Darwin)
    }
}

// Register numbers. x29 = fp, x30 = lr, sp = xzr-context 31.
const FP: u8 = 29;
const LR: u8 = 30;
const SP: u8 = 31;
const S1: u8 = 16; // scratch GPR 1 (x16)
const S2: u8 = 17; // scratch GPR 2 (x17)
const VS1: u8 = 30; // scratch vector 1 (v30)
const VS2: u8 = 31; // scratch vector 2 (v31)

// Condition codes (AArch64 encoding).
const CC_EQ: u32 = 0;
const CC_NE: u32 = 1;
const CC_HS: u32 = 2;
const CC_LO: u32 = 3;
const CC_PL: u32 = 5;
const CC_GE: u32 = 10;
const CC_LT: u32 = 11;
const CC_GT: u32 = 12;
const CC_LE: u32 = 13;
const CC_VS: u32 = 6;
const CC_VC: u32 = 7;
const CC_HI: u32 = 8;
const CC_LS: u32 = 9;

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Enc {
    buf: Vec<u8>,
    labels: HashMap<String, u64>,
    fixups: Vec<Fixup>,
    fresh: u32,
    /// Jump-table entries: (entry offset, arm label, table label).
    /// Patched at finish() to `arm - table` offsets.
    jt: Vec<(u32, String, String)>,
}

impl Enc {
    fn new() -> Enc {
        Enc::default()
    }
    fn w(&mut self, word: u32) {
        self.buf.extend_from_slice(&word.to_le_bytes());
    }
    fn mark(&mut self, name: &str) {
        self.labels.insert(name.to_string(), self.buf.len() as u64);
    }
    fn fresh_label(&mut self) -> String {
        self.fresh += 1;
        format!("__h{}", self.fresh)
    }
    fn here(&self) -> u32 {
        self.buf.len() as u32
    }
    fn fix(&mut self, off: u32, sym: &str, kind: FixupKind) {
        self.fixups.push(Fixup { off, sym: sym.to_string(), kind });
    }
    /// `bl sym` (call).
    fn call(&mut self, sym: &str) {
        let at = self.here();
        self.w(0x9400_0000);
        self.fix(at, sym, FixupKind::PcRel26);
    }
    /// `b sym`.
    fn jmp(&mut self, sym: &str) {
        let at = self.here();
        self.w(0x1400_0000);
        self.fix(at, sym, FixupKind::PcRel26);
    }
    /// `b.<cond> sym`.
    fn bcond(&mut self, cond: u32, sym: &str) {
        let at = self.here();
        self.w(0x5400_0000 | cond);
        self.fix(at, sym, FixupKind::PcRel19);
    }
    /// `cbz rt, sym`.
    fn cbz(&mut self, rt: u8, sym: &str) {
        let at = self.here();
        self.w(0xB400_0000 | (rt as u32));
        self.fix(at, sym, FixupKind::PcRel19);
    }
    /// `cbnz rt, sym`.
    fn cbnz(&mut self, rt: u8, sym: &str) {
        let at = self.here();
        self.w(0xB500_0000 | (rt as u32));
        self.fix(at, sym, FixupKind::PcRel19);
    }
    /// `adrp rd, sym` followed by `add rd, rd, #:lo12:sym`; both halves
    /// are recorded as fixups for the final writer.
    fn adrp_load_add(&mut self, rd: u8, sym: &str) {
        let at = self.here();
        self.w(0x9000_0000 | (rd as u32));
        self.fix(at, sym, FixupKind::AdrpPage21);
        let at2 = self.here();
        self.w(0x9100_0000 | ((rd as u32) << 5) | (rd as u32));
        self.fix(at2, sym, FixupKind::AdrpLo12);
    }
    /// Patch locally-defined branch targets; adrp pairs to local
    /// labels resolve immediately, everything else is returned.
    fn finish(mut self) -> (Vec<u8>, Vec<Fixup>, HashMap<String, u64>) {
        let mut rest = Vec::new();
        for fx in self.fixups {
            match self.labels.get(&fx.sym) {
                Some(&t) if fx.kind == FixupKind::PcRel26 => {
                    let rel = ((t as i64 - fx.off as i64) >> 2) as u32 & 0x03FF_FFFF;
                    let o = fx.off as usize;
                    let mut w = u32::from_le_bytes(self.buf[o..o + 4].try_into().unwrap());
                    w |= rel;
                    self.buf[o..o + 4].copy_from_slice(&w.to_le_bytes());
                }
                Some(&t) if fx.kind == FixupKind::PcRel19 => {
                    let rel = (((t as i64 - fx.off as i64) >> 2) as u32 & 0x7_FFFF) << 5;
                    let o = fx.off as usize;
                    let mut w = u32::from_le_bytes(self.buf[o..o + 4].try_into().unwrap());
                    w |= rel;
                    self.buf[o..o + 4].copy_from_slice(&w.to_le_bytes());
                }
                Some(&t) if fx.kind == FixupKind::AdrpPage21 => {
                    let delta = ((t >> 12) as i64 - (fx.off as u64 >> 12) as i64) as u64;
                    let o = fx.off as usize;
                    let mut w = u32::from_le_bytes(self.buf[o..o + 4].try_into().unwrap());
                    w |= (((delta & 3) as u32) << 29) | ((((delta >> 2) & 0x7_FFFF) as u32) << 5);
                    self.buf[o..o + 4].copy_from_slice(&w.to_le_bytes());
                }
                Some(&t) if fx.kind == FixupKind::AdrpLo12 => {
                    let o = fx.off as usize;
                    let mut w = u32::from_le_bytes(self.buf[o..o + 4].try_into().unwrap());
                    w |= ((t & 0xFFF) as u32) << 10;
                    self.buf[o..o + 4].copy_from_slice(&w.to_le_bytes());
                }
                _ => rest.push(fx),
            }
        }
        for (off, arm, tbl) in &self.jt {
            if let (Some(&a), Some(&t)) = (self.labels.get(arm), self.labels.get(tbl)) {
                let v = (a as i64 - t as i64) as i32;
                let o = *off as usize;
                self.buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        (self.buf, rest, self.labels)
    }
}

// ---------------------------------------------------------------------------
// Instruction helpers (verified encodings)
// ---------------------------------------------------------------------------

fn movz(e: &mut Enc, rd: u8, imm16: u16, shift: u32) {
    e.w(0xD280_0000 | (shift << 21) | ((imm16 as u32) << 5) | (rd as u32));
}
fn movn(e: &mut Enc, rd: u8, imm16: u16, shift: u32) {
    e.w(0x9280_0000 | (shift << 21) | ((imm16 as u32) << 5) | (rd as u32));
}
fn movk(e: &mut Enc, rd: u8, imm16: u16, shift: u32) {
    e.w(0xF280_0000 | (shift << 21) | ((imm16 as u32) << 5) | (rd as u32));
}

/// Materialise a full 64-bit constant (≤4 instructions).
fn mov_imm64(e: &mut Enc, rd: u8, v: u64) {
    if v == u64::MAX {
        movn(e, rd, 0, 0);
        return;
    }
    let mut started = false;
    for i in (0..4u32).rev() {
        let chunk = (v >> (i * 16)) as u16;
        if chunk == 0 && !started {
            continue;
        }
        if started {
            movk(e, rd, chunk, i);
        } else {
            movz(e, rd, chunk, i);
            started = true;
        }
    }
    if !started {
        movz(e, rd, 0, 0);
    }
}

/// Zero-extending 32-bit constant load.
fn mov_imm32z(e: &mut Enc, rd: u8, v: u32) {
    movz(e, rd, (v & 0xFFFF) as u16, 0);
    if v >> 16 != 0 {
        movk(e, rd, (v >> 16) as u16, 1);
    }
}
fn orr_rr(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0xAA00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn mov_rr(e: &mut Enc, rd: u8, rm: u8) {
    if rm == SP || rd == SP {
        // `mov rd, sp` is encoded as add.
        add_imm(e, rd, SP, 0);
    } else if rd != rm {
        orr_rr(e, rd, 31, rm);
    }
}
fn add_rr(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0x8B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn sub_rr(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0xCB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn and_rr(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0x8A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn eor_rr(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0xCA00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn adds_rr(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0xAB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn subs_rr(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0xEB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn cmp_rr(e: &mut Enc, rn: u8, rm: u8) {
    subs_rr(e, 31, rn, rm);
}
fn tst_rr(e: &mut Enc, rn: u8, rm: u8) {
    e.w(0xEA00_001F | ((rm as u32) << 16) | ((rn as u32) << 5));
}
fn add_imm(e: &mut Enc, rd: u8, rn: u8, imm: i64) {
    imm_chain(e, rd, rn, imm, true);
}
fn sub_imm(e: &mut Enc, rd: u8, rn: u8, imm: i64) {
    imm_chain(e, rd, rn, imm, false);
}
fn imm_chain(e: &mut Enc, rd: u8, rn: u8, imm: i64, is_add: bool) {
    if imm == 0 {
        // `add rd, rn, #0` (also correct when rn is sp).
        e.w(0x9100_0000 | ((rn as u32) << 5) | (rd as u32));
        return;
    }
    let mut cur = rn;
    let mut rest = imm;
    loop {
        if rest == 0 {
            break;
        }
        let (step, nrest) = if rest > 0 {
            (rest.min(4095), rest - rest.min(4095))
        } else {
            (rest.max(-4095), rest - rest.max(-4095))
        };
        let base: u32 = match (is_add, step >= 0) {
            (true, true) => 0x9100_0000,
            (true, false) => 0xD100_0000,
            (false, true) => 0xD100_0000,
            (false, false) => 0x9100_0000,
        };
        e.w(base | (((step.unsigned_abs()) as u32) << 10) | ((cur as u32) << 5) | (rd as u32));
        cur = rd;
        rest = nrest;
    }
}
fn cmp_imm(e: &mut Enc, rn: u8, imm: i64) {
    debug_assert!((-4095..=4095).contains(&imm));
    if imm >= 0 {
        e.w(0xF100_001F | (((imm as u32) & 0xFFF) << 10) | ((rn as u32) << 5));
    } else {
        e.w(0xB100_001F | (((-imm) as u32 & 0xFFF) << 10) | ((rn as u32) << 5));
    }
}
fn cmn_imm(e: &mut Enc, rn: u8, imm: i64) {
    if imm >= 0 {
        e.w(0xB100_001F | (((imm as u32) & 0xFFF) << 10) | ((rn as u32) << 5));
    } else {
        e.w(0xF100_001F | (((-imm) as u32 & 0xFFF) << 10) | ((rn as u32) << 5));
    }
}
fn lsl_imm(e: &mut Enc, rd: u8, rn: u8, n: u32) {
    if n == 0 {
        mov_rr(e, rd, rn);
        return;
    }
    e.w(0xD340_0000 | (((64 - n) & 63) << 16) | (63 << 10) | ((rn as u32) << 5) | (rd as u32));
}
fn lsr_imm(e: &mut Enc, rd: u8, rn: u8, n: u32) {
    if n == 0 {
        mov_rr(e, rd, rn);
        return;
    }
    e.w(0xD340_0000 | ((n & 63) << 16) | (63 << 10) | ((rn as u32) << 5) | (rd as u32));
}
fn lsl_reg(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0x9AC0_2000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn lsr_reg(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0x9AC0_2400 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn asr_reg(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0x9AC0_2800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn sbfx(e: &mut Enc, rd: u8, rn: u8, lsb: u32, width: u32) {
    e.w(0x9340_0000 | ((lsb & 63) << 16) | (((width - 1) & 63) << 10) | ((rn as u32) << 5) | (rd as u32));
}
fn ubfx(e: &mut Enc, rd: u8, rn: u8, lsb: u32, width: u32) {
    e.w(0xD340_0000 | ((lsb & 63) << 16) | (((width - 1) & 63) << 10) | ((rn as u32) << 5) | (rd as u32));
}
fn mul_rr(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    // MADD rd, rn, rm, xzr
    e.w(0x9B00_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn smull(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0x9B20_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn smulh(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0x9B40_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn umulh(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0x9BC0_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn sdiv(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0x9AC0_0C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn udiv(e: &mut Enc, rd: u8, rn: u8, rm: u8) {
    e.w(0x9AC0_0800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
}
fn rev64(e: &mut Enc, rd: u8, rn: u8) {
    e.w(0xDAC0_0C00 | ((rn as u32) << 5) | (rd as u32));
}
fn rev32w(e: &mut Enc, rd: u8, rn: u8) {
    e.w(0x5AC0_0800 | ((rn as u32) << 5) | (rd as u32));
}
fn rev16(e: &mut Enc, rd: u8, rn: u8) {
    e.w(0xDAC0_0400 | ((rn as u32) << 5) | (rd as u32));
}
fn cset(e: &mut Enc, rd: u8, cond: u32) {
    // CSINC rd, xzr, xzr, invert(cond)
    e.w(0x9A80_0400 | (31 << 16) | (((cond ^ 1) & 0xF) << 12) | (31 << 5) | (rd as u32));
}
fn mvn_rr(e: &mut Enc, rd: u8, rn: u8) {
    // ORN rd, xzr, rn
    e.w(0xAA20_0000 | ((rn as u32) << 16) | (31 << 5) | (rd as u32));
}

// Loads/stores, unsigned-immediate scaled forms. `off` must be a
// non-negative multiple of the access size with off/size <= 4095.
fn ldst_u(e: &mut Enc, base: u32, rt: u8, rn: u8, off: i32, size: i32) {
    debug_assert!(off >= 0 && off % size == 0 && off / size <= 4095);
    e.w(base | ((((off / size) as u32) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32));
}
fn ld_x(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0xF940_0000, rt, rn, off, 8);
}
fn st_x(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0xF900_0000, rt, rn, off, 8);
}
fn ld_w(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0xB940_0000, rt, rn, off, 4);
}
fn st_w(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0xB900_0000, rt, rn, off, 4);
}
fn ld_h(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0x7940_0000, rt, rn, off, 2);
}
fn st_h(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0x7900_0000, rt, rn, off, 2);
}
fn ld_b(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0x3940_0000, rt, rn, off, 1);
}
fn st_b(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0x3900_0000, rt, rn, off, 1);
}
fn ld_s(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0xBD40_0000, rt, rn, off, 4);
}
fn st_s(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0xBD00_0000, rt, rn, off, 4);
}
fn ld_d(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0xFD40_0000, rt, rn, off, 8);
}
fn st_d(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0xFD00_0000, rt, rn, off, 8);
}
fn ld_q(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0x3DC0_0000, rt, rn, off, 16);
}
fn st_q(e: &mut Enc, rt: u8, rn: u8, off: i32) {
    ldst_u(e, 0x3D80_0000, rt, rn, off, 16);
}
/// `ldr rt, [rn, rm, lsl #3]`.
fn ld_x_reg(e: &mut Enc, rt: u8, rn: u8, rm: u8) {
    e.w(0xF860_7800 | ((rn as u32) << 5) | ((rm as u32) << 16) | (rt as u32));
}
/// `ldrsw rt, [rn, rm, lsl #2]`.
fn ldsw_reg(e: &mut Enc, rt: u8, rn: u8, rm: u8) {
    e.w(0xB8A0_6800 | ((rn as u32) << 5) | ((rm as u32) << 16) | (rt as u32));
}
/// Unscaled 8-byte load/store (any signed byte offset in [-256, 255]
/// would fit ldur/stur; imm9 range is larger, checked by caller use).
/// Pair forms. `off` is a byte offset, multiple of 8, in [-512, 504].
fn stp_pre(e: &mut Enc, rt: u8, rt2: u8, rn: u8, off: i32) {
    e.w(0xA980_0000 | ((((off / 8) as u32) & 0x7F) << 15) | ((rt2 as u32) << 10) | ((rn as u32) << 5) | (rt as u32));
}
fn ldp_post(e: &mut Enc, rt: u8, rt2: u8, rn: u8, off: i32) {
    e.w(0xA8C0_0000 | ((((off / 8) as u32) & 0x7F) << 15) | ((rt2 as u32) << 10) | ((rn as u32) << 5) | (rt as u32));
}
fn ret(e: &mut Enc) {
    e.w(0xD65F_03C0);
}
fn br(e: &mut Enc, rn: u8) {
    e.w(0xD61F_0000 | ((rn as u32) << 5));
}
fn blr(e: &mut Enc, rn: u8) {
    e.w(0xD63F_0000 | ((rn as u32) << 5));
}
fn svc(e: &mut Enc, imm16: u16) {
    e.w(0xD400_0001 | ((imm16 as u32) << 5));
}
fn dmb_ish(e: &mut Enc) {
    e.w(0xD503_3BBF); // dmb ish (option 0xB in bits[11:8])
}

// FP scalar helpers. `d` selects the 64-bit form.
fn fmov_gpr_s(e: &mut Enc, vd: u8, rn: u8) {
    e.w(0x1E27_0000 | ((rn as u32) << 5) | (vd as u32));
}
fn fmov_gpr_d(e: &mut Enc, vd: u8, rn: u8) {
    e.w(0x9E67_0000 | ((rn as u32) << 5) | (vd as u32));
}
fn fcvt_d_s(e: &mut Enc, vd: u8, vn: u8) {
    e.w(0x1E22_C000 | ((vn as u32) << 5) | (vd as u32));
}
fn fcvt_s_d(e: &mut Enc, vd: u8, vn: u8) {
    e.w(0x1E62_4000 | ((vn as u32) << 5) | (vd as u32));
}
fn scvtf(e: &mut Enc, vd: u8, rn: u8, sf64: bool, dest_d: bool) {
    let mut w = 0x1E20_0000 | 0x2_0000;
    if sf64 {
        w |= 0x8000_0000;
    }
    if dest_d {
        w |= 0x40_0000;
    }
    e.w(w | ((rn as u32) << 5) | (vd as u32));
}
fn fcvtz(e: &mut Enc, rd: u8, vn: u8, sf64: bool, src_d: bool) {
    let mut w = 0x1E20_0000 | (3 << 19);
    if sf64 {
        w |= 0x8000_0000;
    }
    if src_d {
        w |= 0x40_0000;
    }
    e.w(w | ((vn as u32) << 5) | (rd as u32));
}
fn fcmp(e: &mut Enc, rn: u8, rm: u8, d: bool) {
    let mut w = 0x1E20_0000 | 0x2000 | ((rm as u32) << 16) | ((rn as u32) << 5);
    if d {
        w |= 0x40_0000;
    }
    e.w(w);
}
fn fp2(e: &mut Enc, vd: u8, vn: u8, vm: u8, d: bool, opc: u32) {
    let mut w = 0x1E20_0800 | (opc << 12) | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32);
    if d {
        w |= 0x40_0000;
    }
    e.w(w);
}
fn dup_vec(e: &mut Enc, vd: u8, vn: u8, bits: u32) {
    let imm5: u32 = if bits == 32 { 4 } else { 8 };
    e.w(0x4E00_0400 | (imm5 << 16) | ((vn as u32) << 5) | (vd as u32));
}
fn fadd_vec(e: &mut Enc, vd: u8, vn: u8, vm: u8, bits: u32) {
    let base = if bits == 32 { 0x4E22_D400 } else { 0x4E62_D400 };
    e.w(base | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32));
}
/// Integer ADD (vector, 4S): vd = vn + vm lane-wise.
/// AND (vector, 128-bit): vd.16b = vn.16b & vm.16b.
fn and_vec(e: &mut Enc, vd: u8, vn: u8, vm: u8) {
    e.w(0x4E20_1C00 | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32));
}
fn add_vec_s32(e: &mut Enc, vd: u8, vn: u8, vm: u8) {
    e.w(0x4EA0_8400 | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32));
}
/// SCVTF (vector, signed 32-bit lanes to f32): vd.4s = (float)vn.4s.
fn scvtf_vec_s32(e: &mut Enc, vd: u8, vn: u8) {
    e.w(0x4E21_D800 | ((vn as u32) << 5) | (vd as u32));
}
fn fsub_vec(e: &mut Enc, vd: u8, vn: u8, vm: u8, bits: u32) {
    let base = if bits == 32 { 0x4EA2_D400 } else { 0x4EE2_D400 };
    e.w(base | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32));
}
fn fmul_vec(e: &mut Enc, vd: u8, vn: u8, vm: u8, bits: u32) {
    let base = if bits == 32 { 0x6E22_DC00 } else { 0x6E62_DC00 };
    e.w(base | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32));
}

// ---------------------------------------------------------------------------
// Type/layout helpers (mirror `x64.rs` semantics)
// ---------------------------------------------------------------------------

fn mask_of(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}
fn is_block_ty(ctx: &Ctx, ty: TypeId) -> bool {
    matches!(ctx.types[ty.0 as usize], TypeInfo::Struct(_) | TypeInfo::Sum { .. })
}
fn home_size(ctx: &Ctx, ty: TypeId) -> u64 {
    if is_block_ty(ctx, ty) {
        type_size(ctx, ty).max(8)
    } else {
        8
    }
}
fn ret_is_agg(ctx: &Ctx, ty: TypeId) -> bool {
    matches!(
        ctx.types[ty.0 as usize],
        TypeInfo::Struct(_) | TypeInfo::Sum { .. } | TypeInfo::Slice { .. } | TypeInfo::Soa { .. } | TypeInfo::Aos { .. }
    )
}
fn param_class(ctx: &Ctx, p: &ParamInfo) -> bool {
    p.mode != Mode::Mut && scalar_of(ctx, p.ty).map_or(false, |s| s.float && !s.ptr)
}
fn align_up(v: i32, a: i32) -> i32 {
    ((v + a - 1) / a) * a
}

/// Stack-passed argument size in bytes (Darwin packing units).
fn arg_size(ctx: &Ctx, ty: TypeId) -> i32 {
    match scalar_of(ctx, ty) {
        Some(si) => (((si.bits + 7) / 8) as i32).clamp(1, 8),
        None => 8,
    }
}

/// AArch64 argument locations. AAPCS64 keeps independent int/float
/// counters and passes the indirect-result pointer in x8 (not counted
/// as an argument register); its locs[0] Gpr(8) entry is a marker for
/// sret. Windows ARM64 uses one positional counter (sret = position 0
/// in x0). Stack entries are numbered in passage order.
fn build_arg_locs_a64(ctx: &Ctx, params: &[ParamInfo], sret: bool, abi: Abi) -> Vec<ArgLoc> {
    let mut out = Vec::new();
    match abi {
        Abi::AAPCS64 => {
            let (mut gi, mut xi, mut si) = (0usize, 0usize, 0u32);
            if sret {
                out.push(ArgLoc::Gpr(8));
            }
            for p in params {
                if param_class(ctx, p) {
                    out.push(if xi < 8 { ArgLoc::Xmm(xi as u8) } else { ArgLoc::Stack(si) });
                    if xi >= 8 {
                        si += 1;
                    }
                    xi += 1;
                } else {
                    out.push(if gi < 8 { ArgLoc::Gpr(gi as u8) } else { ArgLoc::Stack(si) });
                    if gi >= 8 {
                        si += 1;
                    }
                    gi += 1;
                }
            }
        }
        Abi::WinArm64 => {
            let mut pos = 0usize;
            let mut si = 0u32;
            let push = |out: &mut Vec<ArgLoc>, is_xmm: bool, pos: &mut usize, si: &mut u32| {
                if *pos < 8 {
                    out.push(if is_xmm { ArgLoc::Xmm(*pos as u8) } else { ArgLoc::Gpr(*pos as u8) });
                } else {
                    out.push(ArgLoc::Stack(*si));
                    *si += 1;
                }
                *pos += 1;
            };
            if sret {
                push(&mut out, false, &mut pos, &mut si);
            }
            for p in params {
                let is_xmm = param_class(ctx, p);
                push(&mut out, is_xmm, &mut pos, &mut si);
            }
        }
        _ => unreachable!("aarch64 arg locs for a non-AArch64 ABI"),
    }
    out
}

/// Byte offsets of stack-passed arguments (indexed like `locs`).
/// Darwin packs sub-8-byte arguments at natural alignment; other
/// platforms use uniform 8-byte slots. Returns (offsets, total).
fn stack_offsets(ctx: &Ctx, params: &[ParamInfo], locs: &[ArgLoc], sret: bool, os: A64Os) -> (Vec<i32>, i32) {
    let off = if sret { 1 } else { 0 };
    let mut out = vec![0i32; locs.len()];
    let mut cur: i32 = 0;
    for (j, l) in locs.iter().enumerate() {
        if matches!(l, ArgLoc::Stack(_)) {
            let p = &params[j - off];
            if os.is_darwin() {
                let sz = arg_size(ctx, p.ty);
                cur = align_up(cur, sz.min(8));
                out[j] = cur;
                cur += sz;
            } else {
                out[j] = cur;
                cur += 8;
            }
        }
    }
    (out, cur)
}

fn clean_si(e: &mut Enc, d: u8, si: &ScalarInfo) {
    if si.float || si.ptr || si.bits >= 64 {
        return;
    }
    if si.signed {
        sbfx(e, d, d, 0, si.bits);
    } else {
        ubfx(e, d, d, 0, si.bits);
    }
}
fn clean_bits(e: &mut Enc, d: u8, bits: u32, signed: bool) {
    if bits >= 64 {
        return;
    }
    if signed {
        sbfx(e, d, d, 0, bits);
    } else {
        ubfx(e, d, d, 0, bits);
    }
}

/// Copy `size` bytes from `[srcreg]` to `[dstreg]` (both registers
/// hold addresses and are preserved). Uses S1/S2 as the data register
/// when free; otherwise parks both pointers on the stack.
fn memcpy_regs(e: &mut Enc, dst: u8, src: u8, size: u32) {
    if size == 0 {
        return;
    }
    let tmp = if dst != S1 && src != S1 {
        Some(S1)
    } else if dst != S2 && src != S2 {
        Some(S2)
    } else {
        None
    };
    if let Some(t) = tmp {
        if size <= 32760 {
            let mut off = 0i32;
            while off + 8 <= size as i32 {
                ld_x(e, t, src, off);
                st_x(e, t, dst, off);
                off += 8;
            }
            while off < size as i32 {
                ld_b(e, t, src, off);
                st_b(e, t, dst, off);
                off += 1;
            }
            return;
        }
    }
    // Parked path (also the >32KiB fallback): pointers at [sp], [sp+8].
    stp_pre(e, dst, src, SP, -16);
    let mut off = 0i32;
    while off < size as i32 {
        let chunk = (size as i32 - off).min(32760 - (off % 32768));
        let _ = chunk;
        // Address recompute per word (cold path).
        if off + 8 <= size as i32 {
            ld_x(e, S2, SP, 8);
            add_imm(e, S2, S2, off as i64);
            ld_x(e, S2, S2, 0);
            ld_x(e, S1, SP, 0);
            add_imm(e, S1, S1, off as i64);
            st_x(e, S2, S1, 0);
            off += 8;
        } else {
            ld_x(e, S2, SP, 8);
            add_imm(e, S2, S2, off as i64);
            ld_b(e, S2, S2, 0);
            ld_x(e, S1, SP, 0);
            add_imm(e, S1, S1, off as i64);
            st_b(e, S2, S1, 0);
            off += 1;
        }
    }
    add_imm(e, SP, SP, 16);
}

/// Zero `size` bytes at `[dstreg]` (register preserved).
fn memset_regs(e: &mut Enc, dst: u8, size: u32) {
    if size == 0 {
        return;
    }
    if size <= 32760 {
        let mut off = 0i32;
        while off + 8 <= size as i32 {
            st_x(e, 31, dst, off);
            off += 8;
        }
        while off < size as i32 {
            st_b(e, 31, dst, off);
            off += 1;
        }
        return;
    }
    stp_pre(e, dst, 31, SP, -16);
    let mut off = 0i32;
    while off < size as i32 {
        if off + 8 <= size as i32 {
            // addr = parked dst + off.
            ld_x(e, S1, SP, 0);
            add_imm(e, S1, S1, off as i64);
            st_x(e, 31, S1, 0);
            off += 8;
        } else {
            ld_x(e, S1, SP, 0);
            add_imm(e, S1, S1, off as i64);
            st_b(e, 31, S1, 0);
            off += 1;
        }
    }
    add_imm(e, SP, SP, 16);
}

/// Load the `bits`-wide little-endian field at `[base + bit_off/8]`
/// (bit_off % 8 may be nonzero) into `dst`, sign-extended if signed.
/// `dst` may alias `base` or either scratch register.
fn bitld_mem(e: &mut Enc, base: u8, bit_off: u32, bits: u32, signed: bool, dst: u8) {
    let byte = (bit_off / 8) as i64;
    let s = bit_off % 8;
    let breg = if dst == S2 { S1 } else { S2 };
    if breg != base {
        mov_rr(e, breg, base);
    }
    if byte != 0 {
        add_imm(e, breg, breg, byte);
    }
    ld_x(e, dst, breg, 0);
    if s > 0 {
        lsr_imm(e, dst, dst, s);
        if bits + s > 64 {
            add_imm(e, breg, breg, 8);
            ld_x(e, breg, breg, 0);
            lsl_imm(e, breg, breg, 64 - s);
            orr_rr(e, dst, dst, breg);
        }
    }
    clean_bits(e, dst, bits, signed);
}

/// Store the low `bits` of `val` at `[base + bit_off/8]` (read-modify-
/// write of the containing 64-bit word). Parks base/val on the stack,
/// so any register aliasing is safe.
fn bitst_mem(e: &mut Enc, base: u8, bit_off: u32, bits: u32, val: u8) {
    let byte = (bit_off / 8) as i64;
    let s = bit_off % 8;
    let mask: u64 = if bits >= 64 { u64::MAX << s } else { (((1u128 << bits) - 1) as u64) << s };
    stp_pre(e, base, val, SP, -16); // [sp]=base, [sp+8]=val
    ld_x(e, S2, SP, 0);
    if byte != 0 {
        add_imm(e, S2, S2, byte);
    }
    ld_x(e, S1, S2, 0);
    mov_imm64(e, S2, !mask);
    and_rr(e, S1, S1, S2);
    ld_x(e, S2, SP, 8);
    if s > 0 {
        lsl_imm(e, S2, S2, s);
    }
    orr_rr(e, S1, S1, S2);
    ld_x(e, S2, SP, 0);
    if byte != 0 {
        add_imm(e, S2, S2, byte);
    }
    st_x(e, S1, S2, 0);
    add_imm(e, SP, SP, 16);
}

#[derive(Clone, Copy)]
enum Src {
    Gpr(u8),
    Xmm(u8),
}

struct FnGenA<'a> {
    ctx: &'a Ctx,
    enc: &'a mut Enc,
    module: &'a Module,
    fidx: usize,
    entry: &'a FnInfo,
    ir: &'a IrFn,
    set: RegSet,
    os: A64Os,
    locs: Vec<Loc>,
    homes: Vec<i32>,
    nslots: usize,
    nparams: usize,
    sret: bool,
    sub_amt: i32,
    save_i_disp: i32,
    save_x_disp: i32,
    sret_disp: i32,
    callee_saved: Vec<u8>,
    uses_alloc: bool,
    allow_simd: bool,
    spills: u32,
    simd_loops: u32,
    frame_bytes: i32,
    transparent: crate::fxhash::FxHashMap<ValId, u32>,
    slice_ptrvals: crate::fxhash::FxHashSet<ValId>,
    flags_only: crate::fxhash::FxHashSet<ValId>,
    preserve_flags: crate::fxhash::FxHashSet<ValId>,
    sel_fuse: crate::fxhash::FxHashMap<ValId, (CmpOp, bool)>,
    bounds_seen: crate::fxhash::FxHashSet<(u32, u32)>,
    rodahdrs: &'a std::collections::HashMap<(String, u64, u64), String>,
}

impl<'a> FnGenA<'a> {
    fn var_ty(&self, v: usize) -> TypeId {
        if v < self.nslots {
            self.ir.slots[v].ty
        } else {
            self.ir.vals[v - self.nslots]
        }
    }
    fn slot_var(&self, s: u32) -> usize {
        s as usize
    }
    fn val_var(&self, v: ValId) -> usize {
        self.nslots + v.0 as usize
    }
    fn loc(&self, v: usize) -> Loc {
        self.locs.get(v).copied().unwrap_or(Loc::Mem)
    }
    fn home(&self, v: usize) -> i32 {
        self.homes.get(v).copied().unwrap_or(0)
    }
    fn tsym(&self, kind: &str) -> String {
        format!("__trap_{}", kind)
    }
    fn slot_deref(&self, v: usize, ty: TypeId) -> bool {
        v < self.nslots
            && self.ir.slots[v].mode == Mode::Mut
            && matches!(
                self.ctx.types[ty.0 as usize],
                TypeInfo::Scalar(_) | TypeInfo::Slice { .. } | TypeInfo::Soa { .. } | TypeInfo::Aos { .. }
            )
    }
    fn slot_is_mut(&self, v: usize) -> bool {
        v < self.nslots && self.ir.slots[v].mode == Mode::Mut
    }
    fn work_gpr(&self, v: usize) -> u8 {
        match self.loc(v) {
            Loc::Gpr(r) => r,
            _ => S1,
        }
    }
    fn work_xmm(&self, v: usize) -> u8 {
        match self.loc(v) {
            Loc::Xmm(r) => r,
            _ => VS1,
        }
    }
    /// Address of var `v`'s home (x29 + home(v)) into `reg`.
    fn home_addr(&mut self, v: usize, reg: u8) {
        add_imm(self.enc, reg, FP, self.home(v) as i64);
    }
    /// `str src, [x29 + disp]` (materialises the address in a scratch
    /// register distinct from `src`).
    fn st_disp(&mut self, src: u8, disp: i32) {
        let a = if src == S1 { S2 } else { S1 };
        add_imm(self.enc, a, FP, disp as i64);
        st_x(self.enc, src, a, 0);
    }
    fn ld_disp(&mut self, dst: u8, disp: i32) {
        let a = if dst == S1 { S2 } else { S1 };
        add_imm(self.enc, a, FP, disp as i64);
        ld_x(self.enc, dst, a, 0);
    }
    fn ld_home(&mut self, dst: u8, v: usize) {
        let a = if dst == S1 { S2 } else { S1 };
        self.home_addr(v, a);
        ld_x(self.enc, dst, a, 0);
    }
    fn st_home(&mut self, v: usize, src: u8) {
        let a = if src == S1 { S2 } else { S1 };
        self.home_addr(v, a);
        st_x(self.enc, src, a, 0);
    }

    fn load_gpr(&mut self, v: usize, dst: u8) {
        let ty = self.var_ty(v);
        if ty == unit_ty() {
            mov_imm32z(self.enc, dst, 0);
            return;
        }
        if self.slot_deref(v, ty) {
            match self.loc(v) {
                Loc::Gpr(r) => {
                    ld_x(self.enc, dst, r, 0);
                }
                _ => {
                    let pa = if dst == S1 { S2 } else { S1 };
                    self.ld_home(pa, v);
                    ld_x(self.enc, dst, pa, 0);
                }
            }
            return;
        }
        match self.loc(v) {
            Loc::Gpr(r) => {
                if r != dst {
                    mov_rr(self.enc, dst, r);
                }
            }
            _ => self.ld_home(dst, v),
        }
    }
    fn load_word(&mut self, v: usize, dst: u8) {
        match self.loc(v) {
            Loc::Gpr(r) => {
                if r != dst {
                    mov_rr(self.enc, dst, r);
                }
            }
            _ => self.ld_home(dst, v),
        }
    }
    fn store_gpr(&mut self, v: usize, src: u8) {
        let ty = self.var_ty(v);
        if self.slot_deref(v, ty) {
            match self.loc(v) {
                Loc::Gpr(r) => {
                    st_x(self.enc, src, r, 0);
                }
                _ => {
                    let pa = if src == S1 { S2 } else { S1 };
                    self.ld_home(pa, v);
                    st_x(self.enc, src, pa, 0);
                }
            }
            return;
        }
        match self.loc(v) {
            Loc::Gpr(r) => {
                if r != src {
                    mov_rr(self.enc, r, src);
                }
            }
            _ => self.st_home(v, src),
        }
    }
    fn store_word(&mut self, v: usize, src: u8) {
        match self.loc(v) {
            Loc::Gpr(r) => {
                if r != src {
                    mov_rr(self.enc, r, src);
                }
            }
            _ => self.st_home(v, src),
        }
    }
    fn fmov_vv(e: &mut Enc, vd: u8, vn: u8, bits: u32) {
        if bits == 32 {
            e.w(0x1E20_4000 | ((vn as u32) << 5) | (vd as u32));
        } else {
            e.w(0x1E60_4000 | ((vn as u32) << 5) | (vd as u32));
        }
    }
    fn load_xmm(&mut self, v: usize, dst: u8) {
        let ty = self.var_ty(v);
        let bits = scalar_of(self.ctx, ty).map_or(64, |s| s.bits);
        if self.slot_deref(v, ty) {
            match self.loc(v) {
                Loc::Gpr(r) => {
                    if bits == 32 {
                        ld_s(self.enc, dst, r, 0);
                    } else {
                        ld_d(self.enc, dst, r, 0);
                    }
                }
                _ => {
                    self.home_addr(v, S1);
                    if bits == 32 {
                        ld_s(self.enc, dst, S1, 0);
                    } else {
                        ld_d(self.enc, dst, S1, 0);
                    }
                }
            }
            return;
        }
        match self.loc(v) {
            Loc::Xmm(r) => {
                if r != dst {
                    Self::fmov_vv(self.enc, dst, r, bits);
                }
            }
            _ => {
                self.home_addr(v, S1);
                if bits == 32 {
                    ld_s(self.enc, dst, S1, 0);
                } else {
                    ld_d(self.enc, dst, S1, 0);
                }
            }
        }
    }
    fn store_xmm(&mut self, v: usize, src: u8) {
        let ty = self.var_ty(v);
        let bits = scalar_of(self.ctx, ty).map_or(64, |s| s.bits);
        if self.slot_deref(v, ty) {
            match self.loc(v) {
                Loc::Gpr(r) => {
                    if bits == 32 {
                        st_s(self.enc, src, r, 0);
                    } else {
                        st_d(self.enc, src, r, 0);
                    }
                }
                _ => {
                    self.home_addr(v, S1);
                    if bits == 32 {
                        st_s(self.enc, src, S1, 0);
                    } else {
                        st_d(self.enc, src, S1, 0);
                    }
                }
            }
            return;
        }
        match self.loc(v) {
            Loc::Xmm(r) => {
                if r != src {
                    Self::fmov_vv(self.enc, r, src, bits);
                }
            }
            _ => {
                self.home_addr(v, S1);
                if bits == 32 {
                    st_s(self.enc, src, S1, 0);
                } else {
                    st_d(self.enc, src, S1, 0);
                }
            }
        }
    }
    fn store_xmm_raw(&mut self, v: usize, src: u8) {
        let ty = self.var_ty(v);
        let bits = scalar_of(self.ctx, ty).map_or(64, |s| s.bits);
        match self.loc(v) {
            Loc::Xmm(r) => {
                if r != src {
                    Self::fmov_vv(self.enc, r, src, bits);
                }
            }
            _ => {
                self.home_addr(v, S1);
                if bits == 32 {
                    st_s(self.enc, src, S1, 0);
                } else {
                    st_d(self.enc, src, S1, 0);
                }
            }
        }
    }
    fn var_ptr(&mut self, v: usize, dst: u8) {
        let ty = self.var_ty(v);
        let inline_fixed = v < self.nslots
            && matches!(self.ctx.types[ty.0 as usize], TypeInfo::Fixed { .. })
            && !self.slot_is_mut(v);
        if inline_fixed {
            add_imm(self.enc, dst, FP, self.home(v) as i64);
        } else if is_block_ty(self.ctx, ty) && !self.slot_is_mut(v) {
            match self.loc(v) {
                Loc::Gpr(r) => {
                    if r != dst {
                        mov_rr(self.enc, dst, r);
                    }
                }
                _ => add_imm(self.enc, dst, FP, self.home(v) as i64),
            }
        } else {
            self.load_word(v, dst);
        }
    }
    fn agg_size(&self, v: usize) -> u32 {
        type_size(self.ctx, self.var_ty(v)) as u32
    }
    fn zero_home(&mut self, v: usize) {
        let size = self.agg_size(v);
        if size == 0 {
            return;
        }
        self.var_ptr(v, S1);
        memset_regs(self.enc, S1, size);
    }
}

impl<'a> FnGenA<'a> {
    /// Is `off` directly encodable as an unsigned immediate for an
    /// access of `size` bytes?
    fn off_ok(off: i32, size: i32) -> bool {
        off >= 0 && off % size == 0 && off / size <= 4095
    }

    /// Load scalar field `f` of the struct at `base` (register) out.
    fn load_field(&mut self, base: u8, f: &FieldInfo, out: Src) {
        let off = (f.bit_off / 8) as i32;
        let si = scalar_of(self.ctx, f.ty).unwrap();
        if si.float {
            if let Src::Xmm(xd) = out {
                if Self::off_ok(off, if si.bits == 32 { 4 } else { 8 }) {
                    if si.bits == 32 {
                        ld_s(self.enc, xd, base, off);
                    } else {
                        ld_d(self.enc, xd, base, off);
                    }
                } else {
                    let a = if base == S1 { S2 } else { S1 };
                    add_imm(self.enc, a, base, off as i64);
                    if si.bits == 32 {
                        ld_s(self.enc, xd, a, 0);
                    } else {
                        ld_d(self.enc, xd, a, 0);
                    }
                }
            }
            return;
        }
        let d = if let Src::Gpr(g) = out { g } else { S2 };
        if si.ptr {
            if Self::off_ok(off, 8) {
                ld_x(self.enc, d, base, off);
            } else {
                let a = if base == S1 { S2 } else { S1 };
                add_imm(self.enc, a, base, off as i64);
                ld_x(self.enc, d, a, 0);
            }
            return;
        }
        if si.wire.is_none() && (si.bits < 8 || f.bit_off % 8 != 0) {
            bitld_mem(self.enc, base, f.bit_off as u32, si.bits, si.signed, d);
            return;
        }
        let sz = ((si.bits + 7) / 8) as i32;
        match si.wire {
            Some(w) => {
                match sz {
                    2 => {
                        if Self::off_ok(off, 2) {
                            ld_h(self.enc, d, base, off);
                        } else {
                            let a = if base == S1 { S2 } else { S1 };
                            add_imm(self.enc, a, base, off as i64);
                            ld_h(self.enc, d, a, 0);
                        }
                        if w == Endian::Be {
                            rev16(self.enc, d, d);
                        }
                    }
                    4 => {
                        if Self::off_ok(off, 4) {
                            ld_w(self.enc, d, base, off);
                        } else {
                            let a = if base == S1 { S2 } else { S1 };
                            add_imm(self.enc, a, base, off as i64);
                            ld_w(self.enc, d, a, 0);
                        }
                        if w == Endian::Be {
                            rev32w(self.enc, d, d);
                        }
                    }
                    _ => {
                        if Self::off_ok(off, 8) {
                            ld_x(self.enc, d, base, off);
                        } else {
                            let a = if base == S1 { S2 } else { S1 };
                            add_imm(self.enc, a, base, off as i64);
                            ld_x(self.enc, d, a, 0);
                        }
                        if w == Endian::Be {
                            rev64(self.enc, d, d);
                        }
                    }
                }
            }
            None => match sz {
                1 | 2 | 4 | 8 => {
                    let (ok, a) = if Self::off_ok(off, sz) {
                        (true, base)
                    } else {
                        let a = if base == S1 { S2 } else { S1 };
                        add_imm(self.enc, a, base, off as i64);
                        (false, a)
                    };
                    let _ = ok;
                    match sz {
                        1 => ld_b(self.enc, d, a, 0),
                        2 => ld_h(self.enc, d, a, 0),
                        4 => ld_w(self.enc, d, a, 0),
                        _ => ld_x(self.enc, d, a, 0),
                    }
                }
                _ => {
                    // Odd widths (3, 5, 6, 7 bytes): byte assembly with
                    // the base parked on the stack (aliases safe).
                    sub_imm(self.enc, SP, SP, 16);
                    st_x(self.enc, base, SP, 0);
                    let bc = if d == S1 { S2 } else { S1 };
                    ld_x(self.enc, bc, SP, 0);
                    ld_b(self.enc, d, bc, off);
                    for i in 1..sz {
                        lsl_imm(self.enc, d, d, 8);
                        st_x(self.enc, d, SP, 8);
                        ld_x(self.enc, bc, SP, 0);
                        ld_b(self.enc, d, bc, off + i);
                        ld_x(self.enc, bc, SP, 8);
                        orr_rr(self.enc, d, d, bc);
                    }
                    add_imm(self.enc, SP, SP, 16);
                }
            },
        }
        clean_si(self.enc, d, &si);
    }

    /// Store scalar field `f` of the struct at `base` from `src`.
    fn store_field(&mut self, base: u8, f: &FieldInfo, src: Src) {
        let off = (f.bit_off / 8) as i32;
        let si = scalar_of(self.ctx, f.ty).unwrap();
        if si.float {
            if let Src::Xmm(x) = src {
                if Self::off_ok(off, if si.bits == 32 { 4 } else { 8 }) {
                    if si.bits == 32 {
                        st_s(self.enc, x, base, off);
                    } else {
                        st_d(self.enc, x, base, off);
                    }
                } else {
                    let a = if base == S1 { S2 } else { S1 };
                    add_imm(self.enc, a, base, off as i64);
                    if si.bits == 32 {
                        st_s(self.enc, x, a, 0);
                    } else {
                        st_d(self.enc, x, a, 0);
                    }
                }
            }
            return;
        }
        let val = if let Src::Gpr(g) = src { g } else { S2 };
        if si.wire.is_none() && !si.ptr && (si.bits < 8 || f.bit_off % 8 != 0) {
            bitst_mem(self.enc, base, f.bit_off as u32, si.bits, val);
            return;
        }
        let sz = ((si.bits + 7) / 8) as i32;
        let plain_int = si.wire.is_none() && !si.ptr && matches!(sz, 1 | 2 | 4 | 8);
        if plain_int {
            if Self::off_ok(off, sz) {
                match sz {
                    1 => st_b(self.enc, val, base, off),
                    2 => st_h(self.enc, val, base, off),
                    4 => st_w(self.enc, val, base, off),
                    _ => st_x(self.enc, val, base, off),
                }
            } else {
                // Address into a free scratch, or park val when both
                // scratches are occupied by base/val.
                if base != S1 && val != S1 {
                    add_imm(self.enc, S1, base, off as i64);
                    match sz {
                        1 => st_b(self.enc, val, S1, 0),
                        2 => st_h(self.enc, val, S1, 0),
                        4 => st_w(self.enc, val, S1, 0),
                        _ => st_x(self.enc, val, S1, 0),
                    }
                } else if base != S2 && val != S2 {
                    add_imm(self.enc, S2, base, off as i64);
                    match sz {
                        1 => st_b(self.enc, val, S2, 0),
                        2 => st_h(self.enc, val, S2, 0),
                        4 => st_w(self.enc, val, S2, 0),
                        _ => st_x(self.enc, val, S2, 0),
                    }
                } else {
                    sub_imm(self.enc, SP, SP, 16);
                    st_x(self.enc, val, SP, 0);
                    add_imm(self.enc, val, base, off as i64);
                    st_x(self.enc, val, SP, 8);
                    ld_x(self.enc, val, SP, 0);
                    ld_x(self.enc, base, SP, 8);
                    match sz {
                        1 => st_b(self.enc, val, base, 0),
                        2 => st_h(self.enc, val, base, 0),
                        4 => st_w(self.enc, val, base, 0),
                        _ => st_x(self.enc, val, base, 0),
                    }
                    add_imm(self.enc, SP, SP, 16);
                }
            }
            return;
        }
        // Byte-wise (wire types and odd sizes): base/val parked.
        sub_imm(self.enc, SP, SP, 16);
        st_x(self.enc, base, SP, 0);
        st_x(self.enc, val, SP, 8);
        for j in 0..sz {
            let shift = match si.wire {
                Some(Endian::Be) => (sz - 1 - j) * 8,
                _ => j * 8,
            };
            ld_x(self.enc, S2, SP, 8);
            if shift > 0 {
                lsr_imm(self.enc, S2, S2, shift as u32);
            }
            ld_x(self.enc, S1, SP, 0);
            if Self::off_ok(off + j, 1) {
                st_b(self.enc, S2, S1, off + j);
            } else {
                add_imm(self.enc, S1, S1, (off + j) as i64);
                st_b(self.enc, S2, S1, 0);
            }
        }
        add_imm(self.enc, SP, SP, 16);
    }

    /// Load one SoA column value. The column pointer is loaded from
    /// the header word for column `ci` of base var `bv` (SoA header:
    /// {n, col0, col1, ...}).
    fn col_load(&mut self, bv: usize, ci: usize, col: ColKind, si: &ScalarInfo, idx: ValId, out: Src) {
        // Column pointer into S1.
        self.load_gpr(bv, S1);
        ld_x(self.enc, S1, S1, (8 + 8 * ci) as i32);
        match col {
            ColKind::Packed(bits) if matches!(bits, 8 | 16 | 32 | 64) => {
                // Byte-aligned column: a direct scaled load replaces
                // the bit-offset extraction below. S1 holds colptr.
                let d = if let Src::Gpr(g) = out { g } else { S2 };
                self.load_gpr(self.val_var(idx), S2);
                let sh = (bits / 8).trailing_zeros();
                if sh > 0 {
                    lsl_imm(self.enc, S2, S2, sh);
                }
                add_rr(self.enc, S2, S2, S1);
                match bits {
                    8 => ld_b(self.enc, d, S2, 0),
                    16 => ld_h(self.enc, d, S2, 0),
                    32 => ld_w(self.enc, d, S2, 0),
                    _ => ld_x(self.enc, d, S2, 0),
                }
                if si.signed && bits < 64 {
                    clean_bits(self.enc, d, bits, true);
                }
            }
            ColKind::Packed(bits) => {
                // Compute into S1, park colptr/bitpos on the stack;
                // copy to the destination register at the end.
                // Frame: [sp]=colptr, [sp+8]=bitpos, [sp+16]=w0>>s,
                // [sp+24]=s then amt.
                sub_imm(self.enc, SP, SP, 32);
                st_x(self.enc, S1, SP, 0);
                self.load_gpr(self.val_var(idx), S1);
                self.mul_bits_const(S1, bits);
                st_x(self.enc, S1, SP, 8);
                lsr_imm(self.enc, S1, S1, 3);
                ld_x(self.enc, S2, SP, 0);
                add_rr(self.enc, S1, S1, S2);
                ld_x(self.enc, S1, S1, 0);
                ld_x(self.enc, S2, SP, 8);
                ubfx(self.enc, S2, S2, 0, 3);
                st_x(self.enc, S2, SP, 24);
                let done = self.enc.fresh_label();
                self.enc.cbz(S2, &done);
                lsr_reg(self.enc, S1, S1, S2);
                if bits < 64 {
                    cmp_imm(self.enc, S2, (64 - bits) as i64);
                    self.enc.bcond(CC_LS, &done);
                }
                st_x(self.enc, S1, SP, 16);
                ld_x(self.enc, S2, SP, 24);
                mov_imm32z(self.enc, S1, 64);
                sub_rr(self.enc, S1, S1, S2);
                st_x(self.enc, S1, SP, 24);
                ld_x(self.enc, S1, SP, 0);
                ld_x(self.enc, S2, SP, 8);
                lsr_imm(self.enc, S2, S2, 3);
                add_rr(self.enc, S1, S1, S2);
                add_imm(self.enc, S1, S1, 8);
                ld_x(self.enc, S1, S1, 0);
                ld_x(self.enc, S2, SP, 24);
                lsl_reg(self.enc, S1, S1, S2);
                ld_x(self.enc, S2, SP, 16);
                orr_rr(self.enc, S1, S1, S2);
                self.enc.mark(&done);
                clean_bits(self.enc, S1, bits, si.signed);
                add_imm(self.enc, SP, SP, 32);
                if let Src::Gpr(d) = out {
                    if d != S1 {
                        mov_rr(self.enc, d, S1);
                    }
                }
            }
            ColKind::Slot(bits) => {
                let d = if let Src::Gpr(g) = out { g } else { S2 };
                self.load_gpr(self.val_var(idx), S2);
                ld_x_reg(self.enc, d, S1, S2);
                clean_bits(self.enc, d, bits, si.signed);
            }
            ColKind::F32 | ColKind::F64 => {
                let xd = if let Src::Xmm(x) = out { x } else { VS1 };
                self.load_gpr(self.val_var(idx), S2);
                if si.bits == 32 {
                    lsl_imm(self.enc, S2, S2, 2);
                } else {
                    lsl_imm(self.enc, S2, S2, 3);
                }
                add_rr(self.enc, S2, S2, S1);
                if si.bits == 32 {
                    ld_s(self.enc, xd, S2, 0);
                } else {
                    ld_d(self.enc, xd, S2, 0);
                }
            }
        }
    }

    /// `rd *= bits` where bits is a compile-time column width.
    fn mul_bits_const(&mut self, rd: u8, bits: u32) {
        if bits == 1 {
            return;
        }
        if bits.is_power_of_two() {
            lsl_imm(self.enc, rd, rd, bits.trailing_zeros());
        } else {
            let t = if rd == S1 { S2 } else { S1 };
            mov_imm64(self.enc, t, bits as u64);
            mul_rr(self.enc, rd, rd, t);
        }
    }

    /// Store one SoA column value; the value temp lives at `[sp+16]`
    /// in a 48-byte frame the caller pushed (`sub sp, #48`):
    /// [sp]=colptr, [sp+8]=bitpos/idx, [sp+16]=value, [sp+24]=addr,
    /// [sp+32]=tmp.
    fn col_store_tmp(&mut self, bv: usize, ci: usize, col: ColKind, si: &ScalarInfo, idx: ValId) {
        match col {
            ColKind::Packed(bits) if matches!(bits, 8 | 16 | 32 | 64) => {
                // Byte-aligned column: a direct scaled store of the
                // value temp's low bits/8 bytes.
                self.load_gpr(bv, S1);
                ld_x(self.enc, S1, S1, (8 + 8 * ci) as i32);
                self.load_gpr(self.val_var(idx), S2);
                let sh = (bits / 8).trailing_zeros();
                if sh > 0 {
                    lsl_imm(self.enc, S2, S2, sh);
                }
                add_rr(self.enc, S2, S2, S1);
                ld_x(self.enc, S1, SP, 16);
                match bits {
                    8 => st_b(self.enc, S1, S2, 0),
                    16 => st_h(self.enc, S1, S2, 0),
                    32 => st_w(self.enc, S1, S2, 0),
                    _ => st_x(self.enc, S1, S2, 0),
                }
            }
            ColKind::Packed(bits) => {
                // colptr -> [sp]
                self.load_gpr(bv, S1);
                ld_x(self.enc, S1, S1, (8 + 8 * ci) as i32);
                st_x(self.enc, S1, SP, 0);
                // bitpos -> [sp+8]
                self.load_gpr(self.val_var(idx), S1);
                self.mul_bits_const(S1, bits);
                st_x(self.enc, S1, SP, 8);
                // addr -> [sp+24]
                lsr_imm(self.enc, S1, S1, 3);
                ld_x(self.enc, S2, SP, 0);
                add_rr(self.enc, S1, S1, S2);
                st_x(self.enc, S1, SP, 24);
                // s -> [sp+32]
                ld_x(self.enc, S1, SP, 8);
                ubfx(self.enc, S1, S1, 0, 3);
                st_x(self.enc, S1, SP, 32);
                // fieldmask = maskbits << s; S2 = ~fieldmask
                mov_imm64(self.enc, S2, mask_of(bits));
                ld_x(self.enc, S1, SP, 32);
                lsl_reg(self.enc, S2, S2, S1);
                mvn_rr(self.enc, S2, S2);
                // cleared = w0 & ~fieldmask -> [sp+32]
                ld_x(self.enc, S1, SP, 24);
                ld_x(self.enc, S1, S1, 0);
                and_rr(self.enc, S1, S1, S2);
                st_x(self.enc, S1, SP, 32);
                // result = cleared | (val << s)
                ld_x(self.enc, S2, SP, 16);
                ld_x(self.enc, S1, SP, 8);
                ubfx(self.enc, S1, S1, 0, 3);
                lsl_reg(self.enc, S2, S2, S1);
                ld_x(self.enc, S1, SP, 32);
                orr_rr(self.enc, S1, S1, S2);
                ld_x(self.enc, S2, SP, 24);
                st_x(self.enc, S1, S2, 0);
                if bits > 57 {
                    // A wide packed element may straddle into the
                    // next word: bits2 = s + bits - 64 low bits of
                    // the value land at [addr+8]. Frame slots: the
                    // cleared word at [sp+32] and addr at [sp+24]
                    // are dead after the store above.
                    let done = self.enc.fresh_label();
                    ld_x(self.enc, S1, SP, 8);
                    ubfx(self.enc, S1, S1, 0, 3); // s
                    cmp_imm(self.enc, S1, (64 - bits) as i64);
                    self.enc.bcond(CC_LS, &done); // s <= 64-bits: no spill
                    sub_imm(self.enc, S1, S1, (64 - bits) as i64); // bits2
                    st_x(self.enc, S1, SP, 8); // park bits2 (bitpos dead)
                    ld_x(self.enc, S1, SP, 24);
                    add_imm(self.enc, S1, S1, 8);
                    st_x(self.enc, S1, SP, 32); // park addr+8
                    ld_x(self.enc, S1, SP, 8);
                    mov_imm32z(self.enc, S2, 1);
                    lsl_reg(self.enc, S2, S2, S1);
                    sub_imm(self.enc, S2, S2, 1);
                    mvn_rr(self.enc, S2, S2); // ~mask2
                    ld_x(self.enc, S1, SP, 32);
                    ld_x(self.enc, S1, S1, 0);
                    and_rr(self.enc, S1, S1, S2);
                    st_x(self.enc, S1, SP, 24); // park cleared w1 (addr dead)
                    // shifted = val >> (bits - bits2)
                    ld_x(self.enc, S1, SP, 8);
                    mov_imm64(self.enc, S2, bits as u64);
                    sub_rr(self.enc, S2, S2, S1);
                    ld_x(self.enc, S1, SP, 16);
                    lsr_reg(self.enc, S1, S1, S2);
                    ld_x(self.enc, S2, SP, 24);
                    orr_rr(self.enc, S1, S1, S2);
                    ld_x(self.enc, S2, SP, 32);
                    st_x(self.enc, S1, S2, 0);
                    self.enc.mark(&done);
                }
            }
            ColKind::Slot(bits) => {
                // idx parked at [sp+8]; value masked in place at [sp+16].
                self.load_gpr(self.val_var(idx), S1);
                st_x(self.enc, S1, SP, 8);
                if bits < 64 {
                    ld_x(self.enc, S2, SP, 16);
                    mov_imm64(self.enc, S1, mask_of(bits));
                    and_rr(self.enc, S2, S2, S1);
                    st_x(self.enc, S2, SP, 16);
                }
                // addr = colptr + idx*8 -> S1
                ld_x(self.enc, S1, SP, 8);
                lsl_imm(self.enc, S1, S1, 3);
                st_x(self.enc, S1, SP, 24);
                self.load_gpr(bv, S1);
                ld_x(self.enc, S1, S1, (8 + 8 * ci) as i32);
                ld_x(self.enc, S2, SP, 24);
                add_rr(self.enc, S1, S1, S2);
                ld_x(self.enc, S2, SP, 16);
                st_x(self.enc, S2, S1, 0);
            }
            ColKind::F32 | ColKind::F64 => {
                self.load_gpr(self.val_var(idx), S1);
                if si.bits == 32 {
                    lsl_imm(self.enc, S1, S1, 2);
                } else {
                    lsl_imm(self.enc, S1, S1, 3);
                }
                self.load_gpr(bv, S2);
                ld_x(self.enc, S2, S2, (8 + 8 * ci) as i32);
                add_rr(self.enc, S1, S1, S2);
                ld_d(self.enc, VS1, SP, 16);
                if si.bits == 32 {
                    st_s(self.enc, VS1, S1, 0);
                } else {
                    st_d(self.enc, VS1, S1, 0);
                }
            }
        }
    }

    /// Element address for Aos/Fixed/Slice bases: `addr_reg` gets
    /// base_ptr(base) + idx*esz. `base` reg holds the data pointer.
    fn elem_addr(&mut self, base: u8, idx: ValId, esize: u64, dst: u8) {
        match esize {
            1 => {
                self.load_gpr(self.val_var(idx), S2);
                add_rr(self.enc, dst, base, S2);
            }
            2 | 4 | 8 => {
                self.load_gpr(self.val_var(idx), S2);
                lsl_imm(self.enc, S2, S2, esize.trailing_zeros());
                add_rr(self.enc, dst, base, S2);
            }
            _ => {
                // Park base (dst may alias it), then idx*esz + base.
                sub_imm(self.enc, SP, SP, 16);
                st_x(self.enc, base, SP, 0);
                self.load_gpr(self.val_var(idx), dst);
                let t = if dst == S1 { S2 } else { S1 };
                mov_imm64(self.enc, t, esize);
                mul_rr(self.enc, dst, dst, t);
                ld_x(self.enc, t, SP, 0);
                add_rr(self.enc, dst, dst, t);
                add_imm(self.enc, SP, SP, 16);
            }
        }
    }

    fn elem_ptr(&mut self, basevar: usize, idx: ValId, esize: u64, dst: u8) {
        let bty = self.var_ty(basevar);
        match &self.ctx.types[bty.0 as usize] {
            TypeInfo::Fixed { .. } => {
                self.var_ptr(basevar, S1);
            }
            TypeInfo::Aos { .. } => {
                self.load_gpr(basevar, S1);
                ld_x(self.enc, S1, S1, 8);
            }
            TypeInfo::Slice { .. } => {
                self.load_gpr(basevar, S1);
                ld_x(self.enc, S1, S1, 0);
            }
            _ => unreachable!("elem_ptr on non-buffer base"),
        }
        self.elem_addr(S1, idx, esize, dst);
    }

    /// Load scalar elem `si` at `[ptr+off]` into `out`.
    fn load_elem_si(&mut self, ptr: u8, off: i32, si: &ScalarInfo, out: Src) {
        if si.float {
            if let Src::Xmm(x) = out {
                if Self::off_ok(off, if si.bits == 32 { 4 } else { 8 }) {
                    if si.bits == 32 {
                        ld_s(self.enc, x, ptr, off);
                    } else {
                        ld_d(self.enc, x, ptr, off);
                    }
                } else {
                    let a = if ptr == S1 { S2 } else { S1 };
                    add_imm(self.enc, a, ptr, off as i64);
                    if si.bits == 32 {
                        ld_s(self.enc, x, a, 0);
                    } else {
                        ld_d(self.enc, x, a, 0);
                    }
                }
            }
            return;
        }
        let d = if let Src::Gpr(g) = out { g } else { S2 };
        if si.ptr {
            if Self::off_ok(off, 8) {
                ld_x(self.enc, d, ptr, off);
            } else {
                let a = if ptr == S1 { S2 } else { S1 };
                add_imm(self.enc, a, ptr, off as i64);
                ld_x(self.enc, d, a, 0);
            }
            return;
        }
        let sz = ((si.bits + 7) / 8) as i32;
        let (a, direct) = if Self::off_ok(off, sz.max(1)) {
            (ptr, true)
        } else {
            let a = if ptr == S1 { S2 } else { S1 };
            add_imm(self.enc, a, ptr, off as i64);
            (a, false)
        };
        let _ = direct;
        match si.wire {
            Some(w) => {
                match sz {
                    2 => ld_h(self.enc, d, a, 0),
                    4 => ld_w(self.enc, d, a, 0),
                    _ => ld_x(self.enc, d, a, 0),
                }
                if w == Endian::Be {
                    match si.bits {
                        16 => rev16(self.enc, d, d),
                        32 => rev32w(self.enc, d, d),
                        _ => rev64(self.enc, d, d),
                    }
                }
            }
            None => match sz {
                1 => ld_b(self.enc, d, a, 0),
                2 => ld_h(self.enc, d, a, 0),
                4 => ld_w(self.enc, d, a, 0),
                8 => ld_x(self.enc, d, a, 0),
                _ => {
                    // Odd widths: byte assembly (rare path).
                    sub_imm(self.enc, SP, SP, 16);
                    st_x(self.enc, a, SP, 0);
                    let bc = if d == S1 { S2 } else { S1 };
                    ld_x(self.enc, bc, SP, 0);
                    ld_b(self.enc, d, bc, off);
                    for i in 1..sz {
                        lsl_imm(self.enc, d, d, 8);
                        st_x(self.enc, d, SP, 8);
                        ld_x(self.enc, bc, SP, 0);
                        ld_b(self.enc, d, bc, off + i);
                        ld_x(self.enc, bc, SP, 8);
                        orr_rr(self.enc, d, d, bc);
                    }
                    add_imm(self.enc, SP, SP, 16);
                }
            },
        }
        clean_si(self.enc, d, si);
    }

    /// Store scalar elem `si` from `src` at `[ptr+off]`.
    fn store_elem_si(&mut self, ptr: u8, off: i32, si: &ScalarInfo, src: Src) {
        if si.float {
            if let Src::Xmm(x) = src {
                if Self::off_ok(off, if si.bits == 32 { 4 } else { 8 }) {
                    if si.bits == 32 {
                        st_s(self.enc, x, ptr, off);
                    } else {
                        st_d(self.enc, x, ptr, off);
                    }
                } else {
                    let a = if ptr == S1 { S2 } else { S1 };
                    add_imm(self.enc, a, ptr, off as i64);
                    if si.bits == 32 {
                        st_s(self.enc, x, a, 0);
                    } else {
                        st_d(self.enc, x, a, 0);
                    }
                }
            }
            return;
        }
        let val = if let Src::Gpr(g) = src { g } else { S2 };
        let sz = ((si.bits + 7) / 8) as i32;
        let plain = si.wire.is_none() && !si.ptr && matches!(sz, 1 | 2 | 4 | 8);
        if plain {
            if Self::off_ok(off, sz) {
                match sz {
                    1 => st_b(self.enc, val, ptr, off),
                    2 => st_h(self.enc, val, ptr, off),
                    4 => st_w(self.enc, val, ptr, off),
                    _ => st_x(self.enc, val, ptr, off),
                }
            } else {
                // Address in a free scratch, else park val.
                if ptr != S1 && val != S1 {
                    add_imm(self.enc, S1, ptr, off as i64);
                    match sz {
                        1 => st_b(self.enc, val, S1, 0),
                        2 => st_h(self.enc, val, S1, 0),
                        4 => st_w(self.enc, val, S1, 0),
                        _ => st_x(self.enc, val, S1, 0),
                    }
                } else if ptr != S2 && val != S2 {
                    add_imm(self.enc, S2, ptr, off as i64);
                    match sz {
                        1 => st_b(self.enc, val, S2, 0),
                        2 => st_h(self.enc, val, S2, 0),
                        4 => st_w(self.enc, val, S2, 0),
                        _ => st_x(self.enc, val, S2, 0),
                    }
                } else {
                    sub_imm(self.enc, SP, SP, 16);
                    st_x(self.enc, val, SP, 0);
                    add_imm(self.enc, val, ptr, off as i64);
                    st_x(self.enc, val, SP, 8);
                    ld_x(self.enc, val, SP, 0);
                    ld_x(self.enc, ptr, SP, 8);
                    match sz {
                        1 => st_b(self.enc, val, ptr, 0),
                        2 => st_h(self.enc, val, ptr, 0),
                        4 => st_w(self.enc, val, ptr, 0),
                        _ => st_x(self.enc, val, ptr, 0),
                    }
                    add_imm(self.enc, SP, SP, 16);
                }
            }
            return;
        }
        // Byte-wise (wire types and odd sizes): ptr/val parked.
        sub_imm(self.enc, SP, SP, 16);
        st_x(self.enc, ptr, SP, 0);
        st_x(self.enc, val, SP, 8);
        for j in 0..sz {
            let shift = match si.wire {
                Some(Endian::Be) => (sz - 1 - j) * 8,
                _ => j * 8,
            };
            ld_x(self.enc, S2, SP, 8);
            if shift > 0 {
                lsr_imm(self.enc, S2, S2, shift as u32);
            }
            ld_x(self.enc, S1, SP, 0);
            if Self::off_ok(off + j, 1) {
                st_b(self.enc, S2, S1, off + j);
            } else {
                add_imm(self.enc, S1, S1, (off + j) as i64);
                st_b(self.enc, S2, S1, 0);
            }
        }
        add_imm(self.enc, SP, SP, 16);
    }

    fn copy_agg_vars(&mut self, src: usize, dst: usize) {
        let size = self.agg_size(src);
        if size == 0 {
            return;
        }
        self.var_ptr(dst, S2);
        self.var_ptr(src, S1);
        memcpy_regs(self.enc, S2, S1, size);
    }
    fn res_work_gpr(&self, r: ValId) -> u8 {
        self.work_gpr(self.val_var(r))
    }
    fn res_work_xmm(&self, r: ValId) -> u8 {
        self.work_xmm(self.val_var(r))
    }
    fn finish_gpr(&mut self, r: ValId, reg: u8) {
        self.store_gpr(self.val_var(r), reg);
    }
    fn finish_xmm(&mut self, r: ValId, reg: u8) {
        self.store_xmm(self.val_var(r), reg);
    }
}

impl<'a> FnGenA<'a> {
    fn mov_i64(&mut self, reg: u8, v: i64) {
        mov_imm64(self.enc, reg, v as u64);
    }

    fn gen_ins(&mut self, ins: &Ins) {
        match &ins.op {
            Op::IndexSt { .. } | Op::FieldSt { .. } | Op::BitSt { .. } | Op::Call { .. } | Op::Syscall { .. } | Op::Addr { .. } => self.bounds_seen.clear(),
            _ => {}
        }
        match &ins.op {
            Op::Syscall { nr, args } => self.gen_syscall(*nr, args, ins.res),
            Op::Trap => {
                let s = self.tsym("overflow");
                self.enc.jmp(&s);
            }
            Op::Fence => {
                // Full fence (`dmb ish`): safe over-approximation of
                // acq/rel/seq on every AArch64 platform we target.
                dmb_ish(self.enc);
            }
            Op::ConstBool(b) => {
                if let Some(r) = ins.res {
                    let d = self.res_work_gpr(r);
                    mov_imm32z(self.enc, d, *b as u32);
                    self.finish_gpr(r, d);
                }
            }
            Op::ConstI(v) => {
                if let Some(r) = ins.res {
                    let ty = self.var_ty(self.val_var(r));
                    let si = match scalar_of(self.ctx, ty) {
                        Some(si) => si,
                        None => {
                            let d = self.res_work_gpr(r);
                            mov_imm32z(self.enc, d, 0);
                            self.finish_gpr(r, d);
                            return;
                        }
                    };
                    if si.float {
                        mov_imm64(self.enc, S1, *v as u64);
                        if si.bits == 32 {
                            fmov_gpr_s(self.enc, VS1, S1);
                        } else {
                            fmov_gpr_d(self.enc, VS1, S1);
                        }
                        self.finish_xmm(r, VS1);
                    } else if si.ptr {
                        let d = self.res_work_gpr(r);
                        mov_imm64(self.enc, d, *v as u64);
                        self.finish_gpr(r, d);
                    } else {
                        let d = self.res_work_gpr(r);
                        mov_imm64(self.enc, d, *v as u64);
                        clean_si(self.enc, d, &si);
                        self.finish_gpr(r, d);
                    }
                }
            }
            Op::ConstF(v) => {
                if let Some(r) = ins.res {
                    let ty = self.var_ty(self.val_var(r));
                    let si = scalar_of(self.ctx, ty).unwrap();
                    if si.bits == 32 {
                        mov_imm32z(self.enc, S1, (*v as f32).to_bits());
                        fmov_gpr_s(self.enc, VS1, S1);
                    } else {
                        mov_imm64(self.enc, S1, v.to_bits());
                        fmov_gpr_d(self.enc, VS1, S1);
                    }
                    self.finish_xmm(r, VS1);
                }
            }
            Op::Copy(a) => {
                if let Some(r) = ins.res {
                    let av = self.val_var(*a);
                    let rv = self.val_var(r);
                    let ty = self.var_ty(rv);
                    if is_block_ty(self.ctx, ty) {
                        self.copy_agg_vars(av, rv);
                    } else if scalar_of(self.ctx, ty).map_or(false, |s| s.float) {
                        self.load_xmm(av, VS1);
                        self.store_xmm(rv, VS1);
                    } else {
                        self.load_gpr(av, S1);
                        self.store_gpr(rv, S1);
                    }
                }
            }
            Op::Load(slot) => {
                if let Some(r) = ins.res {
                    if !self.transparent.contains_key(&r) {
                        let sv = self.slot_var(*slot);
                        let rv = self.val_var(r);
                        let ty = self.var_ty(rv);
                        if is_block_ty(self.ctx, ty) {
                            self.copy_agg_vars(sv, rv);
                        } else if matches!(self.ctx.types[ty.0 as usize], TypeInfo::Fixed { .. }) {
                            self.var_ptr(sv, S1);
                            self.store_gpr(rv, S1);
                        } else if scalar_of(self.ctx, ty).map_or(false, |s| s.float) {
                            self.load_xmm(sv, VS1);
                            self.store_xmm(rv, VS1);
                        } else {
                            self.load_gpr(sv, S1);
                            self.store_gpr(rv, S1);
                        }
                    }
                }
            }
            Op::Store(slot, src) => {
                let sv = self.slot_var(*slot);
                let srcv = self.val_var(*src);
                let ty = self.var_ty(sv);
                if is_block_ty(self.ctx, ty) {
                    self.copy_agg_vars(srcv, sv);
                } else if matches!(self.ctx.types[ty.0 as usize], TypeInfo::Fixed { .. }) {
                    let size = type_size(self.ctx, ty) as u32;
                    self.var_ptr(srcv, S1);
                    self.var_ptr(sv, S2);
                    memcpy_regs(self.enc, S2, S1, size);
                } else if scalar_of(self.ctx, ty).map_or(false, |s| s.float) {
                    self.load_xmm(srcv, VS1);
                    self.store_xmm(sv, VS1);
                } else {
                    self.load_gpr(srcv, S1);
                    self.store_gpr(sv, S1);
                }
            }
            Op::Cast { a, to } => {
                if let Some(r) = ins.res {
                    self.gen_cast(*a, *to, r);
                }
            }
            Op::Bswap { a, ty } => {
                if let Some(r) = ins.res {
                    let d = self.res_work_gpr(r);
                    self.load_gpr(self.val_var(*a), d);
                    let si = scalar_of(self.ctx, *ty).unwrap();
                    match si.bits {
                        16 => rev16(self.enc, d, d),
                        32 => rev32w(self.enc, d, d),
                        _ => rev64(self.enc, d, d),
                    }
                    clean_si(self.enc, d, &si);
                    self.finish_gpr(r, d);
                }
            }
            Op::Alu { op, a, b } => self.gen_alu(*op, *a, *b, ins.res),
            Op::Cmp { op, a, b } => {
                let (fo, pr) = match ins.res {
                    Some(r) => (self.flags_only.contains(&r), self.preserve_flags.contains(&r)),
                    None => (false, false),
                };
                self.gen_cmp(*op, *a, *b, ins.res, fo, pr);
            }
            Op::Sel { c, a, b } => self.gen_sel(*c, *a, *b, ins.res),
            Op::FieldLd { obj, field } => self.gen_field_ld(*obj, *field, ins.res),
            Op::FieldSt { obj, field, val } => self.gen_field_st(*obj, *field, *val, ins.res),
            Op::BitLd { obj, bit_off, bits, ty } => {
                if let Some(r) = ins.res {
                    let ov = self.val_var(*obj);
                    self.var_ptr(ov, S1);
                    let d = self.res_work_gpr(r);
                    let signed = scalar_of(self.ctx, *ty).map_or(false, |s| s.signed);
                    bitld_mem(self.enc, S1, (*bit_off) as u32, *bits, signed, d);
                    self.finish_gpr(r, d);
                }
            }
            Op::BitSt { obj, bit_off, bits, val, .. } => {
                if let Some(r) = ins.res {
                    let ov = self.val_var(*obj);
                    let rv = self.val_var(r);
                    self.copy_agg_vars(ov, rv);
                    self.var_ptr(rv, S1);
                    self.load_gpr(self.val_var(*val), S2);
                    bitst_mem(self.enc, S1, (*bit_off) as u32, *bits, S2);
                }
            }
            Op::IndexLd { base, idx, len } => self.gen_index_ld(*base, *idx, *len, ins.res),
            Op::IndexSt { base, idx, len, val } => self.gen_index_st(*base, *idx, *len, *val),
            Op::ColLd { base, idx, len, col } => self.gen_col_ld(*base, *idx, *len, *col, ins.res),
            Op::ColSt { base, idx, len, col, val } => self.gen_col_st(*base, *idx, *len, *col, *val),
            Op::MakeStruct { ty, vals } => self.gen_make_struct(*ty, vals, ins.res),
            Op::MakeSum { ty, variant, payload } => self.gen_make_sum(*ty, *variant, *payload, ins.res),
            Op::Untag { sum } => {
                if let Some(r) = ins.res {
                    let sty = self.var_ty(self.val_var(*sum));
                    let tb = match &self.ctx.types[sty.0 as usize] {
                        TypeInfo::Sum { tag_bits, .. } => tag_bytes(*tag_bits),
                        _ => 1,
                    };
                    let sv = self.val_var(*sum);
                    self.var_ptr(sv, S1);
                    let d = self.res_work_gpr(r);
                    match tb {
                        1 => ld_b(self.enc, d, S1, 0),
                        2 => ld_h(self.enc, d, S1, 0),
                        4 => ld_w(self.enc, d, S1, 0),
                        _ => ld_x(self.enc, d, S1, 0),
                    }
                    self.finish_gpr(r, d);
                }
            }
            Op::Payload { sum, variant } => self.gen_payload(*sum, *variant, ins.res),
            Op::Len { base } => {
                if let Some(r) = ins.res {
                    let bv = self.val_var(*base);
                    let bty = self.var_ty(bv);
                    let d = self.res_work_gpr(r);
                    match &self.ctx.types[bty.0 as usize] {
                        TypeInfo::Fixed { len, .. } => {
                            mov_imm64(self.enc, d, *len);
                        }
                        TypeInfo::Slice { .. } => {
                            self.load_gpr(bv, S1);
                            ld_x(self.enc, d, S1, 8);
                        }
                        _ => {
                            self.load_gpr(bv, S1);
                            ld_x(self.enc, d, S1, 0);
                        }
                    }
                    self.finish_gpr(r, d);
                }
            }
            Op::Slice { base, off, len } => self.gen_slice(*base, *off, *len, ins.res),
            Op::RodataAddr { name, byte_off } => {
                if let Some(r) = ins.res {
                    let d = self.res_work_gpr(r);
                    let sym = format!("__const_{}", name);
                    self.enc.adrp_load_add(d, &sym);
                    if *byte_off > 0 {
                        add_imm(self.enc, d, d, *byte_off as i64);
                    }
                    self.finish_gpr(r, d);
                }
            }
            Op::RodataSlice { name, byte_off, len_elems } => {
                if let Some(r) = ins.res {
                    let d = self.res_work_gpr(r);
                    let data_sym = format!("__const_{}", name);
                    self.enc.adrp_load_add(d, &data_sym);
                    if *byte_off > 0 {
                        add_imm(self.enc, d, d, *byte_off as i64);
                    }
                    let hdr_sym = self.rodahdrs[&(name.clone(), *byte_off, *len_elems)].clone();
                    // Header address must not clobber the data
                    // pointer when the result register is S1 itself;
                    // `d` is reused for the length after storing it.
                    let hreg = if d == S1 { S2 } else { S1 };
                    self.enc.adrp_load_add(hreg, &hdr_sym);
                    st_x(self.enc, d, hreg, 0);
                    add_imm(self.enc, d, 31, *len_elems as i64);
                    st_x(self.enc, d, hreg, 8);
                    self.finish_gpr(r, hreg);
                }
            }
            Op::Alloc { ty, len } => self.gen_alloc(*ty, *len, ins.res),
            Op::Addr { place } => self.gen_addr(place, ins.res),
            Op::Call { target, args } => self.gen_call(*target, args, ins.res),
        }
    }

    fn gen_cast(&mut self, a: ValId, to: TypeId, r: ValId) {
        let sti = scalar_of(self.ctx, to).unwrap();
        let av = self.val_var(a);
        let from = scalar_of(self.ctx, self.var_ty(av)).unwrap();
        if sti.ptr {
            self.load_gpr(av, S1);
            self.finish_gpr(r, S1);
            return;
        }
        if sti.float {
            if from.float {
                self.load_xmm(av, VS1);
                if from.bits != sti.bits {
                    // Conversion direction follows the SOURCE width:
                    // to f32 from f64 is fcvt_d_s; to f64 from f32
                    // is fcvt_s_d.
                    if sti.bits == 32 {
                        fcvt_d_s(self.enc, VS1, VS1);
                    } else {
                        fcvt_s_d(self.enc, VS1, VS1);
                    }
                }
            } else {
                self.load_gpr(av, S1);
                let dest_d = sti.bits == 64;
                if from.signed || from.bits < 64 {
                    scvtf(self.enc, VS1, S1, true, dest_d);
                } else {
                    // unsigned 64-bit: convert via signed + 2^63 fixup
                    scvtf(self.enc, VS1, S1, true, dest_d);
                    tst_rr(self.enc, S1, S1);
                    let done = self.enc.fresh_label();
                    // N=0 (value < 2^63) needs no fixup: PL == N==V and
                    // logical ops clear V.
                    self.enc.bcond(CC_PL, &done);
                    let sym = if sti.bits == 32 { "__f63_32" } else { "__f63_64" };
                    self.enc.adrp_load_add(S2, sym);
                    if sti.bits == 32 {
                        ld_s(self.enc, VS2, S2, 0);
                    } else {
                        ld_d(self.enc, VS2, S2, 0);
                    }
                    fp2(self.enc, VS1, VS1, VS2, dest_d, 2);
                    self.enc.mark(&done);
                }
            }
            self.finish_xmm(r, VS1);
            return;
        }
        if from.float {
            self.load_xmm(av, VS1);
            fcvtz(self.enc, S1, VS1, true, from.bits == 64);
            clean_si(self.enc, S1, &sti);
            self.finish_gpr(r, S1);
            return;
        }
        let d = self.res_work_gpr(r);
        self.load_gpr(av, d);
        clean_si(self.enc, d, &sti);
        self.finish_gpr(r, d);
    }

    fn gen_cmp(&mut self, op: CmpOp, a: ValId, b: ValId, res: Option<ValId>, flags_only: bool, _preserve: bool) {
        let r = res.unwrap();
        let aty = self.var_ty(self.val_var(a));
        let si = scalar_of(self.ctx, aty).unwrap();
        let d = self.res_work_gpr(r);
        if si.float {
            self.load_xmm(self.val_var(a), VS1);
            self.load_xmm(self.val_var(b), VS2);
            fcmp(self.enc, VS1, VS2, si.bits == 64);
            let cc = match op {
                CmpOp::Lt => CC_LT,
                CmpOp::Gt => CC_GT,
                CmpOp::Le => CC_LE,
                CmpOp::Ge => CC_GE,
                CmpOp::Eq => CC_EQ,
                CmpOp::Ne => CC_NE,
            };
            cset(self.enc, d, cc);
            // Unordered (NaN) sets V=1; ordered comparisons must be
            // false on NaN — clear the result then.
            if matches!(op, CmpOp::Lt | CmpOp::Gt | CmpOp::Le | CmpOp::Ge) {
                let done = self.enc.fresh_label();
                let clr = self.enc.fresh_label();
                self.enc.bcond(CC_VS, &clr);
                self.enc.jmp(&done);
                self.enc.mark(&clr);
                mov_imm32z(self.enc, d, 0);
                self.enc.mark(&done);
            }
        } else {
            self.load_gpr(self.val_var(a), S1);
            self.load_gpr(self.val_var(b), S2);
            cmp_rr(self.enc, S1, S2);
            let cc = match (op, si.signed) {
                (CmpOp::Lt, true) => CC_LT,
                (CmpOp::Lt, false) => CC_LO,
                (CmpOp::Gt, true) => CC_GT,
                (CmpOp::Gt, false) => CC_HI,
                (CmpOp::Le, true) => CC_LE,
                (CmpOp::Le, false) => CC_LS,
                (CmpOp::Ge, true) => CC_GE,
                (CmpOp::Ge, false) => CC_HS,
                (CmpOp::Eq, _) => CC_EQ,
                (CmpOp::Ne, _) => CC_NE,
            };
            if flags_only {
                // The consumer (block-end Br) branches on these flags.
                return;
            }
            cset(self.enc, d, cc);
        }
        self.finish_gpr(r, d);
    }

    /// Adjacent-def Sel fusion (M8 Fix 3, see x64): condition code
    /// for a Sel whose int Cmp immediately precedes it; the Cmp's
    /// flags are live here.
    fn sel_fuse_cc(&self, r: ValId) -> Option<u32> {
        let (cop, signed) = self.sel_fuse.get(&r).copied()?;
        Some(match (cop, signed) {
            (CmpOp::Lt, true) => CC_LT,
            (CmpOp::Lt, false) => CC_LO,
            (CmpOp::Gt, true) => CC_GT,
            (CmpOp::Gt, false) => CC_HI,
            (CmpOp::Le, true) => CC_LE,
            (CmpOp::Le, false) => CC_LS,
            (CmpOp::Ge, true) => CC_GE,
            (CmpOp::Ge, false) => CC_HS,
            (CmpOp::Eq, _) => CC_EQ,
            (CmpOp::Ne, _) => CC_NE,
        })
    }

    fn gen_sel(&mut self, c: ValId, a: ValId, b: ValId, res: Option<ValId>) {
        let r = res.unwrap();
        let rv = self.val_var(r);
        let ty = self.var_ty(rv);
        let skip = self.enc.fresh_label();
        if is_block_ty(self.ctx, ty) {
            self.copy_agg_vars(self.val_var(a), rv);
            self.load_gpr(self.val_var(c), S1);
            self.enc.cbnz(S1, &skip);
            self.copy_agg_vars(self.val_var(b), rv);
            self.enc.mark(&skip);
        } else if scalar_of(self.ctx, ty).map_or(false, |s| s.float) {
            if let Some(cc) = self.sel_fuse_cc(r) {
                self.load_xmm(self.val_var(a), VS1);
                self.enc.bcond(cc, &skip);
                self.load_xmm(self.val_var(b), VS1);
            } else {
                self.load_xmm(self.val_var(a), VS1);
                self.load_gpr(self.val_var(c), S1);
                self.enc.cbnz(S1, &skip);
                self.load_xmm(self.val_var(b), VS1);
            }
            self.enc.mark(&skip);
            self.finish_xmm(r, VS1);
        } else {
            let d = self.res_work_gpr(r);
            if let Some(cc) = self.sel_fuse_cc(r) {
                // Flags from the fused comparison survive these loads.
                self.load_gpr(self.val_var(a), d);
                self.enc.bcond(cc, &skip);
                self.load_gpr(self.val_var(b), d);
            } else {
                let cs = if d == S1 { S2 } else { S1 };
                self.load_gpr(self.val_var(c), cs);
                self.load_gpr(self.val_var(a), d);
                self.enc.cbnz(cs, &skip);
                self.load_gpr(self.val_var(b), d);
            }
            self.enc.mark(&skip);
            self.finish_gpr(r, d);
        }
    }

    fn trap_range_check(&mut self, d: u8, bits: u32, signed: bool) {
        let ovf = self.tsym("overflow");
        // Bound register: S2 (the b operand is dead after the op).
        if signed {
            let hi: i64 = (1i64 << (bits - 1)) - 1;
            let lo: i64 = -(1i64 << (bits - 1));
            self.mov_i64(S2, hi);
            cmp_rr(self.enc, d, S2);
            self.enc.bcond(CC_GT, &ovf);
            self.mov_i64(S2, lo);
            cmp_rr(self.enc, d, S2);
            self.enc.bcond(CC_LT, &ovf);
        } else {
            self.mov_i64(S2, mask_of(bits) as i64);
            cmp_rr(self.enc, d, S2);
            self.enc.bcond(CC_HI, &ovf);
        }
    }

    fn gen_alu(&mut self, op: AluOp, a: ValId, b: ValId, res: Option<ValId>) {
        let r = res.unwrap();
        let av = self.val_var(a);
        let bv = self.val_var(b);
        let aty = self.var_ty(av);
        let si = scalar_of(self.ctx, aty).unwrap();
        if si.float {
            self.load_xmm(av, VS1);
            self.load_xmm(bv, VS2);
            let opc = match op {
                AluOp::Mul | AluOp::MulW | AluOp::MulS => 0,
                AluOp::Div => 1,
                AluOp::Add | AluOp::AddW | AluOp::AddS => 2,
                AluOp::Sub | AluOp::SubW | AluOp::SubS => 3,
                _ => unreachable!("float shift/bitwise"),
            };
            fp2(self.enc, VS1, VS1, VS2, si.bits == 64, opc);
            self.finish_xmm(r, VS1);
            return;
        }
        let bits = si.bits;
        let signed = si.signed;
        match op {
            AluOp::Shl | AluOp::Lsr | AluOp::Asr => {
                self.load_gpr(av, S1);
                self.load_gpr(bv, S2);
                match op {
                    AluOp::Shl => lsl_reg(self.enc, S1, S1, S2),
                    AluOp::Lsr => lsr_reg(self.enc, S1, S1, S2),
                    _ => asr_reg(self.enc, S1, S1, S2),
                }
                clean_si(self.enc, S1, &si);
                self.finish_gpr(r, S1);
                return;
            }
            AluOp::Div => {
                self.load_gpr(bv, S2);
                let div0 = self.tsym("div0");
                self.enc.cbz(S2, &div0);
                self.load_gpr(av, S1);
                if signed {
                    let minv: i64 = if bits >= 64 { i64::MIN } else { -(1i64 << (bits - 1)) };
                    // Park b, compare a against INT_MIN, then b against -1.
                    sub_imm(self.enc, SP, SP, 16);
                    st_x(self.enc, S2, SP, 0);
                    self.mov_i64(S2, minv);
                    cmp_rr(self.enc, S1, S2);
                    let l_popdiv = self.enc.fresh_label();
                    self.enc.bcond(CC_NE, &l_popdiv);
                    ld_x(self.enc, S2, SP, 0);
                    cmn_imm(self.enc, S2, 1);
                    let ovf = self.tsym("overflow");
                    self.enc.bcond(CC_EQ, &ovf);
                    self.enc.jmp(&l_popdiv);
                    self.enc.mark(&l_popdiv);
                    ld_x(self.enc, S2, SP, 0);
                    add_imm(self.enc, SP, SP, 16);
                    sdiv(self.enc, S1, S1, S2);
                } else {
                    udiv(self.enc, S1, S1, S2);
                }
                clean_si(self.enc, S1, &si);
                self.finish_gpr(r, S1);
                return;
            }
            AluOp::Mul => {
                let d = self.res_work_gpr(r);
                self.load_gpr(bv, S2);
                self.load_gpr(av, d);
                let ovf = self.tsym("overflow");
                if signed && bits >= 64 {
                    smulh(self.enc, S1, d, S2);
                    mul_rr(self.enc, d, d, S2);
                    sbfx(self.enc, S2, d, 63, 1);
                    cmp_rr(self.enc, S1, S2);
                    self.enc.bcond(CC_NE, &ovf);
                } else if signed {
                    smull(self.enc, d, d, S2);
                    let hi: i64 = (1i64 << (bits - 1)) - 1;
                    let lo: i64 = -(1i64 << (bits - 1));
                    self.mov_i64(S2, hi);
                    cmp_rr(self.enc, d, S2);
                    self.enc.bcond(CC_GT, &ovf);
                    self.mov_i64(S2, lo);
                    cmp_rr(self.enc, d, S2);
                    self.enc.bcond(CC_LT, &ovf);
                } else {
                    umulh(self.enc, S1, d, S2);
                    mul_rr(self.enc, d, d, S2);
                    self.enc.cbnz(S1, &ovf);
                    if bits < 64 {
                        self.mov_i64(S2, mask_of(bits) as i64);
                        cmp_rr(self.enc, d, S2);
                        self.enc.bcond(CC_HI, &ovf);
                    }
                }
                clean_si(self.enc, d, &si);
                self.finish_gpr(r, d);
                return;
            }
            _ => {}
        }
        // b -> S2 first (source-order safety), then a -> d.
        let d = self.res_work_gpr(r);
        self.load_gpr(bv, S2);
        self.load_gpr(av, d);
        let done = self.enc.fresh_label();
        let maxu = mask_of(bits);
        let maxs: i64 = if bits >= 64 { i64::MAX } else { (1i64 << (bits - 1)) - 1 };
        let mins: i64 = if bits >= 64 { i64::MIN } else { -(1i64 << (bits - 1)) };
        let ovf = self.tsym("overflow");
        match op {
            AluOp::Add => {
                adds_rr(self.enc, d, d, S2);
                if bits >= 64 {
                    if signed {
                        self.enc.bcond(CC_VS, &ovf);
                    } else {
                        self.enc.bcond(CC_HS, &ovf);
                    }
                } else {
                    self.trap_range_check(d, bits, signed);
                }
            }
            AluOp::Sub => {
                subs_rr(self.enc, d, d, S2);
                if bits >= 64 {
                    if signed {
                        self.enc.bcond(CC_VS, &ovf);
                    } else {
                        self.enc.bcond(CC_LO, &ovf);
                    }
                } else {
                    self.trap_range_check(d, bits, signed);
                }
            }
            AluOp::AddW => {
                add_rr(self.enc, d, d, S2);
            }
            AluOp::SubW => {
                sub_rr(self.enc, d, d, S2);
            }
            AluOp::MulW => {
                mul_rr(self.enc, d, d, S2);
            }
            AluOp::And => {
                and_rr(self.enc, d, d, S2);
            }
            AluOp::Or => {
                orr_rr(self.enc, d, d, S2);
            }
            AluOp::Xor => {
                eor_rr(self.enc, d, d, S2);
            }
            AluOp::AddS | AluOp::SubS => {
                let is_add = op == AluOp::AddS;
                mov_rr(self.enc, S1, d); // a copy (64-bit signed clamp)
                if is_add {
                    adds_rr(self.enc, d, d, S2);
                } else {
                    subs_rr(self.enc, d, d, S2);
                }
                if signed {
                    if bits >= 64 {
                        let setlo = self.enc.fresh_label();
                        self.enc.bcond(CC_VC, &done);
                        cmp_imm(self.enc, S1, 0);
                        let ccmi: u32 = CC_LT;
                        self.enc.bcond(ccmi, &setlo);
                        self.mov_i64(d, maxs);
                        self.enc.jmp(&done);
                        self.enc.mark(&setlo);
                        self.mov_i64(d, mins);
                        self.enc.mark(&done);
                    } else {
                        let sethi = self.enc.fresh_label();
                        let setlo = self.enc.fresh_label();
                        self.mov_i64(S2, maxs);
                        cmp_rr(self.enc, d, S2);
                        self.enc.bcond(CC_GT, &sethi);
                        self.mov_i64(S2, mins);
                        cmp_rr(self.enc, d, S2);
                        self.enc.bcond(CC_LT, &setlo);
                        self.enc.jmp(&done);
                        self.enc.mark(&sethi);
                        self.mov_i64(d, maxs);
                        self.enc.jmp(&done);
                        self.enc.mark(&setlo);
                        self.mov_i64(d, mins);
                        self.enc.mark(&done);
                    }
                } else if is_add {
                    if bits >= 64 {
                        self.enc.bcond(CC_HS, &done);
                        self.mov_i64(d, maxu as i64);
                    } else {
                        self.mov_i64(S2, maxu as i64);
                        cmp_rr(self.enc, d, S2);
                        self.enc.bcond(CC_LS, &done);
                        self.mov_i64(d, maxu as i64);
                    }
                    self.enc.mark(&done);
                } else {
                    self.enc.bcond(CC_HS, &done);
                    mov_imm32z(self.enc, d, 0);
                    self.enc.mark(&done);
                }
            }
            AluOp::MulS => {
                if signed {
                    // Park a and b; product in d (smulh-checked for
                    // 64-bit, range-checked below 64 bits).
                    stp_pre(self.enc, d, S2, SP, -16);
                    let lclamp = self.enc.fresh_label();
                    let lpop = self.enc.fresh_label();
                    if bits >= 64 {
                        smulh(self.enc, S1, d, S2);
                        mul_rr(self.enc, d, d, S2);
                        sbfx(self.enc, S2, d, 63, 1);
                        cmp_rr(self.enc, S1, S2);
                        self.enc.bcond(CC_EQ, &lpop);
                    } else {
                        let hi: i64 = (1i64 << (bits - 1)) - 1;
                        let lo: i64 = -(1i64 << (bits - 1));
                        smull(self.enc, d, d, S2);
                        self.mov_i64(S2, hi);
                        cmp_rr(self.enc, d, S2);
                        self.enc.bcond(CC_GT, &lclamp);
                        self.mov_i64(S2, lo);
                        cmp_rr(self.enc, d, S2);
                        self.enc.bcond(CC_GE, &lpop);
                    }
                    self.enc.jmp(&lclamp);
                    self.enc.mark(&lclamp);
                    ld_x(self.enc, S1, SP, 0);
                    ld_x(self.enc, S2, SP, 8);
                    cmp_imm(self.enc, S1, 0);
                    let aneg = self.enc.fresh_label();
                    self.enc.bcond(CC_LT, &aneg);
                    cmp_imm(self.enc, S2, 0);
                    let setlo = self.enc.fresh_label();
                    self.enc.bcond(CC_LT, &setlo);
                    self.mov_i64(d, maxs);
                    self.enc.jmp(&lpop);
                    self.enc.mark(&aneg);
                    cmp_imm(self.enc, S2, 0);
                    self.enc.bcond(CC_GE, &setlo);
                    self.mov_i64(d, maxs);
                    self.enc.jmp(&lpop);
                    self.enc.mark(&setlo);
                    self.mov_i64(d, mins);
                    self.enc.mark(&lpop);
                    add_imm(self.enc, SP, SP, 16);
                } else {
                    umulh(self.enc, S1, d, S2);
                    mul_rr(self.enc, d, d, S2);
                    let clamp = self.enc.fresh_label();
                    self.enc.cbnz(S1, &clamp);
                    if bits < 64 {
                        self.mov_i64(S2, maxu as i64);
                        cmp_rr(self.enc, d, S2);
                        self.enc.bcond(CC_HI, &clamp);
                    }
                    self.enc.jmp(&done);
                    self.enc.mark(&clamp);
                    self.mov_i64(d, maxu as i64);
                    self.enc.mark(&done);
                }
            }
            AluOp::Div | AluOp::Shl | AluOp::Lsr | AluOp::Asr | AluOp::Mul => unreachable!(),
        }
        clean_si(self.enc, d, &si);
        self.finish_gpr(r, d);
    }

    fn gen_field_ld(&mut self, obj: ValId, field: u32, res: Option<ValId>) {
        let r = res.unwrap();
        let ov = match self.transparent.get(&obj) {
            Some(s) => *s as usize,
            None => self.val_var(obj),
        };
        let rv = self.val_var(r);
        let oty = self.var_ty(ov);
        let st = struct_info(self.ctx, oty).unwrap().clone();
        let f = st.fields[field as usize].clone();
        self.var_ptr(ov, S1);
        if is_block_ty(self.ctx, f.ty) {
            let off = (f.bit_off / 8) as i64;
            self.var_ptr(rv, S2);
            if off != 0 {
                add_imm(self.enc, S1, S1, off);
            }
            let size = type_size(self.ctx, f.ty) as u32;
            memcpy_regs(self.enc, S2, S1, size);
        } else if matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Fixed { .. }) {
            // Fixed-array field: the value is a pointer to the
            // field's inline storage (no copy).
            let off = (f.bit_off / 8) as i64;
            if off != 0 {
                add_imm(self.enc, S1, S1, off);
            }
            self.finish_gpr(r, S1);
        } else if matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Slice { .. }) && self.slice_ptrvals.contains(&r) {
            // Pointer to the field's inline header (no copy).
            let off = (f.bit_off / 8) as i64;
            if off != 0 {
                add_imm(self.enc, S1, S1, off);
            }
            self.finish_gpr(r, S1);
        } else if matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Slice { .. }) {
            // Materialise a fresh 16B header copied from the field
            // (the alloc call clobbers S1, so address the field after).
            self.uses_alloc = true;
            mov_imm32z(self.enc, 0, 2);
            self.enc.call("__larp_alloc");
            self.var_ptr(ov, S1);
            let off = (f.bit_off / 8) as i64;
            if off != 0 {
                add_imm(self.enc, S1, S1, off);
            }
            memcpy_regs(self.enc, 0, S1, 16);
            self.finish_gpr(r, 0);
        } else {
            let si = scalar_of(self.ctx, f.ty).unwrap();
            if si.float {
                let xd = self.res_work_xmm(r);
                self.load_field(S1, &f, Src::Xmm(xd));
                self.finish_xmm(r, xd);
            } else {
                let d = self.res_work_gpr(r);
                self.load_field(S1, &f, Src::Gpr(d));
                self.finish_gpr(r, d);
            }
        }
    }

    fn gen_field_st(&mut self, obj: ValId, field: u32, val: ValId, res: Option<ValId>) {
        let r = res.unwrap();
        let ov = self.val_var(obj);
        let rv = self.val_var(r);
        let vv = self.val_var(val);
        self.copy_agg_vars(ov, rv);
        let oty = self.var_ty(ov);
        let st = struct_info(self.ctx, oty).unwrap().clone();
        let f = st.fields[field as usize].clone();
        self.var_ptr(rv, S1);
        if is_block_ty(self.ctx, f.ty) || matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Fixed { .. }) {
            let off = (f.bit_off / 8) as i64;
            self.var_ptr(vv, S2);
            if off != 0 {
                add_imm(self.enc, S1, S1, off);
            }
            let size = type_size(self.ctx, f.ty) as u32;
            memcpy_regs(self.enc, S1, S2, size);
        } else if matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Slice { .. }) {
            let off = (f.bit_off / 8) as i64;
            if off != 0 {
                add_imm(self.enc, S1, S1, off);
            }
            self.load_gpr(vv, S2);
            memcpy_regs(self.enc, S1, S2, 16);
        } else {
            let si = scalar_of(self.ctx, f.ty).unwrap();
            if si.float {
                self.load_xmm(vv, VS1);
                self.store_field(S1, &f, Src::Xmm(VS1));
            } else {
                self.load_gpr(vv, S2);
                self.store_field(S1, &f, Src::Gpr(S2));
            }
        }
    }

    /// Bounds trap check, deduplicated per block (see x64).
    fn gen_bounds(&mut self, base: ValId, idx: ValId, len: Option<ValId>) {
        if let Some(l) = len {
            if self.bounds_seen.insert((base.0, idx.0)) {
                self.load_gpr(self.val_var(idx), S1);
                self.load_gpr(self.val_var(l), S2);
                cmp_rr(self.enc, S1, S2);
                self.enc.bcond(CC_HS, &self.tsym("bounds"));
            }
        }
    }

    /// Projected SoA column load (M8): one scalar field straight
    /// from its column; no element home is touched.
    fn gen_col_ld(&mut self, base: ValId, idx: ValId, len: Option<ValId>, col: u32, res: Option<ValId>) {
        let r = res.unwrap();
        self.gen_bounds(base, idx, len);
        let bv = self.val_var(base);
        let bty = self.var_ty(bv);
        let (elem, tight) = match &self.ctx.types[bty.0 as usize] {
            TypeInfo::Soa { elem, tight, .. } => (*elem, *tight),
            _ => unreachable!("ColLd on non-SoA base"),
        };
        let cols = crate::x64::soa_columns(self.ctx, elem, tight);
        let kind = cols[col as usize];
        let fty = self.var_ty(self.val_var(r));
        let si = scalar_of(self.ctx, fty).unwrap();
        if si.float {
            let xd = self.res_work_xmm(r);
            self.col_load(bv, col as usize, kind, &si, idx, Src::Xmm(xd));
            self.finish_xmm(r, xd);
        } else {
            let d = self.res_work_gpr(r);
            self.col_load(bv, col as usize, kind, &si, idx, Src::Gpr(d));
            self.finish_gpr(r, d);
        }
    }

    /// Projected SoA column store (M8): mirrors the scalar-element
    /// path of gen_index_st for one struct field's column.
    fn gen_col_st(&mut self, base: ValId, idx: ValId, len: Option<ValId>, col: u32, val: ValId) {
        self.gen_bounds(base, idx, len);
        let bv = self.val_var(base);
        let vv = self.val_var(val);
        let bty = self.var_ty(bv);
        let (elem, tight) = match &self.ctx.types[bty.0 as usize] {
            TypeInfo::Soa { elem, tight, .. } => (*elem, *tight),
            _ => unreachable!("ColSt on non-SoA base"),
        };
        let cols = crate::x64::soa_columns(self.ctx, elem, tight);
        let kind = cols[col as usize];
        let fty = self.ir.vals[val.0 as usize];
        let si = scalar_of(self.ctx, fty).unwrap();
        sub_imm(self.enc, SP, SP, 48);
        if si.float {
            self.load_xmm(vv, VS1);
            st_d(self.enc, VS1, SP, 16);
        } else {
            self.load_gpr(vv, S1);
            st_x(self.enc, S1, SP, 16);
        }
        self.col_store_tmp(bv, col as usize, kind, &si, idx);
        add_imm(self.enc, SP, SP, 48);
    }

    fn gen_index_ld(&mut self, base: ValId, idx: ValId, len: Option<ValId>, res: Option<ValId>) {
        let r = res.unwrap();
        let bv = self.val_var(base);
        let rv = self.val_var(r);
        let bty = self.var_ty(bv);
        self.gen_bounds(base, idx, len);
        match &self.ctx.types[bty.0 as usize] {
            TypeInfo::Soa { elem, tight, .. } => {
                let cols = crate::x64::soa_columns(self.ctx, *elem, *tight);
                match &self.ctx.types[elem.0 as usize] {
                    TypeInfo::Scalar(si) => {
                        let si = *si;
                        if si.float {
                            let xd = self.res_work_xmm(r);
                            self.col_load(bv, 0, cols[0], &si, idx, Src::Xmm(xd));
                            self.finish_xmm(r, xd);
                        } else {
                            let d = self.res_work_gpr(r);
                            self.col_load(bv, 0, cols[0], &si, idx, Src::Gpr(d));
                            self.finish_gpr(r, d);
                        }
                    }
                    TypeInfo::Struct(st) => {
                        let st = st.clone();
                        self.zero_home(rv);
                        let mut ci = 0;
                        for f in st.fields.iter().filter(|f| !f.pad) {
                            let si = scalar_of(self.ctx, f.ty).unwrap();
                            if si.float {
                                self.col_load(bv, ci, cols[ci], &si, idx, Src::Xmm(VS1));
                                self.var_ptr(rv, S2);
                                self.store_field(S2, f, Src::Xmm(VS1));
                            } else {
                                self.col_load(bv, ci, cols[ci], &si, idx, Src::Gpr(S1));
                                self.var_ptr(rv, S2);
                                self.store_field(S2, f, Src::Gpr(S1));
                            }
                            ci += 1;
                        }
                    }
                    _ => unreachable!("SoA elem not scalar/struct"),
                }
            }
            _ => {
                let elem = elem_of_ty(self.ctx, bty);
                let esize = type_size(self.ctx, elem);
                self.elem_ptr(bv, idx, esize, S2);
                if is_block_ty(self.ctx, elem) {
                    self.var_ptr(rv, S1);
                    memcpy_regs(self.enc, S1, S2, esize as u32);
                } else {
                    let si = scalar_of(self.ctx, elem).unwrap();
                    if si.float {
                        let xd = self.res_work_xmm(r);
                        self.load_elem_si(S2, 0, &si, Src::Xmm(xd));
                        self.finish_xmm(r, xd);
                    } else {
                        let d = self.res_work_gpr(r);
                        self.load_elem_si(S2, 0, &si, Src::Gpr(d));
                        self.finish_gpr(r, d);
                    }
                }
            }
        }
    }

    fn gen_index_st(&mut self, base: ValId, idx: ValId, len: Option<ValId>, val: ValId) {
        let bv = self.val_var(base);
        let vv = self.val_var(val);
        let bty = self.var_ty(bv);
        self.gen_bounds(base, idx, len);
        match &self.ctx.types[bty.0 as usize] {
            TypeInfo::Soa { elem, tight, .. } => {
                let cols = crate::x64::soa_columns(self.ctx, *elem, *tight);
                match &self.ctx.types[elem.0 as usize] {
                    TypeInfo::Scalar(si) => {
                        let si = *si;
                        sub_imm(self.enc, SP, SP, 48);
                        if si.float {
                            self.load_xmm(vv, VS1);
                            st_d(self.enc, VS1, SP, 16);
                        } else {
                            self.load_gpr(vv, S1);
                            st_x(self.enc, S1, SP, 16);
                        }
                        self.col_store_tmp(bv, 0, cols[0], &si, idx);
                        add_imm(self.enc, SP, SP, 48);
                    }
                    TypeInfo::Struct(st) => {
                        let st = st.clone();
                        let mut ci = 0;
                        for f in st.fields.iter().filter(|f| !f.pad) {
                            let si = scalar_of(self.ctx, f.ty).unwrap();
                            sub_imm(self.enc, SP, SP, 48);
                            self.var_ptr(vv, S1);
                            if si.float {
                                self.load_field(S1, f, Src::Xmm(VS1));
                                st_d(self.enc, VS1, SP, 16);
                            } else {
                                self.load_field(S1, f, Src::Gpr(S2));
                                st_x(self.enc, S2, SP, 16);
                            }
                            self.col_store_tmp(bv, ci, cols[ci], &si, idx);
                            add_imm(self.enc, SP, SP, 48);
                            ci += 1;
                        }
                    }
                    _ => unreachable!("SoA elem not scalar/struct"),
                }
            }
            _ => {
                let elem = elem_of_ty(self.ctx, bty);
                let esize = type_size(self.ctx, elem);
                self.elem_ptr(bv, idx, esize, S2);
                if is_block_ty(self.ctx, elem) {
                    self.var_ptr(vv, S1);
                    memcpy_regs(self.enc, S2, S1, esize as u32);
                } else {
                    let si = scalar_of(self.ctx, elem).unwrap();
                    if si.float {
                        self.load_xmm(vv, VS1);
                        self.store_elem_si(S2, 0, &si, Src::Xmm(VS1));
                    } else {
                        self.load_gpr(vv, S1);
                        self.store_elem_si(S2, 0, &si, Src::Gpr(S1));
                    }
                }
            }
        }
    }

    fn gen_make_struct(&mut self, ty: TypeId, vals: &[ValId], res: Option<ValId>) {
        let r = res.unwrap();
        let rv = self.val_var(r);
        self.zero_home(rv);
        let st = struct_info(self.ctx, ty).unwrap().clone();
        let mut vi = 0;
        for f in st.fields.iter().filter(|f| !f.pad) {
            let vv = self.val_var(vals[vi]);
            if is_block_ty(self.ctx, f.ty) || matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Fixed { .. }) {
                self.var_ptr(rv, S1);
                let off = (f.bit_off / 8) as i64;
                if off != 0 {
                    add_imm(self.enc, S1, S1, off);
                }
                self.var_ptr(vv, S2);
                let size = type_size(self.ctx, f.ty) as u32;
                memcpy_regs(self.enc, S1, S2, size);
            } else if matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Slice { .. }) {
                // Slice field: store the 16B {ptr, len} header inline.
                self.var_ptr(rv, S1);
                let off = (f.bit_off / 8) as i64;
                if off != 0 {
                    add_imm(self.enc, S1, S1, off);
                }
                self.load_gpr(vv, S2);
                memcpy_regs(self.enc, S1, S2, 16);
            } else {
                let si = scalar_of(self.ctx, f.ty).unwrap();
                self.var_ptr(rv, S1);
                if si.float {
                    self.load_xmm(vv, VS1);
                    self.store_field(S1, f, Src::Xmm(VS1));
                } else {
                    self.load_gpr(vv, S2);
                    self.store_field(S1, f, Src::Gpr(S2));
                }
            }
            vi += 1;
        }
    }

    fn gen_make_sum(&mut self, ty: TypeId, variant: u32, payload: Option<ValId>, res: Option<ValId>) {
        let r = res.unwrap();
        let rv = self.val_var(r);
        self.zero_home(rv);
        let tb = match &self.ctx.types[ty.0 as usize] {
            TypeInfo::Sum { tag_bits, .. } => tag_bytes(*tag_bits) as i32,
            _ => 1,
        };
        self.var_ptr(rv, S1);
        let tag_si = ScalarInfo { bits: (tb * 8) as u32, signed: false, float: false, wire: None, ptr: false };
        mov_imm32z(self.enc, S2, variant);
        self.store_elem_si(S1, 0, &tag_si, Src::Gpr(S2));
        if let Some(pv) = payload {
            let vv = self.val_var(pv);
            let pty = self.var_ty(vv);
            if is_block_ty(self.ctx, pty)
            || matches!(self.ctx.types[pty.0 as usize], TypeInfo::Slice { .. } | TypeInfo::Fixed { .. })
        {
            // Inline-copy payloads: struct/sum blocks plus Fixed
            // arrays and slice headers (16 bytes) ride the same
            // memcpy path — scalar_of() would panic on them.
                self.var_ptr(vv, S2);
                add_imm(self.enc, S1, S1, tb as i64);
                let size = type_size(self.ctx, pty) as u32;
                memcpy_regs(self.enc, S1, S2, size);
            } else {
                let si = scalar_of(self.ctx, pty).unwrap();
                if si.float {
                    self.load_xmm(vv, VS1);
                    self.store_elem_si(S1, tb, &si, Src::Xmm(VS1));
                } else {
                    self.load_gpr(vv, S2);
                    self.store_elem_si(S1, tb, &si, Src::Gpr(S2));
                }
            }
        }
    }

    fn gen_payload(&mut self, sum: ValId, _variant: u32, res: Option<ValId>) {
        let r = res.unwrap();
        let sv = self.val_var(sum);
        let rv = self.val_var(r);
        let sty = self.var_ty(sv);
        let tb = match &self.ctx.types[sty.0 as usize] {
            TypeInfo::Sum { tag_bits, .. } => tag_bytes(*tag_bits) as i32,
            _ => 1,
        };
        let pty = self.var_ty(rv);
        if matches!(self.ctx.types[pty.0 as usize], TypeInfo::Slice { .. }) {
            // Fresh header copy out of the sum (same treatment as a
            // slice FieldLd): the payload header inside the sum
            // temp must not be aliased by the result binding.
            self.uses_alloc = true;
            mov_imm32z(self.enc, 0, 2);
            self.enc.call("__larp_alloc");
            self.var_ptr(sv, S1);
            add_imm(self.enc, S1, S1, tb as i64);
            memcpy_regs(self.enc, 0, S1, 16);
            self.finish_gpr(r, 0);
            return;
        }
        self.var_ptr(sv, S1);
        if is_block_ty(self.ctx, pty)
            || matches!(self.ctx.types[pty.0 as usize], TypeInfo::Fixed { .. })
        {
            // Inline-copy payloads: struct/sum blocks plus Fixed
            // arrays and slice headers (16 bytes) ride the same
            // memcpy path — scalar_of() would panic on them.
            self.var_ptr(rv, S2);
            add_imm(self.enc, S1, S1, tb as i64);
            let size = type_size(self.ctx, pty) as u32;
            memcpy_regs(self.enc, S2, S1, size);
        } else {
            let si = scalar_of(self.ctx, pty).unwrap();
            if si.float {
                let xd = self.res_work_xmm(r);
                self.load_elem_si(S1, tb, &si, Src::Xmm(xd));
                self.finish_xmm(r, xd);
            } else {
                let d = self.res_work_gpr(r);
                self.load_elem_si(S1, tb, &si, Src::Gpr(d));
                self.finish_gpr(r, d);
            }
        }
    }

    fn gen_addr(&mut self, place: &AddrPlace, res: Option<ValId>) {
        let r = res.unwrap();
        let rv = self.val_var(r);
        let d = self.res_work_gpr(r);
        match place {
            AddrPlace::Slot(s) => {
                let sv = self.slot_var(*s);
                if self.slot_is_mut(sv) {
                    self.load_word(sv, d);
                } else {
                    add_imm(self.enc, d, FP, self.home(sv) as i64);
                }
            }
            AddrPlace::Index { base, idx } => {
                let bv = self.val_var(*base);
                let bty = self.var_ty(bv);
                let elem = elem_of_ty(self.ctx, bty);
                let esize = type_size(self.ctx, elem);
                self.elem_ptr(bv, *idx, esize, d);
            }
            AddrPlace::Field { base, field } => {
                let bv = self.val_var(*base);
                let sty = self.var_ty(bv);
                let st = struct_info(self.ctx, sty).unwrap().clone();
                let off = (st.fields[*field as usize].bit_off / 8) as i64;
                self.var_ptr(bv, S1);
                add_imm(self.enc, d, S1, off);
            }
        }
        self.store_gpr(rv, d);
    }

    /// Total header+buffer words for an allocation of `n` elements
    /// (length loaded from `[sp+8]`), computed into S1.
    fn alloc_total_words(&mut self, ty: TypeId, ncols: usize, cols: &[ColKind], esize_words: u64) {
        match &self.ctx.types[ty.0 as usize] {
            TypeInfo::Soa { .. } => {
                mov_imm32z(self.enc, S1, (1 + ncols) as u32);
                for c in cols {
                    match *c {
                        ColKind::Packed(bits) => {
                            ld_x(self.enc, S2, SP, 8);
                            self.mul_bits_const(S2, bits);
                            add_imm(self.enc, S2, S2, 63);
                            lsr_imm(self.enc, S2, S2, 6);
                        }
                        ColKind::Slot(_) | ColKind::F64 => {
                            ld_x(self.enc, S2, SP, 8);
                        }
                        ColKind::F32 => {
                            ld_x(self.enc, S2, SP, 8);
                            add_imm(self.enc, S2, S2, 1);
                            lsr_imm(self.enc, S2, S2, 1);
                        }
                    }
                    add_rr(self.enc, S1, S1, S2);
                }
            }
            TypeInfo::Aos { .. } => {
                ld_x(self.enc, S1, SP, 8);
                if esize_words != 1 {
                    mov_imm64(self.enc, S2, esize_words);
                    mul_rr(self.enc, S1, S1, S2);
                }
                add_imm(self.enc, S1, S1, 2);
            }
            TypeInfo::Fixed { .. } => {
                // Raw literal buffer: ceil(len * esize_bytes / 8) words.
                ld_x(self.enc, S1, SP, 8);
                if esize_words != 1 {
                    mov_imm64(self.enc, S2, esize_words);
                    mul_rr(self.enc, S1, S1, S2);
                }
                add_imm(self.enc, S1, S1, 7);
                lsr_imm(self.enc, S1, S1, 3);
            }
            _ => {
                mov_imm32z(self.enc, S1, 2);
            }
        }
    }

    fn gen_alloc(&mut self, ty: TypeId, len: ValId, res: Option<ValId>) {
        let r = res.unwrap();
        self.uses_alloc = true;
        sub_imm(self.enc, SP, SP, 16);
        self.load_gpr(self.val_var(len), S1);
        st_x(self.enc, S1, SP, 8);
        let (ncols, cols, esize_words) = match &self.ctx.types[ty.0 as usize] {
            TypeInfo::Soa { elem, tight, .. } => {
                let cs = crate::x64::soa_columns(self.ctx, *elem, *tight);
                (cs.len(), cs, 0)
            }
            TypeInfo::Aos { elem, .. } => {
                let sz = type_size(self.ctx, *elem);
                (0, Vec::new(), (sz + 7) / 8)
            }
            TypeInfo::Fixed { elem, .. } => (0, Vec::new(), type_size(self.ctx, *elem)),
            _ => (0, Vec::new(), 0),
        };
        self.alloc_total_words(ty, ncols, &cols, esize_words);
        mov_rr(self.enc, 0, S1);
        self.enc.call("__larp_alloc");
        match &self.ctx.types[ty.0 as usize] {
            TypeInfo::Soa { .. } => {
                ld_x(self.enc, S2, SP, 8);
                st_x(self.enc, S2, 0, 0);
                mov_imm32z(self.enc, S1, (1 + ncols) as u32);
                for (ci, c) in cols.iter().enumerate() {
                    // column pointer = x0 + S1*8 -> S2
                    lsl_imm(self.enc, S2, S1, 3);
                    add_rr(self.enc, S2, S2, 0);
                    st_x(self.enc, S2, 0, ((1 + ci) * 8) as i32);
                    match *c {
                        ColKind::Packed(bits) => {
                            ld_x(self.enc, S2, SP, 8);
                            self.mul_bits_const(S2, bits);
                            add_imm(self.enc, S2, S2, 63);
                            lsr_imm(self.enc, S2, S2, 6);
                        }
                        ColKind::Slot(_) | ColKind::F64 => {
                            ld_x(self.enc, S2, SP, 8);
                        }
                        ColKind::F32 => {
                            ld_x(self.enc, S2, SP, 8);
                            add_imm(self.enc, S2, S2, 1);
                            lsr_imm(self.enc, S2, S2, 1);
                        }
                    }
                    add_rr(self.enc, S1, S1, S2);
                }
            }
            TypeInfo::Aos { .. } => {
                ld_x(self.enc, S2, SP, 8);
                st_x(self.enc, S2, 0, 0);
                add_imm(self.enc, S2, 0, 16);
                st_x(self.enc, S2, 0, 8);
            }
            TypeInfo::Fixed { .. } => {
                // Raw literal buffer: no header words to initialise.
            }
            _ => {
                // Slice: {NULL, len}
                st_x(self.enc, 31, 0, 0);
                ld_x(self.enc, S2, SP, 8);
                st_x(self.enc, S2, 0, 8);
            }
        }
        add_imm(self.enc, SP, SP, 16);
        self.finish_gpr(r, 0);
    }

    fn gen_slice(&mut self, base: ValId, off: Option<ValId>, len: ValId, res: Option<ValId>) {
        let r = res.unwrap();
        self.uses_alloc = true;
        let bv = self.val_var(base);
        let bty = self.var_ty(bv);
        match &self.ctx.types[bty.0 as usize] {
            TypeInfo::Fixed { .. } => self.var_ptr(bv, S1),
            TypeInfo::Slice { .. } => {
                self.load_gpr(bv, S1);
                ld_x(self.enc, S1, S1, 0);
            }
            _ => unreachable!("slice of non-array"),
        }
        if let Some(ov) = off {
            let ety = match &self.ctx.types[bty.0 as usize] {
                TypeInfo::Fixed { elem, .. } | TypeInfo::Slice { elem, .. } => *elem,
                _ => unreachable!("slice of non-array"),
            };
            self.load_gpr(self.val_var(ov), S2);
            mov_imm32z(self.enc, 0, type_size(self.ctx, ety).max(1) as u32);
            mul_rr(self.enc, S2, S2, 0);
            add_rr(self.enc, S1, S1, S2);
        }
        sub_imm(self.enc, SP, SP, 16);
        st_x(self.enc, S1, SP, 0);
        self.load_gpr(self.val_var(len), S1);
        st_x(self.enc, S1, SP, 8);
        mov_imm32z(self.enc, 0, 2);
        self.enc.call("__larp_alloc");
        ld_x(self.enc, S2, SP, 0);
        st_x(self.enc, S2, 0, 0);
        ld_x(self.enc, S2, SP, 8);
        st_x(self.enc, S2, 0, 8);
        add_imm(self.enc, SP, SP, 16);
        self.finish_gpr(r, 0);
    }

    fn st_sp(&mut self, src: u8, disp: i32) {
        if Self::off_ok(disp, 8) {
            st_x(self.enc, src, SP, disp);
        } else {
            add_imm(self.enc, S2, SP, disp as i64);
            st_x(self.enc, src, S2, 0);
        }
    }
    fn ld_sp(&mut self, dst: u8, disp: i32) {
        if Self::off_ok(disp, 8) {
            ld_x(self.enc, dst, SP, disp);
        } else {
            let a = if dst == S1 { S2 } else { S1 };
            add_imm(self.enc, a, SP, disp as i64);
            ld_x(self.enc, dst, a, 0);
        }
    }

    fn gen_syscall(&mut self, nr: ValId, args: &[ValId; 6], res: Option<ValId>) {
        // Stage all seven operands on the stack first (same clobber
        // hazard as x86): AArch64 syscall: x8=nr, x0..x5=args,
        // `svc #0`; kernel returns the value in x0 and preserves
        // the rest, but regalloc treats it as a full call point.
        sub_imm(self.enc, SP, SP, 56);
        self.load_gpr(self.val_var(nr), S1);
        st_x(self.enc, S1, SP, 0);
        for (k, a) in args.iter().enumerate() {
            self.load_gpr(self.val_var(*a), S1);
            st_x(self.enc, S1, SP, (8 * (k + 1)) as i32);
        }
        ld_x(self.enc, 8, SP, 0);
        for k in 0..6 {
            ld_x(self.enc, k as u8, SP, (8 * (k + 1)) as i32);
        }
        if self.os.is_darwin() {
            // Darwin user syscalls live in the 0x2000000 class.
            add_imm(self.enc, 8, 8, 0x200_0000);
        }
        self.enc.w(0xD400_0001); // svc #0
        add_imm(self.enc, SP, SP, 56);
        if let Some(r) = res {
            self.finish_gpr(r, 0);
        }
    }

    fn call_layout(&self, target: u32) -> (Vec<ArgLoc>, Vec<i32>, i32, i32, i32) {
        // (locs, stack offsets, stack bytes, sret offset, sret alloc)
        let tinfo = &self.module.entries[target as usize];
        let sret2 = ret_is_agg(self.ctx, tinfo.ret);
        let locs2 = build_arg_locs_a64(self.ctx, &tinfo.params, sret2, self.set.abi);
        let (offsets, stack_bytes) = stack_offsets(self.ctx, &tinfo.params, &locs2, sret2, self.os);
        let sret_alloc = if sret2 {
            align_up(type_size(self.ctx, tinfo.ret) as i32, 16).max(16)
        } else {
            0
        };
        (locs2, offsets, stack_bytes, stack_bytes, sret_alloc)
    }

    fn call_out_bytes(&self, target: u32) -> i32 {
        let (locs2, _, stack_bytes, _, sret_alloc) = self.call_layout(target);
        stack_bytes + sret_alloc + (locs2.len() as i32 + 1) * 8
    }

    fn gen_call(&mut self, target: u32, args: &[ValId], res: Option<ValId>) {
        let tinfo = &self.module.entries[target as usize];
        let sret2 = ret_is_agg(self.ctx, tinfo.ret);
        let (locs2, offsets, _stack_bytes, sret_off, sret_alloc) = self.call_layout(target);
        let off = if sret2 { 1 } else { 0 };
        let temps_base = sret_off + sret_alloc;
        // Phase 1: materialise each argument into its temp slot.
        for (j, _loc) in locs2.iter().enumerate() {
            if j == 0 && sret2 {
                continue;
            }
            let p = &tinfo.params[j - off];
            let av = self.val_var(args[j - off]);
            let disp = temps_base + (j * 8) as i32;
            if is_block_ty(self.ctx, p.ty) {
                self.var_ptr(av, S1);
                self.st_sp(S1, disp);
            } else if scalar_of(self.ctx, p.ty).map_or(false, |s| s.float) && p.mode != Mode::Mut {
                self.load_xmm(av, VS1);
                if Self::off_ok(disp, 8) {
                    st_d(self.enc, VS1, SP, disp);
                } else {
                    add_imm(self.enc, S2, SP, disp as i64);
                    st_d(self.enc, VS1, S2, 0);
                }
            } else {
                self.load_gpr(av, S1);
                self.st_sp(S1, disp);
            }
        }
        // Phase 2: temps -> real locations.
        for (j, loc) in locs2.iter().enumerate() {
            let temp = temps_base + (j * 8) as i32;
            match *loc {
                ArgLoc::Gpr(r) => {
                    if j == 0 && sret2 {
                        add_imm(self.enc, r, SP, sret_off as i64);
                    } else {
                        self.ld_sp(r, temp);
                    }
                }
                ArgLoc::Xmm(r) => {
                    let p = &tinfo.params[j - off];
                    let bits = scalar_of(self.ctx, p.ty).map_or(64, |s| s.bits);
                    if Self::off_ok(temp, 8) {
                        if bits == 32 {
                            ld_s(self.enc, r, SP, temp);
                        } else {
                            ld_d(self.enc, r, SP, temp);
                        }
                    } else {
                        add_imm(self.enc, S2, SP, temp as i64);
                        if bits == 32 {
                            ld_s(self.enc, r, S2, 0);
                        } else {
                            ld_d(self.enc, r, S2, 0);
                        }
                    }
                }
                ArgLoc::Stack(_) => {
                    self.ld_sp(S1, temp);
                    self.st_sp(S1, offsets[j]);
                }
            }
        }
        let sym = format!("__fn_{}", target);
        self.enc.call(&sym);
        if let Some(r) = res {
            let rv = self.val_var(r);
            let rty = self.var_ty(rv);
            if rty == unit_ty() {
                // nothing
            } else if is_block_ty(self.ctx, rty) {
                let size = type_size(self.ctx, rty) as u32;
                add_imm(self.enc, S1, SP, sret_off as i64);
                self.var_ptr(rv, S2);
                memcpy_regs(self.enc, S2, S1, size);
            } else if scalar_of(self.ctx, rty).map_or(false, |s| s.float) {
                self.finish_xmm(r, 0);
            } else {
                self.finish_gpr(r, 0);
            }
        }
    }
}

fn elem_of_ty(ctx: &Ctx, ty: TypeId) -> TypeId {
    match &ctx.types[ty.0 as usize] {
        TypeInfo::Fixed { elem, .. } | TypeInfo::Slice { elem } | TypeInfo::Soa { elem, .. } | TypeInfo::Aos { elem, .. } => *elem,
        _ => unit_ty(),
    }
}

fn is_ptrval_ty(ctx: &Ctx, ty: TypeId) -> bool {
    matches!(
        ctx.types[ty.0 as usize],
        TypeInfo::Fixed { .. } | TypeInfo::Slice { .. } | TypeInfo::Soa { .. } | TypeInfo::Aos { .. }
    )
}

impl<'a> FnGenA<'a> {
    fn classify(&self) -> VarClass {
        let nvars = self.nslots + self.ir.vals.len();
        let mut float = vec![false; nvars];
        let mut mem = vec![false; nvars];
        for v in 0..nvars {
            let ty = self.var_ty(v);
            let si = scalar_of(self.ctx, ty);
            let deref = self.slot_deref(v, ty);
            if let Some(s) = si {
                if s.float && !deref && !self.slot_is_mut(v) {
                    float[v] = true;
                }
            }
            if is_block_ty(self.ctx, ty) || is_ptrval_ty(self.ctx, ty) {
                mem[v] = true;
            }
        }
        let arg_locs = build_arg_locs_a64(self.ctx, &self.entry.params, self.sret, self.set.abi);
        let off = if self.sret { 1 } else { 0 };
        let mut hints = Vec::new();
        for i in 0..self.nparams {
            hints.push(match arg_locs.get(i + off) {
                Some(ArgLoc::Gpr(r)) => Some(Hint::Gpr(*r)),
                Some(ArgLoc::Xmm(r)) => Some(Hint::Xmm(*r)),
                _ => None,
            });
        }
        // Vars defined by a FieldLd of a slice-typed field call the
        // allocation stub during generation (fresh 16B header).
        let mut def_allocs = vec![false; nvars];
        for b in &self.ir.blocks {
            for ins in &b.ops {
                if let Op::FieldLd { .. } = ins.op {
                    if let Some(r) = ins.res {
                        let s = self.var_ty(self.nslots + r.0 as usize);
                        if matches!(self.ctx.types[s.0 as usize], TypeInfo::Slice { .. }) {
                            def_allocs[self.nslots + r.0 as usize] = true;
                        }
                    }
                }
            }
        }
        VarClass { n_slots: self.nslots, n_params: self.nparams, float, mem, def_allocs, param_hints: hints }
    }

    fn callee_pairs(&self) -> Vec<(u8, u8)> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < self.callee_saved.len() {
            let a = self.callee_saved[i];
            let b = if i + 1 < self.callee_saved.len() { self.callee_saved[i + 1] } else { 31 };
            out.push((a, b));
            i += 2;
        }
        out
    }

    fn gen(&mut self) {
        let vc = self.classify();
        let out = allocate(self.ir, &vc, &self.set);
        self.spills = out.spill_count;
        self.locs = out.locs;
        self.callee_saved = out.callee_saved.clone();
        let simd_plans = if self.allow_simd {
            detect_simd(self.ctx, self.ir, false)
        } else {
            std::collections::HashMap::new()
        };
        let nvars = self.nslots + self.ir.vals.len();
        // Frame layout below x29 mirrors x64.rs: saved fp/lr (16 bytes)
        // plus callee-saved pairs come first, then variable homes,
        // the argument save areas, the sret buffer, and finally the
        // outgoing call area at the bottom.
        let saved_bytes = 16 + 16 * ((self.callee_saved.len() + 1) / 2) as i32;
        self.homes = vec![0; nvars];
        let mut acc: i32 = saved_bytes;
        for v in 0..nvars {
            let ty = self.var_ty(v);
            let inline_fixed = v < self.nslots
                && matches!(self.ctx.types[ty.0 as usize], TypeInfo::Fixed { .. })
                && !self.slot_is_mut(v);
            let hs = if inline_fixed {
                (type_size(self.ctx, ty) as i32).max(8)
            } else {
                home_size(self.ctx, ty) as i32
            };
            acc += hs;
            self.homes[v] = -acc;
        }
        let homes_total = acc;
        self.save_i_disp = -(homes_total + 8);
        self.save_x_disp = -(homes_total + 48 + 8);
        let area_end = homes_total + 112;
        let sret_size = if self.sret {
            align_up(type_size(self.ctx, self.entry.ret) as i32, 8)
        } else {
            0
        };
        self.sret_disp = -(area_end + sret_size);
        let mut max_out: i32 = 0;
        for b in &self.ir.blocks {
            for ins in &b.ops {
                if let Op::Call { target, .. } = &ins.op {
                    max_out = max_out.max(self.call_out_bytes(*target));
                }
            }
        }
        self.total_below_placeholder(area_end, sret_size, max_out, saved_bytes);
        self.prologue();
        for bi in 0..self.ir.blocks.len() {
            self.enc.mark(&format!("__fn{}_b{}", self.fidx, bi));
            self.bounds_seen.clear();
            if let Some(plan) = simd_plans.get(&bi) {
                self.simd_loops += 1;
                self.gen_simd_entry(plan);
            }
            let ops: Vec<Ins> = self.ir.blocks[bi].ops.clone();
            for ins in &ops {
                self.gen_ins(ins);
            }
            match &self.ir.blocks[bi].term {
                Some(Term::Jmp(t)) => {
                    let l = format!("__fn{}_b{}", self.fidx, t);
                    self.enc.jmp(&l);
                }
                Some(Term::Br { cond, t, f }) => {
                    let lt = format!("__fn{}_b{}", self.fidx, t);
                    let lf = format!("__fn{}_b{}", self.fidx, f);
                    // Def-site fusion (M8 Fix 3, see x64): Cmp as this
                    // block's last op leaves its flags live at the jump.
                    let def: Option<(CmpOp, ValId, ValId)> = match self.ir.blocks[bi].ops.last() {
                        Some(last) if last.res == Some(*cond) => match &last.op {
                            Op::Cmp { op, a, b } => Some((*op, *a, *b)),
                            _ => None,
                        },
                        _ => None,
                    };
                    let mut fused = false;
                    if let Some((cop, a, _b)) = def {
                        let aty = self.var_ty(self.val_var(a));
                        if let Some(si) = scalar_of(self.ctx, aty) {
                            if !si.float {
                                let signed = si.signed;
                                let cc = match (cop, signed) {
                                    (CmpOp::Lt, true) => CC_LT,
                                    (CmpOp::Lt, false) => CC_LO,
                                    (CmpOp::Gt, true) => CC_GT,
                                    (CmpOp::Gt, false) => CC_HI,
                                    (CmpOp::Le, true) => CC_LE,
                                    (CmpOp::Le, false) => CC_LS,
                                    (CmpOp::Ge, true) => CC_GE,
                                    (CmpOp::Ge, false) => CC_HS,
                                    (CmpOp::Eq, _) => CC_EQ,
                                    (CmpOp::Ne, _) => CC_NE,
                                };
                                self.enc.bcond(cc, &lt);
                                self.enc.jmp(&lf);
                                fused = true;
                            }
                        }
                    }
                    if !fused {
                        self.load_gpr(self.val_var(*cond), S1);
                        self.enc.cbnz(S1, &lt);
                        self.enc.jmp(&lf);
                    }
                }
                Some(Term::JumpTable { scrut, base, targets, default }) => {
                    // Offset jump table after the indirect branch;
                    // entries patched at finish() to arm-table.
                    self.load_gpr(self.val_var(*scrut), S1);
                    if *base != 0 {
                        if (-3500..=3500).contains(base) {
                            sub_imm(self.enc, S1, S1, *base);
                        } else {
                            mov_imm64(self.enc, S2, *base as u64);
                            sub_rr(self.enc, S1, S1, S2);
                        }
                    }
                    cmp_imm(self.enc, S1, targets.len() as i64);
                    let ldef = format!("__fn{}_b{}", self.fidx, default);
                    self.enc.bcond(CC_HS, &ldef);
                    let tbl = self.enc.fresh_label();
                    self.enc.adrp_load_add(S2, &tbl);
                    ldsw_reg(self.enc, S1, S2, S1);
                    add_rr(self.enc, S2, S2, S1);
                    br(self.enc, S2);
                    while self.enc.buf.len() % 4 != 0 {
                        self.enc.w(0);
                    }
                    self.enc.mark(&tbl);
                    for t in targets {
                        let l = format!("__fn{}_b{}", self.fidx, t);
                        let off = self.enc.here();
                        self.enc.jt.push((off as u32, l, tbl.clone()));
                        self.enc.w(0);
                    }
                }
                Some(Term::Ret(v)) => {
                    self.emit_ret(*v);
                    let l = format!("__fn{}_end", self.fidx);
                    self.enc.jmp(&l);
                }
                None => {
                    let l = format!("__fn{}_end", self.fidx);
                    self.enc.jmp(&l);
                }
            }
        }
        self.enc.mark(&format!("__fn{}_end", self.fidx));
        add_imm(self.enc, SP, SP, self.sub_amt as i64);
        for (a, b) in self.callee_pairs().iter().rev() {
            ldp_post(self.enc, *a, *b, SP, 16);
        }
        ldp_post(self.enc, FP, LR, SP, 16);
        ret(self.enc);
    }

    fn total_below_placeholder(&mut self, area_end: i32, sret_size: i32, max_out: i32, saved_bytes: i32) {
        let total_below = align_up(area_end + sret_size + max_out, 16);
        self.sub_amt = total_below - saved_bytes;
        self.frame_bytes = total_below;
    }

    fn st_disp_d(&mut self, src: u8, disp: i32) {
        add_imm(self.enc, S1, FP, disp as i64);
        st_d(self.enc, src, S1, 0);
    }

    /// Sized load from `[x29 + disp]` into `dst` (prologue stack args).
    fn ld_frame_sized(&mut self, dst: u8, disp: i32, size: i32) {
        if Self::off_ok(disp, size.max(1)) {
            match size {
                1 => ld_b(self.enc, dst, FP, disp),
                2 => ld_h(self.enc, dst, FP, disp),
                4 => ld_w(self.enc, dst, FP, disp),
                _ => ld_x(self.enc, dst, FP, disp),
            }
        } else {
            let a = if dst == S1 { S2 } else { S1 };
            add_imm(self.enc, a, FP, disp as i64);
            match size {
                1 => ld_b(self.enc, dst, a, 0),
                2 => ld_h(self.enc, dst, a, 0),
                4 => ld_w(self.enc, dst, a, 0),
                _ => ld_x(self.enc, dst, a, 0),
            }
        }
    }

    fn prologue(&mut self) {
        stp_pre(self.enc, FP, LR, SP, -16);
        add_imm(self.enc, FP, SP, 0); // mov x29, sp
        for (a, b) in self.callee_pairs() {
            stp_pre(self.enc, a, b, SP, -16);
        }
        add_imm(self.enc, SP, SP, -(self.sub_amt as i64));
        let arg_locs = build_arg_locs_a64(self.ctx, &self.entry.params, self.sret, self.set.abi);
        // Save incoming argument registers.
        let mut seen_g: Vec<u8> = Vec::new();
        let mut seen_x: Vec<u8> = Vec::new();
        for l in &arg_locs {
            match *l {
                ArgLoc::Gpr(r) => {
                    if !seen_g.contains(&r) {
                        seen_g.push(r);
                        if r == 8 {
                            // AAPCS64 sret marker (x8).
                            self.st_disp(8, self.save_i_disp);
                        } else {
                            let gi = self.set.int_params.iter().position(|x| *x == r).unwrap() as i32;
                            self.st_disp(r, self.save_i_disp - 8 * gi);
                        }
                    }
                }
                ArgLoc::Xmm(r) => {
                    if !seen_x.contains(&r) {
                        seen_x.push(r);
                        self.st_disp_d(r, self.save_x_disp - 8 * r as i32);
                    }
                }
                ArgLoc::Stack(_) => {}
            }
        }
        // Materialise block-pointer registers (Gpr block vars point at homes).
        let nvars = self.nslots + self.ir.vals.len();
        for v in 0..nvars {
            let ty = self.var_ty(v);
            if is_block_ty(self.ctx, ty) {
                if let Loc::Gpr(r) = self.loc(v) {
                    add_imm(self.enc, r, FP, self.home(v) as i64);
                }
            }
        }
        // Initialise parameters from the save area / stack.
        let (offsets, _total) = stack_offsets(self.ctx, &self.entry.params, &arg_locs, self.sret, self.os);
        let off = if self.sret { 1 } else { 0 };
        for i in 0..self.nparams {
            let v = i;
            let pty = self.entry.params[i].ty;
            let loc = arg_locs[i + off];
            let is_xmm = matches!(loc, ArgLoc::Xmm(_));
            if is_xmm {
                let r = match loc {
                    ArgLoc::Xmm(r) => r,
                    _ => unreachable!(),
                };
                add_imm(self.enc, S1, FP, (self.save_x_disp - 8 * r as i32) as i64);
                ld_d(self.enc, VS1, S1, 0);
                self.store_xmm_raw(v, VS1);
                continue;
            }
            // A float param passed on the stack (AAPCS64 xi>=8) may
            // still be homed in a SIMD register by regalloc (stack
            // params carry no hint), so load it into the vector
            // scratch and store with store_xmm_raw, not via GPR.
            if let Some(si) = scalar_of(self.ctx, pty) {
                if si.float {
                    let disp = 16 + offsets[i + off];
                    add_imm(self.enc, S1, FP, disp as i64);
                    if si.bits == 32 {
                        ld_s(self.enc, VS1, S1, 0);
                    } else {
                        ld_d(self.enc, VS1, S1, 0);
                    }
                    self.store_xmm_raw(v, VS1);
                    continue;
                }
            }
            match loc {
                ArgLoc::Gpr(r) => {
                    let gi = self.set.int_params.iter().position(|x| *x == r).unwrap() as i32;
                    self.ld_disp(S1, self.save_i_disp - 8 * gi);
                }
                ArgLoc::Stack(_) => {
                    let disp = 16 + offsets[i + off];
                    let sz = if self.os.is_darwin() { arg_size(self.ctx, pty) } else { 8 };
                    self.ld_frame_sized(S1, disp, sz);
                }
                ArgLoc::Xmm(_) => unreachable!(),
            }
            if is_block_ty(self.ctx, pty) && !self.slot_is_mut(v) {
                let size = self.agg_size(v);
                self.var_ptr(v, S2);
                memcpy_regs(self.enc, S2, S1, size);
            } else {
                if let Some(si) = scalar_of(self.ctx, pty) {
                    if !si.float && !si.ptr {
                        clean_si(self.enc, S1, &si);
                    }
                }
                self.store_word(v, S1);
            }
        }
        // Zero inline local slots (match the C oracle's `= {0}` slots).
        for v in self.nparams..self.nslots {
            let ty = self.var_ty(v);
            let inline_fixed = matches!(self.ctx.types[ty.0 as usize], TypeInfo::Fixed { .. })
                && !self.slot_is_mut(v);
            if (is_block_ty(self.ctx, ty) || inline_fixed) && !self.slot_is_mut(v) {
                self.zero_home(v);
            }
        }
    }

    fn emit_ret(&mut self, v: ValId) {
        let rty = self.entry.ret;
        if rty == unit_ty() {
            return;
        }
        let vv = self.val_var(v);
        if is_block_ty(self.ctx, rty) {
            let size = self.agg_size(vv);
            self.var_ptr(vv, S1);
            self.ld_disp(S2, self.save_i_disp);
            memcpy_regs(self.enc, S2, S1, size);
        } else if scalar_of(self.ctx, rty).map_or(false, |s| s.float) {
            self.load_xmm(vv, 0);
        } else {
            self.load_gpr(vv, 0);
        }
    }
}

impl<'a> FnGenA<'a> {
    fn simd_colptr(&mut self, base: BaseSrc, col: usize) {
        // Slot bases are loaded fresh here (body-local Load results
        // would be uninitialized on vector-loop entry); Val bases are
        // dominating Allocs whose homes hold the header pointer.
        match base {
            BaseSrc::Slot(s) => self.load_gpr(self.slot_var(s), S1),
            BaseSrc::Val(v) => self.load_gpr(self.val_var(v), S1),
        }
        ld_x(self.enc, S2, S1, (8 + 8 * col) as i32);
    }

    fn simd_addr(&mut self, bits: u32, ivar_slot: u32) {
        // S2 = column pointer (from simd_colptr); S1 = addr.
        self.load_gpr(self.slot_var(ivar_slot), S1);
        if bits == 32 {
            lsl_imm(self.enc, S1, S1, 2);
        } else {
            lsl_imm(self.enc, S1, S1, 3);
        }
        add_rr(self.enc, S1, S1, S2);
    }

    fn simd_load_packed(&mut self, dst: u8, base: BaseSrc, col: usize, bits: u32, ivar_slot: u32) {
        self.simd_colptr(base, col);
        self.simd_addr(bits, ivar_slot);
        ld_q(self.enc, dst, S1, 0);
    }

    fn simd_store_packed(&mut self, src: u8, base: BaseSrc, col: usize, bits: u32, ivar_slot: u32) {
        self.simd_colptr(base, col);
        self.simd_addr(bits, ivar_slot);
        st_q(self.enc, src, S1, 0);
    }

    fn simd_expr(&mut self, e: &VExpr, dst: u8, tmp: u8, plan: &SimdPlan) {
        match e {
            VExpr::Field { base, col } => {
                self.simd_load_packed(dst, *base, *col, plan.bits, plan.ivar_slot);
            }
            VExpr::Scalar { base } => {
                self.simd_load_packed(dst, *base, 0, plan.bits, plan.ivar_slot);
            }
            VExpr::InvSlot(s) => {
                self.load_xmm(self.slot_var(*s), dst);
                dup_vec(self.enc, dst, dst, plan.bits);
            }
            VExpr::InvVal(v) => {
                self.load_xmm(self.val_var(*v), dst);
                dup_vec(self.enc, dst, dst, plan.bits);
            }
            VExpr::ConstF(f) => {
                if plan.bits == 32 {
                    mov_imm32z(self.enc, S1, (*f as f32).to_bits());
                    fmov_gpr_s(self.enc, dst, S1);
                } else {
                    mov_imm64(self.enc, S1, f.to_bits());
                    fmov_gpr_d(self.enc, dst, S1);
                }
                dup_vec(self.enc, dst, dst, plan.bits);
            }
            VExpr::IvarCast { slot } => {
                // dst = [i, i+1, i+2, i+3] as f32 (shared planner:
                // bits==32 only; entry guards bound <= i32::MAX).
                debug_assert_eq!(plan.bits, 32);
                self.load_gpr(self.slot_var(*slot), S1);
                fmov_gpr_s(self.enc, dst, S1);
                dup_vec(self.enc, dst, dst, 32); // [i,i,i,i]
                mov_imm64(self.enc, S1, 0x0000_0001_0000_0000);
                mov_imm64(self.enc, S2, 0x0000_0003_0000_0002);
                sub_imm(self.enc, SP, SP, 16);
                st_x(self.enc, S1, SP, 0);
                st_x(self.enc, S2, SP, 8);
                ld_q(self.enc, tmp, SP, 0); // tmp = [0,1,2,3]
                add_imm(self.enc, SP, SP, 16);
                add_vec_s32(self.enc, dst, dst, tmp);
                scvtf_vec_s32(self.enc, dst, dst);
            }
            VExpr::AndCast { slot, mask } => {
                // dst = [(i+k) & mask for k=0..3] as f32 (shared
                // planner: bits==32; entry guards bound <= i32::MAX
                // so lanes stay non-negative like the scalar i64
                // and/cast path).
                debug_assert_eq!(plan.bits, 32);
                self.load_gpr(self.slot_var(*slot), S1);
                fmov_gpr_s(self.enc, dst, S1);
                dup_vec(self.enc, dst, dst, 32); // [i,i,i,i]
                mov_imm64(self.enc, S1, 0x0000_0001_0000_0000);
                mov_imm64(self.enc, S2, 0x0000_0003_0000_0002);
                sub_imm(self.enc, SP, SP, 16);
                st_x(self.enc, S1, SP, 0);
                st_x(self.enc, S2, SP, 8);
                ld_q(self.enc, tmp, SP, 0); // tmp = [0,1,2,3]
                add_imm(self.enc, SP, SP, 16);
                add_vec_s32(self.enc, dst, dst, tmp); // [i..i+3]
                mov_imm64(self.enc, S1, *mask as u64);
                fmov_gpr_s(self.enc, tmp, S1);
                dup_vec(self.enc, tmp, tmp, 32); // [mask x4]
                and_vec(self.enc, dst, dst, tmp);
                scvtf_vec_s32(self.enc, dst, dst);
            }
            VExpr::Alu { op, l, r } => {
                let l_alu = matches!(**l, VExpr::Alu { .. });
                let r_alu = matches!(**r, VExpr::Alu { .. });
                if r_alu && !l_alu {
                    // Compound right operand first (mirrors x64): the
                    // leaf left operand needs no stack spill.
                    self.simd_expr(r, tmp, dst, plan);
                    self.simd_expr(l, dst, tmp, plan);
                } else if l_alu && r_alu {
                    self.simd_expr(l, dst, tmp, plan);
                    sub_imm(self.enc, SP, SP, 16);
                    st_q(self.enc, dst, SP, 0);
                    self.simd_expr(r, tmp, dst, plan);
                    ld_q(self.enc, dst, SP, 0);
                    add_imm(self.enc, SP, SP, 16);
                } else {
                    self.simd_expr(l, dst, tmp, plan);
                    self.simd_expr(r, tmp, dst, plan);
                }
                match op {
                    AluOp::Add => fadd_vec(self.enc, dst, dst, tmp, plan.bits),
                    AluOp::Sub => fsub_vec(self.enc, dst, dst, tmp, plan.bits),
                    AluOp::Mul => fmul_vec(self.enc, dst, dst, tmp, plan.bits),
                    _ => unreachable!(),
                }
            }
        }
    }

    fn gen_simd_entry(&mut self, plan: &SimdPlan) {
        let top = self.enc.fresh_label();
        let tail = self.enc.fresh_label();
        let end_label = format!("__fn{}_b{}", self.fidx, plan.end_block);
        let iv = self.slot_var(plan.ivar_slot);
        // Vector loop condition: ivar + lanes <= bound (unsigned).
        self.enc.mark(&top);
        self.load_gpr(self.val_var(plan.bound), S1);
        self.load_gpr(iv, S2);
        add_imm(self.enc, S2, S2, plan.lanes as i64);
        cmp_rr(self.enc, S2, S1);
        self.enc.bcond(CC_HI, &tail);
        if plan.ivar_cast {
            // SCVTF treats lanes as signed: require bound <= i32::MAX
            // so ivar+lane (all >= 0 here) matches the scalar cast.
            self.load_gpr(self.val_var(plan.bound), S1);
            mov_imm64(self.enc, S2, 0x7FFF_FFFF);
            cmp_rr(self.enc, S1, S2);
            self.enc.bcond(CC_HI, &tail);
        }
        for g in &plan.groups.clone() {
            self.simd_expr(&g.expr, VS1, VS2, plan);
            self.simd_store_packed(VS1, g.dest_base, g.dest_col, plan.bits, plan.ivar_slot);
        }
        self.load_gpr(iv, S1);
        add_imm(self.enc, S1, S1, plan.lanes as i64);
        self.store_gpr(iv, S1);
        self.enc.jmp(&top);
        // Scalar tail: if ivar >= bound exit the loop entirely.
        self.enc.mark(&tail);
        self.load_gpr(iv, S1);
        self.load_gpr(self.val_var(plan.bound), S2);
        cmp_rr(self.enc, S1, S2);
        self.enc.bcond(CC_HS, &end_label);
        // Fall through into the original scalar body ops; its terminator
        // jumps to the header, which re-enters this block (vector check
        // first, then the tail check) until the bound is reached.
    }
}

// ---------------------------------------------------------------------------
// Whole-program AArch64 compilation
// ---------------------------------------------------------------------------

fn op_can_trap(op: &Op) -> bool {
    match op {
        Op::Trap => true,
        Op::Alu { op, .. } => matches!(op, AluOp::Add | AluOp::Sub | AluOp::Mul | AluOp::Div),
        Op::IndexLd { len, .. } => len.is_some(),
        Op::IndexSt { len, .. } => len.is_some(),
        _ => false,
    }
}

/// Compile a checked module to an AArch64 object (code + fixups +
/// rodata) for `os`. `entry_name` is "main" (or "kernel" when
/// freestanding).

/// Encode one function body into `enc` (register allocation included),
/// returning its stats and whether it uses the bump allocator.
fn encode_one_a64(ctx: &Ctx, module: &Module, i: usize, e: &FnInfo, enc: &mut Enc, os: A64Os, allow_simd: bool, rodahdrs: &std::collections::HashMap<(String, u64, u64), String>) -> (FnStats, bool) {
    let ir = e.ir.as_ref().unwrap();
    let start = enc.buf.len();
    let calls = ir.blocks.iter().flat_map(|b| &b.ops).filter(|x| matches!(x.op, Op::Call { .. })).count();
    let traps = ir.blocks.iter().flat_map(|b| &b.ops).filter(|x| op_can_trap(&x.op)).count();
    enc.mark(&format!("__fn_{}", i));
    let (flags_only, preserve_flags, sel_fuse) = crate::x64::cmp_fusion_maps(ctx, ir);
    let mut g = FnGenA {
        ctx,
        enc: &mut *enc,
        module,
        fidx: i,
        entry: e,
        ir,
        set: RegSet::aarch64(os.abi()),
        os,
        locs: Vec::new(),
        homes: Vec::new(),
        nslots: ir.slots.len(),
        nparams: e.params.len(),
        sret: ret_is_agg(ctx, e.ret),
        sub_amt: 0,
        save_i_disp: 0,
        save_x_disp: 0,
        sret_disp: 0,
        callee_saved: Vec::new(),
        uses_alloc: false,
        allow_simd,
        spills: 0,
        simd_loops: 0,
        frame_bytes: 0,
        transparent: crate::x64::transparent_loads(ir),
        slice_ptrvals: crate::x64::slice_ptrvals(ctx, ir),
        flags_only,
        preserve_flags,
        sel_fuse,
        bounds_seen: crate::fxhash::FxHashSet::default(),
        rodahdrs,
    };
    g.gen();
    let frame_bytes = g.frame_bytes;
    let spills = g.spills;
    let simd_loops = g.simd_loops;
    let used_alloc = g.uses_alloc;
    let bytes = enc.buf.len() - start;
    let insns: usize = ir.blocks.iter().map(|b| b.ops.len()).sum();
    (FnStats {
        insns,
        bytes,
        stk_bytes: frame_bytes,
        spills,
        calls,
        traps,
        simd_loops: simd_loops as usize,
    }, used_alloc)
}

pub fn compile_aarch64_entry(
    ctx: &Ctx,
    module: &Module,
    entry_name: &str,
    os: A64Os,
    allow_simd: bool,
) -> LResult<(ObjectFile, CompileStats)> {
    let (live, bss_size) = crate::x64::reachable_fns(ctx, module, entry_name)?;
    let entry_idx = crate::x64::live_name_index(ctx, module, entry_name);
    let (hdr_list, hdr_map) = crate::x64::rodahdr_scan(module, &live);
    let hdr_map_ref = &hdr_map;
    let mut enc = Enc::new();
    let mut uses_alloc = bss_size > 0;
    let mut per_fn: Vec<FnStats> = (0..module.entries.len()).map(|_| FnStats::default()).collect();
    let threads = crate::par_threads(live.len());
    if threads <= 1 {
        for &i in &live {
            let e = &module.entries[i];
            let (st, ua) = encode_one_a64(ctx, module, i, e, &mut enc, os, allow_simd, &hdr_map);
            uses_alloc |= ua;
            per_fn[i] = st;
        }
    } else {
        // Per-thread Enc buffers merged in `live` order (see x64.rs):
        // chunk-local fresh labels are renamed on merge, `__fn_*`
        // labels are globally unique and referenced by the serial tail.
        struct EncChunk {
            buf: Vec<u8>,
            labels: HashMap<String, u64>,
            fixups: Vec<Fixup>,
            stats: Vec<(usize, FnStats)>,
            uses_alloc: bool,
        }
        let chunk_len = (live.len() + threads - 1) / threads;
        let chunks: Vec<EncChunk> = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for part in live.chunks(chunk_len) {
                handles.push(s.spawn(move || {
                    let mut enc = Enc::new();
                    let mut stats: Vec<(usize, FnStats)> = Vec::with_capacity(part.len());
                    let mut ua_any = false;
                    for &i in part {
                        let e = &module.entries[i];
                        let (st, ua) = encode_one_a64(ctx, module, i, e, &mut enc, os, allow_simd, hdr_map_ref);
                        ua_any |= ua;
                        stats.push((i, st));
                    }
                    EncChunk { buf: enc.buf, labels: enc.labels, fixups: enc.fixups, stats, uses_alloc: ua_any }
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let is_fresh = |name: &str| -> bool {
            name.len() > 3 && name.starts_with("__h") && name[3..].bytes().all(|b| b.is_ascii_digit())
        };
        for (ci, ch) in chunks.into_iter().enumerate() {
            uses_alloc |= ch.uses_alloc;
            for (i, st) in ch.stats {
                per_fn[i] = st;
            }
            let base = enc.buf.len() as u64;
            enc.buf.extend_from_slice(&ch.buf);
            let suffix = format!("_p{}", ci);
            for mut fx in ch.fixups {
                fx.off += base as u32;
                if is_fresh(&fx.sym) {
                    fx.sym.push_str(&suffix);
                }
                enc.fixups.push(fx);
            }
            for (name, off) in ch.labels {
                let key = if is_fresh(&name) { format!("{}{}", name, suffix) } else { name };
                enc.labels.insert(key, off + base);
            }
        }
    }
    // Entry sequence + trap stubs per OS.
    match os {
        A64Os::Linux => {
            enc.mark("_start");
            mov_imm32z(&mut enc, FP, 0);
            for c in &module.checks {
                enc.call(&format!("__fn_{}", c));
                let ok = format!("__chk_ok_{}", c);
                enc.cbnz(0, &ok);
                mov_imm32z(&mut enc, 0, 104);
                enc.jmp("__exit_group");
                enc.mark(&ok);
            }
            enc.call(&format!("__fn_{}", entry_idx));
            enc.jmp("__exit_group");
            for (label, code) in [("__trap_overflow", 101u32), ("__trap_div0", 102), ("__trap_bounds", 103), ("__trap_check", 104)] {
                enc.mark(label);
                mov_imm32z(&mut enc, 0, code);
                enc.jmp("__exit_group");
            }
            enc.mark("__exit_group");
            mov_imm32z(&mut enc, 8, 94); // exit_group
            svc(&mut enc, 0);
            let here = enc.fresh_label();
            enc.mark(&here);
            enc.jmp(&here);
        }
        A64Os::Darwin => {
            enc.mark("__mac_entry");
            for c in &module.checks {
                enc.call(&format!("__fn_{}", c));
                let ok = format!("__chk_ok_{}", c);
                enc.cbnz(0, &ok);
                enc.jmp("__trap_check");
                enc.mark(&ok);
            }
            enc.call(&format!("__fn_{}", entry_idx));
            enc.jmp("__exit_darwin");
            for (label, code) in [("__trap_overflow", 101u32), ("__trap_div0", 102), ("__trap_bounds", 103), ("__trap_check", 104)] {
                enc.mark(label);
                mov_imm32z(&mut enc, 0, code);
                enc.jmp("__exit_darwin");
            }
            enc.mark("__exit_darwin");
            enc.adrp_load_add(S1, "__imp__exit");
            ld_x(&mut enc, S1, S1, 0);
            br(&mut enc, S1);
        }
        A64Os::Windows => {
            // pe.rs's stub calls __win_entry (via entry_fn) with a
            // return address in x30; run checks, then tail-jump to the
            // entry function so its `ret` returns to the stub.
            enc.mark("__win_entry");
            for c in &module.checks {
                enc.call(&format!("__fn_{}", c));
                let ok = format!("__win_chk_ok_{}", c);
                enc.cbnz(0, &ok);
                enc.jmp("__trap_check");
                enc.mark(&ok);
            }
            enc.jmp(&format!("__fn_{}", entry_idx));
            for (label, code) in [("__trap_overflow", 101u32), ("__trap_div0", 102), ("__trap_bounds", 103), ("__trap_check", 104)] {
                enc.mark(label);
                mov_imm32z(&mut enc, 0, code);
                enc.adrp_load_add(S1, "__imp_ExitProcess");
                ld_x(&mut enc, S1, S1, 0);
                br(&mut enc, S1);
            }
        }
    }
    if uses_alloc {
        emit_alloc_stub(&mut enc, os);
    }
    let (code, fixups, labels) = enc.finish();
    let mut syms: HashMap<String, SymVal> = HashMap::new();
    for (name, off) in &labels {
        syms.insert(name.clone(), SymVal::Code(*off));
    }
    // rodata: 2^63 constants for unsigned->float casts
    let mut rodata: Vec<u8> = Vec::new();
    let f64_off = rodata.len() as u64;
    rodata.extend_from_slice(&(9223372036854775808f64).to_bits().to_le_bytes());
    syms.insert("__f63_64".to_string(), SymVal::Rodata(f64_off));
    let f32_off = rodata.len() as u64;
    rodata.extend_from_slice(&(9223372036854775808f32).to_bits().to_le_bytes());
    syms.insert("__f63_32".to_string(), SymVal::Rodata(f32_off));
    let mut seen_blobs: std::collections::HashMap<Vec<u8>, u64> = Default::default();
    for ci in &module.consts {
        if let Some(bytes) = crate::x64::serialize_const_array(ctx, ci) {
            let off = match seen_blobs.get(&bytes) {
                Some(&o) => o,
                None => {
                    while rodata.len() % 8 != 0 {
                        rodata.push(0);
                    }
                    let off = rodata.len() as u64;
                    rodata.extend_from_slice(&bytes);
                    seen_blobs.insert(bytes, off);
                    off
                }
            };
            syms.insert(format!("__const_{}", ctx.sym_name(ci.name)), SymVal::Rodata(off));
        }
    }
    for (n, (_k, sym)) in hdr_list.iter().enumerate() {
        syms.insert(sym.clone(), SymVal::Bss((n as u64) * 16));
    }
    let stats = CompileStats { per_fn, rodata_bytes: rodata.len() };
    let entry_sym = match os {
        A64Os::Linux => "_start".to_string(),
        A64Os::Darwin => "__mac_entry".to_string(),
        A64Os::Windows => "__win_entry".to_string(),
    };
    let entry_fn = match os {
        A64Os::Linux => format!("__fn_{}", entry_idx),
        A64Os::Darwin => "__mac_entry".to_string(),
        A64Os::Windows => "__win_entry".to_string(),
    };
    Ok((
        ObjectFile {
            code,
            syms,
            fixups,
            rodata,
            bss_size: (hdr_list.len() as u64) * 16,
            entry: entry_sym,
            entry_fn,
        },
        stats,
    ))
}

/// Compile with the conventional entry-name selection (kernel when
/// freestanding, main otherwise).
pub fn compile_aarch64(
    ctx: &Ctx,
    module: &Module,
    os: A64Os,
    freestanding: bool,
    allow_simd: bool,
) -> LResult<(ObjectFile, CompileStats)> {
    let entry_name = if freestanding { "kernel".to_string() } else { "main".to_string() };
    compile_aarch64_entry(ctx, module, &entry_name, os, allow_simd)
}

/// Allocator: x0 = nwords -> x0 = zeroed block of nwords*8 bytes.
/// Linux: raw mmap syscall (222). Darwin: mmap (197) via svc 0x80
/// with the number in x16. Windows: VirtualAlloc through the IAT.
/// Preserves x16/x17 (the scratch pair) like the x86-64 stub.
fn emit_alloc_stub(enc: &mut Enc, os: A64Os) {
    enc.mark("__larp_alloc");
    stp_pre(enc, S1, S2, SP, -16);
    mov_rr(enc, 1, 0);
    lsl_imm(enc, 1, 1, 3);
    let done = enc.fresh_label();
    enc.cbz(1, &done);
    enc.mark(&done);
    // (size is now max(nwords*8, 8) via the cbz skip below)
    match os {
        A64Os::Linux => {
            mov_imm32z(enc, 0, 0); // addr = NULL
            mov_imm32z(enc, 2, 3); // PROT_READ|PROT_WRITE
            mov_imm32z(enc, 3, 0x22); // MAP_PRIVATE|MAP_ANONYMOUS
            movn(enc, 5, 0, 0); // fd = -1 ... (x5 unused by Linux mmap arg order x4=fd)
            movn(enc, 4, 0, 0); // fd = -1
            mov_imm32z(enc, 5, 0); // offset = 0
            mov_imm32z(enc, 8, 222); // SYS_mmap (aarch64)
            svc(enc, 0);
        }
        A64Os::Darwin => {
            mov_imm32z(enc, 0, 0);
            mov_imm32z(enc, 2, 3);
            mov_imm32z(enc, 3, 0x22);
            movn(enc, 4, 0, 0); // fd = -1 (Darwin mmap: x4)
            mov_imm32z(enc, 5, 0); // offset
            mov_imm32z(enc, 16, 197); // SYS_mmap (Darwin, padded = 197)
            svc(enc, 0x80);
        }
        A64Os::Windows => {
            mov_imm32z(enc, 0, 0); // lpAddress = NULL
            mov_imm32z(enc, 2, 0x3000); // MEM_COMMIT|MEM_RESERVE
            mov_imm32z(enc, 3, 0x04); // PAGE_READWRITE
            enc.adrp_load_add(S1, "__imp_VirtualAlloc");
            ld_x(enc, S1, S1, 0);
            blr(enc, S1);
        }
    }
    ldp_post(enc, S1, S2, SP, 16);
    ret(enc);
}
