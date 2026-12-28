//! Direct x86-64 machine-code emission from the checked IR in `ir.rs`.
//! No assembler/linker is involved: bytes plus RIP-relative fixups are
//! produced in memory and handed to `elf.rs` for final assembly. The
//! aggregate representation mirrors the checker layout exactly (struct
//! field bit offsets, sum tag+payload packing, slice `{ptr,len}`), while
//! SoA/AoS values live in a `{n, …}` header struct pointing at bump
//! allocated column buffers (see `__larp_alloc`).
use crate::check::*;
use crate::elf::{Fixup, ObjectFile, SymVal};
use crate::ir::*;
use crate::regalloc::*;
use crate::{Ctx, Err, LResult, TypeId};
use std::collections::HashMap;

pub struct CompileOpts {
    pub freestanding: bool,
    pub entry: Option<String>,
}

/// Per-function metrics collected during native compilation (for `xray`).
#[derive(Clone, Debug, Default)]
pub struct FnStats {
    pub insns: usize,
    pub bytes: usize,
    pub stk_bytes: i32,
    pub spills: u32,
    pub calls: usize,
    pub traps: usize,
    pub simd_loops: usize,
}

/// Whole-program compile statistics.
#[derive(Clone, Debug, Default)]
pub struct CompileStats {
    /// Indexed by module entry index (0 for unreachable fns).
    pub per_fn: Vec<FnStats>,
    pub rodata_bytes: usize,
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Mem {
    Reg(u8),
    Off(u8, i32),
    Idx { base: u8, index: u8, scale: u8, disp: i32 },
    Rip(String),
}

fn is_mem_reg(m: &Mem) -> (bool, bool) {
    // (rex_x_needed, rex_b_needed)
    match m {
        Mem::Reg(r) => (false, *r >= 8),
        Mem::Off(r, _) => (false, *r >= 8),
        Mem::Idx { base, index, .. } => (*index >= 8, *base >= 8),
        Mem::Rip(_) => (false, false),
    }
}

#[derive(Default)]
struct Enc {
    buf: Vec<u8>,
    labels: HashMap<String, u64>,
    fixups: Vec<Fixup>,
    fresh: u32,
}

impl Enc {
    fn new() -> Enc {
        Enc::default()
    }
    fn e1(&mut self, b: u8) {
        self.buf.push(b);
    }
    fn e4(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn e8(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn rex(&mut self, w: bool, r: bool, x: bool, b: bool) {
        if w || r || x || b {
            self.e1(0x40 | ((w as u8) << 3) | ((r as u8) << 2) | ((x as u8) << 1) | (b as u8));
        }
    }
    fn mark(&mut self, name: &str) {
        self.labels.insert(name.to_string(), self.buf.len() as u64);
    }
    fn fresh_label(&mut self) -> String {
        self.fresh += 1;
        format!("__h{}", self.fresh)
    }
    fn fixup_here(&mut self, sym: &str) {
        self.fixups.push(Fixup { off: self.buf.len() as u32, sym: sym.to_string(), kind: crate::elf::FixupKind::PcRel32 });
        self.e4(0);
    }
    fn jmp(&mut self, sym: &str) {
        self.e1(0xE9);
        self.fixup_here(sym);
    }
    fn jcc(&mut self, cc: u8, sym: &str) {
        self.e1(0x0F);
        self.e1(0x80 + cc);
        self.fixup_here(sym);
    }
    fn call(&mut self, sym: &str) {
        self.e1(0xE8);
        self.fixup_here(sym);
    }
    /// `call qword [rip+sym]` (FF 15 disp32) — used for PE IAT imports.
    fn call_mem(&mut self, sym: &str) {
        self.e1(0xFF);
        self.e1(0x15);
        self.fixup_here(sym);
    }
    /// `jmp qword [rip+sym]` (FF 25 disp32) — used for PE IAT imports.
    fn jmp_mem(&mut self, sym: &str) {
        self.e1(0xFF);
        self.e1(0x25);
        self.fixup_here(sym);
    }
    /// Encode ModRM(+SIB+disp) for `reg` (3-bit field) and memory operand.
    /// Caller must have emitted REX already (with matching R/X/B bits).
    fn modrm(&mut self, reg: u8, mem: &Mem) {
        match mem {
            Mem::Reg(r) => {
                self.e1((3 << 6) | ((reg & 7) << 3) | (r & 7));
            }
            Mem::Rip(sym) => {
                self.e1(((reg & 7) << 3) | 5);
                self.fixup_here(sym);
            }
            Mem::Off(base, disp) => {
                self.modrm_off(reg, *base as u16, 4, 0, *disp);
            }
            Mem::Idx { base, index, scale, disp } => {
                let (md, db) = mod_disp((*base & 7) == 5, *disp);
                self.e1((md << 6) | ((reg & 7) << 3) | 4);
                self.e1((scale_bits(*scale) << 6) | ((*index & 7) << 3) | (*base & 7));
                self.disp_bytes(md, db);
            }
        }
    }
    fn modrm_off(&mut self, reg: u8, base: u16, _idx: u8, _scale: u8, disp: i32) {
        let base3 = (base & 7) as u8;
        let sib = base3 == 4;
        let (md, db) = mod_disp(base3 == 5, disp);
        let rm = if sib { 4 } else { base3 };
        self.e1((md << 6) | ((reg & 7) << 3) | rm);
        if sib {
            self.e1((0 << 6) | (4 << 3) | base3);
        }
        self.disp_bytes(md, db);
    }
    fn disp_bytes(&mut self, md: u8, db: i32) {
        match md {
            1 => self.e1(db as i8 as u8),
            2 => self.e4(db as u32),
            _ => {}
        }
    }
    /// Patch fixups whose symbol is a locally marked label; return the rest.
    fn finish(mut self) -> (Vec<u8>, Vec<Fixup>, HashMap<String, u64>) {
        let mut rest = Vec::new();
        for fx in self.fixups {
            if let Some(t) = self.labels.get(&fx.sym) {
                let rel = (*t as i64 - (fx.off as i64 + 4)) as i32;
                let o = fx.off as usize;
                self.buf[o..o + 4].copy_from_slice(&rel.to_le_bytes());
            } else {
                rest.push(fx);
            }
        }
        (self.buf, rest, self.labels)
    }
}

fn scale_bits(scale: u8) -> u8 {
    match scale {
        1 => 0,
        2 => 1,
        4 => 2,
        _ => 3,
    }
}

fn mod_disp(base5: bool, disp: i32) -> (u8, i32) {
    if disp == 0 && !base5 {
        (0, 0)
    } else if (-128..=127).contains(&disp) {
        (1, disp)
    } else {
        (2, disp)
    }
}


// Condition codes.
const CC_B: u8 = 2;
const CC_AE: u8 = 3;
const CC_E: u8 = 4;
const CC_NE: u8 = 5;
const CC_BE: u8 = 6;
const CC_A: u8 = 7;
const CC_S: u8 = 8;
const CC_NS: u8 = 9;
const CC_L: u8 = 12;
const CC_GE: u8 = 13;
const CC_LE: u8 = 14;
const CC_G: u8 = 15;
const CC_O: u8 = 0;
const CC_NO: u8 = 1;

fn rex_rr(e: &mut Enc, w: bool, reg: u8, rm: &Mem) {
    let (x, b) = is_mem_reg(rm);
    e.rex(w, reg >= 8, x, b);
}

fn mov_rr(e: &mut Enc, d: u8, s: u8) {
    rex_rr(e, true, s, &Mem::Reg(d));
    e.e1(0x89);
    e.modrm(s, &Mem::Reg(d));
}
fn mov_r_imm32s(e: &mut Enc, d: u8, v: i32) {
    e.rex(true, false, false, d >= 8);
    e.e1(0xC7);
    e.modrm(0, &Mem::Reg(d));
    e.e4(v as u32);
}
fn mov_r_imm64(e: &mut Enc, d: u8, v: u64) {
    e.rex(true, false, false, d >= 8);
    e.e1(0xB8 | (d & 7));
    e.e8(v);
}
fn mov_r_imm32z(e: &mut Enc, d: u8, v: u32) {
    e.rex(false, false, false, d >= 8);
    e.e1(0xB8 | (d & 7));
    e.e4(v);
}
fn mov_r_m(e: &mut Enc, d: u8, m: &Mem) {
    rex_rr(e, true, d, m);
    e.e1(0x8B);
    e.modrm(d, m);
}
fn mov_m_r(e: &mut Enc, m: &Mem, s: u8) {
    rex_rr(e, true, s, m);
    e.e1(0x89);
    e.modrm(s, m);
}
/// Store the low `sz` bytes (1/2/4/8) of `s` to memory. With `sz < 8`
/// a REX byte is emitted only when the operands need one, so byte
/// stores of registers 4..8 would need care; the sole caller uses S2.
fn mov_m_r_sz(e: &mut Enc, m: &Mem, s: u8, sz: u32) {
    match sz {
        8 => {
            rex_rr(e, true, s, m);
            e.e1(0x89);
        }
        4 => {
            rex_rr(e, false, s, m);
            e.e1(0x89);
        }
        2 => {
            e.e1(0x66);
            rex_rr(e, false, s, m);
            e.e1(0x89);
        }
        _ => {
            rex_rr(e, false, s, m);
            e.e1(0x88);
        }
    }
    e.modrm(s, m);
}
/// `mov [m], 0` of `sz` bytes (1, 2, 4 or 8) via immediate store.
/// `mov qword [m], imm32` (sign-extended).
fn mov_m_imm32s(e: &mut Enc, m: &Mem, v: i32) {
    rex_rr(e, true, 0, m);
    e.e1(0xC7);
    e.modrm(0, m);
    e.e4(v as u32);
}
fn mov_m_imm0(e: &mut Enc, m: &Mem, sz: u32) {
    match sz {
        8 => {
            rex_rr(e, true, 0, m);
            e.e1(0xC7);
            e.modrm(0, m);
            e.e4(0);
        }
        4 => {
            rex_rr(e, false, 0, m);
            e.e1(0xC7);
            e.modrm(0, m);
            e.e4(0);
        }
        2 => {
            e.e1(0x66);
            rex_rr(e, false, 0, m);
            e.e1(0xC7);
            e.modrm(0, m);
            e.e1(0);
            e.e1(0);
        }
        _ => {
            rex_rr(e, false, 0, m);
            e.e1(0xC6);
            e.modrm(0, m);
            e.e1(0);
        }
    }
}
fn lea(e: &mut Enc, d: u8, m: &Mem) {
    rex_rr(e, true, d, m);
    e.e1(0x8D);
    e.modrm(d, m);
}
fn alu_rr(e: &mut Enc, op: u8, d: u8, s: u8) {
    rex_rr(e, true, s, &Mem::Reg(d));
    e.e1(op);
    e.modrm(s, &Mem::Reg(d));
}
fn alu_r_imm8(e: &mut Enc, code: u8, d: u8, v: i8) {
    e.rex(true, false, false, d >= 8);
    e.e1(0x83);
    e.modrm(code, &Mem::Reg(d));
    e.e1(v as u8);
}
fn alu_r_imm32(e: &mut Enc, code: u8, d: u8, v: i32) {
    e.rex(true, false, false, d >= 8);
    e.e1(0x81);
    e.modrm(code, &Mem::Reg(d));
    e.e4(v as u32);
}
fn test_rr(e: &mut Enc, a: u8, b: u8) {
    alu_rr(e, 0x85, a, b);
}
fn cmp_rr(e: &mut Enc, a: u8, b: u8) {
    alu_rr(e, 0x39, a, b);
}
fn shift_cl(e: &mut Enc, code: u8, d: u8) {
    e.rex(true, false, false, d >= 8);
    e.e1(0xD3);
    e.modrm(code, &Mem::Reg(d));
}
fn shift_imm(e: &mut Enc, code: u8, d: u8, n: u8) {
    if n == 0 {
        return;
    }
    e.rex(true, false, false, d >= 8);
    e.e1(0xC1);
    e.modrm(code, &Mem::Reg(d));
    e.e1(n);
}
const SHL: u8 = 4;
const SHR: u8 = 5;
const SAR: u8 = 7;
fn imul_rr(e: &mut Enc, d: u8, s: u8) {
    e.rex(true, d >= 8, false, s >= 8);
    e.e1(0x0F);
    e.e1(0xAF);
    e.modrm(d, &Mem::Reg(s));
}
fn imul_imm(e: &mut Enc, d: u8, s: u8, v: i32) {
    e.rex(true, d >= 8, false, s >= 8);
    e.e1(0x69);
    e.modrm(d, &Mem::Reg(s));
    e.e4(v as u32);
}
fn imul_rm(e: &mut Enc, m: &Mem) {
    let (_, b) = is_mem_reg(m);
    e.rex(true, false, false, b);
    e.e1(0xF7);
    e.modrm(5, m);
}
fn mul_rm(e: &mut Enc, m: &Mem) {
    let (_, b) = is_mem_reg(m);
    e.rex(true, false, false, b);
    e.e1(0xF7);
    e.modrm(4, m);
}
fn div_rm(e: &mut Enc, m: &Mem) {
    let (_, b) = is_mem_reg(m);
    e.rex(true, false, false, b);
    e.e1(0xF7);
    e.modrm(6, m);
}
fn idiv_rm(e: &mut Enc, m: &Mem) {
    let (_, b) = is_mem_reg(m);
    e.rex(true, false, false, b);
    e.e1(0xF7);
    e.modrm(7, m);
}
fn cdq(e: &mut Enc) {
    e.e1(0x48);
    e.e1(0x99);
}
fn bswap_r(e: &mut Enc, d: u8, w64: bool) {
    e.rex(w64, false, false, d >= 8);
    e.e1(0x0F);
    e.e1(0xC8 | (d & 7));
}
fn setcc(e: &mut Enc, cc: u8, d: u8) {
    // Always emit REX: byte regs 4..7 need it to mean SPL..DIL not AH..BH.
    e.e1(0x40 | ((d >= 8) as u8));
    e.e1(0x0F);
    e.e1(0x90 + cc);
    e.modrm(0, &Mem::Reg(d));
}
fn movzx_rm(e: &mut Enc, d: u8, m: &Mem, bits: u32) {
    let (x, b) = is_mem_reg(m);
    e.rex(true, d >= 8, x, b);
    e.e1(0x0F);
    e.e1(if bits == 8 { 0xB6 } else { 0xB7 });
    e.modrm(d, m);
}
fn movsx_rm(e: &mut Enc, d: u8, m: &Mem, bits: u32) {
    let (x, b) = is_mem_reg(m);
    e.rex(true, d >= 8, x, b);
    e.e1(0x0F);
    e.e1(if bits == 8 { 0xBE } else { 0xBF });
    e.modrm(d, m);
}
fn movsxd(e: &mut Enc, d: u8, s: u8) {
    e.rex(true, d >= 8, false, s >= 8);
    e.e1(0x63);
    e.modrm(d, &Mem::Reg(s));
}
fn mov_r32_m(e: &mut Enc, d: u8, m: &Mem) {
    let (x, b) = is_mem_reg(m);
    e.rex(false, d >= 8, x, b);
    e.e1(0x8B);
    e.modrm(d, m);
}
fn movsxd_m(e: &mut Enc, d: u8, m: &Mem) {
    let (x, b) = is_mem_reg(m);
    e.rex(true, d >= 8, x, b);
    e.e1(0x63);
    e.modrm(d, m);
}
fn push_r(e: &mut Enc, d: u8) {
    e.rex(false, false, false, d >= 8);
    e.e1(0x50 | (d & 7));
}
fn pop_r(e: &mut Enc, d: u8) {
    e.rex(false, false, false, d >= 8);
    e.e1(0x58 | (d & 7));
}
fn add_rsp(e: &mut Enc, v: i32) {
    if v == 0 {
        return;
    }
    if (-128..=127).contains(&v) {
        alu_r_imm8(e, 0, RSP, v as i8);
    } else {
        alu_r_imm32(e, 0, RSP, v);
    }
}
fn sub_rsp(e: &mut Enc, v: i32) {
    if v == 0 {
        return;
    }
    if (-128..=127).contains(&v) {
        alu_r_imm8(e, 5, RSP, v as i8);
    } else {
        alu_r_imm32(e, 5, RSP, v);
    }
}

/// SSE helper: prefix byte (0 = none), two-byte opcode, reg = xmm reg field.
fn sse_op(e: &mut Enc, pre: u8, op: u8, reg: u8, m: &Mem, w: bool) {
    if pre != 0 {
        e.e1(pre);
    }
    let (x, b) = is_mem_reg(m);
    e.rex(w, reg >= 8, x, b);
    e.e1(0x0F);
    e.e1(op);
    e.modrm(reg, m);
}

/// 256-bit VEX-encoded op (0F map, W=0, L=1): `opc dst, src1, src2`.
/// `src1=None` selects the VEX.vvvv=1111 form used by loads/stores.
/// `pp`: 0 = no prefix (ps), 1 = 66 (pd).
fn vex_op(e: &mut Enc, pp: u8, opc: u8, dst: u8, src1: Option<u8>, m: &Mem) {
    let (x, b) = is_mem_reg(m);
    let r: u8 = if dst >= 8 { 0 } else { 1 };
    let xb: u8 = (if x { 0 } else { 1 } << 6) | (if b { 0 } else { 1 } << 5);
    let vvvv: u8 = match src1 {
        Some(s) => (!(s & 0xF)) & 0xF,
        None => 0xF,
    };
    e.e1(0xC4);
    e.e1((r << 7) | xb | 0x01); // m-mmmm = 00001 (0F)
    e.e1((vvvv << 3) | 0x04 | pp); // W=0, L=1
    e.e1(opc);
    e.modrm(dst, m);
}

/// vbroadcastss (opc 0x18) / vbroadcastsd (0x19): ymm_dst, xmm_src.
fn vex_broadcast(e: &mut Enc, opc: u8, dst: u8, src: u8) {
    let r: u8 = if dst >= 8 { 0 } else { 1 };
    let b: u8 = if src >= 8 { 0 } else { 1 };
    e.e1(0xC4);
    e.e1((r << 7) | 0x40 | (b << 5) | 0x02); // R, X=1, B, m-mmmm=00010 (0F38)
    e.e1(0x7D); // W=0, vvvv=1111, L=1, pp=01 (66)
    e.e1(opc);
    e.e1(0xC0 | ((dst & 7) << 3) | (src & 7));
}
fn movsd_load(e: &mut Enc, d: u8, m: &Mem) {
    sse_op(e, 0xF2, 0x10, d, m, false);
}
fn movss_load(e: &mut Enc, d: u8, m: &Mem) {
    sse_op(e, 0xF3, 0x10, d, m, false);
}
fn movsd_store(e: &mut Enc, m: &Mem, s: u8) {
    sse_op(e, 0xF2, 0x11, s, m, false);
}
fn movss_store(e: &mut Enc, m: &Mem, s: u8) {
    sse_op(e, 0xF3, 0x11, s, m, false);
}
fn fload(e: &mut Enc, d: u8, m: &Mem, bits: u32) {
    if bits == 32 {
        movss_load(e, d, m)
    } else {
        movsd_load(e, d, m)
    }
}
fn fstore(e: &mut Enc, m: &Mem, s: u8, bits: u32) {
    if bits == 32 {
        movss_store(e, m, s)
    } else {
        movsd_store(e, m, s)
    }
}
fn movq_xmm_r(e: &mut Enc, d: u8, s: u8) {
    sse_op(e, 0x66, 0x6E, d, &Mem::Reg(s), true);
}
fn movd_xmm_r32(e: &mut Enc, d: u8, s: u8) {
    sse_op(e, 0x66, 0x6E, d, &Mem::Reg(s), false);
}

fn mask_of(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// Clean a GPR to `bits` width: mask, then sign-extend if signed.
fn clean_bits(e: &mut Enc, d: u8, bits: u32, signed: bool, tmp: u8) {
    if bits >= 64 {
        return;
    }
    let m = mask_of(bits);
    if bits <= 31 {
        alu_r_imm32(e, 4, d, m as i32);
    } else {
        mov_r_imm64(e, tmp, m);
        alu_rr(e, 0x21, d, tmp);
    }
    if signed && bits > 0 {
        shift_imm(e, SHL, d, (64 - bits) as u8);
        shift_imm(e, SAR, d, (64 - bits) as u8);
    }
}

/// Clean per full scalar info (with movsxd/movsx shortcuts).
fn clean_si(e: &mut Enc, d: u8, si: &ScalarInfo, tmp: u8) {
    if si.float || si.ptr || si.bits >= 64 {
        return;
    }
    // tmp must differ from d (mask load would clobber the value).
    let tmp = if tmp == d { if d == S1 { S2 } else { S1 } } else { tmp };
    if si.signed {
        match si.bits {
            32 => {
                movsxd(e, d, d);
                return;
            }
            8 => {
                movsx_rm(e, d, &Mem::Reg(d), 8);
                return;
            }
            16 => {
                movsx_rm(e, d, &Mem::Reg(d), 16);
                return;
            }
            _ => {}
        }
    }
    clean_bits(e, d, si.bits, si.signed, tmp);
}


fn mov_int_const(e: &mut Enc, d: u8, v: u64) {
    if (v as i64) >= i32::MIN as i64 && (v as i64) <= i32::MAX as i64 {
        mov_r_imm32s(e, d, v as i64 as i32);
    } else {
        mov_r_imm64(e, d, v);
    }
}

/// memcpy via rep movsb; preserves rcx/rsi/rdi (and all other regs).
fn memcpy_regs(e: &mut Enc, dst: u8, src: u8, len: u32) {
    if len == 0 {
        return;
    }
    push_r(e, RCX);
    push_r(e, RSI);
    push_r(e, RDI);
    mov_rr(e, RSI, src);
    mov_rr(e, RDI, dst);
    mov_r_imm32z(e, RCX, len);
    e.e1(0xF3);
    e.e1(0xA4);
    pop_r(e, RDI);
    pop_r(e, RSI);
    pop_r(e, RCX);
}
fn memset_regs(e: &mut Enc, dst: u8, len: u32) {
    if len == 0 {
        return;
    }
    push_r(e, RCX);
    push_r(e, RSI);
    push_r(e, RDI);
    push_r(e, RAX);
    e.rex(false, false, false, false);
    e.e1(0x31);
    e.modrm(RAX, &Mem::Reg(RAX));
    mov_rr(e, RDI, dst);
    mov_r_imm32z(e, RCX, len);
    e.e1(0xF3);
    e.e1(0xAA);
    pop_r(e, RAX);
    pop_r(e, RDI);
    pop_r(e, RSI);
    pop_r(e, RCX);
}

/// Load `bits` bits at static bit position `pos` from the object in
/// `base` into `dst`, using `tmp` as scratch. `tmp`/`dst`/`base` distinct.
fn bitld_mem(e: &mut Enc, base: u8, pos: u64, bits: u32, signed: bool, dst: u8, tmp: u8) {
    let word = pos / 64;
    let off = (pos % 64) as u8;
    mov_r_m(e, tmp, &Mem::Off(base, (word * 8) as i32));
    mov_rr(e, dst, tmp);
    shift_imm(e, SHR, dst, off);
    if off as u32 + bits > 64 {
        mov_r_m(e, tmp, &Mem::Off(base, ((word + 1) * 8) as i32));
        shift_imm(e, SHL, tmp, (64 - off as u32) as u8);
        alu_rr(e, 0x09, dst, tmp);
    }
    clean_bits(e, dst, bits, signed, tmp);
}

/// Store `bits` bits of `val` at static `pos` in object `base`.
/// `tmp` scratch (not base/val); rcx preserved via push/pop.
fn bitst_mem(e: &mut Enc, base: u8, pos: u64, bits: u32, val: u8, tmp: u8) {
    let word = pos / 64;
    let off = (pos % 64) as u32;
    push_r(e, RCX);
    sub_rsp(e, 8);
    mov_m_r(e, &Mem::Off(RSP, 0), val);
    mov_r_m(e, tmp, &Mem::Off(base, (word * 8) as i32));
    mov_r_imm64(e, RCX, mask_of(bits));
    shift_imm(e, SHL, RCX, off as u8);
    e.rex(true, false, false, false);
    e.e1(0xF7);
    e.modrm(2, &Mem::Reg(RCX)); // not rcx
    alu_rr(e, 0x21, tmp, RCX);
    mov_r_m(e, RCX, &Mem::Off(RSP, 0));
    shift_imm(e, SHL, RCX, off as u8);
    alu_rr(e, 0x09, tmp, RCX);
    mov_m_r(e, &Mem::Off(base, (word * 8) as i32), tmp);
    if off + bits > 64 {
        let bits2 = off + bits - 64;
        mov_r_m(e, tmp, &Mem::Off(base, ((word + 1) * 8) as i32));
        mov_r_imm64(e, RCX, mask_of(bits2));
        e.e1(0x48);
        e.e1(0xF7);
        e.modrm(2, &Mem::Reg(RCX));
        alu_rr(e, 0x21, tmp, RCX);
        mov_r_m(e, RCX, &Mem::Off(RSP, 0));
        shift_imm(e, SHR, RCX, (64 - off) as u8);
        alu_rr(e, 0x09, tmp, RCX);
        mov_m_r(e, &Mem::Off(base, ((word + 1) * 8) as i32), tmp);
    }
    add_rsp(e, 8);
    pop_r(e, RCX);
}

/// Dynamic-position bit load (packed SoA columns). `base`/`pos` registers
/// stay live inputs; rax/rcx/rdx are pushed/popped around the sequence.
/// Result lands in `dst` (any GPR).
fn bitld_dyn(e: &mut Enc, base: u8, pos: u8, bits: u32, signed: bool, dst: u8) {
    push_r(e, RAX);
    push_r(e, RCX);
    push_r(e, RDX);
    mov_rr(e, RAX, pos);
    shift_imm(e, SHR, RAX, 6);
    mov_rr(e, RCX, pos);
    alu_r_imm8(e, 4, RCX, 63);
    mov_r_m(e, RDX, &Mem::Idx { base, index: RAX, scale: 8, disp: 0 });
    shift_cl(e, SHR, RDX);
    let done = e.fresh_label();
    alu_r_imm8(e, 7, RCX, (64 - bits.min(64)) as i32 as i8);
    e.jcc(CC_BE, &done);
    alu_r_imm8(e, 0, RAX, 1);
    mov_r_m(e, RAX, &Mem::Idx { base, index: RAX, scale: 8, disp: 0 });
    e.rex(true, false, false, false);
    e.e1(0xF7);
    e.modrm(2, &Mem::Reg(RCX));
    alu_r_imm8(e, 4, RCX, 63);
    alu_r_imm8(e, 0, RCX, 1); // (~off)&63 + 1 == 64-off (off >= 1 here)
    shift_cl(e, SHL, RAX);
    alu_rr(e, 0x09, RDX, RAX);
    e.mark(&done);
    // Result is in RDX; stack (top→) saved RDX, RCX, RAX. The result must
    // be parked in memory BELOW the saved block: moving it into `dst`
    // before the pops is wrong whenever dst is RAX/RCX/RDX, because the
    // pops then overwrite dst with the saved values. Park, restore by
    // load, reload into dst, drop the whole block.
    let tmp = if dst == R10 { R11 } else { R10 };
    sub_rsp(e, 8);
    mov_m_r(e, &Mem::Off(RSP, 0), RDX);
    mov_r_m(e, RDX, &Mem::Off(RSP, 8));
    mov_r_m(e, RCX, &Mem::Off(RSP, 16));
    mov_r_m(e, RAX, &Mem::Off(RSP, 24));
    mov_r_m(e, dst, &Mem::Off(RSP, 0));
    add_rsp(e, 32);
    clean_bits(e, dst, bits, signed, tmp);
}

/// Dynamic-position bit store (packed SoA columns). `val` is saved to the
/// stack first so it may alias rax/rcx/rdx.
fn bitst_dyn(e: &mut Enc, base: u8, pos: u8, val: u8, bits: u32) {
    sub_rsp(e, 8);
    mov_m_r(e, &Mem::Off(RSP, 0), val);
    push_r(e, RAX);
    push_r(e, RCX);
    push_r(e, RDX);
    mov_rr(e, RAX, pos);
    shift_imm(e, SHR, RAX, 6);
    mov_rr(e, RCX, pos);
    alu_r_imm8(e, 4, RCX, 63);
    push_r(e, RCX); // save offset copy
    mov_r_imm64(e, RDX, mask_of(bits));
    shift_cl(e, SHL, RDX);
    e.rex(true, false, false, false);
    e.e1(0xF7);
    e.modrm(2, &Mem::Reg(RDX));
    let m1 = Mem::Idx { base, index: RAX, scale: 8, disp: 0 };
    let done1 = e.fresh_label();
    let done2 = e.fresh_label();
    and_mem_reg(e, &m1, RDX);
    // val saved at entry: sub8 puts it at rsp+0, then 4 pushes => +32.
    mov_r_m(e, RDX, &Mem::Off(RSP, 32));
    shift_cl(e, SHL, RDX);
    or_mem_reg(e, &m1, RDX);
    alu_r_imm8(e, 7, RCX, (64 - bits.min(64)) as i32 as i8);
    e.jcc(CC_BE, &done1);
    pop_r(e, RCX);
    // second word: bits2 = off + bits - 64
    mov_rr(e, RDX, RCX);
    alu_r_imm32(e, 0, RDX, bits as i32 - 64);
    mov_rr(e, RCX, RDX);
    mov_r_imm32z(e, RDX, 1);
    shift_cl(e, SHL, RDX);
    alu_r_imm8(e, 5, RDX, 1);
    e.rex(true, false, false, false);
    e.e1(0xF7);
    e.modrm(2, &Mem::Reg(RDX));
    alu_r_imm8(e, 0, RAX, 1);
    let m2 = Mem::Idx { base, index: RAX, scale: 8, disp: 0 };
    and_mem_reg(e, &m2, RDX);
    // after popping the offset save: stack is sub8 + 3 pushes => val at +24.
    mov_r_m(e, RDX, &Mem::Off(RSP, 24));
    e.rex(true, false, false, false);
    e.e1(0xF7);
    e.modrm(2, &Mem::Reg(RCX));
    alu_r_imm8(e, 4, RCX, 63);
    // RCX = 63-bits2; the value shift must be bits-bits2.
    alu_r_imm8(e, 5, RCX, (63i32 - bits as i32) as i8);
    shift_cl(e, SHR, RDX);
    or_mem_reg(e, &m2, RDX);
    e.jmp(&done2);
    e.mark(&done1);
    pop_r(e, RCX);
    e.mark(&done2);
    pop_r(e, RDX);
    pop_r(e, RCX);
    pop_r(e, RAX);
    add_rsp(e, 8);
}

fn and_mem_reg(e: &mut Enc, m: &Mem, s: u8) {
    let (x, b) = is_mem_reg(m);
    e.rex(true, s >= 8, x, b);
    e.e1(0x21);
    e.modrm(s, m);
}
fn or_mem_reg(e: &mut Enc, m: &Mem, s: u8) {
    let (x, b) = is_mem_reg(m);
    e.rex(true, s >= 8, x, b);
    e.e1(0x09);
    e.modrm(s, m);
}

// ---------------------------------------------------------------------------
// Per-function generation
// ---------------------------------------------------------------------------

const S1: u8 = R10;
const S2: u8 = R11;
const GPR_ARGS: [u8; 6] = [RDI, RSI, RDX, RCX, R8, R9];

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ArgLoc {
    Gpr(u8),
    Xmm(u8),
    Stack(u32), // index among stack-passed args, in order
}

fn ret_is_agg(ctx: &Ctx, ty: TypeId) -> bool {
    matches!(
        ctx.types[ty.0 as usize],
        TypeInfo::Struct(_) | TypeInfo::Sum { .. } | TypeInfo::Slice { .. } | TypeInfo::Soa { .. } | TypeInfo::Aos { .. }
    )
}

/// Classify one parameter for the SysV sequence (not counting sret,
/// which the caller inserts as a leading int-class argument).
fn param_class(ctx: &Ctx, p: &ParamInfo) -> bool {
    // true = XMM class
    p.mode != Mode::Mut
        && scalar_of(ctx, p.ty).map_or(false, |s| s.float && !s.ptr)
}

/// Build the full argument-location sequence: optional sret first, then
/// parameters in order. Stack entries are numbered in passage order
/// (index among stack-passed arguments only; the caller/callee both
/// derive the same numbering, with the Win64 32-byte shadow space added
/// by the call-site/prologue offset logic, not here).
fn build_arg_locs(ctx: &Ctx, params: &[ParamInfo], sret: bool, abi: Abi) -> Vec<ArgLoc> {
    let mut out = Vec::new();
    let (mut gi, mut xi, mut si) = (0usize, 0usize, 0u32);
    match abi {
        Abi::SysV => {
            let push_int = |out: &mut Vec<ArgLoc>, gi: &mut usize, si: &mut u32| {
                if *gi < GPR_ARGS.len() {
                    out.push(ArgLoc::Gpr(GPR_ARGS[*gi]));
                } else {
                    out.push(ArgLoc::Stack(*si));
                    *si += 1;
                }
                *gi += 1;
            };
            if sret {
                push_int(&mut out, &mut gi, &mut si);
            }
            for p in params {
                if param_class(ctx, p) {
                    if xi < 8 {
                        out.push(ArgLoc::Xmm(xi as u8));
                    } else {
                        out.push(ArgLoc::Stack(si));
                        si += 1;
                    }
                    xi += 1;
                } else {
                    push_int(&mut out, &mut gi, &mut si);
                }
            }
        }
        Abi::Win64 => {
            // Single positional counter: position i (sret counts as
            // position 0) uses rcx/rdx/r8/r9 (int) or xmm0-3 (float) for
            // i < 4, else the stack.
            let win_int: [u8; 4] = [RCX, RDX, R8, R9];
            let mut pos = 0usize;
            let push = |out: &mut Vec<ArgLoc>, is_xmm: bool, pos: &mut usize, si: &mut u32| {
                if *pos < 4 {
                    out.push(if is_xmm { ArgLoc::Xmm(*pos as u8) } else { ArgLoc::Gpr(win_int[*pos]) });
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
        Abi::AAPCS64 | Abi::WinArm64 => unreachable!("x86-64 arg locs for an AArch64 ABI"),
    }
    out
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ColKind {
    Packed(u32),
    Slot(u32),
    F32,
    F64,
}

pub(crate) fn col_kind(_ctx: &Ctx, si: &ScalarInfo, tight: bool) -> ColKind {
    if si.float {
        return if si.bits == 32 { ColKind::F32 } else { ColKind::F64 };
    }
    if si.bits.is_power_of_two() || tight {
        ColKind::Packed(si.bits)
    } else {
        ColKind::Slot(si.bits)
    }
}

pub(crate) fn soa_columns(ctx: &Ctx, elem: TypeId, tight: bool) -> Vec<ColKind> {
    match &ctx.types[elem.0 as usize] {
        TypeInfo::Scalar(si) => vec![col_kind(ctx, si, tight)],
        TypeInfo::Struct(st) => st
            .fields
            .iter()
            .filter(|f| !f.pad)
            .map(|f| col_kind(ctx, &scalar_of(ctx, f.ty).unwrap(), tight))
            .collect(),
        _ => Vec::new(),
    }
}

/// Cmp fusion analysis (M8 Fix 3): an integer `Cmp` whose every use
/// is a `Br` terminator (or a single `Sel`) can be re-emitted as a
/// fused cmp+jcc at the consumer and skipped at the definition.
/// Returns (defs, skip-set, sel-result -> cmp) maps.
pub(crate) fn cmp_fusion_maps(ctx: &Ctx, ir: &IrFn) -> (crate::fxhash::FxHashSet<ValId>, crate::fxhash::FxHashSet<ValId>, crate::fxhash::FxHashMap<ValId, (CmpOp, bool)>) {
    use crate::fxhash::{FxHashMap as Map, FxHashSet as Set};
    let mut uses: Map<ValId, u32> = Map::default();
    for b in &ir.blocks {
        for ins in &b.ops {
            for o in ins.op.operands() {
                *uses.entry(o).or_insert(0) += 1;
            }
        }
        match &b.term {
            Some(Term::Br { cond, .. }) => {
                *uses.entry(*cond).or_insert(0) += 1;
            }
            Some(Term::JumpTable { scrut, .. }) => {
                *uses.entry(*scrut).or_insert(0) += 1;
            }
            Some(Term::Ret(v)) => {
                *uses.entry(*v).or_insert(0) += 1;
            }
            _ => {}
        }
    }
    let int_cmp_signed = |a: ValId| -> Option<bool> {
        let aty = ir.vals[a.0 as usize];
        let si = scalar_of(ctx, aty)?;
        if si.float { None } else { Some(si.signed) }
    };
    let mut flags_only: Set<ValId> = Set::default();
    let mut preserve: Set<ValId> = Set::default();
    let mut sel_fuse: Map<ValId, (CmpOp, bool)> = Map::default();
    for b in &ir.blocks {
        // Br at block end with Cmp as last op: flags are live at the
        // jump, so the Cmp is emitted once and jumped on directly.
        if let Some(Term::Br { cond, .. }) = &b.term {
            if let Some(last) = b.ops.last() {
                if last.res == Some(*cond) {
                    if let Op::Cmp { a, .. } = &last.op {
                        if int_cmp_signed(*a).is_some() {
                            preserve.insert(*cond);
                            if uses.get(cond).copied().unwrap_or(0) == 1 {
                                flags_only.insert(*cond);
                            }
                        }
                    }
                }
            }
        }
        // Sel immediately after its Cmp: same def-site flags.
        for w in b.ops.windows(2) {
            if let Op::Sel { c, .. } = &w[1].op {
                if w[0].res == Some(*c) {
                    if let Op::Cmp { op, a, .. } = &w[0].op {
                        if let Some(signed) = int_cmp_signed(*a) {
                            if let Some(r) = w[1].res {
                                sel_fuse.insert(r, (*op, signed));
                                preserve.insert(*c);
                            }
                        }
                    }
                }
            }
        }
    }
    (flags_only, preserve, sel_fuse)
}

fn is_block_ty(ctx: &Ctx, ty: TypeId) -> bool {
    matches!(ctx.types[ty.0 as usize], TypeInfo::Struct(_) | TypeInfo::Sum { .. })
}
fn is_ptrval_ty(ctx: &Ctx, ty: TypeId) -> bool {
    matches!(
        ctx.types[ty.0 as usize],
        TypeInfo::Fixed { .. } | TypeInfo::Slice { .. } | TypeInfo::Soa { .. } | TypeInfo::Aos { .. }
    )
}

/// Home size: block aggregates hold their bytes inline; pointer-valued
/// types (Fixed/Slice/SoA/AoS headers) and scalars hold one word.
fn home_size(ctx: &Ctx, ty: TypeId) -> u64 {
    if is_block_ty(ctx, ty) {
        type_size(ctx, ty).max(8)
    } else {
        8
    }
}

/// Loads whose every use is a `FieldLd` in the same block, with no
/// call, syscall, or store of any kind between the load and the
/// last field read. Codegen may skip the aggregate copy entirely
/// and read the fields straight from the slot's storage.
pub fn transparent_loads(ir: &IrFn) -> crate::fxhash::FxHashMap<ValId, u32> {
    use crate::fxhash::FxHashMap as Map;
    let mut out: Map<ValId, u32> = Map::default();
    for (bi, b) in ir.blocks.iter().enumerate() {
        for (ii, ins) in b.ops.iter().enumerate() {
            let (slot, r) = match (&ins.op, ins.res) {
                (Op::Load(s), Some(r)) => (*s, r),
                _ => continue,
            };
            // Collect uses of r.
            let mut uses: Vec<(usize, usize)> = Vec::new();
            let mut bad = false;
            for (bj, bb) in ir.blocks.iter().enumerate() {
                if bad { break; }
                for (ij, x) in bb.ops.iter().enumerate() {
                    match &x.op {
                        Op::FieldLd { obj, .. } if *obj == r => uses.push((bj, ij)),
                        _ => {
                            let mut found = false;
                            x.op.for_each_operand(&mut |v| { if v == r { found = true; } });
                            if found { bad = true; break; }
                        }
                    }
                }
            }
            if bad || uses.is_empty() {
                continue;
            }
            if let Some(t) = &b.term {
                match t {
                    Term::Br { cond, .. } if *cond == r => continue,
                    Term::Ret(v) if *v == r => continue,
                    _ => {}
                }
            }
            if !uses.iter().all(|&(bj, ij)| bj == bi && ij > ii) {
                continue;
            }
            let last = uses.iter().map(|&(_, ij)| ij).max().unwrap();
            let window_ok = b.ops[ii + 1..=last].iter().all(|x| {
                !matches!(x.op, Op::Call { .. } | Op::Syscall { .. } | Op::Store(..) | Op::IndexSt { .. } | Op::FieldSt { .. } | Op::BitSt { .. })
            });
            if window_ok {
                out.insert(r, slot);
            }
        }
    }
    out
}

/// Slice-typed `FieldLd` results that codegen may represent as a
/// plain pointer to the field's inline 16-byte header (no alloc,
/// no copy), the way `Fixed` fields already work. Requires: every
/// use is an `IndexLd`/`IndexSt`/`Len` base in the defining block
/// after the load, no `FieldSt` of the same field on the same
/// object anywhere in the fn, and (for transparent-load objects)
/// no store to the object's slot in between.
pub fn slice_ptrvals(ctx: &Ctx, ir: &IrFn) -> crate::fxhash::FxHashSet<ValId> {
    let transparent = transparent_loads(ir);
    let mut out = crate::fxhash::FxHashSet::default();
    for (bi, b) in ir.blocks.iter().enumerate() {
        for (ii, ins) in b.ops.iter().enumerate() {
            let (obj, field, r) = match (&ins.op, ins.res) {
                (Op::FieldLd { obj, field }, Some(r)) => (*obj, *field, r),
                _ => continue,
            };
            let rty = ir.vals.get(r.0 as usize).copied().unwrap_or(crate::NO_TYPE);
            if !matches!(ctx.types.get(rty.0 as usize), Some(TypeInfo::Slice { .. })) {
                continue;
            }
            // No FieldSt of this field on this object anywhere.
            let mut bad = ir.blocks.iter().flat_map(|bb| &bb.ops).any(|x| {
                matches!(&x.op, Op::FieldSt { obj: o2, field: f2, .. } if *o2 == obj && *f2 == field)
            });
            if bad {
                continue;
            }
            // Every use must be an allowed base use in this block.
            let mut uses: Vec<usize> = Vec::new();
            for (bj, bb) in ir.blocks.iter().enumerate() {
                if bad { break; }
                for (ij, x) in bb.ops.iter().enumerate() {
                    let allowed = match &x.op {
                        Op::IndexLd { base, .. } => *base == r,
                        Op::IndexSt { base, .. } => *base == r,
                        Op::Len { base } => *base == r,
                        _ => false,
                    };
                    if allowed {
                        if bj != bi || ij <= ii { bad = true; break; }
                        uses.push(ij);
                    } else {
                        let mut found = false;
                        x.op.for_each_operand(&mut |v| { if v == r { found = true; } });
                        if found { bad = true; break; }
                    }
                }
            }
            if bad || uses.is_empty() {
                continue;
            }
            if let Some(t) = &b.term {
                match t {
                    Term::Br { cond, .. } if *cond == r => continue,
                    Term::Ret(v) if *v == r => continue,
                    _ => {}
                }
            }
            // Transparent object: slot must not be stored to in window.
            if let Some(slot) = transparent.get(&obj) {
                let last = *uses.iter().max().unwrap();
                let stored = b.ops[ii + 1..=last].iter().any(|x| matches!(&x.op, Op::Store(s2, _) if s2 == slot));
                if stored {
                    continue;
                }
            }
            out.insert(r);
        }
    }
    out
}

struct FnGen<'a> {
    ctx: &'a Ctx,
    enc: &'a mut Enc,
    module: &'a Module,
    fidx: usize,
    entry: &'a FnInfo,
    ir: &'a IrFn,
    set: RegSet,
    locs: Vec<Loc>,
    homes: Vec<i32>,
    nslots: usize,
    nparams: usize,
    sret: bool,
    total_below: i32, // T: bytes from rbp to rsp at body (incl. outgoing area)
    sub_amt: i32,     // F: the `sub rsp` amount after pushes
    save_i_disp: i32, // rbp-relative base of 6 int arg-save slots
    save_x_disp: i32, // rbp-relative base of 8 xmm arg-save slots
    xsave_disp: i32,  // Win64 only: base of xmm6-15 save area (160 bytes)
    sret_disp: i32,
    callee_saved: Vec<u8>,
    uses_alloc: bool,
    allow_simd: bool,
    avx2: bool,
    /// Resolved SIMD-loop pins for the entry currently emitting
    /// (see gen_simd_entry); empty outside vector entries.
    simd_pins: Vec<(BaseSrc, usize, u8)>,
    simd_ivar_reg: Option<u8>,
    simd_bound_reg: Option<u8>,
    simd_inv_pins: Vec<(InvKey, u8)>,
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


/// Immediate dominators (Cooper et al.) over block indices;
/// entry block 0 maps to itself, unreachable blocks to None.
fn block_idoms(ir: &IrFn) -> Vec<Option<usize>> {
    let n = ir.blocks.len();
    let mut idom: Vec<Option<usize>> = vec![None; n];
    if n == 0 {
        return idom;
    }
    let succ_of = |b: usize| -> Vec<usize> {
        match &ir.blocks[b].term {
            Some(Term::Jmp(t)) => vec![*t],
            Some(Term::Br { t, f, .. }) => vec![*t, *f],
            Some(Term::JumpTable { targets, default, .. }) => {
                let mut v = targets.clone();
                v.push(*default);
                v
            }
            _ => Vec::new(),
        }
    };
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in 0..n {
        for s in succ_of(b) {
            if s < n {
                preds[s].push(b);
            }
        }
    }
    // Reverse postorder from the entry block.
    let mut rpo: Vec<usize> = Vec::new();
    let mut visited = vec![false; n];
    let mut stack: Vec<(usize, bool)> = vec![(0, false)];
    while let Some((b, done)) = stack.pop() {
        if done {
            rpo.push(b);
            continue;
        }
        if visited[b] {
            continue;
        }
        visited[b] = true;
        stack.push((b, true));
        for s in succ_of(b) {
            if s < n && !visited[s] {
                stack.push((s, false));
            }
        }
    }
    rpo.reverse();
    let mut rpo_idx = vec![usize::MAX; n];
    for (i, &b) in rpo.iter().enumerate() {
        rpo_idx[b] = i;
    }
    fn intersect(
        mut a: usize,
        mut b: usize,
        idom: &[Option<usize>],
        rpo_idx: &[usize],
    ) -> usize {
        while a != b {
            while rpo_idx[a] > rpo_idx[b] {
                a = idom[a].expect("idom");
            }
            while rpo_idx[b] > rpo_idx[a] {
                b = idom[b].expect("idom");
            }
        }
        a
    }
    idom[0] = Some(0);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom: Option<usize> = None;
            for &p in &preds[b] {
                if idom[p].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(x) => intersect(x, p, &idom, &rpo_idx),
                });
            }
            if new_idom.is_some() && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

impl<'a> FnGen<'a> {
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

    /// Mut scalar slots hold a pointer; loads/stores dereference it.
    fn slot_deref(&self, v: usize, ty: TypeId) -> bool {
        // Mut scalar slots hold a pointer to the scalar. Mut
        // Slice/SoA/AoS slots hold &caller-home (which holds the header
        // pointer), so loads dereference once to get the header ptr.
        // Mut Fixed params hold the block pointer directly: no deref.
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
            _ => 14,
        }
    }

    /// Load the 8-byte word of var `v` into GPR `dst`: scalar value
    /// (deref for Mut slots), pointer value for pointer-valued vars and
    /// block vars, 0 for unit.
    fn load_gpr(&mut self, v: usize, dst: u8) {
        let ty = self.var_ty(v);
        if ty == unit_ty() {
            mov_r_imm32z(self.enc, dst, 0);
            return;
        }
        if self.slot_deref(v, ty) {
            match self.loc(v) {
                Loc::Gpr(r) => {
                    mov_r_m(self.enc, dst, &Mem::Off(r, 0));
                }
                _ => {
                    mov_r_m(self.enc, S2, &Mem::Off(RBP, self.home(v)));
                    mov_r_m(self.enc, dst, &Mem::Off(S2, 0));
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
            _ => {
                mov_r_m(self.enc, dst, &Mem::Off(RBP, self.home(v)));
            }
        }
    }

    /// Raw word load (no Mut deref): used for `Addr` of Mut slots and
    /// for passing block pointers of Mut aggregate slots.
    fn load_word(&mut self, v: usize, dst: u8) {
        match self.loc(v) {
            Loc::Gpr(r) => {
                if r != dst {
                    mov_rr(self.enc, dst, r);
                }
            }
            _ => {
                mov_r_m(self.enc, dst, &Mem::Off(RBP, self.home(v)));
            }
        }
    }

    /// Store GPR `src` as the word of var `v` (deref for Mut scalar slots).
    fn store_gpr(&mut self, v: usize, src: u8) {
        let ty = self.var_ty(v);
        if self.slot_deref(v, ty) {
            let p = if src == S1 { S2 } else { S1 };
            match self.loc(v) {
                Loc::Gpr(r) => {
                    mov_m_r(self.enc, &Mem::Off(r, 0), src);
                }
                _ => {
                    mov_r_m(self.enc, p, &Mem::Off(RBP, self.home(v)));
                    mov_m_r(self.enc, &Mem::Off(p, 0), src);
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
            _ => {
                mov_m_r(self.enc, &Mem::Off(RBP, self.home(v)), src);
            }
        }
    }

    /// Raw word store (param initialisation; no deref).
    fn store_word(&mut self, v: usize, src: u8) {
        match self.loc(v) {
            Loc::Gpr(r) => {
                if r != src {
                    mov_rr(self.enc, r, src);
                }
            }
            _ => {
                mov_m_r(self.enc, &Mem::Off(RBP, self.home(v)), src);
            }
        }
    }

    fn load_xmm(&mut self, v: usize, dst: u8) {
        let ty = self.var_ty(v);
        let bits = scalar_of(self.ctx, ty).map_or(64, |s| s.bits);
        if self.slot_deref(v, ty) {
            match self.loc(v) {
                Loc::Gpr(r) => {
                    fload(self.enc, dst, &Mem::Off(r, 0), bits);
                }
                _ => {
                    mov_r_m(self.enc, S1, &Mem::Off(RBP, self.home(v)));
                    fload(self.enc, dst, &Mem::Off(S1, 0), bits);
                }
            }
            return;
        }
        match self.loc(v) {
            Loc::Xmm(r) => {
                if r != dst {
                    let pre = if bits == 32 { 0xF3 } else { 0xF2 };
                    sse_op(self.enc, pre, 0x10, dst, &Mem::Reg(r), false);
                }
            }
            _ => {
                fload(self.enc, dst, &Mem::Off(RBP, self.home(v)), bits);
            }
        }
    }
    fn store_xmm(&mut self, v: usize, src: u8) {
        let ty = self.var_ty(v);
        let bits = scalar_of(self.ctx, ty).map_or(64, |s| s.bits);
        if self.slot_deref(v, ty) {
            match self.loc(v) {
                Loc::Gpr(r) => {
                    fstore(self.enc, &Mem::Off(r, 0), src, bits);
                }
                _ => {
                    mov_r_m(self.enc, S1, &Mem::Off(RBP, self.home(v)));
                    fstore(self.enc, &Mem::Off(S1, 0), src, bits);
                }
            }
            return;
        }
        match self.loc(v) {
            Loc::Xmm(r) => {
                if r != src {
                    if bits == 32 {
                        sse_op(self.enc, 0xF3, 0x11, src, &Mem::Reg(r), false);
                    } else {
                        sse_op(self.enc, 0xF2, 0x11, src, &Mem::Reg(r), false);
                    }
                }
            }
            _ => {
                fstore(self.enc, &Mem::Off(RBP, self.home(v)), src, bits);
            }
        }
    }
    /// Raw XMM store (param initialisation).
    fn store_xmm_raw(&mut self, v: usize, src: u8) {
        let ty = self.var_ty(v);
        let bits = scalar_of(self.ctx, ty).map_or(64, |s| s.bits);
        match self.loc(v) {
            Loc::Xmm(r) => {
                if r != src {
                    let pre = if bits == 32 { 0xF3 } else { 0xF2 };
                    sse_op(self.enc, pre, 0x11, src, &Mem::Reg(r), false);
                }
            }
            _ => {
                fstore(self.enc, &Mem::Off(RBP, self.home(v)), src, bits);
            }
        }
    }

    /// Pointer to the bytes of block/pointer-valued var `v` into `dst`.
    fn var_ptr(&mut self, v: usize, dst: u8) {
        let ty = self.var_ty(v);
        let inline_fixed = v < self.nslots
            && matches!(self.ctx.types[ty.0 as usize], TypeInfo::Fixed { .. })
            && !self.slot_is_mut(v);
        if inline_fixed {
            lea(self.enc, dst, &Mem::Off(RBP, self.home(v)));
        } else if is_block_ty(self.ctx, ty) && !self.slot_is_mut(v) {
            match self.loc(v) {
                Loc::Gpr(r) => {
                    if r != dst {
                        mov_rr(self.enc, dst, r);
                    }
                }
                _ => lea(self.enc, dst, &Mem::Off(RBP, self.home(v))),
            }
        } else {
            // Mut aggregate slot, pointer-valued var: word holds pointer.
            self.load_word(v, dst);
        }
    }

    fn agg_size(&self, v: usize) -> u32 {
        type_size(self.ctx, self.var_ty(v)) as u32
    }
}

#[derive(Clone, Copy)]
enum Src {
    Gpr(u8),
    Xmm(u8),
}

impl<'a> FnGen<'a> {
    fn trap_jcc(&mut self, cc: u8, kind: &str) {
        let s = self.tsym(kind);
        self.enc.jcc(cc, &s);
    }

    /// `[rbp+disp]` displacement when `var_ptr` would materialise
    /// the home with a `lea` (direct stores then skip the lea).
    fn var_home_disp(&self, v: usize) -> Option<i32> {
        let ty = self.var_ty(v);
        let inline_fixed = v < self.nslots
            && matches!(self.ctx.types[ty.0 as usize], TypeInfo::Fixed { .. })
            && !self.slot_is_mut(v);
        if inline_fixed {
            return Some(self.home(v));
        }
        if is_block_ty(self.ctx, ty) && !self.slot_is_mut(v) && !matches!(self.loc(v), Loc::Gpr(_)) {
            return Some(self.home(v));
        }
        None
    }

    /// Zero a memory home of `size` bytes at var `v`.
    fn zero_home(&mut self, v: usize) {
        let size = self.agg_size(v);
        if size == 0 {
            return;
        }
        if size <= 8 {
            if let Some(d) = self.var_home_disp(v) {
                let m0 = Mem::Off(RBP, d);
                if size >= 8 {
                    mov_m_imm0(self.enc, &m0, 8);
                } else if size >= 4 {
                    mov_m_imm0(self.enc, &m0, 4);
                    if size > 4 {
                        mov_m_imm0(self.enc, &Mem::Off(RBP, d + (size - 4) as i32), size - 4);
                    }
                } else if size == 3 {
                    mov_m_imm0(self.enc, &m0, 2);
                    mov_m_imm0(self.enc, &Mem::Off(RBP, d + 2), 1);
                } else if size == 2 {
                    mov_m_imm0(self.enc, &m0, 2);
                } else {
                    mov_m_imm0(self.enc, &m0, 1);
                }
                return;
            }
        }
        self.var_ptr(v, S1);
        if size <= 64 {
            // Direct zero stores: rep stosb costs ~20+ cycles even for
            // the small struct temps that dominate scalar loops.
            mov_r_imm32z(self.enc, S2, 0);
            if size >= 8 {
                mov_m_r_sz(self.enc, &Mem::Off(S1, 0), S2, 8);
                if size > 8 {
                    mov_m_r_sz(self.enc, &Mem::Off(S1, (size - 8) as i32), S2, 8);
                }
            } else if size >= 4 {
                mov_m_r_sz(self.enc, &Mem::Off(S1, 0), S2, 4);
                if size > 4 {
                    mov_m_r_sz(self.enc, &Mem::Off(S1, (size - 4) as i32), S2, 4);
                }
            } else if size == 3 {
                mov_m_r_sz(self.enc, &Mem::Off(S1, 0), S2, 2);
                mov_m_r_sz(self.enc, &Mem::Off(S1, 2), S2, 1);
            } else if size == 2 {
                mov_m_r_sz(self.enc, &Mem::Off(S1, 0), S2, 2);
            } else {
                mov_m_r_sz(self.enc, &Mem::Off(S1, 0), S2, 1);
            }
            return;
        }
        memset_regs(self.enc, S1, size);
    }

    /// Load scalar field `f` of the struct at `base` (register) out.
    /// `tmp` is a scratch GPR distinct from base and the destination.
    fn load_field(&mut self, base: u8, f: &FieldInfo, out: Src, tmp: u8) {
        let off = (f.bit_off / 8) as i32;
        let si = scalar_of(self.ctx, f.ty).unwrap();
        let m = Mem::Off(base, off);
        if si.float {
            if let Src::Xmm(d) = out {
                fload(self.enc, d, &m, si.bits);
            }
            return;
        }
        let d = if let Src::Gpr(g) = out { g } else { S2 };
        if si.ptr {
            mov_r_m(self.enc, d, &m);
            return;
        }
        if si.wire.is_none() && (si.bits < 8 || f.bit_off % 8 != 0) {
            // bitld_mem needs base/dst/tmp mutually distinct (the second
            // word load would otherwise read through the result register).
            let (dd, tt) = if d != base && d != tmp {
                (d, tmp)
            } else {
                let dd = [S2, RAX, RBX, RDX].into_iter().find(|r| *r != base && *r != d).unwrap();
                let tt = [S2, RAX, RBX, RDX].into_iter().find(|r| *r != base && *r != dd).unwrap();
                (dd, tt)
            };
            bitld_mem(self.enc, base, f.bit_off, si.bits, si.signed, dd, tt);
            if dd != d {
                mov_rr(self.enc, d, dd);
            }
            return;
        }
        let sz = ((si.bits + 7) / 8) as u32;
        match si.wire {
            Some(w) => {
                match sz {
                    2 => movzx_rm(self.enc, d, &m, 16),
                    4 => mov_r_m(self.enc, d, &m),
                    _ => mov_r_m(self.enc, d, &m),
                }
                if w == Endian::Be {
                    match si.bits {
                        16 => {
                            bswap_r(self.enc, d, false);
                            shift_imm(self.enc, SHR, d, 16);
                        }
                        32 => bswap_r(self.enc, d, false),
                        _ => bswap_r(self.enc, d, true),
                    }
                }
            }
            None => match sz {
                1 => movzx_rm(self.enc, d, &m, 8),
                2 => movzx_rm(self.enc, d, &m, 16),
                4 => {
                    // 32-bit load (zero-extends)
                    let (x, b) = is_mem_reg(&m);
                    self.enc.rex(false, d >= 8, x, b);
                    self.enc.e1(0x8B);
                    self.enc.modrm(d, &m);
                }
                8 => mov_r_m(self.enc, d, &m),
                _ => {
                    movzx_rm(self.enc, d, &m, 8);
                    for i in 1..sz {
                        movzx_rm(self.enc, tmp, &Mem::Off(base, off + i as i32), 8);
                        shift_imm(self.enc, SHL, d, 8);
                        alu_rr(self.enc, 0x09, d, tmp);
                    }
                }
            },
        }
        clean_si(self.enc, d, &si, tmp);
    }

    /// Store scalar field `f` of the struct at `base` from `src`.
    fn store_field(&mut self, base: u8, f: &FieldInfo, src: Src) {
        let off = (f.bit_off / 8) as i32;
        let si = scalar_of(self.ctx, f.ty).unwrap();
        let m = Mem::Off(base, off);
        if si.float {
            if let Src::Xmm(x) = src {
                fstore(self.enc, &m, x, si.bits);
            }
            return;
        }
        let val = if let Src::Gpr(g) = src { g } else { S2 };
        if si.wire.is_none() && !si.ptr && (si.bits < 8 || f.bit_off % 8 != 0) {
            let tmp = [RAX, RBX, RDX].into_iter().find(|&r| r != base && r != val).unwrap();
            push_r(self.enc, tmp);
            bitst_mem(self.enc, base, f.bit_off, si.bits, val, tmp);
            pop_r(self.enc, tmp);
            return;
        }
        let sz = ((si.bits + 7) / 8) as u32;
        let plain_int = si.wire.is_none() && !si.ptr && matches!(sz, 1 | 2 | 4 | 8);
        if plain_int {
            let (x, b) = is_mem_reg(&m);
            match sz {
                1 => {
                    self.enc.e1(0x40 | (((val >= 8) as u8) << 2) | ((x as u8) << 1) | (b as u8));
                    self.enc.e1(0x88);
                    self.enc.modrm(val, &m);
                }
                2 => {
                    self.enc.e1(0x66);
                    self.enc.rex(false, val >= 8, x, b);
                    self.enc.e1(0x89);
                    self.enc.modrm(val, &m);
                }
                4 => {
                    self.enc.rex(false, val >= 8, x, b);
                    self.enc.e1(0x89);
                    self.enc.modrm(val, &m);
                }
                _ => mov_m_r(self.enc, &m, val),
            }
            return;
        }
        // byte-wise (wire types and odd sizes): rcx copy preserves all.
        push_r(self.enc, RCX);
        for j in 0..sz {
            let shift = match si.wire {
                Some(Endian::Be) => (sz - 1 - j) * 8,
                _ => j * 8,
            };
            mov_rr(self.enc, RCX, val);
            if shift > 0 {
                shift_imm(self.enc, SHR, RCX, shift as u8);
            }
            self.enc.rex(false, false, false, base >= 8);
            self.enc.e1(0x88);
            self.enc.modrm(RCX, &Mem::Off(base, off + j as i32));
        }
        pop_r(self.enc, RCX);
    }

    /// Load one SoA column value. Column pointer must be in `colptr`,
    /// index var in `idx`; scalar result to `out`.
    fn col_load(&mut self, colptr: u8, col: ColKind, si: &ScalarInfo, idx: ValId, out: Src) {
        // Index register: S1 is dead at every call site (callers
        // pass colptr=S2 and use S1 only for the header load that
        // precedes this call), so the direct arms skip the old
        // push/pop-RCX dance. Fall back to saved RCX only if a
        // future caller passes colptr==S1.
        let use_rcx = colptr == S1;
        let ireg = if use_rcx { RCX } else { S1 };
        let save_rcx = |e: &mut Enc, d: u8| {
            if use_rcx {
                if d == RCX {
                    let park = if colptr == R10 { R11 } else { R10 };
                    pop_r(e, park);
                } else {
                    pop_r(e, RCX);
                }
            }
        };
        match col {
            ColKind::Packed(bits) => {
                let d = if let Src::Gpr(g) = out { g } else { S2 };
                if matches!(bits, 8 | 16 | 32 | 64) {
                    // Byte-aligned column: elements are exactly
                    // bits/8 bytes, so a direct scaled load replaces
                    // the imul + cross-word bit extraction. When
                    // d==ireg the load is read-modify-safe (the EA
                    // uses the pre-load index value).
                    if use_rcx {
                        push_r(self.enc, RCX);
                    }
                    self.load_gpr(self.val_var(idx), ireg);
                    let m = Mem::Idx { base: colptr, index: ireg, scale: (bits / 8) as u8, disp: 0 };
                    match (bits, si.signed) {
                        (64, _) => mov_r_m(self.enc, d, &m),
                        (32, true) => movsxd_m(self.enc, d, &m),
                        (32, false) => mov_r32_m(self.enc, d, &m),
                        (_, true) => movsx_rm(self.enc, d, &m, bits),
                        _ => movzx_rm(self.enc, d, &m, bits),
                    }
                    save_rcx(self.enc, d);
                } else {
                    // Sub-byte packed column: keep the saved-RCX path
                    // (bitld_dyn uses its own scratch conventions).
                    push_r(self.enc, RCX);
                    self.load_gpr(self.val_var(idx), RCX);
                    imul_imm(self.enc, RCX, RCX, bits as i32);
                    bitld_dyn(self.enc, colptr, RCX, bits, si.signed, d);
                    // Popping straight into RCX would clobber a result whose
                    // dst is RCX (the saved RCX is dead then: the result is
                    // what the caller wants in RCX): discard the restore
                    // into the other scratch reg instead.
                    if d == RCX {
                        let park = if colptr == R10 { R11 } else { R10 };
                        pop_r(self.enc, park);
                    } else {
                        pop_r(self.enc, RCX);
                    }
                    if let Src::Xmm(_) = out {
                        // unreachable: packed cols are ints
                    }
                }
            }
            ColKind::Slot(bits) => {
                let d = if let Src::Gpr(g) = out { g } else { S2 };
                if use_rcx {
                    push_r(self.enc, RCX);
                }
                self.load_gpr(self.val_var(idx), ireg);
                mov_r_m(self.enc, d, &Mem::Idx { base: colptr, index: ireg, scale: 8, disp: 0 });
                save_rcx(self.enc, d);
                let tmp = if d == S1 { S2 } else { S1 };
                clean_bits(self.enc, d, bits, si.signed, tmp);
            }
            ColKind::F32 | ColKind::F64 => {
                let xd = if let Src::Xmm(x) = out { x } else { 14 };
                if use_rcx {
                    push_r(self.enc, RCX);
                }
                self.load_gpr(self.val_var(idx), ireg);
                let scale = if si.bits == 32 { 4 } else { 8 };
                fload(self.enc, xd, &Mem::Idx { base: colptr, index: ireg, scale, disp: 0 }, si.bits);
                save_rcx(self.enc, xd);
            }
        }
    }

    /// Store one SoA column value; the value temp lives at `[rsp` in
    /// an 8-byte frame slot the caller pushed (`sub rsp, 8`).
    fn col_store_tmp(&mut self, colptr: u8, col: ColKind, si: &ScalarInfo, idx: ValId) {
        match col {
            ColKind::Packed(bits) => {
                if matches!(bits, 8 | 16 | 32 | 64) {
                    // Byte-aligned column: a direct scaled store of
                    // the value temp's low bits/8 bytes.
                    push_r(self.enc, RCX);
                    push_r(self.enc, RDX);
                    self.load_gpr(self.val_var(idx), RDX);
                    mov_r_m(self.enc, S1, &Mem::Off(RSP, 16));
                    mov_m_r_sz(
                        self.enc,
                        &Mem::Idx { base: colptr, index: RDX, scale: (bits / 8) as u8, disp: 0 },
                        S1,
                        bits / 8,
                    );
                    pop_r(self.enc, RDX);
                    pop_r(self.enc, RCX);
                } else {
                    push_r(self.enc, RCX);
                    push_r(self.enc, RDX);
                    // index first: it may itself live in RCX.
                    self.load_gpr(self.val_var(idx), RDX);
                    imul_imm(self.enc, RDX, RDX, bits as i32);
                    mov_r_m(self.enc, RCX, &Mem::Off(RSP, 16));
                    bitst_dyn(self.enc, colptr, RDX, RCX, bits);
                    pop_r(self.enc, RDX);
                    pop_r(self.enc, RCX);
                }
            }
            ColKind::Slot(bits) => {
                push_r(self.enc, RCX);
                self.load_gpr(self.val_var(idx), RCX);
                mov_r_m(self.enc, S1, &Mem::Off(RSP, 8));
                if bits < 32 {
                    alu_r_imm32(self.enc, 4, S1, mask_of(bits) as i32);
                } else if bits < 64 {
                    push_r(self.enc, RAX);
                    mov_r_imm64(self.enc, RAX, mask_of(bits));
                    alu_rr(self.enc, 0x21, S1, RAX);
                    pop_r(self.enc, RAX);
                }
                mov_m_r(self.enc, &Mem::Idx { base: colptr, index: RCX, scale: 8, disp: 0 }, S1);
                pop_r(self.enc, RCX);
            }
            ColKind::F32 | ColKind::F64 => {
                push_r(self.enc, RCX);
                self.load_gpr(self.val_var(idx), RCX);
                let scale = if si.bits == 32 { 4 } else { 8 };
                movsd_load(self.enc, 14, &Mem::Off(RSP, 8));
                fstore(self.enc, &Mem::Idx { base: colptr, index: RCX, scale, disp: 0 }, 14, si.bits);
                pop_r(self.enc, RCX);
            }
        }
    }

    /// Element address for Aos/Fixed/Slice bases: `addr_reg` gets
    /// base_ptr(base) + idx*esz. `base` reg holds the data pointer.
    fn elem_addr(&mut self, base: u8, idx: ValId, esize: u64, dst: u8) {
        match esize {
            1 | 2 | 4 | 8 => {
                push_r(self.enc, RCX);
                self.load_gpr(self.val_var(idx), RCX);
                lea(self.enc, dst, &Mem::Idx { base, index: RCX, scale: esize as u8, disp: 0 });
                pop_r(self.enc, RCX);
            }
            _ => {
                self.load_gpr(self.val_var(idx), dst);
                imul_imm(self.enc, dst, dst, esize as i32);
                alu_rr(self.enc, 0x01, dst, base);
            }
        }
    }
}


fn align_up(v: i32, a: i32) -> i32 {
    ((v + a - 1) / a) * a
}

impl<'a> FnGen<'a> {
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
        let arg_locs = build_arg_locs(self.ctx, &self.entry.params, self.sret, self.set.abi);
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

    /// Bytes needed in the outgoing area for calls in this body.
    fn call_out_bytes(&self, target: u32) -> i32 {
        let e2 = &self.module.entries[target as usize];
        let sret2 = ret_is_agg(self.ctx, e2.ret);
        let locs2 = build_arg_locs(self.ctx, &e2.params, sret2, self.set.abi);
        let stack_args = locs2.iter().filter(|l| matches!(l, ArgLoc::Stack(_))).count() as i32;
        // Win64 reserves a 32-byte shadow space below the stack args;
        // temp slots for argument materialisation live above both.
        let shadow = if self.set.abi == Abi::Win64 { 32 } else { 0 };
        shadow + stack_args * 8 + (locs2.len() as i32 + 1) * 8
    }

    fn gen(&mut self) {
        let vc = self.classify();
        let out = allocate(self.ir, &vc, &self.set);
        self.spills = out.spill_count;
        self.locs = out.locs;
        self.callee_saved = out.callee_saved.clone();
        let simd_plans = if self.allow_simd {
            detect_simd(self.ctx, self.ir, self.avx2)
        } else {
            std::collections::HashMap::new()
        };
        let nvars = self.nslots + self.ir.vals.len();
        // Frame layout (distances below rbp, growing downward). The
        // callee-saved register pushes occupy the first
        // 8*callee_saved.len() bytes below rbp; variable homes and the
        // argument save areas must start BELOW that region, otherwise
        // home writes corrupt the saved registers.
        let saved_bytes = 8 * self.callee_saved.len() as i32;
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
        // Win64: xmm6-15 are callee-saved. Reserve a 160-byte save area
        // below the argument save slots; the prologue stores xmm6-15
        // there on entry and the epilogue restores them before returning.
        // SysV saves nothing (all xmm caller-saved).
        let xsave_bytes = if self.set.abi == Abi::Win64 { 160 } else { 0 };
        self.xsave_disp = self.save_x_disp - 56;
        let area_end = homes_total + 112 + xsave_bytes;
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
        self.total_below = align_up(area_end + sret_size + max_out, 16);
        self.sub_amt = self.total_below - 8 * self.callee_saved.len() as i32;
        self.frame_bytes = self.total_below + 8;
        // Bounds-check dedup snapshots flow down the dominator
        // tree: a block inherits its immediate dominator's seen-set
        // (already emitted earlier in index order when available;
        // empty otherwise, which is always safe). Within-block
        // invalidations (stores/calls/addr) still clear as before.
        let idoms = block_idoms(self.ir);
        let mut bounds_snaps: Vec<crate::fxhash::FxHashSet<(u32, u32)>> =
            vec![Default::default(); self.ir.blocks.len()];
        self.prologue();
        for bi in 0..self.ir.blocks.len() {
            self.enc.mark(&format!("__fn{}_b{}", self.fidx, bi));
            self.bounds_seen = match idoms.get(bi).copied().flatten() {
                Some(d) if d != bi => bounds_snaps[d].clone(),
                _ => Default::default(),
            };
            if let Some(plan) = simd_plans.get(&bi) {
                self.simd_loops += 1;
                self.gen_simd_entry(plan);
            }
            let ops: Vec<Ins> = self.ir.blocks[bi].ops.clone();
            for ins in &ops {
                self.gen_ins(ins);
            }
            bounds_snaps[bi] = self.bounds_seen.clone();
            match &self.ir.blocks[bi].term {
                Some(Term::Jmp(t)) => {
                    let l = format!("__fn{}_b{}", self.fidx, t);
                    self.enc.jmp(&l);
                }
                Some(Term::Br { cond, t, f }) => {
                    let lt = format!("__fn{}_b{}", self.fidx, t);
                    let lf = format!("__fn{}_b{}", self.fidx, f);
                    // Def-site fusion (M8 Fix 3): when the condition
                    // Cmp is this block's last op, its flags are live
                    // right now (the Cmp was emitted flag-preserving).
                    // Never recompute the comparison from its operands
                    // here: their registers may already be reused.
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
                                    (CmpOp::Lt, true) => CC_L,
                                    (CmpOp::Lt, false) => CC_B,
                                    (CmpOp::Gt, true) => CC_G,
                                    (CmpOp::Gt, false) => CC_A,
                                    (CmpOp::Le, true) => CC_LE,
                                    (CmpOp::Le, false) => CC_BE,
                                    (CmpOp::Ge, true) => CC_GE,
                                    (CmpOp::Ge, false) => CC_AE,
                                    (CmpOp::Eq, _) => CC_E,
                                    (CmpOp::Ne, _) => CC_NE,
                                };
                                self.enc.jcc(cc, &lt);
                                self.enc.jmp(&lf);
                                fused = true;
                            }
                        }
                    }
                    if !fused {
                        self.load_gpr(self.val_var(*cond), S1);
                        test_rr(self.enc, S1, S1);
                        self.enc.jcc(CC_NE, &lt);
                        self.enc.jmp(&lf);
                    }
                }
                Some(Term::JumpTable { scrut, base, targets, default }) => {
                    // Relative-offset jump table emitted right
                    // after the indirect jump; entries are PcRel32
                    // fixups to the arm blocks patched by finish().
                    self.load_gpr(self.val_var(*scrut), S1);
                    if *base != 0 {
                        alu_r_imm32(self.enc, 5, S1, *base as i32);
                    }
                    alu_r_imm32(self.enc, 7, S1, targets.len() as i32);
                    let ldef = format!("__fn{}_b{}", self.fidx, default);
                    self.enc.jcc(CC_AE, &ldef);
                    let tbl = self.enc.fresh_label();
                    lea(self.enc, S2, &Mem::Rip(tbl.clone()));
                    lea(self.enc, S2, &Mem::Idx { base: S2, index: S1, scale: 4, disp: 0 });
                    movsxd_m(self.enc, S1, &Mem::Off(S2, 0));
                    lea(self.enc, S2, &Mem::Idx { base: S2, index: S1, scale: 1, disp: 4 });
                    self.enc.rex(true, false, false, S2 >= 8);
                    self.enc.e1(0xFF);
                    self.enc.modrm(4, &Mem::Reg(S2));
                    while self.enc.buf.len() % 4 != 0 {
                        self.enc.e1(0xCC);
                    }
                    self.enc.mark(&tbl);
                    for t in targets {
                        let l = format!("__fn{}_b{}", self.fidx, t);
                        self.enc.fixup_here(&l);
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
        if self.set.abi == Abi::Win64 {
            // Restore callee-saved xmm6-15 saved by the prologue.
            for r in 6..16u8 {
                let d = self.xsave_disp - 16 * (r as i32 - 6);
                sse_op(self.enc, 0, 0x10, r, &Mem::Off(RBP, d), false);
            }
        }
        add_rsp(self.enc, self.sub_amt);
        for r in self.callee_saved.iter().rev() {
            pop_r(self.enc, *r);
        }
        pop_r(self.enc, RBP);
        self.enc.e1(0xC3);
    }

    fn prologue(&mut self) {
        push_r(self.enc, RBP);
        mov_rr(self.enc, RBP, RSP);
        for r in &self.callee_saved {
            let r = *r;
            push_r(self.enc, r);
        }
        sub_rsp(self.enc, self.sub_amt);
        if self.set.abi == Abi::Win64 {
            // Save callee-saved xmm6-15 before anything touches the
            // xmm14/15 scratch registers or argument registers.
            for r in 6..16u8 {
                let d = self.xsave_disp - 16 * (r as i32 - 6);
                sse_op(self.enc, 0, 0x11, r, &Mem::Off(RBP, d), false);
            }
        }
        let arg_locs = build_arg_locs(self.ctx, &self.entry.params, self.sret, self.set.abi);
        // Save incoming argument registers.
        let mut seen_g: Vec<u8> = Vec::new();
        let mut seen_x: Vec<u8> = Vec::new();
        for l in &arg_locs {
            match *l {
                ArgLoc::Gpr(r) => {
                    if !seen_g.contains(&r) {
                        seen_g.push(r);
                        let gi = self.set.int_params.iter().position(|x| *x == r).unwrap() as i32;
                        mov_m_r(self.enc, &Mem::Off(RBP, self.save_i_disp - 8 * gi), r);
                    }
                }
                ArgLoc::Xmm(r) => {
                    if !seen_x.contains(&r) {
                        seen_x.push(r);
                        movsd_store(self.enc, &Mem::Off(RBP, self.save_x_disp - 8 * r as i32), r);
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
                    lea(self.enc, r, &Mem::Off(RBP, self.home(v)));
                }
            }
        }
        // Initialise parameters from the save area / stack.
        let off = if self.sret { 1 } else { 0 };
        for i in 0..self.nparams {
            let v = i;
            let pty = self.entry.params[i].ty;
            let loc = arg_locs[i + off];
            // Load incoming word/value into S1 (int) or xmm14 (float).
            let is_xmm = matches!(loc, ArgLoc::Xmm(_));
            // A float param passed on the stack (SysV xi>=8, Win64
            // pos>=4) may still be homed in an Xmm register by
            // regalloc (stack params carry no hint), so it must be
            // loaded into the XMM scratch and stored with
            // store_xmm_raw, not via the GPR word path.
            let pfloat = scalar_of(self.ctx, pty).map_or(false, |s| s.float)
                && !is_block_ty(self.ctx, pty);
            if is_xmm {
                let r = match loc {
                    ArgLoc::Xmm(r) => r,
                    _ => unreachable!(),
                };
                movsd_load(self.enc, 14, &Mem::Off(RBP, self.save_x_disp - 8 * r as i32));
            } else if pfloat {
                let si = match loc {
                    ArgLoc::Stack(si) => si,
                    _ => unreachable!(),
                };
                let stack_base = if self.set.abi == Abi::Win64 { 48 } else { 16 };
                movsd_load(self.enc, 14, &Mem::Off(RBP, stack_base + 8 * si as i32));
            } else {
                match loc {
                    ArgLoc::Gpr(r) => {
                        let gi = self.set.int_params.iter().position(|x| *x == r).unwrap() as i32;
                        mov_r_m(self.enc, S1, &Mem::Off(RBP, self.save_i_disp - 8 * gi));
                    }
                    ArgLoc::Stack(si) => {
                        let stack_base = if self.set.abi == Abi::Win64 { 48 } else { 16 };
                        mov_r_m(self.enc, S1, &Mem::Off(RBP, stack_base + 8 * si as i32));
                    }
                    ArgLoc::Xmm(_) => unreachable!(),
                }
            }
            if is_block_ty(self.ctx, pty) && !self.slot_is_mut(v) {
                let size = self.agg_size(v);
                self.var_ptr(v, S2);
                memcpy_regs(self.enc, S2, S1, size);
            } else if is_xmm || pfloat {
                self.store_xmm_raw(v, 14);
            } else {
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
            mov_r_m(self.enc, S2, &Mem::Off(RBP, self.save_i_disp));
            memcpy_regs(self.enc, S2, S1, size);
        } else if scalar_of(self.ctx, rty).map_or(false, |s| s.float) {
            self.load_xmm(vv, 0);
        } else {
            self.load_gpr(vv, RAX);
        }
    }
}

impl<'a> FnGen<'a> {
    /// Element pointer for Fixed/AoS/Slice bases into `dst` (≠ S1).
    fn elem_ptr(&mut self, basevar: usize, idx: ValId, esize: u64, dst: u8) {
        let bty = self.var_ty(basevar);
        match &self.ctx.types[bty.0 as usize] {
            TypeInfo::Fixed { .. } => {
                self.var_ptr(basevar, S1);
            }
            TypeInfo::Aos { .. } => {
                self.load_gpr(basevar, S1);
                mov_r_m(self.enc, S1, &Mem::Off(S1, 8));
            }
            TypeInfo::Slice { .. } => {
                self.load_gpr(basevar, S1);
                mov_r_m(self.enc, S1, &Mem::Off(S1, 0));
            }
            _ => unreachable!("elem_ptr on non-buffer base"),
        }
        self.elem_addr(S1, idx, esize, dst);
    }

    /// Load scalar `si` at `[ptr+off]` into `out`.
    fn load_elem_si(&mut self, ptr: u8, off: i32, si: &ScalarInfo, out: Src) {
        let m = Mem::Off(ptr, off);
        if si.float {
            if let Src::Xmm(x) = out {
                fload(self.enc, x, &m, si.bits);
            }
            return;
        }
        let d = if let Src::Gpr(g) = out { g } else { S2 };
        let tmp = if ptr == S2 || d == S2 { S1 } else { S2 };
        if si.ptr {
            mov_r_m(self.enc, d, &m);
            return;
        }
        let sz = ((si.bits + 7) / 8) as u32;
        match si.wire {
            Some(w) => {
                match sz {
                    2 => movzx_rm(self.enc, d, &m, 16),
                    4 => {
                        let (x, b) = is_mem_reg(&m);
                        self.enc.rex(false, d >= 8, x, b);
                        self.enc.e1(0x8B);
                        self.enc.modrm(d, &m);
                    }
                    _ => mov_r_m(self.enc, d, &m),
                }
                if w == Endian::Be {
                    match si.bits {
                        16 => { bswap_r(self.enc, d, false); shift_imm(self.enc, SHR, d, 16); }
                        32 => bswap_r(self.enc, d, false),
                        _ => bswap_r(self.enc, d, true),
                    }
                }
            }
            None => match sz {
                1 => movzx_rm(self.enc, d, &m, 8),
                2 => movzx_rm(self.enc, d, &m, 16),
                4 => {
                    let (x, b) = is_mem_reg(&m);
                    self.enc.rex(false, d >= 8, x, b);
                    self.enc.e1(0x8B);
                    self.enc.modrm(d, &m);
                }
                8 => mov_r_m(self.enc, d, &m),
                _ => {
                    movzx_rm(self.enc, d, &m, 8);
                    for i in 1..sz {
                        movzx_rm(self.enc, tmp, &Mem::Off(ptr, off + i as i32), 8);
                        shift_imm(self.enc, SHL, d, 8);
                        alu_rr(self.enc, 0x09, d, tmp);
                    }
                }
            },
        }
        clean_si(self.enc, d, si, tmp);
    }

    /// Store scalar `si` from `src` at `[ptr+off]`.
    fn store_elem_si(&mut self, ptr: u8, off: i32, si: &ScalarInfo, src: Src) {
        let m = Mem::Off(ptr, off);
        if si.float {
            if let Src::Xmm(x) = src {
                fstore(self.enc, &m, x, si.bits);
            }
            return;
        }
        let val = if let Src::Gpr(g) = src { g } else { S2 };
        let sz = ((si.bits + 7) / 8) as u32;
        let plain = si.wire.is_none() && !si.ptr && matches!(sz, 1 | 2 | 4 | 8);
        if plain {
            let (x, b) = is_mem_reg(&m);
            match sz {
                1 => {
                    self.enc.e1(0x40 | (((val >= 8) as u8) << 2) | ((x as u8) << 1) | (b as u8));
                    self.enc.e1(0x88);
                    self.enc.modrm(val, &m);
                }
                2 => {
                    self.enc.e1(0x66);
                    self.enc.rex(false, val >= 8, x, b);
                    self.enc.e1(0x89);
                    self.enc.modrm(val, &m);
                }
                4 => {
                    self.enc.rex(false, val >= 8, x, b);
                    self.enc.e1(0x89);
                    self.enc.modrm(val, &m);
                }
                _ => mov_m_r(self.enc, &m, val),
            }
            return;
        }
        push_r(self.enc, RCX);
        for j in 0..sz {
            let shift = match si.wire {
                Some(Endian::Be) => (sz - 1 - j) * 8,
                _ => j * 8,
            };
            mov_rr(self.enc, RCX, val);
            if shift > 0 {
                shift_imm(self.enc, SHR, RCX, shift as u8);
            }
            self.enc.rex(false, false, false, ptr >= 8);
            self.enc.e1(0x88);
            self.enc.modrm(RCX, &Mem::Off(ptr, off + j as i32));
        }
        pop_r(self.enc, RCX);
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

impl<'a> FnGen<'a> {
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
                // MFENCE: full fence (safe over-approximation of acq/rel).
                self.enc.e1(0x0F);
                self.enc.e1(0xAE);
                self.enc.e1(0xF0);
            }
            Op::ConstBool(b) => {
                if let Some(r) = ins.res {
                    let d = self.res_work_gpr(r);
                    mov_r_imm32z(self.enc, d, *b as u32);
                    self.finish_gpr(r, d);
                }
            }
            Op::ConstI(v) => {
                if let Some(r) = ins.res {
                    let ty = self.var_ty(self.val_var(r));
                    let si = match scalar_of(self.ctx, ty) {
                        Some(si) => si,
                        None => {
                            // unit-typed ConstI(0) from zero_val
                            let d = self.res_work_gpr(r);
                            mov_r_imm32z(self.enc, d, 0);
                            self.finish_gpr(r, d);
                            return;
                        }
                    };
                    if si.float {
                        let d = self.res_work_gpr(r);
                        let _ = d;
                        mov_int_const(self.enc, S1, *v as u64);
                        sse_op(self.enc, if si.bits == 32 { 0xF3 } else { 0xF2 }, 0x2A, 14, &Mem::Reg(S1), true);
                        self.finish_xmm(r, 14);
                    } else if si.ptr {
                        let d = self.res_work_gpr(r);
                        mov_int_const(self.enc, d, *v as u64);
                        self.finish_gpr(r, d);
                    } else {
                        let d = self.res_work_gpr(r);
                        mov_int_const(self.enc, d, *v as u64);
                        clean_si(self.enc, d, &si, S2);
                        self.finish_gpr(r, d);
                    }
                }
            }
            Op::ConstF(v) => {
                if let Some(r) = ins.res {
                    let ty = self.var_ty(self.val_var(r));
                    let si = scalar_of(self.ctx, ty).unwrap();
                    if si.bits == 32 {
                        let bits32 = (*v as f32).to_bits();
                        mov_r_imm32z(self.enc, S1, bits32);
                        movd_xmm_r32(self.enc, 14, S1);
                    } else {
                        mov_r_imm64(self.enc, S1, v.to_bits());
                        movq_xmm_r(self.enc, 14, S1);
                    }
                    self.finish_xmm(r, 14);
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
                        self.load_xmm(av, 14);
                        self.store_xmm(rv, 14);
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
                            // Ptrval result: address of the inline array (or the
                            // caller's block for Mut params).
                            self.var_ptr(sv, S1);
                            self.store_gpr(rv, S1);
                        } else if scalar_of(self.ctx, ty).map_or(false, |s| s.float) {
                            self.load_xmm(sv, 14);
                            self.store_xmm(rv, 14);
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
                    self.load_xmm(srcv, 14);
                    self.store_xmm(sv, 14);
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
                        16 => {
                            bswap_r(self.enc, d, false);
                            shift_imm(self.enc, SHR, d, 16);
                        }
                        32 => bswap_r(self.enc, d, false),
                        _ => bswap_r(self.enc, d, true),
                    }
                    clean_si(self.enc, d, &si, S2);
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
                    // bitld_mem needs base(S1)/dst/tmp distinct.
                    let (dd, tt) = if d == S1 {
                        (S2, RAX)
                    } else if d == S2 {
                        (RAX, S2)
                    } else {
                        (d, S2)
                    };
                    bitld_mem(self.enc, S1, *bit_off, *bits, signed, dd, tt);
                    if dd != d {
                        mov_rr(self.enc, d, dd);
                    }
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
                    push_r(self.enc, RAX);
                    bitst_mem(self.enc, S1, *bit_off, *bits, S2, RAX);
                    pop_r(self.enc, RAX);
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
                        1 => movzx_rm(self.enc, d, &Mem::Off(S1, 0), 8),
                        2 => movzx_rm(self.enc, d, &Mem::Off(S1, 0), 16),
                        4 => {
                            self.enc.rex(false, d >= 8, false, S1 >= 8);
                            self.enc.e1(0x8B);
                            self.enc.modrm(d, &Mem::Off(S1, 0));
                        }
                        _ => mov_r_m(self.enc, d, &Mem::Off(S1, 0)),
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
                            mov_int_const(self.enc, d, *len);
                        }
                        TypeInfo::Slice { .. } => {
                            self.load_gpr(bv, S1);
                            mov_r_m(self.enc, d, &Mem::Off(S1, 8));
                        }
                        _ => {
                            self.load_gpr(bv, S1);
                            mov_r_m(self.enc, d, &Mem::Off(S1, 0));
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
                    lea(self.enc, d, &Mem::Rip(sym));
                    // No scratch register: RCX/RAX may hold live
                    // operands (cf. the gen_slice len spill).
                    let mut off = *byte_off;
                    while off > 0 {
                        let step = off.min(0x3fff_ffff);
                        alu_r_imm32(self.enc, 0, d, step as i32);
                        off -= step;
                    }
                    self.finish_gpr(r, d);
                }
            }
            Op::RodataSlice { name, byte_off, len_elems } => {
                if let Some(r) = ins.res {
                    let d = self.res_work_gpr(r);
                    let data_sym = format!("__const_{}", name);
                    lea(self.enc, d, &Mem::Rip(data_sym));
                    let mut off = *byte_off;
                    while off > 0 {
                        let step = off.min(0x3fff_ffff);
                        alu_r_imm32(self.enc, 0, d, step as i32);
                        off -= step;
                    }
                    let hdr_sym = self.rodahdrs[&(name.clone(), *byte_off, *len_elems)].clone();
                    // Header address must not clobber the data
                    // pointer when the result register is S1 itself.
                    let hreg = if d == S1 { S2 } else { S1 };
                    lea(self.enc, hreg, &Mem::Rip(hdr_sym));
                    mov_m_r(self.enc, &Mem::Off(hreg, 0), d);
                    if *len_elems <= i32::MAX as u64 {
                        mov_m_imm32s(self.enc, &Mem::Off(hreg, 8), *len_elems as i32);
                    } else {
                        push_r(self.enc, RAX);
                        mov_r_imm64(self.enc, RAX, *len_elems);
                        mov_m_r(self.enc, &Mem::Off(hreg, 8), RAX);
                        pop_r(self.enc, RAX);
                    }
                    self.finish_gpr(r, hreg);
                }
            }
            Op::Alloc { ty, len } => self.gen_alloc(*ty, *len, ins.res),
            Op::Addr { place } => self.gen_addr(place, ins.res),
            Op::Call { target, args } => self.gen_call(*target, args, ins.res),
        }
    }
}

impl<'a> FnGen<'a> {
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
                self.load_xmm(av, 14);
                if from.bits != sti.bits {
                    // CVTSS2SD (F3) widens f32->f64; CVTSD2SS (F2)
                    // narrows f64->f32: prefix follows the SOURCE.
                    let pre = if from.bits == 32 { 0xF3 } else { 0xF2 };
                    sse_op(self.enc, pre, 0x5A, 14, &Mem::Reg(14), false);
                }
            } else {
                self.load_gpr(av, S1);
                let pre = if sti.bits == 32 { 0xF3 } else { 0xF2 };
                if from.signed || from.bits < 64 {
                    sse_op(self.enc, pre, 0x2A, 14, &Mem::Reg(S1), true);
                } else {
                    // unsigned 64-bit: convert via signed + 2^63 fixup
                    push_r(self.enc, RAX);
                    mov_rr(self.enc, RAX, S1);
                    sse_op(self.enc, pre, 0x2A, 14, &Mem::Reg(RAX), true);
                    pop_r(self.enc, RAX);
                    test_rr(self.enc, S1, S1);
                    let done = self.enc.fresh_label();
                    self.enc.jcc(CC_NS, &done);
                    let sym = if sti.bits == 32 { "__f63_32" } else { "__f63_64" };
                    let ok = Mem::Rip(sym.to_string());
                    sse_op(self.enc, pre, 0x58, 14, &ok, false);
                    self.enc.mark(&done);
                }
            }
            self.finish_xmm(r, 14);
            return;
        }
        if from.float {
            self.load_xmm(av, 14);
            let pre = if from.bits == 32 { 0xF3 } else { 0xF2 };
            sse_op(self.enc, pre, 0x2C, S1, &Mem::Reg(14), true);
            clean_si(self.enc, S1, &sti, S2);
            self.finish_gpr(r, S1);
            return;
        }
        let d = self.res_work_gpr(r);
        self.load_gpr(av, d);
        clean_si(self.enc, d, &sti, S2);
        self.finish_gpr(r, d);
    }

    fn gen_cmp(&mut self, op: CmpOp, a: ValId, b: ValId, res: Option<ValId>, flags_only: bool, preserve: bool) {
        let r = res.unwrap();
        let aty = self.var_ty(self.val_var(a));
        let si = scalar_of(self.ctx, aty).unwrap();
        let d = self.res_work_gpr(r);
        if si.float {
            self.load_xmm(self.val_var(a), 14);
            self.load_xmm(self.val_var(b), 15);
            // ucomisd = 66 0F 2E / ucomiss = 0F 2F
            let (pre, opc) = if si.bits == 32 { (0u8, 0x2F) } else { (0x66, 0x2E) };
            sse_op(self.enc, pre, opc, 14, &Mem::Reg(15), false);
            let cc = match op {
                CmpOp::Lt => CC_B,
                CmpOp::Gt => CC_A,
                CmpOp::Le => CC_BE,
                CmpOp::Ge => CC_AE,
                CmpOp::Eq => CC_E,
                CmpOp::Ne => CC_NE,
            };
            setcc(self.enc, cc, d);
            let unord = self.enc.fresh_label();
            let done = self.enc.fresh_label();
            self.enc.jcc(0x0A, &unord); // jp unordered (NaN), near form
            self.enc.jmp(&done);
            self.enc.mark(&unord);
            mov_r_imm32z(self.enc, d, if op == CmpOp::Ne { 1 } else { 0 });
            self.enc.mark(&done);
            alu_r_imm8(self.enc, 4, d, 1);
        } else {
            self.load_gpr(self.val_var(a), S1);
            self.load_gpr(self.val_var(b), S2);
            cmp_rr(self.enc, S1, S2);
            let cc = match (op, si.signed) {
                (CmpOp::Lt, true) => CC_L,
                (CmpOp::Lt, false) => CC_B,
                (CmpOp::Gt, true) => CC_G,
                (CmpOp::Gt, false) => CC_A,
                (CmpOp::Le, true) => CC_LE,
                (CmpOp::Le, false) => CC_BE,
                (CmpOp::Ge, true) => CC_GE,
                (CmpOp::Ge, false) => CC_AE,
                (CmpOp::Eq, _) => CC_E,
                (CmpOp::Ne, _) => CC_NE,
            };
            if flags_only {
                // The consumer (block-end Br) jumps on these flags.
                return;
            }
            setcc(self.enc, cc, d);
            if preserve {
                // Flag-preserving clean: an adjacent Br/Sel consumes
                // the flags right after this definition.
                movzx_rm(self.enc, d, &Mem::Reg(d), 8);
            } else {
                alu_r_imm8(self.enc, 4, d, 1);
            }
        }
        self.finish_gpr(r, d);
    }

    /// Adjacent-def Sel fusion (M8 Fix 3): condition code for a Sel
    /// whose int Cmp immediately precedes it. The Cmp was emitted
    /// with flag-preserving cleaning, so its flags are live here
    /// (the mov loads of the operands do not touch flags).
    fn sel_fuse_cc(&self, r: ValId) -> Option<u8> {
        let (cop, signed) = self.sel_fuse.get(&r).copied()?;
        Some(match (cop, signed) {
            (CmpOp::Lt, true) => CC_L,
            (CmpOp::Lt, false) => CC_B,
            (CmpOp::Gt, true) => CC_G,
            (CmpOp::Gt, false) => CC_A,
            (CmpOp::Le, true) => CC_LE,
            (CmpOp::Le, false) => CC_BE,
            (CmpOp::Ge, true) => CC_GE,
            (CmpOp::Ge, false) => CC_AE,
            (CmpOp::Eq, _) => CC_E,
            (CmpOp::Ne, _) => CC_NE,
        })
    }

    fn gen_sel(&mut self, c: ValId, a: ValId, b: ValId, res: Option<ValId>) {
        let r = res.unwrap();
        let rv = self.val_var(r);
        let ty = self.var_ty(rv);
        let skip = self.enc.fresh_label();
        // cond != 0 selects `a`; skip the `b` load when cond is true.
        if is_block_ty(self.ctx, ty) {
            self.copy_agg_vars(self.val_var(a), rv);
            self.load_gpr(self.val_var(c), S1);
            test_rr(self.enc, S1, S1);
            self.enc.jcc(CC_NE, &skip);
            self.copy_agg_vars(self.val_var(b), rv);
            self.enc.mark(&skip);
        } else if scalar_of(self.ctx, ty).map_or(false, |s| s.float) {
            if let Some(cc) = self.sel_fuse_cc(r) {
                self.load_xmm(self.val_var(a), 14);
                self.enc.jcc(cc, &skip);
                self.load_xmm(self.val_var(b), 14);
            } else {
                self.load_xmm(self.val_var(a), 14);
                self.load_gpr(self.val_var(c), S1);
                test_rr(self.enc, S1, S1);
                self.enc.jcc(CC_NE, &skip);
                self.load_xmm(self.val_var(b), 14);
            }
            self.enc.mark(&skip);
            self.finish_xmm(r, 14);
        } else {
            let d = self.res_work_gpr(r);
            if let Some(cc) = self.sel_fuse_cc(r) {
                // Flags from the fused comparison survive these movs.
                self.load_gpr(self.val_var(a), d);
                self.enc.jcc(cc, &skip);
                self.load_gpr(self.val_var(b), d);
            } else {
                let cs = if d == S1 { S2 } else { S1 };
                // Load the condition into the scratch register FIRST: it may
                // share d's register, and loading `a` into d would clobber it.
                // (cs is a scratch reg, so it never holds a live operand.)
                self.load_gpr(self.val_var(c), cs);
                test_rr(self.enc, cs, cs);
                self.load_gpr(self.val_var(a), d);
                self.enc.jcc(CC_NE, &skip);
                self.load_gpr(self.val_var(b), d);
            }
            self.enc.mark(&skip);
            self.finish_gpr(r, d);
        }
    }

    /// Range-check `d` (just-computed trap add/sub result in 64-bit form)
    /// against the type range for bits<64; bits==64 uses flags instead.
    fn trap_range_check(&mut self, d: u8, bits: u32, signed: bool) {
        let ovf = self.tsym("overflow");
        // Bound register must differ from the value register (d may be S1
        // for Mem/Spill results, where work_gpr returns S1).
        let br = if d == S1 { S2 } else { S1 };
        if signed {
            let hi: i64 = (1i64 << (bits - 1)) - 1;
            let lo: i64 = -(1i64 << (bits - 1));
            mov_int_const(self.enc, br, hi as u64);
            cmp_rr(self.enc, d, br);
            self.enc.jcc(CC_G, &ovf);
            mov_int_const(self.enc, br, lo as u64);
            cmp_rr(self.enc, d, br);
            self.enc.jcc(CC_L, &ovf);
        } else {
            mov_int_const(self.enc, br, mask_of(bits));
            cmp_rr(self.enc, d, br);
            self.enc.jcc(CC_A, &ovf);
        }
    }

    fn gen_alu(&mut self, op: AluOp, a: ValId, b: ValId, res: Option<ValId>) {
        let r = res.unwrap();
        let av = self.val_var(a);
        let bv = self.val_var(b);
        let aty = self.var_ty(av);
        let si = scalar_of(self.ctx, aty).unwrap();
        if si.float {
            self.load_xmm(av, 14);
            self.load_xmm(bv, 15);
            let pre = if si.bits == 32 { 0xF3 } else { 0xF2 };
            let opc = match op {
                AluOp::Add | AluOp::AddW | AluOp::AddS => 0x58,
                AluOp::Sub | AluOp::SubW | AluOp::SubS => 0x5C,
                AluOp::Mul | AluOp::MulW | AluOp::MulS => 0x59,
                AluOp::Div => 0x5E,
                _ => unreachable!("float shift/bitwise"),
            };
            sse_op(self.enc, pre, opc, 14, &Mem::Reg(15), false);
            self.finish_xmm(r, 14);
            return;
        }
        let bits = si.bits;
        let signed = si.signed;
        let d = self.res_work_gpr(r);
        match op {
            AluOp::Shl | AluOp::Lsr | AluOp::Asr => {
                self.load_gpr(av, S1);
                push_r(self.enc, RCX);
                self.load_gpr(bv, RCX);
                let code = match op {
                    AluOp::Shl => SHL,
                    AluOp::Lsr => SHR,
                    _ => SAR,
                };
                shift_cl(self.enc, code, S1);
                pop_r(self.enc, RCX);
                clean_si(self.enc, S1, &si, S2);
                self.finish_gpr(r, S1);
                return;
            }
            AluOp::Div => {
                push_r(self.enc, RAX);
                push_r(self.enc, RDX);
                self.load_gpr(bv, S2);
                alu_r_imm8(self.enc, 7, S2, 0);
                let div0 = self.tsym("div0");
                self.enc.jcc(CC_E, &div0);
                if signed {
                    let minv: i64 = if bits >= 64 { i64::MIN } else { -(1i64 << (bits - 1)) };
                    mov_int_const(self.enc, S1, minv as u64);
                    self.load_gpr(av, RAX);
                    cmp_rr(self.enc, RAX, S1);
                    let do_div = self.enc.fresh_label();
                    self.enc.jcc(CC_NE, &do_div);
                    alu_r_imm8(self.enc, 7, S2, -1);
                    let ovf = self.tsym("overflow");
                    self.enc.jcc(CC_E, &ovf);
                    self.enc.mark(&do_div);
                    cdq(self.enc);
                    idiv_rm(self.enc, &Mem::Reg(S2));
                } else {
                    self.load_gpr(av, RAX);
                    mov_r_imm32z(self.enc, RDX, 0);
                    div_rm(self.enc, &Mem::Reg(S2));
                }
                mov_rr(self.enc, S1, RAX);
                pop_r(self.enc, RDX);
                pop_r(self.enc, RAX);
                clean_si(self.enc, S1, &si, S2);
                self.finish_gpr(r, S1);
                return;
            }
            AluOp::Mul => {
                self.load_gpr(bv, S2);
                self.load_gpr(av, d);
                let ovf = self.tsym("overflow");
                if signed && bits >= 64 {
                    imul_rr(self.enc, d, S2);
                    self.trap_jcc(CC_O, "overflow");
                } else if signed {
                    // one-operand imul: full product in rdx:rax
                    let hi: i64 = (1i64 << (bits - 1)) - 1;
                    let lo: i64 = -(1i64 << (bits - 1));
                    let lfit0 = self.enc.fresh_label();
                    let lfitneg = self.enc.fresh_label();
                    let lfin = self.enc.fresh_label();
                    push_r(self.enc, RAX);
                    push_r(self.enc, RDX);
                    mov_rr(self.enc, RAX, d);
                    imul_rm(self.enc, &Mem::Reg(S2));
                    alu_r_imm8(self.enc, 7, RDX, 0);
                    self.enc.jcc(CC_E, &lfit0);
                    alu_r_imm8(self.enc, 7, RDX, -1);
                    self.enc.jcc(CC_NE, &ovf);
                    alu_r_imm8(self.enc, 7, RAX, 0);
                    self.enc.jcc(CC_S, &lfitneg);
                    self.enc.jmp(&ovf);
                    self.enc.mark(&lfit0);
                    alu_r_imm8(self.enc, 7, RAX, 0);
                    self.enc.jcc(CC_S, &ovf);
                    push_r(self.enc, RCX);
                    mov_int_const(self.enc, RCX, hi as u64);
                    cmp_rr(self.enc, RAX, RCX);
                    pop_r(self.enc, RCX);
                    self.enc.jcc(CC_G, &ovf);
                    self.enc.jmp(&lfin);
                    self.enc.mark(&lfitneg);
                    push_r(self.enc, RCX);
                    mov_int_const(self.enc, RCX, lo as u64);
                    cmp_rr(self.enc, RAX, RCX);
                    pop_r(self.enc, RCX);
                    self.enc.jcc(CC_L, &ovf);
                    self.enc.mark(&lfin);
                    mov_rr(self.enc, S1, RAX);
                    pop_r(self.enc, RDX);
                    pop_r(self.enc, RAX);
                    mov_rr(self.enc, d, S1);
                } else {
                    push_r(self.enc, RAX);
                    push_r(self.enc, RDX);
                    mov_rr(self.enc, RAX, d);
                    mul_rm(self.enc, &Mem::Reg(S2));
                    alu_r_imm8(self.enc, 7, RDX, 0);
                    self.enc.jcc(CC_NE, &ovf);
                    if bits < 64 {
                        mov_int_const(self.enc, S1, mask_of(bits));
                        cmp_rr(self.enc, RAX, S1);
                        self.enc.jcc(CC_A, &ovf);
                    }
                    mov_rr(self.enc, S1, RAX);
                    pop_r(self.enc, RDX);
                    pop_r(self.enc, RAX);
                    mov_rr(self.enc, d, S1);
                }
                clean_si(self.enc, d, &si, S1);
                self.finish_gpr(r, d);
                return;
            }
            _ => {}
        }
        // b -> S2 first (source-order safety), then a -> d.
        self.load_gpr(bv, S2);
        self.load_gpr(av, d);
        let done = self.enc.fresh_label();
        let maxu = mask_of(bits);
        let maxs: i64 = if bits >= 64 { i64::MAX } else { (1i64 << (bits - 1)) - 1 };
        let mins: i64 = if bits >= 64 { i64::MIN } else { -(1i64 << (bits - 1)) };
        match op {
            AluOp::Add => {
                alu_rr(self.enc, 0x01, d, S2);
                if bits >= 64 {
                    if signed { self.trap_jcc(CC_O, "overflow") } else { self.trap_jcc(CC_B, "overflow") }
                } else {
                    self.trap_range_check(d, bits, signed);
                }
            }
            AluOp::Sub => {
                alu_rr(self.enc, 0x29, d, S2);
                if bits >= 64 {
                    if signed { self.trap_jcc(CC_O, "overflow") } else { self.trap_jcc(CC_B, "overflow") }
                } else {
                    self.trap_range_check(d, bits, signed);
                }
            }
            AluOp::AddW => {
                alu_rr(self.enc, 0x01, d, S2);
            }
            AluOp::SubW => {
                alu_rr(self.enc, 0x29, d, S2);
            }
            AluOp::MulW => {
                imul_rr(self.enc, d, S2);
            }
            AluOp::And => {
                alu_rr(self.enc, 0x21, d, S2);
            }
            AluOp::Or => {
                alu_rr(self.enc, 0x09, d, S2);
            }
            AluOp::Xor => {
                alu_rr(self.enc, 0x31, d, S2);
            }
            AluOp::AddS | AluOp::SubS => {
                let is_add = op == AluOp::AddS;
                mov_rr(self.enc, S1, d); // a copy (64-bit signed clamp)
                if is_add {
                    alu_rr(self.enc, 0x01, d, S2);
                } else {
                    alu_rr(self.enc, 0x29, d, S2);
                }
                if signed {
                    if bits >= 64 {
                        let setlo = self.enc.fresh_label();
                        self.enc.jcc(CC_NO, &done);
                        alu_r_imm8(self.enc, 7, S1, 0);
                        self.enc.jcc(CC_L, &setlo);
                        mov_int_const(self.enc, d, maxs as u64);
                        self.enc.jmp(&done);
                        self.enc.mark(&setlo);
                        mov_int_const(self.enc, d, mins as u64);
                        self.enc.mark(&done);
                    } else {
                        let sethi = self.enc.fresh_label();
                        let setlo = self.enc.fresh_label();
                        let br = if d == S1 { S2 } else { S1 };
                        mov_int_const(self.enc, br, maxs as u64);
                        cmp_rr(self.enc, d, br);
                        self.enc.jcc(CC_G, &sethi);
                        mov_int_const(self.enc, br, mins as u64);
                        cmp_rr(self.enc, d, br);
                        self.enc.jcc(CC_L, &setlo);
                        self.enc.jmp(&done);
                        self.enc.mark(&sethi);
                        mov_int_const(self.enc, d, maxs as u64);
                        self.enc.jmp(&done);
                        self.enc.mark(&setlo);
                        mov_int_const(self.enc, d, mins as u64);
                        self.enc.mark(&done);
                    }
                } else if is_add {
                    if bits >= 64 {
                        self.enc.jcc(CC_AE, &done);
                        mov_int_const(self.enc, d, maxu);
                    } else {
                        // 64-bit add of narrow values never carries:
                        // compare against the type max instead.
                        let br = if d == S1 { S2 } else { S1 };
                        mov_int_const(self.enc, br, maxu);
                        cmp_rr(self.enc, d, br);
                        self.enc.jcc(CC_BE, &done);
                        mov_int_const(self.enc, d, maxu);
                    }
                    self.enc.mark(&done);
                } else {
                    self.enc.jcc(CC_AE, &done);
                    mov_r_imm32z(self.enc, d, 0);
                    self.enc.mark(&done);
                }
            }
            AluOp::MulS => {
                if signed {
                    mov_rr(self.enc, S1, d); // a copy
                    let hi: i64 = if bits >= 64 { i64::MAX } else { (1i64 << (bits - 1)) - 1 };
                    let lo: i64 = if bits >= 64 { i64::MIN } else { -(1i64 << (bits - 1)) };
                    let lfin = self.enc.fresh_label();
                    let lfit0 = self.enc.fresh_label();
                    let lfitneg = self.enc.fresh_label();
                    let lclamp = self.enc.fresh_label();
                    let lpop = self.enc.fresh_label();
                    push_r(self.enc, RAX);
                    push_r(self.enc, RDX);
                    mov_rr(self.enc, RAX, d);
                    imul_rm(self.enc, &Mem::Reg(S2));
                    alu_r_imm8(self.enc, 7, RDX, 0);
                    self.enc.jcc(CC_E, &lfit0);
                    alu_r_imm8(self.enc, 7, RDX, -1);
                    self.enc.jcc(CC_NE, &lclamp);
                    alu_r_imm8(self.enc, 7, RAX, 0);
                    self.enc.jcc(CC_S, &lfitneg);
                    self.enc.jmp(&lclamp);
                    self.enc.mark(&lfit0);
                    alu_r_imm8(self.enc, 7, RAX, 0);
                    self.enc.jcc(CC_S, &lclamp);
                    if bits < 64 {
                        push_r(self.enc, RCX);
                        mov_int_const(self.enc, RCX, hi as u64);
                        cmp_rr(self.enc, RAX, RCX);
                        pop_r(self.enc, RCX);
                        self.enc.jcc(CC_G, &lclamp);
                    }
                    self.enc.jmp(&lfin);
                    self.enc.mark(&lfitneg);
                    if bits < 64 {
                        push_r(self.enc, RCX);
                        mov_int_const(self.enc, RCX, lo as u64);
                        cmp_rr(self.enc, RAX, RCX);
                        pop_r(self.enc, RCX);
                        self.enc.jcc(CC_L, &lclamp);
                    }
                    self.enc.mark(&lfin);
                    mov_rr(self.enc, S1, RAX);
                    self.enc.jmp(&lpop);
                    self.enc.mark(&lclamp);
                    mov_int_const(self.enc, d, hi as u64);
                    let setmin = self.enc.fresh_label();
                    alu_r_imm8(self.enc, 7, S1, 0);
                    self.enc.jcc(CC_L, &setmin);
                    alu_r_imm8(self.enc, 7, S2, 0);
                    self.enc.jcc(CC_L, &setmin);
                    mov_rr(self.enc, S1, d);
                    self.enc.jmp(&lpop);
                    self.enc.mark(&setmin);
                    alu_r_imm8(self.enc, 7, S2, 0);
                    mov_rr(self.enc, S1, d);
                    self.enc.jcc(CC_L, &lpop);
                    mov_int_const(self.enc, d, lo as u64);
                    mov_rr(self.enc, S1, d);
                    self.enc.mark(&lpop);
                    pop_r(self.enc, RDX);
                    pop_r(self.enc, RAX);
                    mov_rr(self.enc, d, S1);
                } else {
                    push_r(self.enc, RAX);
                    push_r(self.enc, RDX);
                    mov_rr(self.enc, RAX, d);
                    mul_rm(self.enc, &Mem::Reg(S2));
                    let fin = self.enc.fresh_label();
                    let popend = self.enc.fresh_label();
                    let clamp = self.enc.fresh_label();
                    alu_r_imm8(self.enc, 7, RDX, 0);
                    self.enc.jcc(CC_NE, &clamp);
                    mov_int_const(self.enc, S1, maxu);
                    cmp_rr(self.enc, RAX, S1);
                    self.enc.jcc(CC_A, &clamp);
                    self.enc.jmp(&fin);
                    self.enc.mark(&clamp);
                    mov_int_const(self.enc, d, maxu);
                    mov_rr(self.enc, S1, d);
                    self.enc.jmp(&popend);
                    self.enc.mark(&fin);
                    mov_rr(self.enc, S1, RAX);
                    self.enc.mark(&popend);
                    pop_r(self.enc, RDX);
                    pop_r(self.enc, RAX);
                    mov_rr(self.enc, d, S1);
                }
            }
            AluOp::Div | AluOp::Shl | AluOp::Lsr | AluOp::Asr | AluOp::Mul => unreachable!(),
        }
        clean_si(self.enc, d, &si, S1);
        self.finish_gpr(r, d);
    }

}


impl<'a> FnGen<'a> {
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
            let off = (f.bit_off / 8) as i32;
            self.var_ptr(rv, S2);
            if off != 0 {
                lea(self.enc, S1, &Mem::Off(S1, off));
            }
            let size = type_size(self.ctx, f.ty) as u32;
            memcpy_regs(self.enc, S2, S1, size);
        } else if matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Fixed { .. }) {
            // Fixed-array field: the value is a pointer to the
            // field's inline storage (no copy).
            let off = (f.bit_off / 8) as i32;
            if off != 0 {
                lea(self.enc, S1, &Mem::Off(S1, off));
            }
            self.finish_gpr(r, S1);
        } else if matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Slice { .. }) && self.slice_ptrvals.contains(&r) {
            // Pointer to the field's inline header (no copy); the
            // analysis in `slice_ptrvals` keeps this sound.
            let off = (f.bit_off / 8) as i32;
            if off != 0 {
                lea(self.enc, S1, &Mem::Off(S1, off));
            }
            self.finish_gpr(r, S1);
        } else if matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Slice { .. }) {
            // Materialise a fresh 16B header copied from the field
            // (the alloc call clobbers S1, so address the field after).
            self.uses_alloc = true;
            mov_r_imm32s(self.enc, if self.set.abi == Abi::Win64 { RCX } else { RDI }, 2);
            self.enc.call("__larp_alloc");
            self.var_ptr(ov, S1);
            let off = (f.bit_off / 8) as i32;
            if off != 0 {
                lea(self.enc, S1, &Mem::Off(S1, off));
            }
            memcpy_regs(self.enc, RAX, S1, 16);
            self.finish_gpr(r, RAX);
        } else {
            let si = scalar_of(self.ctx, f.ty).unwrap();
            if si.float {
                let xd = self.res_work_xmm(r);
                self.load_field(S1, &f, Src::Xmm(xd), S2);
                self.finish_xmm(r, xd);
            } else {
                let d = self.res_work_gpr(r);
                self.load_field(S1, &f, Src::Gpr(d), S2);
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
            let off = (f.bit_off / 8) as i32;
            self.var_ptr(vv, S2);
            if off != 0 {
                lea(self.enc, S1, &Mem::Off(S1, off));
            }
            let size = type_size(self.ctx, f.ty) as u32;
            memcpy_regs(self.enc, S1, S2, size);
        } else if matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Slice { .. }) {
            let off = (f.bit_off / 8) as i32;
            if off != 0 {
                lea(self.enc, S1, &Mem::Off(S1, off));
            }
            self.load_gpr(vv, S2);
            memcpy_regs(self.enc, S1, S2, 16);
        } else {
            let si = scalar_of(self.ctx, f.ty).unwrap();
            if si.float {
                self.load_xmm(vv, 14);
                self.store_field(S1, &f, Src::Xmm(14));
            } else {
                self.load_gpr(vv, S2);
                self.store_field(S1, &f, Src::Gpr(S2));
            }
        }
    }

    /// Bounds trap check, deduplicated per block: an identical
    /// (base, idx) check earlier in the block (with no intervening
    /// store/call barrier) already proved idx < len(base).
    fn gen_bounds(&mut self, base: ValId, idx: ValId, len: Option<ValId>) {
        if let Some(l) = len {
            if self.bounds_seen.insert((base.0, idx.0)) {
                self.load_gpr(self.val_var(idx), S1);
                self.load_gpr(self.val_var(l), S2);
                cmp_rr(self.enc, S1, S2);
                self.trap_jcc(CC_AE, "bounds");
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
        let cols = soa_columns(self.ctx, elem, tight);
        let kind = cols[col as usize];
        let fty = self.var_ty(self.val_var(r));
        let si = scalar_of(self.ctx, fty).unwrap();
        self.load_gpr(bv, S1);
        mov_r_m(self.enc, S2, &Mem::Off(S1, 8 + 8 * col as i32));
        if si.float {
            let xd = self.res_work_xmm(r);
            self.col_load(S2, kind, &si, idx, Src::Xmm(xd));
            self.finish_xmm(r, xd);
        } else {
            let d = self.res_work_gpr(r);
            self.col_load(S2, kind, &si, idx, Src::Gpr(d));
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
        let cols = soa_columns(self.ctx, elem, tight);
        let kind = cols[col as usize];
        let fty = self.ir.vals[val.0 as usize];
        let si = scalar_of(self.ctx, fty).unwrap();
        sub_rsp(self.enc, 8);
        if si.float {
            self.load_xmm(vv, 14);
            movsd_store(self.enc, &Mem::Off(RSP, 0), 14);
        } else {
            self.load_gpr(vv, S1);
            mov_m_r(self.enc, &Mem::Off(RSP, 0), S1);
        }
        self.load_gpr(bv, S1);
        mov_r_m(self.enc, S2, &Mem::Off(S1, 8 + 8 * col as i32));
        self.col_store_tmp(S2, kind, &si, idx);
        add_rsp(self.enc, 8);
    }

    fn gen_index_ld(&mut self, base: ValId, idx: ValId, len: Option<ValId>, res: Option<ValId>) {
        let r = res.unwrap();
        let bv = self.val_var(base);
        let rv = self.val_var(r);
        let bty = self.var_ty(bv);
        self.gen_bounds(base, idx, len);
        match &self.ctx.types[bty.0 as usize] {
            TypeInfo::Soa { elem, tight, .. } => {
                let cols = soa_columns(self.ctx, *elem, *tight);
                match &self.ctx.types[elem.0 as usize] {
                    TypeInfo::Scalar(si) => {
                        let si = *si;
                        self.load_gpr(bv, S1);
                        mov_r_m(self.enc, S2, &Mem::Off(S1, 8));
                        if si.float {
                            let xd = self.res_work_xmm(r);
                            self.col_load(S2, cols[0], &si, idx, Src::Xmm(xd));
                            self.finish_xmm(r, xd);
                        } else {
                            let d = self.res_work_gpr(r);
                            self.col_load(S2, cols[0], &si, idx, Src::Gpr(d));
                            self.finish_gpr(r, d);
                        }
                    }
                    TypeInfo::Struct(st) => {
                        let st = st.clone();
                        self.zero_home(rv);
                        let mut ci = 0;
                        for f in st.fields.iter().filter(|f| !f.pad) {
                            let si = scalar_of(self.ctx, f.ty).unwrap();
                            self.load_gpr(bv, S1);
                            mov_r_m(self.enc, S2, &Mem::Off(S1, 8 + 8 * ci as i32));
                            if si.float {
                                self.col_load(S2, cols[ci], &si, idx, Src::Xmm(14));
                                self.var_ptr(rv, S2);
                                self.store_field(S2, f, Src::Xmm(14));
                            } else {
                                self.col_load(S2, cols[ci], &si, idx, Src::Gpr(S1));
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
                let cols = soa_columns(self.ctx, *elem, *tight);
                match &self.ctx.types[elem.0 as usize] {
                    TypeInfo::Scalar(si) => {
                        let si = *si;
                        sub_rsp(self.enc, 8);
                        if si.float {
                            self.load_xmm(vv, 14);
                            movsd_store(self.enc, &Mem::Off(RSP, 0), 14);
                        } else {
                            self.load_gpr(vv, S1);
                            mov_m_r(self.enc, &Mem::Off(RSP, 0), S1);
                        }
                        self.load_gpr(bv, S1);
                        mov_r_m(self.enc, S2, &Mem::Off(S1, 8));
                        self.col_store_tmp(S2, cols[0], &si, idx);
                        add_rsp(self.enc, 8);
                    }
                    TypeInfo::Struct(st) => {
                        let st = st.clone();
                        let mut ci = 0;
                        for f in st.fields.iter().filter(|f| !f.pad) {
                            let si = scalar_of(self.ctx, f.ty).unwrap();
                            sub_rsp(self.enc, 8);
                            self.var_ptr(vv, S1);
                            if si.float {
                                self.load_field(S1, f, Src::Xmm(14), S2);
                                movsd_store(self.enc, &Mem::Off(RSP, 0), 14);
                            } else {
                                push_r(self.enc, RAX);
                                self.load_field(S1, f, Src::Gpr(S2), RAX);
                                pop_r(self.enc, RAX);
                                mov_m_r(self.enc, &Mem::Off(RSP, 0), S2);
                            }
                            self.load_gpr(bv, S1);
                            mov_r_m(self.enc, S2, &Mem::Off(S1, 8 + 8 * ci as i32));
                            self.col_store_tmp(S2, cols[ci], &si, idx);
                            add_rsp(self.enc, 8);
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
                        self.load_xmm(vv, 14);
                        self.store_elem_si(S2, 0, &si, Src::Xmm(14));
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
                let off = (f.bit_off / 8) as i32;
                if off != 0 {
                    lea(self.enc, S1, &Mem::Off(S1, off));
                }
                self.var_ptr(vv, S2);
                let size = type_size(self.ctx, f.ty) as u32;
                memcpy_regs(self.enc, S1, S2, size);
            } else if matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Slice { .. }) {
                // Slice field: store the 16B {ptr, len} header inline.
                self.var_ptr(rv, S1);
                let off = (f.bit_off / 8) as i32;
                if off != 0 {
                    lea(self.enc, S1, &Mem::Off(S1, off));
                }
                self.load_gpr(vv, S2);
                memcpy_regs(self.enc, S1, S2, 16);
            } else {
                let si = scalar_of(self.ctx, f.ty).unwrap();
                self.var_ptr(rv, S1);
                if si.float {
                    self.load_xmm(vv, 14);
                    self.store_field(S1, f, Src::Xmm(14));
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
        mov_r_imm32z(self.enc, S2, variant);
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
                push_r(self.enc, RCX);
                lea(self.enc, RCX, &Mem::Off(S1, tb));
                let size = type_size(self.ctx, pty) as u32;
                memcpy_regs(self.enc, RCX, S2, size);
                pop_r(self.enc, RCX);
            } else {
                let si = scalar_of(self.ctx, pty).unwrap();
                if si.float {
                    self.load_xmm(vv, 14);
                    self.store_elem_si(S1, tb, &si, Src::Xmm(14));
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
            mov_r_imm32s(self.enc, if self.set.abi == Abi::Win64 { RCX } else { RDI }, 2);
            self.enc.call("__larp_alloc");
            self.var_ptr(sv, S1);
            lea(self.enc, RCX, &Mem::Off(S1, tb));
            memcpy_regs(self.enc, RAX, RCX, 16);
            self.finish_gpr(r, RAX);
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
            push_r(self.enc, RCX);
            lea(self.enc, RCX, &Mem::Off(S1, tb));
            let size = type_size(self.ctx, pty) as u32;
            memcpy_regs(self.enc, S2, RCX, size);
            pop_r(self.enc, RCX);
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
                    lea(self.enc, d, &Mem::Off(RBP, self.home(sv)));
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
                let off = (st.fields[*field as usize].bit_off / 8) as i32;
                self.var_ptr(bv, S1);
                lea(self.enc, d, &Mem::Off(S1, off));
            }
        }
        self.store_gpr(rv, d);
    }
}

fn elem_of_ty(ctx: &Ctx, ty: TypeId) -> TypeId {
    match &ctx.types[ty.0 as usize] {
        TypeInfo::Fixed { elem, .. } | TypeInfo::Slice { elem } | TypeInfo::Soa { elem, .. } | TypeInfo::Aos { elem, .. } => *elem,
        _ => unit_ty(),
    }
}

impl<'a> FnGen<'a> {
    /// Total header+buffer words for an allocation of `n` elements,
    /// computed from the length at `[rsp+8]` into S1 (S2 scratch).
    /// Does not emit the call itself.
    fn alloc_total_words(&mut self, ty: TypeId, ncols: usize, cols: &[ColKind], esize_words: u64) {
        match &self.ctx.types[ty.0 as usize] {
            TypeInfo::Soa { .. } => {
                mov_r_imm32s(self.enc, S1, (1 + ncols) as i32);
                for c in cols {
                    match *c {
                        ColKind::Packed(bits) => {
                            mov_r_m(self.enc, S2, &Mem::Off(RSP, 8));
                            imul_imm(self.enc, S2, S2, bits as i32);
                            alu_r_imm32(self.enc, 0, S2, 63);
                            shift_imm(self.enc, SHR, S2, 6);
                        }
                        ColKind::Slot(_) => {
                            mov_r_m(self.enc, S2, &Mem::Off(RSP, 8));
                        }
                        ColKind::F32 => {
                            mov_r_m(self.enc, S2, &Mem::Off(RSP, 8));
                            alu_r_imm8(self.enc, 0, S2, 1);
                            shift_imm(self.enc, SHR, S2, 1);
                        }
                        ColKind::F64 => {
                            mov_r_m(self.enc, S2, &Mem::Off(RSP, 8));
                        }
                    }
                    alu_rr(self.enc, 0x01, S1, S2);
                }
            }
            TypeInfo::Aos { .. } => {
                mov_r_m(self.enc, S1, &Mem::Off(RSP, 8));
                imul_imm(self.enc, S1, S1, esize_words as i32);
                alu_r_imm32(self.enc, 0, S1, 2);
            }
            TypeInfo::Fixed { .. } => {
                // Raw literal buffer: ceil(len * esize_bytes / 8) words.
                mov_r_m(self.enc, S1, &Mem::Off(RSP, 8));
                if esize_words != 1 {
                    imul_imm(self.enc, S1, S1, esize_words as i32);
                }
                alu_r_imm32(self.enc, 0, S1, 7);
                shift_imm(self.enc, SHR, S1, 3);
            }
            _ => {
                mov_r_imm32s(self.enc, S1, 2);
            }
        }
    }

    fn gen_alloc(&mut self, ty: TypeId, len: ValId, res: Option<ValId>) {
        let r = res.unwrap();
        self.uses_alloc = true;
        sub_rsp(self.enc, 16);
        self.load_gpr(self.val_var(len), S1);
        mov_m_r(self.enc, &Mem::Off(RSP, 8), S1);
        let (ncols, cols, esize_words) = match &self.ctx.types[ty.0 as usize] {
            TypeInfo::Soa { elem, tight, .. } => {
                let cs = soa_columns(self.ctx, *elem, *tight);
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
        mov_rr(self.enc, if self.set.abi == Abi::Win64 { RCX } else { RDI }, S1);
        self.enc.call("__larp_alloc");
        match &self.ctx.types[ty.0 as usize] {
            TypeInfo::Soa { .. } => {
                mov_r_m(self.enc, RCX, &Mem::Off(RSP, 8));
                mov_m_r(self.enc, &Mem::Off(RAX, 0), RCX);
                // running word offset in S1 starts at 1+ncols
                mov_r_imm32s(self.enc, S1, (1 + ncols) as i32);
                for (ci, c) in cols.iter().enumerate() {
                    // column pointer = rax + S1*8
                    lea(self.enc, RCX, &Mem::Idx { base: RAX, index: S1, scale: 8, disp: 0 });
                    mov_m_r(self.enc, &Mem::Off(RAX, ((1 + ci) * 8) as i32), RCX);
                    match *c {
                        ColKind::Packed(bits) => {
                            mov_r_m(self.enc, S2, &Mem::Off(RSP, 8));
                            imul_imm(self.enc, S2, S2, bits as i32);
                            alu_r_imm32(self.enc, 0, S2, 63);
                            shift_imm(self.enc, SHR, S2, 6);
                        }
                        ColKind::Slot(_) | ColKind::F64 => {
                            mov_r_m(self.enc, S2, &Mem::Off(RSP, 8));
                        }
                        ColKind::F32 => {
                            mov_r_m(self.enc, S2, &Mem::Off(RSP, 8));
                            alu_r_imm8(self.enc, 0, S2, 1);
                            shift_imm(self.enc, SHR, S2, 1);
                        }
                    }
                    alu_rr(self.enc, 0x01, S1, S2);
                }
            }
            TypeInfo::Aos { .. } => {
                mov_r_m(self.enc, RCX, &Mem::Off(RSP, 8));
                mov_m_r(self.enc, &Mem::Off(RAX, 0), RCX);
                lea(self.enc, RCX, &Mem::Off(RAX, 16));
                mov_m_r(self.enc, &Mem::Off(RAX, 8), RCX);
            }
            TypeInfo::Fixed { .. } => {
                // Raw literal buffer: no header words to initialise.
            }
            _ => {
                // Slice: {NULL, len}
                mov_r_imm32z(self.enc, RCX, 0);
                mov_m_r(self.enc, &Mem::Off(RAX, 0), RCX);
                mov_r_m(self.enc, RCX, &Mem::Off(RSP, 8));
                mov_m_r(self.enc, &Mem::Off(RAX, 8), RCX);
            }
        }
        add_rsp(self.enc, 16);
        self.finish_gpr(r, RAX);
    }

    fn gen_slice(&mut self, base: ValId, off: Option<ValId>, len: ValId, res: Option<ValId>) {
        let r = res.unwrap();
        self.uses_alloc = true;
        let bv = self.val_var(base);
        let bty = self.var_ty(bv);
        // Spill `len` before computing the data pointer: the offset
        // adjustment below clobbers RCX/RAX, either of which may
        // hold the len operand in a register.
        sub_rsp(self.enc, 16);
        self.load_gpr(self.val_var(len), S2);
        mov_m_r(self.enc, &Mem::Off(RSP, 8), S2);
        match &self.ctx.types[bty.0 as usize] {
            TypeInfo::Fixed { .. } => self.var_ptr(bv, S1),
            TypeInfo::Slice { .. } => {
                self.load_gpr(bv, S1);
                mov_r_m(self.enc, S1, &Mem::Off(S1, 0));
            }
            _ => unreachable!("slice of non-array"),
        }
        if let Some(ov) = off {
            let ety = match &self.ctx.types[bty.0 as usize] {
                TypeInfo::Fixed { elem, .. } | TypeInfo::Slice { elem, .. } => *elem,
                _ => unreachable!("slice of non-array"),
            };
            self.load_gpr(self.val_var(ov), RCX);
            mov_r_imm32s(self.enc, RAX, type_size(self.ctx, ety).max(1) as i32);
            imul_rr(self.enc, RCX, RAX);
            alu_rr(self.enc, 0x01, S1, RCX);
        }
        mov_m_r(self.enc, &Mem::Off(RSP, 0), S1);
        mov_r_imm32s(self.enc, if self.set.abi == Abi::Win64 { RCX } else { RDI }, 2);
        self.enc.call("__larp_alloc");
        mov_r_m(self.enc, RCX, &Mem::Off(RSP, 0));
        mov_m_r(self.enc, &Mem::Off(RAX, 0), RCX);
        mov_r_m(self.enc, RCX, &Mem::Off(RSP, 8));
        mov_m_r(self.enc, &Mem::Off(RAX, 8), RCX);
        add_rsp(self.enc, 16);
        self.finish_gpr(r, RAX);
    }

    fn gen_syscall(&mut self, nr: ValId, args: &[ValId; 6], res: Option<ValId>) {
        if self.set.abi == Abi::Win64 {
            // No user-mode syscall convention on Windows: trap rather
            // than silently invoke the wrong gates.
            self.enc.e1(0x0F);
            self.enc.e1(0x0B); // ud2
            return;
        }
        // Stage all seven operands on the stack first: loading a
        // target register could clobber a later operand's home.
        sub_rsp(self.enc, 56);
        self.load_gpr(self.val_var(nr), S1);
        mov_m_r(self.enc, &Mem::Off(RSP, 0), S1);
        for (k, a) in args.iter().enumerate() {
            self.load_gpr(self.val_var(*a), S1);
            mov_m_r(self.enc, &Mem::Off(RSP, (8 * (k + 1)) as i32), S1);
        }
        // SysV syscall: rax=nr, rdi/rsi/rdx/r10/r8/r9=args; the
        // instruction itself clobbers rcx and r11 (both in the
        // caller-saved set regalloc already avoids across the point).
        mov_r_m(self.enc, RAX, &Mem::Off(RSP, 0));
        mov_r_m(self.enc, RDI, &Mem::Off(RSP, 8));
        mov_r_m(self.enc, RSI, &Mem::Off(RSP, 16));
        mov_r_m(self.enc, RDX, &Mem::Off(RSP, 24));
        mov_r_m(self.enc, R10, &Mem::Off(RSP, 32));
        mov_r_m(self.enc, R8, &Mem::Off(RSP, 40));
        mov_r_m(self.enc, R9, &Mem::Off(RSP, 48));
        self.enc.e1(0x0F);
        self.enc.e1(0x05); // syscall
        add_rsp(self.enc, 56);
        if let Some(r) = res {
            self.finish_gpr(r, RAX);
        }
    }

    fn gen_call(&mut self, target: u32, args: &[ValId], res: Option<ValId>) {
        let tinfo = &self.module.entries[target as usize];
        let sret2 = ret_is_agg(self.ctx, tinfo.ret);
        let locs2 = build_arg_locs(self.ctx, &tinfo.params, sret2, self.set.abi);
        let off = if sret2 { 1 } else { 0 };
        let stack_args = locs2.iter().filter(|l| matches!(l, ArgLoc::Stack(_))).count();
        // Win64: [rsp+0..32) is shadow space; stack args start at +32 and
        // materialisation temps above them. SysV: stack args at +0.
        let shadow: i32 = if self.set.abi == Abi::Win64 { 32 } else { 0 };
        let temps_base = shadow + (stack_args * 8) as i32;
        // Phase 1: materialise each argument into its temp slot.
        for (j, _loc) in locs2.iter().enumerate() {
            if j == 0 && sret2 {
                continue;
            }
            let p = &tinfo.params[j - off];
            let av = self.val_var(args[j - off]);
            let slot = Mem::Off(RSP, temps_base + (j * 8) as i32);
            if is_block_ty(self.ctx, p.ty) {
                self.var_ptr(av, S1);
                mov_m_r(self.enc, &slot, S1);
            } else if scalar_of(self.ctx, p.ty).map_or(false, |s| s.float) && p.mode != Mode::Mut {
                self.load_xmm(av, 14);
                movsd_store(self.enc, &slot, 14);
            } else {
                self.load_gpr(av, S1);
                mov_m_r(self.enc, &slot, S1);
            }
        }
        // Phase 2: temps -> real locations.
        for (j, loc) in locs2.iter().enumerate() {
            let temp = Mem::Off(RSP, temps_base + (j * 8) as i32);
            match *loc {
                ArgLoc::Gpr(r) if r == S1 || r == S2 => {
                    if j == 0 && sret2 {
                        lea(self.enc, r, &Mem::Off(RBP, self.sret_disp));
                    } else {
                        mov_r_m(self.enc, S2, &temp);
                        mov_r_m(self.enc, r, &Mem::Off(S2, 0));
                    }
                }
                ArgLoc::Gpr(r) => {
                    if j == 0 && sret2 {
                        lea(self.enc, r, &Mem::Off(RBP, self.sret_disp));
                    } else {
                        mov_r_m(self.enc, r, &temp);
                    }
                }
                ArgLoc::Xmm(r) => {
                    movsd_load(self.enc, r, &temp);
                }
                ArgLoc::Stack(si) => {
                    mov_r_m(self.enc, S1, &temp);
                    mov_m_r(self.enc, &Mem::Off(RSP, shadow + 8 * si as i32), S1);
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
                lea(self.enc, S1, &Mem::Off(RBP, self.sret_disp));
                self.var_ptr(rv, S2);
                memcpy_regs(self.enc, S2, S1, size);
            } else if scalar_of(self.ctx, rty).map_or(false, |s| s.float) {
                self.finish_xmm(r, 0);
            } else {
                self.finish_gpr(r, RAX);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SSE2 vectorization of unit-stride float SoA `for` loops (M3)
// ---------------------------------------------------------------------------

/// A loop-invariant SoA base for packed-loop codegen: a slot (whose
/// home is reloaded on vector-loop entry) or a dominating Alloc value
/// (a `(soa n T)` local) whose home holds the header pointer.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum BaseSrc {
    Slot(u32),
    Val(ValId),
}

#[derive(Clone)]
pub(crate) enum VExpr {
    Field { base: BaseSrc, col: usize },
    Scalar { base: BaseSrc },
    InvSlot(u32),
    InvVal(ValId),
    ConstF(f64),
    /// `(as ivar f32)` induction cast: lanes are ivar+0..lanes as f32.
    /// Only planned for bits==32; entry guards bound <= i32::MAX.
    IvarCast { slot: u32 },
    /// `(as (and (as ivar T) mask) f32)`: lanes are
    /// (ivar+lane) & mask as f32. bits==32 only, mask < 2^31; the
    /// ivar_cast entry guard (bound <= i32::MAX) keeps every lane
    /// non-negative so the signed pandd/cvtdq2ps matches scalar.
    AndCast { slot: u32, mask: u32 },
    Alu { op: AluOp, l: Box<VExpr>, r: Box<VExpr> },
}

#[derive(Clone)]
pub(crate) struct VGroup {
    pub(crate) dest_base: BaseSrc,
    pub(crate) dest_col: usize,
    pub(crate) expr: VExpr,
}

/// Loop-invariant scalar leaf identity (for broadcast pinning).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum InvKey {
    Slot(u32),
    Val(ValId),
}

#[derive(Clone)]
pub(crate) struct SimdPlan {
    pub(crate) ivar_slot: u32,
    pub(crate) bound: ValId,
    pub(crate) lanes: u32,
    pub(crate) bits: u32,
    pub(crate) end_block: usize,
    pub(crate) groups: Vec<VGroup>,
    /// True when any group evaluates an ivar->f32 cast (needs the
    /// bound <= i32::MAX entry guard for cvtdq2ps signed lanes).
    pub(crate) ivar_cast: bool,
    /// 256-bit AVX2 form (lanes doubled); only with `--avx2` and
    /// never for ivar-cast plans. Default build stays SSE2.
    pub(crate) wide: bool,
    /// Pin requests (resolved against register allocation in
    /// gen_simd_entry: a pin may only use a callee-saved register
    /// that holds no live variable, else the request falls back to
    /// the legacy reload path).
    pub(crate) pin_cols: Vec<(BaseSrc, usize)>,
    pub(crate) inv_pin_keys: Vec<InvKey>,
}

fn vexpr_has_ivarcast(e: &VExpr) -> bool {
    match e {
        VExpr::IvarCast { .. } | VExpr::AndCast { .. } => true,
        VExpr::Alu { l, r, .. } => vexpr_has_ivarcast(l) || vexpr_has_ivarcast(r),
        _ => false,
    }
}

pub(crate) fn detect_simd(ctx: &Ctx, ir: &IrFn, wide: bool) -> std::collections::HashMap<usize, SimdPlan> {
    let mut out: std::collections::HashMap<usize, SimdPlan> = std::collections::HashMap::new();
    // def[v] = (block, op index)
    let mut def: Vec<Option<(usize, usize)>> = vec![None; ir.vals.len()];
    for (bi, b) in ir.blocks.iter().enumerate() {
        for (ii, ins) in b.ops.iter().enumerate() {
            if let Some(r) = ins.res {
                if (r.0 as usize) < def.len() {
                    def[r.0 as usize] = Some((bi, ii));
                }
            }
        }
    }
    let defop = |v: ValId| -> Option<&Op> {
        def.get(v.0 as usize).copied().flatten().map(|(b, i)| &ir.blocks[b].ops[i].op)
    };
    let defblock = |v: ValId| -> Option<usize> { def.get(v.0 as usize).copied().flatten().map(|(b, _)| b) };
    let load_slot_of = |v: ValId| -> Option<u32> {
        match defop(v) {
            Some(Op::Load(s)) => Some(*s),
            _ => None,
        }
    };
    let mut pr: Vec<Vec<usize>> = vec![Vec::new(); ir.blocks.len()];
    for b in 0..ir.blocks.len() {
        for s in succs_of(ir, b) {
            if s < pr.len() {
                pr[s].push(b);
            }
        }
    }
    for (h, hb) in ir.blocks.iter().enumerate() {
        let Some(Term::Br { cond, t: body, f: end }) = &hb.term else { continue };
        let (body, end) = (*body, *end);
        if body >= ir.blocks.len() || pr[body].len() != 1 || pr[body][0] != h {
            continue;
        }
        // Header: cmp(lt, Load(ivar), bound)
        let Some(Op::Cmp { op: CmpOp::Lt, a: ca, b: bound }) = defop(*cond) else { continue };
        let (ca, bound) = (*ca, *bound);
        let Some(ivar_slot) = load_slot_of(ca) else { continue };
        // Body must jump back to header.
        if !matches!(&ir.blocks[body].term, Some(Term::Jmp(t)) if *t == h) {
            continue;
        }
        let Some(plan) = plan_body(ctx, ir, body, h, end, ivar_slot, bound, &defop, &defblock, &load_slot_of, wide) else {
            continue;
        };
        out.insert(body, plan);
    }
    out
}

fn succs_of(ir: &IrFn, b: usize) -> Vec<usize> {
    match &ir.blocks[b].term {
        Some(Term::Jmp(x)) => vec![*x],
        Some(Term::Br { t, f, .. }) => vec![*t, *f],
        Some(Term::JumpTable { targets, default, .. }) => {
            let mut v = targets.clone();
            v.push(*default);
            v
        }
        _ => Vec::new(),
    }
}

fn plan_body<'x>(
    ctx: &Ctx,
    ir: &IrFn,
    body: usize,
    header: usize,
    end: usize,
    ivar_slot: u32,
    bound: ValId,
    defop: &dyn Fn(ValId) -> Option<&'x Op>,
    defblock: &dyn Fn(ValId) -> Option<usize>,
    load_slot_of: &dyn Fn(ValId) -> Option<u32>,
    wide: bool,
) -> Option<SimdPlan> {
    let ops = &ir.blocks[body].ops;
    let is_tmp_slot = |s: u32| -> bool {
        ir.slots
            .get(s as usize)
            .map_or(false, |sl| ctx.sym_name(sl.name).starts_with("_tmp"))
    };
    // Find the increment: Store(ivar, AddW(Load(ivar), ConstI(1))).
    let mut incr_idx: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut found_incr = false;
    for (ii, ins) in ops.iter().enumerate() {
        let Op::Store(s, v) = &ins.op else { continue };
        if *s != ivar_slot {
            continue;
        }
        let Some(Op::Alu { op: AluOp::AddW, a, b }) = defop(*v) else { continue };
        let (a, b, v) = (*a, *b, *v);
        if load_slot_of(a) != Some(ivar_slot) {
            continue;
        }
        let one_ok = matches!(defop(b), Some(Op::ConstI(1)));
        if !one_ok {
            continue;
        }
        // Mark store/add/load/const instruction indices.
        for (bj, i2) in ops.iter().enumerate() {
            let _ = bj;
            let _ = i2;
        }
        let mark_res = |r: ValId, incr: &mut std::collections::HashSet<usize>| {
            for (i3, ins3) in ops.iter().enumerate() {
                if ins3.res == Some(r) {
                    incr.insert(i3);
                }
            }
        };
        mark_res(v, &mut incr_idx);
        mark_res(a, &mut incr_idx);
        mark_res(b, &mut incr_idx);
        incr_idx.insert(ii);
        found_incr = true;
    }
    if !found_incr {
        return None;
    }
    // Tmp-slot relays: slot -> stored value (single store, tmp slots only).
    let mut relay: std::collections::HashMap<u32, ValId> = std::collections::HashMap::new();
    let mut relay_bad: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut stored_var_slots: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for (ii, ins) in ops.iter().enumerate() {
        if incr_idx.contains(&ii) {
            continue;
        }
        if let Op::Store(s, v) = &ins.op {
            if is_tmp_slot(*s) {
                if relay.contains_key(s) {
                    relay_bad.insert(*s);
                } else {
                    relay.insert(*s, *v);
                }
            } else {
                stored_var_slots.insert(*s);
            }
        }
    }
    let resolve = |mut v: ValId| -> ValId {
        for _ in 0..8 {
            match defop(v) {
                Some(Op::Load(s)) if *s != ivar_slot && !relay_bad.contains(s) => {
                    match relay.get(s) {
                        Some(x) => v = *x,
                        None => break,
                    }
                }
                _ => break,
            }
        }
        v
    };
    let is_idx = |v: ValId| -> bool { load_slot_of(resolve(v)) == Some(ivar_slot) || load_slot_of(v) == Some(ivar_slot) };
    // Loop-invariant SoA base: a slot load, or a dominating Alloc
    // (`(soa n T)` local) whose home holds the header pointer.
    // Allocations in the header/body re-run per pass and are rejected.
    let base_src_of = |v: ValId| -> Option<BaseSrc> {
        if let Some(s) = load_slot_of(v) {
            return Some(BaseSrc::Slot(s));
        }
        if matches!(defop(v), Some(Op::Alloc { .. })) {
            if let Some(db) = defblock(v) {
                if db != body && db != header {
                    return Some(BaseSrc::Val(v));
                }
            }
        }
        None
    };
    // elem_loads[res] = base val (Load of SoA slot)
    let mut elem_loads: std::collections::HashMap<ValId, ValId> = std::collections::HashMap::new();
    let mut field_obj_used: std::collections::HashSet<ValId> = std::collections::HashSet::new();
    let mut fieldst_obj_used: std::collections::HashSet<ValId> = std::collections::HashSet::new();
    let mut field_loads: std::collections::HashMap<ValId, (ValId, u32, usize)> = std::collections::HashMap::new();
    let mut alu_defs: std::collections::HashMap<ValId, (AluOp, ValId, ValId)> = std::collections::HashMap::new();
    // ivar -> f32 casts usable as packed induction values.
    let mut cast_defs: std::collections::HashSet<ValId> = std::collections::HashSet::new();
    let mut andcast_defs: std::collections::HashMap<ValId, u32> = std::collections::HashMap::new();
    let mut chains: std::collections::HashMap<ValId, (ValId, Vec<(u32, ValId)>)> = std::collections::HashMap::new();
    let mut groups_raw: Vec<(ValId, Vec<(u32, ValId)>)> = Vec::new(); // (dest base val, [(field|u32::MAX, exprval)])
    let mut leaf_bits: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let soa_of_base = |base: ValId| -> Option<(usize, TypeId, bool)> {
        // returns (col count not needed) elem ty + tight via base val type
        let bty = ir.vals.get(base.0 as usize).copied()?;
        match &ctx.types[bty.0 as usize] {
            TypeInfo::Soa { elem, tight, .. } => Some((0, *elem, *tight)),
            _ => None,
        }
    };
    let chase_c = |mut v: ValId| -> ValId {
        for _ in 0..4 {
            match defop(v) {
                Some(Op::Copy(x)) => v = *x,
                _ => break,
            }
        }
        v
    };
    let is_ivar_val = |v: ValId| -> bool {
        let v = chase_c(resolve(v));
        let v = match defop(v) {
            Some(Op::Cast { a, .. }) => chase_c(*a),
            _ => v,
        };
        load_slot_of(resolve(v)) == Some(ivar_slot)
    };
    let const_mask = |v: ValId| -> Option<u32> {
        let v = chase_c(resolve(v));
        let k = match defop(v) {
            Some(Op::ConstI(k)) => *k,
            Some(Op::Cast { a, .. }) => match defop(chase_c(resolve(*a))) {
                Some(Op::ConstI(k)) => *k,
                _ => return None,
            },
            _ => return None,
        };
        if (0..(1i64 << 31)).contains(&k) {
            Some(k as u32)
        } else {
            None
        }
    };
    for (ii, ins) in ops.iter().enumerate() {
        if incr_idx.contains(&ii) {
            continue;
        }
        match &ins.op {
            Op::Load(_) | Op::ConstI(_) | Op::ConstF(_) | Op::ConstBool(_) => {}
            Op::Store(s, _) => {
                if !is_tmp_slot(*s) {
                    return None; // stray local store (accumulator etc.)
                }
            }
            Op::IndexLd { base, idx, len } => {
                if len.is_some() || !is_idx(*idx) {
                    return None;
                }
                let base_r = resolve(*base);
                base_src_of(base_r)?;
                let (_, elem, tight) = soa_of_base(base_r)?;
                let _ = tight;
                let r = ins.res?;
                let rty = ir.vals[r.0 as usize];
                if scalar_of(ctx, rty).map_or(false, |s| s.float) {
                    leaf_bits.insert(scalar_of(ctx, rty).unwrap().bits);
                } else if struct_info(ctx, elem).is_none() {
                    return None;
                }
                elem_loads.insert(r, base_r);
            }
            Op::ColLd { base, idx, len, col } => {
                // M8 projected load: IndexLd+FieldLd fused at IR level.
                if len.is_some() || !is_idx(*idx) {
                    return None;
                }
                let base_r = resolve(*base);
                base_src_of(base_r)?;
                let (_, elem, tight) = soa_of_base(base_r)?;
                let st = struct_info(ctx, elem)?.clone();
                let (fidx, f) = st.fields.iter().enumerate().filter(|(_, x)| !x.pad).nth(*col as usize)?;
                let si = scalar_of(ctx, f.ty)?;
                if !si.float {
                    return None;
                }
                let cols = soa_columns(ctx, elem, tight);
                match cols.get(*col as usize) {
                    Some(ColKind::F32) if si.bits == 32 => {}
                    Some(ColKind::F64) if si.bits == 64 => {}
                    _ => return None,
                }
                leaf_bits.insert(si.bits);
                field_loads.insert(ins.res?, (base_r, fidx as u32, *col as usize));
            }
            Op::FieldLd { obj, field } => {
                let obj_r = resolve(*obj);
                field_obj_used.insert(obj_r);
                let base = *elem_loads.get(&obj_r)?;
                let bty = ir.vals[base.0 as usize];
                let (elem, tight) = match &ctx.types[bty.0 as usize] {
                    TypeInfo::Soa { elem, tight, .. } => (*elem, *tight),
                    _ => return None,
                };
                let st = struct_info(ctx, elem)?.clone();
                let f = st.fields.get(*field as usize)?.clone();
                if f.pad {
                    return None;
                }
                let si = scalar_of(ctx, f.ty)?;
                if !si.float {
                    return None;
                }
                let col = st.fields.iter().filter(|x| !x.pad).position(|x| x.name == f.name)?;
                // verify float column kind
                let cols = soa_columns(ctx, elem, tight);
                match cols.get(col) {
                    Some(ColKind::F32) if si.bits == 32 => {}
                    Some(ColKind::F64) if si.bits == 64 => {}
                    _ => return None,
                }
                leaf_bits.insert(si.bits);
                field_loads.insert(ins.res?, (base, *field, col));
            }
            Op::Alu { op, a, b } => {
                // Int `(and (as ivar T) mask)` feeding an AndCast
                // leaf below: classified here, consumed by the leaf.
                if *op == AluOp::And
                    && ((is_ivar_val(*a) && const_mask(*b).is_some())
                        || (is_ivar_val(*b) && const_mask(*a).is_some()))
                {
                    continue;
                }
                let r = ins.res?;
                let rty = ir.vals[r.0 as usize];
                let si = scalar_of(ctx, rty)?;
                if !si.float || !matches!(op, AluOp::Add | AluOp::Sub | AluOp::Mul) {
                    return None;
                }
                leaf_bits.insert(si.bits);
                alu_defs.insert(r, (*op, resolve(*a), resolve(*b)));
            }
            Op::FieldSt { obj, field, val } => {
                let obj_r = resolve(*obj);
                fieldst_obj_used.insert(obj_r);
                let (root_base, mut fields) = if let Some(b) = elem_loads.get(&obj_r) {
                    (*b, Vec::new())
                } else if let Some((b, fs)) = chains.get(&obj_r) {
                    (*b, fs.clone())
                } else {
                    return None;
                };
                fields.push((*field, resolve(*val)));
                chains.insert(ins.res?, (root_base, fields));
            }
            Op::IndexSt { base, idx, len, val } => {
                if len.is_some() || !is_idx(*idx) {
                    return None;
                }
                let base_r = resolve(*base);
                let dest_base = base_src_of(base_r)?;
                let val_r = resolve(*val);
                if let Some((root_base, fields)) = chains.get(&val_r).cloned() {
                    if base_src_of(root_base) != Some(dest_base) {
                        return None;
                    }
                    groups_raw.push((base_r, fields));
                } else {
                    // scalar SoA element store
                    let (_, elem, tight) = soa_of_base(base_r)?;
                    let si = scalar_of(ctx, elem)?;
                    if !si.float {
                        return None;
                    }
                    let cols = soa_columns(ctx, elem, tight);
                    if !matches!(cols.first(), Some(ColKind::F32) | Some(ColKind::F64)) {
                        return None;
                    }
                    leaf_bits.insert(si.bits);
                    groups_raw.push((base_r, vec![(u32::MAX, val_r)]));
                }
            }
            Op::ColSt { base, idx, len, col, val } => {
                // M8 projected store: FieldSt+IndexSt fused at IR level.
                if len.is_some() || !is_idx(*idx) {
                    return None;
                }
                let base_r = resolve(*base);
                base_src_of(base_r)?;
                let (_, elem, tight) = soa_of_base(base_r)?;
                let st = struct_info(ctx, elem)?.clone();
                let (fidx, f) = st.fields.iter().enumerate().filter(|(_, x)| !x.pad).nth(*col as usize)?;
                let si = scalar_of(ctx, f.ty)?;
                if !si.float {
                    return None;
                }
                let cols = soa_columns(ctx, elem, tight);
                match cols.get(*col as usize) {
                    Some(ColKind::F32) if si.bits == 32 => {}
                    Some(ColKind::F64) if si.bits == 64 => {}
                    _ => return None,
                }
                leaf_bits.insert(si.bits);
                groups_raw.push((base_r, vec![(fidx as u32, resolve(*val))]));
            }
            Op::Cast { a, to } => {
                // Only ivar -> f32 (packed induction); anything else,
                // including f64 casts, keeps the loop scalar.
                let r = ins.res?;
                let si = scalar_of(ctx, *to)?;
                if !si.float {
                    // Int casts are only classified when they feed
                    // an AndCast leaf: ivar widening `(as i i64)` or
                    // a mask constant `(as 1023 i64)`. The value is
                    // consumed through the AndCast leaf, so there is
                    // nothing to record here.
                    let mut av0 = *a;
                    for _ in 0..8 {
                        match defop(av0) {
                            Some(Op::Copy(x)) => av0 = *x,
                            _ => break,
                        }
                    }
                    let ok = load_slot_of(resolve(av0)) == Some(ivar_slot)
                        || matches!(defop(resolve(av0)), Some(Op::ConstI(_)));
                    if !ok {
                        return None;
                    }
                    continue;
                }
                if si.bits != 32 {
                    return None;
                }
                let mut av = *a;
                for _ in 0..8 {
                    match defop(av) {
                        Some(Op::Copy(x)) => av = *x,
                        _ => break,
                    }
                }
                if load_slot_of(resolve(av)) == Some(ivar_slot) {
                    leaf_bits.insert(32);
                    cast_defs.insert(r);
                } else {
                // (and (as ivar T) mask) -> f32: masked induction
                // (e.g. bench_step's `(and i 1023)` init pattern).
                let mask = match defop(resolve(av))? {
                    Op::Alu { op: AluOp::And, a, b } => {
                        if is_ivar_val(*a) {
                            const_mask(*b)
                        } else if is_ivar_val(*b) {
                            const_mask(*a)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }?;
                leaf_bits.insert(32);
                andcast_defs.insert(r, mask);
                }
            }
            _ => return None,
        }
    }
    if leaf_bits.len() != 1 {
        return None;
    }
    let bits = *leaf_bits.iter().next().unwrap();
    if bits != 32 && bits != 64 {
        return None;
    }
    // Build expressions.
    let mut used_alu: std::collections::HashSet<ValId> = std::collections::HashSet::new();
    let mut used_field: std::collections::HashSet<ValId> = std::collections::HashSet::new();
    let mut used_scalar: std::collections::HashSet<ValId> = std::collections::HashSet::new();
    let mut used_roots: std::collections::HashSet<ValId> = std::collections::HashSet::new();
    fn expr_of<'x>(
        ctx: &Ctx,
        ir: &IrFn,
        body: usize,
        ivar_slot: u32,
        bits: u32,
        v0: ValId,
        defop: &dyn Fn(ValId) -> Option<&'x Op>,
        defblock: &dyn Fn(ValId) -> Option<usize>,
        load_slot_of: &dyn Fn(ValId) -> Option<u32>,
        base_src_of: &dyn Fn(ValId) -> Option<BaseSrc>,
        field_loads: &std::collections::HashMap<ValId, (ValId, u32, usize)>,
        elem_loads: &std::collections::HashMap<ValId, ValId>,
        alu_defs: &std::collections::HashMap<ValId, (AluOp, ValId, ValId)>,
        cast_defs: &std::collections::HashSet<ValId>,
        andcast_defs: &std::collections::HashMap<ValId, u32>,
        stored_var_slots: &std::collections::HashSet<u32>,
        used_alu: &mut std::collections::HashSet<ValId>,
        used_field: &mut std::collections::HashSet<ValId>,
        used_scalar: &mut std::collections::HashSet<ValId>,
        depth: u32,
    ) -> Option<VExpr> {
        if depth > 16 {
            return None;
        }
        let v = v0;
        if cast_defs.contains(&v) {
            return Some(VExpr::IvarCast { slot: ivar_slot });
        }
        if let Some(mask) = andcast_defs.get(&v) {
            return Some(VExpr::AndCast { slot: ivar_slot, mask: *mask });
        }
        if let Some((base, _f, col)) = field_loads.get(&v) {
            used_field.insert(v);
            let bs = base_src_of(*base)?;
            return Some(VExpr::Field { base: bs, col: *col });
        }
        if elem_loads.contains_key(&v) {
            // Scalar float element load.
            let rty = ir.vals[v.0 as usize];
            if scalar_of(ctx, rty).map_or(false, |s| s.float && s.bits == bits) {
                used_scalar.insert(v);
                let bs = base_src_of(elem_loads[&v])?;
                return Some(VExpr::Scalar { base: bs });
            }
            return None;
        }
        if let Some((op, a, b)) = alu_defs.get(&v).cloned() {
            used_alu.insert(v);
            let l = expr_of(ctx, ir, body, ivar_slot, bits, a, defop, defblock, load_slot_of, base_src_of, field_loads, elem_loads, alu_defs, cast_defs, andcast_defs, stored_var_slots, used_alu, used_field, used_scalar, depth + 1)?;
            let r = expr_of(ctx, ir, body, ivar_slot, bits, b, defop, defblock, load_slot_of, base_src_of, field_loads, elem_loads, alu_defs, cast_defs, andcast_defs, stored_var_slots, used_alu, used_field, used_scalar, depth + 1)?;
            return Some(VExpr::Alu { op, l: Box::new(l), r: Box::new(r) });
        }
        match defop(v)? {
            Op::ConstF(f) => Some(VExpr::ConstF(*f)),
            Op::ConstI(x) if (*x == 0 || x.abs() < (1i64 << 53)) && scalar_of(ctx, ir.vals[v.0 as usize]).map_or(false, |s| s.float) => {
                Some(VExpr::ConstF(*x as f64))
            }
            Op::Load(s) => {
                if *s == ivar_slot || stored_var_slots.contains(s) {
                    return None;
                }
                Some(VExpr::InvSlot(*s))
            }
            Op::Copy(a) => expr_of(ctx, ir, body, ivar_slot, bits, *a, defop, defblock, load_slot_of, base_src_of, field_loads, elem_loads, alu_defs, cast_defs, andcast_defs, stored_var_slots, used_alu, used_field, used_scalar, depth + 1),
            _ => {
                if defblock(v).map_or(false, |b| b != body) {
                    Some(VExpr::InvVal(v))
                } else {
                    None
                }
            }
        }
    }
    let mut groups: Vec<VGroup> = Vec::new();
    let mut dest_seen: std::collections::HashSet<(BaseSrc, u32)> = std::collections::HashSet::new();
    for (dest_base, fields) in &groups_raw {
        let dest_base_src = base_src_of(resolve(*dest_base))?;
        // Dedup fields, last wins.
        let mut dedup: Vec<(u32, ValId)> = Vec::new();
        for (f, v) in fields {
            if let Some(e) = dedup.iter_mut().find(|(x, _)| x == f) {
                e.1 = *v;
            } else {
                dedup.push((*f, *v));
            }
        }
        for (field, exprval) in dedup {
            if !dest_seen.insert((dest_base_src, field)) {
                return None;
            }
            let col = if field == u32::MAX {
                0
            } else {
                let bty = ir.vals[dest_base.0 as usize];
                let elem = match &ctx.types[bty.0 as usize] {
                    TypeInfo::Soa { elem, .. } => *elem,
                    _ => return None,
                };
                let st = struct_info(ctx, elem)?;
                let f = st.fields.get(field as usize)?;
                st.fields.iter().filter(|x| !x.pad).position(|x| x.name == f.name)?
            };
            let e = expr_of(ctx, ir, body, ivar_slot, bits, exprval, defop, defblock, load_slot_of, &base_src_of, &field_loads, &elem_loads, &alu_defs, &cast_defs, &andcast_defs, &stored_var_slots, &mut used_alu, &mut used_field, &mut used_scalar, 0)?;
            groups.push(VGroup { dest_base: dest_base_src, dest_col: col, expr: e });
        }
        // Mark chain roots: find chains whose root matches any of these dest stores.
        for (cres, (root, _)) in &chains {
            let _ = cres;
            used_roots.insert(*root);
        }
        let _ = used_roots;
    }
    // Completeness: every alu/field/scalar load must be consumed.
    if used_alu.len() != alu_defs.len() || used_field.len() != field_loads.len() {
        return None;
    }
    for (r, _) in &elem_loads {
        let rty = ir.vals[r.0 as usize];
        if scalar_of(ctx, rty).map_or(false, |s| s.float) {
            if !used_scalar.contains(r) {
                return None;
            }
        } else if !field_obj_used.contains(r) && !fieldst_obj_used.contains(r) {
            // Struct element load consumed by neither a field read nor a
            // field-store relay: the plan would drop a live IndexLd.
            return None;
        }
    }
    if groups.is_empty() {
        return None;
    }
    let ivar_cast = groups.iter().any(|g| vexpr_has_ivarcast(&g.expr));
    // Register pins for the vector cycle (see gen_simd_entry): the
    // induction variable, distinct column pointers, the bound, and
    // up to two invariant broadcasts stay in callee-saved registers
    // (pushed/popped around the loop) instead of being reloaded
    // from homes per leaf per iteration.
    fn collect_col_pins(e: &VExpr, out: &mut Vec<(BaseSrc, usize)>) {
        match e {
            VExpr::Field { base, col } => {
                let k = (*base, *col);
                if !out.contains(&k) {
                    out.push(k);
                }
            }
            VExpr::Scalar { base } => {
                let k = (*base, 0);
                if !out.contains(&k) {
                    out.push(k);
                }
            }
            VExpr::Alu { l, r, .. } => {
                collect_col_pins(l, out);
                collect_col_pins(r, out);
            }
            _ => {}
        }
    }
    fn collect_inv_pins(e: &VExpr, out: &mut Vec<InvKey>) {
        match e {
            VExpr::InvSlot(s) => {
                let k = InvKey::Slot(*s);
                if !out.contains(&k) {
                    out.push(k);
                }
            }
            VExpr::InvVal(v) => {
                let k = InvKey::Val(*v);
                if !out.contains(&k) {
                    out.push(k);
                }
            }
            VExpr::Alu { l, r, .. } => {
                collect_inv_pins(l, out);
                collect_inv_pins(r, out);
            }
            _ => {}
        }
    }
    let mut col_keys: Vec<(BaseSrc, usize)> = Vec::new();
    let mut inv_keys: Vec<InvKey> = Vec::new();
    for g in &groups {
        collect_col_pins(&g.expr, &mut col_keys);
        collect_inv_pins(&g.expr, &mut inv_keys);
        let dk = (g.dest_base, g.dest_col);
        if !col_keys.contains(&dk) {
            col_keys.push(dk);
        }
    }
    inv_keys.truncate(2); // xmm12, xmm13 broadcast-pin candidates
    // IvarCast builds its 4-lane pattern with 128-bit shuffles; keep
    // those plans narrow even under --avx2.
    let wide = wide && !ivar_cast;
    Some(SimdPlan {
        ivar_slot,
        bound,
        lanes: if wide { 256 / bits } else { 128 / bits },
        bits,
        end_block: end,
        groups,
        ivar_cast,
        wide,
        pin_cols: col_keys,
        inv_pin_keys: inv_keys,
    })
}

impl<'a> FnGen<'a> {
    fn simd_colptr(&mut self, base: BaseSrc, col: usize) {
        // Slot bases are loaded fresh here (body-local Load results
        // would be uninitialized on vector-loop entry); Val bases are
        // dominating Allocs whose homes hold the header pointer.
        match base {
            BaseSrc::Slot(s) => self.load_gpr(self.slot_var(s), S1),
            BaseSrc::Val(v) => self.load_gpr(self.val_var(v), S1),
        }
        mov_r_m(self.enc, S2, &Mem::Off(S1, (8 + 8 * col) as i32));
    }

    // RCX is the packed index register. It is allocatable, so the
    // vector-cycle wrapper in gen_simd_entry preserves it once around
    // the whole cycle; these helpers may clobber it freely (each one
    // reloads ivar into RCX itself).
    /// Column-pointer base register for a packed leaf: the plan's
    /// pinned register when available, else the legacy S2 load.
    fn simd_base_reg(&mut self, plan: &SimdPlan, base: BaseSrc, col: usize) -> u8 {
        let _ = plan;
        match self.simd_pins.iter().find(|(b, c, _)| *b == base && *c == col) {
            Some((_, _, r)) => *r,
            None => {
                self.simd_colptr(base, col);
                S2
            }
        }
    }

    fn simd_index_rcx(&mut self, plan: &SimdPlan) {
        match self.simd_ivar_reg {
            Some(ir) => mov_rr(self.enc, RCX, ir),
            None => self.load_gpr(self.slot_var(plan.ivar_slot), RCX),
        }
    }

    fn simd_load_packed(&mut self, dst: u8, base: BaseSrc, col: usize, plan: &SimdPlan) {
        let bits = plan.bits;
        let base_reg = self.simd_base_reg(plan, base, col);
        self.simd_index_rcx(plan);
        let m = Mem::Idx { base: base_reg, index: RCX, scale: (bits / 8) as u8, disp: 0 };
        if plan.wide {
            vex_op(self.enc, if bits == 32 { 0 } else { 1 }, 0x10, dst, None, &m);
        } else if bits == 32 {
            sse_op(self.enc, 0, 0x10, dst, &m, false); // movups (packed)
        } else {
            sse_op(self.enc, 0x66, 0x10, dst, &m, false); // movupd
        }
    }

    fn simd_store_packed(&mut self, src: u8, base: BaseSrc, col: usize, plan: &SimdPlan) {
        let bits = plan.bits;
        let base_reg = self.simd_base_reg(plan, base, col);
        self.simd_index_rcx(plan);
        let m = Mem::Idx { base: base_reg, index: RCX, scale: (bits / 8) as u8, disp: 0 };
        if plan.wide {
            vex_op(self.enc, if bits == 32 { 0 } else { 1 }, 0x11, src, None, &m);
        } else if bits == 32 {
            sse_op(self.enc, 0, 0x11, src, &m, false); // movups
        } else {
            sse_op(self.enc, 0x66, 0x11, src, &m, false); // movupd
        }
    }

    fn simd_broadcast(&mut self, dst: u8, bits: u32, wide: bool) {
        if wide {
            // vbroadcastss/sd ymm_dst, xmm_dst (in place).
            vex_broadcast(self.enc, if bits == 32 { 0x18 } else { 0x19 }, dst, dst);
        } else if bits == 32 {
            sse_op(self.enc, 0, 0xC6, dst, &Mem::Reg(dst), false); // shufps (no prefix form)
            self.enc.e1(0); // shufps imm8 = 0
        } else {
            sse_op(self.enc, 0x66, 0x14, dst, &Mem::Reg(dst), false); // unpcklpd
        }
    }

    fn simd_expr(&mut self, e: &VExpr, dst: u8, tmp: u8, plan: &SimdPlan) {
        match e {
            VExpr::Field { base, col } => {
                self.simd_load_packed(dst, *base, *col, plan);
            }
            VExpr::Scalar { base } => {
                self.simd_load_packed(dst, *base, 0, plan);
            }
            VExpr::InvSlot(s) => {
                if let Some((_, r)) = self.simd_inv_pins.iter().find(|(k, _)| *k == InvKey::Slot(*s)) {
                    let r = *r;
                    if plan.wide {
                        vex_op(self.enc, if plan.bits == 32 { 0 } else { 1 }, 0x10, dst, None, &Mem::Reg(r));
                    } else {
                        sse_op(self.enc, 0, 0x10, dst, &Mem::Reg(r), false); // movups dst, pin
                    }
                } else {
                    self.load_xmm(self.slot_var(*s), dst);
                    self.simd_broadcast(dst, plan.bits, plan.wide);
                }
            }
            VExpr::InvVal(v) => {
                if let Some((_, r)) = self.simd_inv_pins.iter().find(|(k, _)| *k == InvKey::Val(*v)) {
                    let r = *r;
                    if plan.wide {
                        vex_op(self.enc, if plan.bits == 32 { 0 } else { 1 }, 0x10, dst, None, &Mem::Reg(r));
                    } else {
                        sse_op(self.enc, 0, 0x10, dst, &Mem::Reg(r), false); // movups dst, pin
                    }
                } else {
                    self.load_xmm(self.val_var(*v), dst);
                    self.simd_broadcast(dst, plan.bits, plan.wide);
                }
            }
            VExpr::ConstF(f) => {
                if plan.bits == 32 {
                    mov_r_imm32z(self.enc, S1, (*f as f32).to_bits());
                    movd_xmm_r32(self.enc, dst, S1);
                } else {
                    mov_r_imm64(self.enc, S1, f.to_bits());
                    movq_xmm_r(self.enc, dst, S1);
                }
                self.simd_broadcast(dst, plan.bits, plan.wide);
            }
            VExpr::IvarCast { slot } => {
                // dst = [i, i+1, i+2, i+3] as f32 (bits==32 only; the
                // entry guard keeps every lane inside i32 range so
                // cvtdq2ps matches the scalar unsigned conversion).
                debug_assert_eq!(plan.bits, 32);
                mov_r_imm64(self.enc, S1, 0x0000_0002_0000_0000);
                movq_xmm_r(self.enc, tmp, S1); // tmp = [0,2,0,0]
                mov_r_imm64(self.enc, S1, 0x0000_0003_0000_0001);
                movq_xmm_r(self.enc, dst, S1); // dst = [1,3,0,0]
                sse_op(self.enc, 0x66, 0x62, tmp, &Mem::Reg(dst), false); // punpckldq tmp,dst -> [0,1,2,3] (interleave)
                self.load_gpr(self.slot_var(*slot), S1);
                movd_xmm_r32(self.enc, dst, S1);
                self.simd_broadcast(dst, 32, false); // [i,i,i,i]
                sse_op(self.enc, 0x66, 0xFE, dst, &Mem::Reg(tmp), false); // paddd
                sse_op(self.enc, 0, 0x5B, dst, &Mem::Reg(dst), false); // cvtdq2ps
            }
            VExpr::AndCast { slot, mask } => {
                // dst = [(i+k) & mask for k=0..3] as f32. Same int
                // induction build as IvarCast, then pandd with the
                // broadcast mask before cvtdq2ps. Narrow plans only
                // (ivar_cast plans never widen). Scalar semantics:
                // (i64)(ivar+lane) & mask < 2^31, non-negative under
                // the bound guard, so the signed lanes match.
                debug_assert_eq!(plan.bits, 32);
                debug_assert!(!plan.wide);
                mov_r_imm64(self.enc, S1, 0x0000_0002_0000_0000);
                movq_xmm_r(self.enc, tmp, S1); // tmp = [0,2,0,0]
                mov_r_imm64(self.enc, S1, 0x0000_0003_0000_0001);
                movq_xmm_r(self.enc, dst, S1); // dst = [1,3,0,0]
                sse_op(self.enc, 0x66, 0x62, tmp, &Mem::Reg(dst), false); // punpckldq tmp,dst -> [0,1,2,3]
                self.load_gpr(self.slot_var(*slot), S1);
                movd_xmm_r32(self.enc, dst, S1);
                self.simd_broadcast(dst, 32, false); // [i,i,i,i]
                sse_op(self.enc, 0x66, 0xFE, dst, &Mem::Reg(tmp), false); // paddd -> [i..i+3]
                mov_r_imm32z(self.enc, S1, *mask);
                movd_xmm_r32(self.enc, tmp, S1);
                self.simd_broadcast(tmp, 32, false); // [mask x4]
                sse_op(self.enc, 0x66, 0xDB, dst, &Mem::Reg(tmp), false); // pandd
                sse_op(self.enc, 0, 0x5B, dst, &Mem::Reg(dst), false); // cvtdq2ps
            }
            VExpr::Alu { op, l, r } => {
                let (pre, opc) = match op {
                    AluOp::Add => (if plan.bits == 32 { 0 } else { 0x66 }, 0x58),
                    AluOp::Sub => (if plan.bits == 32 { 0 } else { 0x66 }, 0x5C),
                    AluOp::Mul => (if plan.bits == 32 { 0 } else { 0x66 }, 0x59),
                    _ => unreachable!(),
                };
                let l_alu = matches!(**l, VExpr::Alu { .. });
                let r_alu = matches!(**r, VExpr::Alu { .. });
                if r_alu && !l_alu {
                    // Compound right operand first (into tmp, dst still
                    // free scratch), leaf left into dst: the old order
                    // spilled the left operand to the stack here.
                    self.simd_expr(r, tmp, dst, plan);
                    self.simd_expr(l, dst, tmp, plan);
                } else if l_alu && r_alu {
                    self.simd_expr(l, dst, tmp, plan);
                    let spill: i32 = if plan.wide { 32 } else { 16 };
                    sub_rsp(self.enc, spill);
                    if plan.wide {
                        vex_op(self.enc, if pre == 0 { 0 } else { 1 }, 0x11, dst, None, &Mem::Off(RSP, 0));
                    } else {
                        sse_op(self.enc, pre, 0x11, dst, &Mem::Off(RSP, 0), false);
                    }
                    self.simd_expr(r, tmp, dst, plan);
                    if plan.wide {
                        vex_op(self.enc, if pre == 0 { 0 } else { 1 }, 0x10, dst, None, &Mem::Off(RSP, 0));
                    } else {
                        sse_op(self.enc, pre, 0x10, dst, &Mem::Off(RSP, 0), false);
                    }
                    add_rsp(self.enc, spill);
                } else {
                    self.simd_expr(l, dst, tmp, plan);
                    self.simd_expr(r, tmp, dst, plan);
                }
                if plan.wide {
                    vex_op(
                        self.enc,
                        if pre == 0 { 0 } else { 1 },
                        opc,
                        dst,
                        Some(dst),
                        &Mem::Reg(tmp),
                    );
                } else {
                    sse_op(self.enc, pre, opc, dst, &Mem::Reg(tmp), false);
                }
            }
        }
    }

    fn gen_simd_entry(&mut self, plan: &SimdPlan) {
        let top = self.enc.fresh_label();
        let tail = self.enc.fresh_label();
        let end_label = format!("__fn{}_b{}", self.fidx, plan.end_block);
        let iv = self.slot_var(plan.ivar_slot);
        // Resolve the plan's pin requests against this function's
        // allocation: a GPR pin may only use a callee-saved register
        // (RBX, R12-R15) that holds no live variable, and an xmm
        // broadcast pin only xmm12/13 when regalloc left them free.
        // Unresolved requests fall back to the legacy reload paths.
        let mut pool: Vec<u8> = vec![RBX, 12, 13, 14, 15];
        pool.retain(|r| !self.locs.iter().any(|l| matches!(l, Loc::Gpr(g) if g == r)));
        self.simd_ivar_reg = if pool.is_empty() { None } else { Some(pool.remove(0)) };
        let resolved_pins: Vec<(BaseSrc, usize, u8)> = plan
            .pin_cols
            .iter()
            .filter_map(|(b, c)| {
                if pool.is_empty() {
                    None
                } else {
                    Some((*b, *c, pool.remove(0)))
                }
            })
            .collect();
        self.simd_pins = resolved_pins;
        self.simd_bound_reg = if pool.is_empty() { None } else { Some(pool.remove(0)) };
        let resolved_inv: Vec<(InvKey, u8)> = plan
            .inv_pin_keys
            .iter()
            .enumerate()
            .filter_map(|(i, k)| {
                let r = 12 + i as u8;
                if self.locs.iter().any(|l| matches!(l, Loc::Xmm(g) if *g == r)) {
                    None
                } else {
                    Some((*k, r))
                }
            })
            .collect();
        self.simd_inv_pins = resolved_inv;
        let ivar_reg = self.simd_ivar_reg;
        let bound_reg = self.simd_bound_reg;
        let pins = self.simd_pins.clone();
        let inv_pins = self.simd_inv_pins.clone();
        // Preserve RCX (allocatable; the packed index register) once
        // around the whole vector cycle instead of per leaf.
        push_r(self.enc, RCX);
        // Plan register pins: induction variable, column pointers,
        // bound (RBX/R12-R15, callee-saved) are pushed here and
        // popped in reverse at the tail. They are loaded once on
        // entry; the stored ivar is written back at the tail so the
        // scalar remainder sees the advanced counter.
        let mut pin_regs: Vec<u8> = Vec::new();
        if let Some(r) = ivar_reg {
            pin_regs.push(r);
        }
        for (_, _, r) in &pins {
            pin_regs.push(*r);
        }
        if let Some(r) = bound_reg {
            pin_regs.push(r);
        }
        for &r in &pin_regs {
            push_r(self.enc, r);
        }
        if let Some(ir) = ivar_reg {
            self.load_gpr(iv, ir);
        }
        if let Some(br) = bound_reg {
            self.load_gpr(self.val_var(plan.bound), br);
        }
        for (b, c, r) in &pins {
            match b {
                BaseSrc::Slot(s) => self.load_gpr(self.slot_var(*s), S1),
                BaseSrc::Val(v) => self.load_gpr(self.val_var(*v), S1),
            }
            mov_r_m(self.enc, *r, &Mem::Off(S1, (8 + 8 * c) as i32));
        }
        for (k, r) in &inv_pins {
            match k {
                InvKey::Slot(s) => self.load_xmm(self.slot_var(*s), *r),
                InvKey::Val(v) => self.load_xmm(self.val_var(*v), *r),
            }
            self.simd_broadcast(*r, plan.bits, plan.wide);
        }
        // Vector loop condition: ivar + lanes <= bound (unsigned).
        self.enc.mark(&top);
        self.simd_index_rcx(plan);
        alu_r_imm8(self.enc, 0, RCX, plan.lanes as i8);
        match bound_reg {
            Some(br) => cmp_rr(self.enc, RCX, br),
            None => {
                self.load_gpr(self.val_var(plan.bound), S1);
                cmp_rr(self.enc, RCX, S1);
            }
        }
        self.enc.jcc(CC_A, &tail);
        if plan.ivar_cast {
            // cvtdq2ps treats lanes as signed: require bound <= i32::MAX
            // so ivar+lane (all >= 0 here) converts identically to the
            // scalar unsigned cast.
            self.load_gpr(self.val_var(plan.bound), S1);
            alu_r_imm32(self.enc, 7, S1, 0x7FFF_FFFF);
            self.enc.jcc(CC_A, &tail);
        }
        for g in &plan.groups.clone() {
            self.simd_expr(&g.expr, 14, 15, plan);
            self.simd_store_packed(14, g.dest_base, g.dest_col, plan);
        }
        match ivar_reg {
            Some(ir) => {
                alu_r_imm8(self.enc, 0, ir, plan.lanes as i8);
            }
            None => {
                self.load_gpr(iv, S1);
                alu_r_imm8(self.enc, 0, S1, plan.lanes as i8);
                self.store_gpr(iv, S1);
            }
        }
        self.enc.jmp(&top);
        // Scalar tail: if ivar >= bound exit the loop entirely.
        self.enc.mark(&tail);
        if plan.wide {
            // vzeroupper: no dirty ymm upper state leaks into the
            // scalar remainder (or the function epilogue path).
            self.enc.e1(0xC5);
            self.enc.e1(0xF8);
            self.enc.e1(0x77);
        }
        if let Some(ir) = ivar_reg {
            self.store_gpr(iv, ir);
        }
        for &r in pin_regs.iter().rev() {
            pop_r(self.enc, r);
        }
        pop_r(self.enc, RCX);
        self.load_gpr(iv, S1);
        self.load_gpr(self.val_var(plan.bound), S2);
        cmp_rr(self.enc, S1, S2);
        self.enc.jcc(CC_AE, &end_label);
        // Fall through into the original scalar body ops; its terminator
        // jumps to the header, which re-enters this block (vector check
        // first, then the tail check) until the bound is reached.
        self.simd_pins.clear();
        self.simd_ivar_reg = None;
        self.simd_bound_reg = None;
        self.simd_inv_pins.clear();
    }
}

// ---------------------------------------------------------------------------
// Whole-program native compilation
// ---------------------------------------------------------------------------

pub(crate) fn reachable_fns(ctx: &Ctx, module: &Module, entry: &str) -> LResult<(Vec<usize>, usize)> {
    let mut entry_idx: Option<usize> = None;
    for (i, e) in module.entries.iter().enumerate() {
        if ctx.sym_name(e.name) == entry {
            entry_idx = Some(i);
            break;
        }
    }
    let entry_idx = entry_idx.ok_or_else(|| {
        Err::new("E900", crate::NO_SPAN, "entry", format!("no entry function {}", entry))
    })?;
    if module.entries[entry_idx].lib.is_some() || module.entries[entry_idx].ir.is_none() {
        return Err(Err::new("E901", module.entries[entry_idx].span, "ext", "entry is external"));
    }
    let mut live = vec![false; module.entries.len()];
    let mut stack = vec![entry_idx];
    for c in &module.checks {
        stack.push(*c as usize);
    }
    let mut any_alloc = false;
    while let Some(i) = stack.pop() {
        if live[i] {
            continue;
        }
        live[i] = true;
        let e = &module.entries[i];
        if e.lib.is_some() || e.ir.is_none() {
            return Err(Err::new(
                "E902",
                e.span,
                "ext",
                format!("external function {} cannot be linked into a static native binary", ctx.sym_name(e.name)),
            ));
        }
        if let Some(ir) = &e.ir {
            for b in &ir.blocks {
                for ins in &b.ops {
                    match &ins.op {
                        Op::Call { target, .. } => stack.push(*target as usize),
                        Op::Alloc { .. } | Op::Slice { .. } => any_alloc = true,
                        _ => {}
                    }
                }
            }
        }
    }
    let order: Vec<usize> = (0..module.entries.len()).filter(|i| live[*i]).collect();
    Ok((order, if any_alloc { 8 } else { 0 }))
}

/// Compile a checked module to a native object (code + fixups + rodata).
pub fn compile_native(ctx: &Ctx, module: &Module, freestanding: bool) -> LResult<ObjectFile> {
    let entry_name = if freestanding { "kernel".to_string() } else { "main".to_string() };
    let (obj, _stats) = compile_native_entry(ctx, module, &entry_name, freestanding, true, Abi::SysV, false)?;
    Ok(obj)
}


/// Encode one function body into `enc` (register allocation included),
/// returning its stats and whether it uses the bump allocator.
fn encode_one_x64(ctx: &Ctx, module: &Module, i: usize, e: &FnInfo, enc: &mut Enc, allow_simd: bool, abi: Abi, avx2: bool, rodahdrs: &std::collections::HashMap<(String, u64, u64), String>) -> (FnStats, bool) {
    let ir = e.ir.as_ref().unwrap();
    let start = enc.buf.len();
    enc.mark(&format!("__fn_{}", i));
    let set = match abi {
        Abi::SysV => RegSet::sysv_amd64(),
        Abi::Win64 => RegSet::win64_amd64(),
        Abi::AAPCS64 | Abi::WinArm64 => unreachable!("x86-64 codegen for an AArch64 ABI")
    };
    let (flags_only, preserve_flags, sel_fuse) = cmp_fusion_maps(ctx, ir);
    let (spills, simd_loops, frame_bytes, g_uses_alloc) = {
        let mut g = FnGen {
            ctx,
            enc: &mut *enc,
            module,
            fidx: i,
            entry: e,
            ir,
            set,
            locs: Vec::new(),
            homes: Vec::new(),
            nslots: ir.slots.len(),
            nparams: e.params.len(),
            sret: ret_is_agg(ctx, e.ret),
            total_below: 0,
            sub_amt: 0,
            save_i_disp: 0,
            xsave_disp: 0,
            save_x_disp: 0,
            sret_disp: 0,
            callee_saved: Vec::new(),
            uses_alloc: false,
            allow_simd,
            avx2,
            simd_pins: Vec::new(),
            simd_ivar_reg: None,
            simd_bound_reg: None,
            simd_inv_pins: Vec::new(),
            spills: 0,
            simd_loops: 0,
            frame_bytes: 0,
            transparent: transparent_loads(ir),
            slice_ptrvals: slice_ptrvals(ctx, ir),
            flags_only,
            preserve_flags,
            sel_fuse,
            bounds_seen: crate::fxhash::FxHashSet::default(),
            rodahdrs,
        };
        g.gen();
        (g.spills, g.simd_loops, g.frame_bytes, g.uses_alloc)
    };
    let bytes = enc.buf.len() - start;
    let insns: usize = ir.blocks.iter().map(|b| b.ops.len()).sum();
    let calls = ir
        .blocks
        .iter()
        .flat_map(|b| &b.ops)
        .filter(|x| matches!(x.op, Op::Call { .. }))
        .count();
    let traps = ir.blocks.iter().flat_map(|b| &b.ops).filter(|x| op_can_trap(&x.op)).count();
    (FnStats {
        insns,
        bytes,
        stk_bytes: frame_bytes,
        spills,
        calls,
        traps,
        simd_loops: simd_loops as usize,
    }, g_uses_alloc)
}

pub fn compile_native_entry(
    ctx: &Ctx,
    module: &Module,
    entry_name: &str,
    freestanding: bool,
    allow_simd: bool,
    abi: Abi,
    avx2: bool,
) -> LResult<(ObjectFile, CompileStats)> {
    let _ = freestanding;
    let (live, bss_size) = reachable_fns(ctx, module, entry_name)?;
    let entry_idx = live_name_index(ctx, module, entry_name);
    let (hdr_list, hdr_map) = rodahdr_scan(module, &live);
    let hdr_map_ref = &hdr_map;
    let mut enc = Enc::new();
    let mut uses_alloc = bss_size > 0;
    let mut per_fn: Vec<FnStats> = (0..module.entries.len()).map(|_| FnStats::default()).collect();
    let threads = crate::par_threads(live.len());
    if threads <= 1 {
        for &i in &live {
            let e = &module.entries[i];
            let (st, ua) = encode_one_x64(ctx, module, i, e, &mut enc, allow_simd, abi, avx2, &hdr_map);
            uses_alloc |= ua;
            per_fn[i] = st;
        }
    } else {
        // Per-thread Enc buffers merged in `live` order. Chunk-local
        // fresh labels (`__h<digits>`) collide across threads, so they
        // are renamed with a chunk suffix on merge; `__fn_*` labels are
        // globally unique by construction, and the serial entry/trap
        // tail below references them by their original names.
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
                        let (st, ua) = encode_one_x64(ctx, module, i, e, &mut enc, allow_simd, abi, avx2, hdr_map_ref);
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
    // Entry sequence + trap stubs. SysV/ELF: `_start` zeroes rbp, runs
    // top-level checks, calls the entry, and exits via exit_group; traps
    // jump there with the trap code in rdi. Win64/PE: no `_start` here
    // (pe.rs emits the entry stub calling main then ExitProcess); traps
    // tail-jump to ExitProcess(code) through the IAT with code in rcx.
    if abi == Abi::SysV {
        enc.mark("_start");
        mov_r_imm32z(&mut enc, RBP, 0);
        for c in &module.checks {
            enc.call(&format!("__fn_{}", c));
            test_rr(&mut enc, RAX, RAX);
            enc.jcc(CC_NE, &format!("__chk_ok_{}", c));
            mov_r_imm32z(&mut enc, RDI, 104);
            enc.jmp("__exit_group");
            enc.mark(&format!("__chk_ok_{}", c));
        }
        enc.call(&format!("__fn_{}", entry_idx));
        mov_rr(&mut enc, RDI, RAX);
        enc.jmp("__exit_group");
        enc.mark("__trap_overflow");
        mov_r_imm32z(&mut enc, RDI, 101);
        enc.jmp("__exit_group");
        enc.mark("__trap_div0");
        mov_r_imm32z(&mut enc, RDI, 102);
        enc.jmp("__exit_group");
        enc.mark("__trap_bounds");
        mov_r_imm32z(&mut enc, RDI, 103);
        enc.jmp("__exit_group");
        enc.mark("__trap_check");
        mov_r_imm32z(&mut enc, RDI, 104);
        enc.jmp("__exit_group");
        enc.mark("__exit_group");
        mov_r_imm32s(&mut enc, RAX, 231);
        enc.e1(0x0F);
        enc.e1(0x05);
        let here = enc.fresh_label();
        enc.mark(&here);
        enc.jmp(&here);
    } else {
        // Win64 entry wrapper: pe.rs's stub calls __win_entry (via
        // entry_fn); it runs the top-level checks exactly like the SysV
        // _start (nonzero return = pass; zero = trap 104), then
        // tail-jumps to the entry function. Entered with rsp%16==8;
        // sub rsp,40 re-aligns to 0 and provides the 32-byte shadow
        // space the inner calls require; restored before the tail jmp.
        enc.mark("__win_entry");
        sub_rsp(&mut enc, 40);
        for c in &module.checks {
            enc.call(&format!("__fn_{}", c));
            test_rr(&mut enc, RAX, RAX);
            enc.jcc(CC_NE, &format!("__win_chk_ok_{}", c));
            enc.jmp("__trap_check");
            enc.mark(&format!("__win_chk_ok_{}", c));
        }
        enc.e1(0x48); enc.e1(0x83); enc.e1(0xC4); enc.e1(40);
        enc.jmp(&format!("__fn_{}", entry_idx));
        for (label, code) in [("__trap_overflow", 101u32), ("__trap_div0", 102), ("__trap_bounds", 103), ("__trap_check", 104)] {
            enc.mark(label);
            mov_r_imm32z(&mut enc, RCX, code);
            enc.jmp_mem("__imp_ExitProcess");
        }
    }
    if uses_alloc {
        emit_alloc_stub(&mut enc, abi);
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

    // Serialize fixed-array constants (e.g. sin-lut) into rodata so their
    // bytes are present verbatim in the ELF64 image. Identical blobs
    // (synthetic literal consts) share one copy.
    let mut seen_blobs: std::collections::HashMap<Vec<u8>, u64> = Default::default();
    for ci in &module.consts {
        if let Some(bytes) = serialize_const_array(ctx, ci) {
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

    // Static slice headers for .rodata slices live in BSS; each
    // construction rewrites them with the identical {data, len}.
    for (n, (_k, sym)) in hdr_list.iter().enumerate() {
        syms.insert(sym.clone(), SymVal::Bss((n as u64) * 16));
    }
    let stats = CompileStats { per_fn, rodata_bytes: rodata.len() };
    Ok((
        ObjectFile {
            code,
            syms,
            fixups,
            rodata,
            bss_size: (hdr_list.len() as u64) * 16,
            entry: "_start".to_string(),
            entry_fn: if abi == Abi::Win64 { "__win_entry".to_string() } else { format!("__fn_{}", entry_idx) },
        },
        stats,
    ))
}

/// Does this IR op potentially trap at runtime? (For `xray` trap counts.)
fn op_can_trap(op: &Op) -> bool {
    match op {
        Op::Trap => true,
        Op::Alu { op, .. } => matches!(op, AluOp::Add | AluOp::Sub | AluOp::Mul | AluOp::Div),
        Op::IndexLd { len, .. } => len.is_some(),
        Op::IndexSt { len, .. } => len.is_some(),
        _ => false,
    }
}

/// Serialize a fixed-array-of-scalars constant to its little-endian
/// in-memory layout. Returns None for non-array/non-scalar constants.
/// Collect the distinct `RodataSlice` triples over live fns and
/// assign each a static-header symbol (`__rodahdr_<n>`, 16B in BSS).
/// Sorted so codegen is deterministic.
pub(crate) fn rodahdr_scan(
    module: &Module,
    live: &[usize],
) -> (Vec<((String, u64, u64), String)>, std::collections::HashMap<(String, u64, u64), String>) {
    let mut triples: Vec<(String, u64, u64)> = Vec::new();
    for &i in live {
        if let Some(ir) = &module.entries[i].ir {
            for b in &ir.blocks {
                for ins in &b.ops {
                    if let Op::RodataSlice { name, byte_off, len_elems } = &ins.op {
                        let k = (name.clone(), *byte_off, *len_elems);
                        if !triples.contains(&k) {
                            triples.push(k);
                        }
                    }
                }
            }
        }
    }
    triples.sort();
    let mut list = Vec::new();
    let mut map = std::collections::HashMap::new();
    for (n, k) in triples.into_iter().enumerate() {
        let sym = format!("__rodahdr_{}", n);
        map.insert(k.clone(), sym.clone());
        list.push((k, sym));
    }
    (list, map)
}

pub(crate) fn serialize_const_array(ctx: &Ctx, ci: &ConstInfo) -> Option<Vec<u8>> {
    let (len, elem) = match &ctx.types[ci.ty.0 as usize] {
        TypeInfo::Fixed { len, elem } => (*len, *elem),
        _ => return None,
    };
    scalar_of(ctx, elem)?;
    let ConstVal::Array(vals) = &ci.val else { return None };
    if vals.len() != len as usize {
        return None;
    }
    let total = type_size(ctx, ci.ty);
    if total == 0 {
        return None;
    }
    let mut buf = vec![0u8; total as usize];
    let elem_bits = type_size(ctx, elem) * 8;
    for (i, v) in vals.iter().enumerate() {
        write_const_bits(ctx, elem, v, i as u64 * elem_bits, &mut buf)?;
    }
    Some(buf)
}

fn write_const_bits(ctx: &Ctx, ty: TypeId, val: &ConstVal, bit_off: u64, buf: &mut [u8]) -> Option<()> {
    match val {
        ConstVal::I(x) => {
            let si = scalar_of(ctx, ty)?;
            let bits = si.bits.min(64);
            for b in 0..bits {
                if (x >> b) & 1 == 1 {
                    let pos = bit_off + b as u64;
                    let byte = (pos / 8) as usize;
                    if byte >= buf.len() {
                        return None;
                    }
                    buf[byte] |= 1u8 << (pos % 8);
                }
            }
            Some(())
        }
        ConstVal::F(f) => {
            let si = scalar_of(ctx, ty)?;
            let raw: u64 = if si.bits == 32 { (*f as f32).to_bits() as u64 } else { f.to_bits() };
            write_const_bits(ctx, ty, &ConstVal::I(raw), bit_off, buf)
        }
        ConstVal::Unit => Some(()),
        ConstVal::Array(vals) => {
            let elem = match &ctx.types[ty.0 as usize] {
                TypeInfo::Fixed { elem, .. } => *elem,
                _ => return None,
            };
            let eb = type_size(ctx, elem) * 8;
            for (i, v) in vals.iter().enumerate() {
                write_const_bits(ctx, elem, v, bit_off + i as u64 * eb, buf)?;
            }
            Some(())
        }
        ConstVal::Struct(vals) => {
            let st = struct_info(ctx, ty)?.clone();
            let fields: Vec<&FieldInfo> = st.fields.iter().filter(|f| !f.pad).collect();
            if fields.len() != vals.len() {
                return None;
            }
            for (f, v) in fields.iter().zip(vals.iter()) {
                write_const_bits(ctx, f.ty, v, bit_off + f.bit_off, buf)?;
            }
            Some(())
        }
    }
}

pub(crate) fn live_name_index(ctx: &Ctx, module: &Module, name: &str) -> usize {
    module
        .entries
        .iter()
        .position(|e| ctx.sym_name(e.name) == name)
        .unwrap_or(0)
}

/// Allocator: rdi = nwords -> rax = zeroed block of nwords*8 bytes,
/// via a raw mmap syscall (no libc). Preserves r10/r11 by pushing them
/// (mmap arg registers r10/r8/r9 are inputs here).
fn emit_alloc_stub(enc: &mut Enc, abi: Abi) {
    enc.mark("__larp_alloc");
    if abi == Abi::Win64 {
        // Windows: __larp_alloc(nwords in rcx) -> rax via
        // VirtualAlloc(NULL, max(nwords*8, 8), MEM_COMMIT|MEM_RESERVE,
        // PAGE_READWRITE) through the IAT. Preserves r10/r11 (S1/S2)
        // like the SysV stub. Entry rsp%16==8; two pushes + sub 40 keeps
        // the call 16-byte aligned with a 32-byte shadow space.
        push_r(enc, R10);
        push_r(enc, R11);
        mov_rr(enc, RDX, RCX);
        shift_imm(enc, SHL, RDX, 3);
        alu_r_imm8(enc, 7, RDX, 0);
        let done = enc.fresh_label();
        enc.jcc(CC_NE, &done);
        mov_r_imm32s(enc, RDX, 8);
        enc.mark(&done);
        mov_r_imm32z(enc, RCX, 0);
        mov_r_imm32s(enc, R8, 0x3000);
        mov_r_imm32s(enc, R9, 0x04);
        sub_rsp(enc, 40);
        enc.call_mem("__imp_VirtualAlloc");
        add_rsp(enc, 40);
        pop_r(enc, R11);
        pop_r(enc, R10);
        enc.e1(0xC3);
        return;
    }
    push_r(enc, R10);
    push_r(enc, R11);
    // rsi = max(nwords*8, 8)
    mov_rr(enc, RSI, RDI);
    shift_imm(enc, SHL, RSI, 3);
    alu_r_imm8(enc, 7, RSI, 0);
    let done = enc.fresh_label();
    enc.jcc(CC_NE, &done);
    mov_r_imm32s(enc, RSI, 8);
    enc.mark(&done);
    mov_r_imm32z(enc, RDI, 0); // addr = NULL
    mov_r_imm32s(enc, RDX, 3); // PROT_READ|PROT_WRITE
    mov_r_imm32s(enc, R10, 0x22); // MAP_PRIVATE|MAP_ANONYMOUS
    mov_r_imm32s(enc, R8, -1);
    mov_r_imm32z(enc, R9, 0);
    mov_r_imm32s(enc, RAX, 9); // SYS_mmap
    enc.e1(0x0F);
    enc.e1(0x05);
    pop_r(enc, R11);
    pop_r(enc, R10);
    enc.e1(0xC3);
}
