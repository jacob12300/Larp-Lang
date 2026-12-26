//! Zero-linker in-memory static ELF64 writer. Emits clean `PT_LOAD`
//! segments only: R+X code (ELF headers included), R `.rodata` when
//! referenced constants exist, and an R+W `.bss` when the bump allocator
//! state is needed. No `PT_INTERP`, no `PT_DYNAMIC`, no section headers.
use std::collections::HashMap;

pub const BASE: u64 = 0x40_0000;

#[derive(Clone, Copy, Debug)]
pub enum SymVal {
    /// Offset into the code blob.
    Code(u64),
    /// Offset into the rodata blob.
    Rodata(u64),
    /// Offset into the bss area.
    Bss(u64),
}

/// RIP-relative 32-bit fixup: at `off` in the code blob, store
/// `sym_vaddr - (field_vaddr + 4)`.
#[derive(Clone, Debug)]
pub struct Fixup {
    pub off: u32,
    pub sym: String,
}

#[derive(Clone, Debug)]
pub struct ObjectFile {
    pub code: Vec<u8>,
    pub syms: HashMap<String, SymVal>,
    pub fixups: Vec<Fixup>,
    pub rodata: Vec<u8>,
    pub bss_size: u64,
    /// Entry symbol name (in `syms`).
    pub entry: String,
    /// Code symbol of the user entry function (`__fn_<idx>`), for
    /// non-ELF writers (PE entry stub) that call it directly.
    pub entry_fn: String,
}

fn align_up(x: u64, a: u64) -> u64 {
    (x + a - 1) & !(a - 1)
}

fn put16(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
fn put32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn put64(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

/// Assemble the final ELF64 image. In freestanding mode the rodata is
/// folded into the single R+X segment (one PT_LOAD total whenever no
/// bss is required).
pub fn assemble(obj: &ObjectFile, _freestanding: bool) -> Vec<u8> {
    // Rodata rides inside the R+X segment (read-only data, still tiny).
    let has_ro = !obj.rodata.is_empty();
    let has_bss = obj.bss_size > 0;
    let nph: u64 = 1 + has_bss as u64;
    let hdr = 64 + 56 * nph;
    let code_off = hdr as u64; // file offset where code blob starts
    let code_vaddr = BASE + code_off;
    let code_end = code_off + obj.code.len() as u64;

    // Segment layout (file offsets congruent to vaddrs mod 0x1000).
    let (ro_off, ro_vaddr) = if has_ro {
        // No page padding: keeps trivial binaries tiny; congruence
        // holds because vaddr = BASE + offset with BASE page-aligned.
        (code_end, BASE + code_end)
    } else {
        (0, 0)
    };
    let bss_off = if has_bss {
        align_up(code_end + obj.rodata.len() as u64, 0x1000)
    } else {
        0
    };
    let bss_vaddr = BASE + bss_off;

    let seg1_filesz = if has_ro {
        ro_off + obj.rodata.len() as u64
    } else {
        code_end
    };
    let file_len = seg1_filesz;

    let sym_vaddr = |name: &str| -> u64 {
        match obj.syms.get(name) {
            Some(SymVal::Code(o)) => code_vaddr + o,
            Some(SymVal::Rodata(o)) => ro_vaddr + o,
            Some(SymVal::Bss(o)) => bss_vaddr + o,
            None => 0,
        }
    };

    let mut img = vec![0u8; file_len as usize];
    // ELF header.
    img[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
    img[4] = 2; // ELFCLASS64
    img[5] = 1; // ELFDATA2LSB
    img[6] = 1; // EV_CURRENT
    img[7] = 0; // SYSV
    put16(&mut img, 16, 2); // ET_EXEC
    put16(&mut img, 18, 0x3e); // EM_X86_64
    put32(&mut img, 20, 1);
    put64(&mut img, 24, sym_vaddr(&obj.entry));
    put64(&mut img, 32, 64); // e_phoff
    put64(&mut img, 40, 0); // e_shoff (no sections)
    put32(&mut img, 48, 0); // e_flags
    put16(&mut img, 52, 64);
    put16(&mut img, 54, 56);
    put16(&mut img, 56, nph as u16);
    put16(&mut img, 58, 0);
    put16(&mut img, 60, 0);
    put16(&mut img, 62, 0);

    let mut ph = |idx: u64, off: u64, vaddr: u64, filesz: u64, memsz: u64, flags: u32| {
        let base = (64 + 56 * idx) as usize;
        put32(&mut img, base, 1); // PT_LOAD
        put32(&mut img, base + 4, flags);
        put64(&mut img, base + 8, off);
        put64(&mut img, base + 16, vaddr);
        put64(&mut img, base + 24, vaddr);
        put64(&mut img, base + 32, filesz);
        put64(&mut img, base + 40, memsz);
        put64(&mut img, base + 48, 0x1000);
    };
    ph(0, 0, BASE, seg1_filesz, seg1_filesz, 5); // R+X (includes rodata)
    if has_bss {
        ph(nph - 1, bss_off, bss_vaddr, 0, obj.bss_size, 6); // R+W
    }

    // Code + rodata payloads.
    let mut code = obj.code.clone();
    for fx in &obj.fixups {
        let target = sym_vaddr(&fx.sym);
        let field = code_vaddr + fx.off as u64;
        let rel = (target as i64).wrapping_sub(field as i64 + 4) as i32;
        let o = fx.off as usize;
        code[o..o + 4].copy_from_slice(&rel.to_le_bytes());
    }
    img[code_off as usize..code_off as usize + code.len()].copy_from_slice(&code);
    if !obj.rodata.is_empty() {
        img[ro_off as usize..ro_off as usize + obj.rodata.len()].copy_from_slice(&obj.rodata);
    }
    img
}
