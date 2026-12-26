//! Minimal spec-compliant Mach-O 64-bit (arm64) executable writer.
//!
//! A zero-external-linker `MH_EXECUTE` image for macOS 14+: fixed
//! 16 KiB segment alignment, `__PAGEZERO` + `__TEXT` (`__text`,
//! `__const`) + `__DATA` (`__la_symbol_ptr`, optional `__bss`) +
//! `__LINKEDIT`, dyld chained fixups (`LC_DYLD_CHAINED_FIXUPS`,
//! `DYLD_CHAINED_PTR_ARM64E` format 1: one lazy bind for `_exit`
//! from libSystem), an exports trie exporting `_main`, symtab +
//! dysymtab + indirect symbols, `LC_MAIN`, `LC_UUID`,
//! `LC_BUILD_VERSION`, and an ad-hoc + linker-signed code signature
//! (`CS_SuperBlob` wrapping a SHA-256 `CS_CodeDirectory`, 4 KiB
//! pages) so the arm64e kernel policy accepts the file.
//!
//! All internal references are PC-relative, so no rebase fixups are
//! needed; the only chained fixup is the lazy-pointer bind.
//!
//! Note on `MAP_JIT`: the Darwin JIT-protection entitlement is only
//! required for processes that generate code at runtime. This
//! writer always links complete executables ahead of time, so no
//! `MAP_JIT` flag handling is needed anywhere.

use crate::elf::{FixupKind, ObjectFile, SymVal};

const MH_MAGIC_64: u32 = 0xfeed_facf;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;
const CPU_SUBTYPE_ARM64_ALL: u32 = 0;
const MH_EXECUTE: u32 = 0x2;
const MH_DYLDLINK: u32 = 0x4;
const MH_TWOLEVEL: u32 = 0x80;

const LC_SEGMENT_64: u32 = 0x19;
const LC_SYMTAB: u32 = 0x2;
const LC_DYSYMTAB: u32 = 0xb;
const LC_LOAD_DYLIB: u32 = 0xc;
const LC_LOAD_DYLINKER: u32 = 0xe;
const LC_UUID: u32 = 0x1b;
const LC_CODE_SIGNATURE: u32 = 0x1d;
const LC_BUILD_VERSION: u32 = 0x32;
const LC_MAIN: u32 = 0x8000_0028;
const LC_DYLD_EXPORTS_TRIE: u32 = 0x8000_0033;
const LC_DYLD_CHAINED_FIXUPS: u32 = 0x8000_0034;

const PAGE: u64 = 0x4000; // 16 KiB arm64 segment alignment
const TEXT_BASE: u64 = 0x1_0000_0000;
const CHAIN_PAGE: u64 = 0x1000; // chained-fixups page size (always 4 KiB)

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
fn be32(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_be_bytes());
}

fn uleb128(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

/// SHA-256 (FIPS 180-4), used for the code signature and LC_UUID.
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
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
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

/// Build the dyld chained-fixups payload (ARM64E, one lazy bind).
fn chained_fixups_blob(data_seg_offset: u64, data_vmsize: u64) -> Vec<u8> {
    // dyld_chained_starts_in_segment for __DATA (segment index 2).
    let page_count = (data_vmsize / CHAIN_PAGE).max(1) as usize;
    let seg_size = align_up(26 + 2 * page_count as u64, 8) as usize;
    let starts_in_image_size = align_up(4 + 4 * 4, 8) as usize; // 4 segments
    let starts_offset = 32usize; // 8-aligned sizeof(dyld_chained_fixups_header)=28
    let data_starts_rel = starts_in_image_size as u32; // seg_info_offset[2]
    let imports_offset = (starts_offset + starts_in_image_size + seg_size) as u32;
    let symbols_offset = imports_offset + 4;
    let total = symbols_offset as usize + b"_exit\0".len();

    let mut b = vec![0u8; total];
    // dyld_chained_fixups_header
    put32(&mut b, 0, 0); // fixups_version
    put32(&mut b, 4, starts_offset as u32);
    put32(&mut b, 8, imports_offset);
    put32(&mut b, 12, symbols_offset);
    put32(&mut b, 16, 1); // imports_count
    put32(&mut b, 20, 1); // imports_format = DYLD_CHAINED_IMPORT
    put32(&mut b, 24, 0); // symbols_format = uncompressed
    // dyld_chained_starts_in_image
    let si = starts_offset;
    put32(&mut b, si, 4); // seg_count: PAGEZERO, TEXT, DATA, LINKEDIT
    put32(&mut b, si + 4, 0); // PAGEZERO: no fixups
    put32(&mut b, si + 8, 0); // TEXT: no fixups
    put32(&mut b, si + 12, data_starts_rel); // DATA
    put32(&mut b, si + 16, 0); // LINKEDIT: no fixups
    // dyld_chained_starts_in_segment for __DATA
    let ss = si + data_starts_rel as usize;
    put32(&mut b, ss, seg_size as u32);
    put16(&mut b, ss + 4, CHAIN_PAGE as u16);
    put16(&mut b, ss + 6, 1); // DYLD_CHAINED_PTR_ARM64E
    put64(&mut b, ss + 8, data_seg_offset);
    put32(&mut b, ss + 16, 0); // max_valid_pointer
    put16(&mut b, ss + 20, page_count as u16);
    put16(&mut b, ss + 22, 0); // page 0: first fixup at page offset 0
    for i in 1..page_count {
        put16(&mut b, ss + 22 + 2 * i, 0xFFFF); // DYLD_CHAINED_PTR_START_NONE
    }
    // imports: lib_ordinal=1 (first LC_LOAD_DYLIB), weak=0, name_offset=0
    put32(&mut b, imports_offset as usize, 1);
    // symbols pool
    b[symbols_offset as usize..symbols_offset as usize + 6].copy_from_slice(b"_exit\0");
    b
}

/// Exports trie exporting `_main` at image offset `addr`.
fn exports_trie(addr: u64) -> Vec<u8> {
    let mut trie = Vec::new();
    // root: terminal size 0, one child
    trie.push(0);
    trie.push(1);
    trie.extend_from_slice(b"_main\0");
    // Child offset is from the trie start and must include the size
    // of the offset field itself; iterate to a fixed point.
    let mut child_off = trie.len() as u64 + 1;
    loop {
        let mut probe = Vec::new();
        uleb128(child_off, &mut probe);
        if probe.len() as u64 == child_off - trie.len() as u64 {
            break;
        }
        child_off = trie.len() as u64 + probe.len() as u64;
    }
    uleb128(child_off, &mut trie);
    // child node: terminal {flags=0, addr}, no children
    let mut term = Vec::new();
    uleb128(0, &mut term); // flags: regular symbol
    uleb128(addr, &mut term);
    uleb128(term.len() as u64, &mut trie);
    trie.extend_from_slice(&term);
    trie.push(0); // children count
    trie
}

/// CS_SuperBlob wrapping one SHA-256 CS_CodeDirectory (v0x20100)
/// over `file[0..code_limit]` in 4 KiB pages. Flags: adhoc |
/// linker-signed.
fn code_signature(file: &[u8], code_limit: usize) -> Vec<u8> {
    const CD_HEADER: usize = 48; // v0x20100 incl. scatterOffset
    let ident = b"_main\0";
    let ident_offset = CD_HEADER as u32;
    let hash_offset = (CD_HEADER + ident.len()) as u32;
    let n_slots = ((code_limit as u64) + 4095) / 4096;
    let cd_len = hash_offset as usize + n_slots as usize * 32;

    let mut cd = vec![0u8; cd_len];
    be32(&mut cd, 0, 0xfade_0c02); // CSMAGIC_CODEDIRECTORY
    be32(&mut cd, 4, cd_len as u32);
    be32(&mut cd, 8, 0x0002_0100); // version 2.1
    be32(&mut cd, 12, 0x0002_0002); // CS_LINKER_SIGNED | CS_ADHOC
    be32(&mut cd, 16, hash_offset);
    be32(&mut cd, 20, ident_offset);
    be32(&mut cd, 24, 0); // nSpecialSlots
    be32(&mut cd, 28, n_slots as u32);
    be32(&mut cd, 32, code_limit as u32);
    cd[36] = 32; // hashSize (SHA-256)
    cd[37] = 2; // hashType = kSecCodeSignatureHashSHA256
    cd[38] = 0; // platform
    cd[39] = 12; // pageSize = 2^12
    // spare2 (40..44) and scatterOffset (44..48) stay zero
    cd[ident_offset as usize..ident_offset as usize + ident.len()].copy_from_slice(ident);
    for i in 0..n_slots {
        let start = i as usize * 4096;
        let end = ((i + 1) as usize * 4096).min(code_limit);
        let page = &file[start..end];
        let h = sha256(page);
        let at = hash_offset as usize + i as usize * 32;
        cd[at..at + 32].copy_from_slice(&h);
    }

    let total = 20 + cd_len;
    let mut blob = vec![0u8; total];
    be32(&mut blob, 0, 0xfade_0cc0); // CSMAGIC_EMBEDDED_SIGNATURE
    be32(&mut blob, 4, total as u32);
    be32(&mut blob, 8, 1); // count
    be32(&mut blob, 12, 0); // index[0].type = CSSLOT_CODEDIRECTORY
    be32(&mut blob, 16, 20); // index[0].offset
    blob[20..].copy_from_slice(&cd);
    blob
}

fn section_header(
    out: &mut Vec<u8>,
    at: usize,
    sect: &[u8; 16],
    seg: &[u8; 16],
    addr: u64,
    size: u64,
    offset: u32,
    align: u32,
    flags: u32,
    reserved1: u32,
) {
    out[at..at + 16].copy_from_slice(sect);
    out[at + 16..at + 32].copy_from_slice(seg);
    put64(out, at + 32, addr);
    put64(out, at + 40, size);
    put32(out, at + 48, offset);
    put32(out, at + 52, align);
    put32(out, at + 56, 0); // reloff
    put32(out, at + 60, 0); // nreloc
    put32(out, at + 64, flags);
    put32(out, at + 68, reserved1);
    put32(out, at + 72, 0); // reserved2
    put32(out, at + 76, 0); // reserved3
}

fn segname(s: &str) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[..s.len()].copy_from_slice(s.as_bytes());
    b
}

/// Assemble a complete Mach-O arm64 executable from a compiled object.
pub fn write_macho(obj: &ObjectFile) -> Vec<u8> {
    let has_bss = obj.bss_size > 0;
    let data_nsects: u64 = if has_bss { 2 } else { 1 };

    // ---- load command sizes -------------------------------------------
    const SEG64: usize = 72;
    const SECT: usize = 80;
    let text_cmdsize = SEG64 + 2 * SECT;
    let data_cmdsize = SEG64 + (data_nsects as usize) * SECT;
    let sizeofcmds = (SEG64 // __PAGEZERO
        + text_cmdsize
        + data_cmdsize
        + SEG64 // __LINKEDIT
        + 16 // LC_DYLD_CHAINED_FIXUPS
        + 16 // LC_DYLD_EXPORTS_TRIE
        + 24 // LC_SYMTAB
        + 80 // LC_DYSYMTAB
        + 32 // LC_LOAD_DYLINKER
        + 56 // LC_LOAD_DYLIB
        + 24 // LC_BUILD_VERSION
        + 24 // LC_MAIN
        + 24 // LC_UUID
        + 16) as u64;
    let header_size = 32 + sizeofcmds;

    // ---- file/VM layout -----------------------------------------------
    let code_off = align_up(header_size, 16);
    let const_off = align_up(code_off + obj.code.len() as u64, 8);
    let text_filesize = const_off + obj.rodata.len() as u64;
    let text_vmsize = align_up(text_filesize, PAGE);
    let data_vmaddr = TEXT_BASE + text_vmsize;
    let data_fileoff = align_up(text_filesize, PAGE);
    let data_filesize: u64 = 8; // the __la_symbol_ptr slot
    let data_vmsize = align_up(data_filesize + obj.bss_size, PAGE);
    let slot_vmaddr = data_vmaddr;
    let bss_vmaddr = data_vmaddr + 8;
    let linkedit_vmaddr = data_vmaddr + data_vmsize;
    let linkedit_fileoff = align_up(data_fileoff + data_filesize, PAGE);

    let text_vmaddr = TEXT_BASE;
    let code_vmaddr = TEXT_BASE + code_off;
    let const_vmaddr = TEXT_BASE + const_off;

    let entry_off = match obj.syms.get(&obj.entry) {
        Some(SymVal::Code(o)) => *o,
        _ => 0,
    };
    let entry_vmaddr = code_vmaddr + entry_off;
    let entry_fileoff = code_off + entry_off;

    // ---- apply fixups to a code copy -----------------------------------
    let mut code = obj.code.clone();
    let resolve = |sym: &str| -> u64 {
        match sym {
            "__imp__exit" => slot_vmaddr,
            _ => match obj.syms.get(sym) {
                Some(SymVal::Code(o)) => code_vmaddr + *o,
                Some(SymVal::Rodata(o)) => const_vmaddr + *o,
                Some(SymVal::Bss(o)) => bss_vmaddr + *o,
                None => 0,
            },
        }
    };
    let rd32 = |code: &[u8], off: usize| u32::from_le_bytes(code[off..off + 4].try_into().unwrap());
    let wr32 = |code: &mut [u8], off: usize, w: u32| code[off..off + 4].copy_from_slice(&w.to_le_bytes());
    for fx in &obj.fixups {
        let off = fx.off as usize;
        let field = code_vmaddr + fx.off as u64;
        let target = resolve(&fx.sym);
        match fx.kind {
            FixupKind::PcRel26 => {
                let rel = (((target as i64 - field as i64) >> 2) as u32) & 0x03FF_FFFF;
                let w = rd32(&code, off) | rel;
                wr32(&mut code, off, w);
            }
            FixupKind::PcRel19 => {
                let rel = ((((target as i64 - field as i64) >> 2) as u32) & 0x7_FFFF) << 5;
                let w = rd32(&code, off) | rel;
                wr32(&mut code, off, w);
            }
            FixupKind::AdrpPage21 => {
                let delta = ((target >> 12) as i64 - (field >> 12) as i64) as u64;
                let cur = rd32(&code, off);
                let w = cur | (((delta & 3) as u32) << 29) | ((((delta >> 2) & 0x7_FFFF) as u32) << 5);
                wr32(&mut code, off, w);
            }
            FixupKind::AdrpLo12 => {
                let cur = rd32(&code, off);
                let w = cur | (((target & 0xFFF) as u32) << 10);
                wr32(&mut code, off, w);
            }
            FixupKind::PcRel32 => {
                let rel = (target as i64 - (field as i64 + 4)) as i32;
                code[off..off + 4].copy_from_slice(&rel.to_le_bytes());
            }
            FixupKind::Reloc64 => {
                code[off..off + 8].copy_from_slice(&target.to_le_bytes());
            }
        }
    }

    // ---- __LINKEDIT contents -------------------------------------------
    let chained = chained_fixups_blob(data_vmaddr - TEXT_BASE, data_vmsize);
    let trie = exports_trie(entry_vmaddr - TEXT_BASE);
    let strtab: &[u8] = b"\0_main\0_exit\0";
    let mut linkedit: Vec<u8> = Vec::new();
    let chained_off = linkedit.len() as u64;
    linkedit.extend_from_slice(&chained);
    while linkedit.len() % 8 != 0 {
        linkedit.push(0);
    }
    let trie_off = linkedit.len() as u64;
    linkedit.extend_from_slice(&trie);
    while linkedit.len() % 8 != 0 {
        linkedit.push(0);
    }
    let symoff = linkedit.len() as u64;
    // nlist_64: _main (defined, external, section 1 = __text)
    let mut syms = vec![0u8; 32];
    put32(&mut syms, 0, 1); // n_strx ("_main")
    syms[4] = 0x0f; // N_SECT | N_EXT
    syms[5] = 1; // n_sect
    put16(&mut syms, 6, 0); // n_desc
    put64(&mut syms, 8, entry_vmaddr);
    // _exit (undefined, external; n_desc = lib ordinal 1 <<8 | lazy ref type 1)
    put32(&mut syms, 16, 7); // n_strx ("_exit")
    syms[20] = 0x01; // N_UNDF | N_EXT
    syms[21] = 0; // n_sect
    put16(&mut syms, 22, 0x0101);
    put64(&mut syms, 24, 0);
    linkedit.extend_from_slice(&syms);
    let indirect_off = linkedit.len() as u64;
    linkedit.extend_from_slice(&1u32.to_le_bytes()); // index of _exit in symtab
    while linkedit.len() % 8 != 0 {
        linkedit.push(0);
    }
    let stroff = linkedit.len() as u64;
    linkedit.extend_from_slice(strtab);

    let sig_fileoff = align_up(linkedit_fileoff + linkedit.len() as u64, 16);
    // Exact signature size: depends only on codeLimit (= sig_fileoff).
    let n_slots = ((sig_fileoff) + 4095) / 4096;
    let cd_len = 48 + 6 + n_slots as usize * 32;
    let sig_len = (20 + cd_len) as u64;
    let linkedit_filesize = (sig_fileoff - linkedit_fileoff) + sig_len;
    let linkedit_vmsize = align_up(linkedit_filesize, PAGE);

    let uuid = {
        let h = sha256(&code);
        let mut u = [0u8; 16];
        u.copy_from_slice(&h[..16]);
        u
    };

    let total_len = (linkedit_fileoff + linkedit_filesize) as usize;
    let mut out = vec![0u8; total_len];

    // ---- mach_header_64 --------------------------------------------------
    put32(&mut out, 0, MH_MAGIC_64);
    put32(&mut out, 4, CPU_TYPE_ARM64);
    put32(&mut out, 8, CPU_SUBTYPE_ARM64_ALL);
    put32(&mut out, 12, MH_EXECUTE);
    let ncmds: u32 = 14;
    put32(&mut out, 16, ncmds);
    put32(&mut out, 20, sizeofcmds as u32);
    put32(&mut out, 24, MH_DYLDLINK | MH_TWOLEVEL);
    put32(&mut out, 28, 0); // reserved

    // ---- load commands ----------------------------------------------------
    let mut lc = 32usize;
    // LC_SEGMENT_64 __PAGEZERO
    put32(&mut out, lc, LC_SEGMENT_64);
    put32(&mut out, lc + 4, SEG64 as u32);
    out[lc + 8..lc + 24].copy_from_slice(&segname("__PAGEZERO"));
    put64(&mut out, lc + 24, 0);
    put64(&mut out, lc + 32, 0x1_0000_0000); // 4 GiB PAGEZERO (arm64)
    put64(&mut out, lc + 40, 0);
    put64(&mut out, lc + 48, 0);
    put32(&mut out, lc + 56, 0); // maxprot
    put32(&mut out, lc + 60, 0); // initprot
    put32(&mut out, lc + 64, 0); // nsects
    put32(&mut out, lc + 68, 0); // flags
    lc += SEG64;
    // LC_SEGMENT_64 __TEXT (__text, __const)
    let text_lc = lc;
    put32(&mut out, lc, LC_SEGMENT_64);
    put32(&mut out, lc + 4, text_cmdsize as u32);
    out[lc + 8..lc + 24].copy_from_slice(&segname("__TEXT"));
    put64(&mut out, lc + 24, text_vmaddr);
    put64(&mut out, lc + 32, text_vmsize);
    put64(&mut out, lc + 40, 0);
    put64(&mut out, lc + 48, text_filesize);
    put32(&mut out, lc + 56, 5); // maxprot RX
    put32(&mut out, lc + 60, 5); // initprot RX
    put32(&mut out, lc + 64, 2); // nsects
    put32(&mut out, lc + 68, 0);
    section_header(
        &mut out,
        text_lc + SEG64,
        &segname("__text"),
        &segname("__TEXT"),
        code_vmaddr,
        obj.code.len() as u64,
        code_off as u32,
        4, // align 2^4 = 16
        0x8000_0400, // S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
        0,
    );
    section_header(
        &mut out,
        text_lc + SEG64 + SECT,
        &segname("__const"),
        &segname("__TEXT"),
        const_vmaddr,
        obj.rodata.len() as u64,
        const_off as u32,
        3, // align 8
        0,
        0,
    );
    lc += text_cmdsize;
    // LC_SEGMENT_64 __DATA (__la_symbol_ptr [, __bss])
    let data_lc = lc;
    put32(&mut out, lc, LC_SEGMENT_64);
    put32(&mut out, lc + 4, data_cmdsize as u32);
    out[lc + 8..lc + 24].copy_from_slice(&segname("__DATA"));
    put64(&mut out, lc + 24, data_vmaddr);
    put64(&mut out, lc + 32, data_vmsize);
    put64(&mut out, lc + 40, data_fileoff);
    put64(&mut out, lc + 48, data_filesize);
    put32(&mut out, lc + 56, 3); // maxprot RW
    put32(&mut out, lc + 60, 3); // initprot RW
    put32(&mut out, lc + 64, data_nsects as u32);
    put32(&mut out, lc + 68, 0);
    section_header(
        &mut out,
        data_lc + SEG64,
        &segname("__la_symbol_ptr"),
        &segname("__DATA"),
        slot_vmaddr,
        8,
        data_fileoff as u32,
        3, // align 8
        7, // S_LAZY_SYMBOL_POINTERS
        0, // reserved1 = first indirect-symbol index
    );
    if has_bss {
        section_header(
            &mut out,
            data_lc + SEG64 + SECT,
            &segname("__bss"),
            &segname("__DATA"),
            bss_vmaddr,
            obj.bss_size,
            (data_fileoff + 8) as u32,
            3,
            1, // S_ZEROFILL
            0,
        );
    }
    lc += data_cmdsize;
    // LC_SEGMENT_64 __LINKEDIT
    put32(&mut out, lc, LC_SEGMENT_64);
    put32(&mut out, lc + 4, SEG64 as u32);
    out[lc + 8..lc + 24].copy_from_slice(&segname("__LINKEDIT"));
    put64(&mut out, lc + 24, linkedit_vmaddr);
    put64(&mut out, lc + 32, linkedit_vmsize);
    put64(&mut out, lc + 40, linkedit_fileoff);
    put64(&mut out, lc + 48, linkedit_filesize);
    put32(&mut out, lc + 56, 1); // maxprot R
    put32(&mut out, lc + 60, 1); // initprot R
    put32(&mut out, lc + 64, 0);
    put32(&mut out, lc + 68, 0);
    lc += SEG64;
    // LC_DYLD_CHAINED_FIXUPS
    put32(&mut out, lc, LC_DYLD_CHAINED_FIXUPS);
    put32(&mut out, lc + 4, 16);
    put32(&mut out, lc + 8, (linkedit_fileoff + chained_off) as u32);
    put32(&mut out, lc + 12, chained.len() as u32);
    lc += 16;
    // LC_DYLD_EXPORTS_TRIE
    put32(&mut out, lc, LC_DYLD_EXPORTS_TRIE);
    put32(&mut out, lc + 4, 16);
    put32(&mut out, lc + 8, (linkedit_fileoff + trie_off) as u32);
    put32(&mut out, lc + 12, trie.len() as u32);
    lc += 16;
    // LC_SYMTAB
    put32(&mut out, lc, LC_SYMTAB);
    put32(&mut out, lc + 4, 24);
    put32(&mut out, lc + 8, (linkedit_fileoff + symoff) as u32);
    put32(&mut out, lc + 12, 2); // nsyms
    put32(&mut out, lc + 16, (linkedit_fileoff + stroff) as u32);
    put32(&mut out, lc + 20, strtab.len() as u32);
    lc += 24;
    // LC_DYSYMTAB
    put32(&mut out, lc, LC_DYSYMTAB);
    put32(&mut out, lc + 4, 80);
    put32(&mut out, lc + 8, 0); // ilocalsym
    put32(&mut out, lc + 12, 0); // nlocalsym
    put32(&mut out, lc + 16, 0); // iextdefsym
    put32(&mut out, lc + 20, 1); // nextdefsym (_main)
    put32(&mut out, lc + 24, 1); // iundefsym (_exit)
    put32(&mut out, lc + 28, 1); // nundefsym
    put32(&mut out, lc + 32, 0); // tocoff
    put32(&mut out, lc + 36, 0); // ntoc
    put32(&mut out, lc + 40, 0); // modtaboff
    put32(&mut out, lc + 44, 0); // nmodtab
    put32(&mut out, lc + 48, 0); // extrefsymoff
    put32(&mut out, lc + 52, 0); // nextrefsyms
    put32(&mut out, lc + 56, (linkedit_fileoff + indirect_off) as u32);
    put32(&mut out, lc + 60, 1); // nindirectsyms
    put32(&mut out, lc + 64, 0); // extreloff
    put32(&mut out, lc + 68, 0); // nextrel
    put32(&mut out, lc + 72, 0); // locreloff
    put32(&mut out, lc + 76, 0); // nlocrel
    lc += 80;
    // LC_LOAD_DYLINKER
    put32(&mut out, lc, LC_LOAD_DYLINKER);
    put32(&mut out, lc + 4, 32);
    put32(&mut out, lc + 8, 12); // name offset
    let dyld_path = b"/usr/lib/dyld\0";
    out[lc + 12..lc + 12 + dyld_path.len()].copy_from_slice(dyld_path);
    lc += 32;
    // LC_LOAD_DYLIB (lib ordinal 1)
    put32(&mut out, lc, LC_LOAD_DYLIB);
    put32(&mut out, lc + 4, 56);
    put32(&mut out, lc + 8, 24); // name offset
    let libsys = b"/usr/lib/libSystem.B.dylib\0";
    out[lc + 24..lc + 24 + libsys.len()].copy_from_slice(libsys);
    lc += 56;
    // LC_BUILD_VERSION (macOS 1, minos/sdk 14.0.0, no tools)
    put32(&mut out, lc, LC_BUILD_VERSION);
    put32(&mut out, lc + 4, 24);
    put32(&mut out, lc + 8, 1); // PLATFORM_MACOS
    put32(&mut out, lc + 12, 0x000e_0000);
    put32(&mut out, lc + 16, 0x000e_0000);
    put32(&mut out, lc + 20, 0); // ntools
    lc += 24;
    // LC_MAIN
    put32(&mut out, lc, LC_MAIN);
    put32(&mut out, lc + 4, 24);
    put64(&mut out, lc + 8, entry_fileoff);
    put64(&mut out, lc + 16, 0); // stacksize
    lc += 24;
    // LC_UUID
    put32(&mut out, lc, LC_UUID);
    put32(&mut out, lc + 4, 24);
    out[lc + 8..lc + 24].copy_from_slice(&uuid);
    lc += 24;
    // LC_CODE_SIGNATURE
    put32(&mut out, lc, LC_CODE_SIGNATURE);
    put32(&mut out, lc + 4, 16);
    put32(&mut out, lc + 8, sig_fileoff as u32);
    put32(&mut out, lc + 12, sig_len as u32);
    lc += 16;
    debug_assert_eq!(lc, 32 + sizeofcmds as usize);

    // ---- body -------------------------------------------------------------
    out[code_off as usize..code_off as usize + code.len()].copy_from_slice(&code);
    out[const_off as usize..const_off as usize + obj.rodata.len()]
        .copy_from_slice(&obj.rodata);
    // __la_symbol_ptr slot: chained bind, ordinal 0, addend 0, next 0
    put64(&mut out, data_fileoff as usize, 0x4000_0000_0000_0000);
    out[linkedit_fileoff as usize..linkedit_fileoff as usize + linkedit.len()]
        .copy_from_slice(&linkedit);

    // ---- code signature over out[0..sig_fileoff] --------------------------
    let sig = code_signature(&out, sig_fileoff as usize);
    debug_assert_eq!(sig.len() as u64, sig_len);
    out[sig_fileoff as usize..sig_fileoff as usize + sig.len()].copy_from_slice(&sig);

    out
}
