//! Minimal spec-compliant PE32+ (Windows x64 / arm64) writer. Zero external
//! linker: a fixed image base (DYNAMIC_BASE clear, so no `.reloc`
//! section is needed), 512-byte file alignment, 4 KiB section
//! alignment, subsystem WINDOWS_CUI. Sections: `.text` (entry stub +
//! compiled code), `.rdata` (const arrays), `.idata` (kernel32 import
//! directory with `ExitProcess` always, `VirtualAlloc` when the alloc
//! stub is linked), and `.data` only when the object carries a BSS.
//!
//! The entry stub calls the LAR entry function (Win64 ABI), moves its
//! i32 result to rcx, and tail-jumps through the IAT to ExitProcess.
use crate::elf::{FixupKind, ObjectFile, SymVal};

const IMAGE_BASE: u64 = 0x1400_0000;
const SECTION_ALIGN: u64 = 0x1000;
const FILE_ALIGN: u64 = 0x200;
const TEXT_RVA: u64 = 0x1000;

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

/// Assemble a complete PE32+ image from a compiled object.
pub fn write_pe(obj: &ObjectFile) -> Vec<u8> {
    write_pe_inner(obj, false)
}

/// Assemble a complete PE32+ image for Windows arm64.
pub fn write_pe_aarch64(obj: &ObjectFile) -> Vec<u8> {
    write_pe_inner(obj, true)
}

fn write_pe_inner(obj: &ObjectFile, arm64: bool) -> Vec<u8> {
    // Imports needed by fixup symbols: ExitProcess always (entry stub +
    // trap stubs), VirtualAlloc when the Win64 alloc stub was linked.
    let needs_valloc = obj.fixups.iter().any(|f| f.sym == "__imp_VirtualAlloc");
    let mut imports: Vec<&str> = vec!["ExitProcess"];
    if needs_valloc {
        imports.push("VirtualAlloc");
    }
    let nimp = imports.len() as u64;

    // ---- .idata layout -------------------------------------------------
    // [import dir table 40B][ILT][IAT][hint/name entries][dll name]
    let dir_size: u64 = 40;
    let ilt_off = dir_size;
    let iat_off = ilt_off + (nimp + 1) * 8;
    let mut hn_off = iat_off + (nimp + 1) * 8;
    let mut hn_rvas: Vec<u64> = Vec::new(); // offsets within .idata
    for name in &imports {
        hn_rvas.push(hn_off);
        hn_off += 2 + name.len() as u64 + 1;
        if hn_off % 2 == 1 {
            hn_off += 1;
        }
    }
    let dll_name_off = hn_off;
    let idata_len = dll_name_off + b"kernel32.dll\0".len() as u64;

    // ---- section RVAs --------------------------------------------------
    let stub_len: u64 = if arm64 { 24 } else { 14 }; // x64: call/mov/jmp*IAT; arm64: bl/mov/adrp/add/ldr/br
    let text_vsize = stub_len + obj.code.len() as u64;
    let text_raw = align_up(text_vsize, FILE_ALIGN);
    let rdata_rva = TEXT_RVA + align_up(text_vsize, SECTION_ALIGN);
    let rdata_vsize = obj.rodata.len() as u64;
    let rdata_raw = align_up(rdata_vsize.max(1), FILE_ALIGN);
    let idata_rva = rdata_rva + align_up(rdata_vsize, SECTION_ALIGN);
    let iat_rva = idata_rva + iat_off;
    let has_bss = obj.bss_size > 0;
    let data_rva = idata_rva + align_up(idata_len, SECTION_ALIGN);
    let image_end = if has_bss {
        data_rva + align_up(obj.bss_size, SECTION_ALIGN)
    } else {
        idata_rva + align_up(idata_len, SECTION_ALIGN)
    };
    let size_of_image = align_up(image_end, SECTION_ALIGN);

    // ---- header geometry ----------------------------------------------
    let nsects: u16 = if has_bss { 4 } else { 3 };
    let headers_end = 128 + 4 + 20 + 240 + 40 * nsects as u64;
    let size_of_headers = align_up(headers_end, FILE_ALIGN);
    let text_ptr = size_of_headers;
    let rdata_ptr = text_ptr + text_raw;
    let idata_ptr = rdata_ptr + rdata_raw;
    let idata_raw = align_up(idata_len, FILE_ALIGN);

    let mut out = vec![0u8; (idata_ptr + idata_raw) as usize];

    // DOS header + stub: MZ magic, e_lfanew = 128; rest zero (the stub
    // code is never executed by the NT loader for PE32+ images).
    out[0] = b'M';
    out[1] = b'Z';
    put32(&mut out, 0x3c, 128);

    // PE signature + COFF header.
    out[128..132].copy_from_slice(b"PE\0\0");
    let coff = 132;
    put16(&mut out, coff, if arm64 { 0xAA64 } else { 0x8664 }); // Machine: ARM64 / AMD64
    put16(&mut out, coff + 2, nsects);
    put32(&mut out, coff + 4, 0); // TimeDateStamp: deterministic
    put32(&mut out, coff + 12, 0); // NumberOfSymbols
    put16(&mut out, coff + 16, 240); // SizeOfOptionalHeader
    put16(&mut out, coff + 18, 0x0022); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    // Optional header (PE32+).
    let opt = coff + 20;
    put16(&mut out, opt, 0x20B);
    put32(&mut out, opt + 4, text_raw as u32); // SizeOfCode
    put32(&mut out, opt + 8, (rdata_raw + idata_raw) as u32); // SizeOfInitializedData
    put32(&mut out, opt + 12, if has_bss { obj.bss_size as u32 } else { 0 });
    put32(&mut out, opt + 16, TEXT_RVA as u32); // AddressOfEntryPoint (stub at .text+0)
    put32(&mut out, opt + 20, TEXT_RVA as u32); // BaseOfCode
    put64(&mut out, opt + 24, IMAGE_BASE);
    put32(&mut out, opt + 32, SECTION_ALIGN as u32);
    put32(&mut out, opt + 36, FILE_ALIGN as u32);
    put16(&mut out, opt + 40, 6); // MajorOSVersion
    put16(&mut out, opt + 48, 6); // MajorSubsystemVersion
    put32(&mut out, opt + 56, size_of_image as u32);
    put32(&mut out, opt + 60, size_of_headers as u32);
    put16(&mut out, opt + 68, 3); // Subsystem: WINDOWS_CUI
    put16(&mut out, opt + 70, 0); // DllCharacteristics: no DYNAMIC_BASE (fixed base, no relocs)
    put64(&mut out, opt + 72, 0x100000); // SizeOfStackReserve
    put64(&mut out, opt + 80, 0x1000); // SizeOfStackCommit
    put64(&mut out, opt + 88, 0x100000); // SizeOfHeapReserve
    put64(&mut out, opt + 96, 0x1000); // SizeOfHeapCommit
    put32(&mut out, opt + 108, 16); // NumberOfRvaAndSizes
    // DataDirectory[1] = Import
    put32(&mut out, opt + 112 + 8, idata_rva as u32);
    put32(&mut out, opt + 112 + 12, dir_size as u32);

    // Section headers.
    let mut sh = opt + 240;
    let mut section = |out: &mut Vec<u8>,
                       name: &[u8; 8],
                       vsize: u64,
                       rva: u64,
                       raw_size: u64,
                       raw_ptr: u64,
                       chars: u32| {
        out[sh..sh + 8].copy_from_slice(name);
        put32(out, sh + 8, vsize as u32);
        put32(out, sh + 12, rva as u32);
        put32(out, sh + 16, raw_size as u32);
        put32(out, sh + 20, raw_ptr as u32);
        put32(out, sh + 36, chars);
        sh += 40;
    };
    section(&mut out, b".text\0\0\0", text_vsize, TEXT_RVA, text_raw, text_ptr, 0x6000_0020);
    section(&mut out, b".rdata\0\0", rdata_vsize, rdata_rva, rdata_raw, rdata_ptr, 0x4000_0040);
    section(&mut out, b".idata\0\0", idata_len, idata_rva, idata_raw, idata_ptr, 0xC000_0040);
    if has_bss {
        section(&mut out, b".data\0\0\0", obj.bss_size, data_rva, 0, 0, 0xC000_0040);
    }

    // ---- .text: entry stub + code with fixups applied ------------------
    let main_off = match obj.syms.get(&obj.entry_fn) {
        Some(SymVal::Code(o)) => *o,
        _ => 0,
    };
    let text_base = text_ptr as usize;
    let iat_exit = iat_rva; // ExitProcess is imports[0]
    if arm64 {
        // bl entry_fn ; mov x0, x0 ; adrp x16, __imp_ExitProcess ;
        // add x16, x16, #lo12 ; ldr x16, [x16] ; br x16
        let rel26 = (((stub_len + main_off) as i64) >> 2) as u32 & 0x03FF_FFFF;
        let adrp_at = TEXT_RVA + 8;
        let delta = ((iat_exit >> 12) as i64 - (adrp_at >> 12) as i64) as u64;
        let adrp_w = 0x9000_0010u32
            | (((delta & 3) as u32) << 29)
            | ((((delta >> 2) & 0x7_FFFF) as u32) << 5);
        let words: [u32; 6] = [
            0x9400_0000 | rel26,
            0xAA00_03E0,
            adrp_w,
            0x9100_0210 | (((iat_exit & 0xFFF) as u32) << 10),
            0xF940_0210,
            0xD61F_0200,
        ];
        for (i, w) in words.iter().enumerate() {
            out[text_base + i * 4..text_base + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    } else {
        // call main
        out[text_base] = 0xE8;
        let rel_main = (stub_len + main_off) as i64 - 5;
        out[text_base + 1..text_base + 5].copy_from_slice(&(rel_main as i32).to_le_bytes());
        // mov rcx, rax
        out[text_base + 5..text_base + 8].copy_from_slice(&[0x48, 0x89, 0xC1]);
        // jmp [rip+__imp_ExitProcess]
        out[text_base + 8] = 0xFF;
        out[text_base + 9] = 0x25;
        let rel_iat = iat_exit as i64 - (TEXT_RVA + stub_len) as i64;
        out[text_base + 10..text_base + 14].copy_from_slice(&(rel_iat as i32).to_le_bytes());
    }
    // code blob
    out[text_base + stub_len as usize..text_base + stub_len as usize + obj.code.len()]
        .copy_from_slice(&obj.code);
    // fixups
    let resolve = |sym: &str| -> u64 {
        match sym {
            "__imp_ExitProcess" => iat_rva,
            "__imp_VirtualAlloc" => iat_rva + 8,
            _ => match obj.syms.get(sym) {
                Some(SymVal::Code(o)) => TEXT_RVA + stub_len + *o,
                Some(SymVal::Rodata(o)) => rdata_rva + *o,
                Some(SymVal::Bss(o)) => data_rva + *o,
                None => 0,
            },
        }
    };
    for fx in &obj.fixups {
        let field_rva = TEXT_RVA + stub_len + fx.off as u64;
        let target = resolve(&fx.sym);
        let at = text_base + stub_len as usize + fx.off as usize;
        if arm64 {
            match fx.kind {
                FixupKind::PcRel26 => {
                    let rel = (((target as i64 - field_rva as i64) >> 2) as u32) & 0x03FF_FFFF;
                    let mut w = u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
                    w |= rel;
                    out[at..at + 4].copy_from_slice(&w.to_le_bytes());
                }
                FixupKind::PcRel19 => {
                    let rel = ((((target as i64 - field_rva as i64) >> 2) as u32) & 0x7_FFFF) << 5;
                    let mut w = u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
                    w |= rel;
                    out[at..at + 4].copy_from_slice(&w.to_le_bytes());
                }
                FixupKind::AdrpPage21 => {
                    let delta = ((target >> 12) as i64 - (field_rva >> 12) as i64) as u64;
                    let mut w = u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
                    w |= (((delta & 3) as u32) << 29) | ((((delta >> 2) & 0x7_FFFF) as u32) << 5);
                    out[at..at + 4].copy_from_slice(&w.to_le_bytes());
                }
                FixupKind::AdrpLo12 => {
                    let mut w = u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
                    w |= ((target & 0xFFF) as u32) << 10;
                    out[at..at + 4].copy_from_slice(&w.to_le_bytes());
                }
                FixupKind::PcRel32 => {
                    let rel = (target as i64 - (field_rva as i64 + 4)) as i32;
                    out[at..at + 4].copy_from_slice(&rel.to_le_bytes());
                }
                FixupKind::Reloc64 => {
                    out[at..at + 8].copy_from_slice(&(IMAGE_BASE + target).to_le_bytes());
                }
            }
        } else {
            let rel = target as i64 - (field_rva as i64 + 4);
            out[at..at + 4].copy_from_slice(&(rel as i32).to_le_bytes());
        }
    }

    // ---- .rdata ---------------------------------------------------------
    out[rdata_ptr as usize..rdata_ptr as usize + obj.rodata.len()].copy_from_slice(&obj.rodata);

    // ---- .idata ---------------------------------------------------------
    let id = idata_ptr as usize;
    // Import directory entry (kernel32.dll).
    put32(&mut out, id, (idata_rva + ilt_off) as u32); // ILT RVA
    put32(&mut out, id + 12, (idata_rva + dll_name_off) as u32); // Name RVA
    put32(&mut out, id + 16, iat_rva as u32); // IAT RVA
    // (second table entry + timestamp/forwarder stay zero)
    for (i, name) in imports.iter().enumerate() {
        let hn_rva = idata_rva + hn_rvas[i];
        put64(&mut out, id + ilt_off as usize + i * 8, hn_rva);
        put64(&mut out, id + iat_off as usize + i * 8, hn_rva);
        let at = id + hn_rvas[i] as usize;
        put16(&mut out, at, 0); // hint
        out[at + 2..at + 2 + name.len()].copy_from_slice(name.as_bytes());
    }
    let dll_at = id + dll_name_off as usize;
    out[dll_at..dll_at + 13].copy_from_slice(b"kernel32.dll\0");

    out
}
