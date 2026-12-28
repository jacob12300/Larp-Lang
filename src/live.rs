//! Native Linux `--live` hot-patching runtime (M4A).
//!
//! The whole checked module is compiled with the x86-64 SysV backend
//! into a single mmap'd code slab. Every function is called through a
//! 6-byte indirect-jump trampoline (`jmp *slot`) whose target lives in
//! an `AtomicU64` slot; a PATCH recompiles the module into a fresh
//! slab offset and flips the slots atomically, so subsequent calls run
//! the new native code with no caller changes.
//!
//! Memory safety / W^X: the slab is mapped `PROT_READ|PROT_WRITE`,
//! written, then flipped to `PROT_READ|PROT_EXEC` before any slot
//! points at it. It is NEVER mapped read-write-execute at any instant:
//! patching briefly downgrades it to RW (not X), writes, and upgrades
//! back to RX before flipping slots. The trampoline-slot page stays
//! RW-only for the lifetime of the process and is never executable.
//!
//! Apple Silicon note (M4B): macOS requires `MAP_JIT` for JIT regions
//! plus `pthread_jit_write_protect_np` toggling on Apple Silicon, and
//! code signing/notarization for shipped binaries. The Linux x64 path
//! here is intentionally W^X-clean so the M4B Mach-O backend can reuse
//! the same slab/trampoline protocol behind an OS-specific flush hook.
use crate::check::{self, Module};
use crate::elf::{ObjectFile, SymVal};
use crate::regalloc::Abi;
use crate::sexpr;
use crate::{Ctx, Fuel};
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicU64, Ordering};

pub const PROT_READ: i32 = 1;
pub const PROT_WRITE: i32 = 2;
pub const PROT_EXEC: i32 = 4;
const MAP_PRIVATE: i32 = 2;
const MAP_ANONYMOUS: i32 = 0x20;

/// 64 MiB code slab (virtual; pages commit on write).
const SLAB_SIZE: usize = 64 * 1024 * 1024;
/// Trampoline slots addressable (entry indices < MAX_FNS).
const MAX_FNS: usize = 4096;
/// Bytes per trampoline stub (`jmp *slot`, 16B stride for alignment).
const STUB_STRIDE: usize = 16;

#[cfg(target_os = "linux")]
extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn mprotect(addr: *mut std::ffi::c_void, length: usize, prot: i32) -> i32;
    fn munmap(addr: *mut std::ffi::c_void, length: usize) -> i32;
}

#[cfg(target_os = "linux")]
fn slab_mmap(size: usize, prot: i32) -> *mut u8 {
    let p = unsafe { mmap(std::ptr::null_mut(), size, prot, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0) };
    if p as isize == -1 || p.is_null() {
        return std::ptr::null_mut();
    }
    p as *mut u8
}

#[cfg(not(target_os = "linux"))]
fn slab_mmap(_size: usize, _prot: i32) -> *mut u8 {
    std::ptr::null_mut()
}

#[cfg(target_os = "linux")]
fn slab_protect(p: *mut u8, size: usize, prot: i32) -> bool {
    unsafe { mprotect(p as *mut std::ffi::c_void, size, prot) == 0 }
}

#[cfg(not(target_os = "linux"))]
fn slab_protect(_p: *mut u8, _size: usize, _prot: i32) -> bool {
    false
}

fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c == '|' || c == '\n' { ' ' } else { c }).collect()
}

fn live_err(file: &str, msg: &str) -> String {
    format!("ERR|E000|{}:0:0|live|{}", file, sanitize(msg))
}

/// Convert the console error style (`ERR E015 file:1:2 kind msg`) to the
/// pipe protocol style (`ERR|E015|file:1:2|kind|msg`).
fn pipe_err(line: String) -> String {
    let mut it = line.splitn(5, ' ');
    let parts: Vec<&str> = it.by_ref().take(5).collect();
    if parts.len() == 5 && parts[0] == "ERR" {
        format!("ERR|{}|{}|{}|{}", parts[1], parts[2], parts[3], sanitize(parts[4]))
    } else {
        // Already pipe-formatted (Err::line) or a live_err: pass through.
        line
    }
}

/// One top-level `fn` form's byte range in the stored source.
struct FnForm {
    name: String,
    start: usize,
    end: usize,
}

pub struct LiveRuntime {
    file: String,
    source: String,
    ctx: Ctx,
    module: Module,
    stats: crate::x64::CompileStats,
    forms: Vec<FnForm>,
    slab: *mut u8,
    slots: *mut u8, // page of AtomicU64 slots (RW, never exec)
    bump: usize,
}

impl LiveRuntime {
    /// Parse, check, compile `src` into a fresh slab and expose it.
    pub fn load_source(file: &str, src: &str) -> Result<LiveRuntime, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (file, src);
            return Err("ERR|E000|-:0:0|live|live runtime requires Linux x86-64".to_string());
        }
        #[cfg(target_os = "linux")]
        {
            let slab = slab_mmap(SLAB_SIZE, PROT_READ | PROT_WRITE);
            if slab.is_null() {
                return Err(live_err(file, "mmap of code slab failed"));
            }
            let slots = slab_mmap(MAX_FNS * 8, PROT_READ | PROT_WRITE);
            if slots.is_null() {
                return Err(live_err(file, "mmap of trampoline slots failed"));
            }
            // Trampoline stubs at slab[0..MAX_FNS*16): jmp *slot_i.
            for i in 0..MAX_FNS {
                let stub = unsafe { slab.add(i * STUB_STRIDE) };
                let slot_addr = unsafe { slots.add(i * 8) } as u64;
                let rel = slot_addr as i64 - (stub as u64 + 6) as i64;
                unsafe {
                    *stub = 0xFF;
                    *stub.add(1) = 0x25;
                    std::ptr::write_unaligned(stub.add(2) as *mut i32, rel as i32);
                }
            }
            let mut rt = LiveRuntime {
                file: file.to_string(),
                source: src.to_string(),
                ctx: Ctx::new(),
                module: Module { entries: Vec::new(), consts: Vec::new(), checks: Vec::new() },
                stats: crate::x64::CompileStats::default(),
                forms: Vec::new(),
                slab,
                slots,
                bump: MAX_FNS * STUB_STRIDE,
            };
            rt.rebuild(src)?;
            Ok(rt)
        }
    }

    fn slot(&self, idx: usize) -> &AtomicU64 {
        unsafe { &*(self.slots.add(idx * 8) as *const AtomicU64) }
    }

    fn entry_name(module: &Module, ctx: &Ctx) -> String {
        for e in &module.entries {
            if ctx.sym_name(e.name) == "main" {
                return "main".to_string();
            }
        }
        match module.entries.first() {
            Some(e) => ctx.sym_name(e.name).to_string(),
            None => "main".to_string(),
        }
    }

    /// Full pipeline for `src`: parse+check (fresh Ctx), compile, emit
    /// into the slab, flip slots. On any error the previously running
    /// code is untouched (the slab/staging writes happen only after
    /// parse+check+compile all succeed, and slots flip last).
    fn rebuild(&mut self, src: &str) -> Result<(), String> {
        let mut ctx = Ctx::new();
        let forms = sexpr::parse_file(&mut ctx, &self.file, src).map_err(|e| pipe_err(e.line(&ctx)))?;
        let mut fuel = Fuel::default();
        let module = check::compile(&mut ctx, &forms, &mut fuel).map_err(|e| pipe_err(e.line(&ctx)))?;
        let entry = Self::entry_name(&module, &ctx);
        let (obj, stats) = crate::x64::compile_native_entry(&ctx, &module, &entry, false, true, Abi::SysV, false)
            .map_err(|e| pipe_err(e.line(&ctx)))?;
        self.emit_and_flip(&ctx, &module, &obj, &stats)?;
        self.forms = Self::fn_forms(&ctx, &forms);
        self.source = src.to_string();
        self.ctx = ctx;
        self.module = module;
        self.stats = stats;
        Ok(())
    }

    fn fn_forms(ctx: &Ctx, forms: &[crate::SexpId]) -> Vec<FnForm> {
        let mut out = Vec::new();
        for f in forms {
            let hs = ctx.head_sym(*f);
            let is_fn = hs.map_or(false, |s| {
                let n = ctx.sym_name(s);
                n == "fn" || n == "ext"
            });
            if !is_fn {
                continue;
            }
            let es = ctx.elems_ref(*f);
            if es.len() < 2 {
                continue;
            }
            let name = match ctx.sym_of(es[1]) {
                Some(s) => ctx.sym_name(s).to_string(),
                None => continue,
            };
            let sp = ctx.spans[ctx.span(*f).0 as usize];
            out.push(FnForm { name, start: sp.start as usize, end: sp.end as usize });
        }
        out
    }

    /// Write rodata+code at the bump offset, resolve fixups against
    /// slab addresses (fn calls go to trampolines), protect RX, then
    /// atomically flip every entry slot. Returns the code base offset.
    fn emit_and_flip(
        &mut self,
        ctx: &Ctx,
        module: &Module,
        obj: &ObjectFile,
        _stats: &crate::x64::CompileStats,
    ) -> Result<usize, String> {
        let rodata_base = align_up(self.bump, 8);
        let code_base = align_up(rodata_base + obj.rodata.len(), 16);
        let bss_base = align_up(code_base + obj.code.len(), 8);
        let need = bss_base + obj.bss_size as usize;
        if need > SLAB_SIZE {
            return Err(live_err(&self.file, "code slab exhausted"));
        }
        // Downgrade to RW (never RWX), write, upgrade back to RX.
        if !slab_protect(self.slab, SLAB_SIZE, PROT_READ | PROT_WRITE) {
            return Err(live_err(&self.file, "mprotect RW failed"));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(obj.rodata.as_ptr(), self.slab.add(rodata_base), obj.rodata.len());
            std::ptr::copy_nonoverlapping(obj.code.as_ptr(), self.slab.add(code_base), obj.code.len());
            std::ptr::write_bytes(self.slab.add(bss_base), 0, obj.bss_size as usize);
        }
        let slab_addr = self.slab as u64;
        let resolve = |sym: &str| -> u64 {
            if let Some(rest) = sym.strip_prefix("__fn_") {
                if let Ok(i) = rest.parse::<usize>() {
                    if i < MAX_FNS {
                        return slab_addr + (i * STUB_STRIDE) as u64;
                    }
                }
            }
            match obj.syms.get(sym) {
                Some(SymVal::Code(o)) => slab_addr + code_base as u64 + *o,
                Some(SymVal::Rodata(o)) => slab_addr + rodata_base as u64 + *o,
                Some(SymVal::Bss(o)) => slab_addr + bss_base as u64 + *o,
                None => 0,
            }
        };
        for fx in &obj.fixups {
            let field = unsafe { self.slab.add(code_base + fx.off as usize) } as u64;
            let rel = resolve(&fx.sym) as i64 - (field as i64 + 4);
            unsafe {
                std::ptr::write_unaligned(field as *mut i32, rel as i32);
            }
        }
        if !slab_protect(self.slab, SLAB_SIZE, PROT_READ | PROT_EXEC) {
            return Err(live_err(&self.file, "mprotect RX failed"));
        }
        self.bump = need;
        // Atomic flip (Release store): new code is immediately callable.
        for (i, e) in module.entries.iter().enumerate() {
            if i >= MAX_FNS {
                break;
            }
            let _ = (ctx, e);
            let addr = match obj.syms.get(&format!("__fn_{}", i)) {
                Some(SymVal::Code(o)) => slab_addr + code_base as u64 + *o,
                _ => 0,
            };
            self.slot(i).store(addr, Ordering::Release);
        }
        Ok(code_base)
    }

    /// Byte size of entry `idx`'s code chunk in the current object.
    fn fn_code_bytes(&self, idx: usize) -> u32 {
        // Recompute from the last emitted object is not retained; the
        // stats carry per-fn byte counts from compile_native_entry.
        self.stats.per_fn.get(idx).map(|s| s.bytes as u32).unwrap_or(0)
    }

    /// Replace the definition of one top-level fn with `fn_src` (a
    /// single `(fn name ...)` form). Returns the new native byte count
    /// for that fn. On error the running code is untouched.
    pub fn patch(&mut self, fn_src: &str) -> Result<u32, String> {
        // Parse the candidate alone; it must be exactly one fn form.
        let mut pctx = Ctx::new();
        let pforms = sexpr::parse_file(&mut pctx, "patch", fn_src).map_err(|e| pipe_err(e.line(&pctx)))?;
        if pforms.len() != 1 {
            return Err(live_err(&self.file, "patch must contain exactly one fn form"));
        }
        let pf = pforms[0];
        let hs = pctx.head_sym(pf);
        let is_fn = hs.map_or(false, |s| pctx.sym_name(s) == "fn");
        if !is_fn {
            return Err(live_err(&self.file, "patch form must be a (fn name ...) definition"));
        }
        let es = pctx.elems_ref(pf);
        let target = match es.get(1).and_then(|s| pctx.sym_of(*s)) {
            Some(s) => pctx.sym_name(s).to_string(),
            None => return Err(live_err(&self.file, "patch fn form needs a name")),
        };
        let form = match self.forms.iter().find(|f| f.name == target) {
            Some(f) => f,
            None => return Err(live_err(&self.file, &format!("no top-level fn {} to patch", target))),
        };
        let (start, end) = (form.start, form.end);
        let mut new_src = String::with_capacity(self.source.len() + fn_src.len());
        new_src.push_str(&self.source[..start]);
        new_src.push_str(fn_src.trim());
        new_src.push_str(&self.source[end..]);

        let mut ctx = Ctx::new();
        let forms = sexpr::parse_file(&mut ctx, &self.file, &new_src).map_err(|e| pipe_err(e.line(&ctx)))?;
        let mut fuel = Fuel::default();
        let module = check::compile(&mut ctx, &forms, &mut fuel).map_err(|e| pipe_err(e.line(&ctx)))?;
        let entry = Self::entry_name(&module, &ctx);
        let (obj, stats) = crate::x64::compile_native_entry(&ctx, &module, &entry, false, true, Abi::SysV, false)
            .map_err(|e| pipe_err(e.line(&ctx)))?;
        self.emit_and_flip(&ctx, &module, &obj, &stats)?;
        self.forms = Self::fn_forms(&ctx, &forms);
        self.source = new_src;
        self.ctx = ctx;
        self.module = module;
        // Byte count of the patched fn in the new object.
        let idx = self
            .module
            .entries
            .iter()
            .position(|e| self.ctx.sym_name(e.name) == target)
            .unwrap_or(0);
        let bytes = stats.per_fn.get(idx).map(|s| s.bytes as u32).unwrap_or(0);
        self.stats = stats;
        let _ = self.fn_code_bytes(idx);
        Ok(bytes)
    }

    fn find_entry(&self, name: &str) -> Result<usize, String> {
        self.module
            .entries
            .iter()
            .position(|e| self.ctx.sym_name(e.name) == name)
            .ok_or_else(|| live_err(&self.file, &format!("no fn {}", name)))
    }

    /// Call `name` with integer arguments (SysV, up to 8). The fn must
    /// have only scalar int/pointer params and an int or float return.
    pub fn call(&self, name: &str, args: &[i64]) -> Result<i64, String> {
        let idx = self.find_entry(name)?;
        let e = &self.module.entries[idx];
        if e.ir.is_none() {
            return Err(live_err(&self.file, &format!("fn {} is external", name)));
        }
        if args.len() > 8 {
            return Err(live_err(&self.file, "at most 8 CALL arguments"));
        }
        let mut is_float_ret = false;
        {
            use crate::check::scalar_of;
            for p in &e.params {
                match scalar_of(&self.ctx, p.ty) {
                    Some(s) if !s.float => {}
                    _ => return Err(live_err(&self.file, &format!("fn {} has non-integer params (CALL unsupported)", name))),
                }
            }
            match scalar_of(&self.ctx, e.ret) {
                Some(s) if s.float => is_float_ret = true,
                Some(_) => {}
                None if e.ret == crate::check::unit_ty() => {}
                _ => return Err(live_err(&self.file, &format!("fn {} has aggregate return (CALL unsupported)", name))),
            }
        }
        let addr = self.slot(idx).load(Ordering::Acquire);
        if addr == 0 {
            return Err(live_err(&self.file, &format!("fn {} has no compiled code (unreachable)", name)));
        }
        let mut a = [0i64; 8];
        a[..args.len()].copy_from_slice(args);
        if is_float_ret {
            let f: extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64) -> f64 =
                unsafe { std::mem::transmute(addr as usize) };
            Ok(f(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]).to_bits() as i64)
        } else {
            let f: extern "C" fn(i64, i64, i64, i64, i64, i64, i64, i64) -> i64 =
                unsafe { std::mem::transmute(addr as usize) };
            Ok(f(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]))
        }
    }

    /// xray-style one-line stats for `name` from the last compile.
    pub fn xray(&self, name: &str) -> Result<String, String> {
        let idx = self.find_entry(name)?;
        let s = self.stats.per_fn.get(idx).cloned().unwrap_or_default();
        Ok(format!(
            "OK|fn={} insns={} bytes={} stk_bytes={} spills={} calls={} traps={} simd_loops={}",
            name, s.insns, s.bytes, s.stk_bytes, s.spills, s.calls, s.traps, s.simd_loops
        ))
    }

    pub fn fn_names(&self) -> Vec<String> {
        self.module.entries.iter().map(|e| self.ctx.sym_name(e.name).to_string()).collect()
    }
}

impl Drop for LiveRuntime {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            munmap(self.slab as *mut std::ffi::c_void, SLAB_SIZE);
            munmap(self.slots as *mut std::ffi::c_void, MAX_FNS * 8);
        }
    }
}

fn parse_call_arg(tok: &str) -> Result<i64, String> {
    if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).map_err(|_| format!("bad integer {}", tok))
    } else {
        tok.parse::<i64>().map_err(|_| format!("bad integer {}", tok))
    }
}

/// `larp live <file>`: line protocol on stdin —
/// `PATCH <fn-form>`, `CALL <fn> [int...]`, `XRAY <fn>`, `QUIT`.
pub fn run_cli(args: &[String]) -> i32 {
    let path = match args.first() {
        Some(p) => p.clone(),
        None => {
            eprintln!("ERR|E000|-:0:0|usage|usage: larp live <file>");
            return 1;
        }
    };
    let src = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string()));
            return 1;
        }
    };
    let mut rt = match LiveRuntime::load_source(&path, &src) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{}", e);
            return 1;
        }
    };
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let mut it = t.splitn(2, char::is_whitespace);
        let cmd = it.next().unwrap_or("");
        let rest = it.next().unwrap_or("").trim();
        let out: String = match cmd {
            "QUIT" => break,
            "PATCH" => match rt.patch(rest) {
                Ok(bytes) => format!("OK|{}", bytes),
                Err(e) => e,
            },
            "CALL" => {
                let mut parts = rest.split_whitespace();
                let name = parts.next().unwrap_or("");
                if name.is_empty() {
                    "ERR|E000|-:0:0|live|CALL needs a fn name".to_string()
                } else {
                    let mut argv: Vec<i64> = Vec::new();
                    let mut bad: Option<String> = None;
                    for tok in parts {
                        match parse_call_arg(tok) {
                            Ok(v) => argv.push(v),
                            Err(e) => {
                                bad = Some(e);
                                break;
                            }
                        }
                    }
                    match bad {
                        Some(e) => live_err(&path, &e),
                        None => match rt.call(name, &argv) {
                            Ok(v) => format!("OK|{}", v),
                            Err(e) => e,
                        },
                    }
                }
            }
            "XRAY" => {
                let name = rest.split_whitespace().next().unwrap_or("");
                match rt.xray(name) {
                    Ok(s) => s,
                    Err(e) => e,
                }
            }
            _ => format!("ERR|E000|{}:0:0|live|unknown command {}", path, sanitize(cmd)),
        };
        println!("{}", out);
        let _ = stdout.flush();
    }
    0
}
