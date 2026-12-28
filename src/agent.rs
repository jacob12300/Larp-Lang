//! Agent-facing CLI: `spec`, `xray`, `ctx`, `patch` (M3).
//! Compact, machine-oriented output; errors stay one `ERR|...` line.

use crate::check::{self, Module};
use crate::{Ctx, Fuel, SpanId};

pub const SPEC: &str = "\
LARP language spec (single-file .lrp, two stages).\n\
\n\
PHASES. Stage0 (reader/evaluator): `(def name expr)`, `(meta name [params & rest] body)` macros, quasiquote `, @ ,_ ?` splices; fuel-bounded. Stage1 (checker -> IR -> backends): top-level `type`, `fn`, `const`, `ext`, `(check expr)`; `#(...)` quotes Stage0 form. Expansion runs before checking; macros cannot see Stage1 types.\n\
\n\
SYNTAX. S-expressions: `(...)` lists, `[...]` brackets (array literals, fixed-type `[N]T`, slice type `[T]`), symbols, ints, floats. Comments `;...`. Postfix `?` = try-propagate, `~name`/`^name` argument markers.\n\
\n\
TYPES. Scalars: `u8 u16 u32 u64 usize` (unsigned), `i8..i64 isize` (signed), sub-byte `u1..u63/i..` (wire suffix `le`/`be` on 16/32/64-bit: `u32le`), `bool`=u1, `f32 f64`, `ptr`/`volptr` (only under `~sys`). Aggregates: `(type S (f T) ...)` struct (fields byte/bit packed per layout; explicit `(_ uN)` pads; `:tight` packs fully; missing mandatory pad = E014), sums `(type S (A T) | (B) | ...)` contiguous tag+payload, `[N]T` fixed array, `[T]` slice (16B {ptr,len}), `(soa N T)`/`(aos N T)` heap containers (N may be a variable), `()` unit. No implicit widening; literals default i64 unless annotated `(as e T)`.\n\
\n\
LAYOUT. Struct size = sum of field bytes (sub-byte fields share bytes bit-wise, LE bit order; >=8-bit fields byte-aligned unless `:tight`); SoA columns: pow2-width ints = packed bit columns, odd fast = 8B/elem, odd tight = packed bits, floats = N*(bits/8); AoS elements contiguous; slices 16B.\n\
\n\
CONTROL/SEQUENCES. `(if c a b)`, `(do ...)`, `(let [x e ...] body...)`, `(def x e)` (statement), `(set place e)`, `(for i n body)` (i:usize 0..n), `(return e)`, `(match e (pat bind...)...)` exhaustive (E023), `ok`/`err`/`some`/`none` sum ctors, `(get obj field)`, `(obj idx)` indexing, `(len x)`, `(slice arr)`, `(soa n T)`/`(aos n T)` allocation, casts `(as e T)`, builtins `fields`/`field-info` (reflection, Stage1 types need quoted symbol).\n\
\n\
OPS. `+ - * /` trapping checked; `+% -% *%` wrapping; `+| -| *|` saturating; `and or xor`; `shl lsr asr`; comparisons `= != < > <= >=`, boolean `not`. Arithmetic on ints/floats per above; integer division traps on 0 and INT_MIN/-1.\n\
\n\
EXCLUSIVITY/LINEARITY. Params: `name` read, `~name` mut (passed `(f ~x)`; mutating a read binding = E020; double-mut alias in one call = E020; passing ~ of a value = E025), `^name` move (linear types: structs/sums/containers unless Copy scalars; use-after-move = E021). Unaddressable places (SoA elems, sub-byte/tight fields, temporary roots) cannot be ~ targets (E022).\n\
\n\
ERRORS. One line `ERR|E0xx|file:line:col|rule|message`. E001-E005 parse; E006 raw w/o ~sys; E010 undefined; E011 duplicate; E012 arity; E014 missing pad; E015 type; E016 literal range; E017 shape; E020 exclusivity; E021 linear; E022 unaddressable; E023 non-exhaustive match; E025 escaping ref/slice; E026 typed hole `_?` (reports goal type, scope, live linear obligations, fitting fns); E104 bad form; E201-E203 eval; E900 no entry; E901/E902 external fn in native build.\n\
\n\
CLI. `larp parse|fmt|expand|eval|check|emit-c <file>`; `larp build [--freestanding] [--entry N] [--no-opt] [-o out] <file>` (static ELF64; traps exit 101 overflow/102 div0/103 bounds/104 check); `larp run [--native] [--no-opt] <file>` (C11 oracle by default; signal deaths reported as 128+sig); agent: `larp spec`, `larp xray <file> [fn]`, `larp ctx <file> <sym>`, `larp patch <file> <sym> [--from path]`.\n\
\n\
CONSTANTS. `(const name T :section \".rodata\" expr)` evaluated at check time; array consts indexed by literal (materialised) or variable (whole array materialised, bounds-checked load); C backend emits `section(\".rodata\")`, native serializes to ELF rodata.\n";

fn fail1(msg: String) -> i32 {
    let msg: String = msg.chars().map(|c| if c == '|' || c == '\n' { ' ' } else { c }).collect();
    eprintln!("{}", msg);
    1
}

/// Dispatch agent subcommands. Returns process exit code.
pub fn dispatch(cmd: &str, args: &[String]) -> i32 {
    match cmd {
        "spec" => {
            print!("{}", SPEC);
            0
        }
        "xray" => xray(args),
        "ctx" => ctx_cmd(args),
        "patch" => patch_cmd(args),
        _ => fail1("ERR|E000|-:0:0|usage|unknown agent command".to_string()),
    }
}

fn load_module(path: &str) -> Result<(Ctx, String, Module), String> {
    let src = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => return Err(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string()))),
    };
    let mut ctx = Ctx::new();
    let forms = match crate::sexpr::parse_file(&mut ctx, path, &src) {
        Ok(f) => f,
        Err(e) => return Err(e.line(&ctx)),
    };
    let forms = match crate::resolve_imports(&mut ctx, path, forms) {
        Ok(f) => f,
        Err(e) => return Err(e),
    };
    let mut fuel = Fuel::default();
    match check::compile(&mut ctx, &forms, &mut fuel) {
        Ok(m) => Ok((ctx, src, m)),
        Err(e) => Err(e.line(&ctx)),
    }
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c == '|' || c == '\n' || c == '\r' { ' ' } else { c }).collect()
}

fn entry_for(ctx: &Ctx, module: &Module, prefer: Option<&str>) -> Option<String> {
    let exists = |name: &str| module.entries.iter().any(|e| ctx.sym_name(e.name) == name);
    if let Some(p) = prefer {
        if exists(p) {
            return Some(p.to_string());
        }
    }
    for cand in ["main", "kernel"] {
        if exists(cand) {
            return Some(cand.to_string());
        }
    }
    module
        .entries
        .iter()
        .find(|e| e.lib.is_none())
        .map(|e| ctx.sym_name(e.name).to_string())
        .or_else(|| module.entries.first().map(|e| ctx.sym_name(e.name).to_string()))
}

fn reachable_set(ctx: &Ctx, module: &Module, entry: &str) -> std::collections::HashSet<usize> {
    let mut live = std::collections::HashSet::new();
    let mut stack: Vec<usize> = Vec::new();
    if let Some(i) = module.entries.iter().position(|e| ctx.sym_name(e.name) == entry) {
        stack.push(i);
    }
    for c in &module.checks {
        stack.push(*c as usize);
    }
    while let Some(i) = stack.pop() {
        if !live.insert(i) {
            continue;
        }
        if let Some(ir) = &module.entries[i].ir {
            for b in &ir.blocks {
                for ins in &b.ops {
                    if let crate::ir::Op::Call { target, .. } = &ins.op {
                        stack.push(*target as usize);
                    }
                }
            }
        }
    }
    live
}

fn xray(args: &[String]) -> i32 {
    if args.is_empty() || args.len() > 2 {
        return fail1("ERR|E000|-:0:0|usage|usage: larp xray <file> [fn]".to_string());
    }
    let path = &args[0];
    let only = args.get(1).map(|s| s.as_str());
    let (ctx, _src, mut module) = match load_module(path) {
        Ok(v) => v,
        Err(e) => return fail1(e),
    };
    crate::opt::optimize_module(&ctx, &mut module);
    let Some(entry) = entry_for(&ctx, &module, only) else {
        return fail1(format!("ERR|E900|{}:0:0|entry|no functions to compile", path));
    };
    let (obj, stats) = match crate::x64::compile_native_entry(&ctx, &module, &entry, false, true, crate::regalloc::Abi::SysV, false) {
        Ok(v) => v,
        Err(e) => return fail1(e.line(&ctx)),
    };
    let elf_len = crate::elf::assemble(&obj, false).len();
    let reach = reachable_set(&ctx, &module, &entry);
    println!("elf_bytes={}", elf_len);
    println!("rodata_bytes={}", stats.rodata_bytes);
    for (i, e) in module.entries.iter().enumerate() {
        let name = ctx.sym_name(e.name).to_string();
        if let Some(o) = only {
            if name != o {
                continue;
            }
        }
        let st = &stats.per_fn[i];
        let insns = e
            .ir
            .as_ref()
            .map(|ir| ir.blocks.iter().map(|b| b.ops.len()).sum::<usize>())
            .unwrap_or(0);
        let reachable = if reach.contains(&i) { 1 } else { 0 };
        println!(
            "fn={} insns={} bytes={} stk_bytes={} spills={} calls={} traps={} simd_loops={} rodata_bytes={} reachable={}",
            name, insns, st.bytes, st.stk_bytes, st.spills, st.calls, st.traps, st.simd_loops, stats.rodata_bytes, reachable
        );
    }
    if let Some(o) = only {
        if !module.entries.iter().any(|e| ctx.sym_name(e.name) == o) {
            return fail1(format!("ERR|E010|{}:0:0|undefined|no function {}", path, o));
        }
    }
    0
}

fn top_def_name(ctx: &Ctx, form: crate::SexpId) -> Option<(String, String)> {
    // (kind, name) for fn/ext/const/type top-level forms.
    let head = ctx.head_sym(form)?;
    let kind = ctx.sym_name(head).to_string();
    if !matches!(kind.as_str(), "fn" | "ext" | "const" | "type") {
        return None;
    }
    let es = ctx.elems_ref(form);
    let nm = ctx.sym_of(*es.get(1)?)?;
    Some((kind, ctx.sym_name(nm).to_string()))
}

fn ctx_cmd(args: &[String]) -> i32 {
    if args.len() != 2 {
        return fail1("ERR|E000|-:0:0|usage|usage: larp ctx <file> <sym>".to_string());
    }
    let (path, sym) = (args[0].as_str(), args[1].as_str());
    let src = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => return fail1(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string()))),
    };
    let mut ctx = Ctx::new();
    let forms = match crate::sexpr::parse_file(&mut ctx, path, &src) {
        Ok(f) => f,
        Err(e) => return fail1(e.line(&ctx)),
    };
    // Expanded forms (for the Stage-1 core view).
    let expanded = {
        let env = crate::eval::std_env(&mut ctx);
        let mut fuel = Fuel::default();
        match crate::eval::expand(&mut ctx, &forms, env, &mut fuel) {
            Ok(x) => x,
            Err(e) => return fail1(e.line(&ctx)),
        }
    };
    // Find the expanded definition.
    let mut found: Option<(usize, String, crate::SexpId)> = None; // (expanded index, kind, form)
    for (i, f) in expanded.iter().enumerate() {
        if let Some((kind, nm)) = top_def_name(&ctx, *f) {
            if nm == sym {
                found = Some((i, kind, *f));
                break;
            }
        }
    }
    let Some((eidx, kind, eform)) = found else {
        return fail1(format!("ERR|E010|{}:0:0|undefined|no top-level symbol {}", path, sym));
    };
    // Pair expanded form with its surface form: both lists drop `meta`
    // forms; macro-call forms expand 1:1, so position pairing works.
    let is_meta = |f: crate::SexpId| ctx.head_sym(f).map_or(false, |s| ctx.sym_name(s) == "meta");
    let surf_cands: Vec<crate::SexpId> = forms.iter().copied().filter(|f| !is_meta(*f)).collect();
    let exp_cands: Vec<crate::SexpId> = expanded.iter().copied().filter(|f| !is_meta(*f)).collect();
    let epos = exp_cands.iter().position(|f| *f == eform).unwrap_or(usize::MAX);
    let surface_form = if epos < surf_cands.len() {
        surf_cands[epos]
    } else {
        forms
            .iter()
            .copied()
            .find(|f| top_def_name(&ctx, *f).map_or(false, |(_, n)| n == sym))
            .unwrap_or(eform)
    };
    // Module for signature/callees/callers (Surface forms re-expanded by compile).
    let mut fuel = Fuel::default();
    let module = match check::compile(&mut ctx, &forms, &mut fuel) {
        Ok(m) => m,
        Err(e) => return fail1(e.line(&ctx)),
    };
    let (sig, layout, callees, callers) = describe(ctx_ref(&ctx), &module, &kind, sym);
    println!("sym={}", sym);
    println!("kind={}", kind);
    println!("sig={}", sig);
    println!("layout={}", layout);
    println!("surface={}", crate::sexpr::fmt(&ctx, surface_form));
    println!("expanded={}", crate::sexpr::fmt(&ctx, eform));
    println!("callees={}", if callees.is_empty() { "-".to_string() } else { callees.join(",") });
    println!("callers={}", if callers.is_empty() { "-".to_string() } else { callers.join(",") });
    let _ = eidx;
    0
}

fn ctx_ref(ctx: &Ctx) -> &Ctx {
    ctx
}

fn describe(ctx: &Ctx, module: &Module, kind: &str, sym: &str) -> (String, String, Vec<String>, Vec<String>) {
    match kind {
        "fn" | "ext" => {
            let idx = module.entries.iter().position(|e| ctx.sym_name(e.name) == sym);
            let Some(idx) = idx else { return ("?".into(), "?".into(), vec![], vec![]) };
            let e = &module.entries[idx];
            let mut ps: Vec<String> = Vec::new();
            let mut psz: Vec<String> = Vec::new();
            for p in &e.params {
                let m = match p.mode {
                    crate::ir::Mode::Mut => "~",
                    crate::ir::Mode::Move => "^",
                    crate::ir::Mode::Read => "",
                };
                ps.push(format!("({}{} {})", m, ctx.sym_name(p.name), check::ty_name(ctx, p.ty)));
                let psz_str = match &ctx.types[p.ty.0 as usize] {
                    // Symbolic-length containers are passed as pointers.
                    crate::check::TypeInfo::Soa { len: crate::check::LenForm::Sym(_), .. }
                    | crate::check::TypeInfo::Aos { len: crate::check::LenForm::Sym(_), .. } => "8".to_string(),
                    _ => check::type_size(ctx, p.ty).to_string(),
                };
                psz.push(psz_str);
            }
            let sig = format!("(fn {} [{}] {})", sym, ps.join(" "), check::ty_name(ctx, e.ret));
            let layout = format!("ret_bytes={} param_bytes=[{}]", check::type_size(ctx, e.ret), psz.join(","));
            let mut callees: Vec<String> = Vec::new();
            let mut callers: Vec<String> = Vec::new();
            if let Some(ir) = &e.ir {
                for b in &ir.blocks {
                    for ins in &b.ops {
                        if let crate::ir::Op::Call { target, .. } = &ins.op {
                            let tn = ctx.sym_name(module.entries[*target as usize].name).to_string();
                            if !callees.contains(&tn) {
                                callees.push(tn);
                            }
                        }
                    }
                }
            }
            for (oi, oe) in module.entries.iter().enumerate() {
                if oi == idx {
                    continue;
                }
                if let Some(ir) = &oe.ir {
                    let hit = ir.blocks.iter().flat_map(|b| &b.ops).any(|ins| matches!(&ins.op, crate::ir::Op::Call { target, .. } if *target as usize == idx));
                    if hit {
                        callers.push(ctx.sym_name(oe.name).to_string());
                    }
                }
            }
            (sig, layout, callees, callers)
        }
        "const" => {
            let Some(c) = module.consts.iter().find(|c| ctx.sym_name(c.name) == sym) else {
                return ("?".into(), "?".into(), vec![], vec![]);
            };
            (
                format!("(const {} {})", sym, check::ty_name(ctx, c.ty)),
                format!("bytes={}", check::type_size(ctx, c.ty)),
                vec![],
                vec![],
            )
        }
        "type" => {
            // Layout from the type registry if the name resolves to a struct.
            let mut layout = String::new();
            for (i, t) in ctx.types.iter().enumerate() {
                if let check::TypeInfo::Struct(st) = t {
                    if ctx.sym_name(st.name) == sym {
                        let fields: Vec<String> = st
                            .fields
                            .iter()
                            .map(|f| format!("{}:{}@{}+{}", ctx.sym_name(f.name), check::ty_name(ctx, f.ty), f.bit_off, f.bits))
                            .collect();
                        layout = format!("size={} align={} fields=[{}]", st.size, st.align, fields.join(","));
                        let _ = i;
                        break;
                    }
                }
            }
            (format!("(type {} ...)", sym), if layout.is_empty() { "?".into() } else { layout }, vec![], vec![])
        }
        _ => ("?".into(), "?".into(), vec![], vec![]),
    }
}

fn validate_candidate(path: &str, cand_src: &str, sym: &str) -> Result<(), String> {
    let mut ctx = Ctx::new();
    let forms = crate::sexpr::parse_file(&mut ctx, path, cand_src).map_err(|e| e.line(&ctx))?;
    let mut fuel = Fuel::default();
    let mut module = check::compile(&mut ctx, &forms, &mut fuel).map_err(|e| e.line(&ctx))?;
    let defined = module.entries.iter().any(|e| ctx.sym_name(e.name) == sym)
        || module.consts.iter().any(|c| ctx.sym_name(c.name) == sym)
        || ctx.types.iter().any(|t| matches!(t, check::TypeInfo::Struct(st) if ctx.sym_name(st.name) == sym));
    if !defined {
        return Err(format!("ERR|E010|{}:0:0|undefined|patch does not define {}", path, sym));
    }
    crate::opt::optimize_module(&ctx, &mut module);
    let Some(entry) = entry_for(&ctx, &module, None) else {
        return Err(format!("ERR|E900|{}:0:0|entry|no entry function after patch", path));
    };
    let (obj, _stats) = crate::x64::compile_native_entry(&ctx, &module, &entry, false, true, crate::regalloc::Abi::SysV, false).map_err(|e| e.line(&ctx))?;
    let _ = crate::elf::assemble(&obj, false);
    Ok(())
}

fn patch_cmd(args: &[String]) -> i32 {
    // patch <file> <sym> [--from <path>]
    if args.len() < 2 {
        return fail1("ERR|E000|-:0:0|usage|usage: larp patch <file> <sym> [--from path]".to_string());
    }
    let (path, sym) = (args[0].clone(), args[1].clone());
    let mut from: Option<String> = None;
    let mut i = 2usize;
    while i < args.len() {
        match args[i].as_str() {
            "--from" => {
                if i + 1 >= args.len() {
                    return fail1("ERR|E000|-:0:0|usage|--from needs a path".to_string());
                }
                from = Some(args[i + 1].clone());
                i += 2;
            }
            other => {
                return fail1(format!("ERR|E000|{}:0:0|usage|unexpected patch argument {}", path, sanitize(other)));
            }
        }
    }
    let src = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => return fail1(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string()))),
    };
    // Locate the top-level form defining sym and its byte span.
    let (start, end) = {
        let mut c0 = Ctx::new();
        let forms = match crate::sexpr::parse_file(&mut c0, &path, &src) {
            Ok(f) => f,
            Err(e) => return fail1(e.line(&c0)),
        };
        let mut found: Option<(usize, usize)> = None;
        for f in &forms {
            if top_def_name(&c0, *f).map_or(false, |(_, n)| n == sym) {
                let sp = c0.span(*f);
                let s = &c0.spans[sp.0 as usize];
                found = Some((s.start as usize, s.end as usize));
                break;
            }
        }
        match found {
            Some(v) => v,
            None => return fail1(format!("ERR|E010|{}:0:0|undefined|no top-level symbol {} to patch", path, sym)),
        }
    };
    let repl = match &from {
        Some(p) => match std::fs::read_to_string(p) {
            Ok(s) => s,
            Err(e) => return fail1(format!("ERR|E000|{}:0:0|io|{}", p, sanitize(&e.to_string()))),
        },
        None => {
            use std::io::Read;
            let mut s = String::new();
            match std::io::stdin().read_to_string(&mut s) {
                Ok(_) => s,
                Err(e) => return fail1(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string()))),
            }
        }
    };
    let repl = repl.trim();
    if repl.is_empty() {
        return fail1(format!("ERR|E000|{}:0:0|usage|empty patch for {}", path, sym));
    }
    let mut cand = String::with_capacity(src.len() + repl.len());
    cand.push_str(&src[..start]);
    cand.push_str(repl);
    cand.push_str(&src[end..]);
    // Validate before touching the file: parse+expand+check+opt+native build.
    if let Err(e) = validate_candidate(&path, &cand, &sym) {
        return fail1(e);
    }
    // Atomic replace: temp file in the same directory + rename.
    let ppath = std::path::Path::new(&path);
    let dir = ppath.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| ".".into());
    let base = ppath.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "file".into());
    let tmp = dir.join(format!(".{}.larp-tmp-{}", base, std::process::id()));
    if let Err(e) = std::fs::write(&tmp, &cand) {
        return fail1(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string())));
    }
    {
        if let Ok(f) = std::fs::OpenOptions::new().append(true).open(&tmp) {
            let _ = f.sync_all();
        }
    }
    if let Err(e) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        return fail1(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string())));
    }
    println!("ok {}", sym);
    0
}

pub fn span_of(ctx: &Ctx, id: crate::SexpId) -> SpanId {
    ctx.span(id)
}
