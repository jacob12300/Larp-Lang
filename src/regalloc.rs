//! Loop-weighted linear-scan register allocation over the RPO blocks of
//! `src/ir.rs`. The allocator is target-descriptor driven (`RegSet`) so a
//! future AArch64 backend can reuse the algorithm with a different pool
//! description. Variables are unified: `0..n_slots` are locals, the rest
//! are SSA values. Classes (GPR / XMM / memory-home) are decided by the
//! caller; this module only assigns physical registers or spill slots to
//! the GPR/XMM classes.
use crate::ir::*;
use crate::TypeId;

// Hardware register numbers (x86-64 encoding order).
pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RDX: u8 = 2;
pub const RBX: u8 = 3;
pub const RSP: u8 = 4;
pub const RBP: u8 = 5;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const R8: u8 = 8;
pub const R9: u8 = 9;
pub const R10: u8 = 10;
pub const R11: u8 = 11;

/// Calling convention of the target being generated for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Abi {
    /// System V AMD64 (Linux): int args rdi,rsi,rdx,rcx,r8,r9; xmm0-7;
    /// NO shadow space; red zone present (unused by our frames).
    SysV,
    /// Windows x64 (Microsoft ABI): int args rcx,rdx,r8,r9; xmm0-3;
    /// 32-byte shadow space; NO red zone; xmm6-15 callee-saved.
    Win64,
    /// AAPCS64 (Linux/macOS ARM64): independent int/float arg counters
    /// (x0-x7 / v0-v7), stack args in 8-byte slots (Darwin packs
    /// sub-32-bit stack args at natural alignment — a macOS-only
    /// wrinkle the AArch64 emitter handles via its OS flavour).
    AAPCS64,
    /// Windows ARM64: single positional arg counter (position decides
    /// register class, first 8 in x0-x7/v0-v7), no shadow space.
    WinArm64,
}

/// Target register pools. `scratch_*` are reserved temporaries the emitter
/// may clobber freely (never allocated), which keeps spill shuffles and
/// fixed-register instructions (div, shifts, string ops) simple.
#[derive(Clone, Debug)]
pub struct RegSet {
    pub abi: Abi,
    pub gpr: Vec<u8>,
    pub xmm: Vec<u8>,
    pub scratch_gpr: [u8; 2],
    pub scratch_xmm: [u8; 2],
    pub caller_gpr: Vec<u8>,
    pub callee_gpr: Vec<u8>,
    /// Callee-saved XMM registers (Win64: xmm6-15; the emitter saves and
    /// restores all of them in every Win64 prologue/epilogue, so the
    /// allocator may keep call-crossing values there). Empty for SysV.
    pub callee_xmm: Vec<u8>,
    /// Argument registers in positional order.
    pub int_params: Vec<u8>,
    pub float_params: Vec<u8>,
}

impl RegSet {
    /// SysV AMD64: caller-saved rax..r9, callee-saved rbx/r12-r15,
    /// r10/r11 reserved scratch; xmm0-13 allocatable, xmm14/15 scratch.
    pub fn sysv_amd64() -> RegSet {
        RegSet {
            abi: Abi::SysV,
            gpr: vec![RAX, RCX, RDX, RBX, RSI, RDI, R8, R9, 12, 13, 14, 15],
            xmm: (0..14).collect(),
            scratch_gpr: [R10, R11],
            scratch_xmm: [14, 15],
            caller_gpr: vec![RAX, RCX, RDX, RSI, RDI, R8, R9],
            callee_gpr: vec![RBX, 12, 13, 14, 15],
            callee_xmm: Vec::new(),
            int_params: vec![RDI, RSI, RDX, RCX, R8, R9],
            float_params: (0..8).collect(),
        }
    }
    /// Win64 (Microsoft x64): int args rcx,rdx,r8,r9; float args xmm0-3;
    /// callee-saved rbx/rdi/rsi/r12-r15 + xmm6-15 (saved by the emitter);
    /// r10/r11 reserved scratch as on SysV.
    pub fn win64_amd64() -> RegSet {
        RegSet {
            abi: Abi::Win64,
            gpr: vec![RAX, RCX, RDX, RBX, RSI, RDI, R8, R9, 12, 13, 14, 15],
            xmm: (0..14).collect(),
            scratch_gpr: [R10, R11],
            scratch_xmm: [14, 15],
            caller_gpr: vec![RAX, RCX, RDX, R8, R9],
            callee_gpr: vec![RBX, RSI, RDI, 12, 13, 14, 15],
            callee_xmm: (6..14).collect(),
            int_params: vec![RCX, RDX, R8, R9],
            float_params: (0..4).collect(),
        }
    }
    /// AArch64 (AAPCS64 / Windows ARM64): caller-saved x0-x15,
    /// callee-saved x19-x28; x16/x17 reserved scratch, x18 NEVER in
    /// the pool (platform-reserved on macOS/Windows; kept out on
    /// Linux too), x29 (fp) / x30 (lr) excluded. SIMD: v0-v7 and
    /// v16-v29 allocatable, v30/v31 scratch; v8-v15 untouched
    /// (callee-saved low halves on AAPCS64 — the emitter simply never
    /// allocates them, keeping full-width NEON values call-safe).
    pub fn aarch64(abi: Abi) -> RegSet {
        RegSet {
            abi,
            gpr: (0..16).chain(19..29).collect(),
            xmm: (0..8).chain(16..30).collect(),
            scratch_gpr: [16, 17],
            scratch_xmm: [30, 31],
            caller_gpr: (0..16).collect(),
            callee_gpr: (19..29).collect(),
            callee_xmm: Vec::new(),
            int_params: (0..8).collect(),
            float_params: (0..8).collect(),
        }
    }
    pub fn is_callee(&self, r: u8) -> bool {
        self.callee_gpr.contains(&r)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Loc {
    Gpr(u8),
    Xmm(u8),
    /// Spill slot index (8-byte units) in the caller's spill area.
    Spill(u32),
    /// Memory-home variable (aggregates, arrays, address-taken slots);
    /// the emitter owns its frame offset.
    Mem,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Hint {
    Gpr(u8),
    Xmm(u8),
}

/// Per-variable classification supplied by the emitter.
pub struct VarClass {
    pub n_slots: usize,
    pub n_params: usize,
    /// len = n_slots + n_vals; true for XMM-classified vars.
    pub float: Vec<bool>,
    /// len = n_slots + n_vals; true for memory-home vars.
    pub mem: Vec<bool>,
    /// len = n_slots + n_vals; true when this var is defined by an
    /// instruction that calls the allocation stub (a FieldLd of a
    /// slice-typed field materialises a fresh header), so values
    /// live across it must avoid caller-saved GPRs like Alloc/Slice.
    pub def_allocs: Vec<bool>,
    /// Preferred physical register per param slot (ABI locations).
    pub param_hints: Vec<Option<Hint>>,
}

pub struct AllocOut {
    pub locs: Vec<Loc>,
    /// Callee-saved GPRs actually assigned somewhere (push order).
    pub callee_saved: Vec<u8>,
    pub spill_count: u32,
}

struct Interval {
    var: u32,
    start: u32,
    end: u32,
    weight: u64,
    hint: Option<Loc>,
    /// Live across a call instruction point: caller-saved registers
    /// would be clobbered, so only callee-saved GPRs may hold it.
    crosses_call: bool,
    /// Live across an Alloc (internal stub call): the stub clobbers
    /// caller-saved GPRs but preserves XMM registers, so only GPR
    /// intervals are restricted.
    crosses_alloc: bool,
}

fn rpo_order(f: &IrFn) -> Vec<usize> {
    let n = f.blocks.len();
    let mut order = Vec::new();
    if n == 0 {
        return order;
    }
    let mut seen = vec![false; n];
    let mut post: Vec<usize> = Vec::new();
    let mut stack: Vec<(usize, bool)> = vec![(0, false)];
    while let Some((b, done)) = stack.pop() {
        if done {
            post.push(b);
            continue;
        }
        if b >= n || seen[b] {
            continue;
        }
        seen[b] = true;
        stack.push((b, true));
        if let Some(t) = &f.blocks[b].term {
            match t {
                Term::Jmp(x) => stack.push((*x, false)),
                Term::Br { t: tt, f: ff, .. } => {
                    stack.push((*tt, false));
                    stack.push((*ff, false));
                }
                Term::JumpTable { targets, default, .. } => {
                    for t in targets {
                        stack.push((*t, false));
                    }
                    stack.push((*default, false));
                }
                Term::Ret(_) => {}
            }
        }
    }
    order = post.iter().rev().copied().collect();
    for i in 0..n {
        if !seen[i] {
            order.push(i);
        }
    }
    order
}

fn succs(f: &IrFn, b: usize) -> Vec<usize> {
    match &f.blocks[b].term {
        Some(Term::Jmp(x)) => vec![*x],
        Some(Term::Br { t, f: ff, .. }) => vec![*t, *ff],
        Some(Term::JumpTable { targets, default, .. }) => {
            let mut v = targets.clone();
            v.push(*default);
            v
        }
        _ => Vec::new(),
    }
}

/// Loop depth per block via natural loops of RPO back edges.
fn loop_depths(f: &IrFn, order: &[usize]) -> Vec<u32> {
    let n = f.blocks.len();
    let mut ridx = vec![usize::MAX; n];
    for (i, b) in order.iter().enumerate() {
        ridx[*b] = i;
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in 0..n {
        for s in succs(f, b) {
            if s < n {
                preds[s].push(b);
            }
        }
    }
    let mut depth = vec![0u32; n];
    for b in 0..n {
        for h in succs(f, b) {
            if h >= n || ridx[h] > ridx[b] {
                continue; // forward edge only; back edge targets header h
            }
            // Natural loop of back edge b -> h.
            let mut members = vec![false; n];
            let mut stack = vec![b];
            members[h] = true;
            while let Some(x) = stack.pop() {
                if members[x] {
                    continue;
                }
                members[x] = true;
                for p in &preds[x] {
                    stack.push(*p);
                }
            }
            for (i, m) in members.iter().enumerate() {
                if *m {
                    depth[i] += 1;
                }
            }
        }
    }
    depth
}

/// Accumulated register-allocation nanoseconds (`--timings`).
pub static REGALLOC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn allocate(f: &IrFn, vc: &VarClass, set: &RegSet) -> AllocOut {
    let t = std::time::Instant::now();
    let out = allocate_inner(f, vc, set);
    REGALLOC_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

fn allocate_inner(f: &IrFn, vc: &VarClass, set: &RegSet) -> AllocOut {
    let nblk = f.blocks.len();
    let nslots = vc.n_slots;
    let nvars = vc.float.len();
    let mut locs = vec![Loc::Mem; nvars];
    if nblk == 0 || nvars == 0 {
        return AllocOut { locs, callee_saved: Vec::new(), spill_count: 0 };
    }
    let order = rpo_order(f);
    let depths = loop_depths(f, &order);

    // Linearize: two points per instruction (use point, def point).
    let mut block_start = vec![0u32; nblk];
    let mut block_end = vec![0u32; nblk];
    let mut ins_point: Vec<Vec<u32>> = vec![Vec::new(); nblk];
    let mut pt_weight: Vec<u64> = Vec::new();
    let mut call_points: Vec<u32> = Vec::new();
    let mut alloc_points: Vec<u32> = Vec::new();
    let mut p = 0u32;
    for b in &order {
        block_start[*b] = p;
        let w = 1u64 << (3 * depths[*b].min(10));
        for ins in &f.blocks[*b].ops {
            ins_point[*b].push(p);
            if matches!(ins.op, Op::Call { .. } | Op::Syscall { .. }) {
                // A syscall clobbers caller-saved registers exactly
                // like a call (plus rcx/r11 on x86-64, both already
                // caller-saved), so it is a full call point.
                call_points.push(p);
            }
            if matches!(ins.op, Op::Alloc { .. } | Op::Slice { .. }) {
                // Slice also calls the allocation stub (16-byte header).
                alloc_points.push(p);
            }
            if let Op::FieldLd { .. } = ins.op {
                if let Some(r) = ins.res {
                    let vi = vc.n_slots as usize + r.0 as usize;
                    if vc.def_allocs.get(vi).copied().unwrap_or(false) {
                        alloc_points.push(p);
                    }
                }
            }
            pt_weight.push(w);
            pt_weight.push(w);
            p += 2;
        }
        // terminator point
        pt_weight.push(w);
        p += 1;
        block_end[*b] = p - 1;
    }
    let var_slot = |s: u32| s;
    let var_val = |v: ValId| nslots as u32 + v.0;

    // Block-level def/use sets.
    let mut buse: Vec<Vec<u32>> = vec![Vec::new(); nblk];
    let mut bdef: Vec<Vec<u32>> = vec![Vec::new(); nblk];
    let add_use = |setv: &mut Vec<u32>, v: u32| {
        if !setv.contains(&v) {
            setv.push(v);
        }
    };
    for b in 0..nblk {
        let mut defined: Vec<u32> = Vec::new();
        for ins in &f.blocks[b].ops {
            match &ins.op {
                Op::Load(s) => {
                    let v = var_slot(*s);
                    if !defined.contains(&v) {
                        add_use(&mut buse[b], v);
                    }
                }
                Op::Store(s, a) => {
                    let v = var_slot(*s);
                    if !defined.contains(&v) {
                        add_use(&mut buse[b], v);
                    }
                    let av = var_val(*a);
                    if !defined.contains(&av) {
                        add_use(&mut buse[b], av);
                    }
                    defined.push(v);
                    if !bdef[b].contains(&v) {
                        bdef[b].push(v);
                    }
                }
                Op::Addr { place } => {
                    if let AddrPlace::Slot(s) = place {
                        let v = var_slot(*s);
                        if !defined.contains(&v) {
                            add_use(&mut buse[b], v);
                        }
                    }
                    for a in ins.op.operands() {
                        let av = var_val(a);
                        if !defined.contains(&av) {
                            add_use(&mut buse[b], av);
                        }
                    }
                }
                _ => {
                    for a in ins.op.operands() {
                        let av = var_val(a);
                        if !defined.contains(&av) {
                            add_use(&mut buse[b], av);
                        }
                    }
                }
            }
            if let Some(r) = ins.res {
                let rv = var_val(r);
                defined.push(rv);
                if !bdef[b].contains(&rv) {
                    bdef[b].push(rv);
                }
            }
        }
        if let Some(t) = &f.blocks[b].term {
            let uses: Vec<ValId> = match t {
                Term::Br { cond, .. } => vec![*cond],
                Term::JumpTable { scrut, .. } => vec![*scrut],
                Term::Ret(v) => vec![*v],
                Term::Jmp(_) => Vec::new(),
            };
            for a in uses {
                let av = var_val(a);
                if !defined.contains(&av) {
                    add_use(&mut buse[b], av);
                }
            }
        }
    }
    // Params are defined at entry.
    for s in 0..vc.n_params.min(nslots) {
        if !buse[0].contains(&(s as u32)) {
            // live-in handled below via def at point 0
        }
        let _ = s;
    }

    // Liveness fixpoint.
    let mut live_in: Vec<Vec<u32>> = vec![Vec::new(); nblk];
    let mut live_out: Vec<Vec<u32>> = vec![Vec::new(); nblk];
    loop {
        let mut changed = false;
        for b in order.iter().rev() {
            let b = *b;
            let mut out: Vec<u32> = Vec::new();
            for s in succs(f, b) {
                for v in &live_in[s] {
                    if !out.contains(v) {
                        out.push(*v);
                    }
                }
            }
            let mut inn: Vec<u32> = buse[b].clone();
            for v in &out {
                if !bdef[b].contains(v) && !inn.contains(v) {
                    inn.push(*v);
                }
            }
            if inn != live_in[b] || out != live_out[b] {
                changed = true;
                live_in[b] = inn;
                live_out[b] = out;
            }
        }
        if !changed {
            break;
        }
    }

    // Intervals.
    let mut starts = vec![u32::MAX; nvars];
    let mut ends = vec![0u32; nvars];
    let upd_start = |starts: &mut Vec<u32>, v: u32, p: u32| {
        if p < starts[v as usize] {
            starts[v as usize] = p;
        }
    };
    let upd_end = |ends: &mut Vec<u32>, v: u32, p: u32| {
        if p > ends[v as usize] {
            ends[v as usize] = p;
        }
    };
    for s in 0..vc.n_params.min(nslots) {
        upd_start(&mut starts, s as u32, 0);
        upd_end(&mut ends, s as u32, 0);
    }
    for b in 0..nblk {
        for v in &live_in[b] {
            upd_start(&mut starts, *v, block_start[b]);
            upd_end(&mut ends, *v, block_end[b]);
        }
        for v in &live_out[b] {
            upd_end(&mut ends, *v, block_end[b]);
        }
        for (i, ins) in f.blocks[b].ops.iter().enumerate() {
            let p_use = ins_point[b][i];
            let p_def = p_use + 1;
            match &ins.op {
                Op::Load(s) => {
                    upd_end(&mut ends, var_slot(*s), p_use);
                }
                Op::Store(s, a) => {
                    upd_start(&mut starts, var_slot(*s), p_def);
                    upd_end(&mut ends, var_slot(*s), p_use);
                    upd_end(&mut ends, var_val(*a), p_use);
                }
                _ => {
                    for a in ins.op.operands() {
                        upd_end(&mut ends, var_val(a), p_use);
                    }
                }
            }
            if let Some(r) = ins.res {
                upd_start(&mut starts, var_val(r), p_def);
                upd_end(&mut ends, var_val(r), p_def);
            }
        }
        if let Some(t) = &f.blocks[b].term {
            let tp = block_end[b];
            match t {
                Term::Br { cond, .. } => upd_end(&mut ends, var_val(*cond), tp),
                Term::JumpTable { scrut, .. } => upd_end(&mut ends, var_val(*scrut), tp),
                Term::Ret(v) => upd_end(&mut ends, var_val(*v), tp),
                Term::Jmp(_) => {}
            }
        }
    }

    // Move hints from Copy ops (result prefers source's register).
    let mut copy_hint: Vec<Option<u32>> = vec![None; nvars];
    for blk in &f.blocks {
        for ins in &blk.ops {
            if let (Op::Copy(a), Some(r)) = (&ins.op, ins.res) {
                copy_hint[var_val(r) as usize] = Some(var_val(*a));
            }
        }
    }

    let mut intervals: Vec<Interval> = Vec::new();
    for v in 0..nvars {
        if vc.mem[v] {
            continue;
        }
        let (s, e) = (starts[v], ends[v]);
        if s == u32::MAX {
            // Never defined nor used (dead unit temp): park at point 0..0.
            intervals.push(Interval { var: v as u32, start: 0, end: 0, weight: 1, hint: None, crosses_call: false, crosses_alloc: false });
            continue;
        }
        let mut w: u64 = 0;
        for p in s..=e.min(pt_weight.len().saturating_sub(1) as u32) {
            w += pt_weight[p as usize];
        }
        let hint = if v < nslots {
            vc.param_hints.get(v).copied().flatten().map(|h| match h {
                Hint::Gpr(r) => Loc::Gpr(r),
                Hint::Xmm(r) => Loc::Xmm(r),
            })
        } else {
            None
        };
        let crosses_call = call_points.iter().any(|&cp| s < cp && cp < e);
        let crosses_alloc = alloc_points.iter().any(|&cp| s < cp && cp < e);
        intervals.push(Interval { var: v as u32, start: s, end: e, weight: w, hint, crosses_call, crosses_alloc });
    }
    intervals.sort_by_key(|i| (i.start, i.var));

    // Pin loop-carried slots (M9 experiment): slots with at least
    // two stores, one inside a nested loop, that stay live through
    // depth>=2 blocks earn callee-saved registers up front, instead
    // of losing the density-based spill choice to short-lived
    // values and round-tripping through frame homes every
    // iteration (dispatch-loop pc/acc patterns).
    let mut pinned_vars: Vec<u32> = Vec::new();
    let mut pinned_regs: Vec<u8> = Vec::new();
    {
        let mut slot_uw = vec![0u64; nslots];
        let mut stores_total = vec![0u32; nslots];
        let mut stores_in_loop = vec![0u32; nslots];
        for b in 0..nblk {
            for (i, ins) in f.blocks[b].ops.iter().enumerate() {
                let w = pt_weight.get(ins_point[b][i] as usize).copied().unwrap_or(1);
                match &ins.op {
                    Op::Load(s) => {
                        slot_uw[*s as usize] += w;
                    }
                    Op::Store(s, _) => {
                        slot_uw[*s as usize] += w;
                        stores_total[*s as usize] += 1;
                        if depths[b] >= 1 {
                            stores_in_loop[*s as usize] += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut hot = vec![false; nslots];
        for b in 0..nblk {
            if depths[b] >= 2 {
                for v in live_in[b].iter().chain(live_out[b].iter()) {
                    if (*v as usize) < nslots {
                        hot[*v as usize] = true;
                    }
                }
            }
        }
        let mut cand: Vec<u32> = (0..nslots as u32)
            .filter(|&v| {
                let v = v as usize;
                hot[v]
                    && !vc.mem[v]
                    && !vc.float[v]
                    && slot_uw[v] > 0
                    && stores_total[v] >= 2
                    && stores_in_loop[v] >= 1
            })
            .collect();
        cand.sort_by_key(|&v| std::cmp::Reverse(slot_uw[v as usize]));
        let kmax = set.callee_gpr.len().min(2);
        for (i, v) in cand.into_iter().take(kmax).enumerate() {
            let r = set.callee_gpr[i];
            locs[v as usize] = Loc::Gpr(r);
            pinned_vars.push(v);
            pinned_regs.push(r);
        }
    }

    let mut spill_count: u32 = 0;
    let mut scan = |ivs: &mut Vec<Interval>, pool: &[u8], callee_pool: &[u8], alloc_restricts: bool, mk: &dyn Fn(u8) -> Loc| {
        // free stack: callee-saved at bottom so caller-saved pops first.
        let mut free: Vec<u8> = Vec::new();
        for r in pool.iter().rev() {
            free.push(*r);
        }
        let mut active: Vec<usize> = Vec::new(); // indices into ivs
        for ci in 0..ivs.len() {
            let cur_start = ivs[ci].start;
            // expire
            let mut i = 0;
            while i < active.len() {
                let ai = active[i];
                if ivs[ai].end < cur_start {
                    if let Loc::Gpr(r) | Loc::Xmm(r) = locs[ivs[ai].var as usize] {
                        free.push(r);
                    }
                    active.remove(i);
                } else {
                    i += 1;
                }
            }
            let cur_var = ivs[ci].var as usize;
            // register preference: param hint, then copy-source register.
            let mut pref: Option<u8> = None;
            if let Some(h) = ivs[ci].hint {
                pref = Some(match h {
                    Loc::Gpr(r) | Loc::Xmm(r) => r,
                    _ => 0,
                });
            }
            if pref.is_none() {
                if let Some(sv) = copy_hint.get(cur_var).copied().flatten() {
                    match locs.get(sv as usize) {
                        Some(Loc::Gpr(r)) => pref = Some(*r),
                        Some(Loc::Xmm(r)) => pref = Some(*r),
                        _ => {}
                    }
                }
            }
            let crosses = ivs[ci].crosses_call || (alloc_restricts && ivs[ci].crosses_alloc);
            // A call-crossing interval may only take a callee-saved reg;
            // pref is dropped unless it names one.
            if crosses {
                if let Some(pr) = pref {
                    if !callee_pool.contains(&pr) {
                        pref = None;
                    }
                }
            }
            let take_reg = |free: &mut Vec<u8>| -> Option<u8> {
                if crosses {
                    if let Some(pr) = pref {
                        if let Some(pos) = free.iter().position(|x| *x == pr) {
                            return Some(free.remove(pos));
                        }
                    }
                    // first free callee-saved register
                    if let Some(pos) = free.iter().position(|x| callee_pool.contains(x)) {
                        return Some(free.remove(pos));
                    }
                    return None;
                }
                if let Some(pr) = pref {
                    if let Some(pos) = free.iter().position(|x| *x == pr) {
                        return Some(free.remove(pos));
                    }
                }
                free.pop()
            };
            match take_reg(&mut free) {
                Some(r) => {
                    locs[cur_var] = mk(r);
                    active.push(ci);
                }
                None => {
                    // Spill the interval (current or active) with the
                    // lowest loop-weighted priority (weight per point).
                    let prio = |i: usize| -> u64 {
                        let iv = &ivs[i];
                        let len = (iv.end.saturating_sub(iv.start) + 1) as u64;
                        iv.weight / len.max(1)
                    };
                    let mut worst = ci;
                    let mut worst_p = prio(ci);
                    for &ai in &active {
                        let p = prio(ai);
                        if p < worst_p {
                            worst_p = p;
                            worst = ai;
                        }
                    }
                    // If the current interval crosses a call, it may only
                    // evict a callee-saved holder; otherwise spill it.
                    let evict_ok = {
                        let wreg = match locs[ivs[worst].var as usize] {
                            Loc::Gpr(r) | Loc::Xmm(r) => r,
                            _ => 0,
                        };
                        !crosses || callee_pool.contains(&wreg)
                    };
                    if worst == ci || !evict_ok {
                        locs[cur_var] = Loc::Spill(spill_count);
                        spill_count += 1;
                    } else {
                        let wvar = ivs[worst].var as usize;
                        let wreg = match locs[wvar] {
                            Loc::Gpr(r) | Loc::Xmm(r) => r,
                            _ => 0,
                        };
                        locs[wvar] = Loc::Spill(spill_count);
                        spill_count += 1;
                        locs[cur_var] = mk(wreg);
                        active.retain(|&x| x != worst);
                        active.push(ci);
                    }
                }
            }
        }
    };
    // Two passes: GPR intervals then XMM intervals (separate pools).
    let mut gpr_ivs: Vec<Interval> = Vec::new();
    let mut xmm_ivs: Vec<Interval> = Vec::new();
    for iv in intervals {
        if pinned_vars.contains(&iv.var) {
            continue;
        }
        if vc.float[iv.var as usize] {
            xmm_ivs.push(iv);
        } else {
            gpr_ivs.push(iv);
        }
    }
    let gpr_pool: Vec<u8> = set
        .gpr
        .iter()
        .copied()
        .filter(|r| !pinned_regs.contains(r))
        .collect();
    scan(&mut gpr_ivs, &gpr_pool, &set.callee_gpr, true, &|r| Loc::Gpr(r));
    // SysV: every xmm is caller-saved, so call-crossing float values spill
    // to homes (empty callee pool). Win64: xmm6-13 are callee-saved (the
    // emitter saves/restores xmm6-15), so crossing intervals may live there.
    scan(&mut xmm_ivs, &set.xmm, &set.callee_xmm, false, &|r| Loc::Xmm(r));

    let mut callee_saved: Vec<u8> = Vec::new();
    for r in &set.callee_gpr {
        if locs.iter().any(|l| *l == Loc::Gpr(*r)) {
            callee_saved.push(*r);
        }
    }
    let _ = TypeId(0);
    AllocOut { locs, callee_saved, spill_count }
}
