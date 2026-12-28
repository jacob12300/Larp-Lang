//! M3 whole-program optimizer. Runs after checking/lowering (and after
//! the per-function baseline `ir::optimize` fold/DCE), before register
//! allocation and x64 emission. Enabled by default for `larp build` /
//! `larp run --native`; `--no-opt` skips it entirely.
//!
//! Pipeline per round: const-fold -> algebraic identities + strength
//! reduction -> copy propagation -> dominator-safe GVN -> store->load
//! forwarding -> loop-invariant code motion -> DCE. A whole-program
//! small-function inliner runs first.
//!
//! Soundness rules enforced throughout:
//! * Trapping ops (`tadd/tsub/tmul/tdiv`, bounds-checked loads/stores)
//!   are never folded away, never CSE'd, and never hoisted.
//! * Float identities that would change NaN/+-0 behaviour
//!   (`0.0*x`, `x-x`) are never applied.
//! * GVN/LICM only move/CSE pure, non-trapping ops; memory loads are
//!   reordered only where aliasing is provably absent.
//! * Strength reduction: unsigned `x/2^k -> lsr` (divisor is a nonzero
//!   constant, so no trap is lost); wrapping `x*2^k -> shl` (identical
//!   modulo 2^bits). Trapping `x*2^k` is *not* rewritten to `shl`
//!   because `shl` cannot trap on overflow.

use crate::check::{scalar_of, Module, TypeInfo};
use crate::ir::{AluOp, CmpOp, Ins, IrFn, Mode, Op, Term, ValId, NO_VAL};
use crate::{Ctx, TypeId};
use crate::fxhash::{FxHashMap, FxHashSet};

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

pub fn optimize_module(ctx: &Ctx, module: &mut Module) {
    inline_small_fns(ctx, module);
    // Per-fn pipeline is independent (`ctx` read-only); run it in
    // parallel across entries when the module is big enough.
    let n_ir = module.entries.iter().filter(|e| e.ir.is_some()).count();
    let threads = crate::par_threads(n_ir);
    if threads <= 1 {
        for e in module.entries.iter_mut() {
            if let Some(ir) = &mut e.ir {
                optimize_fn(ctx, ir);
            }
        }
        return;
    }
    let chunk_len = (module.entries.len() + threads - 1) / threads;
    std::thread::scope(|s| {
        for chunk in module.entries.chunks_mut(chunk_len) {
            s.spawn(move || {
                for e in chunk.iter_mut() {
                    if let Some(ir) = &mut e.ir {
                        optimize_fn(ctx, ir);
                    }
                }
            });
        }
    });
}

/// Cheap structural fingerprint: a round that leaves it unchanged
/// cannot enable further rewrites, so the second round is skipped.
fn fn_checksum(f: &IrFn) -> u64 {
    fn disc(op: &Op) -> u64 {
        match op {
            Op::ConstI(_) => 1,
            Op::ConstF(_) => 2,
            Op::ConstBool(_) => 3,
            Op::Copy(_) => 4,
            Op::Load(_) => 5,
            Op::Store(_, _) => 6,
            Op::Alu { .. } => 7,
            Op::Cmp { .. } => 8,
            Op::Sel { .. } => 9,
            Op::Cast { .. } => 10,
            Op::Call { .. } => 11,
            Op::FieldLd { .. } => 12,
            Op::FieldSt { .. } => 13,
            Op::BitLd { .. } => 14,
            Op::BitSt { .. } => 15,
            Op::IndexLd { .. } => 16,
            Op::ColLd { .. } => 32,
            Op::ColSt { .. } => 33,
            Op::IndexSt { .. } => 17,
            Op::MakeStruct { .. } => 18,
            Op::MakeSum { .. } => 19,
            Op::Untag { .. } => 20,
            Op::Payload { .. } => 21,
            Op::Len { .. } => 22,
            Op::Slice { .. } => 23,
            Op::Alloc { .. } => 24,
            Op::Addr { .. } => 25,
            Op::Bswap { .. } => 26,
            Op::Fence => 27,
            Op::Trap => 28,
            Op::Syscall { .. } => 29,
            Op::RodataAddr { .. } => 30,
            Op::RodataSlice { .. } => 31,
        }
    }
    let mut h: u64 = 0xcbf1_9e48_4c22_3251;
    let mix = |h: &mut u64, x: u64| {
        *h = (*h ^ x).wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, f.blocks.len() as u64);
    mix(&mut h, f.vals.len() as u64);
    for b in &f.blocks {
        mix(&mut h, b.ops.len() as u64);
        for ins in &b.ops {
            mix(&mut h, disc(&ins.op));
            if let Some(r) = ins.res {
                mix(&mut h, r.0 as u64 + 1);
            }
        }
    }
    h
}

pub fn optimize_fn(ctx: &Ctx, f: &mut IrFn) {
    // Dominators depend only on block structure (terminators), which
    // none of the passes below change: build once, share across rounds.
    let dominfo = if f.blocks.is_empty() { None } else { Some(dominators(f)) };
    let mut prev = fn_checksum(f);
    for _round in 0..2 {
        crate::ir::fold(ctx, f);
        simplify(ctx, f);
        copy_propagate(f);
        gvn(ctx, f, &dominfo);
        copy_propagate(f);
        forward_stores(ctx, f);
        copy_propagate(f);
        licm(ctx, f, &dominfo);
        dce(f);
        let now = fn_checksum(f);
        if now == prev {
            break;
        }
        prev = now;
    }
}

// ---------------------------------------------------------------------------
// Helpers: consts, remapping, dominators
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum CVal {
    I(u64),
    F(f64),
}

fn const_map(f: &IrFn) -> Vec<Option<CVal>> {
    // Memoised DFS through Copy chains (SSA dominance makes the Copy
    // graph acyclic; the depth cap is belt-and-braces). This replaces
    // the old whole-program fixpoint, which rescanned every op per pass.
    let mut cs: Vec<Option<CVal>> = vec![None; f.vals.len()];
    let mut defop: Vec<Option<&Op>> = vec![None; f.vals.len()];
    for b in &f.blocks {
        for ins in &b.ops {
            if let Some(r) = ins.res {
                if (r.0 as usize) < defop.len() {
                    defop[r.0 as usize] = Some(&ins.op);
                }
            }
        }
    }
    fn resolve_const(v: ValId, defop: &[Option<&Op>], cs: &mut [Option<CVal>], depth: u32) -> Option<CVal> {
        if depth > 4096 {
            return None;
        }
        let i = v.0 as usize;
        if let Some(c) = cs.get(i).copied().flatten() {
            return Some(c);
        }
        let c = match defop.get(i).copied().flatten() {
            Some(Op::ConstI(x)) => Some(CVal::I(*x as u64)),
            Some(Op::ConstF(x)) => Some(CVal::F(*x)),
            Some(Op::ConstBool(x)) => Some(CVal::I(if *x { 1 } else { 0 })),
            Some(Op::Copy(a)) => resolve_const(*a, defop, cs, depth + 1),
            _ => None,
        };
        if c.is_some() {
            if i < cs.len() {
                cs[i] = c;
            }
        }
        c
    }
    for i in 0..cs.len() {
        resolve_const(ValId(i as u32), &defop, &mut cs, 0);
    }
    cs
}

fn resolve(map: &[ValId], mut v: ValId) -> ValId {
    loop {
        let n = map.get(v.0 as usize).copied().unwrap_or(v);
        if n == v {
            return v;
        }
        v = n;
    }
}

fn remap_op(op: &mut Op, map: &[ValId]) {
    let r = |v: ValId| resolve(map, v);
    match op {
        Op::Copy(a) | Op::Cast { a, .. } | Op::Bswap { a, .. } => *a = r(*a),
        Op::Store(_, a) => *a = r(*a),
        Op::Alu { a, b, .. } | Op::Cmp { a, b, .. } => {
            *a = r(*a);
            *b = r(*b);
        }
        Op::Sel { c, a, b } => {
            *c = r(*c);
            *a = r(*a);
            *b = r(*b);
        }
        Op::Call { args, .. } => {
            for a in args.iter_mut() {
                *a = r(*a);
            }
        }
        Op::FieldLd { obj, .. } | Op::BitLd { obj, .. } | Op::Untag { sum: obj } | Op::Payload { sum: obj, .. } | Op::Len { base: obj } => {
            *obj = r(*obj);
        }
        Op::FieldSt { obj, val, .. } | Op::BitSt { obj, val, .. } => {
            *obj = r(*obj);
            *val = r(*val);
        }
        Op::IndexLd { base, idx, len } => {
            *base = r(*base);
            *idx = r(*idx);
            if let Some(l) = len {
                *l = r(*l);
            }
        }
        Op::ColLd { base, idx, len, .. } => {
            *base = r(*base);
            *idx = r(*idx);
            if let Some(l) = len {
                *l = r(*l);
            }
        }
        Op::ColSt { base, idx, len, val, .. } => {
            *base = r(*base);
            *idx = r(*idx);
            *val = r(*val);
            if let Some(l) = len {
                *l = r(*l);
            }
        }
        Op::IndexSt { base, idx, len, val } => {
            *base = r(*base);
            *idx = r(*idx);
            *val = r(*val);
            if let Some(l) = len {
                *l = r(*l);
            }
        }
        Op::MakeStruct { vals, .. } => {
            for v in vals.iter_mut() {
                *v = r(*v);
            }
        }
        Op::MakeSum { payload, .. } => {
            if let Some(p) = payload {
                *p = r(*p);
            }
        }
        Op::Slice { base, off, len } => {
            *base = r(*base);
            if let Some(o) = off {
                *o = r(*o);
            }
            *len = r(*len);
        }
        Op::Syscall { nr, args } => {
            *nr = r(*nr);
            for a in args.iter_mut() {
                *a = r(*a);
            }
        }
        Op::Alloc { len, .. } => *len = r(*len),
        Op::Addr { place } => match place {
            crate::ir::AddrPlace::Index { base, idx } => {
                *base = r(*base);
                *idx = r(*idx);
            }
            crate::ir::AddrPlace::Field { base, .. } => *base = r(*base),
            crate::ir::AddrPlace::Slot(_) => {}
        },
        _ => {}
    }
}

fn copy_map(f: &IrFn) -> Vec<ValId> {
    let mut map: Vec<ValId> = (0..f.vals.len() as u32).map(ValId).collect();
    for b in &f.blocks {
        for ins in &b.ops {
            if let (Some(r), Op::Copy(a)) = (ins.res, &ins.op) {
                map[r.0 as usize] = resolve(&map, *a);
            }
        }
    }
    // Resolve chains fully (a copy may point at a later copy in odd orders).
    for i in 0..map.len() {
        map[i] = resolve(&map, ValId(i as u32));
    }
    map
}

pub fn copy_propagate(f: &mut IrFn) {
    // Early-out: no Copy instructions -> nothing to propagate (the
    // common case after the first round's cleanup).
    if !f.blocks.iter().flat_map(|b| &b.ops).any(|ins| matches!(ins.op, Op::Copy(_))) {
        return;
    }
    let map = copy_map(f);
    for b in f.blocks.iter_mut() {
        for ins in b.ops.iter_mut() {
            if let Op::Copy(a) = &mut ins.op {
                *a = resolve(&map, *a);
            } else {
                remap_op(&mut ins.op, &map);
            }
        }
        match &mut b.term {
            Some(Term::Ret(v)) => *v = resolve(&map, *v),
            Some(Term::Br { cond, .. }) => *cond = resolve(&map, *cond),
            _ => {}
        }
    }
}

fn succs(f: &IrFn, b: usize) -> Vec<usize> {
    match &f.blocks[b].term {
        Some(Term::Jmp(x)) => vec![*x],
        Some(Term::Br { t, f: ff, .. }) => vec![*t, *ff],
        _ => Vec::new(),
    }
}

fn preds(f: &IrFn) -> Vec<Vec<usize>> {
    let n = f.blocks.len();
    let mut p = vec![Vec::new(); n];
    for b in 0..n {
        for s in succs(f, b) {
            if s < n {
                p[s].push(b);
            }
        }
    }
    p
}

/// Dominator sets as flat u64-word bitsets + idom tree children.
/// Block 0 is entry. Unreachable blocks keep the all-ones row, exactly
/// as the former Vec<Vec<bool>> version behaved.
struct DomInfo {
    words: usize,
    dom: Vec<u64>,
    children: Vec<Vec<usize>>,
}

impl DomInfo {
    /// True when block `a` dominates block `b`.
    fn dominates(&self, a: usize, b: usize) -> bool {
        self.words > 0 && (self.dom[b * self.words + a / 64] >> (a % 64)) & 1 == 1
    }
}

fn dominators(f: &IrFn) -> DomInfo {
    let n = f.blocks.len();
    if n == 0 {
        return DomInfo { words: 0, dom: Vec::new(), children: Vec::new() };
    }
    let pr = preds(f);
    let words = (n + 63) / 64;
    let mut dom = vec![u64::MAX; n * words];
    if n % 64 != 0 {
        let last_mask = (1u64 << (n % 64)) - 1;
        for b in 0..n {
            dom[b * words + words - 1] &= last_mask;
        }
    }
    for w in &mut dom[0..words] {
        *w = 0;
    }
    dom[0] = 1;
    let mut nd = vec![0u64; words];
    loop {
        let mut changed = false;
        for b in 1..n {
            if pr[b].is_empty() {
                continue;
            }
            let mut first = true;
            for &p in &pr[b] {
                let prow = &dom[p * words..(p + 1) * words];
                if first {
                    nd.copy_from_slice(prow);
                    first = false;
                } else {
                    for w in 0..words {
                        nd[w] &= prow[w];
                    }
                }
            }
            nd[b / 64] |= 1u64 << (b % 64);
            let row = &mut dom[b * words..(b + 1) * words];
            if row[..] != nd[..] {
                row.copy_from_slice(&nd);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let sizes: Vec<usize> = (0..n)
        .map(|b| dom[b * words..(b + 1) * words].iter().map(|w| w.count_ones() as usize).sum())
        .collect();
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in 1..n {
        // idom = strict dominator with greatest dom-set size.
        let mut best: Option<usize> = None;
        let mut bestsz = 0usize;
        for d in 0..n {
            if d != b && (dom[b * words + d / 64] >> (d % 64)) & 1 == 1 {
                let sz = sizes[d];
                if sz > bestsz {
                    bestsz = sz;
                    best = Some(d);
                }
            }
        }
        if let Some(d) = best {
            children[d].push(b);
        }
    }
    DomInfo { words, dom, children }
}

// ---------------------------------------------------------------------------
// Algebraic simplification + strength reduction
// ---------------------------------------------------------------------------

fn mask_of(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

fn pow2_exponent(v: u64) -> Option<u32> {
    if v != 0 && v.is_power_of_two() {
        Some(v.trailing_zeros())
    } else {
        None
    }
}

enum Repl {
    Op(Op),
    /// Shift `a` by literal `k` (fresh ConstI(k) inserted before the ins).
    Shift(AluOp, ValId, i64),
}

fn simplify(ctx: &Ctx, f: &mut IrFn) {
    let cs = const_map(f);
    let cst = |v: ValId| cs.get(v.0 as usize).copied().flatten();
    // Phase A: decide replacements (immutable scan).
    let mut repl: FxHashMap<(usize, usize), Repl> = FxHashMap::default();
    for (bi, b) in f.blocks.iter().enumerate() {
        for (ii, ins) in b.ops.iter().enumerate() {
            let Some(r) = ins.res else { continue };
            let rty = f.vals[r.0 as usize];
            let si = match scalar_of(ctx, rty) {
                Some(s) => s,
                None => continue,
            };
            if si.ptr {
                continue;
            }
            let out: Option<Repl> = match &ins.op {
                Op::Alu { op, a, b } => {
                    let (a, b) = (*a, *b);
                    let ci = |c: Option<CVal>| match c {
                        Some(CVal::I(x)) => Some(x & mask_of(si.bits)),
                        _ => None,
                    };
                    let (ia, ib) = (ci(cst(a)), ci(cst(b)));
                    if si.float {
                        None // no float identities: NaN / signed-zero safety
                    } else {
                        match op {
                            AluOp::Add | AluOp::AddW | AluOp::AddS if ib == Some(0) => Some(Repl::Op(Op::Copy(a))),
                            AluOp::Add | AluOp::AddW | AluOp::AddS if ia == Some(0) => Some(Repl::Op(Op::Copy(b))),
                            AluOp::Sub | AluOp::SubW | AluOp::SubS if ib == Some(0) => Some(Repl::Op(Op::Copy(a))),
                            AluOp::Sub | AluOp::SubW if a == b => Some(Repl::Op(Op::ConstI(0))),
                            AluOp::Mul | AluOp::MulW | AluOp::MulS if ia == Some(0) || ib == Some(0) => {
                                Some(Repl::Op(Op::ConstI(0)))
                            }
                            AluOp::Mul | AluOp::MulW | AluOp::MulS if ib == Some(1) => Some(Repl::Op(Op::Copy(a))),
                            AluOp::Mul | AluOp::MulW | AluOp::MulS if ia == Some(1) => Some(Repl::Op(Op::Copy(b))),
                            AluOp::And if a == b => Some(Repl::Op(Op::Copy(a))),
                            AluOp::Or if a == b => Some(Repl::Op(Op::Copy(a))),
                            AluOp::Xor if a == b => Some(Repl::Op(Op::ConstI(0))),
                            AluOp::And if ib == Some(0) || ia == Some(0) => Some(Repl::Op(Op::ConstI(0))),
                            AluOp::Shl | AluOp::Lsr | AluOp::Asr if ib == Some(0) => Some(Repl::Op(Op::Copy(a))),
                            AluOp::SubS if a == b => Some(Repl::Op(Op::ConstI(0))),
                            // Strength reduction (sound forms only, see module docs).
                            AluOp::MulW => match (ia, ib) {
                                (_, Some(c)) => match pow2_exponent(c) {
                                    Some(k) if (1..63).contains(&k) => Some(Repl::Shift(AluOp::Shl, a, k as i64)),
                                    _ => None,
                                },
                                (Some(c), _) => match pow2_exponent(c) {
                                    Some(k) if (1..63).contains(&k) => Some(Repl::Shift(AluOp::Shl, b, k as i64)),
                                    _ => None,
                                },
                                _ => None,
                            },
                            AluOp::Div if !si.signed => match ib {
                                Some(c) => match pow2_exponent(c) {
                                    Some(k) if (1..63).contains(&k) => Some(Repl::Shift(AluOp::Lsr, a, k as i64)),
                                    _ => None,
                                },
                                None => None,
                            },
                            _ => None,
                        }
                    }
                }
                Op::Cmp { op, a, b } => {
                    // Result type is bool (bits=1); operand type decides floatness.
                    let oty = f.vals[a.0 as usize];
                    let ofloat = scalar_of(ctx, oty).map_or(false, |s| s.float);
                    if a == b && !ofloat {
                        let v = match op {
                            CmpOp::Eq | CmpOp::Le | CmpOp::Ge => 1,
                            CmpOp::Ne | CmpOp::Lt | CmpOp::Gt => 0,
                        };
                        Some(Repl::Op(Op::ConstI(v)))
                    } else {
                        None
                    }
                }
                Op::Sel { a, b, .. } if a == b => Some(Repl::Op(Op::Copy(*a))),
                Op::Cast { a, to } if *to == rty && f.vals[a.0 as usize] == *to => Some(Repl::Op(Op::Copy(*a))),
                _ => None,
            };
            if let Some(rp) = out {
                repl.insert((bi, ii), rp);
            }
        }
    }
    if repl.is_empty() {
        return;
    }
    // Pre-allocate fresh value ids for inserted shift constants.
    let mut shift_vals: FxHashMap<(usize, usize), ValId> = FxHashMap::default();
    let mut keys: Vec<(usize, usize)> = repl.keys().copied().collect();
    keys.sort_unstable();
    for k in &keys {
        if matches!(repl[k], Repl::Shift(..)) {
            let ii = k.1;
            let bi = k.0;
            let rty = f.blocks[bi].ops[ii].res.map(|r| f.vals[r.0 as usize]).unwrap_or(crate::check::unit_ty());
            let v = f.push_val(rty);
            shift_vals.insert(*k, v);
        }
    }
    // Phase B: rebuild only the affected blocks.
    let mut affected: Vec<usize> = keys.iter().map(|k| k.0).collect();
    affected.dedup();
    for bi in affected {
        let b = &mut f.blocks[bi];
        let mut new_ops: Vec<Ins> = Vec::with_capacity(b.ops.len() + 2);
        for (ii, ins) in b.ops.drain(..).enumerate() {
            match repl.get(&(bi, ii)) {
                Some(Repl::Op(o)) => new_ops.push(Ins { res: ins.res, op: o.clone() }),
                Some(Repl::Shift(sop, a, k)) => {
                    let cv = shift_vals[&(bi, ii)];
                    new_ops.push(Ins { res: Some(cv), op: Op::ConstI(*k) });
                    new_ops.push(Ins { res: ins.res, op: Op::Alu { op: *sop, a: *a, b: cv } });
                }
                None => new_ops.push(ins),
            }
        }
        b.ops = new_ops;
    }
}

// ---------------------------------------------------------------------------
// GVN (dominator-safe, pure non-trapping only)
// ---------------------------------------------------------------------------

fn is_pure_gvn(op: &Op) -> bool {
    match op {
        Op::Alu { op, .. } => matches!(
            op,
            AluOp::AddW
                | AluOp::SubW
                | AluOp::MulW
                | AluOp::AddS
                | AluOp::SubS
                | AluOp::MulS
                | AluOp::Shl
                | AluOp::Lsr
                | AluOp::Asr
                | AluOp::And
                | AluOp::Or
                | AluOp::Xor
        ),
        Op::Cmp { .. }
        | Op::Cast { .. }
        | Op::Bswap { .. }
        | Op::Sel { .. }
        | Op::Untag { .. }
        | Op::Payload { .. }
        | Op::Len { .. }
        | Op::FieldLd { .. }
        | Op::BitLd { .. }
        | Op::FieldSt { .. }
        | Op::BitSt { .. }
        | Op::MakeStruct { .. }
        | Op::MakeSum { .. }
        | Op::ConstI(_)
        | Op::ConstF(_)
        | Op::ConstBool(_)
        | Op::RodataAddr { .. }
        | Op::RodataSlice { .. } => true,
        _ => false,
    }
}

/// Hashable GVN key component (the result `TypeId` is paired with it:
/// ConstI(0) as bool and as u32 differ in width/cleaning downstream).
/// ConstF is keyed by bit pattern so +0.0/-0.0 stay distinct (and
/// distinct NaN payloads simply miss CSE, never collide wrongly).
#[derive(Clone, PartialEq, Eq, Hash)]
enum KeyKind {
    Alu(AluOp, ValId, ValId),
    Cmp(CmpOp, ValId, ValId),
    Cast(ValId, TypeId),
    Bswap(ValId, TypeId),
    Sel(ValId, ValId, ValId),
    Untag(ValId),
    Payload(ValId, u32),
    Len(ValId),
    FieldLd(ValId, u32),
    BitLd(ValId, u64, u32, TypeId),
    FieldSt(ValId, u32, ValId),
    BitSt(ValId, u64, u32, ValId, TypeId),
    MakeStruct(TypeId, Vec<ValId>),
    MakeSum(TypeId, u32, Option<ValId>),
    ConstI(i64),
    ConstF(u64),
    ConstBool(bool),
    IndexLd(ValId, ValId, Option<ValId>),
    ColLd(ValId, ValId, Option<ValId>, u32),
    RodataAddr(String, u64),
    RodataSlice(String, u64, u64),
}

type GvnKey = (TypeId, KeyKind);

fn key_of(op: &Op, ty: TypeId) -> Option<GvnKey> {
    let k = match op {
        Op::Alu { op, a, b } => KeyKind::Alu(*op, *a, *b),
        Op::Cmp { op, a, b } => KeyKind::Cmp(*op, *a, *b),
        Op::Cast { a, to } => KeyKind::Cast(*a, *to),
        Op::Bswap { a, ty } => KeyKind::Bswap(*a, *ty),
        Op::Sel { c, a, b } => KeyKind::Sel(*c, *a, *b),
        Op::Untag { sum } => KeyKind::Untag(*sum),
        Op::Payload { sum, variant } => KeyKind::Payload(*sum, *variant),
        Op::Len { base } => KeyKind::Len(*base),
        Op::FieldLd { obj, field } => KeyKind::FieldLd(*obj, *field),
        Op::BitLd { obj, bit_off, bits, ty } => KeyKind::BitLd(*obj, *bit_off, *bits, *ty),
        Op::FieldSt { obj, field, val } => KeyKind::FieldSt(*obj, *field, *val),
        Op::BitSt { obj, bit_off, bits, val, ty } => KeyKind::BitSt(*obj, *bit_off, *bits, *val, *ty),
        Op::MakeStruct { ty, vals } => KeyKind::MakeStruct(*ty, vals.clone()),
        Op::MakeSum { ty, variant, payload } => KeyKind::MakeSum(*ty, *variant, *payload),
        Op::ConstI(x) => KeyKind::ConstI(*x),
        Op::ConstF(x) => KeyKind::ConstF(x.to_bits()),
        Op::ConstBool(x) => KeyKind::ConstBool(*x),
        Op::IndexLd { base, idx, len } => KeyKind::IndexLd(*base, *idx, *len),
        Op::ColLd { base, idx, len, col } => KeyKind::ColLd(*base, *idx, *len, *col),
        Op::RodataAddr { name, byte_off } => KeyKind::RodataAddr(name.clone(), *byte_off),
        Op::RodataSlice { name, byte_off, len_elems } => KeyKind::RodataSlice(name.clone(), *byte_off, *len_elems),
        _ => return None,
    };
    Some((ty, k))
}

fn is_buffer_ty(ctx: &Ctx, ty: TypeId) -> bool {
    matches!(ctx.types.get(ty.0 as usize), Some(TypeInfo::Slice { .. }) | Some(TypeInfo::Fixed { .. }))
}

fn gvn(ctx: &Ctx, f: &mut IrFn, dominfo: &Option<DomInfo>) {
    let Some(dominfo) = dominfo else { return };
    let children = &dominfo.children;
    let n = f.blocks.len();
    let mut canon: Vec<ValId> = (0..f.vals.len() as u32).map(ValId).collect();
    let mut visited = vec![false; n];
    // Iterative DFS over the dominator tree with ONE availability map:
    // insertions are recorded on a trail and rolled back on exit, so
    // children inherit the parent's entries without cloning the map.
    let mut avail: FxHashMap<GvnKey, ValId> = FxHashMap::default();
    let mut trail: Vec<GvnKey> = Vec::new();
    enum Act {
        Enter(usize),
        Exit(usize),
    }
    let mut stack: Vec<Act> = vec![Act::Enter(0)];
    while let Some(act) = stack.pop() {
        match act {
            Act::Exit(cp) => {
                while trail.len() > cp {
                    let k = trail.pop().unwrap();
                    avail.remove(&k);
                }
            }
            Act::Enter(b) => {
                if visited[b] {
                    continue;
                }
                visited[b] = true;
                stack.push(Act::Exit(trail.len()));
                let mut idx_cache: FxHashMap<GvnKey, ValId> = FxHashMap::default();
                let mut load_cache: FxHashMap<u32, ValId> = FxHashMap::default();
                for ins in f.blocks[b].ops.iter_mut() {
                    // Canonicalise operands first.
                    remap_op(&mut ins.op, &canon);
                    // Barriers clear the intra-block caches (calls carry a result,
                    // so this must run before the res check).
                    match &ins.op {
                        Op::Store(s, _) => {
                            load_cache.remove(s);
                        }
                        Op::IndexSt { .. } | Op::ColSt { .. } | Op::FieldSt { .. } | Op::BitSt { .. } => {
                            // Stores through a pointer base may alias a
                            // Fixed/struct slot's storage (the base is
                            // often `Load(slot)` itself): forwarded slot
                            // loads go stale exactly like index loads.
                            idx_cache.clear();
                            load_cache.clear();
                        }
                        Op::Alloc { .. } | Op::Trap | Op::Syscall { .. } => idx_cache.clear(),
                        Op::Call { .. } | Op::Addr { .. } => {
                            idx_cache.clear();
                            load_cache.clear();
                        }
                        _ => {}
                    }
                    let Some(r) = ins.res else { continue };
                    if !is_pure_gvn(&ins.op) {
                        // Intra-block IndexLd CSE (bounds-trap-free loads only).
                        if matches!(&ins.op, Op::IndexLd { len: None, .. } | Op::ColLd { len: None, .. }) {
                            let key = key_of(&ins.op, f.vals[r.0 as usize]).unwrap();
                            if let Some(prev) = idx_cache.get(&key) {
                                let prev = *prev;
                                ins.op = Op::Copy(prev);
                                canon[r.0 as usize] = prev;
                                continue;
                            }
                            idx_cache.insert(key, r);
                        } else if let Op::Load(s) = &ins.op {
                            let s = *s;
                            if f.slots.get(s as usize).map_or(false, |sl| sl.mode != Mode::Mut && !is_buffer_ty(ctx, sl.ty)) {
                                if let Some(prev) = load_cache.get(&s) {
                                    let prev = *prev;
                                    ins.op = Op::Copy(prev);
                                    canon[r.0 as usize] = prev;
                                    continue;
                                }
                                load_cache.insert(s, r);
                            }
                        }
                        continue;
                    }
                    let key = key_of(&ins.op, f.vals[r.0 as usize]).unwrap();
                    if let Some(prev) = avail.get(&key).copied() {
                        ins.op = Op::Copy(prev);
                        canon[r.0 as usize] = prev;
                    } else {
                        avail.insert(key.clone(), r);
                        trail.push(key);
                    }
                }
                for c in children[b].iter().rev() {
                    stack.push(Act::Enter(*c));
                }
            }
        }
    }
    // Unreachable blocks: intra-block CSE only, with empty availability.
    for b in 0..n {
        if visited[b] {
            continue;
        }
        let mut idx_cache: FxHashMap<GvnKey, ValId> = FxHashMap::default();
        for ins in f.blocks[b].ops.iter_mut() {
            remap_op(&mut ins.op, &canon);
            let Some(r) = ins.res else {
                if matches!(ins.op, Op::IndexSt { .. } | Op::ColSt { .. }) {
                    idx_cache.clear();
                }
                continue;
            };
            if matches!(&ins.op, Op::IndexLd { len: None, .. } | Op::ColLd { len: None, .. }) {
                let key = key_of(&ins.op, f.vals[r.0 as usize]).unwrap();
                if let Some(prev) = idx_cache.get(&key) {
                    let prev = *prev;
                    ins.op = Op::Copy(prev);
                    canon[r.0 as usize] = prev;
                    continue;
                }
                idx_cache.insert(key, r);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Store -> load forwarding (intra-block)
// ---------------------------------------------------------------------------

fn forward_stores(ctx: &Ctx, f: &mut IrFn) {
    for b in f.blocks.iter_mut() {
        let mut last: FxHashMap<u32, ValId> = FxHashMap::default();
        for ins in b.ops.iter_mut() {
            match &ins.op {
                Op::Store(s, v) => {
                    last.insert(*s, *v);
                }
                Op::Load(s) => {
                    let s = *s;
                    if f.slots.get(s as usize).map_or(false, |sl| sl.mode != Mode::Mut && !is_buffer_ty(ctx, sl.ty)) {
                        if let Some(v) = last.get(&s).copied() {
                            ins.op = Op::Copy(v);
                        }
                    }
                }
                Op::Call { .. } | Op::Addr { .. } | Op::IndexSt { .. } | Op::ColSt { .. } | Op::FieldSt { .. } | Op::BitSt { .. } => last.clear(),
                _ => {}
            }
        }
    }
}

// ---------------------------------------------------------------------------
// LICM for natural loops (pure non-trapping invariants only)
// ---------------------------------------------------------------------------

fn licm(ctx: &Ctx, f: &mut IrFn, dominfo: &Option<DomInfo>) {
    let _ = ctx;
    let Some(dom) = dominfo else { return };
    // Cheap pre-scan: checker-emitted loops always have a back edge to
    // a lower-or-equal block index; without one there is nothing to do.
    let has_back_edge = f.blocks.iter().enumerate().any(|(b, blk)| match &blk.term {
        Some(Term::Jmp(t)) => *t <= b,
        Some(Term::Br { t, f: ff, .. }) => *t <= b || *ff <= b,
        _ => false,
    });
    if !has_back_edge {
        return;
    }
    let pr = preds(f);
    let n = f.blocks.len();
    // Find natural loops from back edges.
    struct Loop {
        header: usize,
        members: FxHashSet<usize>,
        preheader: usize,
    }
    let mut loops: Vec<Loop> = Vec::new();
    for b in 0..n {
        for h in succs(f, b) {
            if h >= n || !dom.dominates(h, b) {
                continue; // b->h is not a back edge
            }
            // Natural loop of b->h.
            let mut members: FxHashSet<usize> = FxHashSet::default();
            members.insert(h);
            let mut stack = vec![b];
            while let Some(x) = stack.pop() {
                if members.contains(&x) {
                    continue;
                }
                members.insert(x);
                for p in &pr[x] {
                    if !members.contains(p) {
                        stack.push(*p);
                    }
                }
            }
            // Preheader: outside pred jumping straight to h.
            let pre = pr[h]
                .iter()
                .copied()
                .find(|p| !members.contains(p) && matches!(&f.blocks[*p].term, Some(Term::Jmp(t)) if *t == h));
            if let Some(pre) = pre {
                loops.push(Loop { header: h, members, preheader: pre });
            }
        }
    }
    // Process innermost loops first (smaller member sets first is fine for
    // our structured single loops; repeated passes handle nesting).
    loops.sort_by_key(|l| l.members.len());
    for lp in loops {
        hoist_loop(f, lp.header, &lp.members, lp.preheader);
    }
}

fn hoist_loop(f: &mut IrFn, _header: usize, members: &FxHashSet<usize>, preheader: usize) {
    // Loop-defined values.
    let mut loop_defs: FxHashSet<ValId> = FxHashSet::default();
    for b in members {
        for ins in &f.blocks[*b].ops {
            if let Some(r) = ins.res {
                loop_defs.insert(r);
            }
        }
    }
    let has_call = members.iter().any(|b| f.blocks[*b].ops.iter().any(|i| matches!(i.op, Op::Call { .. })));
    // Slots never stored in the loop (and not address-escaped in the loop).
    let mut stored_slots: FxHashSet<u32> = FxHashSet::default();
    let mut escaped_slots: FxHashSet<u32> = FxHashSet::default();
    // Values defined by `Load(s)` anywhere in the fn: an indexed or
    // field store through such a base writes s's storage through
    // the alias, so s is not loop-invariant either.
    let mut load_def_slot: FxHashMap<ValId, u32> = FxHashMap::default();
    for b in 0..f.blocks.len() {
        for ins in &f.blocks[b].ops {
            if let (Some(r), Op::Load(s)) = (ins.res, &ins.op) {
                load_def_slot.insert(r, *s);
            }
        }
    }
    for b in members {
        for ins in &f.blocks[*b].ops {
            match &ins.op {
                Op::Store(s, _) => {
                    stored_slots.insert(*s);
                }
                Op::Addr { place: crate::ir::AddrPlace::Slot(s) } => {
                    escaped_slots.insert(*s);
                }
                Op::IndexSt { base, .. } | Op::FieldSt { obj: base, .. } | Op::BitSt { obj: base, .. } => {
                    if let Some(s) = load_def_slot.get(base) {
                        stored_slots.insert(*s);
                    }
                }
                Op::Addr { place: crate::ir::AddrPlace::Index { base, .. } } => {
                    if let Some(s) = load_def_slot.get(base) {
                        escaped_slots.insert(*s);
                    }
                }
                _ => {}
            }
        }
    }
    let slot_invariant = |s: u32| -> bool {
        !has_call
            && !stored_slots.contains(&s)
            && !escaped_slots.contains(&s)
            && f.slots.get(s as usize).map_or(false, |sl| sl.mode != Mode::Mut)
    };
    let eligible = |f: &IrFn, ins: &Ins| -> bool {
        // Hoistable = value-pure with no memory access. FieldLd/BitLd can
        // go stale if the loop stores through an alias; FieldSt/BitSt
        // are stores and must never move.
        if is_pure_gvn(&ins.op)
            && !matches!(ins.op, Op::FieldLd { .. } | Op::BitLd { .. } | Op::FieldSt { .. } | Op::BitSt { .. })
        {
            return true;
        }
        if let Op::Load(s) = &ins.op {
            return slot_invariant(*s);
        }
        let _ = f;
        false
    };
    let mut hoisted: FxHashSet<ValId> = FxHashSet::default();
    loop {
        // Scan member blocks in index order; collect candidates this pass.
        let member_list: Vec<usize> = {
            let mut v: Vec<usize> = members.iter().copied().collect();
            v.sort_unstable();
            v
        };
        let mut to_move: Vec<(usize, usize)> = Vec::new(); // (block, op index)
        for b in &member_list {
            for (i, ins) in f.blocks[*b].ops.iter().enumerate() {
                if !eligible(f, ins) {
                    continue;
                }
                let Some(r) = ins.res else { continue };
                let mut ok = true;
                ins.op.for_each_operand(&mut |v| {
                    if loop_defs.contains(&v) && !hoisted.contains(&v) {
                        ok = false;
                    }
                });
                if ok {
                    to_move.push((*b, i));
                    hoisted.insert(r);
                }
            }
        }
        if to_move.is_empty() {
            break;
        }
        // Remove in reverse order per block, append to preheader in
        // discovery order (dependencies discovered in earlier passes are
        // already in the preheader).
        let mut by_block: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for (b, i) in &to_move {
            by_block.entry(*b).or_default().push(*i);
        }
        let mut moved: Vec<Ins> = Vec::new();
        // Collect first (in discovery order), then remove.
        for (b, i) in &to_move {
            moved.push(f.blocks[*b].ops[*i].clone());
        }
        for (b, idxs) in by_block.iter() {
            let mut idxs = idxs.clone();
            idxs.sort_unstable_by(|a, b2| b2.cmp(a));
            for i in idxs {
                f.blocks[*b].ops.remove(i);
            }
        }
        f.blocks[preheader].ops.extend(moved);
    }
}

// ---------------------------------------------------------------------------
// DCE (stronger than ir::dce: also drops dead pure Addr computations)
// ---------------------------------------------------------------------------

fn dce(f: &mut IrFn) {
    crate::ir::dce(f);
    // Drop unused Addr results (pure address computation, no trap, no
    // memory effect). Alloc/Call/Store/IndexSt/Trap stay (side effects).
    let mut used = vec![false; f.vals.len()];
    let mark = |v: ValId, used: &mut [bool]| {
        let i = v.0 as usize;
        if i < used.len() {
            used[i] = true;
        }
    };
    for b in &f.blocks {
        for ins in &b.ops {
            ins.op.for_each_operand(&mut |v| mark(v, &mut used));
        }
        if let Some(t) = &b.term {
            match t {
                Term::Ret(v) => mark(*v, &mut used),
                Term::Br { cond, .. } => mark(*cond, &mut used),
                _ => {}
            }
        }
    }
    for b in f.blocks.iter_mut() {
        b.ops.retain(|ins| {
            if !matches!(ins.op, Op::Addr { .. }) {
                return true;
            }
            match ins.res {
                Some(r) => (r.0 as usize) < used.len() && used[r.0 as usize],
                None => false,
            }
        });
    }
}

// ---------------------------------------------------------------------------
// Whole-program small-function inlining
// ---------------------------------------------------------------------------

const INLINE_MAX_OPS: usize = 20;
const INLINE_ROUNDS: usize = 6;

fn fn_op_count(ir: &IrFn) -> usize {
    ir.blocks.iter().map(|b| b.ops.len()).sum()
}

fn is_recursive(ir: &IrFn, target: u32) -> bool {
    ir.blocks.iter().flat_map(|b| &b.ops).any(|i| matches!(i.op, Op::Call { target: t, .. } if t == target))
}

fn remap_op_inline(op: &mut Op, val_map: &[ValId], slot_map: &[u32]) {
    let rv = |v: ValId| val_map.get(v.0 as usize).copied().unwrap_or(v);
    match op {
        Op::Copy(a) | Op::Cast { a, .. } | Op::Bswap { a, .. } => *a = rv(*a),
        Op::Store(s, a) => {
            *s = slot_map.get(*s as usize).copied().unwrap_or(*s);
            *a = rv(*a);
        }
        Op::Load(s) => {
            *s = slot_map.get(*s as usize).copied().unwrap_or(*s);
        }
        Op::Alu { a, b, .. } | Op::Cmp { a, b, .. } => {
            *a = rv(*a);
            *b = rv(*b);
        }
        Op::Sel { c, a, b } => {
            *c = rv(*c);
            *a = rv(*a);
            *b = rv(*b);
        }
        Op::Call { args, .. } => {
            for a in args.iter_mut() {
                *a = rv(*a);
            }
        }
        Op::FieldLd { obj, .. } | Op::BitLd { obj, .. } => *obj = rv(*obj),
        Op::FieldSt { obj, val, .. } | Op::BitSt { obj, val, .. } => {
            *obj = rv(*obj);
            *val = rv(*val);
        }
        Op::IndexLd { base, idx, len } => {
            *base = rv(*base);
            *idx = rv(*idx);
            if let Some(l) = len {
                *l = rv(*l);
            }
        }
        Op::IndexSt { base, idx, len, val } => {
            *base = rv(*base);
            *idx = rv(*idx);
            *val = rv(*val);
            if let Some(l) = len {
                *l = rv(*l);
            }
        }
        Op::ColLd { base, idx, len, .. } => {
            *base = rv(*base);
            *idx = rv(*idx);
            if let Some(l) = len {
                *l = rv(*l);
            }
        }
        Op::ColSt { base, idx, len, val, .. } => {
            *base = rv(*base);
            *idx = rv(*idx);
            *val = rv(*val);
            if let Some(l) = len {
                *l = rv(*l);
            }
        }
        Op::MakeStruct { vals, .. } => {
            for v in vals.iter_mut() {
                *v = rv(*v);
            }
        }
        Op::MakeSum { payload, .. } => {
            if let Some(p) = payload {
                *p = rv(*p);
            }
        }
        Op::Untag { sum } | Op::Payload { sum, .. } | Op::Len { base: sum } => *sum = rv(*sum),
        Op::Slice { base, off, len } => {
            *base = rv(*base);
            if let Some(o) = off {
                *o = rv(*o);
            }
            *len = rv(*len);
        }
        Op::Syscall { nr, args } => {
            *nr = rv(*nr);
            for a in args.iter_mut() {
                *a = rv(*a);
            }
        }
        Op::Alloc { len, .. } => *len = rv(*len),
        Op::Addr { place } => match place {
            crate::ir::AddrPlace::Slot(s) => {
                *s = slot_map.get(*s as usize).copied().unwrap_or(*s);
            }
            crate::ir::AddrPlace::Index { base, idx } => {
                *base = rv(*base);
                *idx = rv(*idx);
            }
            crate::ir::AddrPlace::Field { base, .. } => *base = rv(*base),
        },
        _ => {}
    }
}

fn inline_small_fns(ctx: &Ctx, module: &mut Module) {
    let _ = ctx;
    for _round in 0..INLINE_ROUNDS {
        let mut any = false;
        for ci in 0..module.entries.len() {
            // Per-caller expansion cap: at most 4x original (min 512, max 8192).
            let orig = module.entries[ci].ir.as_ref().map(fn_op_count).unwrap_or(0);
            let cap = (orig * 4).max(512).min(8192);
            loop {
                let Some(site) = find_inline_site(module, ci, cap) else { break };
                let (blk, idx, target, call_res) = site;
                inline_one(module, ci, blk, idx, target, call_res);
                any = true;
            }
        }
        if !any {
            break;
        }
    }
}

fn find_inline_site(module: &Module, ci: usize, cap: usize) -> Option<(usize, usize, u32, Option<ValId>)> {
    let caller = module.entries[ci].ir.as_ref()?;
    let total = fn_op_count(caller);
    for (bi, b) in caller.blocks.iter().enumerate() {
        for (ii, ins) in b.ops.iter().enumerate() {
            let Op::Call { target, .. } = &ins.op else { continue };
            let t = *target as usize;
            if t == ci || t >= module.entries.len() {
                continue;
            }
            let callee = &module.entries[t];
            if callee.lib.is_some() {
                continue;
            }
            // No ~ params: pointer-alias slots stay in the callee.
            if callee.params.iter().any(|p| p.mode == Mode::Mut) {
                continue;
            }
            let Some(ir) = &callee.ir else { continue };
            if fn_op_count(ir) > INLINE_MAX_OPS {
                continue;
            }
            if is_recursive(ir, *target) {
                continue;
            }
            if total + fn_op_count(ir) > cap {
                continue;
            }
            return Some((bi, ii, *target, ins.res));
        }
    }
    None
}

fn inline_one(module: &mut Module, ci: usize, blk: usize, idx: usize, target: u32, call_res: Option<ValId>) {
    let callee_ir = module.entries[target as usize].ir.clone().expect("callee ir");
    let callee_name = module.entries[target as usize].name;
    let ret_ty: TypeId = module.entries[target as usize].ret;
    let unit_ty = crate::check::unit_ty();
    let caller = module.entries[ci].ir.as_mut().expect("caller ir");

    // Fresh slots for every callee slot.
    let mut slot_map: Vec<u32> = Vec::new();
    for s in &callee_ir.slots {
        caller.slots.push(s.clone());
        slot_map.push(caller.slots.len() as u32 - 1);
    }
    // Fresh SSA values for every callee value.
    let mut val_map: Vec<ValId> = Vec::new();
    for ty in &callee_ir.vals {
        val_map.push(caller.push_val(*ty));
    }
    // Result slot (non-unit returns).
    let result_slot: Option<u32> = if ret_ty != unit_ty {
        caller.slots.push(crate::ir::SlotInfo { name: callee_name, ty: ret_ty, mode: Mode::Read });
        Some(caller.slots.len() as u32 - 1)
    } else {
        None
    };
    let cont = caller.new_block();
    let mut block_map: Vec<usize> = Vec::new();
    for _ in 0..callee_ir.blocks.len() {
        block_map.push(caller.new_block());
    }
    block_map[0] = blk;

    // Split the caller block at the call site.
    let orig_ops: Vec<Ins> = caller.blocks[blk].ops.drain(..).collect();
    let orig_term = caller.blocks[blk].term.take();
    let pre: Vec<Ins> = orig_ops[..idx].to_vec();
    let post: Vec<Ins> = orig_ops[idx + 1..].to_vec();
    let call_args: Vec<ValId> = match &orig_ops[idx].op {
        Op::Call { args, .. } => args.clone(),
        _ => unreachable!(),
    };

    // Result value materialised in the continuation block.
    let result_val = caller.push_val(ret_ty);
    let mut cont_ops: Vec<Ins> = Vec::new();
    if let Some(rs) = result_slot {
        cont_ops.push(Ins { res: Some(result_val), op: Op::Load(rs) });
    } else {
        cont_ops.push(Ins { res: Some(result_val), op: Op::ConstI(0) });
    }
    // Rewrite post-call ops + original terminator through call_res->result_val.
    let mut sub: Vec<ValId> = (0..caller.vals.len() as u32).map(ValId).collect();
    if let Some(cr) = call_res {
        if (cr.0 as usize) < sub.len() {
            sub[cr.0 as usize] = result_val;
        }
    }
    for ins in &post {
        let mut ins2 = ins.clone();
        remap_op(&mut ins2.op, &sub);
        cont_ops.push(ins2);
    }
    caller.blocks[cont].ops = cont_ops;
    caller.blocks[cont].term = orig_term.map(|t| match t {
        Term::Ret(v) => Term::Ret(resolve(&sub, v)),
        Term::Br { cond, t, f } => Term::Br { cond: resolve(&sub, cond), t, f },
        Term::Jmp(t) => Term::Jmp(t),
    });

    // Param stores.
    let mut head_ops: Vec<Ins> = pre;
    for (pi, argv) in call_args.iter().enumerate() {
        if pi < slot_map.len() {
            head_ops.push(Ins { res: None, op: Op::Store(slot_map[pi], *argv) });
        }
    }

    // Copy callee blocks (block 0 lands in the caller block).
    for (cbi, cb) in callee_ir.blocks.iter().enumerate() {
        let dest = block_map[cbi];
        let mut ops: Vec<Ins> = Vec::new();
        for ins in &cb.ops {
            let mut ins2 = ins.clone();
            remap_op_inline(&mut ins2.op, &val_map, &slot_map);
            if let Some(r) = ins.res {
                ins2.res = Some(val_map.get(r.0 as usize).copied().unwrap_or(r));
            }
            ops.push(ins2);
        }
        let term = cb.term.clone().map(|t| match t {
            Term::Jmp(x) => Term::Jmp(block_map.get(x).copied().unwrap_or(x)),
            Term::Br { cond, t, f } => Term::Br {
                cond: val_map.get(cond.0 as usize).copied().unwrap_or(cond),
                t: block_map.get(t).copied().unwrap_or(t),
                f: block_map.get(f).copied().unwrap_or(f),
            },
            Term::Ret(v) => {
                // Store into result slot (if any) happens in this block.
                if let Some(rs) = result_slot {
                    let mv = val_map.get(v.0 as usize).copied().unwrap_or(v);
                    ops.push(Ins { res: None, op: Op::Store(rs, mv) });
                }
                Term::Jmp(cont)
            }
        });
        if cbi == 0 {
            head_ops.extend(ops);
            caller.blocks[blk].term = term;
        } else {
            caller.blocks[dest].ops = ops;
            caller.blocks[dest].term = term;
        }
    }
    caller.blocks[blk].ops = std::mem::take(&mut head_ops);
    // Rewrite remaining uses of the call result in other blocks (e.g.
    // Payload(sum) in a match arm dominated by the continuation).
    if let Some(cr) = call_res {
        if (cr.0 as usize) < sub.len() && sub[cr.0 as usize] != cr {
            for b in caller.blocks.iter_mut() {
                for ins in b.ops.iter_mut() {
                    remap_op(&mut ins.op, &sub);
                }
                match &mut b.term {
                    Some(Term::Ret(v)) => *v = resolve(&sub, *v),
                    Some(Term::Br { cond, .. }) => *cond = resolve(&sub, *cond),
                    _ => {}
                }
            }
        }
    }
    let _ = NO_VAL;
}
