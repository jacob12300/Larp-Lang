//! Flat `u32`-indexed typed SSA/3-address IR (~20 ops). Values are
//! `ValId` indices into `IrFn::vals` (each with a `TypeId`); locals are
//! slots. Only basic const-fold and dead-code elimination (M3 adds more).
use crate::{Ctx, SymId, TypeId};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct ValId(pub u32);
pub const NO_VAL: ValId = ValId(u32::MAX);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Read,
    Mut,
    Move,
}

/// One instruction; `res` is the SSA result for value-producing ops.
#[derive(Clone, Debug)]
pub struct Ins {
    pub res: Option<ValId>,
    pub op: Op,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum AluOp {
    Add, Sub, Mul, Div, // trapping
    AddW, SubW, MulW, // wrapping
    AddS, SubS, MulS, // saturating
    Shl, Lsr, Asr, And, Or, Xor,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum CmpOp {
    Lt, Gt, Le, Ge, Eq, Ne,
}

#[derive(Clone, Debug)]
pub enum Op {
    ConstI(i64),
    ConstF(f64),
    ConstBool(bool),
    Copy(ValId),
    Load(u32),
    Store(u32, ValId),
    Alu { op: AluOp, a: ValId, b: ValId },
    Cmp { op: CmpOp, a: ValId, b: ValId },
    Sel { c: ValId, a: ValId, b: ValId },
    Cast { a: ValId, to: TypeId },
    Call { target: u32, args: Vec<ValId> },
    FieldLd { obj: ValId, field: u32 },
    FieldSt { obj: ValId, field: u32, val: ValId },
    BitLd { obj: ValId, bit_off: u64, bits: u32, ty: TypeId },
    BitSt { obj: ValId, bit_off: u64, bits: u32, val: ValId, ty: TypeId },
    IndexLd { base: ValId, idx: ValId, len: Option<ValId> },
    IndexSt { base: ValId, idx: ValId, len: Option<ValId>, val: ValId },
    /// Projected SoA column load/store (M8): a single scalar field
    /// of a struct element, loaded/stored directly from its column
    /// without materialising the whole element.
    ColLd { base: ValId, idx: ValId, len: Option<ValId>, col: u32 },
    ColSt { base: ValId, idx: ValId, len: Option<ValId>, col: u32, val: ValId },
    MakeStruct { ty: TypeId, vals: Vec<ValId> },
    MakeSum { ty: TypeId, variant: u32, payload: Option<ValId> },
    Untag { sum: ValId },
    Payload { sum: ValId, variant: u32 },
    Len { base: ValId },
    Slice { base: ValId, off: Option<ValId>, len: ValId },
    /// Address (usize) of a read-only constant array blob named in
    /// `name` (a module const), plus `byte_off`. Pure: no allocation,
    /// no memory access — safe to hoist/deduplicate.
    RodataAddr { name: String, byte_off: u64 },
    /// Slice over a `.rodata` constant array: result is a pointer
    /// to a backend-managed static header `{data, len}` for the
    /// (name, byte_off, len_elems) triple — zero allocation, valid
    /// for the process lifetime, safe to return. Pure at IR level.
    RodataSlice { name: String, byte_off: u64, len_elems: u64 },
    Alloc { ty: TypeId, len: ValId },
    Addr { place: AddrPlace },
    Bswap { a: ValId, ty: TypeId },
    Fence,
    Trap,
    /// Raw OS syscall: `nr` plus six arguments, i64 result (the
    /// kernel clobbers registers like a call; never folded away).
    Syscall { nr: ValId, args: [ValId; 6] },
}

#[derive(Clone, Copy, Debug)]
pub enum AddrPlace {
    Slot(u32),
    Index { base: ValId, idx: ValId },
    Field { base: ValId, field: u32 },
}

#[derive(Clone, Debug)]
pub enum Term {
    Jmp(usize),
    Br { cond: ValId, t: usize, f: usize },
    Ret(ValId),
    /// Dense integer dispatch (M9): jump to
    /// `targets[scrut - base]` when `0 <= scrut - base < len`,
    /// else `default`. Produced by the optimizer's jump-table
    /// lowering of cmp-chains (>= 4 dense equality tags).
    JumpTable { scrut: ValId, base: i64, targets: Vec<usize>, default: usize },
}

#[derive(Clone, Debug)]
pub struct Block {
    pub ops: Vec<Ins>,
    pub term: Option<Term>,
}

#[derive(Clone, Debug)]
pub struct SlotInfo {
    pub name: SymId,
    pub ty: TypeId,
    pub mode: Mode,
}

#[derive(Clone, Debug)]
pub struct IrFn {
    pub name: String,
    pub slots: Vec<SlotInfo>,
    pub blocks: Vec<Block>,
    /// Type of each SSA value, indexed by `ValId`.
    pub vals: Vec<TypeId>,
}
impl IrFn {
    pub fn new(name: String) -> Self {
        IrFn { name, slots: Vec::new(), blocks: Vec::new(), vals: Vec::new() }
    }
    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block { ops: Vec::new(), term: None });
        self.blocks.len() - 1
    }
    pub fn push_val(&mut self, ty: TypeId) -> ValId {
        self.vals.push(ty);
        ValId(self.vals.len() as u32 - 1)
    }
}

impl Op {
    /// Allocation-free operand visit (hot-path twin of `operands`).
    pub fn for_each_operand(&self, f: &mut impl FnMut(ValId)) {
        match self {
            Op::Copy(a) | Op::Cast { a, .. } | Op::Bswap { a, .. } => f(*a),
            Op::Load(_) | Op::ConstI(_) | Op::ConstF(_) | Op::ConstBool(_) | Op::Fence | Op::Trap => {}
            Op::RodataAddr { .. } | Op::RodataSlice { .. } => {}
            Op::Syscall { nr, args } => {
                f(*nr);
                for a in args {
                    f(*a);
                }
            }
            Op::Store(_, a) => f(*a),
            Op::Alu { a, b, .. } | Op::Cmp { a, b, .. } => {
                f(*a);
                f(*b);
            }
            Op::Sel { c, a, b } => {
                f(*c);
                f(*a);
                f(*b);
            }
            Op::Call { args, .. } => {
                for a in args {
                    f(*a);
                }
            }
            Op::FieldLd { obj, .. } | Op::BitLd { obj, .. } => f(*obj),
            Op::FieldSt { obj, val, .. } | Op::BitSt { obj, val, .. } => {
                f(*obj);
                f(*val);
            }
            Op::IndexLd { base, idx, len } => {
                f(*base);
                f(*idx);
                if let Some(l) = len {
                    f(*l);
                }
            }
            Op::IndexSt { base, idx, len, val } => {
                f(*base);
                f(*idx);
                f(*val);
                if let Some(l) = len {
                    f(*l);
                }
            }
            Op::ColLd { base, idx, len, .. } => {
                f(*base);
                f(*idx);
                if let Some(l) = len {
                    f(*l);
                }
            }
            Op::ColSt { base, idx, len, val, .. } => {
                f(*base);
                f(*idx);
                f(*val);
                if let Some(l) = len {
                    f(*l);
                }
            }
            Op::MakeStruct { vals, .. } => {
                for v in vals {
                    f(*v);
                }
            }
            Op::MakeSum { payload, .. } => {
                if let Some(p) = payload {
                    f(*p);
                }
            }
            Op::Untag { sum } => f(*sum),
            Op::Payload { sum, .. } => f(*sum),
            Op::Len { base } => f(*base),
            Op::Slice { base, off, len } => {
                f(*base);
                if let Some(o) = off {
                    f(*o);
                }
                f(*len);
            }
            Op::Alloc { len, .. } => f(*len),
            Op::Addr { place } => match place {
                AddrPlace::Slot(_) => {}
                AddrPlace::Index { base, idx } => {
                    f(*base);
                    f(*idx);
                }
                AddrPlace::Field { base, .. } => f(*base),
            },
        }
    }
    pub fn operands(&self) -> Vec<ValId> {
        match self {
            Op::Copy(a) | Op::Cast { a, .. } | Op::Bswap { a, .. } => vec![*a],
            Op::Load(_) | Op::ConstI(_) | Op::ConstF(_) | Op::ConstBool(_) | Op::Fence | Op::Trap => Vec::new(),
            Op::Syscall { nr, args } => {
                let mut v = Vec::with_capacity(7);
                v.push(*nr);
                v.extend(args.iter().copied());
                v
            }
            Op::Store(_, a) => vec![*a],
            Op::Alu { a, b, .. } | Op::Cmp { a, b, .. } => vec![*a, *b],
            Op::Sel { c, a, b } => vec![*c, *a, *b],
            Op::Call { args, .. } => args.clone(),
            Op::FieldLd { obj, .. } | Op::BitLd { obj, .. } => vec![*obj],
            Op::FieldSt { obj, val, .. } | Op::BitSt { obj, val, .. } => vec![*obj, *val],
            Op::IndexLd { base, idx, len } => {
                let mut v = vec![*base, *idx];
                if let Some(l) = len { v.push(*l); }
                v
            }
            Op::IndexSt { base, idx, len, val } => {
                let mut v = vec![*base, *idx, *val];
                if let Some(l) = len { v.push(*l); }
                v
            }
            Op::ColLd { base, idx, len, .. } => {
                let mut v = vec![*base, *idx];
                if let Some(l) = len { v.push(*l); }
                v
            }
            Op::ColSt { base, idx, len, val, .. } => {
                let mut v = vec![*base, *idx, *val];
                if let Some(l) = len { v.push(*l); }
                v
            }
            Op::MakeStruct { vals, .. } => vals.clone(),
            Op::MakeSum { payload, .. } => payload.iter().copied().collect(),
            Op::Untag { sum } => vec![*sum],
            Op::Payload { sum, .. } => vec![*sum],
            Op::Len { base } => vec![*base],
            Op::Slice { base, off, len } => {
                let mut v = vec![*base];
                if let Some(o) = off { v.push(*o); }
                v.push(*len);
                v
            }
            Op::RodataAddr { .. } | Op::RodataSlice { .. } => Vec::new(),
            Op::Alloc { len, .. } => vec![*len],
            Op::Addr { place } => match place {
                AddrPlace::Slot(_) => Vec::new(),
                AddrPlace::Index { base, idx } => vec![*base, *idx],
                AddrPlace::Field { base, .. } => vec![*base],
            },
        }
    }
    pub fn side_effect(&self) -> bool {
        // Trapping ALU ops and bounds-checked loads must execute even
        // when their result is dead, or optimizers that drop the use
        // (folding, DCE) would silently remove the trap.
        matches!(self, Op::Store(..) | Op::IndexSt { .. } | Op::ColSt { .. } | Op::Call { .. } | Op::Fence | Op::Trap | Op::Syscall { .. } | Op::Alloc { .. } | Op::Addr { .. })
            || matches!(self, Op::Alu { op: AluOp::Add | AluOp::Sub | AluOp::Mul | AluOp::Div, .. })
            || matches!(self, Op::IndexLd { len: Some(_), .. } | Op::ColLd { len: Some(_), .. })
    }
}

#[derive(Clone, Copy)]
enum CVal {
    I(u64),
    F(f64),
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}
fn sext(v: u64, bits: u32) -> i128 {
    if bits >= 64 {
        v as i64 as i128
    } else {
        let m = 1u64 << (bits - 1);
        ((v & mask(bits)) ^ m).wrapping_sub(m) as i64 as i128
    }
}
fn lo_hi(bits: u32, signed: bool) -> (i128, i128) {
    if signed {
        if bits >= 64 {
            (i64::MIN as i128, i64::MAX as i128)
        } else {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        }
    } else if bits >= 64 {
        (0, u64::MAX as i128)
    } else {
        (0, mask(bits) as i128)
    }
}
fn dom(v: CVal, bits: u32, signed: bool) -> i128 {
    match v {
        CVal::I(x) => if signed { sext(x, bits) } else { (x & mask(bits)) as i128 },
        CVal::F(_) => 0,
    }
}

/// Basic const-fold over constants. Trapping ops that would overflow the
/// exact width (or divide by zero) are deliberately left unfolded so the
/// runtime trap still fires.
pub fn fold(ctx: &Ctx, f: &mut IrFn) {
    let mut cs: Vec<Option<CVal>> = vec![None; f.vals.len()];
    let mut sum_var: Vec<Option<u32>> = vec![None; f.vals.len()];
    let mut sum_pay: Vec<Option<ValId>> = vec![None; f.vals.len()];
    let get = |cs: &Vec<Option<CVal>>, v: ValId| cs.get(v.0 as usize).copied().flatten();
    for b in 0..f.blocks.len() {
        for i in 0..f.blocks[b].ops.len() {
            // Compute under an immutable borrow, then apply: avoids
            // cloning every instruction (and its Vec operands).
            let (res, replace, cres) = {
                let ins = &f.blocks[b].ops[i];
                let res = ins.res;
                let mut replace: Option<Op> = None;
                let mut cres: Option<CVal> = None;
                match &ins.op {
                Op::ConstI(v) => cres = Some(CVal::I(*v as u64)),
                Op::ConstF(v) => cres = Some(CVal::F(*v)),
                Op::ConstBool(v) => cres = Some(CVal::I(if *v { 1 } else { 0 })),
                Op::Copy(a) => cres = get(&cs, *a),
                Op::Alu { op, a, b: b2 } => {
                    if let Some(r) = res {
                        cres = fold_alu(ctx, *op, f.vals[r.0 as usize], get(&cs, *a), get(&cs, *b2));
                        if let Some(cv) = cres {
                            replace = Some(match cv { CVal::I(x) => Op::ConstI(x as i64), CVal::F(x) => Op::ConstF(x) });
                        }
                    }
                }
                Op::Cmp { op, a, b: b2 } => {
                    cres = fold_cmp(ctx, *op, f.vals[a.0 as usize], get(&cs, *a), get(&cs, *b2));
                    if let Some(cv) = cres {
                        replace = Some(match cv { CVal::I(x) => Op::ConstI(x as i64), CVal::F(x) => Op::ConstF(x) });
                    }
                }
                Op::Cast { a, to } => {
                    cres = fold_cast(ctx, *to, f.vals[a.0 as usize], get(&cs, *a));
                    if let Some(cv) = cres {
                        replace = Some(match cv { CVal::I(x) => Op::ConstI(x as i64), CVal::F(x) => Op::ConstF(x) });
                    }
                }
                Op::Sel { c, a, b: b2 } => {
                    if let Some(CVal::I(x)) = get(&cs, *c) {
                        let pick = if x != 0 { *a } else { *b2 };
                        replace = Some(Op::Copy(pick));
                        cres = get(&cs, pick);
                    }
                }
                Op::MakeSum { variant, payload, .. } => {
                    if let Some(r) = res {
                        sum_var[r.0 as usize] = Some(*variant);
                        sum_pay[r.0 as usize] = *payload;
                    }
                }
                Op::Untag { sum } => {
                    if let Some(v) = sum_var.get(sum.0 as usize).copied().flatten() {
                        cres = Some(CVal::I(v as u64));
                        replace = Some(Op::ConstI(v as i64));
                    }
                }
                Op::Payload { sum, variant } => {
                    if sum_var.get(sum.0 as usize).copied().flatten() == Some(*variant) {
                        if let Some(pv) = sum_pay.get(sum.0 as usize).copied().flatten() {
                            cres = get(&cs, pv);
                            replace = Some(Op::Copy(pv));
                        }
                    }
                }
                _ => {}
                }
                (res, replace, cres)
            };
            if let Some(op2) = replace {
                f.blocks[b].ops[i].op = op2;
            }
            if let (Some(r), Some(cv)) = (res, cres) {
                cs[r.0 as usize] = Some(cv);
            }
        }
    }
}

fn fold_alu(ctx: &Ctx, op: AluOp, ty: TypeId, a: Option<CVal>, b: Option<CVal>) -> Option<CVal> {
    let (x, y) = (a?, b?);
    let si = crate::check::scalar_of(ctx, ty)?;
    if si.float {
        let (p, q) = match (x, y) {
            (CVal::F(p), CVal::F(q)) => (p, q),
            (CVal::I(p), CVal::F(q)) => (p as f64, q),
            (CVal::F(p), CVal::I(q)) => (p, q as f64),
            _ => return None,
        };
        return Some(CVal::F(match op {
            AluOp::Add => p + q,
            AluOp::Sub => p - q,
            AluOp::Mul => p * q,
            AluOp::Div => p / q,
            _ => return None,
        }));
    }
    let bits = si.bits;
    let (lo, hi) = lo_hi(bits, si.signed);
    let xu = match x { CVal::I(v) => v & mask(bits), _ => return None };
    let yu = match y { CVal::I(v) => v & mask(bits), _ => return None };
    let signed_res = |r: i128| -> Option<CVal> { Some(CVal::I((r as u64) & mask(bits))) };
    match op {
        AluOp::And => Some(CVal::I(xu & yu)),
        AluOp::Or => Some(CVal::I(xu | yu)),
        AluOp::Xor => Some(CVal::I(xu ^ yu)),
        AluOp::Shl => Some(CVal::I((xu << (yu & 63)) & mask(bits))),
        AluOp::Lsr => Some(CVal::I((xu >> (yu & 63)) & mask(bits))),
        AluOp::Asr => {
            let s = sext(xu, bits);
            Some(CVal::I(((s >> (yu & 63)) as u64) & mask(bits)))
        }
        AluOp::AddW | AluOp::SubW | AluOp::MulW => {
            let (p, q) = (dom(x, bits, si.signed), dom(y, bits, si.signed));
            let r = match op { AluOp::AddW => p + q, AluOp::SubW => p - q, _ => p * q };
            signed_res(r)
        }
        AluOp::AddS | AluOp::SubS | AluOp::MulS => {
            let (p, q) = (dom(x, bits, si.signed), dom(y, bits, si.signed));
            let r = match op { AluOp::AddS => p + q, AluOp::SubS => p - q, _ => p * q };
            signed_res(r.clamp(lo, hi))
        }
        AluOp::Add | AluOp::Sub | AluOp::Mul => {
            let (p, q) = (dom(x, bits, si.signed), dom(y, bits, si.signed));
            let r = match op { AluOp::Add => p + q, AluOp::Sub => p - q, _ => p * q };
            // Leave overflow unfolded so the runtime trap fires.
            if r < lo || r > hi { None } else { signed_res(r) }
        }
        AluOp::Div => {
            let (p, q) = (dom(x, bits, si.signed), dom(y, bits, si.signed));
            if q == 0 || (si.signed && p == lo && q == -1) {
                None
            } else {
                signed_res(p / q)
            }
        }
    }
}

fn fold_cmp(ctx: &Ctx, op: CmpOp, ty: TypeId, a: Option<CVal>, b: Option<CVal>) -> Option<CVal> {
    let (x, y) = (a?, b?);
    let si = crate::check::scalar_of(ctx, ty)?;
    let r = if si.float {
        let (p, q) = match (x, y) {
            (CVal::F(p), CVal::F(q)) => (p, q),
            (CVal::I(p), CVal::F(q)) => (p as f64, q),
            (CVal::F(p), CVal::I(q)) => (p, q as f64),
            _ => return None,
        };
        match op {
            CmpOp::Lt => p < q, CmpOp::Gt => p > q, CmpOp::Le => p <= q,
            CmpOp::Ge => p >= q, CmpOp::Eq => p == q, CmpOp::Ne => p != q,
        }
    } else {
        let (p, q) = (dom(x, si.bits, si.signed), dom(y, si.bits, si.signed));
        match op {
            CmpOp::Lt => p < q, CmpOp::Gt => p > q, CmpOp::Le => p <= q,
            CmpOp::Ge => p >= q, CmpOp::Eq => p == q, CmpOp::Ne => p != q,
        }
    };
    Some(CVal::I(if r { 1 } else { 0 }))
}

fn fold_cast(ctx: &Ctx, to: TypeId, from_ty: TypeId, a: Option<CVal>) -> Option<CVal> {
    let v = a?;
    let dsi = crate::check::scalar_of(ctx, to)?;
    let ssi = crate::check::scalar_of(ctx, from_ty)?;
    match (v, ssi.float, dsi.float) {
        (CVal::F(f), true, true) => Some(CVal::F(f)),
        (CVal::F(f), true, false) => {
            let (lo, hi) = lo_hi(dsi.bits, dsi.signed);
            let t = f.trunc();
            if t < lo as f64 || t > hi as f64 { None } else { Some(CVal::I((t as i128 as u64) & mask(dsi.bits))) }
        }
        (CVal::I(x), false, true) => {
            let d = dom(CVal::I(x), ssi.bits, ssi.signed);
            Some(CVal::F(d as f64))
        }
        (CVal::I(x), false, false) => {
            let d = dom(CVal::I(x), ssi.bits, ssi.signed);
            Some(CVal::I((d as u64) & mask(dsi.bits)))
        }
        (CVal::F(f), false, true) => Some(CVal::F(f)),
        _ => None,
    }
}

/// Dead-code elimination: pure ops whose result is unused are removed.
pub fn dce(f: &mut IrFn) {
    // Worklist marking from roots (terminator operands + operands of
    // side-effecting instructions), expanding through def sites. This
    // reaches the same least fixpoint as the former repeated whole-CFG
    // scans in one O(ops) pass over the def-use graph.
    let mut live = vec![false; f.vals.len()];
    let mut def: Vec<Option<(usize, usize)>> = vec![None; f.vals.len()];
    for (bi, blk) in f.blocks.iter().enumerate() {
        for (ii, ins) in blk.ops.iter().enumerate() {
            if let Some(r) = ins.res {
                let i = r.0 as usize;
                if i < def.len() && def[i].is_none() {
                    def[i] = Some((bi, ii));
                }
            }
        }
    }
    fn seed(v: ValId, live: &[bool], work: &mut Vec<ValId>) {
        let i = v.0 as usize;
        if i < live.len() && !live[i] {
            work.push(v);
        }
    }
    let mut work: Vec<ValId> = Vec::new();
    for blk in &f.blocks {
        if let Some(t) = &blk.term {
            match t {
                Term::Ret(v) => seed(*v, &live, &mut work),
                Term::Br { cond, .. } => seed(*cond, &live, &mut work),
                Term::JumpTable { scrut, .. } => seed(*scrut, &live, &mut work),
                Term::Jmp(_) => {}
            }
        }
        for ins in &blk.ops {
            if ins.op.side_effect() {
                ins.op.for_each_operand(&mut |v| seed(v, &live, &mut work));
            }
        }
    }
    while let Some(v) = work.pop() {
        let i = v.0 as usize;
        if i >= live.len() || live[i] {
            continue;
        }
        live[i] = true;
        if let Some((bi, ii)) = def[i] {
            f.blocks[bi].ops[ii].op.for_each_operand(&mut |o| seed(o, &live, &mut work));
        }
    }
    for blk in f.blocks.iter_mut() {
        blk.ops.retain(|ins| {
            ins.op.side_effect() || ins.res.map_or(false, |r| live[r.0 as usize])
        });
    }
}

pub fn optimize(ctx: &Ctx, f: &mut IrFn) {
    fold(ctx, f);
    dce(f);
}
