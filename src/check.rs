//! Stage-1 checker + lowering to IR: exact-width types, struct layout
//! (`:aos` explicit pads / `:tight` bit-adjacent / `:linear`), SoA/AoS
//! shapes, sums/`match`, ownership (exclusivity E020, linear E021,
//! second-class refs E025, sub-byte addressing E022) and flow narrowing.
//! Errors keep the M0 one-line format with macro provenance chains.
use crate::ir::{AddrPlace, AluOp, CmpOp, Ins, IrFn, Mode, Op, SlotInfo, Term, ValId as SVal, NO_VAL};
use crate::sexpr::SexpKind;
use crate::*;

fn err(code: &'static str, span: SpanId, rule: &'static str, msg: String) -> Err {
    Err::new(code, span, rule, msg)
}

/// Phase timers for `larp build --timings` (nanoseconds, accumulated
/// across calls within one process; the CLI resets them per build).
pub static EXPAND_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static CHECK_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static IR_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn phase_add(slot: &std::sync::atomic::AtomicU64, t: std::time::Instant) {
    slot.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

// ---- Types ------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Endian {
    Le,
    Be,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ScalarInfo {
    pub bits: u32,
    pub signed: bool,
    pub float: bool,
    pub wire: Option<Endian>,
    pub ptr: bool,
}
impl ScalarInfo {
    pub fn int(bits: u32, signed: bool) -> Self {
        ScalarInfo { bits, signed, float: false, wire: None, ptr: false }
    }
    pub fn float(bits: u32) -> Self {
        ScalarInfo { bits, signed: true, float: true, wire: None, ptr: false }
    }
}
pub fn scalar_name(s: &ScalarInfo) -> String {
    if s.ptr {
        return "ptr".to_string();
    }
    if s.float {
        return format!("f{}", s.bits);
    }
    let base = match (s.bits, s.signed) {
        (64, false) => "usize".to_string(),
        (64, true) => "isize".to_string(),
        _ => format!("{}{}", if s.signed { "i" } else { "u" }, s.bits),
    };
    match s.wire {
        Some(Endian::Le) => format!("{}le", base),
        Some(Endian::Be) => format!("{}be", base),
        None => base,
    }
}
pub fn scalar_of_name(name: &str) -> Option<ScalarInfo> {
    match name {
        "bool" => return Some(ScalarInfo::int(1, false)),
        "usize" => return Some(ScalarInfo::int(64, false)),
        "isize" => return Some(ScalarInfo::int(64, true)),
        "f32" => return Some(ScalarInfo::float(32)),
        "f64" => return Some(ScalarInfo::float(64)),
        _ => {}
    }
    for (suf, wire, bits) in [("le", Endian::Le, 16u32), ("be", Endian::Be, 16u32)] {
        let _ = suf;
        let _ = wire;
        let _ = bits;
    }
    let (wire, core) = if let Some(c) = name.strip_suffix("le") {
        (Some(Endian::Le), c)
    } else if let Some(c) = name.strip_suffix("be") {
        (Some(Endian::Be), c)
    } else {
        (None, name)
    };
    let b = core.as_bytes();
    if b.len() < 2 || (b[0] != b'u' && b[0] != b'i') {
        return None;
    }
    let digits = &core[1..];
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let bits: u32 = digits.parse().ok()?;
    if !(1..=64).contains(&bits) {
        return None;
    }
    if wire.is_some() && !matches!(bits, 16 | 32 | 64) {
        return None;
    }
    Some(ScalarInfo { bits, signed: b[0] == b'i', float: false, wire, ptr: false })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StructMode {
    Aos,
    Tight,
}
#[derive(Clone, Debug)]
pub struct FieldInfo {
    pub name: SymId,
    pub ty: TypeId,
    pub bit_off: u64,
    pub bits: u32,
    pub pad: bool,
    pub span: SpanId,
}
#[derive(Clone, Debug)]
pub struct RawField {
    pub name: SymId,
    pub ty: TypeId,
    pub pad: bool,
    pub span: SpanId,
}
#[derive(Clone, Debug)]
pub struct StructInfo {
    pub name: SymId,
    pub c_name: String,
    pub mode: StructMode,
    pub linear: bool,
    pub fields: Vec<FieldInfo>,
    pub raw: Vec<RawField>,
    pub ready: bool,
    pub size: u64,
    pub align: u64,
    pub span: SpanId,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LenForm {
    Lit(u64),
    Sym(SymId),
}
#[derive(Clone, Debug)]
pub enum TypeInfo {
    Unit,
    Scalar(ScalarInfo),
    Struct(StructInfo),
    Sum { variants: Vec<TypeId>, tag_bits: u32, span: SpanId },
    Fixed { len: u64, elem: TypeId },
    Slice { elem: TypeId },
    Soa { len: LenForm, elem: TypeId, tight: bool },
    Aos { len: LenForm, elem: TypeId, tight: bool },
}

pub fn scalar_of(ctx: &Ctx, ty: TypeId) -> Option<ScalarInfo> {
    match ctx.types.get(ty.0 as usize) {
        Some(TypeInfo::Scalar(s)) => Some(*s),
        _ => None,
    }
}
pub fn struct_info(ctx: &Ctx, ty: TypeId) -> Option<&StructInfo> {
    match ctx.types.get(ty.0 as usize) {
        Some(TypeInfo::Struct(s)) => Some(s),
        _ => None,
    }
}
pub fn unit_ty() -> TypeId {
    TypeId(0)
}
pub fn ty_name(ctx: &Ctx, ty: TypeId) -> String {
    match ctx.types.get(ty.0 as usize) {
        Some(TypeInfo::Unit) => "()".to_string(),
        Some(TypeInfo::Scalar(s)) => scalar_name(s),
        Some(TypeInfo::Struct(s)) => ctx.sym_name(s.name).to_string(),
        Some(TypeInfo::Sum { variants, .. }) => {
            variants.iter().map(|v| ty_name(ctx, *v)).collect::<Vec<_>>().join(" | ")
        }
        Some(TypeInfo::Fixed { len, elem }) => format!("[{}]{}", len, ty_name(ctx, *elem)),
        Some(TypeInfo::Slice { elem }) => format!("[{}]", ty_name(ctx, *elem)),
        Some(TypeInfo::Soa { len, elem, tight }) => {
            format!("(soa {} {}{})", len_name(ctx, *len), ty_name(ctx, *elem), if *tight { " :tight" } else { "" })
        }
        Some(TypeInfo::Aos { len, elem, tight }) => {
            format!("(aos {} {}{})", len_name(ctx, *len), ty_name(ctx, *elem), if *tight { " :tight" } else { "" })
        }
        None => "?".to_string(),
    }
}
fn len_name(ctx: &Ctx, l: LenForm) -> String {
    match l {
        LenForm::Lit(n) => n.to_string(),
        LenForm::Sym(s) => ctx.sym_name(s).to_string(),
    }
}
pub fn ty_eq(ctx: &Ctx, a: TypeId, b: TypeId, depth: u32) -> bool {
    if a == b {
        return true;
    }
    if depth > 32 || a == NO_TYPE || b == NO_TYPE {
        return false;
    }
    match (&ctx.types[a.0 as usize], &ctx.types[b.0 as usize]) {
        (TypeInfo::Scalar(x), TypeInfo::Scalar(y)) => x == y,
        (TypeInfo::Sum { variants: x, .. }, TypeInfo::Sum { variants: y, .. }) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| ty_eq(ctx, *p, *q, depth + 1))
        }
        (TypeInfo::Fixed { len: x, elem: p }, TypeInfo::Fixed { len: y, elem: q }) => x == y && ty_eq(ctx, *p, *q, depth + 1),
        (TypeInfo::Slice { elem: p }, TypeInfo::Slice { elem: q }) => ty_eq(ctx, *p, *q, depth + 1),
        (TypeInfo::Soa { len: x, elem: p, tight: t1 }, TypeInfo::Soa { len: y, elem: q, tight: t2 }) => {
            x == y && t1 == t2 && ty_eq(ctx, *p, *q, depth + 1)
        }
        (TypeInfo::Aos { len: x, elem: p, tight: t1 }, TypeInfo::Aos { len: y, elem: q, tight: t2 }) => {
            x == y && t1 == t2 && ty_eq(ctx, *p, *q, depth + 1)
        }
        _ => false,
    }
}
pub fn is_linear_ty(ctx: &Ctx, ty: TypeId) -> bool {
    struct_info(ctx, ty).map_or(false, |s| s.linear)
}
fn is_agg(ctx: &Ctx, ty: TypeId) -> bool {
    matches!(ctx.types[ty.0 as usize], TypeInfo::Struct(_) | TypeInfo::Sum { .. } | TypeInfo::Fixed { .. } | TypeInfo::Slice { .. } | TypeInfo::Soa { .. } | TypeInfo::Aos { .. })
}
fn col_bytes(bits: u32, float: bool, tight: bool, n: u64) -> u64 {
    if float {
        return n * (bits as u64 / 8);
    }
    if bits.is_power_of_two() {
        return ((n * bits as u64 + 63) / 64) * 8;
    }
    if tight {
        (n * bits as u64 + 7) / 8
    } else {
        n * 8 // :fast — one u64 slot per element, masked to W bits
    }
}
pub fn type_size(ctx: &Ctx, ty: TypeId) -> u64 {
    match &ctx.types[ty.0 as usize] {
        TypeInfo::Unit => 0,
        TypeInfo::Scalar(s) => (s.bits as u64 + 7) / 8,
        TypeInfo::Struct(s) => s.size,
        TypeInfo::Fixed { len, elem } => len * type_size(ctx, *elem),
        TypeInfo::Slice { .. } => 16,
        TypeInfo::Sum { variants, tag_bits, .. } => {
            let tb = tag_bytes(*tag_bits);
            tb + variants.iter().map(|v| type_size(ctx, *v)).max().unwrap_or(0)
        }
        TypeInfo::Soa { len, elem, tight } => {
            let n = match len { LenForm::Lit(n) => *n, LenForm::Sym(_) => return 0 };
            soa_bytes(ctx, *elem, *tight, n)
        }
        TypeInfo::Aos { len, elem, .. } => match len {
            LenForm::Lit(n) => n * type_size(ctx, *elem),
            LenForm::Sym(_) => 0,
        },
    }
}
fn soa_bytes(ctx: &Ctx, elem: TypeId, tight: bool, n: u64) -> u64 {
    match &ctx.types[elem.0 as usize] {
        TypeInfo::Scalar(s) => col_bytes(s.bits, s.float, tight, n),
        TypeInfo::Struct(st) => st.fields.iter().filter(|f| !f.pad).map(|f| {
            match scalar_of(ctx, f.ty) {
                Some(s) => col_bytes(s.bits, s.float, tight, n),
                None => 0,
            }
        }).sum(),
        _ => 0,
    }
}
pub fn tag_bytes(tag_bits: u32) -> u64 {
    match tag_bits {
        0..=8 => 1,
        9..=16 => 2,
        17..=32 => 4,
        _ => 8,
    }
}
pub fn type_align(ctx: &Ctx, ty: TypeId) -> u64 {
    match &ctx.types[ty.0 as usize] {
        TypeInfo::Scalar(s) => {
            if s.float { (s.bits / 8) as u64 } else if s.bits < 8 { 1 } else { (s.bits as u64).div_ceil(8).min(8) }
        }
        TypeInfo::Struct(s) => s.align,
        TypeInfo::Fixed { elem, .. } => type_align(ctx, *elem),
        TypeInfo::Sum { tag_bits, .. } => tag_bytes(*tag_bits),
        _ => 8,
    }
}
fn type_bits(ctx: &Ctx, ty: TypeId, span: SpanId) -> LResult<u64> {
    match &ctx.types[ty.0 as usize] {
        TypeInfo::Unit => Ok(0),
        TypeInfo::Scalar(s) => Ok(s.bits as u64),
        TypeInfo::Struct(s) => Ok(s.size * 8),
        TypeInfo::Fixed { len, elem } => Ok(len * type_bits(ctx, *elem, span)?),
        TypeInfo::Slice { .. } => Ok(128),
        _ => Err(err("E017", span, "shape", format!("{} cannot be a struct field", ty_name(ctx, ty)))),
    }
}

pub struct FieldRefl {
    pub name: SymId,
    pub ty_name: String,
    pub byte_off: u64,
    pub bit_off: u64,
    pub bits: u32,
}
pub fn refl_fields(ctx: &Ctx, name: SymId) -> Option<Vec<FieldRefl>> {
    let id = find_struct(ctx, name)?;
    let st = struct_info(ctx, id)?;
    Some(st.fields.iter().filter(|f| !f.pad).map(|f| FieldRefl {
        name: f.name,
        ty_name: ty_name(ctx, f.ty),
        byte_off: f.bit_off / 8,
        bit_off: f.bit_off,
        bits: f.bits,
    }).collect())
}

fn scalar_ty(ctx: &mut Ctx, si: ScalarInfo) -> TypeId {
    for (i, t) in ctx.types.iter().enumerate() {
        if let TypeInfo::Scalar(s) = t {
            if *s == si {
                return TypeId(i as u32);
            }
        }
    }
    ctx.types.push(TypeInfo::Scalar(si));
    TypeId(ctx.types.len() as u32 - 1)
}
pub fn bool_ty(ctx: &mut Ctx) -> TypeId {
    scalar_ty(ctx, ScalarInfo::int(1, false))
}
pub fn usize_ty(ctx: &mut Ctx) -> TypeId {
    scalar_ty(ctx, ScalarInfo::int(64, false))
}
pub fn u64_ty(ctx: &mut Ctx) -> TypeId {
    scalar_ty(ctx, ScalarInfo::int(64, false))
}
pub fn i64_ty(ctx: &mut Ctx) -> TypeId {
    scalar_ty(ctx, ScalarInfo::int(64, true))
}
pub fn f64_ty(ctx: &mut Ctx) -> TypeId {
    scalar_ty(ctx, ScalarInfo::float(64))
}
pub fn find_struct(ctx: &Ctx, name: SymId) -> Option<TypeId> {
    ctx.types.iter().position(|t| matches!(t, TypeInfo::Struct(s) if s.name == name)).map(|i| TypeId(i as u32))
}
pub fn sanitize(name: &str) -> String {
    let mut out: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
    if out.is_empty() {
        out = "_".to_string();
    }
    if out.as_bytes()[0].is_ascii_digit() {
        out = format!("_{}", out);
    }
    match out.as_str() {
        "int" | "char" | "long" | "short" | "float" | "double" | "void" | "return" | "struct" | "union" | "static" | "extern" | "sizeof" | "if" | "else" | "for" | "while" | "do" | "switch" | "case" | "break" | "continue" | "const" | "volatile" | "signed" | "unsigned" | "enum" | "typedef" | "goto" | "register" | "auto" | "inline" | "restrict" | "_Bool" => format!("larp_{}", out),
        _ => out,
    }
}

// ---- Type parsing -----------------------------------------------------------

fn parse_type_at(ctx: &mut Ctx, forms: &[SexpId], i: &mut usize, span: SpanId, sys: bool) -> LResult<TypeId> {
    let form = *forms.get(*i).ok_or_else(|| err("E017", span, "shape", "missing type".to_string()))?;
    *i += 1;
    let fspan = ctx.span(form);
    match ctx.kind(form).clone() {
        SexpKind::Sym(s) => {
            let name = ctx.sym_name(s).to_string();
            if name == "ptr" || name == "volptr" {
                if !sys {
                    return Err(err("E006", fspan, "raw-without-sys", format!("{} requires a ~sys parameter in scope", name)));
                }
                return Ok(scalar_ty(ctx, ScalarInfo { bits: 64, signed: false, float: false, wire: None, ptr: true }));
            }
            if let Some(si) = scalar_of_name(&name) {
                return Ok(scalar_ty(ctx, si));
            }
            if let Some(id) = find_struct(ctx, s) {
                return Ok(id);
            }
            Err(err("E010", fspan, "undefined", format!("undefined type {}", name)))
        }
        SexpKind::List(es) => {
            if es.is_empty() {
                return Ok(unit_ty());
            }
            let head = ctx.sym_of(es[0]).map(|s| ctx.sym_name(s).to_string());
            match head.as_deref() {
                Some("soa") => parse_soa_aos(ctx, &es, fspan, sys, false),
                Some("aos") => parse_soa_aos(ctx, &es, fspan, sys, true),
                _ => {
                    let has_bar = es.iter().any(|e| ctx.sym_of(*e).map_or(false, |s| ctx.sym_name(s) == "|"));
                    if has_bar {
                        parse_sum(ctx, &es, fspan, sys)
                    } else {
                        Err(err("E017", fspan, "shape", "bad type form".to_string()))
                    }
                }
            }
        }
        SexpKind::Bracket(es) => {
            if es.len() != 1 {
                return Err(err("E017", fspan, "shape", "bad bracket type".to_string()));
            }
            if let SexpKind::Int(n) = ctx.kind(es[0]).clone() {
                if n < 0 {
                    return Err(err("E017", fspan, "shape", "negative array length".to_string()));
                }
                let mut j = *i;
                let elem = parse_type_at(ctx, forms, &mut j, fspan, sys)?;
                *i = j;
                let len = n as u64;
                for (idx, t) in ctx.types.iter().enumerate() {
                    if let TypeInfo::Fixed { len: l, elem: e } = t {
                        if *l == len && ty_eq(ctx, *e, elem, 0) {
                            return Ok(TypeId(idx as u32));
                        }
                    }
                }
                ctx.types.push(TypeInfo::Fixed { len, elem });
                return Ok(TypeId(ctx.types.len() as u32 - 1));
            }
            let mut j = 0;
            let elem = parse_type_at(ctx, &es, &mut j, fspan, sys)?;
            for (idx, t) in ctx.types.iter().enumerate() {
                if let TypeInfo::Slice { elem: e } = t {
                    if ty_eq(ctx, *e, elem, 0) {
                        return Ok(TypeId(idx as u32));
                    }
                }
            }
            ctx.types.push(TypeInfo::Slice { elem });
            Ok(TypeId(ctx.types.len() as u32 - 1))
        }
        _ => Err(err("E017", fspan, "shape", "bad type form".to_string())),
    }
}

fn parse_soa_aos(ctx: &mut Ctx, es: &[SexpId], span: SpanId, sys: bool, aos: bool) -> LResult<TypeId> {
    if es.len() < 3 {
        return Err(err("E017", span, "shape", "soa/aos needs length and element type".to_string()));
    }
    let len = match ctx.kind(es[1]).clone() {
        SexpKind::Int(n) => {
            if n < 0 {
                return Err(err("E017", span, "shape", "negative length".to_string()));
            }
            LenForm::Lit(n as u64)
        }
        SexpKind::Sym(s) => LenForm::Sym(s),
        _ => return Err(err("E017", span, "shape", "soa/aos length must be a literal or symbol".to_string())),
    };
    let mut i = 2;
    let elem = parse_type_at(ctx, es, &mut i, span, sys)?;
    let mut tight = false;
    if i < es.len() {
        match ctx.kind(es[i]).clone() {
            SexpKind::Sym(s) if ctx.sym_name(s) == ":tight" => tight = true,
            SexpKind::Sym(s) if ctx.sym_name(s) == ":fast" => tight = false,
            _ => return Err(err("E017", span, "shape", "soa/aos mode must be :fast or :tight".to_string())),
        }
        i += 1;
    }
    if i != es.len() {
        return Err(err("E017", span, "shape", "trailing tokens in soa/aos type".to_string()));
    }
    if aos {
        if tight && struct_info(ctx, elem).map_or(false, |s| s.mode == StructMode::Aos) {
            // Synthetic tight-layout clone of the element struct.
            let elem = tight_clone(ctx, elem, span)?;
            return Ok(push_aos(ctx, len, elem, true));
        }
        return Ok(push_aos(ctx, len, elem, tight));
    }
    validate_soa_elem(ctx, elem, span)?;
    let _ = &es;
    for (idx, t) in ctx.types.iter().enumerate() {
        if let TypeInfo::Soa { len: l, elem: e, tight: tg } = t {
            if *l == len && *tg == tight && ty_eq(ctx, *e, elem, 0) {
                return Ok(TypeId(idx as u32));
            }
        }
    }
    ctx.types.push(TypeInfo::Soa { len, elem, tight });
    Ok(TypeId(ctx.types.len() as u32 - 1))
}
fn push_aos(ctx: &mut Ctx, len: LenForm, elem: TypeId, tight: bool) -> TypeId {
    for (idx, t) in ctx.types.iter().enumerate() {
        if let TypeInfo::Aos { len: l, elem: e, tight: tg } = t {
            if *l == len && *tg == tight && ty_eq(ctx, *e, elem, 0) {
                return TypeId(idx as u32);
            }
        }
    }
    ctx.types.push(TypeInfo::Aos { len, elem, tight });
    TypeId(ctx.types.len() as u32 - 1)
}
fn tight_clone(ctx: &mut Ctx, elem: TypeId, span: SpanId) -> LResult<TypeId> {
    if let Some(s) = struct_info(ctx, elem) {
        if s.raw.iter().any(|_| false) {
            unreachable!()
        }
        let _ = s;
    }
    let (fields_raw, ready, name, _mode, linear) = match &ctx.types[elem.0 as usize] {
        TypeInfo::Struct(s) => (s.raw.clone(), s.ready, s.name, s.mode, s.linear),
        _ => return Err(err("E017", span, "shape", "aos :tight element must be a struct".to_string())),
    };
    if !ready {
        return Err(err("E017", span, "shape", "aos :tight element type not ready".to_string()));
    }
    let cname = format!("larp_{}_tight{}", sanitize(ctx.sym_name(name)), elem.0);
    let id = TypeId(ctx.types.len() as u32);
    ctx.types.push(TypeInfo::Struct(StructInfo {
        name, c_name: cname, mode: StructMode::Tight, linear, fields: Vec::new(), raw: Vec::new(), ready: true, size: 0, align: 1, span,
    }));
    let (fields, size, align) = layout_struct(ctx, name, StructMode::Tight, linear, &fields_raw, span)?;
    if let TypeInfo::Struct(s) = &mut ctx.types[id.0 as usize] {
        s.fields = fields;
        s.size = size;
        s.align = align;
        s.raw = fields_raw;
    }
    Ok(id)
}
fn validate_soa_elem(ctx: &Ctx, elem: TypeId, span: SpanId) -> LResult<()> {
    match &ctx.types[elem.0 as usize] {
        TypeInfo::Scalar(_) => Ok(()),
        TypeInfo::Struct(s) => {
            for f in &s.fields {
                if !f.pad && scalar_of(ctx, f.ty).is_none() {
                    return Err(err("E017", span, "shape", "soa element fields must be scalars".to_string()));
                }
            }
            Ok(())
        }
        _ => Err(err("E017", span, "shape", "soa element must be a scalar or struct".to_string())),
    }
}
fn parse_sum(ctx: &mut Ctx, es: &[SexpId], span: SpanId, sys: bool) -> LResult<TypeId> {
    let mut variants = Vec::new();
    let mut i = 0;
    loop {
        variants.push(parse_type_at(ctx, es, &mut i, span, sys)?);
        if i >= es.len() {
            break;
        }
        match ctx.kind(es[i]).clone() {
            SexpKind::Sym(s) if ctx.sym_name(s) == "|" => {
                i += 1;
                if i >= es.len() {
                    return Err(err("E017", span, "shape", "trailing | in sum type".to_string()));
                }
            }
            _ => return Err(err("E017", span, "shape", "expected | in sum type".to_string())),
        }
    }
    if variants.len() < 2 {
        return Err(err("E017", span, "shape", "sum type needs at least 2 variants".to_string()));
    }
    let tag_bits = tag_bits_for(variants.len());
    for (idx, t) in ctx.types.iter().enumerate() {
        if let TypeInfo::Sum { variants: v, .. } = t {
            if *v == variants {
                return Ok(TypeId(idx as u32));
            }
        }
    }
    ctx.types.push(TypeInfo::Sum { variants, tag_bits, span });
    Ok(TypeId(ctx.types.len() as u32 - 1))
}
fn tag_bits_for(n: usize) -> u32 {
    let mut b = 1u32;
    while (1usize << b) < n {
        b += 1;
    }
    b
}

// ---- Struct registration & layout ------------------------------------------

fn align_up(x: u64, a: u64) -> u64 {
    if a <= 1 { x } else { (x + a - 1) / a * a }
}

fn layout_struct(ctx: &Ctx, name: SymId, mode: StructMode, linear: bool, raw: &[RawField], _span: SpanId) -> LResult<(Vec<FieldInfo>, u64, u64)> {
    let mut out: Vec<FieldInfo> = Vec::new();
    let mut cur: u64 = 0;
    let mut maxal: u64 = 1;
    let nm = ctx.sym_name(name).to_string();
    for rf in raw {
        let bits = type_bits(ctx, rf.ty, rf.span)?;
        let (bit_off, fal_bytes) = match mode {
            StructMode::Tight => {
                if let Some(si) = scalar_of(ctx, rf.ty) {
                    if (si.wire.is_some() || si.float) && cur % 8 != 0 {
                        return Err(err("E017", rf.span, "shape", format!("tight field {} must be byte-aligned", ctx.sym_name(rf.name))));
                    }
                }
                let off = cur;
                cur += bits;
                (off, 1u64)
            }
            StructMode::Aos => {
                if rf.pad {
                    if bits < 8 {
                        let off = cur;
                        cur += bits;
                        (off, 1u64)
                    } else {
                        let aligned = align_up(cur, 8);
                        cur = aligned + bits;
                        (aligned, 1u64)
                    }
                } else if bits < 8 && scalar_of(ctx, rf.ty).map_or(false, |s| !s.float) {
                    let off = cur;
                    cur += bits;
                    (off, 1u64)
                } else {
                    let fal = type_align(ctx, rf.ty);
                    let aligned = align_up(cur, fal * 8);
                    let gap = (aligned / 8).saturating_sub(cur / 8 + if cur % 8 != 0 { 1 } else { 0 });
                    if gap > 0 {
                        return Err(err("E014", rf.span, "missing-pad", format!("struct {} missing explicit pad: {} pad byte(s) needed before field {}", nm, gap, ctx.sym_name(rf.name))));
                    }
                    cur = aligned + bits;
                    (aligned, fal)
                }
            }
        };
        if fal_bytes > maxal {
            maxal = fal_bytes;
        }
        out.push(FieldInfo { name: rf.name, ty: rf.ty, bit_off, bits: bits as u32, pad: rf.pad, span: rf.span });
    }
    let _ = linear;
    let size = match mode {
        StructMode::Tight => (cur + 7) / 8,
        StructMode::Aos => align_up((cur + 7) / 8, maxal),
    };
    let align = match mode {
        StructMode::Tight => 1,
        StructMode::Aos => maxal,
    };
    Ok((out, size, align))
}

fn ty_ready(ctx: &Ctx, ty: TypeId, depth: u32) -> bool {
    if depth > 64 {
        return true;
    }
    match &ctx.types[ty.0 as usize] {
        TypeInfo::Struct(s) => s.ready,
        TypeInfo::Fixed { elem, .. } => ty_ready(ctx, *elem, depth + 1),
        _ => true,
    }
}

fn register_types(ctx: &mut Ctx, forms: &[SexpId], skip_existing: bool) -> LResult<()> {
    let mut decls: Vec<SexpId> = Vec::new();
    let mut names: Vec<SymId> = Vec::new();
    for f in forms {
        if ctx.head_sym(*f).map_or(false, |s| ctx.sym_name(s) == "type") {
            let es = ctx.elems_ref(*f);
            if es.len() < 2 {
                return Err(err("E104", ctx.span(*f), "bad-form", "type needs a name".to_string()));
            }
            let name = ctx.sym_of(es[1]).ok_or_else(|| err("E104", ctx.span(es[1]), "bad-form", "type name must be a symbol".to_string()))?;
            if skip_existing && find_struct(ctx, name).is_some() {
                continue;
            }
            if names.contains(&name) {
                return Err(err("E011", ctx.span(*f), "duplicate", format!("duplicate type {}", ctx.sym_name(name))));
            }
            names.push(name);
            decls.push(*f);
        }
    }
    // Phase A: placeholders so field types can forward-reference.
    let mut ids: Vec<TypeId> = Vec::new();
    for (k, f) in decls.iter().enumerate() {
        let name = names[k];
        let es = ctx.elems_ref(*f);
        let _ = es;
        let id = TypeId(ctx.types.len() as u32);
        ctx.types.push(TypeInfo::Struct(StructInfo {
            name,
            c_name: format!("larp_{}", sanitize(ctx.sym_name(name))),
            mode: StructMode::Aos,
            linear: false,
            fields: Vec::new(),
            raw: Vec::new(),
            ready: false,
            size: 0,
            align: 1,
            span: ctx.span(*f),
        }));
        ids.push(id);
    }
    // Phase B: parse mode + raw fields.
    for (k, f) in decls.iter().enumerate() {
        let form = *f;
        let es = ctx.elems(form);
        let mut idx = 2usize;
        let mut mode = StructMode::Aos;
        let mut linear = false;
        if idx < es.len() {
            if let Some(s) = ctx.sym_of(es[idx]) {
                let m = ctx.sym_name(s).to_string();
                match m.as_str() {
                    ":tight" => { mode = StructMode::Tight; idx += 1; }
                    ":aos" => { mode = StructMode::Aos; idx += 1; }
                    ":linear" => { linear = true; idx += 1; }
                    _ => {}
                }
            }
        }
        let mut raw: Vec<RawField> = Vec::new();
        while idx < es.len() {
            let ff = es[idx];
            idx += 1;
            let fe = ctx.elems(ff);
            if fe.len() < 2 {
                return Err(err("E104", ctx.span(ff), "bad-form", "field needs (name type)".to_string()));
            }
            let fname = ctx.sym_of(fe[0]).ok_or_else(|| err("E104", ctx.span(fe[0]), "bad-form", "field name must be a symbol".to_string()))?;
            let pad = ctx.sym_name(fname) == "_";
            if !pad && raw.iter().any(|r: &RawField| !r.pad && r.name == fname) {
                return Err(err("E011", ctx.span(ff), "duplicate", format!("duplicate field {}", ctx.sym_name(fname))));
            }
            let mut j = 1usize;
            let ty = parse_type_at(ctx, &fe, &mut j, ctx.span(ff), false)?;
            raw.push(RawField { name: fname, ty, pad, span: ctx.span(ff) });
        }
        if let TypeInfo::Struct(s) = &mut ctx.types[ids[k].0 as usize] {
            s.mode = mode;
            s.linear = linear;
            s.raw = raw;
        }
    }
    // Phase C: fill layouts in dependency order.
    loop {
        let mut progress = false;
        let pending: Vec<TypeId> = ids.iter().copied().filter(|id| !struct_info(ctx, *id).map_or(true, |s| s.ready)).collect();
        if pending.is_empty() {
            break;
        }
        for id in &pending {
            let (mode, linear, raw, name, span) = match &ctx.types[id.0 as usize] {
                TypeInfo::Struct(s) => (s.mode, s.linear, s.raw.clone(), s.name, s.span),
                _ => continue,
            };
            if raw.iter().all(|r| ty_ready(ctx, r.ty, 0)) {
                let (fields, size, align) = layout_struct(ctx, name, mode, linear, &raw, span)?;
                if let TypeInfo::Struct(s) = &mut ctx.types[id.0 as usize] {
                    s.fields = fields;
                    s.size = size;
                    s.align = align;
                    s.ready = true;
                }
                progress = true;
            }
        }
        if !progress {
            let id = pending[0];
            let nm = match &ctx.types[id.0 as usize] {
                TypeInfo::Struct(s) => ctx.sym_name(s.name).to_string(),
                _ => "?".to_string(),
            };
            return Err(err("E017", ctx.span(decls[0]), "shape", format!("cyclic or unresolved struct layout for {}", nm)));
        }
    }
    Ok(())
}

// ---- Module / functions / consts -------------------------------------------

#[derive(Clone, Debug)]
pub struct ParamInfo {
    pub name: SymId,
    pub ty: TypeId,
    pub mode: Mode,
    pub span: SpanId,
}
#[derive(Clone, Debug)]
pub struct FnInfo {
    pub name: SymId,
    pub params: Vec<ParamInfo>,
    pub ret: TypeId,
    pub span: SpanId,
    pub ir: Option<IrFn>,
    pub lib: Option<String>,
    pub body: Vec<SexpId>,
}
#[derive(Clone, Debug)]
pub enum ConstVal {
    I(u64),
    F(f64),
    Struct(Vec<ConstVal>),
    Array(Vec<ConstVal>),
    Unit,
}
#[derive(Clone, Debug)]
pub struct ConstInfo {
    pub name: SymId,
    pub ty: TypeId,
    pub section: Option<String>,
    pub val: ConstVal,
    pub span: SpanId,
}
pub struct Module {
    pub entries: Vec<FnInfo>,
    pub consts: Vec<ConstInfo>,
    pub checks: Vec<u32>,
}

fn mask_u(bits: u32) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}
fn lit_range(si: &ScalarInfo, v: i64) -> bool {
    if si.signed {
        if si.bits >= 64 { true } else { v >= -(1i64 << (si.bits - 1)) && v <= (1i64 << (si.bits - 1)) - 1 }
    } else if si.bits >= 64 {
        v >= 0
    } else {
        v >= 0 && (v as u64) <= mask_u(si.bits)
    }
}

fn const_eval(ctx: &mut Ctx, form: SexpId, ty: TypeId, mask_ok: bool) -> LResult<ConstVal> {
    let span = ctx.span(form);
    match ctx.types[ty.0 as usize].clone() {
        TypeInfo::Scalar(si) => {
            match ctx.kind(form).clone() {
                SexpKind::Int(v) => {
                    if si.float {
                        return Ok(ConstVal::F(v as f64));
                    }
                    if mask_ok {
                        return Ok(ConstVal::I((v as u64) & mask_u(si.bits)));
                    }
                    if !lit_range(&si, v) {
                        return Err(err("E016", span, "literal-range", format!("literal {} out of range for {}", v, scalar_name(&si))));
                    }
                    Ok(ConstVal::I(v as u64))
                }
                SexpKind::Float(v) => {
                    if si.float {
                        Ok(ConstVal::F(v))
                    } else {
                        Err(err("E015", span, "type", format!("float literal for {} type", scalar_name(&si))))
                    }
                }
                SexpKind::Sym(s) => {
                    let n = ctx.sym_name(s).to_string();
                    if n == "true" || n == "false" {
                        Ok(ConstVal::I(if n == "true" { 1 } else { 0 }))
                    } else {
                        Err(err("E010", span, "undefined", format!("undefined constant {}", n)))
                    }
                }
                SexpKind::List(es) => {
                    if es.len() == 3 {
                        if let Some(hs) = ctx.sym_of(es[0]) {
                            let hn = ctx.sym_name(hs).to_string();
                            if matches!(hn.as_str(), "+" | "-" | "*" | "/") {
                                let a = const_eval(ctx, es[1], ty, mask_ok)?;
                                let b = const_eval(ctx, es[2], ty, mask_ok)?;
                                return const_binop(&hn, a, b, &si, span);
                            }
                            if hn == "as" {
                                let mut j = 0;
                                let tty = parse_type_at(ctx, &es[2..], &mut j, span, false)?;
                                let inner = const_eval(ctx, es[1], tty, mask_ok)?;
                                return Ok(const_cast(inner, &si));
                            }
                        }
                    }
                    Err(err("E015", span, "type", format!("not a constant {} value", scalar_name(&si))))
                }
                _ => Err(err("E015", span, "type", "not a constant scalar".to_string())),
            }
        }
        TypeInfo::Fixed { len, elem } => {
            let es = ctx.elems(form);
            if es.len() != len as usize {
                return Err(err("E017", span, "shape", format!("array literal has {} elements, expected {}", es.len(), len)));
            }
            let mut out = Vec::new();
            for e in es {
                out.push(const_eval(ctx, e, elem, false)?);
            }
            Ok(ConstVal::Array(out))
        }
        TypeInfo::Struct(st) => {
            let pairs = parse_ctor_fields(ctx, ty, form)?;
            let mut vals: Vec<ConstVal> = Vec::new();
            for f in st.fields.iter().filter(|f| !f.pad) {
                let aform = pairs.iter().find(|(i, _)| *i == f.name).map(|(_, a)| *a).unwrap();
                vals.push(const_eval(ctx, aform, f.ty, true)?);
            }
            Ok(ConstVal::Struct(vals))
        }
        TypeInfo::Unit => Ok(ConstVal::Unit),
        _ => Err(err("E015", span, "type", format!("constant of type {} unsupported", ty_name(ctx, ty)))),
    }
}
fn const_binop(op: &str, a: ConstVal, b: ConstVal, si: &ScalarInfo, span: SpanId) -> LResult<ConstVal> {
    if si.float {
        let (x, y) = match (a, b) {
            (ConstVal::F(x), ConstVal::F(y)) => (x, y),
            (ConstVal::I(x), ConstVal::F(y)) => (x as f64, y),
            (ConstVal::F(x), ConstVal::I(y)) => (x, y as f64),
            (ConstVal::I(x), ConstVal::I(y)) => (x as i64 as f64, y as i64 as f64),
            _ => return Err(err("E015", span, "type", "bad const operands".to_string())),
        };
        return Ok(ConstVal::F(match op { "+" => x + y, "-" => x - y, "*" => x * y, _ => x / y }));
    }
    let (x, y) = match (a, b) {
        (ConstVal::I(x), ConstVal::I(y)) => (x as i64 as i128, y as i64 as i128),
        _ => return Err(err("E015", span, "type", "bad const operands".to_string())),
    };
    let r = match op { "+" => x + y, "-" => x - y, "*" => x * y, _ => {
        if y == 0 { return Err(err("E015", span, "type", "const division by zero".to_string())); }
        x / y
    } };
    Ok(ConstVal::I((r as u64) & mask_u(si.bits)))
}
fn const_cast(v: ConstVal, si: &ScalarInfo) -> ConstVal {
    match v {
        ConstVal::F(f) if si.float => ConstVal::F(f),
        ConstVal::F(f) => ConstVal::I((f.trunc() as i64 as u64) & mask_u(si.bits)),
        ConstVal::I(x) if si.float => ConstVal::F(x as i64 as f64),
        ConstVal::I(x) => ConstVal::I(x & mask_u(si.bits)),
        other => other,
    }
}

/// Constructor argument forms -> (field-name, arg-form) for all non-pad fields.
fn parse_ctor_fields(ctx: &Ctx, sty: TypeId, form: SexpId) -> LResult<Vec<(SymId, SexpId)>> {
    let span = ctx.span(form);
    let es = ctx.elems_ref(form);
    let st = struct_info(ctx, sty).ok_or_else(|| err("E017", span, "shape", "not a struct type".to_string()))?;
    let nonpad: Vec<&FieldInfo> = st.fields.iter().filter(|f| !f.pad).collect();
    let named = es.len() > 1 && matches!(ctx.kind(es[1]), SexpKind::Sym(s) if ctx.sym_name(*s).starts_with(':'));
    if named {
        if (es.len() - 1) % 2 != 0 {
            return Err(err("E012", span, "arity", "named constructor needs :field value pairs".to_string()));
        }
        let mut out: Vec<(SymId, Option<SexpId>)> = nonpad.iter().map(|f| (f.name, None)).collect();
        let mut i = 1;
        while i < es.len() {
            let kname = match ctx.kind(es[i]) {
                SexpKind::Sym(s) => ctx.sym_name(*s).trim_start_matches(':').to_string(),
                _ => return Err(err("E012", span, "arity", "constructor field must be :name".to_string())),
            };
            let slot = out.iter_mut().find(|(n, _)| ctx.sym_name(*n) == kname)
                .ok_or_else(|| err("E010", span, "undefined", format!("no field {}", kname)))?;
            if slot.1.is_some() {
                return Err(err("E011", span, "duplicate", format!("field {} given twice", kname)));
            }
            slot.1 = Some(es[i + 1]);
            i += 2;
        }
        let mut res = Vec::new();
        for (n, v) in out {
            match v {
                Some(f) => res.push((n, f)),
                None => return Err(err("E012", span, "arity", format!("missing field {} in constructor", ctx.sym_name(n)))),
            }
        }
        return Ok(res);
    }
    let args = &es[1..];
    if args.len() != nonpad.len() {
        return Err(err("E012", span, "arity", format!("constructor for {} needs {} field(s), got {}", ctx.sym_name(st.name), nonpad.len(), args.len())));
    }
    Ok(nonpad.iter().zip(args.iter()).map(|(f, a)| (f.name, *a)).collect())
}

fn parse_const(ctx: &mut Ctx, form: SexpId) -> LResult<ConstInfo> {
    let span = ctx.span(form);
    let es = ctx.elems(form);
    if es.len() < 4 {
        return Err(err("E104", span, "bad-form", "const needs name type value".to_string()));
    }
    let name = ctx.sym_of(es[1]).ok_or_else(|| err("E104", span, "bad-form", "const name must be a symbol".to_string()))?;
    let mut i = 2usize;
    let ty = parse_type_at(ctx, &es, &mut i, span, false)?;
    let mut section: Option<String> = None;
    while i + 1 < es.len() {
        let f = es[i];
        if ctx.sym_of(f).map_or(false, |s| ctx.sym_name(s) == ":section") {
            match ctx.kind(es[i + 1]).clone() {
                SexpKind::Str(s) => section = Some(ctx.sym_name(s).to_string()),
                _ => return Err(err("E104", ctx.span(es[i + 1]), "bad-form", ":section needs a string".to_string())),
            }
            i += 2;
        } else if ctx.head_sym(f).map_or(false, |s| ctx.sym_name(s) == ":section") {
            let inner = ctx.elems_ref(f);
            if inner.len() == 2 {
                if let SexpKind::Str(s) = ctx.kind(inner[1]).clone() {
                    section = Some(ctx.sym_name(s).to_string());
                }
            }
            i += 1;
        } else {
            break;
        }
    }
    if i != es.len() - 1 {
        return Err(err("E104", span, "bad-form", "const needs exactly one initializer".to_string()));
    }
    let val = const_eval(ctx, es[i], ty, false)?;
    Ok(ConstInfo { name, ty, section, val, span })
}

fn parse_sig(ctx: &mut Ctx, form: SexpId, is_ext: bool) -> LResult<FnInfo> {
    let span = ctx.span(form);
    let es = ctx.elems(form);
    if es.len() < 4 {
        return Err(err("E104", span, "bad-form", "fn/ext needs name params return".to_string()));
    }
    let name = ctx.sym_of(es[1]).ok_or_else(|| err("E104", span, "bad-form", "fn name must be a symbol".to_string()))?;
    let pforms = ctx.elems(es[2]);
    let has_sys = pforms.iter().any(|p| {
        let pe = ctx.elems(*p);
        !pe.is_empty() && matches!(ctx.kind(pe[0]).clone(), SexpKind::Mut(x) if ctx.sym_of(x).map_or(false, |s| ctx.sym_name(s) == "sys"))
    });
    let mut params: Vec<ParamInfo> = Vec::new();
    for pf in &pforms {
        let pe = ctx.elems(*pf);
        if pe.is_empty() {
            return Err(err("E104", ctx.span(*pf), "bad-form", "empty parameter".to_string()));
        }
        if is_ext && pe.len() == 1 {
            let mut j = 0;
            let ty = parse_type_at(ctx, &pe, &mut j, ctx.span(*pf), has_sys)?;
            let an = ctx.intern(&format!("_a{}", params.len()));
            params.push(ParamInfo { name: an, ty, mode: Mode::Read, span: ctx.span(*pf) });
            continue;
        }
        let (pname, pmode) = match ctx.kind(pe[0]).clone() {
            SexpKind::Sym(s) => (s, Mode::Read),
            SexpKind::Mut(x) => (ctx.sym_of(x).ok_or_else(|| err("E104", ctx.span(*pf), "bad-form", "~param needs a name".to_string()))?, Mode::Mut),
            SexpKind::Move(x) => (ctx.sym_of(x).ok_or_else(|| err("E104", ctx.span(*pf), "bad-form", "^param needs a name".to_string()))?, Mode::Move),
            _ => return Err(err("E104", ctx.span(*pf), "bad-form", "bad parameter".to_string())),
        };
        let mut j = 1usize;
        let ty = parse_type_at(ctx, &pe, &mut j, ctx.span(*pf), has_sys)?;
        params.push(ParamInfo { name: pname, ty, mode: pmode, span: ctx.span(*pf) });
    }
    let mut i = 3usize;
    let ret = parse_type_at(ctx, &es, &mut i, span, has_sys)?;
    if matches!(ctx.types[ret.0 as usize], TypeInfo::Fixed { .. }) {
        return Err(err("E017", span, "shape", "fixed-array return type unsupported in M1".to_string()));
    }
    let (body, lib) = if is_ext {
        let lib = if i < es.len() {
            match ctx.kind(es[i]).clone() {
                SexpKind::Str(s) => Some(ctx.sym_name(s).to_string()),
                _ => None,
            }
        } else {
            None
        };
        (Vec::new(), lib)
    } else {
        (es[i..].to_vec(), None)
    };
    Ok(FnInfo { name, params, ret, span, ir: None, lib, body })
}

/// Full M1 pipeline: register types (enabling `(fields T)` reflection),
/// expand macros + evaluate `#()` splices, then check + lower to IR.
pub fn compile(ctx: &mut Ctx, forms: &[SexpId], fuel: &mut Fuel) -> LResult<Module> {
    // Stage-0 splice evaluation (e.g. building a 256-entry table) recurses
    // deeply; the step/alloc budgets still bound total work.
    if fuel.max_depth < 65536 {
        fuel.max_depth = 65536;
    }
    let t = std::time::Instant::now();
    let rt1 = register_types(ctx, forms, false);
    phase_add(&CHECK_NS, t);
    rt1?;
    let env = crate::eval::std_env(ctx);
    let t = std::time::Instant::now();
    let expanded_r = crate::eval::expand(ctx, forms, env, fuel);
    phase_add(&EXPAND_NS, t);
    let expanded = expanded_r?;
    let t = std::time::Instant::now();
    let rt2 = register_types(ctx, &expanded, true);
    phase_add(&CHECK_NS, t);
    rt2?;
    let mut module = Module { entries: Vec::new(), consts: Vec::new(), checks: Vec::new() };
    let mut seen_names: crate::fxhash::FxHashSet<SymId> = Default::default();
    for f in &expanded {
        if ctx.head_sym(*f).map_or(false, |s| ctx.sym_name(s) == "const") {
            let ci = parse_const(ctx, *f)?;
            if !seen_names.insert(ci.name) {
                return Err(err("E011", ci.span, "duplicate", format!("duplicate const {}", ctx.sym_name(ci.name))));
            }
            module.consts.push(ci);
        }
    }
    for f in &expanded {
        let hs = ctx.head_sym(*f);
        let is_ext = hs.map_or(false, |s| ctx.sym_name(s) == "ext");
        if hs.map_or(false, |s| ctx.sym_name(s) == "fn") || is_ext {
            let fi = parse_sig(ctx, *f, is_ext)?;
            if !seen_names.insert(fi.name) {
                return Err(err("E011", fi.span, "duplicate", format!("duplicate declaration {}", ctx.sym_name(fi.name))));
            }
            module.entries.push(fi);
        }
    }
    // Signature table + name index built ONCE for all fn lowerings
    // (previously rebuilt per function: O(F^2) allocations on big modules).
    let sigs: Vec<Sig> = module.entries.iter().map(|e| Sig { name: e.name, params: e.params.clone(), ret: e.ret }).collect();
    let fn_index: crate::fxhash::FxHashMap<u32, usize> =
        sigs.iter().enumerate().map(|(i, sg)| (sg.name.0, i)).collect();
    phase_add(&CHECK_NS, t);
    for idx in 0..module.entries.len() {
        if !module.entries[idx].body.is_empty() {
            let t = std::time::Instant::now();
            let (ir, lits) = FnCheck::lower(ctx, &module, idx, &sigs, &fn_index)?;
            phase_add(&IR_NS, t);
            module.entries[idx].ir = Some(ir);
            module.consts.extend(lits);
        }
    }
    let mut cn = 0usize;
    for f in &expanded {
        if ctx.head_sym(*f).map_or(false, |s| ctx.sym_name(s) == "check") {
            let es = ctx.elems_ref(*f);
            if es.len() != 2 {
                return Err(err("E012", ctx.span(*f), "arity", "check needs one expression".to_string()));
            }
            let body_form = es[1];
            let nm = ctx.intern(&format!("#check{}", cn));
            cn += 1;
            let bt = bool_ty(ctx);
            module.entries.push(FnInfo {
                name: nm,
                params: Vec::new(),
                ret: bt,
                span: ctx.span(*f),
                ir: None,
                lib: None,
                body: vec![body_form],
            });
            let idx = module.entries.len() - 1;
            let t = std::time::Instant::now();
            let (ir, lits) = FnCheck::lower(ctx, &module, idx, &sigs, &fn_index)?;
            phase_add(&IR_NS, t);
            module.entries[idx].ir = Some(ir);
            module.consts.extend(lits);
            module.checks.push(idx as u32);
        }
    }
    Ok(module)
}

// ---- Checker / lowering -----------------------------------------------------

#[derive(Clone)]
struct Sig {
    name: SymId,
    params: Vec<ParamInfo>,
    ret: TypeId,
}
#[derive(Clone)]
struct Local {
    name: SymId,
    ty: TypeId,
    slot: u32,
    pmode: Option<Mode>,
    linear: bool,
    span: SpanId,
}
#[derive(Clone)]
enum PElem {
    Field { field: u32, sty: TypeId },
    Index { idx: SVal, len: Option<SVal>, elem: TypeId },
}
struct Place {
    slot: u32,
    path: Vec<PElem>,
    ty: TypeId,
    root: SymId,
}
#[derive(Clone, PartialEq)]
enum LenKey {
    Sym(SymId),
    Arr(SymId),
    Const(u64),
}

fn elem_of(ctx: &Ctx, ty: TypeId, span: SpanId) -> LResult<TypeId> {
    match &ctx.types[ty.0 as usize] {
        TypeInfo::Fixed { elem, .. } => Ok(*elem),
        TypeInfo::Slice { elem } => Ok(*elem),
        TypeInfo::Soa { elem, .. } => Ok(*elem),
        TypeInfo::Aos { elem, .. } => Ok(*elem),
        _ => Err(err("E017", span, "shape", format!("{} is not indexable", ty_name(ctx, ty)))),
    }
}
fn slice_ty(ctx: &mut Ctx, elem: TypeId) -> TypeId {
    for (i, t) in ctx.types.iter().enumerate() {
        if let TypeInfo::Slice { elem: e } = t {
            if ty_eq(ctx, *e, elem, 0) {
                return TypeId(i as u32);
            }
        }
    }
    ctx.types.push(TypeInfo::Slice { elem });
    TypeId(ctx.types.len() as u32 - 1)
}

struct FnCheck<'a> {
    ctx: &'a mut Ctx,
    sigs: &'a [Sig],
    fn_index: &'a crate::fxhash::FxHashMap<u32, usize>,
    consts: &'a [ConstInfo],
    ret_ty: TypeId,
    ir: IrFn,
    cur: usize,
    terminated: bool,
    locals: Vec<Local>,
    scopes: Vec<usize>,
    lin: Vec<(u32, bool)>,
    defers: Vec<(usize, SexpId)>,
    narrow: Vec<(SymId, LenKey)>,
    nonzero: Vec<SymId>,
    loops: Vec<SymId>,
    has_sys: bool,
    depth: u32,
    tmpn: u32,
    fn_span: SpanId,
    /// Constant array literals hoisted to `.rodata` during lowering
    /// (synthetic consts appended to the module by `lower`'s caller).
    lit_consts: Vec<ConstInfo>,
    litn: u32,
    /// Slots of named locals/params with a fixed-array type: slices
    /// and refs into these must not escape the frame (E025).
    fixed_local_slots: Vec<u32>,
    /// (result val, span) of every Slice op and Slot-addr emitted,
    /// for E025 escape diagnostics.
    esc_spans: Vec<(SVal, SpanId)>,
    /// Result vals of `.rodata` constant slices emitted in this
    /// fn (for the E025 mutation sink; the slices themselves are
    /// `'static` and may freely escape).
    rodata_vals: Vec<SVal>,
}

impl<'a> FnCheck<'a> {
    /// E025: a slice (or `&ref`) of a named local fixed array points
    /// into this frame, so it is second-class — it may be indexed and
    /// read locally, and stored into frame-local aggregates (the
    /// Writer-over-local-buffer idiom), but it must not be returned
    /// or stored into memory that can outlive the call. Slices of
    /// `.rodata` constant arrays are `'static` (data and header both
    /// have process lifetime) and may escape freely, but are
    /// immutable: storing through one is E025. Taint flows through
    /// copies, slots, selects and aggregate construction; sinks are
    /// `Ret` and the value operand of `IndexSt`/`FieldSt`/`BitSt`/
    /// `Syscall` (local kind), and `IndexSt` bases (rodata kind).
    /// Call arguments are deliberately not sinks: passing a `~mut`
    /// aggregate holding the slice to a helper that only touches it
    /// during the call is the sanctioned pattern.
    fn escape_check(&self) -> LResult<()> {
        use crate::fxhash::{FxHashMap, FxHashSet};
        if self.fixed_local_slots.is_empty() && self.rodata_vals.is_empty() {
            return Ok(());
        }
        let fixed: FxHashSet<u32> = self.fixed_local_slots.iter().copied().collect();
        let mut defs: Vec<Option<&Op>> = vec![None; self.ir.vals.len()];
        for b in &self.ir.blocks {
            for ins in &b.ops {
                if let Some(r) = ins.res {
                    if (r.0 as usize) < defs.len() {
                        defs[r.0 as usize] = Some(&ins.op);
                    }
                }
            }
        }
        let def_of = |v: SVal| defs.get(v.0 as usize).copied().flatten();
        // kind 0 = local-array slice/ref, 1 = rodata constant slice
        let mut taints: [FxHashSet<SVal>; 2] = [Default::default(), Default::default()];
        let mut val_spans: [FxHashMap<SVal, SpanId>; 2] = [Default::default(), Default::default()];
        let mut slot_taints: [FxHashSet<u32>; 2] = [Default::default(), Default::default()];
        let mut slot_spans: [FxHashMap<u32, SpanId>; 2] = [Default::default(), Default::default()];
        let span_lookup: FxHashMap<SVal, SpanId> = self.esc_spans.iter().copied().collect();
        for (v, sp) in &self.esc_spans {
            let origin = match def_of(*v) {
                Some(Op::Slice { base, .. }) => {
                    matches!(def_of(*base), Some(Op::Load(s)) if fixed.contains(s))
                }
                Some(Op::Addr { place: AddrPlace::Slot(s) }) => fixed.contains(s),
                _ => false,
            };
            if origin {
                taints[0].insert(*v);
                val_spans[0].insert(*v, *sp);
            }
        }
        for v in &self.rodata_vals {
            let sp = span_lookup.get(v).copied().unwrap_or(self.fn_span);
            taints[1].insert(*v);
            val_spans[1].insert(*v, sp);
        }
        if taints[0].is_empty() && taints[1].is_empty() {
            return Ok(());
        }
        let buf_ty = |v: SVal| -> bool {
            let ty = self.ir.vals.get(v.0 as usize).copied().unwrap_or(unit_ty());
            matches!(
                self.ctx.types[ty.0 as usize],
                TypeInfo::Slice { .. }
                    | TypeInfo::Fixed { .. }
                    | TypeInfo::Struct(_)
                    | TypeInfo::Sum { .. }
                    | TypeInfo::Soa { .. }
                    | TypeInfo::Aos { .. }
            )
        };
        macro_rules! taint_res {
            ($changed:ident, $taint:ident, $spans:ident, $r:expr, $sp:expr) => {
                if let Some(rv) = $r {
                    if !$taint.contains(&rv) {
                        $taint.insert(rv);
                        $changed = true;
                    }
                    $spans.entry(rv).or_insert_with(|| $sp);
                }
            };
        }
        macro_rules! propagate {
            ($changed:ident, $taint:ident, $slot_taint:ident, $vspan:ident, $sspan:ident) => {
                for b in &self.ir.blocks {
                    for ins in &b.ops {
                        let r = ins.res;
                        match &ins.op {
                            Op::Copy(a) | Op::Cast { a, .. } | Op::Bswap { a, .. } => {
                                if $taint.contains(a) {
                                    let sp = $vspan.get(a).copied().unwrap_or(self.fn_span);
                                    taint_res!($changed, $taint, $vspan, r, sp);
                                }
                            }
                            Op::Load(s) => {
                                if $slot_taint.contains(s) {
                                    let sp = $sspan.get(s).copied().unwrap_or(self.fn_span);
                                    taint_res!($changed, $taint, $vspan, r, sp);
                                }
                            }
                            Op::Store(s, a) => {
                                if $taint.contains(a) && !$slot_taint.contains(s) {
                                    $slot_taint.insert(*s);
                                    let sp = $vspan.get(a).copied().unwrap_or(self.fn_span);
                                    $sspan.entry(*s).or_insert(sp);
                                    $changed = true;
                                }
                            }
                            Op::Sel { a, b, .. } => {
                                for src in [a, b] {
                                    if $taint.contains(src) {
                                        let sp = $vspan.get(src).copied().unwrap_or(self.fn_span);
                                        taint_res!($changed, $taint, $vspan, r, sp);
                                    }
                                }
                            }
                            Op::MakeStruct { vals, .. } => {
                                for src in vals {
                                    if $taint.contains(src) {
                                        let sp = $vspan.get(src).copied().unwrap_or(self.fn_span);
                                        taint_res!($changed, $taint, $vspan, r, sp);
                                    }
                                }
                            }
                            Op::MakeSum { payload: Some(p), .. } => {
                                if $taint.contains(p) {
                                    let sp = $vspan.get(p).copied().unwrap_or(self.fn_span);
                                    taint_res!($changed, $taint, $vspan, r, sp);
                                }
                            }
                            Op::Slice { base, .. } => {
                                if $taint.contains(base) {
                                    let sp = $vspan.get(base).copied().unwrap_or(self.fn_span);
                                    taint_res!($changed, $taint, $vspan, r, sp);
                                }
                            }
                            Op::Payload { sum, .. } => {
                                if $taint.contains(sum) && r.map_or(false, buf_ty) {
                                    let sp = $vspan.get(sum).copied().unwrap_or(self.fn_span);
                                    taint_res!($changed, $taint, $vspan, r, sp);
                                }
                            }
                            Op::FieldLd { obj, .. } => {
                                if $taint.contains(obj) && r.map_or(false, buf_ty) {
                                    let sp = $vspan.get(obj).copied().unwrap_or(self.fn_span);
                                    taint_res!($changed, $taint, $vspan, r, sp);
                                }
                            }
                            Op::IndexLd { base, .. } => {
                                if $taint.contains(base) && r.map_or(false, buf_ty) {
                                    let sp = $vspan.get(base).copied().unwrap_or(self.fn_span);
                                    taint_res!($changed, $taint, $vspan, r, sp);
                                }
                            }
                            Op::Addr { place } => {
                                let src = match place {
                                    AddrPlace::Slot(s) => {
                                        if $slot_taint.contains(s) {
                                            Some($sspan.get(s).copied().unwrap_or(self.fn_span))
                                        } else {
                                            None
                                        }
                                    }
                                    AddrPlace::Index { base, .. } | AddrPlace::Field { base, .. } => {
                                        if $taint.contains(base) {
                                            Some($vspan.get(base).copied().unwrap_or(self.fn_span))
                                        } else {
                                            None
                                        }
                                    }
                                };
                                if let Some(sp) = src {
                                    taint_res!($changed, $taint, $vspan, r, sp);
                                }
                            }
                            _ => {}
                        }
                    }
                }
            };
        }
        let mut changed = true;
        while changed {
            changed = false;
            let (t0, st0, vs0, ss0) = (&mut taints[0], &mut slot_taints[0], &mut val_spans[0], &mut slot_spans[0]);
            propagate!(changed, t0, st0, vs0, ss0);
            let (t1, st1, vs1, ss1) = (&mut taints[1], &mut slot_taints[1], &mut val_spans[1], &mut slot_spans[1]);
            propagate!(changed, t1, st1, vs1, ss1);
        }
        let sink0 = |v: &SVal| -> Option<SpanId> {
            if taints[0].contains(v) {
                Some(val_spans[0].get(v).copied().unwrap_or(self.fn_span))
            } else {
                None
            }
        };
        for b in &self.ir.blocks {
            for ins in &b.ops {
                match &ins.op {
                    Op::IndexSt { base, val, .. } => {
                        if let Some(sp) = sink0(val) {
                            return Err(err("E025", sp, "escaping-ref", "slice or reference of a local fixed array escapes its frame".to_string()));
                        }
                        if taints[1].contains(base) {
                            let sp = val_spans[1].get(base).copied().unwrap_or(self.fn_span);
                            return Err(err("E025", sp, "escaping-ref", "cannot mutate a slice of a constant array".to_string()));
                        }
                    }
                    Op::FieldSt { val, .. } | Op::BitSt { val, .. } => {
                        if let Some(sp) = sink0(val) {
                            return Err(err("E025", sp, "escaping-ref", "slice or reference of a local fixed array escapes its frame".to_string()));
                        }
                    }
                    Op::Syscall { nr, args } => {
                        if let Some(sp) = sink0(nr).or_else(|| args.iter().find_map(|a| sink0(a))) {
                            return Err(err("E025", sp, "escaping-ref", "slice or reference of a local fixed array escapes its frame".to_string()));
                        }
                    }
                    _ => {}
                }
            }
            if let Some(Term::Ret(v)) = &b.term {
                if let Some(sp) = sink0(v) {
                    return Err(err("E025", sp, "escaping-ref", "returning a slice or reference of a local fixed array".to_string()));
                }
            }
        }
        Ok(())
    }

    fn lower(ctx: &'a mut Ctx, module: &Module, idx: usize, sigs: &'a [Sig], fn_index: &'a crate::fxhash::FxHashMap<u32, usize>) -> LResult<(IrFn, Vec<ConstInfo>)> {
        let entry = &module.entries[idx];
        let fname = ctx.sym_name(entry.name).to_string();
        let params = entry.params.clone();
        let body = entry.body.clone();
        let ret = entry.ret;
        let span = entry.span;
        let has_sys = params.iter().any(|p| p.mode == Mode::Mut && ctx.sym_name(p.name) == "sys");
        let consts: &[ConstInfo] = &module.consts;
        let mut ck = FnCheck {
            ctx, sigs, fn_index, consts, ret_ty: ret, ir: IrFn::new(fname), cur: 0, terminated: false,
            locals: Vec::new(), scopes: Vec::new(), lin: Vec::new(), defers: Vec::new(),
            narrow: Vec::new(), nonzero: Vec::new(), loops: Vec::new(), has_sys, depth: 0, tmpn: 0, fn_span: span,
            lit_consts: Vec::new(), litn: 0, fixed_local_slots: Vec::new(), esc_spans: Vec::new(), rodata_vals: Vec::new(),
        };
        ck.cur = ck.ir.new_block();
        for p in &params {
            let slot = ck.add_slot(p.name, p.ty, p.mode);
            ck.new_local(p.name, p.ty, slot, Some(p.mode), p.span);
        }
        ck.push_scope();
        if ret == unit_ty() {
            for f in &body {
                ck.stmt(*f)?;
            }
            let v = ck.zero_val(ret, span)?;
            ck.emit_ret(v, span)?;
        } else {
            if body.is_empty() {
                return Err(err("E104", span, "bad-form", "fn needs a body".to_string()));
            }
            for f in &body[..body.len() - 1] {
                ck.stmt(*f)?;
            }
            let last = body[body.len() - 1];
            if ck.ctx.head_sym(last).map_or(false, |s| ck.ctx.sym_name(s) == "return") {
                ck.expr(last, Some(ret))?;
            } else {
                let (v, t) = ck.expr(last, Some(ret))?;
                let v = ck.unify(ret, v, t, last)?;
                let lspan = ck.ctx.span(last);
                ck.emit_ret(v, lspan)?;
            }
        }
        for b in 0..ck.ir.blocks.len() {
            if ck.ir.blocks[b].term.is_none() {
                ck.cur = b;
                ck.terminated = false;
                let v = ck.zero_val(ret, span)?;
                ck.term(Term::Ret(v));
            }
        }
        ck.escape_check()?;
        let mut ir = std::mem::replace(&mut ck.ir, IrFn::new(String::new()));
        crate::ir::optimize(ck.ctx, &mut ir);
        Ok((ir, std::mem::take(&mut ck.lit_consts)))
    }

    // -- IR builder --
    fn block(&mut self) -> usize {
        self.ir.new_block()
    }
    fn switch(&mut self, b: usize) {
        self.cur = b;
        self.terminated = self.ir.blocks[b].term.is_some();
    }
    fn ensure(&mut self) {
        if self.terminated {
            self.cur = self.block();
            self.terminated = false;
        }
    }
    fn emit(&mut self, op: Op, ty: Option<TypeId>) -> SVal {
        self.ensure();
        let res = ty.map(|t| self.ir.push_val(t));
        self.ir.blocks[self.cur].ops.push(Ins { res, op });
        res.unwrap_or(NO_VAL)
    }
    fn val(&mut self, op: Op, ty: TypeId) -> SVal {
        self.emit(op, Some(ty))
    }
    fn stmt_op(&mut self, op: Op) {
        self.emit(op, None);
    }
    fn term(&mut self, t: Term) {
        self.ir.blocks[self.cur].term = Some(t);
        self.terminated = true;
    }
    fn add_slot(&mut self, name: SymId, ty: TypeId, mode: Mode) -> u32 {
        self.ir.slots.push(SlotInfo { name, ty, mode });
        self.ir.slots.len() as u32 - 1
    }
    fn tmp_slot(&mut self, ty: TypeId) -> u32 {
        let n = self.tmpn;
        self.tmpn += 1;
        let name = self.ctx.intern(&format!("_tmp{}", n));
        self.add_slot(name, ty, Mode::Read)
    }
    fn int_const(&mut self, v: i64, ty: TypeId) -> SVal {
        self.val(Op::ConstI(v), ty)
    }
    fn usize_const(&mut self, v: u64) -> SVal {
        let ty = usize_ty(self.ctx);
        self.int_const(v as i64, ty)
    }
    fn bool_const(&mut self, b: bool) -> SVal {
        let ty = bool_ty(self.ctx);
        self.val(Op::ConstBool(b), ty)
    }
    fn cast(&mut self, v: SVal, to: TypeId) -> SVal {
        if self.ir.vals.get(v.0 as usize).copied() == Some(to) {
            v
        } else {
            self.val(Op::Cast { a: v, to }, to)
        }
    }
    fn zero_val(&mut self, ty: TypeId, span: SpanId) -> LResult<SVal> {
        match self.ctx.types[ty.0 as usize].clone() {
            TypeInfo::Unit | TypeInfo::Scalar(_) => Ok(self.val(Op::ConstI(0), ty)),
            TypeInfo::Struct(st) => {
                let mut vals = Vec::new();
                for f in st.fields.iter().filter(|f| !f.pad) {
                    vals.push(self.zero_val(f.ty, f.span)?);
                }
                Ok(self.val(Op::MakeStruct { ty, vals }, ty))
            }
            TypeInfo::Sum { variants, .. } => {
                let v0 = variants[0];
                if v0 == unit_ty() {
                    Ok(self.val(Op::MakeSum { ty, variant: 0, payload: None }, ty))
                } else {
                    let p = self.zero_val(v0, span)?;
                    Ok(self.val(Op::MakeSum { ty, variant: 0, payload: Some(p) }, ty))
                }
            }
            TypeInfo::Fixed { len, elem } => {
                let mut vals = Vec::new();
                for _ in 0..len {
                    vals.push(self.zero_val(elem, span)?);
                }
                Ok(self.fixed_from_vals(ty, vals))
            }
            TypeInfo::Slice { .. } | TypeInfo::Soa { .. } | TypeInfo::Aos { .. } => {
                let lz = self.usize_const(0);
                Ok(self.val(Op::Alloc { ty, len: lz }, ty))
            }
        }
    }
    fn load_slot(&mut self, slot: u32, ty: TypeId) -> SVal {
        self.val(Op::Load(slot), ty)
    }

    /// Find-or-create the `[len]elem` fixed-array type.
    fn fixed_ty_of(&mut self, len: u64, elem: TypeId) -> TypeId {
        for (i, t) in self.ctx.types.iter().enumerate() {
            if let TypeInfo::Fixed { len: l, elem: e } = t {
                if *l == len && ty_eq(self.ctx, *e, elem, 0) {
                    return TypeId(i as u32);
                }
            }
        }
        self.ctx.types.push(TypeInfo::Fixed { len, elem });
        TypeId(self.ctx.types.len() as u32 - 1)
    }

    /// Element type implied by a constant element form (mirrors the
    /// defaults of literal checking): ints are i64, floats f64,
    /// booleans bool, `(as v T)` is T, binops recurse.
    fn infer_const_elem(&mut self, form: SexpId, span: SpanId) -> Option<TypeId> {
        match self.ctx.kind(form).clone() {
            SexpKind::Int(_) => Some(i64_ty(self.ctx)),
            SexpKind::Float(_) => Some(f64_ty(self.ctx)),
            SexpKind::Sym(s) => {
                let n = self.ctx.sym_name(s).to_string();
                if n == "true" || n == "false" {
                    Some(bool_ty(self.ctx))
                } else {
                    None
                }
            }
            SexpKind::List(es) => {
                if es.len() >= 3 {
                    if let Some(hs) = self.ctx.sym_of(es[0]) {
                        let hn = self.ctx.sym_name(hs).to_string();
                        if hn == "as" {
                            let mut j = 0;
                            return parse_type_at(self.ctx, &es[2..], &mut j, span, false).ok();
                        }
                        if matches!(hn.as_str(), "+" | "-" | "*" | "/") && es.len() == 3 {
                            return self.infer_const_elem(es[1], span);
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// If `form` denotes an immutable constant fixed array — a named
    /// const or an all-constant array literal with scalar elements —
    /// return (rodata blob name, fixed type, elem type). Literals are
    /// registered as synthetic module consts so every backend keeps
    /// their bytes in `.rodata` (zero heap, zero `mmap`).
    fn const_slice_base(&mut self, form: SexpId, span: SpanId) -> Option<(String, TypeId, TypeId)> {
        if let Some(s) = self.ctx.sym_of(form) {
            let found = self.consts.iter().find(|c| c.name == s).map(|c| (c.ty, c.val.clone()));
            if let Some((ty, ConstVal::Array(_))) = found {
                if let TypeInfo::Fixed { elem, .. } = self.ctx.types[ty.0 as usize].clone() {
                    if scalar_of(self.ctx, elem).is_some() {
                        return Some((self.ctx.sym_name(s).to_string(), ty, elem));
                    }
                }
            }
            return None;
        }
        if !matches!(self.ctx.kind(form), SexpKind::Bracket(_)) {
            return None;
        }
        let es = self.ctx.elems(form);
        if es.is_empty() {
            return None;
        }
        let elem = self.infer_const_elem(es[0], span)?;
        if scalar_of(self.ctx, elem).is_none() {
            return None;
        }
        let fty = self.fixed_ty_of(es.len() as u64, elem);
        let ConstVal::Array(vals) = const_eval(self.ctx, form, fty, false).ok()? else {
            return None;
        };
        let name = self.ctx.intern(&format!("__lit_{}_{}", self.ir.name, self.litn));
        self.litn += 1;
        self.lit_consts.push(ConstInfo {
            name,
            ty: fty,
            section: Some(".rodata".to_string()),
            val: ConstVal::Array(vals),
            span,
        });
        Some((self.ctx.sym_name(name).to_string(), fty, elem))
    }

    /// Build a slice over a `.rodata` array. The data has static
    /// lifetime and the backend supplies a static header, so the
    /// resulting slice may be returned/stored freely — zero
    /// allocation on every path. Mutation is rejected (E025).
    fn emit_rodata_slice(&mut self, name: String, elem: TypeId, off_elems: u64, len_elems: u64, span: SpanId) -> (SVal, TypeId) {
        let sty = slice_ty(self.ctx, elem);
        let esize = type_size(self.ctx, elem).max(1);
        let r = self.val(Op::RodataSlice { name, byte_off: off_elems * esize, len_elems }, sty);
        self.esc_spans.push((r, span));
        self.rodata_vals.push(r);
        (r, sty)
    }

    /// Materialise a fixed-array literal into fresh heap storage
    /// (not a stack slot) so slices over it stay valid when the
    /// value escapes the current frame.
    fn fixed_from_vals(&mut self, ty: TypeId, vals: Vec<SVal>) -> SVal {
        let lv = self.usize_const(vals.len() as u64);
        let base = self.val(Op::Alloc { ty, len: lv }, ty);
        for (i, v) in vals.into_iter().enumerate() {
            let idx = self.usize_const(i as u64);
            self.stmt_op(Op::IndexSt { base, idx, len: None, val: v });
        }
        base
    }

    // -- locals / scopes / linear state --
    fn new_local(&mut self, name: SymId, ty: TypeId, slot: u32, pmode: Option<Mode>, span: SpanId) {
        let linear = is_linear_ty(self.ctx, ty);
        if matches!(self.ctx.types[ty.0 as usize], TypeInfo::Fixed { .. }) {
            self.fixed_local_slots.push(slot);
        }
        self.locals.push(Local { name, ty, slot, pmode, linear, span });
        if linear {
            self.lin.push((slot, true));
        }
    }
    fn lookup(&self, name: SymId) -> Option<Local> {
        self.locals.iter().rev().find(|l| l.name == name).cloned()
    }
    fn local_by_slot(&self, slot: u32) -> Option<Local> {
        self.locals.iter().find(|l| l.slot == slot).cloned()
    }
    fn slot_ty(&self, slot: u32) -> TypeId {
        self.ir.slots.get(slot as usize).map(|s| s.ty).unwrap_or(unit_ty())
    }
    fn push_scope(&mut self) {
        self.scopes.push(self.locals.len());
    }
    fn pop_scope(&mut self, _span: SpanId) -> LResult<()> {
        let depth = self.scopes.len();
        let mut mine: Vec<SexpId> = Vec::new();
        let mut keep: Vec<(usize, SexpId)> = Vec::new();
        for (d, f) in self.defers.drain(..) {
            if d == depth {
                mine.push(f);
            } else {
                keep.push((d, f));
            }
        }
        self.defers = keep;
        for f in mine.iter().rev() {
            self.stmt(*f)?;
        }
        let base = self.scopes.pop().unwrap_or(0);
        let removed: Vec<Local> = self.locals.drain(base..).collect();
        for l in &removed {
            if l.linear && self.lin_get(l.slot) {
                return Err(err("E021", l.span, "linear-leak", format!("linear {} leaked at scope exit", self.ctx.sym_name(l.name))));
            }
        }
        let rslots: Vec<u32> = removed.iter().map(|l| l.slot).collect();
        self.lin.retain(|(s, _)| !rslots.contains(s));
        Ok(())
    }
    fn emit_all_defers(&mut self) -> LResult<()> {
        while let Some((_, f)) = self.defers.pop() {
            self.stmt(f)?;
        }
        Ok(())
    }
    fn leak_check(&self, span: SpanId) -> LResult<()> {
        for (slot, alive) in &self.lin {
            if *alive {
                if let Some(l) = self.local_by_slot(*slot) {
                    return Err(err("E021", span, "linear-leak", format!("linear {} leaked: not consumed with ^ or defer", self.ctx.sym_name(l.name))));
                }
            }
        }
        Ok(())
    }
    fn emit_ret(&mut self, v: SVal, span: SpanId) -> LResult<()> {
        // Snapshot pending defers + linear state: this path emits its copies
        // now, but sibling paths (fallthrough) still owe theirs, so restore
        // the registry afterwards. Straight-line returns simply re-emit the
        // defers into an unreachable block at scope pop, which is harmless.
        let saved_defers = self.defers.clone();
        let saved_lin = self.lin.clone();
        self.emit_all_defers()?;
        self.leak_check(span)?;
        self.term(Term::Ret(v));
        self.defers = saved_defers;
        self.lin = saved_lin;
        Ok(())
    }
    fn lin_get(&self, slot: u32) -> bool {
        self.lin.iter().rev().find(|(s, _)| *s == slot).map_or(true, |(_, a)| *a)
    }
    fn lin_set(&mut self, slot: u32, alive: bool) {
        for e in self.lin.iter_mut().rev() {
            if e.0 == slot {
                e.1 = alive;
                return;
            }
        }
    }
    fn mark_move(&mut self, slot: u32, span: SpanId) -> LResult<()> {
        if let Some(l) = self.local_by_slot(slot) {
            if l.linear {
                if !self.lin_get(slot) {
                    return Err(err("E021", span, "linear-move", format!("linear {} moved twice", self.ctx.sym_name(l.name))));
                }
                self.lin_set(slot, false);
            }
        }
        Ok(())
    }
    fn check_use(&self, slot: u32, span: SpanId) -> LResult<()> {
        if let Some(l) = self.local_by_slot(slot) {
            if l.linear && !self.lin_get(slot) {
                return Err(err("E021", span, "linear-move", format!("use of moved linear {}", self.ctx.sym_name(l.name))));
            }
        }
        Ok(())
    }
    fn stmt(&mut self, form: SexpId) -> LResult<()> {
        self.expr(form, None)?;
        Ok(())
    }

    // -- type unification --
    fn unify(&mut self, exp: TypeId, v: SVal, ty: TypeId, form: SexpId) -> LResult<SVal> {
        let span = self.ctx.span(form);
        if ty_eq(self.ctx, exp, ty, 0) {
            return Ok(v);
        }
        let einfo = self.ctx.types[exp.0 as usize].clone();
        let tinfo = self.ctx.types[ty.0 as usize].clone();
        if let TypeInfo::Sum { variants, .. } = &einfo {
            if let Some(idx) = variants.iter().position(|x| ty_eq(self.ctx, *x, ty, 0)) {
                let payload = if variants[idx] == unit_ty() { None } else { Some(v) };
                return Ok(self.val(Op::MakeSum { ty: exp, variant: idx as u32, payload }, exp));
            }
        }
        if let (TypeInfo::Scalar(se), TypeInfo::Scalar(st)) = (&einfo, &tinfo) {
            if se.ptr || st.ptr {
                return Err(err("E015", span, "type", format!("type mismatch: {} vs {}", ty_name(self.ctx, ty), ty_name(self.ctx, exp))));
            }
            if se.float && st.float && se.bits == st.bits {
                return Ok(self.cast(v, exp));
            }
            if !se.float && !st.float && se.bits == st.bits && se.signed == st.signed {
                return Ok(self.cast(v, exp));
            }
            return Err(err("E015", span, "type", format!("type mismatch: {} vs {} (no implicit widening)", ty_name(self.ctx, ty), ty_name(self.ctx, exp))));
        }
        if is_agg(self.ctx, exp) && is_agg(self.ctx, ty) {
            return Err(err("E017", span, "shape", format!("shape mismatch: {} vs {}", ty_name(self.ctx, ty), ty_name(self.ctx, exp))));
        }
        Err(err("E015", span, "type", format!("type mismatch: {} vs {}", ty_name(self.ctx, ty), ty_name(self.ctx, exp))))
    }
    fn unify_store(&mut self, exp: TypeId, v: SVal, ty: TypeId, form: SexpId) -> LResult<SVal> {
        let (se, st) = (scalar_of(self.ctx, exp), scalar_of(self.ctx, ty));
        if let (Some(a), Some(b)) = (se, st) {
            if !a.float && !b.float && !a.ptr && !b.ptr {
                // Mask-on-store for struct fields: any integer width allowed.
                return Ok(self.cast(v, exp));
            }
        }
        self.unify(exp, v, ty, form)
    }
    fn lit_int_ty(&mut self, v: i64, expected: Option<TypeId>, span: SpanId) -> LResult<TypeId> {
        if let Some(exp) = expected {
            if let Some(si) = scalar_of(self.ctx, exp) {
                if si.float || si.ptr {
                    return Ok(exp);
                }
                if lit_range(&si, v) {
                    return Ok(exp);
                }
                return Err(err("E016", span, "literal-range", format!("literal {} out of range for {}", v, scalar_name(&si))));
            }
        }
        Ok(i64_ty(self.ctx))
    }

    // -- fields / places --
    fn field_ld(&mut self, obj: SVal, sty: TypeId, fidx: u32) -> LResult<(SVal, TypeId)> {
        let st = struct_info(self.ctx, sty).cloned().ok_or_else(|| err("E017", self.fn_span, "shape", "field load on non-struct".to_string()))?;
        let f = &st.fields[fidx as usize];
        let (rty, span) = (f.ty, f.span);
        if let Some(si) = scalar_of(self.ctx, rty) {
            if !si.float && !si.ptr && si.wire.is_none() && (f.bits < 8 || st.mode == StructMode::Tight) {
                let v = self.val(Op::BitLd { obj, bit_off: f.bit_off, bits: f.bits, ty: rty }, rty);
                return Ok((v, rty));
            }
        }
        let _ = span;
        Ok((self.val(Op::FieldLd { obj, field: fidx }, rty), rty))
    }
    fn field_st(&mut self, obj: SVal, sty: TypeId, fidx: u32, val: SVal) -> LResult<SVal> {
        let st = struct_info(self.ctx, sty).cloned().ok_or_else(|| err("E017", self.fn_span, "shape", "field store on non-struct".to_string()))?;
        let f = st.fields[fidx as usize].clone();
        if let Some(si) = scalar_of(self.ctx, f.ty) {
            if !si.float && !si.ptr && si.wire.is_none() && (f.bits < 8 || st.mode == StructMode::Tight) {
                return Ok(self.val(Op::BitSt { obj, bit_off: f.bit_off, bits: f.bits, val, ty: sty }, sty));
            }
        }
        Ok(self.val(Op::FieldSt { obj, field: fidx, val }, sty))
    }
    fn path_ty(&self, root_ty: TypeId, path: &[PElem]) -> TypeId {
        let mut t = root_ty;
        for e in path {
            t = match e {
                PElem::Field { field, sty } => struct_info(self.ctx, *sty).map_or(t, |s| s.fields[*field as usize].ty),
                PElem::Index { elem, .. } => *elem,
            };
        }
        t
    }
    /// M8 SoA projection: if `base_ty` is a SoA whose element is
    /// `sty` and field `field` (absolute index, pads included) is a
    /// scalar leaf, returns (column index among non-pad fields,
    /// field type). Such loads/stores touch exactly one column.
    fn soa_proj(&self, base_ty: TypeId, sty: TypeId, field: u32) -> Option<(u32, TypeId)> {
        match &self.ctx.types[base_ty.0 as usize] {
            TypeInfo::Soa { elem, .. } if *elem == sty => {}
            _ => return None,
        }
        let st = struct_info(self.ctx, sty)?;
        let f = st.fields.get(field as usize)?;
        if f.pad || scalar_of(self.ctx, f.ty).is_none() {
            return None;
        }
        let col = st.fields[..field as usize].iter().filter(|x| !x.pad).count() as u32;
        Some((col, f.ty))
    }
    fn load_path(&mut self, slot: u32, path: &[PElem]) -> LResult<SVal> {
        // M8: (get (arr i) f) with scalar f on a SoA-of-structs root
        // loads exactly that column — no element materialisation.
        if path.len() == 2 {
            if let (PElem::Index { idx, len, elem }, PElem::Field { field, sty }) = (&path[0], &path[1]) {
                if elem == sty {
                    let rty = self.local_by_slot(slot).map(|l| l.ty).unwrap_or_else(|| self.slot_ty(slot));
                    if let Some((col, fty)) = self.soa_proj(rty, *sty, *field) {
                        let base = self.load_slot(slot, rty);
                        return Ok(self.val(Op::ColLd { base, idx: *idx, len: *len, col }, fty));
                    }
                }
            }
        }
        let rty = self.local_by_slot(slot).map(|l| l.ty).unwrap_or_else(|| self.slot_ty(slot));
        let mut v = self.load_slot(slot, rty);
        let mut cur = rty;
        for e in path {
            match e {
                PElem::Field { field, sty } => {
                    let (nv, nt) = self.field_ld(v, *sty, *field)?;
                    v = nv;
                    cur = nt;
                }
                PElem::Index { idx, len, elem } => {
                    v = self.val(Op::IndexLd { base: v, idx: *idx, len: *len }, *elem);
                    cur = *elem;
                }
            }
        }
        let _ = cur;
        Ok(v)
    }
    fn store_path(&mut self, slot: u32, path: &[PElem], val: SVal) -> LResult<()> {
        if path.is_empty() {
            self.stmt_op(Op::Store(slot, val));
            return Ok(());
        }
        match &path[0] {
            PElem::Field { field, sty } => {
                if path.len() == 1 {
                    let base = self.load_path(slot, &[])?;
                    let nv = self.field_st(base, *sty, *field, val)?;
                    self.stmt_op(Op::Store(slot, nv));
                } else {
                    let elem_v = self.load_path(slot, &path[..1])?;
                    let ety = self.path_ty(self.local_by_slot(slot).map(|l| l.ty).unwrap_or(unit_ty()), &path[..1]);
                    let ts = self.tmp_slot(ety);
                    self.stmt_op(Op::Store(ts, elem_v));
                    self.store_path(ts, &path[1..], val)?;
                    let base = self.load_path(slot, &[])?;
                    let tv = self.load_slot(ts, ety);
                    let nv = self.field_st(base, *sty, *field, tv)?;
                    self.stmt_op(Op::Store(slot, nv));
                }
                Ok(())
            }
            PElem::Index { idx, len, elem } => {
                if path.len() == 1 {
                    let rty = self.local_by_slot(slot).map(|l| l.ty).unwrap_or_else(|| self.slot_ty(slot));
                    let base = self.load_slot(slot, rty);
                    self.stmt_op(Op::IndexSt { base, idx: *idx, len: *len, val });
                } else {
                    let rty = self.local_by_slot(slot).map(|l| l.ty).unwrap_or_else(|| self.slot_ty(slot));
                    let base = self.load_slot(slot, rty);
                    // M8: storing one scalar field of a SoA element
                    // is a single column store — no elem load/copy-back.
                    if path.len() == 2 {
                        if let PElem::Field { field, sty } = &path[1] {
                            if let Some((col, _)) = self.soa_proj(rty, *sty, *field) {
                                self.stmt_op(Op::ColSt { base, idx: *idx, len: *len, col, val });
                                return Ok(());
                            }
                        }
                    }
                    let elem_v = self.val(Op::IndexLd { base, idx: *idx, len: *len }, *elem);
                    let ts = self.tmp_slot(*elem);
                    self.stmt_op(Op::Store(ts, elem_v));
                    self.store_path(ts, &path[1..], val)?;
                    let base2 = self.load_slot(slot, rty);
                    let tv = self.load_slot(ts, *elem);
                    self.stmt_op(Op::IndexSt { base: base2, idx: *idx, len: *len, val: tv });
                }
                Ok(())
            }
        }
    }
    fn bounds_for(&mut self, base_form: SexpId, base_val: SVal, base_ty: TypeId, idx_form: SexpId) -> LResult<(SVal, Option<SVal>, bool)> {
        let span = self.ctx.span(idx_form);
        let uty = usize_ty(self.ctx);
        let (mut iv, it) = self.expr(idx_form, Some(uty))?;
        if !ty_eq(self.ctx, it, uty, 0) {
            if scalar_of(self.ctx, it).map_or(false, |s| !s.float) {
                iv = self.cast(iv, uty);
            } else {
                return Err(err("E015", span, "type", "index must be an integer".to_string()));
            }
        }
        let idx_sym = self.ctx.sym_of(idx_form);
        let base_sym = self.ctx.sym_of(base_form);
        let narrowed = |key: &LenKey, narrow: &Vec<(SymId, LenKey)>| -> bool {
            idx_sym.map_or(false, |i| narrow.iter().any(|(a, k)| *a == i && k == key))
        };
        match self.ctx.types[base_ty.0 as usize].clone() {
            TypeInfo::Fixed { len, .. } => {
                if let Some(v) = self.ctx.int_of(idx_form) {
                    if v < 0 || v as u64 >= len {
                        return Err(err("E016", span, "literal-range", format!("index {} out of range for length {}", v, len)));
                    }
                    return Ok((iv, None, false));
                }
                if narrowed(&LenKey::Const(len), &self.narrow) {
                    return Ok((iv, None, false));
                }
                let lv = self.usize_const(len);
                Ok((iv, Some(lv), true))
            }
            TypeInfo::Soa { len: lf, .. } | TypeInfo::Aos { len: lf, .. } => {
                match lf {
                    LenForm::Sym(ls) => {
                        if narrowed(&LenKey::Sym(ls), &self.narrow) || base_sym.map_or(false, |b| narrowed(&LenKey::Arr(b), &self.narrow)) {
                            return Ok((iv, None, false));
                        }
                        let lv = self.val(Op::Len { base: base_val }, uty);
                        Ok((iv, Some(lv), true))
                    }
                    LenForm::Lit(n) => {
                        if narrowed(&LenKey::Const(n), &self.narrow) {
                            return Ok((iv, None, false));
                        }
                        if let Some(v) = self.ctx.int_of(idx_form) {
                            if v < 0 || v as u64 >= n {
                                return Err(err("E016", span, "literal-range", format!("index {} out of range for length {}", v, n)));
                            }
                            return Ok((iv, None, false));
                        }
                        let lv = self.usize_const(n);
                        Ok((iv, Some(lv), true))
                    }
                }
            }
            TypeInfo::Slice { .. } => {
                if base_sym.map_or(false, |b| narrowed(&LenKey::Arr(b), &self.narrow)) {
                    return Ok((iv, None, false));
                }
                let lv = self.val(Op::Len { base: base_val }, uty);
                Ok((iv, Some(lv), true))
            }
            _ => Err(err("E017", span, "shape", format!("{} is not indexable", ty_name(self.ctx, base_ty)))),
        }
    }
    fn resolve_place(&mut self, form: SexpId, span: SpanId) -> LResult<Place> {
        // Copy scalar payloads + first three kids out first: arms below
        // recurse with &mut self, so no borrow of the kind may be live.
        enum K { Wrap(SexpId), Sym(SymId), List(Option<SexpId>, Option<SexpId>, Option<SexpId>, usize), Other }
        let k = match self.ctx.kind(form) {
            SexpKind::Mut(x) | SexpKind::Move(x) | SexpKind::Try(x) => K::Wrap(*x),
            SexpKind::Sym(s) => K::Sym(*s),
            SexpKind::List(es) => K::List(es.first().copied(), es.get(1).copied(), es.get(2).copied(), es.len()),
            _ => K::Other,
        };
        match k {
            K::Wrap(x) => self.resolve_place(x, span),
            K::Sym(s) => {
                if let Some(l) = self.lookup(s) {
                    return Ok(Place { slot: l.slot, path: Vec::new(), ty: l.ty, root: s });
                }
                if self.consts.iter().any(|c| c.name == s) {
                    return Err(err("E020", span, "exclusivity", "cannot mutate a constant".to_string()));
                }
                Err(err("E010", span, "undefined", format!("undefined symbol {}", self.ctx.sym_name(s))))
            }
            K::List(e0, e1, e2, n) => {
                if n >= 3 && e0.map_or(false, |h| self.ctx.sym_of(h).map_or(false, |s| self.ctx.sym_name(s) == "get")) {
                    let mut base = self.resolve_place(e1.unwrap(), span)?;
                    let sty = base.ty;
                    let st = struct_info(self.ctx, sty).cloned().ok_or_else(|| err("E017", span, "shape", "field access on non-struct".to_string()))?;
                    let fname = self.ctx.sym_of(e2.unwrap()).ok_or_else(|| err("E104", span, "bad-form", "field name must be a symbol".to_string()))?;
                    let fidx = st.fields.iter().position(|f| !f.pad && f.name == fname)
                        .ok_or_else(|| err("E010", span, "undefined", format!("no field {} on {}", self.ctx.sym_name(fname), ty_name(self.ctx, sty))))?;
                    let fty = st.fields[fidx].ty;
                    base.path.push(PElem::Field { field: fidx as u32, sty });
                    base.ty = fty;
                    return Ok(base);
                }
                if n == 2 {
                    if let Some(hs) = e0.and_then(|h| self.ctx.sym_of(h)) {
                        if let Some(l) = self.lookup(hs) {
                            if matches!(self.ctx.types[l.ty.0 as usize], TypeInfo::Soa { .. } | TypeInfo::Aos { .. } | TypeInfo::Fixed { .. } | TypeInfo::Slice { .. }) {
                                let elem = elem_of(self.ctx, l.ty, span)?;
                                let bv = self.load_slot(l.slot, l.ty);
                                let (idx, len, _) = self.bounds_for(e0.unwrap(), bv, l.ty, e1.unwrap())?;
                                return Ok(Place { slot: l.slot, path: vec![PElem::Index { idx, len, elem }], ty: elem, root: hs });
                            }
                        }
                    }
                }
                Err(err("E015", span, "type", "not a mutable place".to_string()))
            }
            K::Other => Err(err("E015", span, "type", "not a mutable place".to_string())),
        }
    }
    fn place_addr_check(&self, place: &Place, span: SpanId) -> LResult<()> {
        let mut cur = match self.local_by_slot(place.slot) {
            Some(l) => l.ty,
            None => place.ty,
        };
        if place.path.is_empty() {
            if let Some(si) = scalar_of(self.ctx, cur) {
                if si.bits < 8 {
                    return Err(err("E022", span, "subbyte-address", format!("cannot take address of <8-bit slot {}", ty_name(self.ctx, cur))));
                }
            }
            return Ok(());
        }
        for e in &place.path {
            match e {
                PElem::Field { field, sty } => {
                    let st = struct_info(self.ctx, *sty).cloned().unwrap();
                    let f = &st.fields[*field as usize];
                    if st.mode == StructMode::Tight {
                        return Err(err("E022", span, "subbyte-address", "cannot take address of a :tight struct field".to_string()));
                    }
                    if f.bits < 8 {
                        return Err(err("E022", span, "subbyte-address", "cannot take address of a sub-byte field".to_string()));
                    }
                    cur = f.ty;
                }
                PElem::Index { elem, .. } => {
                    if matches!(self.ctx.types[cur.0 as usize], TypeInfo::Soa { .. }) {
                        return Err(err("E022", span, "subbyte-address", "cannot take address of a SoA element (columnar storage)".to_string()));
                    }
                    if let Some(si) = scalar_of(self.ctx, *elem) {
                        if si.bits < 8 {
                            return Err(err("E022", span, "subbyte-address", "cannot take address of a sub-byte element".to_string()));
                        }
                    }
                    cur = *elem;
                }
            }
        }
        Ok(())
    }
    fn addr_of_place(&mut self, place: &Place, span: SpanId) -> LResult<SVal> {
        let pty = scalar_ty(self.ctx, ScalarInfo { bits: 64, signed: false, float: false, wire: None, ptr: true });
        match place.path.as_slice() {
            [] => Ok(self.val(Op::Addr { place: AddrPlace::Slot(place.slot) }, pty)),
            [PElem::Index { idx, .. }] => {
                let rty = self.local_by_slot(place.slot).map(|l| l.ty).unwrap_or(place.ty);
                let base = self.load_slot(place.slot, rty);
                Ok(self.val(Op::Addr { place: AddrPlace::Index { base, idx: *idx } }, pty))
            }
            [PElem::Field { field, sty }] => {
                let base = self.load_slot(place.slot, *sty);
                Ok(self.val(Op::Addr { place: AddrPlace::Field { base, field: *field } }, pty))
            }
            _ => Err(err("E015", span, "type", "address of nested place unsupported in M1".to_string())),
        }
    }
    fn root_sym(&self, form: SexpId) -> Option<SymId> {
        match self.ctx.kind(form) {
            SexpKind::Sym(s) => Some(*s),
            SexpKind::Mut(x) | SexpKind::Move(x) | SexpKind::Try(x) => self.root_sym(*x),
            SexpKind::List(es) => {
                if !es.is_empty() {
                    if let Some(h) = self.ctx.sym_of(es[0]) {
                        if self.ctx.sym_name(h) == "get" && es.len() > 1 {
                            return self.root_sym(es[1]);
                        }
                        return Some(h);
                    }
                    return self.root_sym(es[0]);
                }
                None
            }
            _ => None,
        }
    }

    // -- constants as values --
    fn const_to_val(&mut self, val: &ConstVal, ty: TypeId, span: SpanId) -> LResult<SVal> {
        match val {
            ConstVal::I(x) => Ok(self.val(Op::ConstI(*x as i64), ty)),
            ConstVal::F(x) => Ok(self.val(Op::ConstF(*x), ty)),
            ConstVal::Unit => Ok(self.val(Op::ConstI(0), ty)),
            ConstVal::Struct(vals) => {
                let st = struct_info(self.ctx, ty).cloned().ok_or_else(|| err("E017", span, "shape", "bad struct const".to_string()))?;
                let ftys: Vec<TypeId> = st.fields.iter().filter(|f| !f.pad).map(|f| f.ty).collect();
                let mut vs = Vec::new();
                for (cv, fty) in vals.iter().zip(ftys.iter()) {
                    vs.push(self.const_to_val(cv, *fty, span)?);
                }
                Ok(self.val(Op::MakeStruct { ty, vals: vs }, ty))
            }
            ConstVal::Array(vals) => {
                let (len, elem) = match self.ctx.types[ty.0 as usize].clone() {
                    TypeInfo::Fixed { len, elem } => (len, elem),
                    _ => return Err(err("E017", span, "shape", "array const needs fixed type".to_string())),
                };
                let _ = len;
                let mut vs = Vec::new();
                for cv in vals.iter() {
                    vs.push(self.const_to_val(cv, elem, span)?);
                }
                Ok(self.fixed_from_vals(ty, vs))
            }
        }
    }
    /// Typed hole `_?`: report the goal type, in-scope bindings with
    /// their modes, unconsumed linear obligations, and in-scope fns
    /// whose return type matches the goal.
    fn hole_err(&self, span: SpanId, expected: Option<TypeId>) -> Err {
        let exp_name = expected.map(|e| ty_name(self.ctx, e)).unwrap_or_else(|| "?".to_string());
        let mut seen: Vec<SymId> = Vec::new();
        let mut binds: Vec<String> = Vec::new();
        for l in self.locals.iter().rev() {
            if seen.contains(&l.name) {
                continue;
            }
            seen.push(l.name);
            let mode = match l.pmode {
                Some(Mode::Mut) => "~",
                Some(Mode::Move) => "^",
                _ => "",
            };
            binds.push(format!("{}{}:{}", mode, self.ctx.sym_name(l.name), ty_name(self.ctx, l.ty)));
        }
        let mut lin: Vec<String> = Vec::new();
        for l in &self.locals {
            if l.linear && self.lin_get(l.slot) && !lin.iter().any(|x| x == &format!("{}:{}", self.ctx.sym_name(l.name), ty_name(self.ctx, l.ty))) {
                lin.push(format!("{}:{}", self.ctx.sym_name(l.name), ty_name(self.ctx, l.ty)));
            }
        }
        let mut cands: Vec<String> = Vec::new();
        if let Some(e) = expected {
            for s in self.sigs {
                if ty_eq(self.ctx, s.ret, e, 0) {
                    cands.push(self.ctx.sym_name(s.name).to_string());
                }
            }
        }
        err(
            "E026",
            span,
            "typed-hole",
            format!(
                "typed hole _?: expected {}; scope: [{}]; unconsumed linear: [{}]; fns returning {}: {}",
                exp_name,
                binds.join(", "),
                lin.join(", "),
                exp_name,
                if cands.is_empty() { "none".to_string() } else { cands.join(", ") }
            ),
        )
    }
    fn sym_expr(&mut self, s: SymId, span: SpanId, expected: Option<TypeId>) -> LResult<(SVal, TypeId)> {
        let name = self.ctx.sym_name(s).to_string();
        if name == "_?" {
            return Err(self.hole_err(span, expected));
        }
        if name == "true" || name == "false" {
            let bt = bool_ty(self.ctx);
            let v = self.val(Op::ConstBool(name == "true"), bt);
            return Ok((v, bt));
        }
        if let Some(ci) = self.consts.iter().find(|c| c.name == s).cloned() {
            let v = self.const_to_val(&ci.val, ci.ty, span)?;
            return Ok((v, ci.ty));
        }
        if let Some(l) = self.lookup(s) {
            self.check_use(l.slot, span)?;
            let v = self.load_slot(l.slot, l.ty);
            return Ok((v, l.ty));
        }
        let _ = expected;
        Err(err("E010", span, "undefined", format!("undefined symbol {}", name)))
    }
    fn bind_local(&mut self, name: SymId, eform: SexpId, span: SpanId) -> LResult<(SVal, TypeId)> {
        let (v, t) = self.expr(eform, None)?;
        let slot = self.add_slot(name, t, Mode::Read);
        self.stmt_op(Op::Store(slot, v));
        self.new_local(name, t, slot, None, span);
        Ok((v, t))
    }
    fn let_pairs2(&self, binds: SexpId, span: SpanId) -> LResult<Vec<(SymId, SexpId)>> {
        let es = self.ctx.elems_ref(binds);
        if !matches!(self.ctx.kind(binds), SexpKind::List(_) | SexpKind::Bracket(_)) {
            return Err(err("E104", span, "bad-form", "let bindings must be a list".to_string()));
        }
        if es.first().map_or(false, |e| self.ctx.sym_of(*e).is_some()) {
            if es.len() % 2 != 0 {
                return Err(err("E104", span, "bad-form", "let bindings must pair up".to_string()));
            }
            let mut out = Vec::new();
            let mut i = 0;
            while i < es.len() {
                let s = self.ctx.sym_of(es[i]).ok_or_else(|| err("E104", span, "bad-form", "let name must be a symbol".to_string()))?;
                out.push((s, es[i + 1]));
                i += 2;
            }
            return Ok(out);
        }
        let mut out = Vec::new();
        for b in es {
            let p = self.ctx.elems_ref(*b);
            if p.len() != 2 {
                return Err(err("E104", span, "bad-form", "let binding must be (name expr)".to_string()));
            }
            let s = self.ctx.sym_of(p[0]).ok_or_else(|| err("E104", span, "bad-form", "let name must be a symbol".to_string()))?;
            out.push((s, p[1]));
        }
        Ok(out)
    }
    fn narrow_form(&mut self, cond: SexpId, truth: bool) {
        let es = self.ctx.elems_ref(cond);
        if es.len() == 2 && self.ctx.sym_of(es[0]).map_or(false, |s| self.ctx.sym_name(s) == "not") {
            self.narrow_form(es[1], !truth);
            return;
        }
        if es.len() != 3 {
            return;
        }
        let head = self.ctx.sym_of(es[0]).map(|s| self.ctx.sym_name(s).to_string());
        match head.as_deref() {
            Some("<") => {
                if truth {
                    if let (Some(a), Some(b)) = (self.ctx.sym_of(es[1]), self.ctx.sym_of(es[2])) {
                        self.narrow.push((a, LenKey::Sym(b)));
                    }
                }
            }
            Some("!=") => {
                if truth {
                    if self.ctx.int_of(es[2]) == Some(0) {
                        if let Some(d) = self.ctx.sym_of(es[1]) {
                            self.nonzero.push(d);
                        }
                    }
                }
            }
            Some("=") => {
                if !truth {
                    if self.ctx.int_of(es[2]) == Some(0) {
                        if let Some(d) = self.ctx.sym_of(es[1]) {
                            self.nonzero.push(d);
                        }
                    }
                }
            }
            Some("not") => {
                self.narrow_form(es[1], !truth);
            }
            _ => {}
        }
    }

    // -- expressions --
    fn expr(&mut self, form: SexpId, expected: Option<TypeId>) -> LResult<(SVal, TypeId)> {
        self.depth += 1;
        if self.depth > 256 {
            self.depth -= 1;
            return Err(err("E104", self.ctx.span(form), "bad-form", "expression too deep".to_string()));
        }
        let r = self.expr_inner(form, expected);
        self.depth -= 1;
        r
    }
    fn expr_inner(&mut self, form: SexpId, expected: Option<TypeId>) -> LResult<(SVal, TypeId)> {
        let span = self.ctx.span(form);
        // Copy scalar payloads out of the kind first: List/Bracket arms
        // call &mut self sub-dispatchers, so no borrow of the kind may
        // be live. List/Bracket kids go into a stack buffer (heap only
        // beyond 16) instead of a Vec clone per node.
        enum K { Int(i64), Float(f64), Str, Sym(SymId), Mut(SexpId), Move(SexpId), Try(SexpId), Bracket, List, Other }
        let k = match self.ctx.kind(form) {
            SexpKind::Int(v) => K::Int(*v),
            SexpKind::Float(v) => K::Float(*v),
            SexpKind::Str(_) => K::Str,
            SexpKind::Sym(s) => K::Sym(*s),
            SexpKind::Mut(x) => K::Mut(*x),
            SexpKind::Move(x) => K::Move(*x),
            SexpKind::Try(x) => K::Try(*x),
            SexpKind::Bracket(_) => K::Bracket,
            SexpKind::List(_) => K::List,
            _ => K::Other,
        };
        match k {
            K::Int(v) => {
                let ty = self.lit_int_ty(v, expected, span)?;
                Ok((self.val(Op::ConstI(v), ty), ty))
            }
            K::Float(v) => {
                let ty = match expected {
                    Some(e) if scalar_of(self.ctx, e).map_or(false, |s| s.float) => e,
                    Some(e) if scalar_of(self.ctx, e).is_some() => {
                        return Err(err("E015", span, "type", "float literal for integer type".to_string()));
                    }
                    _ => f64_ty(self.ctx),
                };
                Ok((self.val(Op::ConstF(v), ty), ty))
            }
            K::Str => Err(err("E015", span, "type", "string literal is not a Stage-1 value".to_string())),
            K::Sym(s) => self.sym_expr(s, span, expected),
            K::Mut(x) => self.expr(x, expected),
            K::Move(x) => {
                if let Some(s) = self.ctx.sym_of(x) {
                    if let Some(l) = self.lookup(s) {
                        self.check_use(l.slot, span)?;
                        let v = self.load_slot(l.slot, l.ty);
                        self.mark_move(l.slot, span)?;
                        return Ok((v, l.ty));
                    }
                }
                self.expr(x, expected)
            }
            K::Try(x) => {
                if self.ctx.sym_of(x).map_or(false, |s| self.ctx.sym_name(s) == "_") {
                    return Err(self.hole_err(span, expected));
                }
                self.try_expr(x, span)
            }
            K::Bracket => {
                let n = self.ctx.elems_ref(form).len();
                if n <= 16 {
                    let mut buf = [form; 16];
                    buf[..n].copy_from_slice(self.ctx.elems_ref(form));
                    self.array_literal(&buf[..n], expected, span)
                } else {
                    let v = self.ctx.elems(form);
                    self.array_literal(&v, expected, span)
                }
            }
            K::List => {
                let n = self.ctx.elems_ref(form).len();
                if n <= 16 {
                    let mut buf = [form; 16];
                    buf[..n].copy_from_slice(self.ctx.elems_ref(form));
                    self.list_expr(form, &buf[..n], expected, span)
                } else {
                    let v = self.ctx.elems(form);
                    self.list_expr(form, &v, expected, span)
                }
            }
            K::Other => Err(err("E104", span, "bad-form", "Stage-0 form in Stage-1 code".to_string())),
        }
    }
    fn list_expr(&mut self, form: SexpId, es: &[SexpId], expected: Option<TypeId>, span: SpanId) -> LResult<(SVal, TypeId)> {
        if es.is_empty() {
            let ut = unit_ty();
            return Ok((self.zero_val(ut, span)?, ut));
        }
        if let Some(hs) = self.ctx.sym_of(es[0]) {
            // Two-step dispatch: &str -> Copy tag (borrow ends), then
            // &mut self calls. The name String is materialised only
            // for the sub-dispatchers that take &str.
            enum Head { If, Do, Let, Def, Set, Defer, Fence, Return, For, MatchKw, As, Get, Len, Slice, Subslice, Asm, Syscall, Addr, Comptime, Meta, FnKw, Check, SumCtor, SoaAos, Logic, Not, Binop, Cmp, Other }
            let head = match self.ctx.sym_name(hs) {
                "if" => Head::If,
                "do" => Head::Do,
                "let" => Head::Let,
                "def" => Head::Def,
                "set" => Head::Set,
                "defer" => Head::Defer,
                "fence" => Head::Fence,
                "return" => Head::Return,
                "for" => Head::For,
                "match" => Head::MatchKw,
                "as" => Head::As,
                "get" => Head::Get,
                "len" => Head::Len,
                "slice" => Head::Slice,
                "subslice" => Head::Subslice,
                "asm" => Head::Asm,
                "syscall" => Head::Syscall,
                "&" => Head::Addr,
                "comptime" => Head::Comptime,
                "meta" => Head::Meta,
                "fn" => Head::FnKw,
                "check" => Head::Check,
                "ok" | "err" | "some" | "none" => Head::SumCtor,
                "soa" | "aos" => Head::SoaAos,
                "&&" | "||" => Head::Logic,
                "not" => Head::Not,
                "shl" | "lsr" | "asr" | "and" | "or" | "xor" | "+" | "-" | "*" | "/" | "+%" | "-%" | "*%" | "+|" | "-|" | "*|" => Head::Binop,
                "<" | ">" | "<=" | ">=" | "=" | "!=" => Head::Cmp,
                _ => Head::Other,
            };
            match head {
                Head::If => return self.if_expr(es, expected, form),
                Head::Do => return self.do_expr(es, expected, form),
                Head::Let => return self.let_expr(es, expected, form),
                Head::Def => {
                    if es.len() != 3 {
                        return Err(err("E012", span, "arity", "def needs name expr".to_string()));
                    }
                    let nm = self.ctx.sym_of(es[1]).ok_or_else(|| err("E104", span, "bad-form", "def name must be a symbol".to_string()))?;
                    return self.bind_local(nm, es[2], span);
                }
                Head::Set => return self.set_expr(es, span),
                Head::Defer => {
                    if es.len() != 2 {
                        return Err(err("E012", span, "arity", "defer needs one expression".to_string()));
                    }
                    let d = self.scopes.len();
                    self.defers.push((d, es[1]));
                    let ut = unit_ty();
                    return Ok((self.zero_val(ut, span)?, ut));
                }
                Head::Fence => {
                    if es.len() > 2 {
                        return Err(err("E012", span, "arity", "fence takes at most one mode argument".to_string()));
                    }
                    if es.len() == 2 {
                        let ok = self.ctx.sym_of(es[1]).map_or(false, |s| matches!(self.ctx.sym_name(s), "acq" | "rel" | "seq"));
                        if !ok {
                            return Err(err("E104", span, "bad-form", "fence mode must be acq, rel, or seq".to_string()));
                        }
                    }
                    self.stmt_op(Op::Fence);
                    let ut = unit_ty();
                    return Ok((self.zero_val(ut, span)?, ut));
                }
                Head::Return => {
                    if es.len() != 2 {
                        return Err(err("E012", span, "arity", "return needs one expression".to_string()));
                    }
                    let (v, t) = self.expr(es[1], Some(self.ret_ty))?;
                    let v = self.unify(self.ret_ty, v, t, es[1])?;
                    self.emit_ret(v, span)?;
                    self.ensure();
                    let dv = self.zero_val(self.ret_ty, span)?;
                    return Ok((dv, self.ret_ty));
                }
                Head::For => return self.for_expr(es, span),
                Head::MatchKw => return self.match_expr(es, expected, form),
                Head::As => return self.cast_expr(es, span),
                Head::Get => return self.get_expr(es, span),
                Head::Len => return self.len_expr(es, span),
                Head::Slice => return self.slice_expr(es, span),
                Head::Subslice => return self.subslice_expr(es, span),
                Head::Asm => {
                    if !self.has_sys {
                        return Err(err("E006", span, "raw-without-sys", "asm requires a ~sys parameter in scope".to_string()));
                    }
                    let ut = unit_ty();
                    return Ok((self.zero_val(ut, span)?, ut));
                }
                Head::Syscall => return self.syscall_expr(es, span),
                Head::Addr => {
                    if !self.has_sys {
                        return Err(err("E006", span, "raw-without-sys", "& requires a ~sys parameter in scope".to_string()));
                    }
                    if es.len() != 2 {
                        return Err(err("E012", span, "arity", "& needs one place".to_string()));
                    }
                    let place = self.resolve_place(es[1], span)?;
                    self.place_addr_check(&place, span)?;
                    let pty = scalar_ty(self.ctx, ScalarInfo { bits: 64, signed: false, float: false, wire: None, ptr: true });
                    let v = self.addr_of_place(&place, span)?;
                    return Ok((v, pty));
                }
                Head::Comptime => return Err(err("E104", span, "bad-form", "comptime reflection is a Stage-0 facility".to_string())),
                Head::Meta => return Err(err("E104", span, "bad-form", "meta inside Stage-1 body".to_string())),
                Head::FnKw => return Err(err("E104", span, "bad-form", "Stage-1 closures unsupported in M1".to_string())),
                Head::Check => return Err(err("E104", span, "bad-form", "check is a top-level form".to_string())),
                Head::SumCtor => { let hn = self.ctx.sym_name(hs).to_string(); return self.sum_ctor(es, expected, &hn, span); }
                Head::SoaAos => return self.alloc_expr(form, es, span),
                Head::Logic => { let hn = self.ctx.sym_name(hs).to_string(); return self.logic_expr(es, &hn, span); }
                Head::Not => {
                    if es.len() != 2 {
                        return Err(err("E012", span, "arity", "not needs one operand".to_string()));
                    }
                    let bt = bool_ty(self.ctx);
                    let (v, t) = self.expr(es[1], Some(bt))?;
                    let v = self.unify(bt, v, t, es[1])?;
                    let z = self.int_const(0, bt);
                    let r = self.val(Op::Cmp { op: CmpOp::Eq, a: v, b: z }, bt);
                    return Ok((r, bt));
                }
                Head::Binop => { let hn = self.ctx.sym_name(hs).to_string(); return self.binop_expr(es, &hn, span); }
                Head::Cmp => { let hn = self.ctx.sym_name(hs).to_string(); return self.cmp_expr(es, &hn, span); }
                Head::Other => {}
            }
            if let Some(si) = self.fn_index.get(&hs.0).copied() {
                return self.call_expr(es, si, span);
            }
            if let Some(sty) = find_struct(self.ctx, hs) {
                return self.ctor_expr(form, sty, span);
            }
            if let Some(ci) = self.consts.iter().find(|c| c.name == hs).cloned() {
                if es.len() == 2 {
                    return self.const_index(&ci, es[1], span);
                }
                return Err(err("E015", span, "type", "constant is not callable".to_string()));
            }
            if let Some(l) = self.lookup(hs) {
                if matches!(self.ctx.types[l.ty.0 as usize], TypeInfo::Soa { .. } | TypeInfo::Aos { .. } | TypeInfo::Fixed { .. } | TypeInfo::Slice { .. }) {
                    if es.len() != 2 {
                        return Err(err("E012", span, "arity", "index needs one index".to_string()));
                    }
                    return self.index_expr(es[0], es[1], span);
                }
                return Err(err("E015", span, "type", format!("{} is not callable", self.ctx.sym_name(hs))));
            }
            return Err(err("E010", span, "undefined", format!("undefined function {}", self.ctx.sym_name(hs))));
        }
        let (hv, ht) = self.expr(es[0], None)?;
        if matches!(self.ctx.types[ht.0 as usize], TypeInfo::Soa { .. } | TypeInfo::Aos { .. } | TypeInfo::Fixed { .. } | TypeInfo::Slice { .. }) {
            if es.len() != 2 {
                return Err(err("E012", span, "arity", "index needs one index".to_string()));
            }
            let elem = elem_of(self.ctx, ht, span)?;
            let (idx, len, _) = self.bounds_for(es[0], hv, ht, es[1])?;
            let v = self.val(Op::IndexLd { base: hv, idx, len }, elem);
            return Ok((v, elem));
        }
        Err(err("E015", span, "type", "expression is not callable".to_string()))
    }
    fn array_literal(&mut self, es: &[SexpId], expected: Option<TypeId>, span: SpanId) -> LResult<(SVal, TypeId)> {
        let (len, elem) = match expected {
            Some(e) => match self.ctx.types[e.0 as usize].clone() {
                TypeInfo::Fixed { len, elem } => {
                    if len as usize != es.len() {
                        return Err(err("E017", span, "shape", format!("array literal has {} elements, expected {}", es.len(), len)));
                    }
                    (len, elem)
                }
                _ => return Err(err("E017", span, "shape", "array literal needs a fixed-array type".to_string())),
            },
            None => {
                if es.is_empty() {
                    return Err(err("E017", span, "shape", "empty array literal needs an expected type".to_string()));
                }
                let (_, t) = self.expr(es[0], None)?;
                (es.len() as u64, t)
            }
        };
        let fty = {
            let mut found = NO_TYPE;
            for (i, t) in self.ctx.types.iter().enumerate() {
                if let TypeInfo::Fixed { len: l, elem: e } = t {
                    if *l == len && ty_eq(self.ctx, *e, elem, 0) {
                        found = TypeId(i as u32);
                        break;
                    }
                }
            }
            if found == NO_TYPE {
                self.ctx.types.push(TypeInfo::Fixed { len, elem });
                TypeId(self.ctx.types.len() as u32 - 1)
            } else {
                found
            }
        };
        let mut vals = Vec::new();
        for e in es.iter() {
            let (v, t) = self.expr(*e, Some(elem))?;
            vals.push(self.unify(elem, v, t, *e)?);
        }
        Ok((self.fixed_from_vals(fty, vals), fty))
    }
    fn const_index(&mut self, ci: &ConstInfo, idx_form: SexpId, span: SpanId) -> LResult<(SVal, TypeId)> {
        let (len, elem) = match self.ctx.types[ci.ty.0 as usize].clone() {
            TypeInfo::Fixed { len, elem } => (len, elem),
            _ => return Err(err("E017", span, "shape", "const index on non-array".to_string())),
        };
        let v = match self.ctx.int_of(idx_form) {
            Some(i) => i,
            None => {
                // Variable index: materialise the whole const array, then
                // bounds-checked IndexLd (len is the static array length).
                let uty = usize_ty(self.ctx);
                let (iv0, it) = self.expr(idx_form, Some(uty))?;
                let iv = if ty_eq(self.ctx, it, uty, 0) {
                    iv0
                } else if scalar_of(self.ctx, it).map_or(false, |s| !s.float) {
                    self.cast(iv0, uty)
                } else {
                    return Err(err("E015", span, "type", "const array index must be an integer".to_string()));
                };
                let base = self.const_to_val(&ci.val, ci.ty, span)?;
                let lv = self.usize_const(len);
                let v = self.val(Op::IndexLd { base, idx: iv, len: Some(lv) }, elem);
                return Ok((v, elem));
            }
        };
        if v < 0 || v as u64 >= len {
            return Err(err("E016", span, "literal-range", format!("index {} out of range for length {}", v, len)));
        }
        match &ci.val {
            ConstVal::Array(vals) => {
                let cv = vals[v as usize].clone();
                let r = self.const_to_val(&cv, elem, span)?;
                Ok((r, elem))
            }
            _ => Err(err("E017", span, "shape", "bad array const".to_string())),
        }
    }
    fn index_expr(&mut self, base_form: SexpId, idx_form: SexpId, span: SpanId) -> LResult<(SVal, TypeId)> {
        if let Some(s) = self.ctx.sym_of(base_form) {
            if let Some(ci) = self.consts.iter().find(|c| c.name == s).cloned() {
                return self.const_index(&ci, idx_form, span);
            }
        }
        let (bv, bt) = self.expr(base_form, None)?;
        let elem = elem_of(self.ctx, bt, span)?;
        let (idx, len, _) = self.bounds_for(base_form, bv, bt, idx_form)?;
        let v = self.val(Op::IndexLd { base: bv, idx, len }, elem);
        Ok((v, elem))
    }
    fn get_expr(&mut self, es: &[SexpId], span: SpanId) -> LResult<(SVal, TypeId)> {
        if es.len() != 3 {
            return Err(err("E012", span, "arity", "get needs object and field".to_string()));
        }
        let fname = self.ctx.sym_of(es[2]).ok_or_else(|| err("E104", span, "bad-form", "field name must be a symbol".to_string()))?;
        if let Some(s) = self.ctx.sym_of(es[1]) {
            if let Some(ci) = self.consts.iter().find(|c| c.name == s).cloned() {
                if let ConstVal::Struct(vals) = &ci.val {
                    let st = struct_info(self.ctx, ci.ty).cloned().unwrap();
                    let nonpad: Vec<&FieldInfo> = st.fields.iter().filter(|f| !f.pad).collect();
                    if let Some(pos) = nonpad.iter().position(|f| f.name == fname) {
                        let cv = vals[pos].clone();
                        let r = self.const_to_val(&cv, nonpad[pos].ty, span)?;
                        return Ok((r, nonpad[pos].ty));
                    }
                }
            }
        }
        // M8: (get (arr i) f) over a SoA of structs loads exactly one
        // column. The base form is evaluated once, exactly as
        // index_expr would; a non-projectable index form continues
        // with the same IndexLd + field load index_expr produces.
        let idx_form: Option<(SexpId, SexpId)> = match self.ctx.kind(es[1]) {
            SexpKind::List(es1) if es1.len() == 2 => Some((es1[0], es1[1])),
            _ => None,
        };
        if let Some((bf, idxf)) = idx_form {
            let index_local = self.ctx.sym_of(bf).and_then(|s| self.lookup(s)).map_or(false, |l| {
                matches!(self.ctx.types[l.ty.0 as usize], TypeInfo::Soa { .. } | TypeInfo::Aos { .. } | TypeInfo::Fixed { .. } | TypeInfo::Slice { .. })
            });
            let base_is_list = matches!(self.ctx.kind(bf), SexpKind::List(_));
            if index_local || base_is_list {
                let (bv, bt) = self.expr(bf, None)?;
                if !matches!(self.ctx.types[bt.0 as usize], TypeInfo::Soa { .. } | TypeInfo::Aos { .. } | TypeInfo::Fixed { .. } | TypeInfo::Slice { .. }) {
                    return Err(err("E015", span, "type", "expression is not callable".to_string()));
                }
                if let TypeInfo::Soa { elem, .. } = self.ctx.types[bt.0 as usize].clone() {
                    if let Some(st) = struct_info(self.ctx, elem) {
                        if let Some(fidx) = st.fields.iter().position(|f| !f.pad && f.name == fname) {
                            if let Some((col, fty)) = self.soa_proj(bt, elem, fidx as u32) {
                                let (idx, len, _) = self.bounds_for(bf, bv, bt, idxf)?;
                                return Ok((self.val(Op::ColLd { base: bv, idx, len, col }, fty), fty));
                            }
                        }
                    }
                }
                let elem = elem_of(self.ctx, bt, span)?;
                let (idx, len, _) = self.bounds_for(bf, bv, bt, idxf)?;
                let v = self.val(Op::IndexLd { base: bv, idx, len }, elem);
                let st = struct_info(self.ctx, elem).cloned().ok_or_else(|| err("E017", span, "shape", format!("field access on {}", ty_name(self.ctx, elem))))?;
                let fidx = st.fields.iter().position(|f| !f.pad && f.name == fname)
                    .ok_or_else(|| err("E010", span, "undefined", format!("no field {} on {}", self.ctx.sym_name(fname), ty_name(self.ctx, elem))))?;
                return self.field_ld(v, elem, fidx as u32);
            }
        }
        let (v, ty) = self.expr(es[1], None)?;
        let st = struct_info(self.ctx, ty).cloned().ok_or_else(|| err("E017", span, "shape", format!("field access on {}", ty_name(self.ctx, ty))))?;
        let fidx = st.fields.iter().position(|f| !f.pad && f.name == fname)
            .ok_or_else(|| err("E010", span, "undefined", format!("no field {} on {}", self.ctx.sym_name(fname), ty_name(self.ctx, ty))))?;
        self.field_ld(v, ty, fidx as u32)
    }
    fn len_expr(&mut self, es: &[SexpId], span: SpanId) -> LResult<(SVal, TypeId)> {
        if es.len() != 2 {
            return Err(err("E012", span, "arity", "len needs one argument".to_string()));
        }
        let uty = usize_ty(self.ctx);
        let (v, t) = self.expr(es[1], None)?;
        match self.ctx.types[t.0 as usize].clone() {
            TypeInfo::Fixed { len, .. } => Ok((self.usize_const(len), uty)),
            TypeInfo::Soa { .. } | TypeInfo::Aos { .. } | TypeInfo::Slice { .. } => Ok((self.val(Op::Len { base: v }, uty), uty)),
            _ => Err(err("E017", span, "shape", format!("len of {}", ty_name(self.ctx, t)))),
        }
    }
    fn fixed_len_of(&self, ty: TypeId) -> u64 {
        match self.ctx.types[ty.0 as usize] {
            TypeInfo::Fixed { len, .. } => len,
            _ => 0,
        }
    }

    fn slice_expr(&mut self, es: &[SexpId], span: SpanId) -> LResult<(SVal, TypeId)> {
        if es.len() < 2 || es.len() > 3 {
            return Err(err("E012", span, "arity", "slice needs array and optional length".to_string()));
        }
        // Immutable constant bases are served from .rodata (no heap):
        // `(slice [(as 7 i32) (as 8 i32)])`, `(slice some-const)`.
        if let Some((name, fty, elem)) = self.const_slice_base(es[1], span) {
            let flen = self.fixed_len_of(fty);
            let slen = if es.len() == 3 {
                match self.ctx.int_of(es[2]) {
                    Some(k) if (0..=(flen as i64)).contains(&k) => Some(k as u64),
                    Some(k) => {
                        return Err(err("E016", span, "literal-range", format!("slice length {} out of range for length {}", k, flen)));
                    }
                    None => None,
                }
            } else {
                Some(flen)
            };
            if let Some(slen) = slen {
                return Ok(self.emit_rodata_slice(name, elem, 0, slen, span));
            }
        }
        let (bv, bt) = self.expr(es[1], None)?;
        if !matches!(self.ctx.types[bt.0 as usize], TypeInfo::Fixed { .. } | TypeInfo::Slice { .. }) {
            return Err(err("E017", span, "shape", "slice source must be a fixed array or slice".to_string()));
        }
        let elem = elem_of(self.ctx, bt, span)?;
        let sty = slice_ty(self.ctx, elem);
        let lv = if es.len() == 3 {
            let uty = usize_ty(self.ctx);
            let (x, xt) = self.expr(es[2], Some(uty))?;
            if scalar_of(self.ctx, xt).map_or(false, |s| !s.float) {
                self.cast(x, uty)
            } else {
                return Err(err("E015", span, "type", "slice length must be an integer".to_string()));
            }
        } else {
            match self.ctx.types[bt.0 as usize].clone() {
                TypeInfo::Fixed { len, .. } => self.usize_const(len),
                _ => {
                    let uty = usize_ty(self.ctx);
                    self.val(Op::Len { base: bv }, uty)
                }
            }
        };
        let r = self.val(Op::Slice { base: bv, off: None, len: lv }, sty);
        self.esc_spans.push((r, span));
        Ok((r, sty))
    }
    fn subslice_expr(&mut self, es: &[SexpId], span: SpanId) -> LResult<(SVal, TypeId)> {
        if es.len() != 4 {
            return Err(err("E012", span, "arity", "subslice needs array, start, length".to_string()));
        }
        // Constant bases with constant bounds: straight from .rodata.
        if let (Some(off), Some(ln)) = (self.ctx.int_of(es[2]), self.ctx.int_of(es[3])) {
            if let Some((name, fty, elem)) = self.const_slice_base(es[1], span) {
                let flen = self.fixed_len_of(fty);
                if off < 0 || ln < 0 || (off as u64) + (ln as u64) > flen {
                    return Err(err("E016", span, "literal-range", format!("subslice {}..{} out of range for length {}", off, off + ln, flen)));
                }
                return Ok(self.emit_rodata_slice(name, elem, off as u64, ln as u64, span));
            }
        }
        let (bv, bt) = self.expr(es[1], None)?;
        if !matches!(self.ctx.types[bt.0 as usize], TypeInfo::Fixed { .. } | TypeInfo::Slice { .. }) {
            return Err(err("E017", span, "shape", "subslice source must be a fixed array or slice".to_string()));
        }
        let elem = elem_of(self.ctx, bt, span)?;
        let sty = slice_ty(self.ctx, elem);
        let uty = usize_ty(self.ctx);
        let (sv0, st) = self.expr(es[2], Some(uty))?;
        if !scalar_of(self.ctx, st).map_or(false, |s| !s.float) {
            return Err(err("E015", span, "type", "subslice start must be an integer".to_string()));
        }
        let sv = self.cast(sv0, uty);
        let (lv0, lt) = self.expr(es[3], Some(uty))?;
        if !scalar_of(self.ctx, lt).map_or(false, |s| !s.float) {
            return Err(err("E015", span, "type", "subslice length must be an integer".to_string()));
        }
        let lv = self.cast(lv0, uty);
        let r = self.val(Op::Slice { base: bv, off: Some(sv), len: lv }, sty);
        self.esc_spans.push((r, span));
        Ok((r, sty))
    }
    fn syscall_expr(&mut self, es: &[SexpId], span: SpanId) -> LResult<(SVal, TypeId)> {
        if !self.has_sys {
            return Err(err("E006", span, "raw-without-sys", "syscall requires a ~sys parameter in scope".to_string()));
        }
        if es.len() != 8 {
            return Err(err("E012", span, "arity", "syscall needs number and six arguments".to_string()));
        }
        let uty = u64_ty(self.ctx);
        let mut vals: Vec<SVal> = Vec::with_capacity(7);
        for &a in &es[1..] {
            let (v, t) = self.expr(a, Some(uty))?;
            if !scalar_of(self.ctx, t).map_or(false, |s| !s.float) {
                return Err(err("E015", span, "type", "syscall arguments must be integers".to_string()));
            }
            vals.push(self.cast(v, uty));
        }
        let op = Op::Syscall { nr: vals[0], args: [vals[1], vals[2], vals[3], vals[4], vals[5], vals[6]] };
        let rty = i64_ty(self.ctx);
        Ok((self.val(op, rty), rty))
    }
    fn alloc_expr(&mut self, form: SexpId, es: &[SexpId], span: SpanId) -> LResult<(SVal, TypeId)> {
        if es.len() < 3 {
            return Err(err("E012", span, "arity", "soa/aos needs length and element".to_string()));
        }
        let mut j = 0;
        let ty = parse_type_at(self.ctx, &[form], &mut j, span, self.has_sys)?;
        let uty = usize_ty(self.ctx);
        let (lv, lt) = self.expr(es[1], Some(uty))?;
        let lv = if ty_eq(self.ctx, lt, uty, 0) {
            lv
        } else if scalar_of(self.ctx, lt).map_or(false, |s| !s.float) {
            self.cast(lv, uty)
        } else {
            return Err(err("E015", span, "type", "collection length must be an integer".to_string()));
        };
        Ok((self.val(Op::Alloc { ty, len: lv }, ty), ty))
    }
    fn cast_expr(&mut self, es: &[SexpId], span: SpanId) -> LResult<(SVal, TypeId)> {
        if es.len() != 3 {
            return Err(err("E012", span, "arity", "as needs expr and type".to_string()));
        }
        let mut j = 0;
        let to = parse_type_at(self.ctx, &es[2..], &mut j, span, self.has_sys)?;
        let (v, ty) = self.expr(es[1], None)?;
        if ty_eq(self.ctx, ty, to, 0) {
            return Ok((v, ty));
        }
        let ok = match (scalar_of(self.ctx, ty), scalar_of(self.ctx, to)) {
            (Some(_), Some(_)) => true,
            _ => ty == unit_ty() && to == unit_ty(),
        };
        if !ok {
            return Err(err("E024", span, "bad-cast", format!("cannot cast {} to {}", ty_name(self.ctx, ty), ty_name(self.ctx, to))));
        }
        Ok((self.cast(v, to), to))
    }
    fn sum_ctor(&mut self, es: &[SexpId], expected: Option<TypeId>, name: &str, span: SpanId) -> LResult<(SVal, TypeId)> {
        let exp = expected.ok_or_else(|| err("E015", span, "type", format!("{} needs an expected sum type", name)))?;
        let variants = match self.ctx.types[exp.0 as usize].clone() {
            TypeInfo::Sum { variants, .. } => variants,
            _ => return Err(err("E015", span, "type", format!("{} needs an expected sum type", name))),
        };
        let unit_idx = variants.iter().position(|v| *v == unit_ty());
        let idx = match name {
            "some" | "ok" => variants.iter().position(|v| *v != unit_ty()),
            "none" => unit_idx,
            "err" => Some(unit_idx.unwrap_or(variants.len() - 1)),
            _ => None,
        }.ok_or_else(|| err("E015", span, "type", format!("variant {} not in sum type", name)))?;
        if variants[idx] == unit_ty() {
            if es.len() != 1 {
                return Err(err("E012", span, "arity", format!("{} takes no payload", name)));
            }
            let v = self.val(Op::MakeSum { ty: exp, variant: idx as u32, payload: None }, exp);
            return Ok((v, exp));
        }
        if es.len() != 2 {
            return Err(err("E012", span, "arity", format!("{} needs one payload", name)));
        }
        let vty = variants[idx];
        let (pv, pt) = self.expr(es[1], Some(vty))?;
        let pv = self.unify(vty, pv, pt, es[1])?;
        Ok((self.val(Op::MakeSum { ty: exp, variant: idx as u32, payload: Some(pv) }, exp), exp))
    }
    fn try_expr(&mut self, x: SexpId, span: SpanId) -> LResult<(SVal, TypeId)> {
        let (v, ty) = self.expr(x, None)?;
        let variants = match self.ctx.types[ty.0 as usize].clone() {
            TypeInfo::Sum { variants, .. } if variants.len() == 2 => variants,
            _ => return Err(err("E015", span, "type", "? needs a two-variant sum".to_string())),
        };
        let unit_idx = variants.iter().position(|x| *x == unit_ty());
        let (pi, ei) = match unit_idx {
            Some(u) => (1 - u, u),
            None => (0, 1),
        };
        let uty = usize_ty(self.ctx);
        let tag = self.val(Op::Untag { sum: v }, uty);
        let pty = variants[pi];
        let pv = self.val(Op::Payload { sum: v, variant: pi as u32 }, pty);
        let err_b = self.block();
        let ok_b = self.block();
        let cidx = self.int_const(pi as i64, uty);
        let bty = bool_ty(self.ctx);
        let cond = self.val(Op::Cmp { op: CmpOp::Ne, a: tag, b: cidx }, bty);
        self.term(Term::Br { cond, t: err_b, f: ok_b });
        self.switch(err_b);
        let rv = if variants[ei] == unit_ty() {
            if self.ret_ty == unit_ty() {
                self.zero_val(unit_ty(), span)?
            } else if let TypeInfo::Sum { variants: rv2, .. } = self.ctx.types[self.ret_ty.0 as usize].clone() {
                match rv2.iter().position(|x| *x == unit_ty()) {
                    Some(u) => self.val(Op::MakeSum { ty: self.ret_ty, variant: u as u32, payload: None }, self.ret_ty),
                    None => return Err(err("E015", span, "type", "? propagates () but fn does not return an optional".to_string())),
                }
            } else {
                return Err(err("E015", span, "type", "? propagates () but fn does not return an optional".to_string()));
            }
        } else {
            let ev = self.val(Op::Payload { sum: v, variant: ei as u32 }, variants[ei]);
            if ty_eq(self.ctx, self.ret_ty, variants[ei], 0) {
                ev
            } else if let TypeInfo::Sum { variants: rv2, .. } = self.ctx.types[self.ret_ty.0 as usize].clone() {
                match rv2.iter().position(|x| ty_eq(self.ctx, *x, variants[ei], 0)) {
                    Some(u) => self.val(Op::MakeSum { ty: self.ret_ty, variant: u as u32, payload: Some(ev) }, self.ret_ty),
                    None => return Err(err("E015", span, "type", "? error type does not match fn return".to_string())),
                }
            } else {
                return Err(err("E015", span, "type", "? error type does not match fn return".to_string()));
            }
        };
        self.emit_ret(rv, span)?;
        self.switch(ok_b);
        Ok((pv, pty))
    }
    fn if_expr(&mut self, es: &[SexpId], expected: Option<TypeId>, _form: SexpId) -> LResult<(SVal, TypeId)> {
        let span = self.ctx.span(es[0]);
        if es.len() < 3 || es.len() > 4 {
            return Err(err("E012", span, "arity", "if needs cond then else?".to_string()));
        }
        let bt = bool_ty(self.ctx);
        let (cv, ct) = self.expr(es[1], Some(bt))?;
        let cv = self.unify(bt, cv, ct, es[1])?;
        let then_b = self.block();
        let else_b = self.block();
        let merge = self.block();
        self.term(Term::Br { cond: cv, t: then_b, f: else_b });
        let entry_lin = self.lin.clone();
        // then
        self.switch(then_b);
        let (nl, zl) = (self.narrow.len(), self.nonzero.len());
        self.push_scope();
        self.narrow_form(es[1], true);
        let (tv0, tty) = self.expr(es[2], expected)?;
        let tv = match expected {
            Some(e) => self.unify(e, tv0, tty, es[2])?,
            None => tv0,
        };
        self.pop_scope(span)?;
        self.narrow.truncate(nl);
        self.nonzero.truncate(zl);
        let then_fell = !self.terminated;
        let then_lin = self.lin.clone();
        self.lin = entry_lin.clone();
        if then_fell {
            self.term(Term::Jmp(merge));
        }
        // else
        self.switch(else_b);
        self.push_scope();
        self.narrow_form(es[1], false);
        let (ev0, ety) = if es.len() == 4 {
            self.expr(es[3], expected)?
        } else {
            (self.zero_val(unit_ty(), span)?, unit_ty())
        };
        let ev = match expected {
            Some(e) => self.unify(e, ev0, ety, es[3.min(es.len() - 1)])?,
            None => ev0,
        };
        self.pop_scope(span)?;
        self.narrow.truncate(nl);
        self.nonzero.truncate(zl);
        let else_fell = !self.terminated;
        let else_lin = self.lin.clone();
        // linear join
        for (slot, a1) in &then_lin {
            if let Some((_, a2)) = else_lin.iter().find(|(s, _)| s == slot) {
                if a1 != a2 {
                    return Err(err("E021", span, "linear-leak", "linear value consumed on only one branch".to_string()));
                }
            }
        }
        self.lin = then_lin;
        if else_fell {
            self.term(Term::Jmp(merge));
        }
        self.switch(merge);
        if !then_fell && !else_fell {
            let rty = expected.unwrap_or(tty);
            let dv = self.zero_val(rty, span)?;
            return Ok((dv, rty));
        }
        let (rty, tv2, ev2) = match expected {
            Some(e) => (e, tv, ev),
            None => {
                let rty = if ty_eq(self.ctx, tty, ety, 0) {
                    tty
                } else if matches!(&self.ctx.types[tty.0 as usize], TypeInfo::Sum { variants, .. } if variants.iter().any(|v| ty_eq(self.ctx, *v, ety, 0))) {
                    tty
                } else if matches!(&self.ctx.types[ety.0 as usize], TypeInfo::Sum { variants, .. } if variants.iter().any(|v| ty_eq(self.ctx, *v, tty, 0))) {
                    ety
                } else {
                    self.unify(tty, ev, ety, es[0])?;
                    tty
                };
                let tv2 = self.unify(rty, tv, tty, es[2])?;
                let ev2 = self.unify(rty, ev, ety, es[0])?;
                (rty, tv2, ev2)
            }
        };
        if rty == unit_ty() {
            let dv = self.zero_val(unit_ty(), span)?;
            return Ok((dv, unit_ty()));
        }
        let v = self.val(Op::Sel { c: cv, a: tv2, b: ev2 }, rty);
        Ok((v, rty))
    }
    fn do_expr(&mut self, es: &[SexpId], expected: Option<TypeId>, _form: SexpId) -> LResult<(SVal, TypeId)> {
        let span = self.ctx.span(es[0]);
        self.push_scope();
        if es.len() < 2 {
            let ut = unit_ty();
            let v = self.zero_val(ut, span)?;
            self.pop_scope(span)?;
            return Ok((v, ut));
        }
        for f in &es[1..es.len() - 1] {
            self.stmt(*f)?;
        }
        let last = es[es.len() - 1];
        let (v, t) = self.expr(last, expected)?;
        self.pop_scope(span)?;
        Ok((v, t))
    }
    fn let_expr(&mut self, es: &[SexpId], expected: Option<TypeId>, _form: SexpId) -> LResult<(SVal, TypeId)> {
        let span = self.ctx.span(es[0]);
        if es.len() < 3 {
            return Err(err("E012", span, "arity", "let needs bindings body".to_string()));
        }
        let pairs = self.let_pairs2(es[1], span)?;
        self.push_scope();
        for (n, e) in pairs {
            self.bind_local(n, e, span)?;
        }
        let body = &es[2..];
        for f in &body[..body.len() - 1] {
            self.stmt(*f)?;
        }
        let last = body[body.len() - 1];
        let (v, t) = self.expr(last, expected)?;
        self.pop_scope(span)?;
        Ok((v, t))
    }
    fn set_expr(&mut self, es: &[SexpId], span: SpanId) -> LResult<(SVal, TypeId)> {
        if es.len() != 3 {
            return Err(err("E012", span, "arity", "set needs place and value".to_string()));
        }
        if matches!(self.ctx.kind(es[2]), SexpKind::Mut(_)) {
            return Err(err("E025", span, "escaping-ref", "cannot store a ~ reference".to_string()));
        }
        let place = self.resolve_place(es[1], span)?;
        if let Some(l) = self.local_by_slot(place.slot) {
            if l.pmode == Some(Mode::Read) {
                return Err(err("E020", span, "exclusivity", format!("cannot mutate immutable parameter {}", self.ctx.sym_name(l.name))));
            }
        }
        let elem_write = place.path.iter().any(|e| matches!(e, PElem::Index { .. }));
        if self.loops.contains(&place.root) && !elem_write {
            return Err(err("E020", span, "exclusivity", "cannot mutate container while iterating it".to_string()));
        }
        // Integer literals store by masking (u9 given 600 stores 88), so they
        // are evaluated without an expected width and masked by unify_store.
        let expected = if matches!(self.ctx.kind(es[2]), SexpKind::Int(_)) { None } else { Some(place.ty) };
        let (v, t) = self.expr(es[2], expected)?;
        let v = self.unify_store(place.ty, v, t, es[2])?;
        self.store_path(place.slot, &place.path, v)?;
        let ut = unit_ty();
        Ok((self.zero_val(ut, span)?, ut))
    }
    fn for_expr(&mut self, es: &[SexpId], span: SpanId) -> LResult<(SVal, TypeId)> {
        if es.len() < 3 {
            return Err(err("E012", span, "arity", "for needs variable, bound, body".to_string()));
        }
        let ivar = self.ctx.sym_of(es[1]).ok_or_else(|| err("E104", span, "bad-form", "for variable must be a symbol".to_string()))?;
        let uty = usize_ty(self.ctx);
        let (bv0, bt) = self.expr(es[2], Some(uty))?;
        let bv = if ty_eq(self.ctx, bt, uty, 0) {
            bv0
        } else if scalar_of(self.ctx, bt).map_or(false, |s| !s.float) {
            self.cast(bv0, uty)
        } else {
            return Err(err("E015", span, "type", "for bound must be an integer".to_string()));
        };
        let (nl, zl, ll) = (self.narrow.len(), self.nonzero.len(), self.loops.len());
        self.push_scope();
        let islot = self.add_slot(ivar, uty, Mode::Read);
        self.new_local(ivar, uty, islot, None, span);
        // narrowing facts + iterated-container tracking
        if let Some(bs) = self.ctx.sym_of(es[2]) {
            self.narrow.push((ivar, LenKey::Sym(bs)));
            let arrs: Vec<SymId> = self.locals.iter().filter(|l| {
                matches!(&self.ctx.types[l.ty.0 as usize],
                    TypeInfo::Soa { len: LenForm::Sym(s), .. } | TypeInfo::Aos { len: LenForm::Sym(s), .. } if *s == bs)
            }).map(|l| l.name).collect();
            for a in arrs {
                self.loops.push(a);
            }
        }
        if self.ctx.head_sym(es[2]).map_or(false, |s| self.ctx.sym_name(s) == "len") {
            let le = self.ctx.elems_ref(es[2]);
            if le.len() == 2 {
                if let Some(arr) = self.ctx.sym_of(le[1]) {
                    self.narrow.push((ivar, LenKey::Arr(arr)));
                    self.loops.push(arr);
                }
            }
        }
        let zero = self.int_const(0, uty);
        self.stmt_op(Op::Store(islot, zero));
        let header = self.block();
        let body_b = self.block();
        let end_b = self.block();
        self.term(Term::Jmp(header));
        self.switch(header);
        let iv = self.load_slot(islot, uty);
        let bty = bool_ty(self.ctx);
        let cond = self.val(Op::Cmp { op: CmpOp::Lt, a: iv, b: bv }, bty);
        self.term(Term::Br { cond, t: body_b, f: end_b });
        self.switch(body_b);
        let entry_lin = self.lin.clone();
        for f in &es[3..] {
            self.stmt(*f)?;
        }
        for (slot, alive) in &entry_lin {
            if self.lin_get(*slot) != *alive {
                return Err(err("E021", span, "linear-leak", "linear value moved inside loop body".to_string()));
            }
        }
        self.pop_scope(span)?;
        self.narrow.truncate(nl);
        self.nonzero.truncate(zl);
        self.loops.truncate(ll);
        if !self.terminated {
            let iv = self.load_slot(islot, uty);
            let one = self.int_const(1, uty);
            let nv = self.val(Op::Alu { op: AluOp::AddW, a: iv, b: one }, uty);
            self.stmt_op(Op::Store(islot, nv));
            self.term(Term::Jmp(header));
        }
        self.switch(end_b);
        let ut = unit_ty();
        Ok((self.zero_val(ut, span)?, ut))
    }
    fn match_expr(&mut self, es: &[SexpId], expected: Option<TypeId>, _form: SexpId) -> LResult<(SVal, TypeId)> {
        let span = self.ctx.span(es[0]);
        if es.len() < 2 {
            return Err(err("E012", span, "arity", "match needs a scrutinee".to_string()));
        }
        let (sv, sty) = self.expr(es[1], None)?;
        let variants = match self.ctx.types[sty.0 as usize].clone() {
            TypeInfo::Sum { variants, .. } => variants,
            _ => return Err(err("E015", span, "type", "match on non-sum type".to_string())),
        };
        if let Some(s) = self.ctx.sym_of(es[1]) {
            if let Some(l) = self.lookup(s) {
                self.mark_move(l.slot, span)?;
            }
        }
        let entry_lin = self.lin.clone();
        let uty = usize_ty(self.ctx);
        let tagv = self.val(Op::Untag { sum: sv }, uty);
        let merge = self.block();
        let n = variants.len();
        let mut covered = vec![false; n];
        let mut vals_by: Vec<Option<SVal>> = vec![None; n];
        let mut tys_by: Vec<Option<TypeId>> = vec![None; n];
        let mut arm_lins: Vec<Vec<(u32, bool)>> = Vec::new();
        let mut first_ty: Option<TypeId> = None;
        for arm in &es[2..] {
            let ae = self.ctx.elems(*arm);
            if ae.is_empty() {
                return Err(err("E104", self.ctx.span(*arm), "bad-form", "empty match arm".to_string()));
            }
            let (idx_opt, wildcard): (Option<usize>, bool) = match self.ctx.kind(ae[0]) {
                SexpKind::List(inner) if inner.is_empty() => {
                    match variants.iter().position(|v| *v == unit_ty()) {
                        Some(u) => (Some(u), false),
                        None => return Err(err("E010", self.ctx.span(ae[0]), "undefined", "no unit variant".to_string())),
                    }
                }
                SexpKind::Sym(s) => {
                    let s = *s;
                    match self.ctx.sym_name(s) {
                        "_" => (None, true),
                        "some" | "ok" => match variants.iter().position(|v| *v != unit_ty()) {
                            Some(u) => (Some(u), false),
                            None => return Err(err("E010", self.ctx.span(ae[0]), "undefined", "no payload variant".to_string())),
                        },
                        "none" => match variants.iter().position(|v| *v == unit_ty()) {
                            Some(u) => (Some(u), false),
                            None => return Err(err("E010", self.ctx.span(ae[0]), "undefined", "no unit variant for none".to_string())),
                        },
                        "err" => {
                            let u = variants.iter().position(|v| *v == unit_ty()).unwrap_or(n - 1);
                            (Some(u), false)
                        }
                        _ => match variants.iter().position(|v| ty_name(self.ctx, *v) == self.ctx.sym_name(s)) {
                            Some(u) => (Some(u), false),
                            None => return Err(err("E010", self.ctx.span(ae[0]), "undefined", format!("no variant {}", self.ctx.sym_name(s)))),
                        },
                    }
                }
                _ => return Err(err("E104", self.ctx.span(ae[0]), "bad-form", "bad match pattern".to_string())),
            };
            if !wildcard {
                let idx = idx_opt.unwrap();
                if covered[idx] {
                    return Err(err("E011", self.ctx.span(ae[0]), "duplicate", "duplicate match variant".to_string()));
                }
            }
            let arm_b = self.block();
            let next_b = self.block();
            let cond = if wildcard {
                self.bool_const(true)
            } else {
                let cidx = self.int_const(idx_opt.unwrap() as i64, uty);
                let bty = bool_ty(self.ctx);
                self.val(Op::Cmp { op: CmpOp::Eq, a: tagv, b: cidx }, bty)
            };
            self.term(Term::Br { cond, t: arm_b, f: next_b });
            self.switch(arm_b);
            self.push_scope();
            let mut bind_ty: Option<TypeId> = None;
            if ae.len() > 1 {
                if let Some(bs) = self.ctx.sym_of(ae[1]) {
                    if self.ctx.sym_name(bs) != "_" {
                        if wildcard {
                            return Err(err("E104", self.ctx.span(ae[1]), "bad-form", "wildcard pattern cannot bind".to_string()));
                        }
                        let idx = idx_opt.unwrap();
                        bind_ty = Some(variants[idx]);
                        let pv = if variants[idx] == unit_ty() {
                            self.zero_val(unit_ty(), span)?
                        } else {
                            self.val(Op::Payload { sum: sv, variant: idx as u32 }, variants[idx])
                        };
                        let slot = self.add_slot(bs, variants[idx], Mode::Read);
                        if variants[idx] == unit_ty() {
                            let _ = pv;
                        } else {
                            self.stmt_op(Op::Store(slot, pv));
                        }
                        self.new_local(bs, variants[idx], slot, None, span);
                    }
                } else {
                    return Err(err("E104", self.ctx.span(ae[1]), "bad-form", "match binding must be a symbol".to_string()));
                }
            }
            let _ = bind_ty;
            let body = &ae[2..];
            let (av0, aty) = if body.is_empty() {
                (self.zero_val(unit_ty(), span)?, unit_ty())
            } else {
                for f in &body[..body.len() - 1] {
                    self.stmt(*f)?;
                }
                self.expr(body[body.len() - 1], expected)?
            };
            let av = match expected {
                Some(e) => self.unify(e, av0, aty, body.last().copied().unwrap_or(ae[0]))?,
                None => av0,
            };
            self.pop_scope(span)?;
            arm_lins.push(self.lin.clone());
            self.lin = entry_lin.clone();
            if !self.terminated {
                self.term(Term::Jmp(merge));
            }
            if wildcard {
                for i2 in 0..n {
                    if vals_by[i2].is_none() {
                        vals_by[i2] = Some(av);
                        tys_by[i2] = Some(aty);
                    }
                    covered[i2] = true;
                }
            } else {
                let idx = idx_opt.unwrap();
                vals_by[idx] = Some(av);
                tys_by[idx] = Some(aty);
                covered[idx] = true;
            }
            if first_ty.is_none() {
                first_ty = Some(aty);
            }
            self.switch(next_b);
        }
        if !covered.iter().all(|c| *c) {
            return Err(err("E023", span, "non-exhaustive", "match is not exhaustive".to_string()));
        }
        if !self.terminated {
            self.term(Term::Jmp(merge));
        }
        // linear join: all arms must agree
        if !arm_lins.is_empty() {
            let base = arm_lins[0].clone();
            for al in &arm_lins[1..] {
                for (slot, a1) in &base {
                    if let Some((_, a2)) = al.iter().find(|(s, _)| s == slot) {
                        if a1 != a2 {
                            return Err(err("E021", span, "linear-leak", "linear value consumed on only some match arms".to_string()));
                        }
                    }
                }
            }
            self.lin = base;
        }
        self.switch(merge);
        let rty = expected.unwrap_or(first_ty.unwrap_or(unit_ty()));
        if rty == unit_ty() {
            let dv = self.zero_val(unit_ty(), span)?;
            return Ok((dv, unit_ty()));
        }
        let mut vs: Vec<SVal> = Vec::new();
        for i2 in 0..n {
            let v = vals_by[i2].unwrap_or(NO_VAL);
            let v = if v == NO_VAL { self.zero_val(rty, span)? } else { v };
            let v = if expected.is_none() {
                let at = tys_by[i2].unwrap_or(rty);
                self.unify(rty, v, at, es[0])?
            } else {
                v
            };
            vs.push(v);
        }
        let mut acc = vs[0];
        for i2 in 1..n {
            let cidx = self.int_const(i2 as i64, uty);
            let bty = bool_ty(self.ctx);
            let c = self.val(Op::Cmp { op: CmpOp::Eq, a: tagv, b: cidx }, bty);
            acc = self.val(Op::Sel { c, a: vs[i2], b: acc }, rty);
        }
        Ok((acc, rty))
    }
    fn binop_expr(&mut self, es: &[SexpId], name: &str, span: SpanId) -> LResult<(SVal, TypeId)> {
        if es.len() == 2 && name == "-" {
            let (v, t) = self.expr(es[1], None)?;
            let si = scalar_of(self.ctx, t).ok_or_else(|| err("E015", span, "type", "unary - needs a number".to_string()))?;
            let _ = si;
            let z = self.int_const(0, t);
            let r = self.val(Op::Alu { op: AluOp::Sub, a: z, b: v }, t);
            return Ok((r, t));
        }
        let nary = matches!(name, "+" | "*" | "+%" | "*%" | "+|" | "*|");
        if es.len() < 3 || (!nary && es.len() != 3) {
            return Err(err("E012", span, "arity", format!("{} needs two operands", name)));
        }
        if name == "shl" || name == "lsr" || name == "asr" {
            let (av, at) = self.expr(es[1], None)?;
            if scalar_of(self.ctx, at).map_or(true, |s| s.float || s.ptr) {
                return Err(err("E015", span, "type", "shift needs an integer".to_string()));
            }
            let (bv, bt) = self.expr(es[2], None)?;
            if scalar_of(self.ctx, bt).map_or(true, |s| s.float || s.ptr) {
                return Err(err("E015", span, "type", "shift amount needs an integer".to_string()));
            }
            let op = match name { "shl" => AluOp::Shl, "lsr" => AluOp::Lsr, _ => AluOp::Asr };
            return Ok((self.val(Op::Alu { op, a: av, b: bv }, at), at));
        }
        let (mut av, mut at) = self.expr(es[1], None)?;
        for f in &es[2..] {
            let r = self.binop_pair(av, at, *f, name, span)?;
            av = r.0;
            at = r.1;
        }
        Ok((av, at))
    }
    fn binop_pair(&mut self, av: SVal, at: TypeId, bform: SexpId, name: &str, span: SpanId) -> LResult<(SVal, TypeId)> {
        let is_lit = matches!(self.ctx.kind(bform), SexpKind::Int(_) | SexpKind::Float(_));
        let (bv, bt) = if is_lit && scalar_of(self.ctx, at).is_some() {
            self.expr(bform, Some(at))?
        } else {
            self.expr(bform, None)?
        };
        let a_struct = struct_info(self.ctx, at).is_some();
        let b_struct = struct_info(self.ctx, bt).is_some();
        if a_struct && b_struct {
            if !ty_eq(self.ctx, at, bt, 0) {
                return Err(err("E017", span, "shape", "element-wise operands must have identical struct types".to_string()));
            }
            let v = self.binop_vals(av, bv, at, name, span)?;
            return Ok((v, at));
        }
        if a_struct && scalar_of(self.ctx, bt).is_some() {
            let v = self.struct_scalar_binop(av, bv, bt, bform, name, span, false)?;
            return Ok((v, at));
        }
        if b_struct && scalar_of(self.ctx, at).is_some() {
            let v = self.struct_scalar_binop(bv, av, at, bform, name, span, true)?;
            return Ok((v, bt));
        }
        if is_agg(self.ctx, at) || is_agg(self.ctx, bt) {
            return Err(err("E017", span, "shape", format!("shape mismatch: {} vs {}", ty_name(self.ctx, at), ty_name(self.ctx, bt))));
        }
        let (sa, sb) = (scalar_of(self.ctx, at), scalar_of(self.ctx, bt));
        match (sa, sb) {
            (Some(x), Some(y)) => {
                if x.ptr || y.ptr || x.float != y.float {
                    return Err(err("E015", span, "type", format!("type mismatch: {} vs {}", ty_name(self.ctx, at), ty_name(self.ctx, bt))));
                }
                let bv = if at == bt || (x.bits == y.bits && x.signed == y.signed && x.float == y.float) {
                    if at == bt { bv } else { self.cast(bv, at) }
                } else {
                    return Err(err("E015", span, "type", format!("type mismatch: {} vs {} (no implicit widening)", ty_name(self.ctx, at), ty_name(self.ctx, bt))));
                };
                let v = self.scalar_alu(av, bv, at, name, span)?;
                Ok((v, at))
            }
            _ => Err(err("E015", span, "type", format!("type mismatch: {} vs {}", ty_name(self.ctx, at), ty_name(self.ctx, bt)))),
        }
    }
    fn scalar_alu(&mut self, av: SVal, bv: SVal, ty: TypeId, name: &str, span: SpanId) -> LResult<SVal> {
        let si = scalar_of(self.ctx, ty).ok_or_else(|| err("E015", span, "type", "expected a scalar".to_string()))?;
        if si.float && matches!(name, "+%" | "-%" | "*%" | "+|" | "-|" | "*|" | "and" | "or" | "xor" | "shl" | "lsr" | "asr") {
            return Err(err("E015", span, "type", format!("{} on float", name)));
        }
        let op = match name {
            "+" => AluOp::Add, "-" => AluOp::Sub, "*" => AluOp::Mul, "/" => AluOp::Div,
            "+%" => AluOp::AddW, "-%" => AluOp::SubW, "*%" => AluOp::MulW,
            "+|" => AluOp::AddS, "-|" => AluOp::SubS, "*|" => AluOp::MulS,
            "and" => AluOp::And, "or" => AluOp::Or, "xor" => AluOp::Xor,
            "shl" => AluOp::Shl, "lsr" => AluOp::Lsr, "asr" => AluOp::Asr,
            _ => return Err(err("E015", span, "type", format!("unknown operator {}", name))),
        };
        Ok(self.val(Op::Alu { op, a: av, b: bv }, ty))
    }
    fn binop_vals(&mut self, av: SVal, bv: SVal, ty: TypeId, name: &str, span: SpanId) -> LResult<SVal> {
        if let Some(st) = struct_info(self.ctx, ty).cloned() {
            let mut vals = Vec::new();
            for (fi, f) in st.fields.iter().filter(|f| !f.pad).enumerate() {
                let fidx = st.fields.iter().position(|x| x.name == f.name).unwrap() as u32;
                let _ = fi;
                let (fa, _) = self.field_ld(av, ty, fidx)?;
                let (fb, _) = self.field_ld(bv, ty, fidx)?;
                vals.push(self.binop_vals(fa, fb, f.ty, name, span)?);
            }
            return Ok(self.val(Op::MakeStruct { ty, vals }, ty));
        }
        self.scalar_alu(av, bv, ty, name, span)
    }
    fn struct_scalar_binop(&mut self, sv: SVal, bv: SVal, bt: TypeId, bform: SexpId, name: &str, span: SpanId, swap: bool) -> LResult<SVal> {
        let sty = self.ir.vals[sv.0 as usize];
        let st = struct_info(self.ctx, sty).cloned().ok_or_else(|| err("E017", span, "shape", "expected struct".to_string()))?;
        let is_lit = matches!(self.ctx.kind(bform), SexpKind::Int(_) | SexpKind::Float(_));
        let mut vals = Vec::new();
        for f in st.fields.iter().filter(|f| !f.pad) {
            let fidx = st.fields.iter().position(|x| x.name == f.name).unwrap() as u32;
            let (fv, _) = self.field_ld(sv, sty, fidx)?;
            let other = if ty_eq(self.ctx, f.ty, bt, 0) {
                bv
            } else if is_lit {
                let (x, xt) = self.expr(bform, Some(f.ty))?;
                self.unify(f.ty, x, xt, bform)?
            } else {
                return Err(err("E015", span, "type", format!("scalar {} does not match field {}", ty_name(self.ctx, bt), ty_name(self.ctx, f.ty))));
            };
            let r = if swap {
                self.binop_vals(other, fv, f.ty, name, span)?
            } else {
                self.binop_vals(fv, other, f.ty, name, span)?
            };
            vals.push(r);
        }
        Ok(self.val(Op::MakeStruct { ty: sty, vals }, sty))
    }
    fn cmp_expr(&mut self, es: &[SexpId], name: &str, span: SpanId) -> LResult<(SVal, TypeId)> {
        if es.len() != 3 {
            return Err(err("E012", span, "arity", format!("{} needs two operands", name)));
        }
        let bt = bool_ty(self.ctx);
        let (av, at) = self.expr(es[1], None)?;
        let is_lit = matches!(self.ctx.kind(es[2]), SexpKind::Int(_) | SexpKind::Float(_));
        let (bv0, bt2) = if is_lit && scalar_of(self.ctx, at).is_some() {
            self.expr(es[2], Some(at))?
        } else {
            self.expr(es[2], None)?
        };
        if name == "=" || name == "!=" {
            let eq = self.cmp_eq(av, bv0, at, bt2, es[2], span)?;
            if name == "=" {
                return Ok((eq, bt));
            }
            let one = self.int_const(1, bt);
            let r = self.val(Op::Cmp { op: CmpOp::Ne, a: eq, b: one }, bt);
            return Ok((r, bt));
        }
        if is_agg(self.ctx, at) || is_agg(self.ctx, bt2) {
            return Err(err("E017", span, "shape", "ordering comparison on aggregate".to_string()));
        }
        let (sa, sb) = (scalar_of(self.ctx, at), scalar_of(self.ctx, bt2));
        match (sa, sb) {
            (Some(x), Some(y)) => {
                if x.float != y.float || x.bits != y.bits || x.signed != y.signed {
                    if !(x.bits == y.bits && x.signed == y.signed) {
                        return Err(err("E015", span, "type", format!("type mismatch: {} vs {}", ty_name(self.ctx, at), ty_name(self.ctx, bt2))));
                    }
                }
                let bv = if at == bt2 { bv0 } else { self.cast(bv0, at) };
                let op = match name { "<" => CmpOp::Lt, ">" => CmpOp::Gt, "<=" => CmpOp::Le, _ => CmpOp::Ge };
                Ok((self.val(Op::Cmp { op, a: av, b: bv }, bt), bt))
            }
            _ => Err(err("E015", span, "type", "comparison needs scalars".to_string())),
        }
    }
    fn cmp_eq(&mut self, av: SVal, bv: SVal, at: TypeId, bt: TypeId, _form: SexpId, span: SpanId) -> LResult<SVal> {
        if !ty_eq(self.ctx, at, bt, 0) {
            if is_agg(self.ctx, at) || is_agg(self.ctx, bt) {
                return Err(err("E017", span, "shape", format!("shape mismatch: {} vs {}", ty_name(self.ctx, at), ty_name(self.ctx, bt))));
            }
            let (sa, sb) = (scalar_of(self.ctx, at), scalar_of(self.ctx, bt));
            match (sa, sb) {
                (Some(x), Some(y)) if x.bits == y.bits && x.signed == y.signed && x.float == y.float && !x.ptr && !y.ptr => {
                    let bv = self.cast(bv, at);
                    let bty = bool_ty(self.ctx);
                    return Ok(self.val(Op::Cmp { op: CmpOp::Eq, a: av, b: bv }, bty));
                }
                _ => return Err(err("E015", span, "type", format!("type mismatch: {} vs {}", ty_name(self.ctx, at), ty_name(self.ctx, bt)))),
            }
        }
        self.cmp_eq_vals(av, bv, at, span)
    }
    fn cmp_eq_vals(&mut self, av: SVal, bv: SVal, ty: TypeId, span: SpanId) -> LResult<SVal> {
        let bty = bool_ty(self.ctx);
        if ty == unit_ty() {
            return Ok(self.bool_const(true));
        }
        if let Some(st) = struct_info(self.ctx, ty).cloned() {
            let mut acc = self.bool_const(true);
            for f in st.fields.iter().filter(|f| !f.pad) {
                let fidx = st.fields.iter().position(|x| x.name == f.name).unwrap() as u32;
                let (fa, _) = self.field_ld(av, ty, fidx)?;
                let (fb, _) = self.field_ld(bv, ty, fidx)?;
                let e = self.cmp_eq_vals(fa, fb, f.ty, span)?;
                acc = self.val(Op::Alu { op: AluOp::And, a: acc, b: e }, bty);
            }
            return Ok(acc);
        }
        if let TypeInfo::Sum { variants, .. } = self.ctx.types[ty.0 as usize].clone() {
            let uty = usize_ty(self.ctx);
            let ta = self.val(Op::Untag { sum: av }, uty);
            let tb = self.val(Op::Untag { sum: bv }, uty);
            let mut acc = self.val(Op::Cmp { op: CmpOp::Eq, a: ta, b: tb }, bty);
            for (i, vt) in variants.iter().enumerate() {
                if *vt == unit_ty() {
                    continue;
                }
                let pa = self.val(Op::Payload { sum: av, variant: i as u32 }, *vt);
                let pb = self.val(Op::Payload { sum: bv, variant: i as u32 }, *vt);
                let e = self.cmp_eq_vals(pa, pb, *vt, span)?;
                let cidx = self.int_const(i as i64, uty);
                let c = self.val(Op::Cmp { op: CmpOp::Eq, a: ta, b: cidx }, bty);
                let one = self.bool_const(true);
                let e2 = self.val(Op::Sel { c, a: e, b: one }, bty);
                acc = self.val(Op::Alu { op: AluOp::And, a: acc, b: e2 }, bty);
            }
            return Ok(acc);
        }
        if scalar_of(self.ctx, ty).is_some() {
            return Ok(self.val(Op::Cmp { op: CmpOp::Eq, a: av, b: bv }, bty));
        }
        let _ = span;
        Err(err("E017", span, "shape", format!("cannot compare {}", ty_name(self.ctx, ty))))
    }
    fn logic_expr(&mut self, es: &[SexpId], name: &str, span: SpanId) -> LResult<(SVal, TypeId)> {
        if es.len() != 3 {
            return Err(err("E012", span, "arity", format!("{} needs two operands", name)));
        }
        let bt = bool_ty(self.ctx);
        let (av, at) = self.expr(es[1], Some(bt))?;
        let av = self.unify(bt, av, at, es[1])?;
        let rhs_b = self.block();
        let merge = self.block();
        if name == "&&" {
            self.term(Term::Br { cond: av, t: rhs_b, f: merge });
        } else {
            self.term(Term::Br { cond: av, t: merge, f: rhs_b });
        }
        self.switch(rhs_b);
        let (nl, zl) = (self.narrow.len(), self.nonzero.len());
        self.narrow_form(es[1], name == "&&");
        let (bv0, bt2) = self.expr(es[2], Some(bt))?;
        let bv = self.unify(bt, bv0, bt2, es[2])?;
        self.narrow.truncate(nl);
        self.nonzero.truncate(zl);
        let fell = !self.terminated;
        if fell {
            self.term(Term::Jmp(merge));
        }
        self.switch(merge);
        let dv = self.zero_val(bt, span)?;
        let v = if name == "&&" {
            self.val(Op::Sel { c: av, a: bv, b: dv }, bt)
        } else {
            let one = self.bool_const(true);
            self.val(Op::Sel { c: av, a: one, b: bv }, bt)
        };
        Ok((v, bt))
    }
    fn call_expr(&mut self, es: &[SexpId], sidx: usize, span: SpanId) -> LResult<(SVal, TypeId)> {
        let sig = self.sigs[sidx].clone();
        let args = &es[1..];
        if args.len() != sig.params.len() {
            return Err(err("E012", span, "arity", format!("{} expects {} argument(s), got {}", self.ctx.sym_name(sig.name), sig.params.len(), args.len())));
        }
        // Symbolic-length substitution: a callee param `(soa n part)` must
        // unify with a caller argument `(soa m part)` for any caller length
        // symbol `m` (the scalar `n` argument itself is trusted, exactly as
        // on the Mut path below which performs no unify at all). Collect
        // `n -> m` from var-like arguments first (pure type lookup, no
        // expression checking, hence no linearity side effects), then apply
        // it to expected types during the main pass.
        let mut len_subst: Vec<(SymId, LenForm)> = Vec::new();
        for (param, aform) in sig.params.iter().zip(args.iter()) {
            let plen = match &self.ctx.types[param.ty.0 as usize] {
                TypeInfo::Soa { len, .. } | TypeInfo::Aos { len, .. } => len.clone(),
                _ => continue,
            };
            if let LenForm::Sym(sp) = plen {
                if let Some(rs) = self.root_sym(*aform) {
                    if let Some(loc) = self.locals.iter().rev().find(|l| l.name == rs) {
                        if let TypeInfo::Soa { len: alen, .. } | TypeInfo::Aos { len: alen, .. } =
                            &self.ctx.types[loc.ty.0 as usize]
                        {
                            len_subst.push((sp, alen.clone()));
                        }
                    }
                }
            }
        }
        let subst_ty = |this: &mut FnCheck, ty: TypeId| -> TypeId {
            if len_subst.is_empty() {
                return ty;
            }
            match this.ctx.types[ty.0 as usize].clone() {
                TypeInfo::Soa { len: LenForm::Sym(s), elem, tight } => {
                    if let Some((_, nl)) = len_subst.iter().find(|(k, _)| *k == s) {
                        this.ctx.types.push(TypeInfo::Soa { len: nl.clone(), elem, tight });
                        TypeId(this.ctx.types.len() as u32 - 1)
                    } else {
                        ty
                    }
                }
                TypeInfo::Aos { len: LenForm::Sym(s), elem, tight } => {
                    if let Some((_, nl)) = len_subst.iter().find(|(k, _)| *k == s) {
                        this.ctx.types.push(TypeInfo::Aos { len: nl.clone(), elem, tight });
                        TypeId(this.ctx.types.len() as u32 - 1)
                    } else {
                        ty
                    }
                }
                _ => ty,
            }
        };
        let mut vals: Vec<SVal> = Vec::new();
        let mut eff: Vec<(bool, Option<SymId>)> = Vec::new();
        for (param, aform) in sig.params.iter().zip(args.iter()) {
            let aform = *aform;
            let is_mut_form = matches!(self.ctx.kind(aform), SexpKind::Mut(_));
            let mut_eff = is_mut_form || param.mode == Mode::Mut;
            let root = self.root_sym(aform);
            eff.push((mut_eff, root));
            let v = if param.mode == Mode::Mut {
                let place = self.resolve_place(aform, span)?;
                if let Some(l) = self.local_by_slot(place.slot) {
                    if l.pmode == Some(Mode::Read) {
                        return Err(err("E020", span, "exclusivity", format!("cannot pass immutable {} as ~", self.ctx.sym_name(l.name))));
                    }
                }
                if self.loops.contains(&place.root) {
                    return Err(err("E020", span, "exclusivity", "cannot mutably borrow container while iterating it".to_string()));
                }
                self.place_addr_check(&place, span)?;
                self.addr_of_place(&place, span)?
            } else {
                let exp_ty = subst_ty(self, param.ty);
                if is_mut_form {
                    let inner_opt = match self.ctx.kind(aform) { SexpKind::Mut(x) => Some(*x), _ => None };
                    if let Some(inner) = inner_opt {
                        let (v0, t0) = self.expr(inner, Some(exp_ty))?;
                        self.unify(exp_ty, v0, t0, aform)?
                    } else {
                        unreachable!()
                    }
                } else {
                    let (v0, t0) = self.expr(aform, Some(exp_ty))?;
                    self.unify(exp_ty, v0, t0, aform)?
                }
            };
            vals.push(v);
        }
        for i in 0..eff.len() {
            for j in (i + 1)..eff.len() {
                if eff[i].1.is_some() && eff[i].1 == eff[j].1 && (eff[i].0 || eff[j].0) {
                    let rn = eff[i].1.map(|s| self.ctx.sym_name(s).to_string()).unwrap_or_default();
                    return Err(err("E020", span, "exclusivity", format!("aliasing {} in one call", rn)));
                }
            }
        }
        let v = self.val(Op::Call { target: sidx as u32, args: vals }, sig.ret);
        Ok((v, sig.ret))
    }
    fn ctor_expr(&mut self, form: SexpId, sty: TypeId, span: SpanId) -> LResult<(SVal, TypeId)> {
        let pairs = parse_ctor_fields(self.ctx, sty, form)?;
        let st = struct_info(self.ctx, sty).cloned().unwrap();
        let mut vals = Vec::new();
        for f in st.fields.iter().filter(|f| !f.pad) {
            let aform = pairs.iter().find(|(n, _)| *n == f.name).map(|(_, a)| *a)
                .ok_or_else(|| err("E012", span, "arity", format!("missing field {}", self.ctx.sym_name(f.name))))?;
            if matches!(self.ctx.kind(aform), SexpKind::Mut(_)) {
                return Err(err("E025", span, "escaping-ref", "cannot store a ~ reference in a struct".to_string()));
            }
            let expected = if matches!(self.ctx.kind(aform), SexpKind::Int(_)) { None } else { Some(f.ty) };
            let (v, t) = self.expr(aform, expected)?;
            let v = self.unify_store(f.ty, v, t, aform)?;
            vals.push(v);
        }
        Ok((self.val(Op::MakeStruct { ty: sty, vals }, sty), sty))
    }
}
