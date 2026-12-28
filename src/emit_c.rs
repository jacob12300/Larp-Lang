//! Portable C11 emission from checked IR. Structs are byte images with
//! explicit offsets (deterministic on any host); `_Static_assert` pins
//! every struct size; `~` params become `restrict` pointers; narrowed
//! accesses emit no bounds check.
use crate::check::*;
use crate::ir::*;
use crate::ir::ValId;
use crate::*;

const PRELUDE: &str = r#"#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
extern long syscall(long nr, ...);
#endif
static inline void larp_trap_overflow(void){abort();}
static inline void larp_trap_bounds(void){abort();}
static inline uint64_t larp_get_bits(const uint8_t*p,uint64_t pos,uint32_t bits){uint64_t r=0;for(uint32_t i=0;i<bits;i++){uint64_t bp=pos+i;if((p[bp>>3]>>(bp&7))&1u)r|=1ull<<i;}return r;}
static inline void larp_put_bits(uint8_t*p,uint64_t pos,uint32_t bits,uint64_t v){for(uint32_t i=0;i<bits;i++){uint64_t bp=pos+i;uint8_t m=(uint8_t)(1u<<(bp&7));if((v>>i)&1ull)p[bp>>3]|=m;else p[bp>>3]&=(uint8_t)~m;}}
static inline uint64_t larp_get_bits_w(const uint64_t*p,uint64_t pos,uint32_t bits){uint32_t o=(uint32_t)(pos&63);uint64_t r=p[pos>>6]>>o;if(o&&o+bits>64)r|=p[(pos>>6)+1]<<(64-o);if(bits<64)r&=(1ull<<bits)-1ull;return r;}
static inline void larp_put_bits_w(uint64_t*p,uint64_t pos,uint32_t bits,uint64_t v){uint32_t o=(uint32_t)(pos&63);uint64_t m=bits>=64?~0ull:(((1ull<<bits)-1ull)<<o);p[pos>>6]=(p[pos>>6]&~m)|((v<<o)&m);if(o&&o+bits>64){uint32_t hi=bits-(64-o);uint64_t m2=hi>=64?~0ull:((1ull<<hi)-1ull);p[(pos>>6)+1]=(p[(pos>>6)+1]&~m2)|((v>>(64-o))&m2);}}
static inline int64_t larp_sext(uint64_t v,uint32_t bits){if(bits>=64)return (int64_t)v;uint64_t m=1ull<<(bits-1);return (int64_t)((v&(bits>=64?~0ull:((1ull<<bits)-1ull)))^m)- (int64_t)m;}
static inline uint64_t larp_add_sat_u(uint64_t a,uint64_t b,uint64_t mx){return b>mx-a?mx:a+b;}
static inline uint64_t larp_sub_sat_u(uint64_t a,uint64_t b,uint64_t mx){(void)mx;return a<b?0:a-b;}
static inline uint64_t larp_mul_sat_u(uint64_t a,uint64_t b,uint64_t mx){return a&&b>mx/a?mx:a*b;}
static inline uint64_t larp_add_trap_u(uint64_t a,uint64_t b,uint64_t mx){if(b>mx-a)larp_trap_overflow();return a+b;}
static inline uint64_t larp_sub_trap_u(uint64_t a,uint64_t b,uint64_t mx){(void)mx;if(a<b)larp_trap_overflow();return a-b;}
static inline uint64_t larp_mul_trap_u(uint64_t a,uint64_t b,uint64_t mx){if(a&&b>mx/a)larp_trap_overflow();return a*b;}
static inline int64_t larp_add_sat_i(int64_t a,int64_t b,int64_t lo,int64_t hi){__int128 r=(__int128)a+b;return r>hi?hi:r<lo?lo:(int64_t)r;}
static inline int64_t larp_sub_sat_i(int64_t a,int64_t b,int64_t lo,int64_t hi){__int128 r=(__int128)a-b;return r>hi?hi:r<lo?lo:(int64_t)r;}
static inline int64_t larp_mul_sat_i(int64_t a,int64_t b,int64_t lo,int64_t hi){__int128 r=(__int128)a*b;return r>hi?hi:r<lo?lo:(int64_t)r;}
static inline int64_t larp_add_trap_i(int64_t a,int64_t b,int64_t lo,int64_t hi){__int128 r=(__int128)a+b;if(r>hi||r<lo)larp_trap_overflow();return (int64_t)r;}
static inline int64_t larp_sub_trap_i(int64_t a,int64_t b,int64_t lo,int64_t hi){__int128 r=(__int128)a-b;if(r>hi||r<lo)larp_trap_overflow();return (int64_t)r;}
static inline int64_t larp_mul_trap_i(int64_t a,int64_t b,int64_t lo,int64_t hi){__int128 r=(__int128)a*b;if(r>hi||r<lo)larp_trap_overflow();return (int64_t)r;}
static inline uint64_t larp_div_u(uint64_t a,uint64_t b){if(!b)larp_trap_overflow();return a/b;}
static inline int64_t larp_div_i(int64_t a,int64_t b,int64_t lo){if(!b||(a==lo&&b==-1))larp_trap_overflow();return a/b;}
"#;

#[derive(Clone, Copy, Debug)]
enum Col {
    Packed(u32, bool),
    Slot(u32, bool),
    F32,
    F64,
}
fn col_kind(si: &ScalarInfo, tight: bool) -> Col {
    if si.float {
        return if si.bits == 32 { Col::F32 } else { Col::F64 };
    }
    if si.bits.is_power_of_two() || tight {
        Col::Packed(si.bits, si.signed)
    } else {
        Col::Slot(si.bits, si.signed)
    }
}
fn soa_columns(ctx: &Ctx, elem: TypeId, tight: bool) -> Vec<Col> {
    match &ctx.types[elem.0 as usize] {
        TypeInfo::Scalar(si) => vec![col_kind(si, tight)],
        TypeInfo::Struct(st) => st.fields.iter().filter(|f| !f.pad).map(|f| col_kind(&scalar_of(ctx, f.ty).unwrap(), tight)).collect(),
        _ => Vec::new(),
    }
}
fn col_ptr_ty(c: Col) -> &'static str {
    match c {
        Col::F32 => "float*",
        Col::F64 => "double*",
        _ => "uint64_t*",
    }
}

struct Emitter<'a> {
    ctx: &'a Ctx,
    module: &'a Module,
    out: String,
    scratch: u32,
    used: Vec<bool>,
}

pub fn emit(ctx: &Ctx, module: &Module) -> String {
    let mut e = Emitter { ctx, module, out: String::new(), scratch: 0, used: Vec::new() };
    e.run();
    e.out
}

impl<'a> Emitter<'a> {
    fn run(&mut self) {
        self.out.push_str(PRELUDE);
        self.typedefs();
        self.consts();
        self.protos();
        self.bodies();
        self.main_gen();
    }
    fn line(&mut self, s: &str) {
        self.out.push_str(s);
        self.out.push('\n');
    }
    fn cty(&self, ty: TypeId) -> String {
        match &self.ctx.types[ty.0 as usize] {
            TypeInfo::Unit => "uint8_t".to_string(),
            TypeInfo::Scalar(s) => {
                if s.ptr {
                    "void*".to_string()
                } else if s.float {
                    if s.bits == 32 { "float".to_string() } else { "double".to_string() }
                } else {
                    let p = if s.signed { "int" } else { "uint" };
                    match s.bits {
                        0..=8 => format!("{}8_t", p),
                        9..=16 => format!("{}16_t", p),
                        17..=32 => format!("{}32_t", p),
                        _ => format!("{}64_t", p),
                    }
                }
            }
            TypeInfo::Struct(s) => s.c_name.clone(),
            TypeInfo::Sum { .. } => format!("LarpSum{}", ty.0),
            TypeInfo::Fixed { elem, .. } => format!("{}*", self.cty(*elem)),
            TypeInfo::Slice { .. } => format!("LarpSlice{}", ty.0),
            TypeInfo::Soa { .. } => format!("LarpSoa{}", ty.0),
            TypeInfo::Aos { .. } => format!("LarpAos{}", ty.0),
        }
    }
    fn elem_ty(&self, ty: TypeId) -> TypeId {
        match &self.ctx.types[ty.0 as usize] {
            TypeInfo::Fixed { elem, .. } | TypeInfo::Slice { elem } | TypeInfo::Soa { elem, .. } | TypeInfo::Aos { elem, .. } => *elem,
            _ => unit_ty(),
        }
    }
    fn fn_name(&self, e: &FnInfo) -> String {
        format!("larp_{}", sanitize(self.ctx.sym_name(e.name)))
    }
    fn slot_name(&self, idx: usize, s: &SlotInfo) -> String {
        // Uniquified by slot index: distinct bindings may share a source
        // name (sequential lets), and C forbids redeclaring them.
        format!("v_{}_{}", sanitize(self.ctx.sym_name(s.name)), idx)
    }
    fn param_decl(&self, i: usize, p: &ParamInfo, with_name: bool) -> String {
        let nm = if with_name { format!(" {}", format!("v_{}_{}", sanitize(self.ctx.sym_name(p.name)), i)) } else { String::new() };
        match &self.ctx.types[p.ty.0 as usize] {
            TypeInfo::Fixed { elem, .. } => {
                let et = self.cty(*elem);
                if p.mode == Mode::Mut {
                    format!("{}* restrict{}", et, nm)
                } else {
                    format!("{}*{}", et, nm)
                }
            }
            _ => {
                let bt = self.cty(p.ty);
                if p.mode == Mode::Mut {
                    format!("{}* restrict{}", bt, nm)
                } else {
                    format!("{}{}", bt, nm)
                }
            }
        }
    }
    fn ret_ty(&self, ty: TypeId) -> String {
        if ty == unit_ty() {
            "void".to_string()
        } else {
            self.cty(ty)
        }
    }
    fn deps(&self, ty: TypeId) -> Vec<TypeId> {
        let mut out = Vec::new();
        match &self.ctx.types[ty.0 as usize] {
            TypeInfo::Struct(s) => {
                for f in &s.fields {
                    if matches!(self.ctx.types[f.ty.0 as usize], TypeInfo::Struct(_) | TypeInfo::Sum { .. }) {
                        out.push(f.ty);
                    }
                }
            }
            TypeInfo::Sum { variants, .. } => {
                for v in variants {
                    if matches!(self.ctx.types[v.0 as usize], TypeInfo::Struct(_) | TypeInfo::Sum { .. }) {
                        out.push(*v);
                    }
                }
            }
            TypeInfo::Slice { elem } | TypeInfo::Soa { elem, .. } | TypeInfo::Aos { elem, .. } => {
                if matches!(self.ctx.types[elem.0 as usize], TypeInfo::Struct(_) | TypeInfo::Sum { .. }) {
                    out.push(*elem);
                }
            }
            TypeInfo::Fixed { elem, .. } => {
                if matches!(self.ctx.types[elem.0 as usize], TypeInfo::Struct(_) | TypeInfo::Sum { .. }) {
                    out.push(*elem);
                }
            }
            _ => {}
        }
        out
    }
    fn typedefs(&mut self) {
        let n = self.ctx.types.len();
        let mut done = vec![false; n];
        loop {
            let mut progress = false;
            for i in 1..n {
                if done[i] {
                    continue;
                }
                let ty = TypeId(i as u32);
                if !self.deps(ty).iter().all(|d| done[d.0 as usize]) {
                    continue;
                }
                match &self.ctx.types[i] {
                    TypeInfo::Struct(s) => {
                        let sz = s.size.max(1);
                        self.line(&format!("typedef struct {{ uint8_t _b[{}]; }} {};", sz, s.c_name));
                        if s.size > 0 {
                            self.line(&format!("_Static_assert(sizeof({}) == {}, \"larp struct {}\");", s.c_name, s.size, self.ctx.sym_name(s.name)));
                        }
                    }
                    TypeInfo::Sum { variants, tag_bits, .. } => {
                        let tn = self.cty(ty);
                        let tagt = match tag_bytes(*tag_bits) {
                            1 => "uint8_t", 2 => "uint16_t", 4 => "uint32_t", _ => "uint64_t",
                        };
                        let mut members = String::new();
                        let mut any = false;
                        for (vi, v) in variants.iter().enumerate() {
                            if *v == unit_ty() {
                                continue;
                            }
                            any = true;
                            members.push_str(&format!(" {} v{};", self.cty(*v), vi));
                        }
                        if !any {
                            members = " uint8_t _dummy;".to_string();
                        }
                        self.line(&format!("typedef struct {{ {} tag; union {{{} }} v; }} {};", tagt, members, tn));
                    }
                    TypeInfo::Slice { elem } => {
                        self.line(&format!("typedef struct {{ {}* data; uint64_t len; }} {};", self.cty(*elem), self.cty(ty)));
                    }
                    TypeInfo::Aos { elem, .. } => {
                        self.line(&format!("typedef struct {{ uint64_t n; {}* data; }} {};", self.cty(*elem), self.cty(ty)));
                    }
                    TypeInfo::Soa { elem, tight, .. } => {
                        let cols = soa_columns(self.ctx, *elem, *tight);
                        let mut fields = " uint64_t n;".to_string();
                        for (ci, c) in cols.iter().enumerate() {
                            fields.push_str(&format!(" {} c{};", col_ptr_ty(*c), ci));
                        }
                        self.line(&format!("typedef struct {{{} }} {};", fields, self.cty(ty)));
                    }
                    _ => {}
                }
                done[i] = true;
                progress = true;
            }
            if !progress {
                break;
            }
            if done.iter().skip(1).all(|d| *d) {
                break;
            }
        }
    }
    fn float_lit(&self, v: f64, is_f32: bool) -> String {
        let mut s = if v.is_nan() {
            "0.0".to_string()
        } else if v.is_infinite() {
            "1e308".to_string()
        } else {
            format!("{}", v)
        };
        if !s.contains('.') && !s.contains('e') && !s.contains('E') {
            s.push_str(".0");
        }
        if is_f32 {
            s.push('f');
        }
        s
    }
    fn int_lit(&self, bits: u32, signed: bool, x: u64) -> String {
        if signed {
            let v = sext_val(x, bits);
            format!("{}", v)
        } else if bits >= 64 || x > i64::MAX as u64 {
            format!("{}ULL", x)
        } else {
            format!("{}", x)
        }
    }
    fn const_atom(&self, v: &ConstVal, ty: TypeId) -> String {
        match (v, scalar_of(self.ctx, ty)) {
            (ConstVal::I(x), Some(si)) => self.int_lit(si.bits, si.signed, *x),
            (ConstVal::F(f), Some(si)) => self.float_lit(*f, si.bits == 32),
            _ => "0".to_string(),
        }
    }
    fn const_bytes(&self, v: &ConstVal, ty: TypeId) -> Vec<u8> {
        let mut out = vec![0u8; type_size(self.ctx, ty) as usize];
        self.fill_bytes(&mut out, 0, v, ty);
        out
    }
    fn fill_bytes(&self, out: &mut Vec<u8>, bit_off: u64, v: &ConstVal, ty: TypeId) {
        match (v, &self.ctx.types[ty.0 as usize]) {
            (ConstVal::I(x), TypeInfo::Scalar(si)) => {
                if let Some(w) = si.wire {
                    let nb = (si.bits / 8) as usize;
                    for j in 0..nb {
                        let shift = match w {
                            Endian::Le => (j * 8) as u32,
                            Endian::Be => ((nb - 1 - j) * 8) as u32,
                        };
                        let byte = ((x >> shift) & 0xff) as u8;
                        for b in 0..8u64 {
                            let bp = bit_off + (j as u64) * 8 + b;
                            if (byte >> b) & 1 == 1 {
                                out[(bp / 8) as usize] |= 1u8 << (bp % 8);
                            }
                        }
                    }
                } else {
                    for i in 0..si.bits as u64 {
                        if (x >> i) & 1 == 1 {
                            let bp = bit_off + i;
                            out[(bp / 8) as usize] |= 1u8 << (bp % 8);
                        }
                    }
                }
            }
            (ConstVal::F(f), TypeInfo::Scalar(si)) => {
                let bytes: Vec<u8> = if si.bits == 32 { (*f as f32).to_bits().to_le_bytes().to_vec() } else { f.to_bits().to_le_bytes().to_vec() };
                for (j, byte) in bytes.iter().enumerate() {
                    for b in 0..8u64 {
                        let bp = bit_off + (j as u64) * 8 + b;
                        if (byte >> b) & 1 == 1 {
                            out[(bp / 8) as usize] |= 1u8 << (bp % 8);
                        }
                    }
                }
            }
            (ConstVal::Struct(vals), TypeInfo::Struct(st)) => {
                let mut vi = 0;
                for f in st.fields.iter().filter(|f| !f.pad) {
                    self.fill_bytes(out, bit_off + f.bit_off, &vals[vi], f.ty);
                    vi += 1;
                }
            }
            (ConstVal::Array(vals), TypeInfo::Fixed { elem, .. }) => {
                let esz = type_size(self.ctx, *elem) * 8;
                for (i, cv) in vals.iter().enumerate() {
                    self.fill_bytes(out, bit_off + i as u64 * esz, cv, *elem);
                }
            }
            _ => {}
        }
    }
    fn consts(&mut self) {
        for ci in &self.module.consts {
            let nm = format!("larp_{}", sanitize(self.ctx.sym_name(ci.name)));
            let attr = ci.section.as_ref().map(|s| format!(" __attribute__((section(\"{}\")))", s.replace('\\', "\\\\").replace('"', "\\\""))).unwrap_or_default();
            match &self.ctx.types[ci.ty.0 as usize] {
                TypeInfo::Fixed { len, elem } => {
                    let et = self.cty(*elem);
                    let init = match &ci.val {
                        ConstVal::Array(vals) => {
                            let parts: Vec<String> = vals.iter().map(|v| self.const_elem_init(v, *elem)).collect();
                            format!("{{{}}}", parts.join(", "))
                        }
                        _ => "{0}".to_string(),
                    };
                    self.line(&format!("const {} {} [{}]{} = {};", et, nm, len, attr, init));
                }
                TypeInfo::Struct(_) => {
                    let bytes = self.const_bytes(&ci.val, ci.ty);
                    let bl: Vec<String> = bytes.iter().map(|b| b.to_string()).collect();
                    self.line(&format!("const {} {}{} = {{ ._b = {{{}}} }};", self.cty(ci.ty), nm, attr, bl.join(", ")));
                }
                TypeInfo::Unit => {
                    self.line(&format!("const uint8_t {}{} = 0;", nm, attr));
                }
                _ => {
                    self.line(&format!("const {} {}{} = {};", self.cty(ci.ty), nm, attr, self.const_atom(&ci.val, ci.ty)));
                }
            }
        }
    }
    fn const_elem_init(&self, v: &ConstVal, ty: TypeId) -> String {
        match &self.ctx.types[ty.0 as usize] {
            TypeInfo::Struct(_) => {
                let bytes = self.const_bytes(v, ty);
                let bl: Vec<String> = bytes.iter().map(|b| b.to_string()).collect();
                format!("{{ ._b = {{{}}} }}", bl.join(", "))
            }
            TypeInfo::Fixed { .. } => {
                if let ConstVal::Array(vals) = v {
                    let elem = self.elem_ty(ty);
                    let parts: Vec<String> = vals.iter().map(|x| self.const_elem_init(x, elem)).collect();
                    format!("{{{}}}", parts.join(", "))
                } else {
                    "{0}".to_string()
                }
            }
            _ => self.const_atom(v, ty),
        }
    }
    fn protos(&mut self) {
        for e in &self.module.entries {
            let params: Vec<String> = if e.params.is_empty() {
                vec!["void".to_string()]
            } else {
                e.params.iter().enumerate().map(|(i, p)| self.param_decl(i, p, e.ir.is_some())).collect()
            };
            let pl = params.join(", ");
            let rt = self.ret_ty(e.ret);
            let nm = self.fn_name(e);
            if e.lib.is_some() && e.ir.is_none() {
                self.line(&format!("extern {} {}({});", rt, nm, pl));
            } else if e.ir.is_some() {
                self.line(&format!("{} {}({});", rt, nm, pl));
            }
        }
    }
    fn bodies(&mut self) {
        for e in &self.module.entries {
            if let Some(ir) = &e.ir {
                self.emit_fn(e, ir);
            }
        }
    }
    fn emit_fn(&mut self, e: &FnInfo, ir: &IrFn) {
        // SSA temps never consumed (statement-discarded results) get a
        // `(void)` use so -Werror stays quiet.
        let mut used: Vec<bool> = vec![false; ir.vals.len()];
        let mut mark = |v: ValId| {
            if (v.0 as usize) < used.len() {
                used[v.0 as usize] = true;
            }
        };
        for blk in &ir.blocks {
            for ins in &blk.ops {
                for v in ins.op.operands() { mark(v); }
            }
            if let Some(t) = &blk.term {
                match t {
                    Term::Ret(v) => mark(*v),
                    Term::Br { cond, .. } => mark(*cond),
                    Term::JumpTable { scrut, .. } => mark(*scrut),
                    Term::Jmp(_) => {}
                }
            }
        }
        self.used = used;
        let params: Vec<String> = if e.params.is_empty() {
            vec!["void".to_string()]
        } else {
            e.params.iter().enumerate().map(|(i, p)| self.param_decl(i, p, true)).collect()
        };
        self.line(&format!("{} {}({}) {{", self.ret_ty(e.ret), self.fn_name(e), params.join(", ")));
        for p in &ir.slots[..e.params.len().min(ir.slots.len())] {
            let _ = p;
        }
        for (i, p) in e.params.iter().enumerate() {
            let nm = format!("v_{}_{}", sanitize(self.ctx.sym_name(p.name)), i);
            self.line(&format!("(void){};", nm));
        }
        for (j, slot) in ir.slots.iter().enumerate().skip(e.params.len()) {
            let nm = self.slot_name(j, slot);
            match &self.ctx.types[slot.ty.0 as usize] {
                TypeInfo::Fixed { len, elem } => {
                    self.line(&format!("{} {}[{}] = {{0}};", self.cty(*elem), nm, len));
                    self.line(&format!("(void){};", nm));
                }
                TypeInfo::Unit => {
                    self.line(&format!("uint8_t {} = 0;", nm));
                    self.line(&format!("(void){};", nm));
                }
                _ => {
                    self.line(&format!("{} {} = {{0}};", self.cty(slot.ty), nm));
                    self.line(&format!("(void){};", nm));
                }
            }
        }
        // Predeclare every SSA temp zero-initialized: branch-defined temps
        // used in merges then never trip -Wmaybe-uninitialized, and block
        // emission order no longer matters for declarations.
        // Fixed values defined by an Alloc are heap buffers (pointer
        // temps), not stack arrays.
        let alloc_fixed: std::collections::HashSet<u32> = ir
            .blocks
            .iter()
            .flat_map(|b| &b.ops)
            .filter_map(|ins| match (&ins.op, ins.res) {
                (Op::Alloc { ty, .. }, Some(r)) if matches!(self.ctx.types[ty.0 as usize], TypeInfo::Fixed { .. }) => Some(r.0),
                _ => None,
            })
            .collect();
        for (vi, ty) in ir.vals.iter().enumerate() {
            if let TypeInfo::Fixed { len, elem } = self.ctx.types[ty.0 as usize].clone() {
                if alloc_fixed.contains(&(vi as u32)) {
                    self.line(&format!("{}* t{} = NULL;", self.cty(elem), vi));
                    if !self.used.get(vi).copied().unwrap_or(false) {
                        self.line(&format!("(void)t{};", vi));
                    }
                    continue;
                }
                self.line(&format!("{} t{}[{}] = {{0}};", self.cty(elem), vi, len));
                if !self.used.get(vi).copied().unwrap_or(false) {
                    self.line(&format!("(void)t{};", vi));
                }
                continue;
            }
            self.line(&format!("{} t{} = {{0}};", self.cty(*ty), vi));
            if !self.used.get(vi).copied().unwrap_or(false) {
                self.line(&format!("(void)t{};", vi));
            }
        }
        // labels only for targeted blocks
        let mut targeted = vec![false; ir.blocks.len()];
        for b in &ir.blocks {
            if let Some(t) = &b.term {
                match t {
                    Term::Jmp(x) => targeted[*x] = true,
                    Term::Br { t: tt, f: ff, .. } => {
                        targeted[*tt] = true;
                        targeted[*ff] = true;
                    }
                    Term::JumpTable { targets, default, .. } => {
                        for t in targets {
                            targeted[*t] = true;
                        }
                        targeted[*default] = true;
                    }
                    Term::Ret(_) => {}
                }
            }
        }
        // Emit blocks in reverse postorder so SSA temps are declared before
        // use (merge blocks are created before nested branch blocks).
        let mut order: Vec<usize>;
        {
            let n = ir.blocks.len();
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
                if let Some(t) = &ir.blocks[b].term {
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
        }
        for &bi in &order {
            let blk = &ir.blocks[bi];
            if targeted[bi] {
                self.line(&format!("L{}:", bi));
            }
            for ins in &blk.ops {
                self.emit_ins(e, ir, ins);
            }
            match &blk.term {
                Some(Term::JumpTable { scrut, base, targets, default }) => {
                    self.line(&format!("switch ((uint64_t)t{} - ({}ull)) {{", scrut.0, base));
                    for (i, t) in targets.iter().enumerate() {
                        self.line(&format!("case {}: goto L{};", i, t));
                    }
                    self.line(&format!("default: goto L{};", default));
                    self.line("}");
                }
                Some(Term::Jmp(x)) => self.line(&format!("goto L{};", x)),
                Some(Term::Br { cond, t, f }) => {
                    self.line(&format!("if (t{}) goto L{};", cond.0, t));
                    self.line(&format!("goto L{};", f));
                }
                Some(Term::Ret(v)) => {
                    if e.ret == unit_ty() {
                        self.line("return;");
                    } else if *v == NO_VAL {
                        let ct = self.cty(e.ret);
                        match &self.ctx.types[e.ret.0 as usize] {
                            TypeInfo::Scalar(_) => self.line(&format!("return ({} )0;", ct)),
                            _ => {
                                self.line(&format!("{} _rz = {{0}};", ct));
                                self.line("return _rz;");
                            }
                        }
                    } else {
                        let _ = v;
                        self.line(&format!("return t{};", v.0));
                    }
                }
                None => self.line("return;"),
            }
        }
        self.line("}");
    }
    fn fresh_scratch(&mut self) -> String {
        self.scratch += 1;
        format!("sc{}", self.scratch)
    }
    fn mask_of(&self, bits: u32) -> String {
        if bits >= 64 {
            "~0ull".to_string()
        } else {
            format!("0x{:x}ull", (1u64 << bits) - 1)
        }
    }
    fn lo_hi(&self, si: &ScalarInfo) -> (String, String) {
        if si.signed {
            if si.bits >= 64 {
                ("INT64_MIN".to_string(), "INT64_MAX".to_string())
            } else {
                (format!("{}", -(1i64 << (si.bits - 1))), format!("{}", (1i64 << (si.bits - 1)) - 1))
            }
        } else {
            ("0".to_string(), self.mask_of(si.bits))
        }
    }
    fn val_ty(&self, ir: &IrFn, v: ValId) -> TypeId {
        ir.vals.get(v.0 as usize).copied().unwrap_or(unit_ty())
    }
    fn dom_u(&self, v: ValId) -> String {
        format!("(uint64_t)t{}", v.0)
    }
    fn dom_i(&self, v: ValId) -> String {
        format!("(int64_t)t{}", v.0)
    }
    fn alu_expr(&self, _ir: &IrFn, op: AluOp, a: ValId, b: ValId, ty: TypeId) -> String {
        let si = scalar_of(self.ctx, ty).unwrap_or(ScalarInfo::int(64, false));
        let ct = self.cty(ty);
        let (au, bu) = (self.dom_u(a), self.dom_u(b));
        if si.float {
            let sym = match op { AluOp::Add => "+", AluOp::Sub => "-", AluOp::Mul => "*", _ => "/" };
            return format!("t{} {} t{}", a.0, sym, b.0);
        }
        let (lo, hi) = self.lo_hi(&si);
        let mx = self.mask_of(si.bits);
        match op {
            AluOp::AddW => format!("({})({} + {})", ct, au, bu),
            AluOp::SubW => format!("({})({} - {})", ct, au, bu),
            AluOp::MulW => format!("({})({} * {})", ct, au, bu),
            AluOp::AddS => if si.signed { format!("({})larp_add_sat_i({}, {}, {}, {})", ct, self.dom_i(a), self.dom_i(b), lo, hi) } else { format!("({})larp_add_sat_u({}, {}, {})", ct, au, bu, mx) },
            AluOp::SubS => if si.signed { format!("({})larp_sub_sat_i({}, {}, {}, {})", ct, self.dom_i(a), self.dom_i(b), lo, hi) } else { format!("({})larp_sub_sat_u({}, {}, {})", ct, au, bu, mx) },
            AluOp::MulS => if si.signed { format!("({})larp_mul_sat_i({}, {}, {}, {})", ct, self.dom_i(a), self.dom_i(b), lo, hi) } else { format!("({})larp_mul_sat_u({}, {}, {})", ct, au, bu, mx) },
            AluOp::Add => if si.signed { format!("({})larp_add_trap_i({}, {}, {}, {})", ct, self.dom_i(a), self.dom_i(b), lo, hi) } else { format!("({})larp_add_trap_u({}, {}, {})", ct, au, bu, mx) },
            AluOp::Sub => if si.signed { format!("({})larp_sub_trap_i({}, {}, {}, {})", ct, self.dom_i(a), self.dom_i(b), lo, hi) } else { format!("({})larp_sub_trap_u({}, {}, {})", ct, au, bu, mx) },
            AluOp::Mul => if si.signed { format!("({})larp_mul_trap_i({}, {}, {}, {})", ct, self.dom_i(a), self.dom_i(b), lo, hi) } else { format!("({})larp_mul_trap_u({}, {}, {})", ct, au, bu, mx) },
            AluOp::Div => if si.signed { format!("({})larp_div_i({}, {}, {})", ct, self.dom_i(a), self.dom_i(b), lo) } else { format!("({})larp_div_u({}, {})", ct, au, bu) },
            AluOp::Shl => format!("({})({} << ({} & 63ull))", ct, au, bu),
            AluOp::Lsr => format!("({})({} >> ({} & 63ull))", ct, au, bu),
            AluOp::Asr => format!("({})((int64_t)t{} >> ({} & 63ull))", ct, a.0, bu),
            AluOp::And => format!("({})({} & {})", ct, au, bu),
            AluOp::Or => format!("({})({} | {})", ct, au, bu),
            AluOp::Xor => format!("({})({} ^ {})", ct, au, bu),
        }
    }
    fn cmp_expr(&self, ir: &IrFn, op: CmpOp, a: ValId, b: ValId) -> String {
        let ty = self.val_ty(ir, a);
        let si = scalar_of(self.ctx, ty);
        let sym = match op { CmpOp::Lt => "<", CmpOp::Gt => ">", CmpOp::Le => "<=", CmpOp::Ge => ">=", CmpOp::Eq => "==", CmpOp::Ne => "!=" };
        match si {
            Some(s) if s.float => format!("t{} {} t{}", a.0, sym, b.0),
            Some(s) if s.signed => format!("{} {} {}", self.dom_i(a), sym, self.dom_i(b)),
            _ => format!("{} {} {}", self.dom_u(a), sym, self.dom_u(b)),
        }
    }
    fn cast_expr(&self, ir: &IrFn, a: ValId, to: TypeId) -> String {
        let from = self.val_ty(ir, a);
        let sf = scalar_of(self.ctx, from);
        let st = scalar_of(self.ctx, to);
        let e = format!("t{}", a.0);
        match (sf, st) {
            (Some(f), Some(t)) => {
                if t.ptr {
                    format!("(void*){}", e)
                } else if t.float {
                    if f.float {
                        format!("({}){}", self.cty(to), e)
                    } else if f.signed {
                        format!("({})(int64_t){}", self.cty(to), e)
                    } else {
                        format!("({})(uint64_t){}", self.cty(to), e)
                    }
                } else if !t.float
                    && !t.ptr
                    && t.wire.is_none()
                    && t.bits < 64
                    && !matches!(t.bits, 8 | 16 | 32 | 64)
                {
                    // Packed odd-width target: the storage type is
                    // wider than the value width, so a plain C cast
                    // leaves high bits set (e.g. `(as x u9)` could
                    // hold 799). Mask / sign-extend to the true width
                    // to match the native backends' truncation.
                    let src64 = if f.float || !f.signed {
                        format!("(uint64_t){}", e)
                    } else {
                        format!("(uint64_t)(int64_t){}", e)
                    };
                    if t.signed {
                        format!("({})larp_sext({}, {})", self.cty(to), src64, t.bits)
                    } else {
                        format!(
                            "({})({} & {}ull)",
                            self.cty(to),
                            src64,
                            (1u64 << t.bits) - 1
                        )
                    }
                } else if f.float {
                    format!("({}){}", self.cty(to), e)
                } else if f.signed {
                    format!("({})(int64_t){}", self.cty(to), e)
                } else {
                    format!("({})(uint64_t){}", self.cty(to), e)
                }
            }
            _ => format!("({}){}", self.cty(to), e),
        }
    }
    fn field_load_lines(&mut self, dst: &str, obj_expr: &str, sty: TypeId, fidx: u32) {
        let st = struct_info(self.ctx, sty).unwrap().clone();
        let f = &st.fields[fidx as usize];
        let ct = self.cty(f.ty);
        let off = (f.bit_off / 8) as usize;
        if let Some(si) = scalar_of(self.ctx, f.ty) {
            if let Some(w) = si.wire {
                let asm = wire_asm(obj_expr, off, si.bits, w);
                self.line(&format!("{} = ({} )({});", dst, ct, asm));
                return;
            }
            if si.float {
                self.line(&format!("memcpy(&{}, &{}._b[{}], sizeof({}));", dst, obj_expr, off, dst));
                return;
            }
            if si.signed {
                self.line(&format!("{} = ({})larp_sext(larp_get_bits({}._b, {}ull, {}), {});", dst, ct, obj_expr, f.bit_off, f.bits, f.bits));
            } else {
                self.line(&format!("{} = ({})larp_get_bits({}._b, {}ull, {});", dst, ct, obj_expr, f.bit_off, f.bits));
            }
            return;
        }
        let sz = type_size(self.ctx, f.ty);
        self.line(&format!("memcpy(&{}, &{}._b[{}], {});", dst, obj_expr, off, sz));
    }
    fn field_store_lines(&mut self, obj_expr: &str, sty: TypeId, fidx: u32, val_expr: &str) {
        let st = struct_info(self.ctx, sty).unwrap().clone();
        let f = &st.fields[fidx as usize];
        let off = (f.bit_off / 8) as usize;
        if let Some(si) = scalar_of(self.ctx, f.ty) {
            if let Some(w) = si.wire {
                for line in wire_store_lines(obj_expr, off, si.bits, w, val_expr) {
                    self.line(&line);
                }
                return;
            }
            if si.float || si.ptr {
                self.line(&format!("memcpy(&{}._b[{}], &({}), sizeof({}));", obj_expr, off, val_expr, val_expr));
                return;
            }
            self.line(&format!("larp_put_bits({}._b, {}ull, {}, (uint64_t)({}));", obj_expr, f.bit_off, f.bits, val_expr));
            return;
        }
        let sz = type_size(self.ctx, f.ty);
        self.line(&format!("memcpy(&{}._b[{}], &({}), {});", obj_expr, off, val_expr, sz));
    }
    fn col_ld_expr(&self, base_t: &str, col: Col, ci: usize, idx_t: &str) -> String {
        match col {
            Col::Packed(bits, signed) => {
                if matches!(bits, 8 | 16 | 32 | 64) {
                    // Byte-aligned column: elements never straddle a
                    // word, so a direct typed access is exact.
                    let ty = match (bits, signed) {
                        (8, true) => "int8_t",
                        (8, false) => "uint8_t",
                        (16, true) => "int16_t",
                        (16, false) => "uint16_t",
                        (32, true) => "int32_t",
                        (32, false) => "uint32_t",
                        (64, true) => "int64_t",
                        _ => "uint64_t",
                    };
                    return format!("(({ty}*){}.c{})[{}]", base_t, ci, idx_t);
                }
                let e = format!("larp_get_bits_w({}.c{}, (uint64_t){} * {}ull, {})", base_t, ci, idx_t, bits, bits);
                if signed {
                    format!("larp_sext({}, {})", e, bits)
                } else {
                    e
                }
            }
            Col::Slot(bits, signed) => {
                let e = format!("{}.c{}[{}]", base_t, ci, idx_t);
                if signed {
                    format!("larp_sext({}, {})", e, bits)
                } else {
                    e
                }
            }
            _ => format!("{}.c{}[{}]", base_t, ci, idx_t),
        }
    }
    fn emit_ins(&mut self, e: &FnInfo, ir: &IrFn, ins: &Ins) {
        let tn = |v: ValId| format!("t{}", v.0);
        let res_decl = |_em: &Emitter, _ir: &IrFn, ins: &Ins| -> Option<String> {
            ins.res.map(|r| format!("t{}", r.0))
        };
        let _ = e;
        match &ins.op {
            Op::RodataAddr { name, byte_off } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    let nm = format!("larp_{}", sanitize(name));
                    if *byte_off > 0 {
                        self.line(&format!("{} = (uint64_t)(const void*){} + {}ull;", d, nm, byte_off));
                    } else {
                        self.line(&format!("{} = (uint64_t)(const void*){};", d, nm));
                    }
                }
            }
            Op::RodataSlice { name, byte_off, len_elems } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    let rty = self.val_ty(ir, ins.res.unwrap());
                    let elem = match &self.ctx.types[rty.0 as usize] {
                        TypeInfo::Slice { elem } => *elem,
                        _ => unit_ty(),
                    };
                    let et = self.cty(elem);
                    let nm = format!("larp_{}", sanitize(name));
                    self.line(&format!("{} = ({} ){{ ({}*)((const uint8_t*)(const void*){} + {}ull), {}ull }};", d, self.cty(rty), et, nm, byte_off, len_elems));
                }
            }
            Op::ConstI(v) => {
                if let Some(d) = res_decl(self, ir, ins) {
                    let ty = self.val_ty(ir, ins.res.unwrap());
                    let float = scalar_of(self.ctx, ty).map_or(false, |s| s.float);
                    let lit = if float { format!("({}){}", self.cty(ty), v) } else { format!("({}){}", self.cty(ty), v) };
                    self.line(&format!("{} = {};", d, lit));
                }
            }
            Op::ConstF(v) => {
                if let Some(d) = res_decl(self, ir, ins) {
                    let ty = self.val_ty(ir, ins.res.unwrap());
                    let is32 = scalar_of(self.ctx, ty).map_or(false, |s| s.bits == 32);
                    self.line(&format!("{} = {};", d, self.float_lit(*v, is32)));
                }
            }
            Op::ConstBool(b) => {
                if let Some(d) = res_decl(self, ir, ins) {
                    self.line(&format!("{} = {};", d, if *b { 1 } else { 0 }));
                }
            }
            Op::Copy(a) => {
                if let Some(d) = res_decl(self, ir, ins) {
                    let aty = self.val_ty(ir, *a);
                    if matches!(self.ctx.types[aty.0 as usize], TypeInfo::Fixed { .. }) {
                        self.line(&format!("memcpy({}, {}, sizeof({}));", d, tn(*a), d));
                    } else {
                        self.line(&format!("{} = {};", d, tn(*a)));
                    }
                }
            }
            Op::Load(slot) => {
                let si = &ir.slots[*slot as usize];
                let nm = self.slot_name(*slot as usize, si);
                if let Some(d) = res_decl(self, ir, ins) {
                    if matches!(self.ctx.types[si.ty.0 as usize], TypeInfo::Fixed { .. }) {
                        self.line(&format!("memcpy({}, {}, sizeof({}));", d, nm, d));
                    } else if si.mode == Mode::Mut {
                        self.line(&format!("{} = (*{});", d, nm));
                    } else {
                        self.line(&format!("{} = {};", d, nm));
                    }
                }
            }
            Op::Store(slot, a) => {
                let si = &ir.slots[*slot as usize];
                let nm = self.slot_name(*slot as usize, si);
                if matches!(self.ctx.types[si.ty.0 as usize], TypeInfo::Fixed { .. }) {
                    self.line(&format!("memcpy({}, {}, sizeof({}));", nm, tn(*a), nm));
                } else if si.mode == Mode::Mut {
                    self.line(&format!("*{} = {};", nm, tn(*a)));
                } else {
                    self.line(&format!("{} = {};", nm, tn(*a)));
                }
            }
            Op::Alu { op, a, b } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    let ty = self.val_ty(ir, ins.res.unwrap());
                    self.line(&format!("{} = {};", d, self.alu_expr(ir, *op, *a, *b, ty)));
                }
            }
            Op::Cmp { op, a, b } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    self.line(&format!("{} = ({});", d, self.cmp_expr(ir, *op, *a, *b)));
                }
            }
            Op::Sel { c, a, b } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    self.line(&format!("{} = {} ? {} : {};", d, tn(*c), tn(*a), tn(*b)));
                }
            }
            Op::Cast { a, to } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    self.line(&format!("{} = {};", d, self.cast_expr(ir, *a, *to)));
                }
            }
            Op::Call { target, args } => {
                let callee = &self.module.entries[*target as usize];
                let cname = self.fn_name(callee);
                let mut astrs: Vec<String> = Vec::new();
                for (param, av) in callee.params.iter().zip(args.iter()) {
                    if param.mode == Mode::Mut {
                        let bt = match &self.ctx.types[param.ty.0 as usize] {
                            TypeInfo::Fixed { elem, .. } => self.cty(*elem),
                            _ => self.cty(param.ty),
                        };
                        astrs.push(format!("(({bt}*)t{})", av.0));
                    } else {
                        astrs.push(format!("t{}", av.0));
                    }
                }
                let call = format!("{}({})", cname, astrs.join(", "));
                if callee.ret == unit_ty() {
                    self.line(&format!("{};", call));
                } else if let Some(d) = res_decl(self, ir, ins) {
                    self.line(&format!("{} = {};", d, call));
                }
            }
            Op::FieldLd { obj, field } => {
                if let Some(r) = ins.res {
                    let dst = format!("t{}", r.0);
                    let sty = self.val_ty(ir, *obj);
                    self.field_load_lines(&dst, &tn(*obj), sty, *field);
                }
            }
            Op::BitLd { obj, bit_off, bits, ty } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    let si = scalar_of(self.ctx, *ty).unwrap_or(ScalarInfo::int(64, false));
                    let e = format!("larp_get_bits({}._b, {}ull, {})", tn(*obj), bit_off, bits);
                    if si.signed {
                        self.line(&format!("{} = ({})larp_sext({}, {});", d, self.cty(*ty), e, bits));
                    } else {
                        self.line(&format!("{} = ({} )({});", d, self.cty(*ty), e));
                    }
                }
            }
            Op::FieldSt { obj, field, val } => {
                if let Some(r) = ins.res {
                    let sty = self.val_ty(ir, *obj);
                    let dst = format!("t{}", r.0);
                    self.line(&format!("{} = {};", dst, tn(*obj)));
                    self.field_store_lines(&dst, sty, *field, &tn(*val));
                }
            }
            Op::BitSt { obj, bit_off, bits, val, ty: _ } => {
                if let Some(r) = ins.res {
                    let dst = format!("t{}", r.0);
                    self.line(&format!("{} = {};", dst, tn(*obj)));
                    self.line(&format!("larp_put_bits({}._b, {}ull, {}, (uint64_t){});", dst, bit_off, bits, tn(*val)));
                }
            }
            Op::ColLd { base, idx, len, col } => {
                if let Some(l) = len {
                    self.line(&format!("if ((uint64_t)t{} >= (uint64_t)t{}) larp_trap_bounds();", idx.0, l.0));
                }
                if let Some(r) = ins.res {
                    let bty = self.val_ty(ir, *base);
                    if let TypeInfo::Soa { elem, tight, .. } = self.ctx.types[bty.0 as usize].clone() {
                        let cols = soa_columns(self.ctx, elem, tight);
                        let e = self.col_ld_expr(&tn(*base), cols[*col as usize], *col as usize, &tn(*idx));
                        self.line(&format!("t{} = ({} )({});", r.0, self.cty(self.val_ty(ir, r)), e));
                    }
                }
            }
            Op::ColSt { base, idx, len, col, val } => {
                if let Some(l) = len {
                    self.line(&format!("if ((uint64_t)t{} >= (uint64_t)t{}) larp_trap_bounds();", idx.0, l.0));
                }
                let bty = self.val_ty(ir, *base);
                if let TypeInfo::Soa { elem, tight, .. } = self.ctx.types[bty.0 as usize].clone() {
                    let cols = soa_columns(self.ctx, elem, tight);
                    let fty = self.val_ty(ir, *val);
                    let bits = match self.ctx.types[fty.0 as usize] {
                        TypeInfo::Scalar(si) => si.bits,
                        _ => 64,
                    };
                    self.col_st_lines(&tn(*base), *col as usize, cols[*col as usize], &tn(*idx), &tn(*val), bits);
                }
            }
            Op::IndexLd { base, idx, len } => {
                if let Some(l) = len {
                    self.line(&format!("if ((uint64_t)t{} >= (uint64_t)t{}) larp_trap_bounds();", idx.0, l.0));
                }
                let bty = self.val_ty(ir, *base);
                if let TypeInfo::Soa { elem, tight, .. } = self.ctx.types[bty.0 as usize].clone() {
                    let r = ins.res.unwrap();
                    let dst = format!("t{}", r.0);
                    let base_t = tn(*base);
                    let idx_t = tn(*idx);
                    match self.ctx.types[elem.0 as usize].clone() {
                        TypeInfo::Scalar(si) => {
                            let col = col_kind(&si, tight);
                            let e = self.col_ld_expr(&base_t, col, 0, &idx_t);
                            self.line(&format!("{} = ({} )({});", dst, self.cty(elem), e));
                        }
                        TypeInfo::Struct(st) => {
                            self.line(&format!("memset(&{}, 0, sizeof({}));", dst, dst));
                            let cols = soa_columns(self.ctx, elem, tight);
                            let mut ci = 0;
                            for f in st.fields.iter().filter(|f| !f.pad) {
                                let fidx = st.fields.iter().position(|x| x.name == f.name).unwrap() as u32;
                                let e = self.col_ld_expr(&base_t, cols[ci], ci, &idx_t);
                                self.field_store_lines(&dst, elem, fidx, &e);
                                ci += 1;
                            }
                        }
                        _ => {}
                    }
                } else if let Some(r) = ins.res {
                    let dst = format!("t{}", r.0);
                    let ptr = self.base_ptr_ir(ir, *base);
                    let rty = self.val_ty(ir, r);
                    if matches!(self.ctx.types[rty.0 as usize], TypeInfo::Scalar(_) | TypeInfo::Unit) {
                        self.line(&format!("{} = {}[t{}];", dst, ptr, idx.0));
                    } else {
                        self.line(&format!("memcpy(&{}, &{}[t{}], sizeof({}));", dst, ptr, idx.0, dst));
                    }
                }
            }
            Op::IndexSt { base, idx, len, val } => {
                if let Some(l) = len {
                    self.line(&format!("if ((uint64_t)t{} >= (uint64_t)t{}) larp_trap_bounds();", idx.0, l.0));
                }
                let bty = self.val_ty(ir, *base);
                if let TypeInfo::Soa { elem, tight, .. } = self.ctx.types[bty.0 as usize].clone() {
                    let base_t = tn(*base);
                    let idx_t = tn(*idx);
                    let vt = tn(*val);
                    match self.ctx.types[elem.0 as usize].clone() {
                        TypeInfo::Scalar(si) => {
                            let col = col_kind(&si, tight);
                            self.col_st_lines(&base_t, 0, col, &idx_t, &vt, si.bits);
                        }
                        TypeInfo::Struct(st) => {
                            let cols = soa_columns(self.ctx, elem, tight);
                            let mut ci = 0;
                            for f in st.fields.iter().filter(|f| !f.pad) {
                                let fidx = st.fields.iter().position(|x| x.name == f.name).unwrap() as u32;
                                let sc = self.fresh_scratch();
                                self.line(&format!("{} {};", self.cty(f.ty), sc));
                                self.field_load_lines(&sc, &vt, elem, fidx);
                                self.col_st_lines(&base_t, ci, cols[ci], &idx_t, &sc, f.bits);
                                ci += 1;
                            }
                        }
                        _ => {}
                    }
                } else {
                    let ptr = self.base_ptr_ir(ir, *base);
                    self.line(&format!("{}[t{}] = {};", ptr, idx.0, tn(*val)));
                }
            }
            Op::MakeStruct { ty, vals } => {
                if let Some(r) = ins.res {
                    let dst = format!("t{}", r.0);
                    self.line(&format!("memset(&{}, 0, sizeof({}));", dst, dst));
                    let st = struct_info(self.ctx, *ty).unwrap().clone();
                    let mut vi = 0;
                    for f in st.fields.iter().filter(|f| !f.pad) {
                        let fidx = st.fields.iter().position(|x| x.name == f.name).unwrap() as u32;
                        self.field_store_lines(&dst, *ty, fidx, &tn(vals[vi]));
                        vi += 1;
                    }
                }
            }
            Op::MakeSum { ty: _, variant, payload } => {
                if let Some(r) = ins.res {
                    let dst = format!("t{}", r.0);
                    self.line(&format!("memset(&{}, 0, sizeof({}));", dst, dst));
                    self.line(&format!("{}.tag = {};", dst, variant));
                    if let Some(pv) = payload {
                        self.line(&format!("{}.v.v{} = {};", dst, variant, tn(*pv)));
                    }
                }
            }
            Op::Untag { sum } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    self.line(&format!("{} = (uint64_t){}.tag;", d, tn(*sum)));
                }
            }
            Op::Payload { sum, variant } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    self.line(&format!("{} = {}.v.v{};", d, tn(*sum), variant));
                }
            }
            Op::Len { base } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    let bt = self.val_ty(ir, *base);
                    let e = match &self.ctx.types[bt.0 as usize] {
                        TypeInfo::Slice { .. } => format!("{}.len", tn(*base)),
                        TypeInfo::Fixed { len, .. } => format!("{}ull", len),
                        _ => format!("{}.n", tn(*base)),
                    };
                    self.line(&format!("{} = {};", d, e));
                }
            }
            Op::Slice { base, off, len } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    let _bt = self.val_ty(ir, *base);
                    let mut ptr = self.base_ptr_ir(ir, *base);
                    if let Some(ov) = off {
                        // C pointer arithmetic scales by the element
                        // size itself; the offset is in elements.
                        ptr = format!("{} + {}", ptr, tn(*ov));
                    }
                    let sty = self.cty(self.val_ty(ir, ins.res.unwrap()));
                    self.line(&format!("{} = ({} ){{ {}, {} }};", d, sty, ptr, tn(*len)));
                }
            }
            Op::Alloc { ty, len } => {
                if let Some(r) = ins.res {
                    let dst = format!("t{}", r.0);
                    let lt = tn(*len);
                    if let TypeInfo::Fixed { elem, .. } = self.ctx.types[ty.0 as usize].clone() {
                        let et = self.cty(elem);
                        self.line(&format!("{} = ({et}*)calloc((uint64_t){} ? (uint64_t){} : 1, sizeof({et}));", dst, lt, lt));
                    } else {
                    self.line(&format!("memset(&{}, 0, sizeof({}));", dst, dst));
                    match self.ctx.types[ty.0 as usize].clone() {
                        TypeInfo::Soa { elem, tight, .. } => {
                            self.line(&format!("{}.n = (uint64_t){};", dst, lt));
                            let cols = soa_columns(self.ctx, elem, tight);
                            for (ci, c) in cols.iter().enumerate() {
                                match *c {
                                    Col::Packed(bits, _) => {
                                        let w = self.fresh_scratch();
                                        self.line(&format!("uint64_t {} = (((uint64_t){} * {}ull) + 63ull) / 64ull;", w, lt, bits));
                                        self.line(&format!("{}.c{} = (uint64_t*)calloc({} ? {} : 1, sizeof(uint64_t));", dst, ci, w, w));
                                    }
                                    Col::Slot(..) => {
                                        self.line(&format!("{}.c{} = (uint64_t*)calloc((uint64_t){} ? (uint64_t){} : 1, sizeof(uint64_t));", dst, ci, lt, lt));
                                    }
                                    Col::F32 => {
                                        self.line(&format!("{}.c{} = (float*)calloc((uint64_t){} ? (uint64_t){} : 1, sizeof(float));", dst, ci, lt, lt));
                                    }
                                    Col::F64 => {
                                        self.line(&format!("{}.c{} = (double*)calloc((uint64_t){} ? (uint64_t){} : 1, sizeof(double));", dst, ci, lt, lt));
                                    }
                                }
                            }
                        }
                        TypeInfo::Aos { elem, .. } => {
                            let et = self.cty(elem);
                            self.line(&format!("{}.n = (uint64_t){};", dst, lt));
                            self.line(&format!("{}.data = ({}*)calloc((uint64_t){} ? (uint64_t){} : 1, sizeof({}));", dst, et, lt, lt, et));
                        }
                        TypeInfo::Slice { .. } => {
                            self.line(&format!("{}.data = NULL;", dst));
                            self.line(&format!("{}.len = (uint64_t){};", dst, lt));
                        }
                        _ => {}
                    }
                    }
                }
            }
            Op::Addr { place } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    match place {
                        AddrPlace::Slot(s) => {
                            let si = &ir.slots[*s as usize];
                            let nm = self.slot_name(*s as usize, si);
                            let rty = self.val_ty(ir, ins.res.unwrap());
                            let slice_elem = match &self.ctx.types[rty.0 as usize] {
                                TypeInfo::Slice { elem } => Some(*elem),
                                _ => None,
                            };
                            if let Some(elem) = slice_elem {
                                // Slice header temp slot ([data, len] words):
                                // materialise the by-value slice struct.
                                let et = self.cty(elem);
                                self.line(&format!("{} = ({} ){{ ({}*)(uintptr_t){}[0], {}[1] }};", d, self.cty(rty), et, nm, nm));
                            } else if si.mode == Mode::Mut {
                                self.line(&format!("{} = (void*){};", d, nm));
                            } else {
                                self.line(&format!("{} = (void*)&{};", d, nm));
                            }
                        }
                        AddrPlace::Index { base, idx } => {
                            let _bt = self.val_ty(ir, *base);
                            let ptr = self.base_ptr_ir(ir, *base);
                            self.line(&format!("{} = (void*)&{}[{}];", d, ptr, tn(*idx)));
                        }
                        AddrPlace::Field { base, field } => {
                            let sty = self.val_ty(ir, *base);
                            let st = struct_info(self.ctx, sty).unwrap().clone();
                            let off = (st.fields[*field as usize].bit_off / 8) as usize;
                            self.line(&format!("{} = (void*)&{}._b[{}];", d, tn(*base), off));
                        }
                    }
                }
            }
            Op::Bswap { a, .. } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    self.line(&format!("{} = {};", d, tn(*a)));
                }
            }
            Op::Syscall { nr, args } => {
                if let Some(d) = res_decl(self, ir, ins) {
                    let mut call = format!("syscall((long){}", tn(*nr));
                    for a in args {
                        call.push_str(&format!(", (long){}", tn(*a)));
                    }
                    call.push(')');
                    self.line(&format!("{} = (int64_t){};", d, call));
                }
            }
            Op::Trap => {
                self.line("larp_trap_overflow();");
            }
            Op::Fence => {
                self.line("__sync_synchronize();");
            }
        }
        // unused / unit temps: keep -Wunused-variable quiet
        if let Some(r) = ins.res {
            let is_used = (r.0 as usize) < self.used.len() && self.used[r.0 as usize];
            if !is_used || self.val_ty(ir, r) == unit_ty() {
                self.line(&format!("(void)t{};", r.0));
            }
        }
    }
    fn base_ptr_expr(&self, ty: TypeId, tname: &str) -> String {
        match &self.ctx.types[ty.0 as usize] {
            TypeInfo::Slice { .. } | TypeInfo::Aos { .. } => format!("{}.data", tname),
            _ => tname.to_string(),
        }
    }
    /// Base pointer for IndexLd/IndexSt/Slice: a Fixed value produced by
    /// `Load(slot)` is an alias of the slot storage (mirrors the native
    /// ptrval model); writing through the temp copy would lose updates.
    fn base_ptr_ir(&self, ir: &IrFn, base: crate::ir::ValId) -> String {
        let bty = self.val_ty(ir, base);
        let tname = format!("t{}", base.0);
        if matches!(self.ctx.types[bty.0 as usize], TypeInfo::Fixed { .. }) {
            for b in &ir.blocks {
                for ins in &b.ops {
                    if ins.res == Some(base) {
                        if let Op::Load(slot) = &ins.op {
                            return self.slot_name(*slot as usize, &ir.slots[*slot as usize]);
                        }
                    }
                }
            }
        }
        self.base_ptr_expr(bty, &tname)
    }
    fn col_st_lines(&mut self, base_t: &str, ci: usize, col: Col, idx_t: &str, val_expr: &str, bits: u32) {
        match col {
            Col::Packed(b, _) => {
                if matches!(b, 8 | 16 | 32 | 64) {
                    // Byte-aligned column: elements never straddle a
                    // word, so a direct typed store is exact.
                    let ty = match b {
                        8 => "uint8_t",
                        16 => "uint16_t",
                        32 => "uint32_t",
                        _ => "uint64_t",
                    };
                    self.line(&format!("(({ty}*){}.c{})[{}] = ({ty})({});", base_t, ci, idx_t, val_expr));
                } else {
                    self.line(&format!("larp_put_bits_w({}.c{}, (uint64_t){} * {}ull, {}, (uint64_t)({}));", base_t, ci, idx_t, b, b, val_expr));
                }
            }
            Col::Slot(..) => {
                self.line(&format!("{}.c{}[{}] = (uint64_t)({}) & {};", base_t, ci, idx_t, val_expr, self.mask_of(bits)));
            }
            Col::F32 | Col::F64 => {
                self.line(&format!("{}.c{}[{}] = {};", base_t, ci, idx_t, val_expr));
            }
        }
    }
    fn main_gen(&mut self) {
        self.line("int main(void) {");
        for c in &self.module.checks {
            let e = &self.module.entries[*c as usize];
            self.line(&format!("if (!{}()) return 1;", self.fn_name(e)));
        }
        if let Some(m) = self.module.entries.iter().find(|e| self.ctx.sym_name(e.name) == "main") {
            let nm = self.fn_name(m);
            if m.ret == unit_ty() {
                self.line(&format!("{}();", nm));
            } else if scalar_of(self.ctx, m.ret).is_some() {
                self.line(&format!("return (int){}();", nm));
            } else {
                self.line(&format!("{}();", nm));
            }
        }
        self.line("return 0;");
        self.line("}");
    }
}

fn sext_val(x: u64, bits: u32) -> i64 {
    if bits >= 64 {
        x as i64
    } else {
        let m = 1u64 << (bits - 1);
        let v = x & ((1u64 << bits) - 1);
        ((v ^ m).wrapping_sub(m)) as i64
    }
}
fn wire_asm(obj_expr: &str, byte_off: usize, bits: u32, w: Endian) -> String {
    let nb = (bits / 8) as usize;
    let mut terms: Vec<String> = Vec::new();
    for j in 0..nb {
        let shift = match w {
            Endian::Le => (j * 8) as u32,
            Endian::Be => ((nb - 1 - j) * 8) as u32,
        };
        if shift == 0 {
            terms.push(format!("(uint64_t){}._b[{}]", obj_expr, byte_off + j));
        } else {
            terms.push(format!("((uint64_t){}._b[{}] << {})", obj_expr, byte_off + j, shift));
        }
    }
    terms.join(" | ")
}
fn wire_store_lines(obj_expr: &str, byte_off: usize, bits: u32, w: Endian, val_expr: &str) -> Vec<String> {
    let nb = (bits / 8) as usize;
    let mut out = Vec::new();
    for j in 0..nb {
        let shift = match w {
            Endian::Le => (j * 8) as u32,
            Endian::Be => ((nb - 1 - j) * 8) as u32,
        };
        out.push(format!("{}._b[{}] = (uint8_t)(((uint64_t)({}) >> {}) & 0xffull);", obj_expr, byte_off + j, val_expr, shift));
    }
    out
}
