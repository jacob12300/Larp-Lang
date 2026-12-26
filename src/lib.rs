//! LARP M0: `.lrp` reader + Stage-0 (W7-capability) evaluator + CLI.
//! One flat-arena `Ctx`, `Copy` `u32` ids everywhere, zero dependencies.
pub mod a64;
pub mod agent;
pub mod check;
pub mod elf;
pub mod emit_c;
pub mod eval;
pub mod ir;
pub mod live;
pub mod macho;
pub mod opt;
pub mod pe;
pub mod regalloc;
pub mod sexpr;
pub mod x64;

use eval::{Env, MacroDef, Val};
use sexpr::{SNode, SexpKind};

macro_rules! id {
    ($n:ident) => {
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub struct $n(pub u32);
    };
}
id!(SpanId);
id!(SexpId);
id!(SymId);
id!(ValId);
id!(EnvId);
id!(TypeId);
pub const NO_TYPE: TypeId = TypeId(u32::MAX);
pub const NO_SPAN: SpanId = SpanId(u32::MAX);

#[derive(Clone, Copy)]
pub struct Span {
    pub file: u32,
    pub start: u32,
    pub end: u32,
    pub parent: SpanId,
}
pub struct FileSrc {
    pub name: String,
    pub src: String,
}

/// Hard preemptive budget: `steps` ticks per eval, `allocs` pool cells, `depth` recursion.
#[derive(Clone, Copy, Debug)]
pub struct Fuel {
    pub steps: u32,
    pub max_allocs: u32,
    pub allocs: u32,
    pub depth: u32,
    pub max_depth: u32,
}
impl Default for Fuel {
    fn default() -> Self {
        Fuel { steps: 1_000_000, max_allocs: 1_000_000, allocs: 0, depth: 0, max_depth: 512 }
    }
}

/// One-line pipe-delimited error: `ERR|E0xx|<file>:<line>:<col>|<rule>|<msg>`.
/// Macro-expansion provenance (def/call spans + parent chain) is `+`-joined
/// onto the location field so both spans stay on the single line.
#[derive(Debug)]
pub struct Err {
    pub code: &'static str,
    pub span: SpanId,
    pub rule: &'static str,
    pub msg: String,
    pub def_span: SpanId,
    pub call_span: SpanId,
}
pub type LResult<T> = Result<T, Err>;
impl Err {
    pub fn new(code: &'static str, span: SpanId, rule: &'static str, msg: impl Into<String>) -> Self {
        Err { code, span, rule, msg: msg.into(), def_span: NO_SPAN, call_span: NO_SPAN }
    }
    pub fn line(&self, ctx: &Ctx) -> String {
        let mut ids: Vec<u32> = Vec::new();
        let push = |id: SpanId, ids: &mut Vec<u32>| {
            if id != NO_SPAN && !ids.contains(&id.0) {
                ids.push(id.0);
            }
        };
        push(self.span, &mut ids);
        let mut cur = self.span;
        for _ in 0..1024 {
            if cur == NO_SPAN {
                break;
            }
            cur = ctx.spans.get(cur.0 as usize).map(|s| s.parent).unwrap_or(NO_SPAN);
            push(cur, &mut ids);
        }
        push(self.def_span, &mut ids);
        push(self.call_span, &mut ids);
        let loc = ids.iter().map(|i| ctx.loc(SpanId(*i))).collect::<Vec<_>>().join("+");
        let msg: String = self.msg.chars().map(|c| if c == '|' || c == '\n' || c == '\r' { ' ' } else { c }).collect();
        format!("ERR|{}|{}|{}|{}", self.code, loc, self.rule, msg)
    }
}

pub struct Ctx {
    pub files: Vec<FileSrc>,
    pub spans: Vec<Span>,
    pub sexps: Vec<SNode>,
    pub syms: Vec<String>,
    pub vals: Vec<Val>,
    pub envs: Vec<Env>,
    pub cells: Vec<ValId>,
    pub macros: Vec<MacroDef>,
    pub fuel_cur: Fuel,
    pub in_fuel: bool,
    /// (call-site span, macro-def span) while a macro body is being evaluated.
    pub cur_call: Option<(SpanId, SpanId)>,
    pub types: Vec<check::TypeInfo>,
}
pub const NIL_VAL: ValId = ValId(0);

impl Ctx {
    pub fn new() -> Self {
        Ctx {
            files: Vec::new(),
            spans: Vec::new(),
            sexps: Vec::new(),
            syms: Vec::new(),
            vals: vec![Val::Nil],
            envs: Vec::new(),
            cells: Vec::new(),
            macros: Vec::new(),
            fuel_cur: Fuel::default(),
            in_fuel: false,
            types: vec![check::TypeInfo::Unit],
            cur_call: None,
        }
    }
    pub fn intern(&mut self, s: &str) -> SymId {
        if let Some(i) = self.syms.iter().position(|x| x == s) {
            SymId(i as u32)
        } else {
            self.syms.push(s.to_string());
            SymId(self.syms.len() as u32 - 1)
        }
    }
    pub fn sym_name(&self, id: SymId) -> &str {
        &self.syms[id.0 as usize]
    }
    pub fn mk_span(&mut self, file: u32, start: u32, end: u32, parent: SpanId) -> SpanId {
        self.spans.push(Span { file, start, end, parent });
        SpanId(self.spans.len() as u32 - 1)
    }
    pub fn loc(&self, sp: SpanId) -> String {
        if sp == NO_SPAN {
            return "-:0:0".to_string();
        }
        let s = &self.spans[sp.0 as usize];
        let f = &self.files[s.file as usize];
        let bytes = f.src.as_bytes();
        let upto = (s.start as usize).min(bytes.len());
        let mut line = 1usize;
        let mut line_start = 0usize;
        for (i, &b) in bytes.iter().enumerate().take(upto) {
            if b == b'\n' {
                line += 1;
                line_start = i + 1;
            }
        }
        format!("{}:{}:{}", f.name, line, s.start as usize - line_start + 1)
    }
    pub fn alloc_sexp(&mut self, kind: SexpKind, span: SpanId) -> SexpId {
        self.fuel_cur.allocs += 1;
        self.sexps.push(SNode { kind, span });
        SexpId(self.sexps.len() as u32 - 1)
    }
    pub fn alloc_val(&mut self, v: Val) -> ValId {
        self.fuel_cur.allocs += 1;
        self.vals.push(v);
        ValId(self.vals.len() as u32 - 1)
    }
}
impl Default for Ctx {
    fn default() -> Self {
        Ctx::new()
    }
}
