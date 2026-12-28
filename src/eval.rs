//! Stage-0 W7-capability evaluator. Data values are `Syntax(SexpId)` into
//! the shared arena (so quasiquote keeps provenance); closures/cells/builtins
//! are the only other values. No ambient globals: the caller always passes
//! an explicitly constructed `EnvId`.
use crate::sexpr::{fmt as sexp_fmt, SexpKind};
use crate::*;

pub const NO_ENV: EnvId = EnvId(u32::MAX);

#[derive(Clone, Debug)]
pub enum Val {
    Nil,
    Bool(bool),
    Syntax(SexpId),
    Cons(ValId, ValId),
    Closure { params: SexpId, body: Vec<SexpId>, env: EnvId },
    Builtin(SymId),
    Cell(u32),
}
pub struct Env {
    pub vars: Vec<(SymId, ValId)>,
    pub parent: EnvId,
}
#[derive(Clone)]
pub struct MacroDef {
    pub name: SymId,
    pub params: SexpId,
    pub body: Vec<SexpId>,
    pub def_span: SpanId,
    pub env: EnvId,
}

/// Pluggable interception: counts primitive/`if` hits and may override a
/// symbol's value (e.g. `+`) without touching the AST.
#[derive(Default)]
pub struct Handler {
    pub counts: Vec<(String, u32)>,
    pub overrides: Vec<(String, ValId)>,
}
impl Handler {
    pub fn new() -> Self {
        Handler { counts: Vec::new(), overrides: Vec::new() }
    }
    pub fn n(&self, name: &str) -> u32 {
        self.counts.iter().find(|(s, _)| s == name).map(|(_, c)| *c).unwrap_or(0)
    }
    fn bump(&mut self, name: &str) {
        if let Some(e) = self.counts.iter_mut().find(|(s, _)| s == name) {
            e.1 += 1;
        } else {
            self.counts.push((name.to_string(), 1));
        }
    }
    fn find(&self, name: &str) -> Option<ValId> {
        self.overrides.iter().find(|(s, _)| s == name).map(|(_, v)| *v)
    }
}

pub fn empty_env(ctx: &mut Ctx) -> EnvId {
    new_env(ctx, NO_ENV)
}
pub fn new_env(ctx: &mut Ctx, parent: EnvId) -> EnvId {
    ctx.fuel_cur.allocs += 1;
    ctx.envs.push(Env { vars: Vec::new(), parent });
    EnvId(ctx.envs.len() as u32 - 1)
}
pub fn std_env(ctx: &mut Ctx) -> EnvId {
    let e = new_env(ctx, NO_ENV);
    for name in ["+", "-", "*", "/", "<", ">", "=", "cons", "car", "cdr", "list", "append",
                 "empty?", "symbol?", "list?", "eq?", "cell", "read", "swap", "error", "fields", "field-info"] {
        let s = ctx.intern(name);
        let v = ctx.alloc_val(Val::Builtin(s));
        bind(ctx, e, s, v);
    }
    e
}
fn lookup(ctx: &Ctx, mut env: EnvId, sym: SymId) -> Option<ValId> {
    while env != NO_ENV {
        let e = &ctx.envs[env.0 as usize];
        for (s, v) in e.vars.iter().rev() {
            if *s == sym {
                return Some(*v);
            }
        }
        env = e.parent;
    }
    None
}
fn bind(ctx: &mut Ctx, env: EnvId, sym: SymId, val: ValId) {
    let vars = &mut ctx.envs[env.0 as usize].vars;
    if let Some(slot) = vars.iter_mut().find(|(s, _)| *s == sym) {
        slot.1 = val;
    } else {
        vars.push((sym, val));
    }
}

fn begin_fuel(ctx: &mut Ctx, fuel: &mut Fuel) -> bool {
    if ctx.in_fuel {
        false
    } else {
        ctx.fuel_cur = *fuel;
        ctx.fuel_cur.depth = 0;
        ctx.fuel_cur.allocs = 0;
        ctx.in_fuel = true;
        true
    }
}
fn end_fuel(ctx: &mut Ctx, fuel: &mut Fuel, outer: bool) {
    if outer {
        *fuel = ctx.fuel_cur;
        ctx.in_fuel = false;
    }
}
fn tick(ctx: &mut Ctx, span: SpanId) -> LResult<()> {
    let f = &mut ctx.fuel_cur;
    if f.allocs > f.max_allocs {
        return Err(Err::new("E202", span, "fuel-allocs", "allocation budget exhausted"));
    }
    if f.steps == 0 {
        return Err(Err::new("E201", span, "fuel-steps", "step budget exhausted"));
    }
    f.steps -= 1;
    Ok(())
}
fn bad_form(span: SpanId, msg: &str) -> Err {
    Err::new("E104", span, "bad-form", msg.to_string())
}

pub fn eval(ctx: &mut Ctx, expr: SexpId, env: EnvId, mut handler: Option<&mut Handler>, fuel: &mut Fuel) -> LResult<ValId> {
    let outer = begin_fuel(ctx, fuel);
    let r = ev(ctx, expr, env, handler.as_deref_mut());
    end_fuel(ctx, fuel, outer);
    r
}

fn ev(ctx: &mut Ctx, expr: SexpId, env: EnvId, mut handler: Option<&mut Handler>) -> LResult<ValId> {
    let span = ctx.span(expr);
    ctx.fuel_cur.depth += 1;
    if ctx.fuel_cur.depth > ctx.fuel_cur.max_depth {
        ctx.fuel_cur.depth -= 1;
        return Err(Err::new("E203", span, "fuel-depth", "max recursion depth exceeded"));
    }
    let r = ev_inner(ctx, expr, env, handler.as_deref_mut(), span);
    ctx.fuel_cur.depth -= 1;
    r
}

fn ev_inner(ctx: &mut Ctx, expr: SexpId, env: EnvId, mut handler: Option<&mut Handler>, span: SpanId) -> LResult<ValId> {
    tick(ctx, span)?;
    match ctx.kind(expr).clone() {
        SexpKind::Int(_) | SexpKind::Float(_) | SexpKind::Str(_) | SexpKind::Raw(_, _)
        | SexpKind::Splice1(_) | SexpKind::Pair(..) => Ok(ctx.alloc_val(Val::Syntax(expr))),
        SexpKind::Value(v) => Ok(v),
        SexpKind::Sym(s) => {
            let name = ctx.sym_name(s).to_string();
            if let Some(h) = handler.as_deref_mut() {
                if let Some(v) = h.find(&name) {
                    h.bump(&name);
                    return Ok(v);
                }
            }
            match lookup(ctx, env, s) {
                Some(v) => Ok(v),
                None => Err(Err::new("E101", span, "unbound", format!("unbound symbol {}", name))),
            }
        }
        SexpKind::Quote(x) => Ok(ctx.alloc_val(Val::Syntax(x))),
        SexpKind::Quasi(x) => {
            let id = qq(ctx, x, env, 1, handler.as_deref_mut())?;
            Ok(ctx.alloc_val(Val::Syntax(id)))
        }
        SexpKind::Unq(_) | SexpKind::Splice(_) => {
            Err(bad_form(span, "unquote outside quasiquote"))
        }
        SexpKind::Mut(x) | SexpKind::Move(x) | SexpKind::Try(x) => ev(ctx, x, env, handler.as_deref_mut()),
        SexpKind::List(_) | SexpKind::Bracket(_) => ev_form(ctx, expr, env, handler.as_deref_mut(), span),
    }
}

fn ev_form(ctx: &mut Ctx, expr: SexpId, env: EnvId, mut handler: Option<&mut Handler>, span: SpanId) -> LResult<ValId> {
    let elems = ctx.elems(expr);
    if elems.is_empty() {
        return Ok(NIL_VAL);
    }
    let head = elems[0];
    if let Some(hs) = ctx.sym_of(head) {
        let name = ctx.sym_name(hs).to_string();
        match name.as_str() {
            "quote" => {
                if elems.len() != 2 { return Err(bad_form(span, "quote needs 1 arg")); }
                return Ok(ctx.alloc_val(Val::Syntax(elems[1])));
            }
            "quasiquote" => {
                if elems.len() != 2 { return Err(bad_form(span, "quasiquote needs 1 arg")); }
                let id = qq(ctx, elems[1], env, 1, handler.as_deref_mut())?;
                return Ok(ctx.alloc_val(Val::Syntax(id)));
            }
            "if" => {
                if elems.len() < 3 || elems.len() > 4 { return Err(bad_form(span, "if needs cond then else?")); }
                if let Some(h) = handler.as_deref_mut() { h.bump("if"); }
                let c = ev(ctx, elems[1], env, handler.as_deref_mut())?;
                if truthy(ctx, c) {
                    return ev(ctx, elems[2], env, handler.as_deref_mut());
                }
                if elems.len() == 4 {
                    return ev(ctx, elems[3], env, handler.as_deref_mut());
                }
                return Ok(ctx.alloc_val(Val::Bool(false)));
            }
            "do" => {
                let mut last = NIL_VAL;
                for a in &elems[1..] {
                    last = ev(ctx, *a, env, handler.as_deref_mut())?;
                }
                return Ok(last);
            }
            "fence" => {
                if elems.len() > 2 { return Err(bad_form(span, "fence takes at most one mode argument")); }
                return Ok(NIL_VAL);
            }
            "def" => {
                if elems.len() != 3 { return Err(bad_form(span, "def needs name expr")); }
                let s = ctx.sym_of(elems[1]).ok_or_else(|| bad_form(span, "def name must be a symbol"))?;
                let v = ev(ctx, elems[2], env, handler.as_deref_mut())?;
                bind(ctx, env, s, v);
                return Ok(v);
            }
            "let" => {
                if elems.len() < 3 { return Err(bad_form(span, "let needs bindings body")); }
                let frame = new_env(ctx, env);
                for (s, e) in let_pairs(ctx, elems[1], span)? {
                    let v = ev(ctx, e, frame, handler.as_deref_mut())?;
                    bind(ctx, frame, s, v);
                }
                let mut last = NIL_VAL;
                for b in &elems[2..] {
                    last = ev(ctx, *b, frame, handler.as_deref_mut())?;
                }
                return Ok(last);
            }
            "fn" => return make_closure(ctx, &elems, env, span),
            "meta" => {
                let name = register_macro(ctx, expr, env, span)?;
                let _ = name;
                return Ok(ctx.alloc_val(Val::Syntax(elems[1])));
            }
            "eval" => {
                if elems.len() != 2 { return Err(bad_form(span, "eval needs 1 arg")); }
                let v = ev(ctx, elems[1], env, handler.as_deref_mut())?;
                let id = as_syntax(ctx, v, span)?;
                return ev(ctx, id, env, handler.as_deref_mut());
            }
            _ => {}
        }
    }
    let f = ev(ctx, head, env, handler.as_deref_mut())?;
    let mut args = Vec::new();
    for a in &elems[1..] {
        args.push(ev(ctx, *a, env, handler.as_deref_mut())?);
    }
    apply(ctx, f, args, span, env, handler.as_deref_mut())
}

fn truthy(ctx: &Ctx, v: ValId) -> bool {
    !matches!(ctx.vals[v.0 as usize], Val::Bool(false))
}

fn let_pairs(ctx: &Ctx, binds: SexpId, span: SpanId) -> LResult<Vec<(SymId, SexpId)>> {
    let es = ctx.elems_ref(binds);
    if !matches!(ctx.kind(binds), SexpKind::List(_) | SexpKind::Bracket(_)) {
        return Err(bad_form(span, "let bindings must be a list"));
    }
    if es.first().map_or(false, |e| ctx.sym_of(*e).is_some()) {
        // flat form: [name expr name expr ...]
        if es.len() % 2 != 0 {
            return Err(bad_form(span, "let bindings must pair up"));
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i < es.len() {
            let s = ctx.sym_of(es[i]).ok_or_else(|| bad_form(span, "let name must be a symbol"))?;
            out.push((s, es[i + 1]));
            i += 2;
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for b in es {
        let p = ctx.elems_ref(*b);
        if p.len() != 2 {
            return Err(bad_form(span, "let binding must be (name expr)"));
        }
        let s = ctx.sym_of(p[0]).ok_or_else(|| bad_form(span, "let name must be a symbol"))?;
        out.push((s, p[1]));
    }
    Ok(out)
}

fn is_seq(ctx: &Ctx, id: SexpId) -> bool {
    matches!(ctx.kind(id), SexpKind::List(_) | SexpKind::Bracket(_))
}

fn make_closure(ctx: &mut Ctx, elems: &[SexpId], env: EnvId, span: SpanId) -> LResult<ValId> {
    // (fn [params] body...) or (fn name [params] body...)
    let (name, params, body) = if elems.len() >= 3 && ctx.sym_of(elems[1]).is_some() && is_seq(ctx, elems[2]) {
        (ctx.sym_of(elems[1]), elems[2], elems[3..].to_vec())
    } else if elems.len() >= 3 && is_seq(ctx, elems[1]) {
        (None, elems[1], elems[2..].to_vec())
    } else {
        return Err(bad_form(span, "fn needs [params] body..."));
    };
    match name {
        Some(nm) => {
            let frame = new_env(ctx, env);
            let v = ctx.alloc_val(Val::Closure { params, body, env: frame });
            bind(ctx, frame, nm, v);
            Ok(v)
        }
        None => Ok(ctx.alloc_val(Val::Closure { params, body, env })),
    }
}

fn register_macro(ctx: &mut Ctx, form: SexpId, env: EnvId, span: SpanId) -> LResult<SymId> {
    let elems = ctx.elems(form);
    if elems.len() < 4 {
        return Err(bad_form(span, "meta needs name params body"));
    }
    let name = ctx.sym_of(elems[1]).ok_or_else(|| bad_form(span, "meta name must be a symbol"))?;
    if !is_seq(ctx, elems[2]) {
        return Err(bad_form(span, "meta params must be a list"));
    }
    ctx.macros.retain(|m| m.name != name);
    ctx.macros.push(MacroDef { name, params: elems[2], body: elems[3..].to_vec(), def_span: span, env });
    Ok(name)
}

fn apply(ctx: &mut Ctx, f: ValId, args: Vec<ValId>, span: SpanId, env: EnvId, mut handler: Option<&mut Handler>) -> LResult<ValId> {
    match ctx.vals[f.0 as usize].clone() {
        Val::Closure { params, body, env: cenv } => {
            let call = new_env(ctx, cenv);
            bind_params_vals(ctx, params, &args, call, span)?;
            let mut last = NIL_VAL;
            for b in &body {
                last = ev(ctx, *b, call, handler.as_deref_mut())?;
            }
            Ok(last)
        }
        Val::Builtin(sym) => {
            let name = ctx.sym_name(sym).to_string();
            if let Some(h) = handler.as_deref_mut() {
                h.bump(&name);
                if let Some(ov) = h.find(&name) {
                    if ov != f {
                        return apply(ctx, ov, args, span, env, handler.as_deref_mut());
                    }
                }
            }
            prim(ctx, &name, args, span, handler.as_deref_mut())
        }
        Val::Syntax(id) => {
            // Applying a quoted (fn ...) form (macro-style bodies do this).
            if ctx.head_sym(id).map_or(false, |s| ctx.sym_name(s) == "fn") {
                let cl = ev(ctx, id, env, handler.as_deref_mut())?;
                apply(ctx, cl, args, span, env, handler.as_deref_mut())
            } else {
                Err(Err::new("E102", span, "type", "not a function"))
            }
        }
        _ => Err(Err::new("E102", span, "type", "not a function")),
    }
}

fn amp(ctx: &mut Ctx) -> SymId {
    ctx.intern("&")
}

fn bind_params_vals(ctx: &mut Ctx, params: SexpId, args: &[ValId], env: EnvId, span: SpanId) -> LResult<()> {
    let specs = ctx.elems(params);
    let a = amp(ctx);
    let mut i = 0usize;
    let mut rest = false;
    for (idx, spec) in specs.iter().enumerate() {
        if ctx.sym_of(*spec) == Some(a) {
            let rs = specs.get(idx + 1).and_then(|s| ctx.sym_of(*s))
                .ok_or_else(|| bad_form(span, "& needs a rest name"))?;
            let mut es = Vec::new();
            for v in &args[i..] {
                es.push(as_syntax(ctx, *v, span)?);
            }
            let node = ctx.alloc_sexp(SexpKind::List(es), span);
            let v = ctx.alloc_val(Val::Syntax(node));
            bind(ctx, env, rs, v);
            rest = true;
            i = args.len();
            break;
        }
        match ctx.kind(*spec).clone() {
            SexpKind::Sym(s) => {
                if i >= args.len() {
                    return Err(Err::new("E102", span, "arity", "too few arguments"));
                }
                bind(ctx, env, s, args[i]);
                i += 1;
            }
            SexpKind::List(_) | SexpKind::Bracket(_) => {
                if i >= args.len() {
                    return Err(Err::new("E102", span, "arity", "too few arguments"));
                }
                destructure_vals(ctx, *spec, args[i], env, span)?;
                i += 1;
            }
            _ => return Err(bad_form(span, "bad parameter")),
        }
    }
    if !rest && i < args.len() {
        return Err(Err::new("E102", span, "arity", "too many arguments"));
    }
    Ok(())
}

fn destructure_vals(ctx: &mut Ctx, spec: SexpId, val: ValId, env: EnvId, span: SpanId) -> LResult<()> {
    let id = as_syntax(ctx, val, span)?;
    let pat = ctx.elems(spec);
    let got = syntax_elems(ctx, id, span)?;
    if pat.len() != got.len() {
        return Err(Err::new("E102", span, "arity", "destructuring length mismatch"));
    }
    for (p, g) in pat.iter().zip(got.iter()) {
        match ctx.kind(*p).clone() {
            SexpKind::Sym(s) => {
                let v = ctx.alloc_val(Val::Syntax(*g));
                bind(ctx, env, s, v);
            }
            SexpKind::List(_) | SexpKind::Bracket(_) => {
                let av = ctx.alloc_val(Val::Syntax(*g));
                destructure_vals(ctx, *p, av, env, span)?;
            }
            _ => return Err(bad_form(span, "bad pattern")),
        }
    }
    Ok(())
}

fn as_syntax(ctx: &mut Ctx, v: ValId, span: SpanId) -> LResult<SexpId> {
    match ctx.vals[v.0 as usize].clone() {
        Val::Syntax(id) => Ok(id),
        Val::Bool(b) => {
            let s = ctx.intern(if b { "#t" } else { "#f" });
            Ok(ctx.alloc_sexp(SexpKind::Sym(s), span))
        }
        Val::Nil => Ok(ctx.alloc_sexp(SexpKind::List(Vec::new()), span)),
        Val::Cons(h, t) => match list_elems_runtime(ctx, v, span) {
            Ok(es) => {
                let mut ids = Vec::new();
                for e in es {
                    ids.push(as_syntax(ctx, e, span)?);
                }
                Ok(ctx.alloc_sexp(SexpKind::List(ids), span))
            }
            Err(_) => {
                let ha = as_syntax(ctx, h, span)?;
                let ta = as_syntax(ctx, t, span)?;
                Ok(ctx.alloc_sexp(SexpKind::Pair(ha, ta), span))
            }
        },
        _ => Err(Err::new("E102", span, "type", "value is not syntax/data")),
    }
}

fn syntax_elems(ctx: &Ctx, id: SexpId, span: SpanId) -> LResult<Vec<SexpId>> {
    match ctx.kind(id) {
        SexpKind::List(e) | SexpKind::Bracket(e) => Ok(e.clone()),
        _ => Err(Err::new("E102", span, "type", "expected a list")),
    }
}

/// Quasiquote instantiation at S-expr level, preserving provenance:
/// produced nodes chain template-span -> (cloned) -> call-site span.
fn inst_span(ctx: &mut Ctx, tmpl: SexpId) -> SpanId {
    let sp = ctx.spans[ctx.span(tmpl).0 as usize];
    match ctx.cur_call {
        Some((call, _)) => {
            let mid = ctx.mk_span(sp.file, sp.start, sp.end, call);
            ctx.mk_span(sp.file, sp.start, sp.end, mid)
        }
        None => ctx.mk_span(sp.file, sp.start, sp.end, ctx.span(tmpl)),
    }
}

fn qq(ctx: &mut Ctx, tmpl: SexpId, env: EnvId, depth: u32, mut handler: Option<&mut Handler>) -> LResult<SexpId> {
    let span = ctx.span(tmpl);
    let ispan = inst_span(ctx, tmpl);
    match ctx.kind(tmpl).clone() {
        SexpKind::Unq(x) => {
            if depth == 1 {
                let v = ev(ctx, x, env, handler.as_deref_mut())?;
                as_syntax(ctx, v, span)
            } else {
                let nx = qq(ctx, x, env, depth - 1, handler.as_deref_mut())?;
                Ok(ctx.alloc_sexp(SexpKind::Unq(nx), ispan))
            }
        }
        SexpKind::Splice(_) => Err(bad_form(span, "splice outside list")),
        SexpKind::Quasi(x) => {
            let nx = qq(ctx, x, env, depth + 1, handler.as_deref_mut())?;
            Ok(ctx.alloc_sexp(SexpKind::Quasi(nx), ispan))
        }
        SexpKind::List(es) | SexpKind::Bracket(es) => {
            let bracket = matches!(ctx.kind(tmpl), SexpKind::Bracket(_));
            let mut out: Vec<SexpId> = Vec::new();
            for e in es {
                if depth == 1 {
                    if let SexpKind::Splice(x) = ctx.kind(e).clone() {
                        let esp = ctx.span(e);
                        let v = ev(ctx, x, env, handler.as_deref_mut())?;
                        let sid = as_syntax(ctx, v, esp)?;
                        out.extend(syntax_elems(ctx, sid, esp)?);
                        continue;
                    }
                }
                out.push(qq(ctx, e, env, depth, handler.as_deref_mut())?);
            }
            let kind = if bracket { SexpKind::Bracket(out) } else { SexpKind::List(out) };
            Ok(ctx.alloc_sexp(kind, ispan))
        }
        SexpKind::Quote(x) => {
            let nx = qq(ctx, x, env, depth, handler.as_deref_mut())?;
            Ok(ctx.alloc_sexp(SexpKind::Quote(nx), ispan))
        }
        SexpKind::Mut(x) => {
            let nx = qq(ctx, x, env, depth, handler.as_deref_mut())?;
            Ok(ctx.alloc_sexp(SexpKind::Mut(nx), ispan))
        }
        SexpKind::Move(x) => {
            let nx = qq(ctx, x, env, depth, handler.as_deref_mut())?;
            Ok(ctx.alloc_sexp(SexpKind::Move(nx), ispan))
        }
        SexpKind::Try(x) => {
            let nx = qq(ctx, x, env, depth, handler.as_deref_mut())?;
            Ok(ctx.alloc_sexp(SexpKind::Try(nx), ispan))
        }
        SexpKind::Pair(a, b) => {
            let na = qq(ctx, a, env, depth, handler.as_deref_mut())?;
            let nb = qq(ctx, b, env, depth, handler.as_deref_mut())?;
            Ok(ctx.alloc_sexp(SexpKind::Pair(na, nb), ispan))
        }
        SexpKind::Splice1(es) => {
            let mut out = Vec::new();
            for e in es {
                out.push(qq(ctx, e, env, depth, handler.as_deref_mut())?);
            }
            Ok(ctx.alloc_sexp(SexpKind::Splice1(out), ispan))
        }
        SexpKind::Int(v) => Ok(ctx.alloc_sexp(SexpKind::Int(v), ispan)),
        SexpKind::Float(v) => Ok(ctx.alloc_sexp(SexpKind::Float(v), ispan)),
        SexpKind::Str(s) => Ok(ctx.alloc_sexp(SexpKind::Str(s), ispan)),
        SexpKind::Sym(s) => Ok(ctx.alloc_sexp(SexpKind::Sym(s), ispan)),
        SexpKind::Raw(n, t) => Ok(ctx.alloc_sexp(SexpKind::Raw(n, t), ispan)),
        SexpKind::Value(v) => Ok(ctx.alloc_sexp(SexpKind::Value(v), ispan)),
    }
}

#[derive(Clone, Copy)]
enum Num {
    I(i64),
    F(f64),
}
fn num(ctx: &Ctx, v: ValId, span: SpanId) -> LResult<Num> {
    if let Val::Syntax(id) = ctx.vals[v.0 as usize] {
        return match ctx.kind(id) {
            SexpKind::Int(i) => Ok(Num::I(*i)),
            SexpKind::Float(f) => Ok(Num::F(*f)),
            _ => Err(Err::new("E102", span, "type", "expected a number")),
        };
    }
    Err(Err::new("E102", span, "type", "expected a number"))
}
fn as_f64(n: Num) -> f64 {
    match n {
        Num::I(i) => i as f64,
        Num::F(f) => f,
    }
}
fn mk_num(ctx: &mut Ctx, n: Num, span: SpanId) -> ValId {
    let kind = match n {
        Num::I(i) => SexpKind::Int(i),
        Num::F(f) => SexpKind::Float(f),
    };
    let id = ctx.alloc_sexp(kind, span);
    ctx.alloc_val(Val::Syntax(id))
}
fn bool_val(ctx: &mut Ctx, b: bool) -> ValId {
    ctx.alloc_val(Val::Bool(b))
}
fn type_err(span: SpanId, msg: &str) -> Err {
    Err::new("E102", span, "type", msg.to_string())
}
fn arity(span: SpanId, msg: &str) -> Err {
    Err::new("E102", span, "arity", msg.to_string())
}

fn val_eq(ctx: &mut Ctx, a: ValId, b: ValId) -> bool {
    use crate::sexpr::sexp_eq;
    match (ctx.vals[a.0 as usize].clone(), ctx.vals[b.0 as usize].clone()) {
        (Val::Syntax(x), Val::Syntax(y)) => {
            if let (Ok(p), Ok(q)) = (num(ctx, a, NO_SPAN), num(ctx, b, NO_SPAN)) {
                return as_f64(p) == as_f64(q);
            }
            sexp_eq(ctx, x, y)
        }
        (Val::Bool(x), Val::Bool(y)) => x == y,
        (Val::Nil, Val::Nil) => true,
        (Val::Builtin(x), Val::Builtin(y)) => x == y,
        (Val::Cell(x), Val::Cell(y)) => x == y,
        _ => {
            if let (Ok(ea), Ok(eb)) = (list_elems_runtime(ctx, a, NO_SPAN), list_elems_runtime(ctx, b, NO_SPAN)) {
                let mut eq = ea.len() == eb.len();
                if eq {
                    for (p, q) in ea.iter().zip(eb.iter()) {
                        if !val_eq(ctx, *p, *q) { eq = false; break; }
                    }
                }
                eq
            } else {
                a == b
            }
        }
    }
}

fn list_elems_runtime(ctx: &mut Ctx, v: ValId, span: SpanId) -> LResult<Vec<ValId>> {
    match ctx.vals[v.0 as usize].clone() {
        Val::Nil => Ok(Vec::new()),
        Val::Cons(h, t) => {
            let mut es = vec![h];
            es.extend(list_elems_runtime(ctx, t, span)?);
            Ok(es)
        }
        Val::Syntax(id) => match ctx.kind(id).clone() {
            SexpKind::List(es) | SexpKind::Bracket(es) => {
                let mut out = Vec::new();
                for e in es {
                    out.push(ctx.alloc_val(Val::Syntax(e)));
                }
                Ok(out)
            }
            _ => Err(type_err(span, "expected a proper list")),
        },
        _ => Err(type_err(span, "expected a proper list")),
    }
}

fn runtime_of_syntax(ctx: &mut Ctx, id: SexpId, span: SpanId) -> LResult<ValId> {
    match ctx.kind(id).clone() {
        SexpKind::List(es) | SexpKind::Bracket(es) => {
            let mut acc = NIL_VAL;
            for e in es.iter().rev() {
                let sv = ctx.alloc_val(Val::Syntax(*e));
                acc = ctx.alloc_val(Val::Cons(sv, acc));
            }
            Ok(acc)
        }
        SexpKind::Pair(a, b) => {
            let av = ctx.alloc_val(Val::Syntax(a));
            let bv = runtime_of_syntax(ctx, b, span)?;
            Ok(ctx.alloc_val(Val::Cons(av, bv)))
        }
        _ => Ok(ctx.alloc_val(Val::Syntax(id))),
    }
}

fn prim(ctx: &mut Ctx, name: &str, args: Vec<ValId>, span: SpanId, _handler: Option<&mut Handler>) -> LResult<ValId> {
    match name {
        "+" | "-" | "*" | "/" => {
            if name != "+" && name != "*" && args.is_empty() {
                return Err(arity(span, "numeric op needs an argument"));
            }
            let mut acc: Option<Num> = None;
            for (idx, a) in args.iter().enumerate() {
                let n = num(ctx, *a, span)?;
                acc = Some(match (acc, n) {
                    (None, n) => {
                        if idx == 0 && name == "-" && args.len() == 1 {
                            match n { Num::I(i) => Num::I(-i), Num::F(f) => Num::F(-f) }
                        } else {
                            n
                        }
                    }
                    (Some(Num::I(x)), Num::I(y)) => match name {
                        "+" => Num::I(x.wrapping_add(y)),
                        "-" => Num::I(x.wrapping_sub(y)),
                        "*" => Num::I(x.wrapping_mul(y)),
                        _ => {
                            if y == 0 { return Err(type_err(span, "division by zero")); }
                            Num::I(x / y)
                        }
                    },
                    (Some(x), y) => {
                        let (p, q) = (as_f64(x), as_f64(y));
                        match name {
                            "+" => Num::F(p + q),
                            "-" => Num::F(p - q),
                            "*" => Num::F(p * q),
                            _ => {
                                if q == 0.0 { return Err(type_err(span, "division by zero")); }
                                Num::F(p / q)
                            }
                        }
                    }
                });
            }
            let init = match name {
                "*" => Num::I(1),
                _ => Num::I(0),
            };
            Ok(mk_num(ctx, acc.unwrap_or(init), span))
        }
        "<" | ">" | "=" => {
            if args.len() != 2 {
                return Err(arity(span, "comparison needs 2 args"));
            }
            if name == "=" {
                let eq = val_eq(ctx, args[0], args[1]);
                return Ok(bool_val(ctx, eq));
            }
            let (x, y) = (num(ctx, args[0], span)?, num(ctx, args[1], span)?);
            let r = match (x, y) {
                (Num::I(p), Num::I(q)) => if name == "<" { p < q } else { p > q },
                _ => if name == "<" { as_f64(x) < as_f64(y) } else { as_f64(x) > as_f64(y) },
            };
            Ok(bool_val(ctx, r))
        }
        "eq?" => {
            if args.len() != 2 { return Err(arity(span, "eq? needs 2 args")); }
            { let eq = val_eq(ctx, args[0], args[1]); Ok(bool_val(ctx, eq)) }
        }
        "cons" => {
            if args.len() != 2 { return Err(arity(span, "cons needs 2 args")); }
            match ctx.vals[args[1].0 as usize].clone() {
                Val::Cons(..) | Val::Nil => Ok(ctx.alloc_val(Val::Cons(args[0], args[1]))),
                Val::Syntax(bid) => match as_syntax(ctx, args[0], span) {
                    Ok(a) => {
                        let kind = match ctx.kind(bid).clone() {
                            SexpKind::List(mut es) => { es.insert(0, a); SexpKind::List(es) }
                            SexpKind::Bracket(mut es) => { es.insert(0, a); SexpKind::Bracket(es) }
                            _ => SexpKind::Pair(a, bid),
                        };
                        let id = ctx.alloc_sexp(kind, span);
                        Ok(ctx.alloc_val(Val::Syntax(id)))
                    }
                    Err(_) => {
                        let bv = runtime_of_syntax(ctx, bid, span)?;
                        Ok(ctx.alloc_val(Val::Cons(args[0], bv)))
                    }
                },
                _ => match as_syntax(ctx, args[0], span) {
                    Ok(a) => {
                        let b = as_syntax(ctx, args[1], span)?;
                        let id = ctx.alloc_sexp(SexpKind::Pair(a, b), span);
                        Ok(ctx.alloc_val(Val::Syntax(id)))
                    }
                    Err(_) => Ok(ctx.alloc_val(Val::Cons(args[0], args[1]))),
                },
            }
        }
        "car" | "cdr" => {
            if args.len() != 1 { return Err(arity(span, "car/cdr need 1 arg")); }
            if let Val::Cons(h, t) = ctx.vals[args[0].0 as usize] {
                return Ok(if name == "car" { h } else { t });
            }
            if matches!(ctx.vals[args[0].0 as usize], Val::Nil) {
                return Err(type_err(span, if name == "car" { "car of empty list" } else { "cdr of empty list" }));
            }
            let id = as_syntax(ctx, args[0], span)?;
            let is_car = name == "car";
            let out = match ctx.kind(id).clone() {
                SexpKind::List(es) | SexpKind::Bracket(es) => {
                    if es.is_empty() {
                        return Err(type_err(span, if is_car { "car of empty list" } else { "cdr of empty list" }));
                    }
                    if is_car {
                        es[0]
                    } else {
                        let kind = if matches!(ctx.kind(id), SexpKind::Bracket(_)) {
                            SexpKind::Bracket(es[1..].to_vec())
                        } else {
                            SexpKind::List(es[1..].to_vec())
                        };
                        ctx.alloc_sexp(kind, span)
                    }
                }
                SexpKind::Pair(a, b) => if is_car { a } else { b },
                _ => return Err(type_err(span, "car/cdr of non-list")),
            };
            Ok(ctx.alloc_val(Val::Syntax(out)))
        }
        "list" => {
            let mut es: Vec<SexpId> = Vec::new();
            let mut all_syntax = true;
            for a in &args {
                match as_syntax(ctx, *a, span) {
                    Ok(x) => es.push(x),
                    Err(_) => { all_syntax = false; break; }
                }
            }
            if all_syntax {
                let id = ctx.alloc_sexp(SexpKind::List(es), span);
                Ok(ctx.alloc_val(Val::Syntax(id)))
            } else {
                let mut acc = NIL_VAL;
                for a in args.iter().rev() {
                    acc = ctx.alloc_val(Val::Cons(*a, acc));
                }
                Ok(acc)
            }
        }
        "append" => {
            let mut es: Vec<ValId> = Vec::new();
            for a in &args {
                es.extend(list_elems_runtime(ctx, *a, span)?);
            }
            let mut all_syntax = true;
            for a in &es {
                if as_syntax(ctx, *a, span).is_err() { all_syntax = false; break; }
            }
            if all_syntax {
                let mut ids = Vec::new();
                for a in &es {
                    ids.push(as_syntax(ctx, *a, span)?);
                }
                let id = ctx.alloc_sexp(SexpKind::List(ids), span);
                Ok(ctx.alloc_val(Val::Syntax(id)))
            } else {
                let mut acc = NIL_VAL;
                for a in es.iter().rev() {
                    acc = ctx.alloc_val(Val::Cons(*a, acc));
                }
                Ok(acc)
            }
        }
        "empty?" => {
            if args.len() != 1 { return Err(arity(span, "empty? needs 1 arg")); }
            let r = match ctx.vals[args[0].0 as usize].clone() {
                Val::Syntax(id) => matches!(ctx.kind(id), SexpKind::List(e) | SexpKind::Bracket(e) if e.is_empty()),
                Val::Nil => true,
                _ => false,
            };
            Ok(bool_val(ctx, r))
        }
        "symbol?" => {
            if args.len() != 1 { return Err(arity(span, "symbol? needs 1 arg")); }
            let r = matches!(ctx.vals[args[0].0 as usize], Val::Syntax(id) if matches!(ctx.kind(id), SexpKind::Sym(_)));
            Ok(bool_val(ctx, r))
        }
        "list?" => {
            if args.len() != 1 { return Err(arity(span, "list? needs 1 arg")); }
            let r = match ctx.vals[args[0].0 as usize].clone() {
                Val::Syntax(id) => matches!(ctx.kind(id), SexpKind::List(_) | SexpKind::Pair(..)),
                Val::Cons(..) | Val::Nil => true,
                _ => false,
            };
            Ok(bool_val(ctx, r))
        }
        "cell" => {
            if args.len() != 1 { return Err(arity(span, "cell needs 1 arg")); }
            ctx.fuel_cur.allocs += 1;
            let idx = ctx.cells.len() as u32;
            ctx.cells.push(args[0]);
            Ok(ctx.alloc_val(Val::Cell(idx)))
        }
        "read" => {
            if args.len() != 1 { return Err(arity(span, "read needs 1 arg")); }
            match ctx.vals[args[0].0 as usize] {
                Val::Cell(i) => Ok(ctx.cells[i as usize]),
                _ => Err(type_err(span, "read of non-cell")),
            }
        }
        "swap" => {
            if args.len() != 2 { return Err(arity(span, "swap needs cell value")); }
            match ctx.vals[args[0].0 as usize] {
                Val::Cell(i) => {
                    ctx.cells[i as usize] = args[1];
                    Ok(args[1])
                }
                _ => Err(type_err(span, "swap of non-cell")),
            }
        }
        "error" => {
            if args.len() != 1 { return Err(arity(span, "error needs 1 arg")); }
            let msg = match ctx.vals[args[0].0 as usize].clone() {
                Val::Syntax(id) => match ctx.kind(id) {
                    SexpKind::Str(s) => ctx.sym_name(*s).to_string(),
                    _ => sexp_fmt(ctx, id),
                },
                _ => val_string(ctx, args[0]),
            };
            Err(Err::new("E109", span, "user-error", msg))
        }
        "fields" | "field-info" => {
            // (fields T) -> (field-name ...); (field-info T) -> ((name ty byteoff bitoff bits) ...)
            // Reads the Stage-1 type arena registered by check::compile pre-scan.
            if args.len() != 1 { return Err(arity(span, "fields needs 1 arg")); }
            let tid = match as_syntax(ctx, args[0], span)? {
                id => match ctx.kind(id) {
                    SexpKind::Sym(s) => *s,
                    _ => return Err(type_err(span, "fields needs a type name")),
                },
            };
            let tname = ctx.sym_name(tid).to_string();
            let rows = crate::check::refl_fields(ctx, tid)
                .ok_or_else(|| Err::new("E010", span, "undefined", format!("unknown type {}", tname)))?;
            let mut outer: Vec<SexpId> = Vec::new();
            for r in &rows {
                if name == "fields" {
                    outer.push(ctx.alloc_sexp(SexpKind::Sym(r.name), span));
                } else {
                    let ty = ctx.intern(&r.ty_name);
                    let cells = vec![
                        ctx.alloc_sexp(SexpKind::Sym(r.name), span),
                        ctx.alloc_sexp(SexpKind::Sym(ty), span),
                        ctx.alloc_sexp(SexpKind::Int(r.byte_off as i64), span),
                        ctx.alloc_sexp(SexpKind::Int(r.bit_off as i64), span),
                        ctx.alloc_sexp(SexpKind::Int(r.bits as i64), span),
                    ];
                    outer.push(ctx.alloc_sexp(SexpKind::List(cells), span));
                }
            }
            let id = ctx.alloc_sexp(SexpKind::List(outer), span);
            Ok(ctx.alloc_val(Val::Syntax(id)))
        }
        _ => Err(Err::new("E102", span, "type", format!("unknown primitive {}", name))),
    }
}

pub fn val_string(ctx: &Ctx, v: ValId) -> String {
    match &ctx.vals[v.0 as usize] {
        Val::Nil => "()".to_string(),
        Val::Bool(b) => if *b { "#t" } else { "#f" }.to_string(),
        Val::Syntax(id) => sexp_fmt(ctx, *id),
        Val::Cons(..) => {
            let mut parts: Vec<String> = Vec::new();
            let mut cur = v;
            loop {
                match ctx.vals[cur.0 as usize].clone() {
                    Val::Cons(h, t) => {
                        parts.push(val_string(ctx, h));
                        cur = t;
                    }
                    Val::Nil => break,
                    _other => {
                        parts.push(format!(". {}", val_string(ctx, cur)));
                        break;
                    }
                }
            }
            format!("({})", parts.join(" "))
        }
        Val::Closure { .. } => "<fn>".to_string(),
        Val::Builtin(s) => format!("<builtin {}>", ctx.sym_name(*s)),
        Val::Cell(_) => "<cell>".to_string(),
    }
}

// ---- Macro expansion -------------------------------------------------------

fn is_meta(ctx: &Ctx, id: SexpId) -> bool {
    ctx.head_sym(id).map_or(false, |s| ctx.sym_name(s) == "meta")
}

pub fn expand(ctx: &mut Ctx, exprs: &[SexpId], env: EnvId, fuel: &mut Fuel) -> LResult<Vec<SexpId>> {
    let outer = begin_fuel(ctx, fuel);
    let r = expand_all(ctx, exprs, env);
    end_fuel(ctx, fuel, outer);
    r
}

fn expand_all(ctx: &mut Ctx, exprs: &[SexpId], env: EnvId) -> LResult<Vec<SexpId>> {
    let mut out = Vec::new();
    for e in exprs {
        if is_meta(ctx, *e) {
            register_macro(ctx, *e, env, ctx.span(*e))?;
        } else {
            // Bind top-level Stage-0 defs so later `#(...)` splices and macro
            // bodies can use file-local helpers (e.g. build-sin-table).
            if ctx.head_sym(*e).map_or(false, |s| ctx.sym_name(s) == "def") {
                let es = ctx.elems(*e);
                if es.len() == 3 {
                    if let Some(nm) = ctx.sym_of(es[1]) {
                        if let Ok(v) = ev(ctx, es[2], env, None) {
                            bind(ctx, env, nm, v);
                        }
                    }
                }
            }
            let expanded = expand_rec(ctx, *e, env, 0, false)?;
            // A top-level macro may expand to `(do forms...)` to emit
            // several declarations (e.g. define-pool): when every
            // element is a declaration form, splice them in place.
            // A `(do ...)` of ordinary expressions keeps sequencing
            // semantics (Stage-0 `with`-style macros rely on it).
            // Nested `do`s in fn bodies are untouched.
            let is_decl = |ctx: &Ctx, f: SexpId| {
                ctx.head_sym(f).map_or(false, |s| {
                    matches!(ctx.sym_name(s), "type" | "fn" | "const" | "ext" | "check")
                })
            };
            if ctx.head_sym(expanded).map_or(false, |s| ctx.sym_name(s) == "do") {
                let subs: Vec<SexpId> = ctx.elems(expanded).into_iter().skip(1).collect();
                if !subs.is_empty() && subs.iter().all(|&s| is_decl(ctx, s)) {
                    out.extend(subs);
                } else {
                    out.push(expanded);
                }
            } else {
                out.push(expanded);
            }
        }
    }
    Ok(out)
}

fn rebuild(ctx: &mut Ctx, id: SexpId, kind: SexpKind) -> SexpId {
    ctx.alloc_sexp(kind, ctx.span(id))
}

fn expand_rec(ctx: &mut Ctx, id: SexpId, env: EnvId, depth: u32, s1: bool) -> LResult<SexpId> {
    let span = ctx.span(id);
    if depth > 64 {
        return Err(Err::new("E103", span, "macro-loop", "macro expansion too deep"));
    }
    match ctx.kind(id).clone() {
        SexpKind::Quasi(x) => {
            let nx = expand_qq(ctx, x, env, depth)?;
            if nx == x {
                Ok(id)
            } else {
                Ok(rebuild(ctx, id, SexpKind::Quasi(nx)))
            }
        }
        SexpKind::Splice1(es) => {
            if s1 {
                eval_splice(ctx, id, &es, env, depth)
            } else {
                Ok(id) // Stage-0 code keeps #(...) as data (M0 behavior)
            }
        }
        SexpKind::List(es) | SexpKind::Bracket(es) => {
            let bracket = matches!(ctx.kind(id), SexpKind::Bracket(_));
            if !es.is_empty() {
                if let Some(hs) = ctx.sym_of(es[0]) {
                    let hn = ctx.sym_name(hs).to_string();
                    let named_fn = hn == "fn" && es.len() > 1 && ctx.sym_of(es[1]).is_some();
                    if hn == "type" || hn == "const" || hn == "ext" || named_fn {
                        // Stage-1 declaration: never evaluated as Stage-0 code,
                        // but macros expand and #(...) splices evaluate inside.
                        let mut out = Vec::new();
                        for e in &es {
                            out.push(expand_rec(ctx, *e, env, depth, true)?);
                        }
                        if out == es {
                            return Ok(id);
                        }
                        let kind = if bracket { SexpKind::Bracket(out) } else { SexpKind::List(out) };
                        return Ok(rebuild(ctx, id, kind));
                    }
                    if hn == "meta" {
                        register_macro(ctx, id, env, span)?;
                        return Ok(id);
                    }
                    let mac = ctx.macros.iter().rev().find(|m| m.name == hs).cloned();
                    if let Some(mac) = mac {
                        return expand_macro_call(ctx, &mac, id, &es[1..], env, depth, s1);
                    }
                }
            }
            let mut out = Vec::new();
            for e in &es {
                out.push(expand_rec(ctx, *e, env, depth, s1)?);
            }
            if out == es {
                Ok(id)
            } else {
                let kind = if bracket { SexpKind::Bracket(out) } else { SexpKind::List(out) };
                Ok(rebuild(ctx, id, kind))
            }
        }
        SexpKind::Mut(x) | SexpKind::Move(x) | SexpKind::Try(x) | SexpKind::Unq(x) => {
            let nx = expand_rec(ctx, x, env, depth, s1)?;
            let kind = match ctx.kind(id).clone() {
                SexpKind::Mut(_) => SexpKind::Mut(nx),
                SexpKind::Move(_) => SexpKind::Move(nx),
                SexpKind::Try(_) => SexpKind::Try(nx),
                _ => SexpKind::Unq(nx),
            };
            Ok(rebuild(ctx, id, kind))
        }
        _ => Ok(id),
    }
}

/// Evaluate a `#(expr)` Stage-1 splice in the (explicit) Stage-0 env under
/// fuel, converting the resulting value back to syntax with provenance
/// chained to the splice span; expansion then continues in Stage-1 context.
fn eval_splice(ctx: &mut Ctx, id: SexpId, es: &[SexpId], env: EnvId, depth: u32) -> LResult<SexpId> {
    let span = ctx.span(id);
    let sp = ctx.spans[span.0 as usize];
    let pspan = ctx.mk_span(sp.file, sp.start, sp.end, span);
    let call = ctx.alloc_sexp(SexpKind::List(es.to_vec()), pspan);
    let v = ev(ctx, call, env, None)?;
    let sid = splice_val(ctx, v, span)?;
    expand_rec(ctx, sid, env, depth + 1, true)
}

fn splice_val(ctx: &mut Ctx, v: ValId, span: SpanId) -> LResult<SexpId> {
    match ctx.vals[v.0 as usize].clone() {
        Val::Syntax(id) => Ok(id),
        Val::Bool(b) => {
            let s = ctx.intern(if b { "true" } else { "false" });
            Ok(ctx.alloc_sexp(SexpKind::Sym(s), span))
        }
        Val::Nil => Ok(ctx.alloc_sexp(SexpKind::List(Vec::new()), span)),
        Val::Cons(..) => {
            let elems = list_elems_runtime(ctx, v, span)?;
            let mut out = Vec::new();
            for e in elems {
                out.push(splice_val(ctx, e, span)?);
            }
            Ok(ctx.alloc_sexp(SexpKind::List(out), span))
        }
        _ => Err(Err::new("E104", span, "bad-form", "splice returned non-data value".to_string())),
    }
}

fn expand_qq(ctx: &mut Ctx, id: SexpId, env: EnvId, depth: u32) -> LResult<SexpId> {
    match ctx.kind(id).clone() {
        SexpKind::Unq(x) => {
            let nx = expand_rec(ctx, x, env, depth, false)?;
            Ok(rebuild(ctx, id, SexpKind::Unq(nx)))
        }
        SexpKind::Splice(x) => {
            let nx = expand_rec(ctx, x, env, depth, false)?;
            Ok(rebuild(ctx, id, SexpKind::Splice(nx)))
        }
        SexpKind::Quasi(x) => {
            let nx = expand_qq(ctx, x, env, depth)?;
            Ok(rebuild(ctx, id, SexpKind::Quasi(nx)))
        }
        SexpKind::List(es) | SexpKind::Bracket(es) => {
            let bracket = matches!(ctx.kind(id), SexpKind::Bracket(_));
            let mut out = Vec::new();
            for e in &es {
                out.push(expand_qq(ctx, *e, env, depth)?);
            }
            if out == es {
                Ok(id)
            } else {
                let kind = if bracket { SexpKind::Bracket(out) } else { SexpKind::List(out) };
                Ok(rebuild(ctx, id, kind))
            }
        }
        _ => Ok(id),
    }
}

fn decorate(e: &mut Err, mac: &MacroDef, call: SpanId) {
    if e.def_span == NO_SPAN {
        e.def_span = mac.def_span;
    }
    if e.call_span == NO_SPAN {
        e.call_span = call;
    }
}

fn bind_pattern_sexp(ctx: &mut Ctx, spec: SexpId, arg: SexpId, env: EnvId, span: SpanId) -> LResult<()> {
    match ctx.kind(spec).clone() {
        SexpKind::Sym(s) => {
            let v = ctx.alloc_val(Val::Syntax(arg));
            bind(ctx, env, s, v);
            Ok(())
        }
        SexpKind::List(_) | SexpKind::Bracket(_) => {
            let pat = ctx.elems(spec);
            let got = syntax_elems(ctx, arg, span)?;
            if pat.len() != got.len() {
                return Err(bad_form(span, "macro pattern length mismatch"));
            }
            for (p, g) in pat.iter().zip(got.iter()) {
                bind_pattern_sexp(ctx, *p, *g, env, span)?;
            }
            Ok(())
        }
        _ => Err(bad_form(span, "bad macro parameter")),
    }
}

fn bind_macro_params(ctx: &mut Ctx, params: SexpId, args: &[SexpId], env: EnvId, span: SpanId) -> LResult<()> {
    let specs = ctx.elems(params);
    let a = amp(ctx);
    let mut i = 0usize;
    let mut idx = 0usize;
    let mut rest = false;
    while idx < specs.len() {
        let spec = specs[idx];
        if ctx.sym_of(spec) == Some(a) {
            let rs = specs.get(idx + 1).and_then(|s| ctx.sym_of(*s))
                .ok_or_else(|| bad_form(span, "& needs a rest name"))?;
            let pspan = ctx.span(params);
            let node = ctx.alloc_sexp(SexpKind::List(args[i..].to_vec()), pspan);
            let v = ctx.alloc_val(Val::Syntax(node));
            bind(ctx, env, rs, v);
            rest = true;
            i = args.len();
            break;
        }
        if i >= args.len() {
            return Err(bad_form(span, "macro called with too few arguments"));
        }
        bind_pattern_sexp(ctx, spec, args[i], env, span)?;
        i += 1;
        idx += 1;
    }
    if !rest && i < args.len() {
        return Err(bad_form(span, "macro called with too many arguments"));
    }
    Ok(())
}

fn expand_macro_call(ctx: &mut Ctx, mac: &MacroDef, call: SexpId, args: &[SexpId], env: EnvId, depth: u32, s1: bool) -> LResult<SexpId> {
    let call_span = ctx.span(call);
    let call_env = new_env(ctx, mac.env);
    if let Err(mut e) = bind_macro_params(ctx, mac.params, args, call_env, call_span) {
        decorate(&mut e, mac, call_span);
        return Err(e);
    }
    let prev = ctx.cur_call.replace((call_span, mac.def_span));
    let mut last = NIL_VAL;
    let mut res: LResult<()> = Ok(());
    for b in &mac.body {
        match ev(ctx, *b, call_env, None) {
            Ok(v) => last = v,
            Err(e) => {
                res = Err(e);
                break;
            }
        }
    }
    ctx.cur_call = prev;
    if let Err(mut e) = res {
        decorate(&mut e, mac, call_span);
        return Err(e);
    }
    // Syntax results splice as code; other values (e.g. closures from
    // fexpr-style macros like guarded-cell) splice as literal Value nodes.
    let sid = match ctx.vals[last.0 as usize].clone() {
        Val::Syntax(id) => id,
        _ => ctx.alloc_sexp(SexpKind::Value(last), call_span),
    };
    expand_rec(ctx, sid, env, depth + 1, s1)
}

/// Convenience: expand then evaluate a sequence, returning all values.
pub fn run(ctx: &mut Ctx, exprs: &[SexpId], env: EnvId, fuel: &mut Fuel) -> LResult<Vec<ValId>> {
    let xs = expand(ctx, exprs, env, fuel)?;
    let mut out = Vec::new();
    for x in xs {
        out.push(eval(ctx, x, env, None, fuel)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sexpr::parse_file;

    fn run_last(ctx: &mut Ctx, src: &str) -> LResult<ValId> {
        let forms = parse_file(ctx, "t.lrp", src)?;
        let env = std_env(ctx);
        let mut fuel = Fuel::default();
        let vs = run(ctx, &forms, env, &mut fuel)?;
        Ok(*vs.last().unwrap_or(&NIL_VAL))
    }
    fn run_str(ctx: &mut Ctx, src: &str) -> String {
        match run_last(ctx, src) {
            Ok(v) => val_string(ctx, v),
            Err(e) => e.line(ctx),
        }
    }

    #[test]
    fn macro_provenance() {
        // Error inside a macro body carries macro-def (line 1) and call-site (line 2).
        let src = "(meta bad [] (error \"boom\"))\n(bad)\n";
        let mut ctx = Ctx::new();
        let forms = parse_file(&mut ctx, "m.lrp", src).unwrap();
        let env = std_env(&mut ctx);
        let mut fuel = Fuel::default();
        let e = expand(&mut ctx, &forms, env, &mut fuel).unwrap_err();
        let line = e.line(&ctx);
        assert!(line.starts_with("ERR|E109|m.lrp:1:"), "{}", line);
        assert!(line.contains("m.lrp:2:"), "{}", line);

        // The ground-truth `with` macro expands cleanly.
        let src2 = "(meta with [(name expr) & body]\n  `(do (def $name $expr) (defer (close ^$name)) $@body))\n(with (f (open \"x\")) (read f))\n";
        let mut ctx = Ctx::new();
        let forms = parse_file(&mut ctx, "m.lrp", src2).unwrap();
        let env = std_env(&mut ctx);
        let mut fuel = Fuel::default();
        let xs = expand(&mut ctx, &forms, env, &mut fuel).unwrap();
        assert_eq!(xs.len(), 1);
        assert_eq!(sexp_fmt(&ctx, xs[0]), "(do (def f (open \"x\")) (defer (close ^f)) (read f))");
    }

    #[test]
    fn fuel_steps_depth() {
        let mut ctx = Ctx::new();
        let forms = parse_file(&mut ctx, "t.lrp", "(let [f (fn [x] (f x))] (f 0))").unwrap();
        let env = std_env(&mut ctx);
        let mut fuel = Fuel { steps: 1_000_000, max_allocs: 1_000_000, allocs: 0, depth: 0, max_depth: 128 };
        let e = eval(&mut ctx, forms[0], env, None, &mut fuel).unwrap_err();
        let line = e.line(&ctx);
        assert!(line.starts_with("ERR|E203|"), "{}", line);
    }

    #[test]
    fn fuel_allocs() {
        let mut ctx = Ctx::new();
        let forms = parse_file(&mut ctx, "t.lrp", "(let [f (fn [x] (f (cons x x)))] (f 0))").unwrap();
        let env = std_env(&mut ctx);
        let mut fuel = Fuel { steps: 1_000_000, max_allocs: 300, allocs: 0, depth: 0, max_depth: 100_000 };
        let e = eval(&mut ctx, forms[0], env, None, &mut fuel).unwrap_err();
        let line = e.line(&ctx);
        assert!(line.starts_with("ERR|E202|"), "{}", line);
    }

    const GC: &str = "(meta guarded-cell [init pred]\n  (let [c (cell init)]\n    (list (fn [] (read c))\n          (fn [cand] (if (pred cand) (swap c cand) 'rejected)))))\n";

    #[test]
    fn w7_isolation() {
        let head = "(let [g (guarded-cell 10 (fn [x] (< x 100)))] ";
        let cases = [
            ("((car g)))", "10"),
            ("((car (cdr g)) 200))", "rejected"),
            ("(do ((car (cdr g)) 200) ((car g))))", "10"), // rejected swap leaves value intact
            ("(do ((car (cdr g)) 50) ((car g))))", "50"),
        ];
        for (tail, want) in cases {
            let mut ctx = Ctx::new();
            let full = format!("{}{}{}", GC, head, tail);
            assert_eq!(run_str(&mut ctx, &full), want, "tail {}", tail);
        }
        // Restricted (empty) env: no pred, no raw cell/read, no outer bindings, no ambient +.
        for src in ["(pred 5)", "(cell 1)", "(read c)", "((fn [x] (eval '(+ x 1))) 41)"] {
            let mut ctx = Ctx::new();
            let forms = parse_file(&mut ctx, "t.lrp", src).unwrap();
            let env = empty_env(&mut ctx);
            let mut fuel = Fuel::default();
            let e = eval(&mut ctx, forms[0], env, None, &mut fuel).unwrap_err();
            let line = e.line(&ctx);
            assert!(line.starts_with("ERR|E101|"), "{} for {}", line, src);
        }
    }

    #[test]
    fn custom_handler() {
        let mut ctx = Ctx::new();
        let forms = parse_file(&mut ctx, "t.lrp", "(+ (+ 1 2) (+ 3 4))").unwrap();
        let env = std_env(&mut ctx);
        let mut fuel = Fuel::default();
        let mut h = Handler::new();
        let v = eval(&mut ctx, forms[0], env, Some(&mut h), &mut fuel).unwrap();
        assert_eq!(val_string(&ctx, v), "10");
        assert_eq!(h.n("+"), 3);

        // Override `+` behavior without modifying the AST.
        let f2 = parse_file(&mut ctx, "t.lrp", "(fn [a b] 999)").unwrap();
        let cl = eval(&mut ctx, f2[0], env, None, &mut fuel).unwrap();
        let f3 = parse_file(&mut ctx, "t.lrp", "(+ 1 2)").unwrap();
        let mut h2 = Handler::new();
        h2.overrides.push(("+".to_string(), cl));
        let v = eval(&mut ctx, f3[0], env, Some(&mut h2), &mut fuel).unwrap();
        assert_eq!(val_string(&ctx, v), "999");
        assert_eq!(h2.n("+"), 1);
    }

    #[test]
    fn zero_ambient_globals() {
        let mut ctx = Ctx::new();
        let forms = parse_file(&mut ctx, "t.lrp", "nosuch-var").unwrap();
        let env = std_env(&mut ctx);
        let mut fuel = Fuel::default();
        let e = eval(&mut ctx, forms[0], env, None, &mut fuel).unwrap_err();
        let line = e.line(&ctx);
        assert!(line.starts_with("ERR|E101|"), "{}", line);
        assert!(line.contains("nosuch-var"), "{}", line);

        let mut ctx = Ctx::new();
        let forms = parse_file(&mut ctx, "t.lrp", "(+ 1 2)").unwrap();
        let env = empty_env(&mut ctx);
        let mut fuel = Fuel::default();
        let e = eval(&mut ctx, forms[0], env, None, &mut fuel).unwrap_err();
        assert!(e.line(&ctx).starts_with("ERR|E101|"));
    }

    #[test]
    fn eval_basics() {
        let mut ctx = Ctx::new();
        assert_eq!(run_str(&mut ctx, "(let [fib (fn [n] (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2)))))] (fib 10))"), "55");
        let mut ctx = Ctx::new();
        assert_eq!(run_str(&mut ctx, "`(1 $@'(2 3) 4)"), "(1 2 3 4)");
        let mut ctx = Ctx::new();
        assert_eq!(run_str(&mut ctx, "(car (cons 1 '(2 3)))"), "1");
        let mut ctx = Ctx::new();
        assert_eq!(run_str(&mut ctx, "(append '(1) '(2 3))"), "(1 2 3)");
    }
}
