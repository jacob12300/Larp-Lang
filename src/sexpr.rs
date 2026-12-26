//! Reader + canonical printer for `.lrp`. Every node carries a `SpanId`
//! whose parent chain preserves macro-expansion provenance.
use crate::*;

#[derive(Clone, Debug)]
pub enum SexpKind {
    Int(i64),
    Float(f64),
    Str(SymId),
    Sym(SymId),
    List(Vec<SexpId>),
    Bracket(Vec<SexpId>),
    Quote(SexpId),
    Quasi(SexpId),
    Unq(SexpId),
    Splice(SexpId),
    Mut(SexpId),
    Move(SexpId),
    Try(SexpId),
    Pair(SexpId, SexpId),
    Splice1(Vec<SexpId>),
    Raw(SymId, SymId), // #name{...}: hook name + verbatim raw text (both interned)
    Value(ValId), // literal runtime value spliced by fexpr-style macro expansion (M0 bridge)
}
pub struct SNode {
    pub kind: SexpKind,
    pub span: SpanId,
}

impl Ctx {
    pub fn kind(&self, id: SexpId) -> &SexpKind {
        &self.sexps[id.0 as usize].kind
    }
    pub fn span(&self, id: SexpId) -> SpanId {
        self.sexps[id.0 as usize].span
    }
    pub fn elems(&self, id: SexpId) -> Vec<SexpId> {
        self.elems_ref(id).to_vec()
    }
    /// Zero-allocation twin of `elems` for read-only traversal.
    pub fn elems_ref(&self, id: SexpId) -> &[SexpId] {
        match self.kind(id) {
            SexpKind::List(e) | SexpKind::Bracket(e) | SexpKind::Splice1(e) => e,
            _ => &[],
        }
    }
    pub fn sym_of(&self, id: SexpId) -> Option<SymId> {
        match self.kind(id) {
            SexpKind::Sym(s) => Some(*s),
            _ => None,
        }
    }
    pub fn int_of(&self, id: SexpId) -> Option<i64> {
        match self.kind(id) {
            SexpKind::Int(v) => Some(*v),
            _ => None,
        }
    }
    pub fn head_sym(&self, id: SexpId) -> Option<SymId> {
        self.elems_ref(id).first().and_then(|h| self.sym_of(*h))
    }
}

/// Structural equality ignoring spans (round-trip test).
pub fn sexp_eq(ctx: &Ctx, a: SexpId, b: SexpId) -> bool {
    use SexpKind::*;
    match (ctx.kind(a), ctx.kind(b)) {
        (Int(x), Int(y)) => x == y,
        (Float(x), Float(y)) => x == y,
        (Str(x), Str(y)) => x == y,
        (Sym(x), Sym(y)) => x == y,
        (List(x), List(y)) | (Bracket(x), Bracket(y)) | (Splice1(x), Splice1(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| sexp_eq(ctx, *p, *q))
        }
        (Quote(x), Quote(y)) | (Quasi(x), Quasi(y)) | (Unq(x), Unq(y)) | (Splice(x), Splice(y))
        | (Mut(x), Mut(y)) | (Move(x), Move(y)) | (Try(x), Try(y)) => sexp_eq(ctx, *x, *y),
        (Pair(x1, y1), Pair(x2, y2)) => sexp_eq(ctx, *x1, *x2) && sexp_eq(ctx, *y1, *y2),
        (Raw(n1, t1), Raw(n2, t2)) => n1 == n2 && t1 == t2,
        (Value(x), Value(y)) => x == y,
        _ => false,
    }
}

/// Canonical printer: stable, round-trippable `.lrp`.
pub fn fmt(ctx: &Ctx, id: SexpId) -> String {
    let mut s = String::new();
    fmt_into(ctx, id, &mut s);
    s
}
fn fmt_into(ctx: &Ctx, id: SexpId, out: &mut String) {
    use SexpKind::*;
    match ctx.kind(id) {
        Int(v) => out.push_str(&v.to_string()),
        Float(v) => {
            let mut t = format!("{}", v);
            if !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit() || b == b'-') {
                t.push_str(".0"); // keep float-ness through re-parse
            }
            out.push_str(&t);
        }
        Str(s) => {
            out.push('"');
            for c in ctx.sym_name(*s).chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\t' => out.push_str("\\t"),
                    '\r' => out.push_str("\\r"),
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        Sym(s) => out.push_str(ctx.sym_name(*s)),
        List(es) => fmt_seq(ctx, es, '(', ')', out),
        Bracket(es) => fmt_seq(ctx, es, '[', ']', out),
        Splice1(es) => {
            out.push_str("#");
            fmt_seq(ctx, es, '(', ')', out);
        }
        Quote(x) => { out.push('\''); fmt_into(ctx, *x, out); }
        Quasi(x) => { out.push('`'); fmt_into(ctx, *x, out); }
        Unq(x) => { out.push('$'); fmt_into(ctx, *x, out); }
        Splice(x) => { out.push_str("$@"); fmt_into(ctx, *x, out); }
        Mut(x) => { out.push('~'); fmt_into(ctx, *x, out); }
        Move(x) => { out.push('^'); fmt_into(ctx, *x, out); }
        Try(x) => { fmt_into(ctx, *x, out); out.push('?'); }
        Pair(a, b) => {
            out.push('(');
            fmt_into(ctx, *a, out);
            out.push_str(" . ");
            fmt_into(ctx, *b, out);
            out.push(')');
        }
        Raw(n, t) => out.push_str(&format!("#{}{{{}}}", ctx.sym_name(*n), ctx.sym_name(*t))),
        Value(v) => out.push_str(&crate::eval::val_string(ctx, *v)),
    }
}
fn fmt_seq(ctx: &Ctx, es: &[SexpId], open: char, close: char, out: &mut String) {
    out.push(open);
    for (i, e) in es.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        fmt_into(ctx, *e, out);
    }
    out.push(close);
}

const MAX_DEPTH: u32 = 512;

struct P<'a> {
    ctx: &'a mut Ctx,
    src: &'a str,
    b: &'a [u8],
    i: usize,
    file: u32,
    depth: u32,
}
pub fn parse_file(ctx: &mut Ctx, name: &str, src: &str) -> LResult<Vec<SexpId>> {
    let file = ctx.files.len() as u32;
    ctx.files.push(FileSrc { name: name.to_string(), src: src.to_string() });
    let mut p = P { ctx, src, b: src.as_bytes(), i: 0, file, depth: 0 };
    let mut out = Vec::new();
    loop {
        p.skip();
        if p.i >= p.b.len() {
            break;
        }
        out.push(p.expr()?);
    }
    Ok(out)
}
impl<'a> P<'a> {
    fn err(&mut self, code: &'static str, rule: &'static str, st: usize, en: usize, msg: String) -> Err {
        let sp = self.ctx.mk_span(self.file, st as u32, en as u32, NO_SPAN);
        Err::new(code, sp, rule, msg)
    }
    fn node(&mut self, k: SexpKind, st: usize, en: usize) -> SexpId {
        let sp = self.ctx.mk_span(self.file, st as u32, en as u32, NO_SPAN);
        self.ctx.alloc_sexp(k, sp)
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn peek_n(&self, n: usize) -> Option<u8> {
        self.b.get(self.i + n).copied()
    }
    fn skip(&mut self) {
        loop {
            match self.peek() {
                Some(c) if c.is_ascii_whitespace() => self.i += 1,
                Some(b';') => {
                    while let Some(c) = self.peek() {
                        if c == b'\n' {
                            break;
                        }
                        self.i += 1;
                    }
                }
                _ => break,
            }
        }
    }
    fn enter(&mut self, at: usize) -> LResult<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            self.depth -= 1;
            return Err(self.err("E006", "too-deep", at, at + 1, "nesting too deep".into()));
        }
        Ok(())
    }
    fn expr(&mut self) -> LResult<SexpId> {
        self.skip();
        let start = self.i;
        let (mut id, terminated) = self.primary()?;
        if terminated {
            while self.peek() == Some(b'?') {
                self.i += 1;
                id = self.node(SexpKind::Try(id), start, self.i);
            }
        }
        Ok(id)
    }
    fn wrap(&mut self, start: usize, f: fn(SexpId) -> SexpKind) -> LResult<(SexpId, bool)> {
        self.enter(start)?;
        let inner = self.expr();
        self.depth -= 1;
        let inner = inner?;
        Ok((self.node(f(inner), start, self.i), false))
    }
    fn primary(&mut self) -> LResult<(SexpId, bool)> {
        let start = self.i;
        let c = match self.peek() {
            Some(c) => c,
            None => return Err(self.err("E005", "unexpected-eof", start, start, "unexpected end of input".into())),
        };
        match c {
            b'(' => {
                self.i += 1;
                self.enter(start)?;
                let es = self.seq(b'(', start);
                self.depth -= 1;
                Ok((self.node(SexpKind::List(es?), start, self.i), true))
            }
            b'[' => {
                self.i += 1;
                self.enter(start)?;
                let es = self.seq(b'[', start);
                self.depth -= 1;
                Ok((self.node(SexpKind::Bracket(es?), start, self.i), true))
            }
            b')' | b']' | b'}' => {
                Err(self.err("E002", "stray-close", start, start + 1, format!("stray '{}'", c as char)))
            }
            b'"' => Ok((self.string(start)?, true)),
            b'\'' => { self.i += 1; self.wrap(start, SexpKind::Quote) }
            b'`' => { self.i += 1; self.wrap(start, SexpKind::Quasi) }
            b'$' => {
                self.i += 1;
                if self.peek() == Some(b'@') {
                    self.i += 1;
                    self.wrap(start, SexpKind::Splice)
                } else {
                    self.wrap(start, SexpKind::Unq)
                }
            }
            b'~' | b'^' if self.peek_n(1).map_or(false, starts_expr) => {
                self.i += 1;
                if c == b'~' {
                    self.wrap(start, SexpKind::Mut)
                } else {
                    self.wrap(start, SexpKind::Move)
                }
            }
            b'#' => self.hash(start),
            _ if c.is_ascii_digit()
                || (c == b'.' && self.peek_n(1).map_or(false, |d| d.is_ascii_digit()))
                || ((c == b'-' || c == b'+')
                    && (self.peek_n(1).map_or(false, |d| d.is_ascii_digit())
                        || (self.peek_n(1) == Some(b'.') && self.peek_n(2).map_or(false, |d| d.is_ascii_digit())))) =>
            {
                Ok((self.number(start)?, false))
            }
            _ => Ok((self.symbol(start)?, false)),
        }
    }
    fn seq(&mut self, open: u8, start: usize) -> LResult<Vec<SexpId>> {
        let close = if open == b'(' { b')' } else { b']' };
        let mut out = Vec::new();
        loop {
            self.skip();
            match self.peek() {
                None => {
                    return Err(self.err("E001", "unclosed-delim", start, start + 1,
                        format!("unclosed '{}'", open as char)));
                }
                Some(ch) if ch == close => {
                    self.i += 1;
                    break;
                }
                Some(ch @ (b')' | b']' | b'}')) => {
                    return Err(self.err("E002", "mismatch-delim", self.i, self.i + 1,
                        format!("expected '{}' found '{}'", close as char, ch as char)));
                }
                Some(_) => out.push(self.expr()?),
            }
        }
        Ok(out)
    }
    fn string(&mut self, start: usize) -> LResult<SexpId> {
        self.i += 1; // opening quote
        let mut buf: Vec<u8> = Vec::new();
        loop {
            match self.peek() {
                None => return Err(self.err("E004", "unterminated-string", start, self.i, "unterminated string".into())),
                Some(b'"') => {
                    self.i += 1;
                    break;
                }
                Some(b'\\') => {
                    let e = self.peek_n(1);
                    let v = match e {
                        Some(b'n') => b'\n',
                        Some(b't') => b'\t',
                        Some(b'r') => b'\r',
                        Some(b'"') => b'"',
                        Some(b'\\') => b'\\',
                        Some(b'0') => 0,
                        _ => return Err(self.err("E005", "bad-escape", self.i, self.i + 2, "bad string escape".into())),
                    };
                    buf.push(v);
                    self.i += 2;
                }
                Some(ch) => {
                    buf.push(ch);
                    self.i += 1;
                }
            }
        }
        let s = String::from_utf8_lossy(&buf).into_owned();
        let sym = self.ctx.intern(&s);
        Ok(self.node(SexpKind::Str(sym), start, self.i))
    }
    fn hash(&mut self, start: usize) -> LResult<(SexpId, bool)> {
        self.i += 1; // '#'
        if self.peek() == Some(b'(') {
            self.i += 1;
            self.enter(start)?;
            let es = self.seq(b'(', start);
            self.depth -= 1;
            return Ok((self.node(SexpKind::Splice1(es?), start, self.i), true));
        }
        let ns = self.i;
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == b'_' || c == b'-' {
                self.i += 1;
            } else {
                break;
            }
        }
        if self.i == ns || self.peek() != Some(b'{') {
            return Err(self.err("E003", "bad-raw", start, (self.i + 1).min(self.b.len()),
                "malformed #name{...} or #(...)".into()));
        }
        let name = self.ctx.intern(&self.src[ns..self.i]);
        self.i += 1; // '{'
        let rs = self.i;
        while let Some(c) = self.peek() {
            if c == b'}' {
                break;
            }
            self.i += 1;
        }
        if self.peek().is_none() {
            return Err(self.err("E003", "bad-raw", start, self.i, "unclosed #name{".into()));
        }
        let raw = self.ctx.intern(&self.src[rs..self.i]);
        self.i += 1; // '}'
        Ok((self.node(SexpKind::Raw(name, raw), start, self.i), true))
    }
    fn number(&mut self, start: usize) -> LResult<SexpId> {
        if matches!(self.peek(), Some(b'+') | Some(b'-')) {
            self.i += 1;
        }
        loop {
            match self.peek() {
                Some(c) if c.is_ascii_alphanumeric() || c == b'.' || c == b'_' => self.i += 1,
                Some(c @ (b'+' | b'-')) if self.i > start && matches!(self.b[self.i - 1], b'e' | b'E' | b'p' | b'P') => {
                    let _ = c;
                    self.i += 1;
                }
                _ => break,
            }
        }
        // Parse straight from the source slice; only `_`-grouped
        // tokens need a cleaned copy (and failures an owned message).
        fn num_value(s: &str) -> Result<SexpKind, ()> {
            let (neg, mag) = if let Some(r) = s.strip_prefix('-') {
                (true, r)
            } else {
                (false, s.strip_prefix('+').unwrap_or(s))
            };
            if let Some(hex) = mag.strip_prefix("0x").or_else(|| mag.strip_prefix("0X")) {
                return i64::from_str_radix(hex, 16).map(|v| SexpKind::Int(if neg { -v } else { v })).map_err(|_| ());
            }
            if s.contains('.') || s.contains('e') || s.contains('E') {
                return s.parse::<f64>().map(SexpKind::Float).map_err(|_| ());
            }
            match s.parse::<i64>() {
                Ok(v) => Ok(SexpKind::Int(v)),
                Err(_) => s.parse::<f64>().map(SexpKind::Float).map_err(|_| ()),
            }
        }
        let tok = &self.src[start..self.i];
        let owned: String;
        let text: &str = if tok.contains('_') {
            owned = tok.chars().filter(|c| *c != '_').collect();
            &owned
        } else {
            tok
        };
        match num_value(text) {
            Ok(kind) => Ok(self.node(kind, start, self.i)),
            Err(()) => {
                let m = format!("bad number {}", tok);
                Err(self.err("E005", "bad-number", start, self.i, m))
            }
        }
    }
    fn symbol(&mut self, start: usize) -> LResult<SexpId> {
        while let Some(c) = self.peek() {
            if c.is_ascii_whitespace() || matches!(c, b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'"' | b'\'' | b';') {
                break;
            }
            self.i += 1;
        }
        if self.i == start {
            return Err(self.err("E005", "bad-token", start, start + 1, "unexpected character".into()));
        }
        let s = self.ctx.intern(&self.src[start..self.i]);
        Ok(self.node(SexpKind::Sym(s), start, self.i))
    }
}
fn starts_expr(c: u8) -> bool {
    !c.is_ascii_whitespace() && !matches!(c, b')' | b']' | b'}' | b';')
}

#[cfg(test)]
mod tests {
    use super::*;
    const GT: &str = r#";; Stage-0 macro: quasiquote `, unquote $, splice $@
(meta with [(name expr) & body]
  `(do (def $name $expr) (defer (close ^$name)) $@body))

;; Stage-0 W7-isolated guarded cell (pure lexical closure, no special `must` primitive)
(meta guarded-cell [init pred]
  (let [c (cell init)]
    (list (fn [] (read c))
          (fn [cand] (if (pred cand) (swap c cand) 'rejected)))))

(type pte :tight (present u1) (rw u1) (user u1) (flags u9) (pfn u40) (res u12))
(type entity (alive u1) (team u2) (kind u5) (id usize))
(type pkt (magic u32le) (kind u8) (_ u8) (len u16le) (ts u64le))

(fn fib [(n u64)] u64
  (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2)))))

(fn step [(n u32) (~p (soa n part)) (v (soa n part)) (dt f32)] ()
  (for i n (set (p i) (+ (p i) (* (v i) dt)))))

(fn copy-file [(path [u8]) (~fs Fs)] (() | Err)
  (with (f (open path ~fs)?)
    (read-all f)))

(const sin-lut [256]f32 :section ".rodata" #(build-sin-table 256))

#raw{select name from users where active}
"#;

    #[test]
    fn round_trip() {
        let mut ctx = Ctx::new();
        let f1 = parse_file(&mut ctx, "gt.lrp", GT).unwrap();
        let s1 = f1.iter().map(|f| fmt(&ctx, *f)).collect::<Vec<_>>().join("\n");
        let f2 = parse_file(&mut ctx, "gt.lrp", &s1).unwrap();
        assert_eq!(f1.len(), f2.len());
        for (a, b) in f1.iter().zip(f2.iter()) {
            assert!(sexp_eq(&ctx, *a, *b), "structural mismatch");
        }
        let s2 = f2.iter().map(|f| fmt(&ctx, *f)).collect::<Vec<_>>().join("\n");
        assert_eq!(s1, s2);
        for needle in [
            "#(build-sin-table 256)",
            "#raw{select name from users where active}",
            "~fs",
            "^$name",
            "(() | Err)",
            "(open path ~fs)?",
            ":tight",
        ] {
            assert!(s1.contains(needle), "missing {} in:\n{}", needle, s1);
        }
        assert!(s1.contains("[256] f32"), "{}", s1);
    }

    #[test]
    fn parse_errors() {
        let cases = [
            ("(a b", "ERR|E001|t.lrp:1:1|unclosed-delim|"),
            ("[a b)", "ERR|E002|t.lrp:1:5|mismatch-delim|"),
            ("#raw{abc", "ERR|E003|t.lrp:1:1|bad-raw|"),
            (")", "ERR|E002|t.lrp:1:1|stray-close|"),
            ("#xyz", "ERR|E003|t.lrp:1:1|bad-raw|"),
            ("\"abc", "ERR|E004|t.lrp:1:1|unterminated-string|"),
        ];
        for (src, want) in cases {
            let mut ctx = Ctx::new();
            let e = parse_file(&mut ctx, "t.lrp", src).unwrap_err();
            let line = e.line(&ctx);
            assert!(line.starts_with(want), "{} !~ {}", line, want);
        }
    }
}
