//! M1 mandatory acceptance tests: every snippet is checked, emitted to C11,
//! compiled with `cc -std=c11 -Wall -Wextra -Werror -O2` (via `larp run`)
//! and executed. Exit code 0 means all inline `(check ...)` forms passed
//! and `main` returned 0.
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static SEQ: AtomicUsize = AtomicUsize::new(0);

fn cli(src: &str, cmd: &str) -> Output {
    let n = SEQ.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!("larp-m1-{}-{}.lrp", std::process::id(), n));
    std::fs::write(&path, src).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_larp"))
        .arg(cmd)
        .arg(&path)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&path);
    out
}
fn text(o: &Output) -> String {
    format!(
        "code={:?}\nstdout:\n{}\nstderr:\n{}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}
fn runs_ok(src: &str) -> String {
    let o = cli(src, "run");
    assert_eq!(o.status.code(), Some(0), "run failed:\n{}", text(&o));
    String::from_utf8_lossy(&o.stdout).into_owned()
}
fn emit_src(src: &str) -> String {
    let o = cli(src, "emit-c");
    assert_eq!(o.status.code(), Some(0), "emit-c failed:\n{}", text(&o));
    String::from_utf8_lossy(&o.stdout).into_owned()
}
fn check_err(src: &str, code: &str) -> String {
    let o = cli(src, "check");
    let t = text(&o);
    assert_ne!(o.status.code(), Some(0), "expected {} failure:\n{}", code, t);
    assert!(t.contains(&format!("|{}|", code)), "expected {}:\n{}", code, t);
    t
}

// ---- Mandatory 10 (cleanliness) + fib ------------------------------------

#[test]
fn fib20_clean_c() {
    runs_ok(
        r#"
(fn fib [(n u64)] u64
  (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2)))))
(check (= (fib 20) 6765))
(fn main [] i32 0)
"#,
    );
}

// ---- Mandatory 3: layouts -------------------------------------------------

#[test]
fn layouts_static_asserts() {
    let c = emit_src(
        r#"
(type pte :tight (present u1) (rw u1) (user u1) (flags u9) (pfn u40) (res u12))
(type entity :tight (alive u1) (team u2) (kind u5) (id usize))
(type entity-aligned (alive u1) (team u2) (kind u5) (_ [7]u8) (id usize))
(type pkt (magic u32le) (kind u8) (_ u8) (len u16le) (ts u64le))
(fn main [] i32 0)
"#,
    );
    assert!(c.contains("_Static_assert(sizeof(larp_pte) == 8"), "pte:\n{}", c);
    assert!(c.contains("_Static_assert(sizeof(larp_entity) == 9"), "entity tight:\n{}", c);
    assert!(c.contains("_Static_assert(sizeof(larp_entity_aligned) == 16"), "entity-aligned:\n{}", c);
    assert!(c.contains("_Static_assert(sizeof(larp_pkt) == 16"), "pkt:\n{}", c);
}

#[test]
fn layout_values() {
    // flags u9 given 600 stores 88; pkt u32le round-trips 0x01020304.
    runs_ok(
        r#"
(type pte :tight (present u1) (rw u1) (user u1) (flags u9) (pfn u40) (res u12))
(type pkt (magic u32le) (kind u8) (_ u8) (len u16le) (ts u64le))
(check (= (get (pte 1 0 1 600 305419896 7) flags) 88))
(check (= (get (pkt 16909060 3 4660 2) magic) 16909060))
(check (= (get (pkt 16909060 3 4660 2) len) 4660))
(fn main [] i32 0)
"#,
    );
}

#[test]
fn layout_missing_pad_e014() {
    let t = check_err(
        r#"
(type entity (alive u1) (team u2) (kind u5) (id usize))
(fn main [] i32 0)
"#,
        "E014",
    );
    assert!(t.contains("7 pad"), "names exact pad bytes:\n{}", t);
}

// ---- Mandatory 7: arithmetic ----------------------------------------------

#[test]
fn arithmetic_wrap_saturate_shifts() {
    runs_ok(
        r#"
(fn w [(a u8) (b u8)] u8 (+% a b))
(fn ws [(a u8) (b u8)] u8 (+| a b))
(fn ss [(a u8) (b u8)] u8 (-| a b))
(fn sh [(a u32) (b u32)] u32 (shl a b))
(fn sr [(a u32) (b u32)] u32 (lsr a b))
(fn sa [(a i32) (b u32)] i32 (asr a b))
(check (= (w 200 100) 44))
(check (= (ws 200 100) 255))
(check (= (ss 3 5) 0))
(check (= (sh 1 3) 8))
(check (= (sr 256 4) 16))
(check (= (sa -256 4) -16))
(fn main [] i32 0)
"#,
    );
}

#[test]
fn arithmetic_traps() {
    let over = r#"
(fn t [(a u8) (b u8)] u8 (+ a b))
(fn main [] i32 (as (t 200 100) i32))
"#;
    let o = cli(over, "run");
    assert_ne!(o.status.code(), Some(0), "overflow must trap:\n{}", text(&o));
    let dz = r#"
(fn d [(a u32) (b u32)] u32 (/ a b))
(fn main [] i32 (as (d 4 0) i32))
"#;
    let o = cli(dz, "run");
    assert_ne!(o.status.code(), Some(0), "div-by-zero must trap:\n{}", text(&o));
}

#[test]
fn narrowed_access_no_bounds_check() {
    let c = emit_src(
        r#"
(fn sum [(n u32) (p (soa n u32))] u32
  (let [s (as 0 u32)]
    (for i n (set s (+ s (p i))))
    s))
(fn main [] i32 0)
"#,
    );
    assert!(!c.contains("larp_trap_bounds();"), "narrowed access must elide bounds check:\n{}", c);
    // and the un-narrowed form must keep the check
    let c2 = emit_src(
        r#"
(fn get [(p (soa 64 u32)) (i u32)] u32 (p i))
(fn main [] i32 0)
"#,
    );
    assert!(c2.contains("larp_trap_bounds();"), "unnarrowed access keeps check:\n{}", c2);
}

// ---- Mandatory 4: SoA ------------------------------------------------------

#[test]
fn soa_bit_columns() {
    runs_ok(
        r#"
(fn fill64 [(~p (soa 64 u1))] u32
  (for i 64 (set (p i) 1))
  0)
(fn count64 [(p (soa 64 u1))] u32
  (let [s (as 0 u32)]
    (for i 64 (set s (+ s (as (p i) u32))))
    s))
(fn main [] i32
  (let [p (soa 64 u1)]
    (fill64 ~p)
    (if (= (count64 p) 64) 0 1)))
"#,
    );
}

#[test]
fn soa_odd_width_masking() {
    // u9 column: :fast (next-pow2 slot) and :tight (bit-straddling) both mask to 511.
    runs_ok(
        r#"
(fn probe-fast [(~p (soa 4 u9))] u32
  (set (p 0) 1023)
  (set (p 1) 511)
  (as (p 0) u32))
(fn probe-tight [(~p (soa 4 u9 :tight))] u32
  (set (p 3) 1023)
  (as (p 3) u32))
(fn main [] i32
  (let [p (soa 4 u9)]
    (if (= (probe-fast ~p) 511)
      (let [q (soa 4 u9 :tight)]
        (if (= (probe-tight ~q) 511) 0 1))
      2)))
"#,
    );
}

#[test]
fn step_particle_loop_exact() {
    runs_ok(
        r#"
(type part (x f32) (y f32))
(fn step [(n u32) (~p (soa n part)) (v (soa n part)) (dt f32)] ()
  (for i n (do (set (get (p i) x) (+ (get (p i) x) (* (get (v i) x) dt)))
               (set (get (p i) y) (+ (get (p i) y) (* (get (v i) y) dt))))))
(fn main [] i32
  (let [n (as 3 u32) p (soa n part) v (soa n part)]
    (set (get (p 0) x) 1.0) (set (get (p 0) y) 2.0)
    (set (get (p 1) x) 0.5) (set (get (p 1) y) -1.0)
    (set (get (p 2) x) 4.0) (set (get (p 2) y) 0.25)
    (set (get (v 0) x) 2.0) (set (get (v 0) y) 4.0)
    (set (get (v 1) x) 1.0) (set (get (v 1) y) 2.0)
    (set (get (v 2) x) -8.0) (set (get (v 2) y) 1.0)
    (step n ~p v 0.5)
    (if (= (get (p 0) x) 2.0)
      (if (= (get (p 0) y) 4.0)
        (if (= (get (p 1) x) 1.0)
          (if (= (get (p 1) y) 0.0)
            (if (= (get (p 2) x) 0.0)
              (if (= (get (p 2) y) 0.75) 0 6)
              5)
            4)
          3)
        2)
      1)))
"#,
    );
}

// ---- Mandatory 8: sums -----------------------------------------------------

#[test]
fn sums_round_trip() {
    runs_ok(
        r#"
(fn f [(x u32)] (u32 | u8) (if (= x 0) (err 9) (ok x)))
(fn g [(x u32)] u32 (match (f x) (ok v v) (err e (as e u32))))
(fn h [(x u32)] (u32 | ()) (if (= x 0) (none) (some x)))
(fn k [(x u32)] u32 (match (h x) (some v v) (none _ 77)))
(fn via [(x u32)] (u32 | u8) (let [v (f x)?] (ok v)))
(fn via2 [(x u32)] (u32 | ()) (let [v (h x)?] (some v)))
(check (= (g 5) 5))
(check (= (g 0) 9))
(check (= (k 0) 77))
(check (= (k 3) 3))
(check (= (match (via 0) (ok v v) (err e (as e u32))) 9))
(check (= (match (via 4) (ok v v) (err e (as e u32))) 4))
(check (= (match (via2 0) (some v v) (none _ (as 55 u32))) 55))
(check (= (match (via2 4) (some v v) (none _ (as 55 u32))) 4))
(fn main [] i32 0)
"#,
    );
}

// ---- Mandatory 1: macro + defer inside Stage-1 fn --------------------------

#[test]
fn macro_defer_lifo() {
    // `with` expands inside the Stage-1 body to def+defer; defers run LIFO
    // on both normal return and early return: acc digit order proves it
    // (21 = inner-then-outer on normal path, 2121 across both calls).
    runs_ok(
        r#"
(meta with [(name expr) & body] `(do (def $name $expr) (defer (close ^$name ~s)) $@body))
(type st (acc u32))
(fn close [(x u32) (~s st)] () (set (get s acc) (+ (* (get s acc) 10) x)))
(fn work [(~s st) (fail bool)] u32
  (with (a (as 1 u32))
    (with (b (as 2 u32))
      (if fail (return 7) (as 0 u32)))
    (return 5))
  0)
(fn main [] i32
  (let [s (st 0)]
    (def r1 (work ~s (= 1 2)))
    (def r2 (work ~s (= 1 1)))
    (if (= (get s acc) 2121)
      (if (= (+ r1 r2) 12) 0 1)
      2)))
"#,
    );
}

#[test]
fn defer_on_try_early_return() {
    // `?` early-return also flushes defers (LIFO): acc must end at 21.
    runs_ok(
        r#"
(meta with [(name expr) & body] `(do (def $name $expr) (defer (close ^$name ~s)) $@body))
(type st (acc u32))
(fn close [(x u32) (~s st)] () (set (get s acc) (+ (* (get s acc) 10) x)))
(fn maybe [(x u32)] (u32 | u8) (if (= x 0) (err 3) (ok x)))
(fn work [(~s st) (x u32)] (u32 | u8)
  (with (a (as 1 u32))
    (with (b (as 2 u32))
      (let [v (maybe x)?] (return (ok (+ v (as a u32) (as b u32)))))))
  (err 0))
(fn main [] i32
  (let [s (st 0)]
    (def r (work ~s 0))
    (if (= (get s acc) 21)
      (if (= (match r (ok v v) (err e (as e u32))) 3) 0 1)
      2)))
"#,
    );
}

// ---- Mandatory 2: error provenance ------------------------------------------

#[test]
fn macro_error_provenance() {
    let src = r#"
(meta badm [(a b)] `(+ $a $b))
(fn badm-user [(x u32) (y u64)] u32 (badm (x y)))
(fn main [] i32 0)
"#;
    let t = check_err(src, "E015");
    let loc = t.split('|').nth(2).unwrap_or("");
    assert!(loc.contains('+'), "call+def spans joined:\n{}", t);
    assert!(loc.contains(":2:"), "def span present:\n{}", t);
    assert!(loc.contains(":3:"), "call-site span present:\n{}", t);
}

// ---- Mandatory 5: Stage-0 splice const --------------------------------------

#[test]
fn sin_lut_const_section() {
    let src = r#"
(def spoly (fn [z] (let [z2 (* z z)] (* z (+ 1.0 (* z2 (+ -0.16666666666666666 (* z2 (+ 0.008333333333333333 (* z2 (+ -0.0001984126984126984 (* z2 (+ 0.0000027557319223985893 (* z2 (+ -0.00000002505210838544172 (* z2 0.00000000016059043836821613))))))))))))))))
(def sred (fn [a] (if (> a 1.5707963267948966) (spoly (- 3.141592653589793 a)) (spoly a))))
(def sin1 (fn [i] (let [x (* i 0.024543692606170259)] (if (> x 3.141592653589793) (- (sred (- x 3.141592653589793))) (sred x)))))
(def tab (fn [i acc] (if (= i 256) acc (tab (+ i 1) (append acc (list (sin1 i)))))))
(def build-sin-table (fn [n] (tab 0 ())))
(const sin-lut [256]f32 :section ".rodata" #(build-sin-table 256))
(fn main [] i32 0)
"#;
    let c = emit_src(src);
    assert!(c.contains("section(\".rodata\")"), "rodata section:\n{}", &c[..c.len().min(2000)]);
    let start = c.find("larp_sin_lut").expect("sin-lut decl");
    let init = &c[start..];
    let open = init.find('{').unwrap();
    let close = init[open..].find('}').unwrap() + open;
    let vals: Vec<f64> = init[open + 1..close]
        .split(',')
        .map(|s| s.trim().trim_end_matches('f').parse::<f64>().expect("float literal"))
        .collect();
    assert_eq!(vals.len(), 256, "256 entries");
    for (i, v) in vals.iter().enumerate() {
        let expect = (((i as f64) * (2.0 * std::f64::consts::PI / 256.0)).sin() as f32) as f64;
        let got = ((*v) as f32) as f64;
        assert!((expect - got).abs() < 1e-5, "sin[{}] expect {} got {}", i, expect, got);
    }
    runs_ok(src);
}

// ---- Mandatory 6: reflection ------------------------------------------------

#[test]
fn reflection_field_sum() {
    // (field-info pkt) at Stage 0 sums non-pad field bits (32+8+16+64=120);
    // the spliced const is then verified by a Stage-1 check.
    runs_ok(
        r#"
(type pkt (magic u32le) (kind u8) (_ u8) (len u16le) (ts u64le))
(def rb (fn [r] (car (cdr (cdr (cdr (cdr r)))))))
(def fi (field-info (quote pkt)))
(const pkt-bits u32 #(+ (rb (car fi)) (rb (car (cdr fi))) (rb (car (cdr (cdr fi)))) (rb (car (cdr (cdr (cdr fi)))))))
(check (= pkt-bits 120))
(fn main [] i32 0)
"#,
    );
}

// ---- Mandatory 9: negative suite --------------------------------------------

#[test]
fn negatives() {
    // E006 raw pointer without ~sys
    check_err("(fn bad [(p ptr)] u32 0)\n(fn main [] i32 0)\n", "E006");
    // E012 arity
    check_err("(fn g [(a u32) (b u32)] u32 a)\n(fn bad [] u32 (g 1))\n(fn main [] i32 0)\n", "E012");
    // E015 width mismatch, no implicit widening
    check_err("(fn bad [(a u32) (b u64)] u32 (+ a b))\n(fn main [] i32 0)\n", "E015");
    // E016 literal out of range
    check_err("(fn bad [] u8 300)\n(fn main [] i32 0)\n", "E016");
    // E017 shape: field access on a scalar
    check_err("(fn bad [(x u32)] u32 (get x foo))\n(fn main [] i32 0)\n", "E017");
    // E020 aliasing a ~ param twice in one call
    check_err(
        "(fn g [(~a (soa 4 u32)) (~b (soa 4 u32))] u32 0)\n(fn bad [(~p (soa 4 u32))] u32 (g ~p ~p))\n(fn main [] i32 0)\n",
        "E020",
    );
    // E021 linear leak: ^r never consumed
    check_err("(type res :linear (v u32))\n(fn bad [(^r res)] u32 0)\n(fn main [] i32 0)\n", "E021");
    // E021 linear double-move
    check_err(
        "(type res :linear (v u32))\n(type st (acc u32))\n(fn sink [(x res) (~s st)] () ())\n(fn bad [(^r res) (~s st)] u32 (do (sink r ~s) (sink r ~s) 0))\n(fn main [] i32 0)\n",
        "E021",
    );
    // E022 address of u1 SoA element
    check_err(
        "(fn take [(~x u1)] u1 x)\n(fn bad [(~p (soa 64 u1))] u1 (take ~(p 0)))\n(fn main [] i32 0)\n",
        "E022",
    );
    // E022 address of :tight field
    check_err(
        "(type ent :tight (a u1) (b u7))\n(fn take [(~x u1)] u1 x)\n(fn bad [(~e ent)] u1 (take ~(get e a)))\n(fn main [] i32 0)\n",
        "E022",
    );
    // E023 non-exhaustive match
    check_err("(fn bad [(y (u32 | u8))] u32 (match y (ok v v)))\n(fn main [] i32 0)\n", "E023");
    // E025 storing a ~ reference in a struct
    check_err(
        "(type holder (v u32))\n(fn bad [(~p (soa 4 u32)) (~h holder)] u32 (do (set (get h v) ~p) 0))\n(fn main [] i32 0)\n",
        "E025",
    );
    // E010 undefined function (sanity)
    check_err("(fn bad [] u32 (nosuchfn 1))\n(fn main [] i32 0)\n", "E010");
}
