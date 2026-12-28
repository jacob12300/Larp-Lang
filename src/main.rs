use larp::{Ctx, Fuel};
use larp::{agent, check, elf, emit_c, eval, opt, sexpr, x64};
use std::process::exit;

fn fail(msg: String) -> ! {
    eprintln!("{}", msg);
    exit(1);
}
fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c == '|' || c == '\n' { ' ' } else { c }).collect()
}

fn usage() -> ! {
    fail("ERR|E000|-:0:0|usage|usage: larp parse|fmt|expand|eval|check|emit-c|build|run|spec|xray|ctx|patch [flags] file".to_string());
}

/// Exit status preserving signal deaths: normal exit code, else 128+signal
/// (shell convention) so traps stay distinguishable through `larp run`.
fn exit_status(st: &std::process::ExitStatus) -> i32 {
    if let Some(c) = st.code() {
        return c;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(s) = st.signal() {
            return 128 + s;
        }
    }
    1
}

struct Opts {
    out: Option<String>,
    freestanding: bool,
    entry: Option<String>,
    emit_c_flag: bool,
    native: bool,
    no_opt: bool,
    avx2: bool,
    target: Option<String>,
    with_eval: bool,
    timings: bool,
}

/// Peak RSS (VmHWM) in MB from /proc/self/status; 0.0 if unavailable.
fn vm_hwm_mb() -> f64 {
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest.trim().trim_end_matches(" kB").trim().parse().unwrap_or(0.0);
                return kb / 1024.0;
            }
        }
    }
    0.0
}

/// Print per-phase build timings to stderr (see `larp build --timings`).
fn print_timings(when: bool, parse: std::time::Duration, opt: std::time::Duration, emit: std::time::Duration, write: std::time::Duration, total: std::time::Duration) {
    if !when {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let ms = |ns: u64| ns as f64 / 1e6;
    eprintln!("timing parse {:.2}ms", parse.as_secs_f64() * 1e3);
    eprintln!("timing expand {:.2}ms", ms(larp::check::EXPAND_NS.load(Relaxed)));
    eprintln!("timing check {:.2}ms", ms(larp::check::CHECK_NS.load(Relaxed)));
    eprintln!("timing ir {:.2}ms", ms(larp::check::IR_NS.load(Relaxed)));
    eprintln!("timing opt {:.2}ms", opt.as_secs_f64() * 1e3);
    eprintln!("timing regalloc {:.2}ms", ms(larp::regalloc::REGALLOC_NS.load(Relaxed)));
    eprintln!("timing emit {:.2}ms", emit.as_secs_f64() * 1e3);
    eprintln!("timing write {:.2}ms", write.as_secs_f64() * 1e3);
    eprintln!("timing total {:.2}ms rss {:.1}MB", total.as_secs_f64() * 1e3, vm_hwm_mb());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        usage();
    }
    let cmd = args[1].clone();
    if matches!(cmd.as_str(), "spec" | "xray" | "ctx" | "patch") {
        exit(agent::dispatch(&cmd, &args[2..]));
    }
    if cmd == "live" {
        exit(larp::live::run_cli(&args[2..]));
    }
    if args.len() < 3 {
        usage();
    }
    if !matches!(cmd.as_str(), "parse" | "fmt" | "expand" | "eval" | "check" | "emit-c" | "build" | "run") {
        usage();
    }
    let mut opts = Opts { out: None, freestanding: false, entry: None, emit_c_flag: false, native: false, no_opt: false, avx2: false, target: None, with_eval: false, timings: false };
    let mut path: Option<String> = None;
    let mut i = 2;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-o" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                opts.out = Some(args[i].clone());
            }
            "--freestanding" => opts.freestanding = true,
            "--entry" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                opts.entry = Some(args[i].clone());
            }
            "--emit=c" | "--emit" => {
                if a == "--emit" {
                    i += 1;
                    if i >= args.len() || args[i] != "c" {
                        usage();
                    }
                }
                opts.emit_c_flag = true;
            }
            "--native" => opts.native = true,
            "--no-opt" => opts.no_opt = true,
            "--avx2" => opts.avx2 = true,
            "--opt" => opts.no_opt = false,
            "--with-eval" => opts.with_eval = true,
            "--timings" => opts.timings = true,
            "--target" => {
                i += 1;
                if i >= args.len() {
                    usage();
                }
                opts.target = Some(args[i].clone());
            }
            _ if a.starts_with("--target=") => {
                opts.target = Some(a["--target=".len()..].to_string());
            }
            _ if a.starts_with('-') => usage(),
            _ => {
                if path.is_some() {
                    usage();
                }
                path = Some(a.clone());
            }
        }
        i += 1;
    }
    let path = match path {
        Some(p) => p,
        None => usage(),
    };
    let t_all = std::time::Instant::now();
    let mut src = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => fail(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string()))),
    };
    if opts.with_eval {
        src.push('\n');
        src.push_str(include_str!("rt.lrp"));
        src.push('\n');
    }
    let mut ctx = Ctx::new();
    for a in [&larp::check::EXPAND_NS, &larp::check::CHECK_NS, &larp::check::IR_NS, &larp::regalloc::REGALLOC_NS] {
        a.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    let t_parse = std::time::Instant::now();
    let forms = match sexpr::parse_file(&mut ctx, &path, &src) {
        Ok(f) => f,
        Err(e) => fail(e.line(&ctx)),
    };
    let forms = match larp::resolve_imports(&mut ctx, &path, forms) {
        Ok(f) => f,
        Err(e) => fail(e),
    };
    let parse_dur = t_parse.elapsed();
    match cmd.as_str() {
        "parse" => println!("ok {}", forms.len()),
        "fmt" => {
            for f in &forms {
                println!("{}", sexpr::fmt(&ctx, *f));
            }
        }
        "expand" | "eval" => {
            let env = eval::std_env(&mut ctx);
            let mut fuel = Fuel::default();
            let xs = match eval::expand(&mut ctx, &forms, env, &mut fuel) {
                Ok(xs) => xs,
                Err(e) => fail(e.line(&ctx)),
            };
            if cmd == "expand" {
                for x in &xs {
                    println!("{}", sexpr::fmt(&ctx, *x));
                }
            } else {
                for x in &xs {
                    match eval::eval(&mut ctx, *x, env, None, &mut fuel) {
                        Ok(v) => println!("{}", eval::val_string(&ctx, v)),
                        Err(e) => fail(e.line(&ctx)),
                    }
                }
            }
        }
        "check" => {
            let mut fuel = Fuel::default();
            match check::compile(&mut ctx, &forms, &mut fuel) {
                Ok(m) => println!("ok {}", m.entries.len()),
                Err(e) => fail(e.line(&ctx)),
            }
        }
        "emit-c" => {
            let mut fuel = Fuel::default();
            let module = match check::compile(&mut ctx, &forms, &mut fuel) {
                Ok(m) => m,
                Err(e) => fail(e.line(&ctx)),
            };
            print!("{}", emit_c::emit(&ctx, &module));
        }
        "build" => {
            let mut fuel = Fuel::default();
            let mut module = match check::compile(&mut ctx, &forms, &mut fuel) {
                Ok(m) => m,
                Err(e) => fail(e.line(&ctx)),
            };
            if opts.emit_c_flag {
                let t_e = std::time::Instant::now();
                let c_src = emit_c::emit(&ctx, &module);
                let emit_dur = t_e.elapsed();
                print!("{}", c_src);
                print_timings(opts.timings, parse_dur, std::time::Duration::ZERO, emit_dur, std::time::Duration::ZERO, t_all.elapsed());
                return;
            }
            // Lowering is done; opt/regalloc/emit never read the
            // Stage-0 stores, so free them before optimising.
            ctx.drop_frontend_stores();
            let mut opt_dur = std::time::Duration::ZERO;
            if !opts.no_opt {
                let t_o = std::time::Instant::now();
                opt::optimize_module(&ctx, &mut module);
                opt_dur = t_o.elapsed();
            }
            let entry = opts.entry.clone().unwrap_or_else(|| {
                if opts.freestanding {
                    "kernel".to_string()
                } else {
                    "main".to_string()
                }
            });
            enum Target {
                LinuxX64,
                WinX64,
                LinuxArm64,
                WinArm64,
                MacArm64,
            }
            let target = match opts.target.as_deref() {
                None | Some("linux-x64") => Target::LinuxX64,
                Some("win-x64") => Target::WinX64,
                Some("linux-arm64") => Target::LinuxArm64,
                Some("win-arm64") => Target::WinArm64,
                Some("mac-arm64") => Target::MacArm64,
                Some(other) => fail(format!("ERR|E000|{}:0:0|usage|unknown --target {} (supported: linux-x64, win-x64, linux-arm64, win-arm64, mac-arm64)", path, other)),
            };
            let is_win = matches!(target, Target::WinX64 | Target::WinArm64);
            let t_write0 = std::time::Instant::now();
            let emit_dur: std::time::Duration;
            let bytes = match target {
                Target::LinuxX64 | Target::WinX64 => {
                    let abi = if matches!(target, Target::WinX64) {
                        larp::regalloc::Abi::Win64
                    } else {
                        larp::regalloc::Abi::SysV
                    };
                    let t_e = std::time::Instant::now();
                    let (obj, _stats) = match x64::compile_native_entry(&ctx, &module, &entry, opts.freestanding, !opts.no_opt, abi, opts.avx2) {
                        Ok(o) => o,
                        Err(e) => fail(e.line(&ctx)),
                    };
                    emit_dur = t_e.elapsed();
                    if matches!(target, Target::WinX64) {
                        larp::pe::write_pe(&obj)
                    } else {
                        elf::assemble(&obj, opts.freestanding)
                    }
                }
                Target::LinuxArm64 | Target::WinArm64 | Target::MacArm64 => {
                    let os = match target {
                        Target::LinuxArm64 => larp::a64::A64Os::Linux,
                        Target::WinArm64 => larp::a64::A64Os::Windows,
                        _ => larp::a64::A64Os::Darwin,
                    };
                    let t_e = std::time::Instant::now();
                    let (obj, _stats) = match larp::a64::compile_aarch64_entry(&ctx, &module, &entry, os, !opts.no_opt) {
                        Ok(o) => o,
                        Err(e) => fail(e.line(&ctx)),
                    };
                    emit_dur = t_e.elapsed();
                    match os {
                        larp::a64::A64Os::Linux => elf::assemble_arch(&obj, opts.freestanding, 183),
                        larp::a64::A64Os::Windows => larp::pe::write_pe_aarch64(&obj),
                        larp::a64::A64Os::Darwin => larp::macho::write_macho(&obj),
                    }
                }
            };
            let out_path = opts.out.clone().unwrap_or_else(|| {
                if is_win {
                    default_out_exe(&path)
                } else {
                    default_out(&path)
                }
            });
            if let Err(e) = std::fs::write(&out_path, &bytes) {
                fail(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string())));
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&out_path, std::fs::Permissions::from_mode(0o755));
            }
            let write_dur = t_write0.elapsed() - emit_dur;
            print_timings(opts.timings, parse_dur, opt_dur, emit_dur, write_dur, t_all.elapsed());
        }
        "run" => {
            let mut fuel = Fuel::default();
            let mut module = match check::compile(&mut ctx, &forms, &mut fuel) {
                Ok(m) => m,
                Err(e) => fail(e.line(&ctx)),
            };
            if opts.native {
                if !opts.no_opt {
                    opt::optimize_module(&ctx, &mut module);
                }
                let entry = opts.entry.clone().unwrap_or_else(|| "main".to_string());
                let (obj, _stats) = match x64::compile_native_entry(&ctx, &module, &entry, opts.freestanding, !opts.no_opt, larp::regalloc::Abi::SysV, opts.avx2) {
                    Ok(o) => o,
                    Err(e) => fail(e.line(&ctx)),
                };
                let bytes = elf::assemble(&obj, opts.freestanding);
                let dir = std::env::temp_dir().join(format!("larp-run-{}", std::process::id()));
                if let Err(e) = std::fs::create_dir_all(&dir) {
                    fail(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string())));
                }
                let exe = dir.join("prog");
                if let Err(e) = std::fs::write(&exe, &bytes) {
                    fail(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string())));
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755));
                }
                match std::process::Command::new(&exe).status() {
                    Ok(st) => {
                        let _ = std::fs::remove_dir_all(&dir);
                        exit(exit_status(&st));
                    }
                    Err(e) => fail(format!("ERR|E000|{}:0:0|run|{}", path, sanitize(&e.to_string()))),
                }
            }
            let c_src = emit_c::emit(&ctx, &module);
            let dir = std::env::temp_dir().join(format!("larp-run-c-{}", std::process::id()));
            if let Err(e) = std::fs::create_dir_all(&dir) {
                fail(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string())));
            }
            let cfile = dir.join("prog.c");
            let exe = dir.join("prog");
            if let Err(e) = std::fs::write(&cfile, &c_src) {
                fail(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string())));
            }
            let cc = std::process::Command::new("cc")
                .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-O2"])
                .arg(&cfile)
                .arg("-o")
                .arg(&exe)
                .arg("-lm")
                .output();
            let cc = match cc {
                Ok(o) => o,
                Err(e) => fail(format!("ERR|E000|{}:0:0|cc|{}", path, sanitize(&e.to_string()))),
            };
            if !cc.status.success() {
                let msg = String::from_utf8_lossy(&cc.stderr).replace('\n', " ");
                fail(format!("ERR|E000|{}:0:0|cc|{}", path, sanitize(&msg)));
            }
            match std::process::Command::new(&exe).status() {
                Ok(st) => {
                    let _ = std::fs::remove_dir_all(&dir);
                    exit(exit_status(&st));
                }
                Err(e) => fail(format!("ERR|E000|{}:0:0|run|{}", path, sanitize(&e.to_string()))),
            }
        }
        _ => unreachable!(),
    }
}

fn default_out(src_path: &str) -> String {
    let p = std::path::Path::new(src_path);
    let stem = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "prog".to_string());
    stem
}
fn default_out_exe(src_path: &str) -> String {
    format!("{}.exe", default_out(src_path))
}
