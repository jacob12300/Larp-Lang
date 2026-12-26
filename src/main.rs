use larp::{Ctx, Fuel};
use larp::{check, emit_c, eval, sexpr};
use std::process::exit;

fn fail(msg: String) -> ! {
    eprintln!("{}", msg);
    exit(1);
}
fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c == '|' || c == '\n' { ' ' } else { c }).collect()
}
fn usage() -> ! {
    fail("ERR|E000|-:0:0|usage|usage larp parse fmt expand eval check emit-c run file".to_string());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        usage();
    }
    let cmd = args[1].as_str();
    if !matches!(cmd, "parse" | "fmt" | "expand" | "eval" | "check" | "emit-c" | "run") {
        usage();
    }
    let path = &args[2];
    let src = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => fail(format!("ERR|E000|{}:0:0|io|{}", path, sanitize(&e.to_string()))),
    };
    let mut ctx = Ctx::new();
    let forms = match sexpr::parse_file(&mut ctx, path, &src) {
        Ok(f) => f,
        Err(e) => fail(e.line(&ctx)),
    };
    match cmd {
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
        "check" | "emit-c" | "run" => {
            let mut fuel = Fuel::default();
            let module = match check::compile(&mut ctx, &forms, &mut fuel) {
                Ok(m) => m,
                Err(e) => fail(e.line(&ctx)),
            };
            if cmd == "check" {
                println!("ok {}", module.entries.len());
                return;
            }
            let c_src = emit_c::emit(&ctx, &module);
            if cmd == "emit-c" {
                print!("{}", c_src);
                return;
            }
            // run: emit to a temp file, compile with cc, execute.
            let dir = std::env::temp_dir().join(format!("larp-run-{}", std::process::id()));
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
                    exit(st.code().unwrap_or(1));
                }
                Err(e) => fail(format!("ERR|E000|{}:0:0|run|{}", path, sanitize(&e.to_string()))),
            }
        }
        _ => unreachable!(),
    }
}
