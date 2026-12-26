use larp::{Ctx, Fuel};
use larp::{eval, sexpr};
use std::process::exit;

fn fail(msg: String) -> ! {
    eprintln!("{}", msg);
    exit(1);
}
fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c == '|' || c == '\n' { ' ' } else { c }).collect()
}
fn usage() -> ! {
    fail("ERR|E000|-:0:0|usage|usage larp parse fmt expand eval file".to_string());
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        usage();
    }
    let cmd = args[1].as_str();
    if !matches!(cmd, "parse" | "fmt" | "expand" | "eval") {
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
        _ => unreachable!(),
    }
}
