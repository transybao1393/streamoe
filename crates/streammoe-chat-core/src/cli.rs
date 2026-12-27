//! Command-line checking for the front ends' binaries: `--help` prints
//! the usage, and an unknown argument, or a flag missing its value,
//! stops the program before it opens a model. A mistyped flag would
//! otherwise be ignored — `--cap` for `--cap-gib` opens the model
//! without a memory cap.

/// What a binary accepts: flags followed by a value, switches, which
/// flags must be given, and how many positional arguments may come
/// first.
pub struct Spec<'a> {
    /// The binary's name, for messages.
    pub name: &'a str,
    /// Printed by `--help` / `-h`.
    pub usage: &'a str,
    /// Flags that take the next argument as their value.
    pub values: &'a [&'a str],
    /// Flags without a value.
    pub switches: &'a [&'a str],
    /// Value flags that must be given.
    pub required: &'a [&'a str],
    /// Positional arguments allowed before the first flag.
    pub positional: usize,
}

/// Where [`check`] stops: `Help` (print the usage, exit 0) or an error
/// (exit 2).
#[derive(Debug, PartialEq)]
pub enum Stop {
    /// `--help` or `-h` was given.
    Help,
    /// The arguments do not fit the spec.
    Bad(String),
}

/// `args` without the program name against `spec`.
pub fn parse(spec: &Spec<'_>, args: &[String]) -> Result<(), Stop> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        return Err(Stop::Help);
    }
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if spec.values.contains(&a) {
            if args.get(i + 1).is_none_or(|v| v.starts_with("--")) {
                return Err(Stop::Bad(format!("{a} needs a value")));
            }
            i += 2;
        } else if spec.switches.contains(&a) {
            i += 1;
        } else if i < spec.positional && !a.starts_with('-') {
            i += 1;
        } else {
            return Err(Stop::Bad(format!("unknown argument {a}")));
        }
    }
    match spec.required.iter().find(|r| !args.iter().any(|a| a == *r)) {
        Some(r) => Err(Stop::Bad(format!("{r} is required"))),
        None => Ok(()),
    }
}

/// [`parse`] on this process's arguments: prints the usage and exits 0
/// on `--help`, prints the error and exits 2 on a bad argument.
pub fn check(spec: &Spec<'_>) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse(spec, &args) {
        Ok(()) => {}
        Err(Stop::Help) => {
            print!("{}", spec.usage);
            std::process::exit(0);
        }
        Err(Stop::Bad(e)) => {
            eprintln!("{}: {e} (--help lists the options)", spec.name);
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEC: Spec<'static> = Spec {
        name: "t",
        usage: "usage: t\n",
        values: &["--model", "--cap-gib"],
        switches: &["--spec"],
        required: &[],
        positional: 1,
    };

    fn run(a: &[&str]) -> Result<(), Stop> {
        parse(&SPEC, &a.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn accepts_known_flags_and_positionals() {
        assert_eq!(run(&[]), Ok(()));
        assert_eq!(run(&["dir", "--cap-gib", "4", "--spec"]), Ok(()));
        assert_eq!(run(&["--model", "m"]), Ok(()));
    }

    #[test]
    fn stops_on_help_unknown_and_missing_values() {
        assert_eq!(run(&["--model", "m", "--help"]), Err(Stop::Help));
        assert_eq!(run(&["-h"]), Err(Stop::Help));
        assert_eq!(run(&["--cap", "4"]), Err(Stop::Bad("unknown argument --cap".into())));
        assert_eq!(run(&["--cap-gib"]), Err(Stop::Bad("--cap-gib needs a value".into())));
        assert_eq!(run(&["--cap-gib", "--spec"]), Err(Stop::Bad("--cap-gib needs a value".into())));
        assert_eq!(run(&["dir", "extra"]), Err(Stop::Bad("unknown argument extra".into())));
    }

    #[test]
    fn stops_on_a_missing_required_flag() {
        let spec = Spec { required: &["--model"], ..SPEC };
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(parse(&spec, &args(&["--cap-gib", "4"])), Err(Stop::Bad("--model is required".into())));
        assert_eq!(parse(&spec, &args(&["--model", "m"])), Ok(()));
        assert_eq!(parse(&spec, &args(&["--help"])), Err(Stop::Help));
    }
}
