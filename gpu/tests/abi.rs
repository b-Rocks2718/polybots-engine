//! Every `ef_cuda_*` function has the same parameters where it is defined (`kernel/device.cu`)
//! and where Rust declares it. C linkage carries no types, so nothing else would notice a
//! parameter added on one side alone: the call would link, and read whatever the register
//! held.

const KERNEL: &str = include_str!("../kernel/device.cu");
const RUST: [&str; 6] = [
    include_str!("../src/floats.rs"),
    include_str!("../src/device.rs"),
    include_str!("../src/state.rs"),
    include_str!("../src/step.rs"),
    include_str!("../src/view.rs"),
    include_str!("../src/menu.rs"),
];

/// The text without its comments (`//` and `/* */`).
fn bare(source: &str) -> String {
    let mut out = String::new();
    let mut rest = source;
    while let Some(at) = rest.find("/*").into_iter().chain(rest.find("//")).min() {
        out.push_str(&rest[..at]);
        let (end, skip) = if rest[at..].starts_with("/*") {
            ("*/", 2)
        } else {
            ("\n", 0)
        };
        rest = rest[at..]
            .split_once(end)
            .map_or("", |(c, _)| &rest[at + c.len() + skip..]);
        out.push(' ');
    }
    out + rest
}

/// A parameter's type as its width and what it points to: `p` before a pointer.
fn shape(kind: &str) -> &'static str {
    let pointer = kind.contains('*');
    let words: Vec<&str> = kind
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| {
            ![
                "const", "mut", "crate", "state", "menu", "step", "view", "struct",
            ]
            .contains(w)
        })
        .collect();
    let has = |names: &[&str]| words.iter().any(|w| names.contains(w));
    match (pointer, words.first()) {
        (true, _) if has(&["int32_t", "i32"]) => "p32",
        (true, _) if has(&["uint32_t", "u32"]) => "pu32",
        (true, _) if has(&["int64_t", "i64"]) => "p64",
        (true, _) if has(&["uint64_t", "u64"]) => "pu64",
        (true, _) => "p",
        (false, _) if has(&["int32_t", "i32", "int"]) => "32",
        (false, _) if has(&["int64_t", "i64"]) => "64",
        (false, _) if has(&["uint64_t", "u64"]) => "u64",
        (false, _) => panic!("a parameter of type {kind:?}"),
    }
}

/// The parameters of the function whose name is at `at`, by `kind` (of one parameter's text).
fn parameters(source: &str, at: usize, kind: impl Fn(&str) -> String) -> Vec<&'static str> {
    let open = at + source[at..].find('(').unwrap() + 1;
    let close = open + source[open..].find(')').unwrap();
    source[open..close]
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty() && *p != "void")
        .map(|p| shape(&kind(p)))
        .collect()
}

fn names(source: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    for (at, _) in source.match_indices("ef_cuda_") {
        let name = source[at..].split(|c: char| !c.is_alphanumeric() && c != '_');
        out.push((at, name.into_iter().next().unwrap()));
    }
    out
}

#[test]
fn every_cuda_call_has_the_parameters_of_its_definition() {
    let kernel = bare(KERNEL);
    let mut declared = 0;
    let mut called = std::collections::BTreeSet::new();
    for source in RUST.map(bare) {
        for (at, name) in names(&source) {
            if !source[..at].ends_with("fn ") {
                continue;
            }
            let rust = parameters(&source, at, |p| p.split_once(':').unwrap().1.to_owned());
            // the definition: at the start of a line, its body after the parameters
            let mut found = names(&kernel).into_iter().filter(|&(k, n)| {
                let line = kernel[..k].rsplit('\n').next().unwrap();
                let end = k + kernel[k..].find(')').unwrap_or(0) + 1;
                n == name
                    && line.starts_with(|c: char| c.is_alphabetic())
                    && kernel[end..].trim_start().starts_with('{')
            });
            let (k, _) = found
                .next()
                .unwrap_or_else(|| panic!("{name} is not defined"));
            assert!(found.next().is_none(), "{name} is defined twice");
            // a C parameter's type is what stands before its name
            let c = parameters(&kernel, k, |p| {
                p.trim_end_matches(|c: char| c.is_alphanumeric() || c == '_')
                    .to_owned()
            });
            // (a buffer of u64s stands for a struct whose size the capacities set)
            let same = |(r, c): (&&str, &&str)| r == c || (*r, *c) == ("pu64", "p");
            assert!(
                rust.len() == c.len() && rust.iter().zip(&c).all(same),
                "{name}: Rust's parameters are {rust:?}, the kernel's {c:?}"
            );
            declared += 1;
            called.insert(name.to_owned());
        }
    }
    println!("{declared} functions agree");
    assert!(declared >= 35, "only {declared} functions found");
    assert!(called.contains("ef_cuda_create") && called.contains("ef_cuda_advance"));
}
