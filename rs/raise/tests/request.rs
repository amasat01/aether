//! A request from the author's build (response files, stated members, or both) and the library's own half: the one parser
//! reads the files, the library's members are never read as flags, and a file that states one of them is refused by name.

use std::fs;
use std::path::{Path, PathBuf};

use aether_raise::request::{expand_response, from_build, parse, Author, Library};

/// A fresh folder of the test, holding the paths a request names.
fn folder(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = fs::remove_dir_all(&dir);
    for sub in ["inc", "trace", "ir", "out", "src"] {
        fs::create_dir_all(dir.join(sub)).unwrap();
    }
    fs::write(dir.join("src/entry.cpp"), "").unwrap();
    dir.canonicalize().unwrap()
}

/// The author's build as a response file: entry, root, one include folder, two definitions and the standard.
fn build_file(dir: &Path) -> String {
    let path = |p: &str| dir.join(p).display().to_string();
    format!(
        "# the author's build\n--entry\n{}\n--root\n{}\n-I{}\n-D\nFAST\n-DWIDTH=4\n--std\nc++17\n",
        path("src/entry.cpp"),
        path("src"),
        path("inc")
    )
}

/// The same build as stated members.
fn build_members(dir: &Path) -> Author {
    Author {
        entry: Some(dir.join("src/entry.cpp")),
        roots: vec![dir.join("src")],
        includes: vec![dir.join("inc")],
        defines: vec!["FAST".into(), "WIDTH=4".into()],
        std: Some("c++17".into()),
    }
}

/// What the library supplies: two kernels, its compiler, trace headers, IR checkout, one link argument and the output folder.
fn library(dir: &Path, kernels: &[&str]) -> Library {
    Library {
        kernels: kernels.iter().map(|k| (*k).to_string()).collect(),
        cxx: PathBuf::from("c++"),
        trace_include: dir.join("trace"),
        ir: dir.join("ir"),
        link: vec!["-lm".into()],
        depfile: None,
        out: dir.join("out"),
        keep: false,
    }
}

/// The command line the library's half stands for, as the parser reads flags.
fn library_flags(dir: &Path, kernels: &[&str]) -> Vec<String> {
    let path = |p: &str| dir.join(p).display().to_string();
    let mut args = vec!["--kernel".to_string()];
    args.extend(kernels.iter().map(|k| (*k).to_string()));
    args.extend([
        "--cxx".into(),
        "c++".into(),
        "--trace-include".into(),
        path("trace"),
        "--ir".into(),
        path("ir"),
        "--link".into(),
        "-lm".into(),
        "--out".into(),
        path("out"),
    ]);
    args
}

/// Writes `text` as the response file `name` of `dir`.
fn response(dir: &Path, name: &str, text: &str) -> PathBuf {
    let file = dir.join(name);
    fs::write(&file, text).unwrap();
    file
}

/// Oracle: the one parser over `@FILE` and the library's half written as flags, the round trip the backend makes today.
#[test]
fn the_author_s_response_file_with_the_library_s_half_is_the_request_the_flag_round_trip_gives() {
    let dir = folder("request_file");
    let file = response(&dir, "build.rsp", &build_file(&dir));
    let mut line = expand_response(&[format!("@{}", file.display())]).unwrap();
    line.extend(library_flags(&dir, &["m::k", "m::j"]));
    assert_eq!(
        from_build(
            &[file],
            &Author::default(),
            library(&dir, &["m::k", "m::j"])
        )
        .unwrap(),
        parse(&line).unwrap()
    );
}

/// Oracle: the response-file form of the same build.
#[test]
fn the_stated_members_give_the_request_the_response_file_gives() {
    let dir = folder("request_members");
    let file = response(&dir, "build.rsp", &build_file(&dir));
    assert_eq!(
        from_build(&[], &build_members(&dir), library(&dir, &["m::k"])).unwrap(),
        from_build(&[file], &Author::default(), library(&dir, &["m::k"])).unwrap()
    );
}

/// Oracle: the flag round trip with the stated members after the files' arguments, as the backend orders them today: a
/// stated entry and standard take the place of the files', stated folders and definitions follow the files'.
#[test]
fn stated_members_take_the_place_of_the_files_entry_and_standard_and_follow_their_lists() {
    let dir = folder("request_both");
    fs::write(dir.join("src/other.cpp"), "").unwrap();
    let file = response(&dir, "build.rsp", &build_file(&dir));
    let author = Author {
        entry: Some(dir.join("src/other.cpp")),
        roots: vec![dir.join("inc")],
        includes: vec![dir.join("src")],
        defines: vec!["SLOW".into()],
        std: Some("c++20".into()),
    };
    let mut line = expand_response(&[format!("@{}", file.display())]).unwrap();
    line.extend([
        "--entry".into(),
        dir.join("src/other.cpp").display().to_string(),
        "--root".into(),
        dir.join("inc").display().to_string(),
        format!("-I{}", dir.join("src").display()),
        "-DSLOW".into(),
        "--std".into(),
        "c++20".into(),
    ]);
    line.extend(library_flags(&dir, &["m::k"]));
    let request = from_build(&[file], &author, library(&dir, &["m::k"])).unwrap();
    assert_eq!(request.entry, dir.join("src/other.cpp"));
    assert_eq!(request.std, "c++20");
    assert_eq!(request.includes, [dir.join("inc"), dir.join("src")]);
    assert_eq!(request, parse(&line).unwrap());
}

/// Oracle: the flag round trip reads a kernel named `--out` as the output flag; the library's half takes it as a name.
#[test]
fn a_kernel_named_like_a_flag_is_a_kernel() {
    let dir = folder("request_kernel_flag");
    let request = from_build(&[], &build_members(&dir), library(&dir, &["--out", "m::k"])).unwrap();
    assert_eq!(request.kernels, ["--out", "m::k"]);
    assert_eq!(request.out, dir.join("out"));
    let mut line = vec![
        "--entry".to_string(),
        dir.join("src/entry.cpp").display().to_string(),
    ];
    line.extend(library_flags(&dir, &["--out", "m::k"]));
    let read = parse(&line).map(|r| r.kernels);
    assert_ne!(
        read.ok(),
        Some(vec!["--out".to_string(), "m::k".to_string()])
    );
}

/// Oracle: a response file named inside another is read in its place: the same request as the flat file.
#[test]
fn a_response_file_named_inside_another_is_read_in_its_place() {
    let dir = folder("request_nested");
    let inner = response(&dir, "inner.rsp", &build_file(&dir));
    let outer = response(&dir, "outer.rsp", &format!("@{}\n", inner.display()));
    let flat = response(&dir, "flat.rsp", &build_file(&dir));
    assert_eq!(
        from_build(&[outer], &Author::default(), library(&dir, &["m::k"])).unwrap(),
        from_build(&[flat], &Author::default(), library(&dir, &["m::k"])).unwrap()
    );
}

/// Oracle: the library's members are its own: a response file that states one is refused, naming the file and the flag.
#[test]
fn a_response_file_that_states_a_member_the_library_supplies_is_refused_by_name() {
    let dir = folder("request_refused");
    for (flag, line) in [
        ("--kernel", "--kernel\nm::k"),
        ("--cxx", "--cxx\nc++"),
        ("--trace-include", "--trace-include\ntrace"),
        ("--ir", "--ir\nir"),
        ("--link", "--link\n-lm"),
        ("--depfile", "--depfile\nout/deps.d"),
        ("--out", "--out\nout"),
        ("--keep", "--keep"),
    ] {
        let file = response(&dir, "bad.rsp", &format!("{}{line}\n", build_file(&dir)));
        let why = from_build(
            std::slice::from_ref(&file),
            &Author::default(),
            library(&dir, &["m::k"]),
        )
        .unwrap_err();
        assert!(
            why.message.contains(&format!(
                "response file {}: {flag} is supplied by the library",
                file.display()
            )),
            "{flag}: {}",
            why.message
        );
    }
}
