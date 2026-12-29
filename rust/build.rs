use std::process::Command;

fn main() {
    let mut libs = vec!["libskk", "gobject-2.0", "glib-2.0"];
    if std::env::var_os("CARGO_FEATURE_WINDOW").is_some() {
        libs.push("atspi-2");
    }
    for lib in libs {
        let out = Command::new("pkg-config")
            .args(["--libs", lib])
            .output()
            .unwrap_or_else(|e| panic!("pkg-config failed: {e}"));
        if !out.status.success() {
            panic!("pkg-config could not find {lib}");
        }
        for flag in String::from_utf8_lossy(&out.stdout).split_whitespace() {
            if let Some(dir) = flag.strip_prefix("-L") {
                println!("cargo:rustc-link-search=native={dir}");
            } else if let Some(name) = flag.strip_prefix("-l") {
                println!("cargo:rustc-link-lib=dylib={name}");
            }
        }
    }
    println!("cargo:rerun-if-changed=build.rs");
}
