//! Builds the website into the program, if it has been built (`npm run build` in `web`).

use std::fmt::Write;
use std::path::Path;

fn main() {
    let site = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../web/dist");
    println!("cargo:rerun-if-changed={}", site.display());
    let mut code = String::from("pub const FILES: &[(&str, &[u8])] = &[\n");
    add(&site, "", &mut code);
    code.push_str("];\n");
    std::fs::write(Path::new(&std::env::var("OUT_DIR").unwrap()).join("site.rs"), code).unwrap();
}

fn add(folder: &Path, name: &str, code: &mut String) {
    let Ok(entries) = std::fs::read_dir(folder) else { return };
    let mut paths: Vec<_> = entries.map(|e| e.unwrap().path()).collect();
    paths.sort();
    for path in paths {
        let name = format!("{name}/{}", path.file_name().unwrap().to_str().unwrap());
        // The browser engine and its nets: the program is an engine itself.
        if name.ends_with(".wasm") || name.ends_with(".safetensors") {
            continue;
        }
        if path.is_dir() {
            add(&path, &name, code);
        } else {
            writeln!(code, "    ({name:?}, include_bytes!({:?})),", path.canonicalize().unwrap()).unwrap();
        }
    }
}
