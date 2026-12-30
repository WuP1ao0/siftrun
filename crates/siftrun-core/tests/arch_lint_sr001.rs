use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn resolve_bash() -> PathBuf {
    let git_bash = PathBuf::from(r"C:\Program Files\Git\bin\bash.exe");
    if cfg!(windows) && git_bash.is_file() {
        git_bash
    } else {
        PathBuf::from("bash")
    }
}

fn run_sr001_on_source(
    repo_root: &Path,
    tmp_dir: &Path,
    file_name: &str,
    source: &str,
) -> Result<bool, Box<dyn Error>> {
    let file_path = tmp_dir.join(file_name);
    fs::write(&file_path, source)?;
    let rel_path = file_path
        .strip_prefix(repo_root)?
        .to_string_lossy()
        .replace('\\', "/");
    let output = Command::new(resolve_bash())
        .current_dir(repo_root)
        .args(["scripts/arch_lint.sh", "--sr001-file", &rel_path])
        .output()?;
    let _ = fs::remove_file(&file_path);
    Ok(output.status.success())
}

#[test]
fn arch_lint_rejects_rs_comments_and_allows_urls_in_string_literals() -> Result<(), Box<dyn Error>>
{
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .ok_or("failed to resolve workspace root")?;
    let tmp_dir = repo_root
        .join("target")
        .join(format!("sr001_test_{}", std::process::id()));
    fs::create_dir_all(&tmp_dir)?;

    let clean_code = r####"
pub fn sample() -> &'static str {
    let slash = '/';
    let _ = slash;
    let raw = r#"https://example.com/*not_a_comment*/ //still_a_string"#;
    let _ = raw;
    let escaped = "escaped \" // still inside string";
    let _ = escaped;
    "https://crates.io/api/v1/crates/rmcp"
}
"####;
    let clean_ok = run_sr001_on_source(repo_root, &tmp_dir, "clean.rs", clean_code)?;
    let line_ok = run_sr001_on_source(
        repo_root,
        &tmp_dir,
        "line_comment.rs",
        "pub fn bad() {\n    // forbidden comment\n}\n",
    )?;
    let doc_ok = run_sr001_on_source(
        repo_root,
        &tmp_dir,
        "doc_comment.rs",
        "/// forbidden doc comment\npub fn bad() {}\n",
    )?;
    let inner_doc_ok = run_sr001_on_source(
        repo_root,
        &tmp_dir,
        "inner_doc.rs",
        "//! forbidden inner doc\npub fn bad() {}\n",
    )?;
    let block_ok = run_sr001_on_source(
        repo_root,
        &tmp_dir,
        "block_comment.rs",
        "pub fn bad() { /* forbidden /* nested */ block */ }\n",
    )?;

    let _ = fs::remove_dir_all(&tmp_dir);

    assert!(clean_ok);
    assert!(!line_ok);
    assert!(!doc_ok);
    assert!(!inner_doc_ok);
    assert!(!block_ok);
    Ok(())
}
