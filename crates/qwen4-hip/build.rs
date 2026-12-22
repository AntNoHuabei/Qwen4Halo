use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_hipcc() -> PathBuf {
    if let Ok(hip_path) = env::var("HIP_PATH") {
        let candidate = Path::new(&hip_path).join("bin").join("hipcc.exe");
        if candidate.exists() {
            return candidate;
        }
    }
    for ver in ["7.2", "7.1", "7.0", "6.4", "6.3", "6.2"] {
        let candidate = PathBuf::from(format!(r"C:\Program Files\AMD\ROCm\{ver}\bin\hipcc.exe"));
        if candidate.exists() {
            return candidate;
        }
    }
    PathBuf::from("hipcc")
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("expected crates/qwen4-hip inside workspace");
    let kernel_src = repo_root.join("kernels").join("bench").join("bench_kernels.hip");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let out_hsaco = out_dir.join("bench_kernels.hsaco");

    println!("cargo:rerun-if-changed={}", kernel_src.display());
    println!("cargo:rerun-if-env-changed=HIP_PATH");
    println!("cargo:rerun-if-env-changed=QWEN4_GPU_ARCH");

    let arch = env::var("QWEN4_GPU_ARCH").unwrap_or_else(|_| "gfx1151".to_string());
    let hipcc = find_hipcc();

    let status = Command::new(&hipcc)
        .args([
            "--genco",
            &format!("--offload-arch={arch}"),
            "-O3",
        ])
        .arg(&kernel_src)
        .arg("-o")
        .arg(&out_hsaco)
        .status()
        .unwrap_or_else(|e| {
            panic!(
                "Failed to invoke hipcc at {}: {e}. Ensure ROCm HIP SDK is installed.",
                hipcc.display()
            )
        });

    if !status.success() {
        panic!("hipcc failed compiling {} with status {status}", kernel_src.display());
    }
}
