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

fn compile_kernel(hipcc: &Path, arch: &str, src: &Path, out: &Path) {
    println!("cargo:rerun-if-changed={}", src.display());
    let status = Command::new(hipcc)
        .args(["--genco", &format!("--offload-arch={arch}"), "-O3"])
        .arg(src)
        .arg("-o")
        .arg(out)
        .status()
        .unwrap_or_else(|e| {
            panic!(
                "Failed to invoke hipcc at {}: {e}. Ensure ROCm HIP SDK is installed.",
                hipcc.display()
            )
        });

    if !status.success() {
        panic!("hipcc failed compiling {} with status {status}", src.display());
    }
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("expected crates/qwen4-hip inside workspace");
    let kernels_dir = repo_root.join("kernels");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-env-changed=HIP_PATH");
    println!("cargo:rerun-if-env-changed=QWEN4_GPU_ARCH");

    let arch = env::var("QWEN4_GPU_ARCH").unwrap_or_else(|_| "gfx1151".to_string());
    let hipcc = find_hipcc();

    let targets = [
        ("bench/bench_kernels.hip", "bench_kernels.hsaco"),
        ("elementwise/elementwise.hip", "elementwise.hsaco"),
        ("elementwise/hc_and_misc.hip", "hc_and_misc.hsaco"),
        ("gemv/gemv_bf16.hip", "gemv_bf16.hsaco"),
        ("gemv/gemv_quant.hip", "gemv_quant.hsaco"),
        ("gemv/gemv_batch2.hip", "gemv_batch2.hsaco"),
        ("gemv/moe_gemv_bf16.hip", "moe_gemv_bf16.hsaco"),
        ("gemm/wmma_gemm_bf16.hip", "wmma_gemm_bf16.hsaco"),
        ("gemm/prefill_q4.hip", "prefill_q4.hsaco"),
        ("gemm/prefill_wmma.hip", "prefill_wmma.hsaco"),
        ("attention/mrope.hip", "mrope.hsaco"),
        ("attention/linear_attn.hip", "linear_attn.hsaco"),
        ("attention/full_attn.hip", "full_attn.hsaco"),
        ("attention/spec_attn2.hip", "spec_attn2.hsaco"),
        ("vision/vision.hip", "vision.hsaco"),
    ];

    for (rel_src, out_name) in targets {
        let src = kernels_dir.join(rel_src);
        let out = out_dir.join(out_name);
        compile_kernel(&hipcc, &arch, &src, &out);
    }
}
