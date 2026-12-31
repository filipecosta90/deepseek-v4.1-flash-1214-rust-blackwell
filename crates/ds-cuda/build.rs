//! Build script for the native SM120 (`sm_120a`) multi-GPU Blackwell Workstation CUDA kernels.
//!
//! Compiles every `.cu` in `csrc/` with `nvcc -gencode=arch=compute_120a,code=sm_120a`,
//! archives the objs into `libds_kernels.a`, and links CUDA runtime + cuBLASLt.
use std::env;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

#[expect(
    clippy::too_many_lines,
    reason = "build script orchestrates parallel nvcc compilation, freshness checks, archiving, and CUDA link directives"
)]
fn main() {
    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = PathBuf::from(&cuda_home).join("bin/nvcc");
    let cuda_inc = PathBuf::from(&cuda_home).join("include");
    let cuda_lib = PathBuf::from(&cuda_home).join("lib64");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    let cu_files = [
        "csrc/ds_norm_rope.cu",
        "csrc/ds_quant_gemm.cu",
        "csrc/ds_attention.cu",
        "csrc/ds_moe.cu",
        "csrc/ds_cublaslt.cu",
        "csrc/ds_megakernel.cu",
        "csrc/ds_vision.cu",
        "csrc/ds_p2p.cu",
    ];

    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-changed=csrc/ds_kernels.h");
    println!("cargo:rerun-if-changed=csrc/ds_common.cuh");
    println!("cargo:rerun-if-changed=csrc/ds_pdl.cuh");
    for f in &cu_files {
        println!("cargo:rerun-if-changed={f}");
    }

    // Determine latest header mtime so unchanged `.cu` files skip nvcc cleanly on incremental builds.
    let headers = ["csrc/ds_kernels.h", "csrc/ds_common.cuh", "csrc/ds_pdl.cuh"];
    let latest_hdr_mtime = headers
        .iter()
        .filter_map(|h| std::fs::metadata(h).ok()?.modified().ok())
        .max();

    // Compile only stale CUDA translation units in parallel across available CPU cores.
    let mut children = Vec::with_capacity(cu_files.len());
    let mut objs = Vec::with_capacity(cu_files.len());
    for f in &cu_files {
        let stem = PathBuf::from(f)
            .file_stem()
            .expect("a `.cu` source always has a file stem")
            .to_string_lossy()
            .to_string();
        let obj = out_dir.join(format!("{stem}.o"));
        let cu_mtime = std::fs::metadata(f).ok().and_then(|m| m.modified().ok());
        let obj_mtime = std::fs::metadata(&obj).ok().and_then(|m| m.modified().ok());
        let is_fresh = match (obj_mtime, cu_mtime, latest_hdr_mtime) {
            (Some(om), Some(cm), Some(hm)) => om >= cm && om >= hm,
            (Some(om), Some(cm), None) => om >= cm,
            _ => false,
        };
        objs.push(obj.clone());
        if is_fresh {
            continue;
        }
        let child = Command::new(&nvcc)
            .args([
                "-c",
                f,
                "-o",
                obj.to_str().expect("output objs live in a UTF-8 path"),
                "-gencode=arch=compute_120a,code=sm_120a",
                "-O3",
                "--use_fast_math",
                "--threads",
                "0",
                "-Xptxas=-v",
                "-std=c++20",
                "-Xcompiler",
                "-fPIC,-O3,-march=native",
                "-I",
                "csrc",
                "-I",
                cuda_inc.to_str().expect("the CUDA include dir is a UTF-8 path"),
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("failed to invoke nvcc");
        children.push((*f, child));
    }

    let mut ptxas_report = String::new();
    for (f, child) in children {
        let output = child.wait_with_output().expect("failed waiting on nvcc");
        if !output.status.success() {
            println!("{}", String::from_utf8_lossy(&output.stdout));
            println!("{}", String::from_utf8_lossy(&output.stderr));
            panic!("nvcc failed compiling {f}");
        }
        let report = String::from_utf8_lossy(&output.stderr);
        let _ = writeln!(&mut ptxas_report, "=== {f} ===");
        let _ = write!(&mut ptxas_report, "{report}");
    }
    let _ = std::fs::write(out_dir.join("ptxas_sm120.log"), &ptxas_report);
    let _ = std::fs::write("/tmp/ds_ptxas_sm120.log", &ptxas_report);

    let lib_path = out_dir.join("libds_kernels.a");
    let mut ar = Command::new("ar");
    ar.arg("crs").arg(&lib_path);
    for obj in &objs {
        ar.arg(obj);
    }
    let ar_status = ar.status().expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed building libds_kernels.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib.display());
    println!("cargo:rustc-link-lib=static=ds_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
