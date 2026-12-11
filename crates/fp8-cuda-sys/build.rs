//! Build script of `fp8-cuda-sys`: picks where the kernel library comes from.
//!
//! 1. `FP8_KERNELS_PREBUILT=<path>`: link a prebuilt `libfabled_kernels.a` (a file, or a
//!    directory holding it). Its `libfabled_kernels.a.sha256` manifest must match the archive
//!    byte for byte and name the ABI version of `include/fabled_kernels.h`.
//! 2. Feature `stub-kernels`: link nothing. Every kernel entry point is a Rust stub that
//!    returns [`STUB_RC`](crate) so the workspace builds and its GPU-free tests run without
//!    nvcc, CUDA or a GPU.
//! 3. Otherwise, a full nvcc build from the kernel sources (only in the private source tree).

use std::env;
use std::path::{Path, PathBuf};

fn main() {
    // cfgs and env the crate reads in every mode (diagnostic kernel builds set them).
    for cfg in [
        "fp8_ep_ablate_hash",
        "fp8_ksub1_bstat",
        "fp8_ksub1_forced",
        "fp8_diag_prep_ablate",
    ] {
        println!("cargo:rustc-check-cfg=cfg({cfg})");
    }
    println!("cargo:rerun-if-env-changed=FP8_KERNELS_PREBUILT");
    println!("cargo:rerun-if-env-changed=CUDA_LIB_DIR");

    let prebuilt = env::var("FP8_KERNELS_PREBUILT")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    if let Some(path) = prebuilt {
        link_prebuilt(Path::new(&path));
        return;
    }
    if env::var_os("CARGO_FEATURE_STUB_KERNELS").is_some() {
        println!("cargo:rustc-env=FP8_FORCED_MACROS=");
        println!("cargo:rustc-env=FP8_DIAG_MACROS=");
        println!("cargo:rustc-env=FP8_KERNELS_SOURCE=stub");
        return;
    }
    #[allow(unreachable_code)]
    {
        panic!(
            "fp8-cuda-sys needs the Fabled kernel library: set FP8_KERNELS_PREBUILT=/path/to/libfabled_kernels.a \
             (download it from the release page, next to its .sha256 manifest), or build with \
             --features fp8-cuda-sys/stub-kernels for a GPU-less build (tests, CI, development)"
        );
    }
}

/// `#define FABLED_KERNELS_ABI_VERSION <n>` of the header at `path`.
pub(crate) fn header_abi_version(path: &Path) -> u32 {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    text.lines()
        .find_map(|l| {
            l.trim()
                .strip_prefix("#define FABLED_KERNELS_ABI_VERSION")
                .and_then(|v| v.trim().parse::<u32>().ok())
        })
        .unwrap_or_else(|| panic!("{} has no FABLED_KERNELS_ABI_VERSION", path.display()))
}

fn link_prebuilt(path: &Path) {
    let lib = if path.is_dir() {
        path.join("libfabled_kernels.a")
    } else {
        path.to_path_buf()
    };
    let manifest_path = PathBuf::from(format!("{}.sha256", lib.display()));
    println!("cargo:rerun-if-changed={}", lib.display());
    println!("cargo:rerun-if-changed={}", manifest_path.display());
    let bytes = std::fs::read(&lib).unwrap_or_else(|e| {
        panic!(
            "FP8_KERNELS_PREBUILT: cannot read kernel library '{}': {e}",
            lib.display()
        )
    });
    let manifest = std::fs::read_to_string(&manifest_path).unwrap_or_else(|e| {
        panic!(
            "FP8_KERNELS_PREBUILT: missing manifest '{}' (it ships next to the archive): {e}",
            manifest_path.display()
        )
    });
    let mut abi: Option<u32> = None;
    let mut bundles_cudart = false;
    let mut expected_sha: Option<String> = None;
    for line in manifest.lines() {
        let t = line.trim();
        if let Some(v) = t.strip_prefix("# abi_version=") {
            abi = v.trim().parse().ok();
        } else if let Some(v) = t.strip_prefix("# bundles_cudart_static=") {
            bundles_cudart = v.trim() == "1";
        } else if !t.starts_with('#') {
            let mut parts = t.split_whitespace();
            if let (Some(hash), Some(name)) = (parts.next(), parts.next())
                && name == "libfabled_kernels.a"
            {
                expected_sha = Some(hash.to_ascii_lowercase());
            }
        }
    }
    let expected_sha = expected_sha.unwrap_or_else(|| {
        panic!(
            "FP8_KERNELS_PREBUILT: manifest '{}' has no libfabled_kernels.a digest",
            manifest_path.display()
        )
    });
    let got = sha256_hex(&bytes);
    assert!(
        got == expected_sha,
        "FP8_KERNELS_PREBUILT: SHA-256 mismatch for '{}': manifest={expected_sha} actual={got}",
        lib.display()
    );
    let want_abi = header_abi_version(
        &PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("include/fabled_kernels.h"),
    );
    assert!(
        abi == Some(want_abi),
        "FP8_KERNELS_PREBUILT: kernel library ABI {abi:?} does not match this source tree (ABI {want_abi}); \
         download the library built for this release"
    );

    // Link a copy under the canonical name, whatever the file was called.
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    std::fs::write(out_dir.join("libfabled_kernels.a"), &bytes).expect("copy kernel library");
    println!("cargo:rustc-env=FP8_FORCED_MACROS=");
    println!("cargo:rustc-env=FP8_DIAG_MACROS=");
    println!("cargo:rustc-env=FP8_KERNELS_SOURCE=prebuilt");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=fabled_kernels");
    if !bundles_cudart {
        let cuda_lib = env::var("CUDA_LIB_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                ["/usr/local/cuda/lib64", "/opt/cuda/lib64"]
                    .iter()
                    .map(PathBuf::from)
                    .find(|p| p.join("libcudart_static.a").is_file())
                    .unwrap_or_else(|| PathBuf::from("/usr/local/cuda/lib64"))
            });
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
        println!("cargo:rustc-link-lib=static=cudart_static");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=pthread");
        println!("cargo:rustc-link-lib=dylib=rt");
    }
}

/// Dependency-free SHA-256 (hex) for the manifest checks.
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = Vec::with_capacity(data.len().div_ceil(64) * 64 + 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().enumerate().take(16) {
            *word = u32::from_be_bytes(chunk[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(v);
        }
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}
