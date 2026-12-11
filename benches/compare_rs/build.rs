// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 SalatielBM22

fn main() {
    println!("cargo:rerun-if-env-changed=CPP_FFI_LIB_DIR");
    if std::env::var_os("CARGO_FEATURE_CPP_FFI").is_some() {
        let lib_dir = std::env::var("CPP_FFI_LIB_DIR").unwrap_or_else(|_| "/tmp/cpp_ffi".into());
        println!("cargo:rustc-link-search=native={lib_dir}");
        println!("cargo:rustc-link-lib=static=cpp_bench_ffi");
        println!("cargo:rustc-link-lib=static=pffft");
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=m");
    }
}
