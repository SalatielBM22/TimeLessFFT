//! FFT execution kernels and build-time symbolic butterfly codelets.

pub(crate) mod bailey;
pub(crate) mod execute;
pub(crate) mod radix128;
pub(crate) mod radix256;
pub(crate) mod small;

#[allow(clippy::excessive_precision, clippy::too_many_arguments, dead_code)]
pub(crate) mod codelets {
    include!(concat!(env!("OUT_DIR"), "/codelets.rs"));
}
