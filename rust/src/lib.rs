//! `epigraphy_core`: High-performance Rust compute engine for `epigraphy-kit`.
//!
//! Provides pure-Rust vermilion-aware ink extraction, Zhang-Suen & Guo-Hall morphological
//! skeletonization, 4-orientation Sobel HOG + thinned density spatial grid descriptors
//! (`5 x 7 x 7 = 245-d`), parallel `rayon` CODH *Tensho* ZIP scanning, native-pixel
//! ink-darkness forensics with Dijkstra maximin continuity, and woodblock page segmentation.

pub mod codh;
pub mod components;
pub mod decompose;
pub mod descriptor;
pub mod epidx;
pub mod epinet;
pub mod features;
pub mod fgw;
pub mod ink_trace;
pub mod parts;
pub mod preprocess;
pub mod rerank;
pub mod segment;
pub mod sheet;
pub mod topo;
pub mod variants;
pub mod window_scan;

pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
