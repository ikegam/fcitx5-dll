//! DLL: SKK with candidates ranked by context.
//!
//! libskk handles input and dictionary lookup; a character n-gram model
//! reorders the candidates by how well each fits the text around the
//! cursor. `capi` exposes this to the fcitx5 addon written in C++.

pub mod capi;
pub mod starts;
pub mod dictlist;
pub mod engine;
pub mod links;
pub mod ffi;
pub mod ngram;
pub mod packed;
pub mod rank;
pub mod words;
#[cfg(feature = "window")]
pub mod window;
#[cfg(feature = "zenz")]
pub mod zenz;
