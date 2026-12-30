//! The tableau that enumerates all the maximal reasons of one decision of a tree ensemble, and
//! says at every moment which of the reasons found are certified maximal.
//!
//! The names are those of the paper. `docs/SPEC.md` says what the program computes.

pub mod bits;
pub mod json;
pub mod learnt;
pub mod model;
pub mod multipliers;
pub mod oracle;
pub mod output;
pub mod search;
pub mod tableau;
