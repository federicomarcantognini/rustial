//! Precision/robustness contracts and engine validation tests.

pub mod precision_invariants;
pub mod robustness;
#[cfg(test)]
mod robustness_contract;
#[cfg(test)]
mod support_contract;
#[cfg(test)]
mod visualization_contract;
