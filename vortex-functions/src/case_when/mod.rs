// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Re-export of [`CaseWhen`] and [`CaseWhenOptions`] from `vortex-array`.

pub use vortex_array::scalar_fn::builtin::case_when::CaseWhen;
pub use vortex_array::scalar_fn::builtin::case_when::CaseWhenOptions;

#[cfg(test)]
mod tests;
