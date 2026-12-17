// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Re-export of [`IsNull`], which lives in `vortex-array` alongside [`IsNotNull`].
//!
//! [`IsNotNull`]: vortex_array::scalar_fn::builtin::is_not_null::IsNotNull

pub use vortex_array::scalar_fn::builtin::is_null::IsNull;
