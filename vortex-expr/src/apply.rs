// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use smallvec::SmallVec;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::ScalarFnArray;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_error::VortexResult;

use crate::BoundExpression;
use crate::Expression;

/// Evaluation of expressions over arrays.
pub trait ArrayExprExt: Sized {
    /// Apply a bound expression to this array, producing a new array in constant time.
    fn apply_bound(self, expr: &BoundExpression) -> VortexResult<ArrayRef>;

    /// Apply the expression to this array, producing a new array in constant time.
    fn apply(self, expr: &Expression) -> VortexResult<ArrayRef>;
}

impl ArrayExprExt for ArrayRef {
    fn apply_bound(self, expr: &BoundExpression) -> VortexResult<ArrayRef> {
        let BoundExpression::Scalar {
            scalar_fn,
            children,
            ..
        } = expr
        else {
            return Ok(self);
        };

        if let Some(scalar) = scalar_fn.as_opt::<Literal>() {
            return Ok(ConstantArray::new(scalar.clone(), self.len()).into_array());
        }

        let len = self.len();
        let children = children
            .iter()
            .map(|child| self.clone().apply_bound(child))
            .collect::<VortexResult<SmallVec<[ArrayRef; 4]>>>()?;

        Ok(ScalarFnArray::try_new_with_len(scalar_fn.clone(), children, len)?.into_array())
    }

    fn apply(self, expr: &Expression) -> VortexResult<ArrayRef> {
        let bound = expr.bind(self.dtype())?;
        self.apply_bound(&bound)
    }
}
