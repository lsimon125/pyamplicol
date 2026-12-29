// SPDX-License-Identifier: 0BSD
//! Trees at up to 77 decimal digits in Symbolica's [`Float256`].
//!
//! `Float256` keeps 256 bits on the stack, so an operation costs a fraction of
//! that of the MPFR-backed [`Float`] of the same width. 77 digits are the most
//! it can hold: `ceil(77 * log2(10))` is 256, one digit more asks for 260 bits.
//!
//! It is an arithmetic, not a second definition of the trees. It has neither
//! infinities, NaN nor a negative zero, and no exponents beyond ±2^30, so
//! whatever needs one of them is evaluated in `Float` instead, with the value
//! or the refusal `Float` gives:
//! - an operation without a `Float256` result (overflow, underflow, division by
//!   zero, a non-finite input) ends the `Float256` evaluation of its point;
//! - evaluators with a square root, logarithm or general power of anything but
//!   a constant (the sign of a zero selects the side of its branch cut), or with
//!   functions other than these and the scalar primitives, are never evaluated
//!   in `Float256`.

use super::*;
use std::panic::AssertUnwindSafe;
use symbolica::atom::Symbol;
use symbolica::evaluate::{ExportedInstructions, Instruction, Slot};

impl RusticolHighPrecisionNumber for Float256 {
    fn evaluate_loaded(
        evaluator: &mut LoadedEvaluator,
        params: &[Complex<Self>],
        out: &mut [Complex<Self>],
        _binary_precision: Option<u32>,
    ) -> RusticolResult<()> {
        if evaluator.float256_eval.is_none() {
            let exact = evaluator.exact_evaluator()?;
            let float256 = if has_float256_values(&exact.export_instructions()) {
                Ok(exact
                    .clone()
                    .map_coeff(&|c| Complex::new(Float256::from(&c.re), Float256::from(&c.im))))
            } else {
                Err(RusticolError::unsupported_precision(
                    "Float256 does not evaluate this function or its branch cut",
                ))
            };
            evaluator.float256_eval = Some(float256);
        }
        evaluator
            .float256_eval
            .as_mut()
            .expect("Float256 evaluator initialized")
            .as_mut()
            .map_err(|error| error.clone())?
            .evaluate(params, out);
        Ok(())
    }

    fn from_f64_constant(value: f64, _binary_precision: Option<u32>) -> Self {
        Float256::from_f64(value)
    }

    fn from_float(value: &Float, _binary_precision: Option<u32>) -> Self {
        Float256::from_float(value)
    }
}

/// Whether a program consists of arithmetic (integer powers included),
/// branches, calls of its own function bodies, the scalar primitives, and
/// square roots, logarithms and general powers of constants: a constant has
/// no negative zero.
fn has_float256_values<T>(program: &ExportedInstructions<T>) -> bool {
    let is_constant = |slot: &Slot| matches!(slot, Slot::Const(_));
    program
        .instructions
        .iter()
        .all(|instruction| match instruction {
            Instruction::Powf(_, base, ..) => is_constant(base),
            Instruction::Fun(_, call, _) => {
                let (symbol, tags, arguments) = &**call;
                [Symbol::SQRT, Symbol::LOG].contains(symbol) && arguments.iter().all(is_constant)
                    || program
                        .sub_evaluators
                        .iter()
                        .any(|body| body.symbol == *symbol && body.tags == *tags)
                    || crate::scalar_primitives::SCALAR_PRIMITIVES
                        .iter()
                        .any(|(name, _)| symbol.get_name() == *name)
            }
            _ => true,
        })
        && program
            .sub_evaluators
            .iter()
            .all(|body| has_float256_values(&body.instructions))
}

/// The values of a batch, one row of equal length per point, and what else the
/// evaluation reports, the same for every point.
pub(super) type PointRows<T, M> = (Vec<T>, M);

/// Evaluates `batch` in [`Float256`] if `binary_precision` allows, and in
/// `Float` otherwise. Both evaluations take the momenta of consecutive points,
/// the index of the first of them in `batch` and the precision.
///
/// After an arithmetic failure in a batch every point is evaluated alone, so a
/// value does not depend on the other points of its batch. An error of either
/// evaluation is that of `Float` for the whole batch.
pub(super) fn evaluate_float256_or_float<R, M>(
    runtime: &mut R,
    batch: &[Vec<[Float; 4]>],
    binary_precision: u32,
    mut float256: impl FnMut(
        &mut R,
        &[Vec<[Float256; 4]>],
        usize,
        Option<u32>,
    ) -> RusticolResult<PointRows<Float256, M>>,
    mut float: impl FnMut(
        &mut R,
        &[Vec<[Float; 4]>],
        usize,
        Option<u32>,
    ) -> RusticolResult<PointRows<Float, M>>,
) -> RusticolResult<PointRows<Float, M>> {
    let bits = Some(binary_precision);
    // The arithmetic reports its failures by unwinding.
    if binary_precision <= Float256::BITS && cfg!(panic = "unwind") {
        // `None`: an arithmetic failure. Of the runtime's state such an
        // evaluation changes only the evaluators' work space, which the next
        // one writes before it reads it.
        let mut attempt = |runtime: &mut R, first: usize, count: usize| {
            Float256::catch_arithmetic(AssertUnwindSafe(|| {
                let momenta: Vec<Vec<_>> = batch[first..first + count]
                    .iter()
                    .map(|point| {
                        point
                            .iter()
                            .map(|leg| leg.each_ref().map(Float256::from_float))
                            .collect()
                    })
                    .collect();
                float256(runtime, &momenta, first, bits)
            }))
            .ok()
            .transpose()
        };
        match attempt(runtime, 0, batch.len()) {
            Ok(Some((values, report))) => return Ok((to_floats(values), report)),
            Ok(None) if batch.len() > 1 => {
                let rows: RusticolResult<Vec<_>> = (0..batch.len())
                    .map(|point| match attempt(runtime, point, 1)? {
                        Some((values, report)) => Ok((to_floats(values), report)),
                        None => float(runtime, &batch[point..=point], point, bits),
                    })
                    .collect();
                if let Ok(rows) = rows {
                    let mut rows = rows.into_iter();
                    let (mut values, report) = rows.next().expect("at least two points");
                    values.extend(rows.flat_map(|(row, _)| row));
                    return Ok((values, report));
                }
            }
            Ok(None) | Err(_) => {}
        }
    }
    float(runtime, batch, 0, bits)
}

/// The same numbers as 256-bit `Float`s.
fn to_floats(values: Vec<Float256>) -> Vec<Float> {
    values.into_iter().map(|value| value.to_float()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use symbolica::evaluate::{FunctionRegistrationOptions, InliningPolicy};
    use symbolica::{parse, prelude::AtomCore, symbol};

    const BITS: u32 = 256;

    /// One point per energy, with a single leg at rest.
    fn batch(energies: &[f64]) -> Vec<Vec<[Float; 4]>> {
        let float = |value| Float::with_val(BITS, value);
        energies
            .iter()
            .map(|&energy| vec![[float(energy), float(0.0), float(0.0), float(0.0)]])
            .collect()
    }

    fn inverse_energies<T: RusticolHighPrecisionNumber>(points: &[Vec<[T; 4]>]) -> Vec<T>
    where
        Complex<T>: Real + EvaluationDomain,
    {
        points.iter().map(|point| point[0][0].inv()).collect()
    }

    /// 1/E of every point, and the calls: arithmetic, first point, points.
    fn evaluate(energies: &[f64], bits: u32) -> (Vec<Float>, Vec<(&'static str, usize, usize)>) {
        let mut calls = Vec::new();
        let (values, ()) = evaluate_float256_or_float(
            &mut calls,
            &batch(energies),
            bits,
            |calls, points, first, _| {
                calls.push(("Float256", first, points.len()));
                Ok((inverse_energies(points), ()))
            },
            |calls, points, first, _| {
                calls.push(("Float", first, points.len()));
                Ok((inverse_energies(points), ()))
            },
        )
        .unwrap();
        (values, calls)
    }

    #[test]
    fn float256_holds_77_digits() {
        assert_eq!(decimal_digits_to_bits(77), Float256::BITS);
        assert_eq!(evaluate(&[3.0, 7.0], 256).1, [("Float256", 0, 2)]);
        assert_eq!(evaluate(&[3.0, 7.0], 203).1, [("Float256", 0, 2)]);
        assert_eq!(decimal_digits_to_bits(78), 260);
        assert_eq!(evaluate(&[3.0, 7.0], 260).1, [("Float", 0, 2)]);
    }

    /// Division by zero, overflow and a non-finite input, in the calling
    /// thread and in another one: the points of a batch keep the values that
    /// they have alone.
    #[test]
    fn only_points_without_a_float256_value_are_evaluated_in_float() {
        let check = || {
            let energies = [3.0, 0.0, 7.0, f64::INFINITY, f64::NAN];
            let (values, calls) = evaluate(&energies, BITS);
            assert_eq!(
                calls,
                [
                    ("Float256", 0, 1),
                    ("Float256", 1, 1),
                    ("Float", 1, 1),
                    ("Float256", 2, 1),
                    ("Float", 3, 1),
                    ("Float", 4, 1),
                ]
            );
            for (value, energy) in values.iter().zip(energies) {
                let alone = &evaluate(&[energy], BITS).0[0];
                assert!(value == alone || energy.is_nan() && value.to_f64().is_nan());
            }
            assert_eq!(values[1].to_f64(), f64::INFINITY);
            assert_eq!(values[3].to_f64(), 0.0);
        };
        check();
        std::thread::spawn(check).join().unwrap();
    }

    #[test]
    fn an_error_is_that_of_float_for_the_whole_batch() {
        for energies in [[3.0, 7.0], [0.0, 7.0]] {
            let error = evaluate_float256_or_float(
                &mut (),
                &batch(&energies),
                BITS,
                |_, points, _, _| match inverse_energies(points)[..] {
                    [_] => Err(RusticolError::evaluation("Float256, one point")),
                    _ => Err::<PointRows<_, ()>, _>(RusticolError::evaluation("Float256")),
                },
                |_, points, _, _| {
                    Err(RusticolError::evaluation(format!(
                        "Float, {} points",
                        points.len()
                    )))
                },
            )
            .unwrap_err();
            assert_eq!(error.message(), "Float, 2 points");
        }
    }

    fn loaded(exact: ExpressionEvaluator<Complex<Rational>>, input_len: usize) -> LoadedEvaluator {
        LoadedEvaluator {
            eval: F64Evaluator::ExactOnly,
            exact_eval: Some(exact),
            exact_eval_source: None,
            double_eval: None,
            float256_eval: None,
            arb_eval: None,
            input_len,
            output_len: 1,
        }
    }

    fn compiled(expression: &str) -> LoadedEvaluator {
        crate::source_scalar::register_scalar_primitives();
        let parameters = [parse!("float256_x"), parse!("float256_y")];
        loaded(
            parse!(expression).evaluator(&parameters).build().unwrap(),
            2,
        )
    }

    fn value<T: RusticolHighPrecisionNumber>(
        evaluator: &mut LoadedEvaluator,
        arguments: &[[f64; 2]],
    ) -> RusticolResult<Complex<Float>>
    where
        Complex<T>: Real + EvaluationDomain,
        Float: From<T>,
    {
        let bits = Some(BITS);
        let arguments: Vec<_> = arguments
            .iter()
            .map(|&[re, im]| {
                Complex::new(
                    T::from_f64_constant(re, bits),
                    T::from_f64_constant(im, bits),
                )
            })
            .collect();
        let mut out = [complex_zero::<T>()];
        T::evaluate_loaded(evaluator, &arguments, &mut out, bits)?;
        let [Complex { re, im }] = out;
        Ok(Complex::new(re.into(), im.into()))
    }

    const ARGUMENTS: [[f64; 2]; 2] = [[1.3, -0.7], [0.4, 2.1]];

    #[test]
    fn evaluators_have_the_same_values_in_float256_and_in_float() {
        for expression in [
            "(float256_x + 2*𝑖*float256_y/3)^3/(float256_x - float256_y)^2",
            "𝜋*float256_x + float256_y/7",
            "sqrt(1/2)*float256_x + sqrt(-3)*float256_y + log(5)",
            "if(pyamplicol_scalar_v1::less(1, 2), float256_x/3, float256_y)",
            "pyamplicol_scalar_v1::real_part(float256_x/3)*float256_y",
        ] {
            let mut evaluator = compiled(expression);
            let fixed = value::<Float256>(&mut evaluator, &ARGUMENTS).unwrap();
            let float = value::<Float>(&mut evaluator, &ARGUMENTS).unwrap();
            let scale = float.norm_squared().sqrt();
            let error = ((fixed - &float).norm_squared().sqrt() / &scale).to_f64();
            assert!(error < 1e-75, "{expression}: {error:e}");
        }
    }

    /// The side of a branch cut can depend on the sign of a zero.
    #[test]
    fn evaluators_with_branch_cuts_stay_in_float() {
        let refused = |mut evaluator: LoadedEvaluator| {
            for _ in 0..2 {
                let error = value::<Float256>(&mut evaluator, &ARGUMENTS).unwrap_err();
                assert_eq!(error.kind(), crate::RusticolErrorKind::UnsupportedPrecision);
            }
            assert!(value::<Float>(&mut evaluator, &ARGUMENTS).is_ok());
        };
        refused(compiled("sqrt(float256_x) + float256_y"));
        refused(compiled("log(float256_x*float256_y)"));
        refused(compiled("float256_x^float256_y"));
        let nested = |body: &str| {
            parse!("float256_f(float256_x)*float256_y")
                .evaluator(&[parse!("float256_x"), parse!("float256_y")])
                .add_function_with_options(
                    symbol!("float256_f"),
                    vec![symbol!("float256_z")],
                    parse!(body),
                    FunctionRegistrationOptions::new().inlining(InliningPolicy::Never),
                )
                .unwrap()
                .build()
                .unwrap()
        };
        refused(loaded(nested("sqrt(float256_z) + 1"), 2));
        let mut arithmetic = loaded(nested("float256_z^2 + 1"), 2);
        assert!(value::<Float256>(&mut arithmetic, &ARGUMENTS).is_ok());
    }

    /// Failures inside an evaluator, one of them the NaN of a scalar
    /// primitive that `Float256` leaves to `Float`, spoil no later value.
    #[test]
    fn evaluators_survive_an_arithmetic_failure() {
        for (expression, failing) in [
            ("1/(float256_x - float256_y)", [[1.0, 0.0], [1.0, 0.0]]),
            (
                "if(pyamplicol_scalar_v1::less(float256_x, float256_y), float256_x, float256_y)",
                [[1.0, 1.0], [2.0, 0.0]],
            ),
        ] {
            let regular = [[3.0, 0.0], [5.0, 0.0]];
            let mut evaluator = compiled(expression);
            let before = value::<Float256>(&mut evaluator, &regular).unwrap();
            let failure = Float256::catch_arithmetic(AssertUnwindSafe(|| {
                value::<Float256>(&mut evaluator, &failing)
            }));
            assert!(failure.is_err(), "{expression}");
            assert_eq!(value::<Float256>(&mut evaluator, &regular).unwrap(), before);
        }
    }

    /// A leg on the beam axis with pz = -0 is longitudinal with the sign of
    /// the zero, which `Float256` does not have.
    #[test]
    fn the_sign_of_a_zero_is_left_to_float() {
        let sign = |zero: f64| {
            let [magnitude, source] = [1.0, zero].map(|x| Float::with_val(BITS, x));
            fortran_sign_generic(&magnitude, &source).to_f64()
        };
        assert_eq!((sign(0.0), sign(-0.0)), (1.0, -1.0));
        let sign =
            |source| Float256::catch_arithmetic(|| fortran_sign_generic(&Float256::ONE, &source));
        assert_eq!(sign(-Float256::ONE), Ok(-Float256::ONE));
        assert!(sign(Float256::ZERO).is_err());
    }
}
