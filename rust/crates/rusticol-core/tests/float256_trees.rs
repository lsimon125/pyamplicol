// SPDX-License-Identifier: 0BSD
//! Compiled trees at 77 decimal digits, which are evaluated in Symbolica's
//! `Float256`, against more digits, which need `Float`: every entry point has
//! the same values, and points without a `Float256` value (a vanishing
//! propagator, an overflow, a non-finite momentum) have what `Float` gives.
//!
//! The artifacts are those of `correlated_precision.rs`
//! (`RUSTICOL_CORRELATED_PRECISION_FIXTURE`) and of `compiled_graded_colour.rs`
//! (`RUSTICOL_GRADED_COLOUR_UUX_GG`).
#![cfg(all(feature = "symbolica-runtime", feature = "f64-symjit"))]

use rusticol_core::{NativeDecimalCorrelatedRequest, NativeRuntime};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use symbolica::domains::float::{Float, Real, RealLike};

const FLOAT256: u32 = 77;
const FLOAT: u32 = 78;
/// A reference for the errors of both.
const REFERENCE: u32 = 155;

/// Massless momenta: beams (E, 0, 0, ±E), then the outgoing legs.
fn beams(energy: i64, outgoing: &[[i64; 4]]) -> Vec<String> {
    [[energy, 0, 0, energy], [energy, 0, 0, -energy]]
        .iter()
        .chain(outgoing)
        .flatten()
        .map(ToString::to_string)
        .collect()
}

fn three_jets() -> [Vec<String>; 2] {
    [
        beams(
            650,
            &[
                [390, -360, -120, -90],
                [380, -120, 200, 300],
                [530, 480, -80, -210],
            ],
        ),
        beams(
            540,
            &[
                [390, -360, -120, -90],
                [250, 120, -160, -150],
                [440, 240, 280, 240],
            ],
        ),
    ]
}

/// u u~ > g g g with the gluons 3 and 4 parallel: 1/(k3 + k4)² diverges.
fn parallel() -> Vec<String> {
    beams(
        450,
        &[
            [150, 50, 100, 100],
            [300, 100, 200, 200],
            [450, -150, -300, -300],
        ],
    )
}

fn scaled(point: &[String], exponent: &str) -> Vec<String> {
    point.iter().map(|x| format!("{x}e{exponent}")).collect()
}

fn floats(values: &[String]) -> Vec<Float> {
    values
        .iter()
        .map(|value| Float::parse(value, Some(400)).unwrap())
        .collect()
}

/// The largest difference relative to the largest value.
fn difference(values: &[String], reference: &[String]) -> f64 {
    let (values, reference) = (floats(values), floats(reference));
    assert_eq!(values.len(), reference.len());
    let largest = |values: &mut dyn Iterator<Item = Float>| {
        values
            .map(|x| x.norm())
            .fold(Float::with_val(400, 0), |a, b| if a > b { a } else { b })
    };
    let scale = largest(&mut reference.iter().cloned());
    let error = largest(&mut values.iter().zip(&reference).map(|(a, b)| a.clone() - b));
    (error / &scale).to_f64()
}

/// `Float` tracks a precision per value and loses about 1e-72 of these trees;
/// the fixed 256 bits keep a few units of 1e-77. So this also shows that the
/// trees are evaluated in `Float256`.
fn agree(name: &str, evaluate: &mut dyn FnMut(u32) -> Vec<String>) {
    let difference = difference(&evaluate(FLOAT256), &evaluate(REFERENCE));
    assert!(difference <= 1e-75, "{name}: {difference:e}");
}

fn fixture(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from)
}

fn load(root: &std::path::Path, directory: &str, process: &str) -> NativeRuntime {
    NativeRuntime::load(root.join(directory), Some(process), None).unwrap()
}

/// The Born with the dipole T12, summed over the gluon 3's polarisations and
/// for a complex polarisation vector.
fn requests() -> Vec<NativeDecimalCorrelatedRequest> {
    let vector = [("0", "0"), ("120", "0.1"), ("-360", "7"), ("0", "0.3")]
        .map(|(re, im)| [re.to_owned(), im.to_owned()]);
    [BTreeMap::new(), BTreeMap::from([(3, vec![vector])])]
        .into_iter()
        .map(|vectors| NativeDecimalCorrelatedRequest {
            color_correlation: "T12".to_owned(),
            spin_vectors: Some(vectors),
        })
        .collect()
}

fn correlated(
    runtime: &mut NativeRuntime,
    momenta: &[String],
    points: usize,
    digits: u32,
) -> rusticol_core::RusticolResult<Vec<String>> {
    let evaluation = runtime.evaluate_correlated_many_with_precision(
        momenta,
        points,
        digits,
        &requests(),
        None,
    )?;
    Ok(evaluation.values.into_iter().flatten().collect())
}

#[test]
fn every_entry_point_has_the_values_of_float() {
    if let Some(root) = fixture("RUSTICOL_CORRELATED_PRECISION_FIXTURE") {
        let points = three_jets();
        let momenta = points.concat();
        let mut runtime = load(&root, "builtin/uux_ggg", "uux_ggg");
        agree("total", &mut |digits| {
            runtime
                .evaluate_with_precision(&momenta, 2, digits)
                .unwrap()
                .values
        });
        let mut resolved = |helicities: Option<&[String]>, digits| {
            runtime
                .evaluate_resolved_with_precision(&momenta, 2, digits, helicities, None)
                .unwrap()
        };
        agree("resolved", &mut |digits| resolved(None, digits).values);
        agree("resolved totals", &mut |digits| {
            resolved(None, digits).totals
        });
        let selected = ["h:-1,+1,-1,-1,+1", "h:+1,-1,-1,+1,+1"].map(str::to_owned);
        agree("selected helicities", &mut |digits| {
            resolved(Some(&selected), digits).values
        });
        agree("correlated", &mut |digits| {
            correlated(&mut runtime, &momenta, 2, digits).unwrap()
        });
        // Couplings, and a mass, that are derived model parameters.
        let mut runtime = load(&root, "ufo", "gg_ggg");
        agree("derived couplings", &mut |digits| {
            runtime
                .evaluate_with_precision(&momenta, 2, digits)
                .unwrap()
                .values
        });
        let mut runtime = load(&root, "ufo_w", "udx_wpg");
        let mass = float(&runtime.particle_mass_with_precision(24, 200).unwrap());
        let (energy, two) = (Float::with_val(700, 500), Float::with_val(700, 2));
        let recoil = energy.clone() - mass.clone() * &mass / (two.clone() * &two * &energy);
        let fraction = |x: i64| recoil.clone() * Float::with_val(700, x) / Float::with_val(700, 7);
        let (x, y, z) = (fraction(2), fraction(3), fraction(6));
        let zero = Float::with_val(700, 0);
        let momenta: Vec<String> = [
            [energy.clone(), zero.clone(), zero.clone(), energy.clone()],
            [energy.clone(), zero.clone(), zero, -energy.clone()],
            [two * &energy - &recoil, x.clone(), y.clone(), z.clone()],
            [recoil, -x, -y, -z],
        ]
        .iter()
        .flatten()
        .map(|x| format!("{x:.150e}"))
        .collect();
        agree("derived mass", &mut |digits| {
            runtime
                .evaluate_with_precision(&momenta, 1, digits)
                .unwrap()
                .values
        });
    }
    if let Some(root) = fixture("RUSTICOL_GRADED_COLOUR_UUX_GG") {
        let mut runtime = NativeRuntime::load(root, None, None).unwrap();
        let momenta = beams(700, &[[700, 200, 300, 600], [700, -200, -300, -600]]);
        agree("graded", &mut |digits| {
            runtime
                .evaluate_graded_with_precision(&momenta, 1, digits, None)
                .unwrap()
                .values
        });
    }
}

fn float(text: &str) -> Float {
    Float::parse(text, Some(700)).unwrap()
}

/// In the calling thread and in another one, without a panic message.
#[test]
fn points_without_a_float256_value_have_those_of_float() {
    let Some(root) = fixture("RUSTICOL_CORRELATED_PRECISION_FIXTURE") else {
        return;
    };
    static PANICS: AtomicUsize = AtomicUsize::new(0);
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        PANICS.fetch_add(1, Ordering::Relaxed);
        hook(info);
    }));
    let check = move || {
        let mut runtime = load(&root, "builtin/uux_ggg", "uux_ggg");
        let [regular, other] = three_jets();
        let mut nan = regular.clone();
        nan[9] = "nan".to_owned();
        let failing = [
            ("vanishing propagator", parallel()),
            ("overflow", scaled(&regular, "170000000")),
            ("underflow", scaled(&regular, "-170000000")),
            ("not a number", nan),
        ];
        let mut total = |momenta: &[String], points, digits| {
            let evaluation = runtime.evaluate_with_precision(momenta, points, digits);
            evaluation.unwrap().values
        };
        let alone = [&regular, &other].map(|point| total(point, 1, FLOAT256).remove(0));
        for (name, point) in &failing {
            let batch = [regular.clone(), point.clone(), other.clone()].concat();
            let values = total(&batch, 3, FLOAT256);
            assert_eq!([&values[0], &values[2]], [&alone[0], &alone[1]], "{name}");
            let (value, float) = (&values[1], &total(point, 1, FLOAT)[0]);
            assert!(
                !floats(std::slice::from_ref(value))[0].is_finite(),
                "{name}: {value}"
            );
            assert_eq!(value, float, "{name}");
        }
        for (name, point) in &failing {
            let batch = [regular.clone(), point.clone(), other.clone()].concat();
            let [value, float] =
                [FLOAT256, FLOAT].map(|digits| correlated(&mut runtime, &batch, 3, digits));
            match (value, float) {
                (Err(error), Err(expected)) => assert_eq!(error, expected, "{name}"),
                (Ok(values), Ok(expected)) => {
                    // Request-major, three points of two components each.
                    for (index, (value, expected)) in values.iter().zip(&expected).enumerate() {
                        if index % 6 / 2 == 1 {
                            assert_eq!(value, expected, "{name}");
                        }
                    }
                    let regular = |values: &[String]| {
                        let kept = values.iter().enumerate().filter(|(i, _)| i % 6 / 2 != 1);
                        kept.map(|(_, value)| value.clone()).collect::<Vec<_>>()
                    };
                    let difference = difference(&regular(&values), &regular(&expected));
                    assert!(difference <= 1e-73, "{name}: {difference:e}");
                }
                (value, float) => panic!("{name}: {value:?}, {float:?}"),
            }
        }
    };
    check();
    std::thread::spawn(check).join().unwrap();
    assert_eq!(PANICS.load(Ordering::Relaxed), 0);
}
