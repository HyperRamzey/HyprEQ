//! Window and filter math: the Modified Bessel function `I0`, the Kaiser low-pass
//! design relation, and the half-Kaiser tail that caps the truncation discontinuity
//! of a truncated FIR.
//!
//! [`i0`] is the scalar power series the polyphase true-peak bank in [`crate::tp`]
//! runs once per phase per tap, and the half-Kaiser tail calls it once per fade to
//! normalise the window. It accumulates in `f64` and stops at the same relative
//! criterion as the Python reference (`term > 1e-18 · partial sum`).

/// Modified Bessel function of the first kind, order 0 (scalar power series).
#[must_use]
pub fn i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let mut term = 1.0f64;
    let mut s = 1.0f64;
    let mut k = 1.0f64;
    while term > 1e-18 * s {
        term *= q / (k * k);
        s += term;
        k += 1.0;
    }
    s
}

/// Kaiser window shape parameter for a low-pass stop-band **specification** `att_db`.
///
/// Kaiser 1974, as given in Oppenheim & Schafer, *Discrete-Time Signal Processing*,
/// section 7.5: for a Kaiser-windowed low-pass filter **of a given length and transition
/// width**, the stop-band attenuation the design targets maps to the window shape by
/// `beta = 0.1102·(att_db - 8.7)` above 50 dB. It is a design rule, not a property of the
/// samples of a bare window: a lone half-Kaiser fade has no transition band, and its
/// terminal weight is `1/I0(beta)` (see [`half_kaiser_tail_apply`]).
///
/// The true-peak bank in [`crate::tp`] calls this with [`crate::tp::STOPBAND_DB`]. The FIR
/// tails do **not** call it: `main.rs` passes fixed betas (18.0 offline, 16.0 real-time)
/// and only inverts this relation through [`kaiser_atten_db_from_beta`] to print a
/// design-equivalent figure.
#[must_use]
pub fn kaiser_beta(att_db: f64) -> f64 {
    if att_db > 50.0 {
        0.1102 * (att_db - 8.7)
    } else if att_db >= 21.0 {
        0.5842 * (att_db - 21.0).powf(0.4) + 0.07886 * (att_db - 21.0)
    } else {
        0.0
    }
}

/// Stop-band attenuation **specification** implied by a Kaiser `beta`, inverting the
/// `beta > 50` branch of [`kaiser_beta`]: `beta / 0.1102 + 8.7`.
///
/// This is the number `main.rs` prints next to the tail as the "low-pass design equivalent"
/// dB figure.
/// It is the attenuation a low-pass design with a chosen length and transition width would
/// target — **not** what the half-Kaiser fade achieves. The fade's terminal weight is
/// `1/I0(beta)` ≈ −135.87 dB at beta 18 and −119.02 dB at beta 16, and the reported
/// truncation floor is that weight times the unwindowed tail level. The two figures differ
/// by roughly 36 dB and must not be quoted interchangeably.
#[must_use]
pub fn kaiser_atten_db_from_beta(beta: f64) -> f64 {
    beta / 0.1102 + 8.7
}

/// Half-Kaiser fade applied to the last `tail` taps of a truncated FIR.
///
/// `w[t] = I0(beta·sqrt(1 - (t/tail)²)) / I0(beta)` for `t = 0..tail`, i.e. a
/// quarter Kaiser ramp from 1.0 down to `1/I0(beta)`, multiplied onto the tail in
/// place. This is what turns the −100 dB-class step discontinuity at the truncation
/// point into a taper, and it is the difference between the reported "unwindowed"
/// and "windowed" decay floors at the end of the IR.
///
/// What the fade actually guarantees is the window weight, not the low-pass design
/// figure [`kaiser_atten_db_from_beta`] prints: the last sample of the fade keeps
/// `I0(beta·sqrt(1 - ((tail-1)/tail)²)) / I0(beta)` of the unwindowed tail — about
/// −135.7 dB for beta 18 with an 8,192-tap fade and −118.5 dB for beta 16 with 2,048
/// taps — while the window edge tends to `1/I0(beta)` (−135.87 / −119.02 dB). The
/// achieved dBFS floor is the unwindowed tail level plus the local weight, which is
/// why the report prints both floors rather than one "attenuation" number.
///
/// The window is normalised by [`i0`] at `beta` (scalar), matching the Python, so
/// the first sample of the tail is multiplied by exactly `1.0` up to rounding.
pub fn half_kaiser_tail_apply(ir: &mut [f64], tail: usize, beta: f64) {
    if tail == 0 || tail > ir.len() {
        return;
    }
    let i0_beta = i0(beta);
    let start = ir.len() - tail;
    let inv_tail = 1.0 / tail as f64;
    for (j, r) in ir[start..].iter_mut().enumerate() {
        let tn = j as f64 * inv_tail;
        let arg = beta * (1.0 - tn * tn).max(0.0).sqrt();
        *r *= i0(arg) / i0_beta;
    }
}

#[cfg(test)]
fn rel_err(got: f64, want: f64) -> f64 {
    ((got - want) / want).abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i0_matches_known_values() {
        // Reference values from scipy.special.i0. The series is exact to ~1 ulp of
        // these, so the comparison is relative — at i0(18) ≈ 6.2e6 an absolute 1e-6
        // would be a demand for more precision than f64 has.
        assert_eq!(i0(0.0), 1.0);
        assert!((i0(1.0) - 1.266_065_877_752_008_2).abs() < 1e-14);
        assert!(
            rel_err(i0(5.0), 27.239_871_823_604_442) < 1e-14,
            "{}",
            i0(5.0)
        );
        assert!(
            rel_err(i0(18.0), 6_218_412.420_781_003) < 1e-15,
            "{}",
            i0(18.0)
        );
        // More scipy.special.i0 references, spanning the small-argument series and the
        // betas the Kaiser fades use. The vector path this used to be checked against is
        // gone: the tail is built from the scalar series, so the scalar is what is pinned.
        for (x, want) in [
            (0.25, 1.015_686_141_223_608),
            (0.5, 1.063_483_370_741_323_6),
            (1.5, 1.646_723_189_772_890_7),
            (2.0, 2.279_585_302_336_067),
            (10.0, 2_815.716_628_466_254),
            (16.0, 893_446.227_920_105),
        ] {
            assert!(rel_err(i0(x), want) < 1e-14, "i0({x}) = {}", i0(x));
        }
    }

    /// The number printed beside the tail as the "low-pass design equivalent" is a
    /// low-pass design specification, not the fade's attenuation. Pin what the fade
    /// actually does so the two cannot be quoted interchangeably again.
    #[test]
    fn the_half_kaiser_terminal_weight_is_one_over_i0_not_the_lowpass_design_figure() {
        for (beta, tail, expect_db) in [
            (18.0, 8192usize, -135.702_675_765_220_f64),
            (16.0, 2048usize, -118.486_882_884_349_f64),
        ] {
            let mut ir = vec![1.0f64; tail];
            half_kaiser_tail_apply(&mut ir, tail, beta);
            let last_db = 20.0 * ir[tail - 1].log10();
            assert!(
                (last_db - expect_db).abs() < 1e-9,
                "beta {beta}, tail {tail}: terminal weight {last_db:.6} dB, expected {expect_db:.6}"
            );
            let design = kaiser_atten_db_from_beta(beta);
            assert!(
                design - last_db > 30.0,
                "the low-pass design figure ({design:.2} dB) must not be quoted as the fade \
                 floor ({last_db:.2} dB)"
            );
        }
    }

    #[test]
    fn kaiser_beta_branches() {
        assert_eq!(kaiser_beta(20.0), 0.0);
        // 0.5842·(30-21)^0.4 + 0.07886·(30-21)
        let mid = 0.5842 * 9.0f64.powf(0.4) + 0.07886 * 9.0;
        assert!((kaiser_beta(30.0) - mid).abs() < 1e-15);
        assert!((kaiser_beta(80.0) - 0.1102 * (80.0 - 8.7)).abs() < 1e-15);
        assert!((kaiser_atten_db_from_beta(kaiser_beta(80.0)) - 80.0).abs() < 1e-9);
    }

    #[test]
    fn half_kaiser_starts_at_unity_and_only_shrinks() {
        let mut ir = vec![1.0f64; 1000];
        half_kaiser_tail_apply(&mut ir, 256, 18.0);
        assert_eq!(
            ir[..744],
            vec![1.0; 744],
            "everything before the tail is untouched"
        );
        assert!(
            (ir[744] - 1.0).abs() < 1e-12,
            "tail starts at unity: {}",
            ir[744]
        );
        for w in ir[744..].windows(2) {
            assert!(w[1] <= w[0] + 1e-15, "monotone taper");
        }
        let expect_last = i0(18.0 * (1.0 - (255.0f64 / 256.0).powi(2)).sqrt()) / i0(18.0);
        assert!((ir[999] - expect_last).abs() < 1e-15);
        assert!(ir[999] < 0.01 && ir[999] > 0.0, "ends deep: {}", ir[999]);
    }

    #[test]
    fn zero_or_oversized_tail_is_a_no_op() {
        let mut ir = vec![3.0f64; 8];
        half_kaiser_tail_apply(&mut ir, 0, 18.0);
        assert_eq!(ir, vec![3.0; 8]);
        half_kaiser_tail_apply(&mut ir, 9, 18.0);
        assert_eq!(
            ir,
            vec![3.0; 8],
            "a tail longer than the IR is skipped, like the Python guard"
        );
    }
}
