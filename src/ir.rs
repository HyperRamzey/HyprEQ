//! Minimum-phase FIR synthesis, concha-notch policy, and the audit export.
//!
//! [`synthesize_minimum_phase_ir`] is the heart of the tool: it turns control knots
//! `(freq_hz, gain_dB)` into a truncated **minimum-phase** impulse response by
//! Hilbert–cepstral folding — take the log-magnitude, extend it to a full Hermitian
//! spectrum, transform to the cepstrum, keep and double the causal half, transform
//! back, exponentiate. The result has the requested magnitude and the *smallest*
//! achievable phase lag, so the impulse peak sits at sample 0 with no pre-ringing:
//! a filter that fixes a resonance without smearing transients backwards.
//!
//! Four things in here are policy rather than maths, and they are the reason the
//! output is not simply `scipy.signal.minimum_phase(...)`:
//!
//! * **preamp** — the curve is normalised so its largest boost lands at
//!   `headroom_db`, i.e. the filter can never make the signal louder than
//!   `headroom_db` above full scale, whatever the measurement said.
//! * **the low-frequency taper** — the correction is faded to 0 dB below the
//!   audible band: 0.00 dB at ≤10 Hz, then a raised-cosine ramp to the full
//!   correction at ≥20 Hz. Content that low is inaudible on headphones, so a
//!   correction there spends excursion and headroom for nothing. The realised
//!   magnitude therefore intentionally diverges from the control curve under
//!   20 Hz, while the control curve itself (and the audit table) is unchanged.
//!   In the phase-matched stereo path the taper is applied to the common
//!   `(L+R)/2` correction only; the L/R differential `(L-R)/2` is preserved
//!   untapered, because a 10–20 Hz transition in the zero-phase ratio has a
//!   pre-ring long enough to push the measured IGD above the < 1 µs target
//!   (measured: 0.17 µs → 12.48 µs at the 16,384-tap test geometry).
//! * **the HF wire** — above `hf_bypass_hz` the control knots are `0.00 dB` by
//!   construction (see [`crate::model::derive_ctrl_pts_from_raw`]), so the coupler's
//!   half-wave cylinder null is left alone instead of being boosted into a
//!   sibilance peak. `gauss_apodize` adds a Gaussian roll-off above 20.2 kHz for
//!   callers that want the legacy brickwall behaviour.
//! * **half-Kaiser tail** — truncating an infinitely-supported minimum-phase IR is a
//!   step discontinuity, which is a broadband error. Fading the last `n_tail` taps
//!   turns that step into a taper; both floors are reported so the taper's effect is
//!   auditable rather than implied.

use crate::fft::{self, ifft, irfft, rfftfreq};
use crate::model::{round4, Point};
use crate::pchip::Pchip;
use crate::window::half_kaiser_tail_apply;
use rustfft::num_complex::Complex64;
use std::fmt;
use std::path::{Path, PathBuf};

/// Concha / driver-reflection notch policy inside `notch_range_hz`.
///
/// A coupler null at 3–4 kHz is largely *non-minimum-phase* (a reflection zero
/// outside the unit circle, plus L/R and head-to-head variation), so the boost a
/// straight inversion asks for there is not a boost the ear will hear consistently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotchMode {
    /// Cap positive boosts smoothly at `safe_cap_db` via `tanh` — the default.
    Safe,
    /// Leave the regularised fill exactly as the control knots say.
    Original,
    /// Clamp positive boosts in the range to `0.00 dB`.
    Zero,
}

impl NotchMode {
    pub const CHOICES: [&'static str; 3] = ["safe", "original", "zero"];

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Safe => "safe",
            Self::Original => "original",
            Self::Zero => "zero",
        }
    }

    /// The mode a choice string names, or `None` for anything else.
    ///
    /// It answers a yes/no question and carries no wording, because the only caller that can fail
    /// is the CLI, and there the message has to be argparse's: `--notch-mode` is rejected by
    /// the CLI's own choice check with `invalid choice: 'x' (choose from 'safe', 'original',
    /// 'zero')` and exit code 2. A second, library-worded rejection next to it could only ever be
    /// dead — and it was: the one production caller threw its `Err` away and rebuilt argparse's
    /// sentence by hand.
    ///
    /// Space and case are folded here, which is a courtesy to library callers. It is *not* what
    /// the CLI does: argparse compares choices exactly, so `--notch-mode SAFE` is a usage error,
    /// and `validate_choice` is what enforces that.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "safe" => Some(Self::Safe),
            "original" => Some(Self::Original),
            "zero" => Some(Self::Zero),
            _ => None,
        }
    }
}

impl fmt::Display for NotchMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Anything that stops a synthesis or a policy step: a bad notch mode, a control
/// curve too short to interpolate, an FFT size too small to fold.
#[derive(Debug, Clone)]
pub struct IrError(pub String);

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for IrError {}

/// What one synthesis produced, including the numbers the report prints.
#[derive(Debug, Clone)]
pub struct IrResult {
    /// The truncated, tail-faded minimum-phase FIR (`n_taps` samples, `f64`).
    pub ir: Vec<f64>,
    /// Normalised target magnitude on the FFT grid, `n_fft/2 + 1` bins. Kept because
    /// the verification plot needs the *linear-phase* counterpart impulse response,
    /// which is `irfft(mag_lin)` — the pre-ringing this method removes.
    pub mag_lin: Vec<f64>,
    /// Largest boost in the curve, before normalisation, dB.
    pub max_boost_db: f64,
    /// Applied preamp, dB (`headroom_db - max_boost_db`).
    pub preamp_db: f64,
    /// Share of the full-length filter's energy that survives truncation, %.
    pub energy_pct: f64,
    /// Level of the last 128 taps before the fade, dBFS.
    pub unwindowed_floor_dbfs: f64,
    /// Level of the last 100 taps after the fade, dBFS.
    pub windowed_floor_dbfs: f64,
}

/// `20·log10(Σ|h|)` — the worst-case (all-phase-aligned) gain of the filter, which is
/// the bound a user should compare a ceiling against.
#[must_use]
pub fn l1_gain_db(ir: &[f64]) -> f64 {
    crate::tp::db_from_peak(ir.iter().map(|h| h.abs()).sum())
}

/// Synthesise a minimum-phase FIR from control knots.
///
/// * `n_fft` — complex FFT length; sets the frequency resolution `fs/n_fft` of the
///   target grid. Must be even and at least 4.
/// * `n_taps` — output length. The filter is truncated, not windowed over its whole
///   length, so the transition band is whatever `n_taps` gives.
/// * `n_tail` — half-Kaiser fade length (`0` disables the fade).
/// * `kaiser_beta` — shape of that fade (`18.0` offline, `16.0` for the real-time IRs).
// The signature mirrors the reference's `synthesize_minimum_phase_ir` one parameter at a
// time, which is what makes the two auditable against each other line by line; bundling the
// numbers into a struct would trade that for a second naming of the same values.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_minimum_phase_ir(
    ctrl_pts: &[(f64, f64)],
    fs: u32,
    n_fft: usize,
    n_taps: usize,
    n_tail: usize,
    headroom_db: f64,
    gauss_apodize: bool,
    kaiser_beta: f64,
) -> Result<IrResult, IrError> {
    if fs == 0 {
        // The reference has one rate guard and this is its message. Every time constant,
        // bin width and millisecond figure below divides by the rate.
        return Err(IrError("sample rate must be positive (got 0)".to_string()));
    }
    if ctrl_pts.len() < 2 {
        return Err(IrError(
            "control curve needs at least two knots to interpolate".to_string(),
        ));
    }
    if n_fft < 4 || !n_fft.is_multiple_of(2) {
        return Err(IrError(format!(
            "n_fft must be even and >= 4 (got {n_fft})"
        )));
    }
    if n_taps == 0 || n_taps > n_fft {
        return Err(IrError(format!(
            "n_taps must be in 1..=n_fft (got {n_taps} taps, n_fft {n_fft})"
        )));
    }

    let target_db = eval_target_db(ctrl_pts, fs, n_fft, gauss_apodize);
    let max_boost_db = target_db.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let preamp_db = headroom_db - max_boost_db;

    let mag_lin: Vec<f64> = target_db
        .iter()
        .map(|db| 10f64.powf((db + preamp_db) / 20.0))
        .collect();
    let min_phase_spec = minimum_phase_spectrum(&mag_lin, n_fft)?;
    let ir_full: Vec<f64> = ifft(&min_phase_spec).iter().map(|c| c.re).collect();

    let mut ir = ir_full[..n_taps].to_vec();
    let unwindowed_floor_dbfs = db_floor(&ir, 128);

    half_kaiser_tail_apply(&mut ir, n_tail, kaiser_beta);

    let windowed_floor_dbfs = db_floor(&ir, 100);

    // Compensated, and it is not decoration: the ratio is printed with twelve significant
    // digits, and on the ft1pro curve at the default tap count the true value is
    // 99.9999999999 while a left-to-right walk reports exactly 100.0000000000 — a
    // one-sided difference in the printed report, on identical filters.
    let energy_in = crate::accum::sum_of_squares(&ir);
    let energy_full = crate::accum::sum_of_squares(&ir_full);
    let energy_pct = energy_in / energy_full * 100.0;

    Ok(IrResult {
        ir,
        mag_lin,
        max_boost_db,
        preamp_db,
        energy_pct,
        unwindowed_floor_dbfs,
        windowed_floor_dbfs,
    })
}

/// Synthesizes minimum-phase IRs for a stereo pair under a single shared preamp.
///
/// Normalizes the hotter ear to `headroom_db` and applies that exact same preamp to both ears,
/// so the interaural level offset (balance) is preserved rather than erased by independent normalization.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_stereo_minimum_phase_ir(
    left_ctrl: &[(f64, f64)],
    right_ctrl: &[(f64, f64)],
    fs: u32,
    n_fft: usize,
    n_taps: usize,
    n_tail: usize,
    headroom_db: f64,
    gauss_apodize: bool,
    kaiser_beta: f64,
) -> Result<(IrResult, IrResult), IrError> {
    let mut left = synthesize_minimum_phase_ir(
        left_ctrl,
        fs,
        n_fft,
        n_taps,
        n_tail,
        headroom_db,
        gauss_apodize,
        kaiser_beta,
    )?;
    let mut right = synthesize_minimum_phase_ir(
        right_ctrl,
        fs,
        n_fft,
        n_taps,
        n_tail,
        headroom_db,
        gauss_apodize,
        kaiser_beta,
    )?;
    let shared_max_boost = left.max_boost_db.max(right.max_boost_db);
    let shared_preamp = headroom_db - shared_max_boost;

    let scale_channel = |ch: &mut IrResult| {
        let diff = shared_preamp - ch.preamp_db;
        if diff.abs() > 1e-9 {
            let scale = 10.0f64.powf(diff / 20.0);
            for x in &mut ch.ir {
                *x *= scale;
            }
            for m in &mut ch.mag_lin {
                *m *= scale;
            }
            ch.preamp_db = shared_preamp;
            ch.unwindowed_floor_dbfs += diff;
            ch.windowed_floor_dbfs += diff;
        }
    };
    scale_channel(&mut left);
    scale_channel(&mut right);
    Ok((left, right))
}

/// At or below this frequency the correction is 0.00 dB: sub-20 Hz content is
/// inaudible on headphones, so boosting or cutting it only spends excursion and
/// preamp headroom.
const LF_TAPER_ZERO_HZ: f64 = 10.0;

/// At or above this frequency the control curve is applied at full strength. Between
/// the two corners the correction is multiplied by a raised cosine, so the taper is
/// continuous and the curve's lowest knot (usually 20 Hz) is not stepped.
const LF_TAPER_FULL_HZ: f64 = 20.0;

/// Raised-cosine taper weight `w(f) ∈ [0, 1]` for the inaudible band: `0` at
/// [`LF_TAPER_ZERO_HZ`] and below, `1` at [`LF_TAPER_FULL_HZ`] and above.
#[must_use]
fn low_frequency_taper_weight(f: f64) -> f64 {
    if f <= LF_TAPER_ZERO_HZ {
        0.0
    } else if f >= LF_TAPER_FULL_HZ {
        1.0
    } else {
        let x = (f - LF_TAPER_ZERO_HZ) / (LF_TAPER_FULL_HZ - LF_TAPER_ZERO_HZ);
        0.5 * (1.0 - (std::f64::consts::PI * x).cos())
    }
}

/// Evaluate a PCHIP control curve on the `rfftfreq(n_fft, fs)` grid unchanged by the
/// low-frequency taper, optionally apodizing above 20.2 kHz.
///
/// The stereo phase-matched path needs the raw per-ear curves so it can split them into
/// the common correction (which the LF taper shapes) and the L/R differential (which it
/// must not touch); the mono path calls [`eval_target_db`] instead.
fn eval_curve_db(ctrl_pts: &[(f64, f64)], fs: u32, n_fft: usize, gauss_apodize: bool) -> Vec<f64> {
    let f_nodes: Vec<f64> = ctrl_pts.iter().map(|p| p.0).collect();
    let g_nodes: Vec<f64> = ctrl_pts.iter().map(|p| p.1).collect();
    let curve = Pchip::new(&f_nodes, &g_nodes);

    let fs_f = fs as f64;
    let freqs = rfftfreq(n_fft, fs_f);
    let mut target_db: Vec<f64> = freqs.iter().map(|&f| curve.eval(f)).collect();

    if gauss_apodize {
        let (f_start, width) = gauss_apodize_params(fs);
        for (f, db) in freqs.iter().zip(target_db.iter_mut()) {
            if *f > f_start {
                let x = (f - f_start) / width;
                *db += -3.0103 * x * x;
            }
        }
    }
    target_db
}

/// Evaluate a PCHIP control curve on the `rfftfreq(n_fft, fs)` grid, taper the
/// correction to 0 dB below the audible band (see [`LF_TAPER_ZERO_HZ`]), and
/// optionally apodize above 20.2 kHz.
fn eval_target_db(ctrl_pts: &[(f64, f64)], fs: u32, n_fft: usize, gauss_apodize: bool) -> Vec<f64> {
    let freqs = rfftfreq(n_fft, fs as f64);
    let mut target_db = eval_curve_db(ctrl_pts, fs, n_fft, gauss_apodize);
    // The PCHIP already clamps a query below its lowest knot to that knot's gain, so
    // the taper is applied to the clamped value and DC evaluates to exactly 0 dB.
    for (db, &f) in target_db.iter_mut().zip(&freqs) {
        *db *= low_frequency_taper_weight(f);
    }
    target_db
}

/// Hilbert-cepstral full-spectrum minimum-phase reconstruction from a half-spectrum linear magnitude.
fn minimum_phase_spectrum(mag_lin: &[f64], n_fft: usize) -> Result<Vec<Complex64>, IrError> {
    let log_mag: Vec<f64> = mag_lin.iter().map(|m| m.max(1e-18).ln()).collect();

    // Hermitian extension of a *real, even* log-magnitude: log_mag[-2:0:-1] mirrors
    // the interior bins, so the cepstrum comes out real and the fold is exact.
    let bins = log_mag.len();
    let mut log_spec_full = Vec::with_capacity(n_fft);
    log_spec_full.extend_from_slice(&log_mag);
    for k in (1..bins - 1).rev() {
        log_spec_full.push(log_mag[k]);
    }
    if log_spec_full.len() != n_fft {
        return Err(IrError(format!(
            "internal: spectrum length {} != n_fft {n_fft}",
            log_spec_full.len()
        )));
    }

    let cepstrum: Vec<f64> = ifft(
        &log_spec_full
            .iter()
            .map(|&v| Complex64::new(v, 0.0))
            .collect::<Vec<_>>(),
    )
    .iter()
    .map(|c| c.re)
    .collect();

    // Cepstral lifter: keep n=0 and n=n/2 once, the causal half twice.
    let half = n_fft / 2;
    let lifted: Vec<Complex64> = cepstrum
        .iter()
        .enumerate()
        .map(|(n, &c)| {
            let w = if n == 0 || n == half {
                1.0
            } else if n < half {
                2.0
            } else {
                0.0
            };
            Complex64::new(c * w, 0.0)
        })
        .collect();

    Ok(crate::fft::fft(&lifted).iter().map(|c| c.exp()).collect())
}

/// One-sided support, in samples, of the symmetric zero-phase differential response
/// `D(f) = sqrt(M_L(f) / M_R(f))` whose log-magnitude is `half_diff_db`.
///
/// `D` is real and even in frequency, so its impulse response is real and even in time:
/// whatever it does on `[-R, 0]` it also does on `[0, R]`. `R` is the last one-sided
/// sample that still matters by either of two criteria, whichever is longer:
///
/// * amplitude — `|d[n]| > 10⁻⁴ · max|d|` (about −80 dB relative to the peak), which
///   catches the visible ring; and
/// * energy — the smallest `R` that leaves at most `10⁻⁶` of the total energy outside
///   `[-R, R]`, which catches a broad, low-level skirt the amplitude threshold misses.
///
/// When the ears are identical `D(f) = 1`, the response is a delta at `n = 0`, and the
/// result is 0. This is the number the phase-matched delay is built from: a fixed
/// `n_taps / 2` delay wastes half the filter, and the differential only rings for a few
/// hundred samples even with several dB of bass mismatch.
#[must_use]
fn differential_ring_samples(half_diff_db: &[f64], n_fft: usize) -> usize {
    let bins = half_diff_db.len();
    let mut spec = Vec::with_capacity(n_fft);
    spec.extend(
        half_diff_db
            .iter()
            .map(|&db| Complex64::new(10f64.powf(db / 20.0), 0.0)),
    );
    // Hermitian extension of a real, even spectrum: the interior bins mirrored back.
    for k in (1..bins - 1).rev() {
        spec.push(Complex64::new(10f64.powf(half_diff_db[k] / 20.0), 0.0));
    }
    let ir: Vec<f64> = ifft(&spec).iter().map(|c| c.re).collect();

    let peak = ir.iter().cloned().fold(0.0f64, |a, v| a.max(v.abs()));
    if peak <= 0.0 || !peak.is_finite() {
        return 0;
    }
    let amplitude_floor = peak * 1e-4;
    let total_energy: f64 = ir.iter().map(|v| v * v).sum();
    let energy_budget = total_energy * 1e-6;

    let half = n_fft / 2;
    // Energy still outside the symmetric window `[-m, m]`, starting with everything but DC.
    let mut outside = total_energy - ir[0] * ir[0];
    let mut ring_amplitude = 0usize;
    let mut ring_energy = 0usize;
    // A perfect delta has nothing outside `[-0, 0]`, so the empty-window case is checked
    // before the loop; otherwise the first paired index (m = 1) would be reported and
    // identical ears would ring for one sample instead of zero.
    let mut energy_done = outside <= energy_budget;
    for m in 1..=half {
        let pos = ir[m];
        let neg = ir[n_fft - m];
        // The Nyquist sample is its own mirror; every other index is paired with `n-m`.
        let pair_energy = if m == half {
            pos * pos
        } else {
            pos * pos + neg * neg
        };
        outside -= pair_energy;
        if pos.abs() > amplitude_floor || neg.abs() > amplitude_floor {
            ring_amplitude = m;
        }
        if !energy_done && outside <= energy_budget {
            ring_energy = m;
            energy_done = true;
        }
    }
    ring_amplitude.max(ring_energy)
}

/// Stop condition for the phase-matched delay search, in microseconds. The documented
/// target is 1 µs; the search stops at 0.9 µs so a pair that just clears the stop keeps
/// at least 10% margin, because rustfft's ULP-level structural differences between
/// platforms can move the measured interaural group delay slightly.
const IGD_SEARCH_STOP_US: f64 = 0.9;

/// Synthesize a phase-matched stereo FIR pair `(left, right, shared_delay_samples)` that delivers
/// per-ear magnitude correction with zero interaural phase / group-delay mismatch.
///
/// Independent minimum-phase L/R filters ([`synthesize_stereo_minimum_phase_ir`]) convert any
/// low-frequency L/R magnitude trim into an interaural group-delay difference via the Hilbert
/// transform; Møller et al. (JAES 55(3), pp. 115–134, March 2007) showed that >35 µs of dichotic
/// low-frequency group-delay mismatch shifts the stereo image laterally independent of program
/// material.
///
/// Here both channels share the minimum-phase response of the geometric-mean magnitude
/// `M_c(f) = sqrt(M_L(f) * M_R(f))` and multiply it by real, zero-phase differential ratios
/// `M_L(f) / M_c(f)` and `M_R(f) / M_c(f)`. Both full responses are shifted by an identical causal
/// modeling delay so the symmetric differential pre-ringing is held cleanly inside `[0..n_taps]`,
/// which keeps the channels sample-aligned and targets a measured interaural group delay
/// below 1 µs while preserving exact L/R magnitude targets. The LF taper acts on the common
/// part of the correction only; the L/R differential is preserved as specified (see the module
/// note on the taper).
///
/// The delay is not a constant, and it is not read off the differential's ring alone.
/// [`differential_ring_samples`] says where the differential has decayed to −80 dB (or
/// leaves 10⁻⁶ of its energy), but the half-Kaiser fades sit at the ends of the output
/// and are symmetric about the differential only at `n_taps/2`: an off-centre delay
/// windows the differential's long low-frequency tails asymmetrically, and the measured
/// IGD grows far beyond what the ring suggests — a 4 dB bass shelf has a 288-sample ring
/// but 424 µs of IGD at the ring-derived delay. The start is therefore
/// `ring + max(guard, fade_length)`, so the leading fade ends before the pre-ring begins
/// (the shipped `dt770_80` case at 8,192 taps measured 722 µs when a 280-sample fade
/// reached 216 samples into a 1,058-sample ring), and the synthesis then measures the
/// candidate pair's interaural group delay and grows the delay by 1.5× until it is at or
/// below 0.9 µs (a 10% margin under the 1 µs target), capped at `n_taps/2` where the
/// window is symmetric and more delay buys no geometry. Ears that are close stop far inside the filter; a mismatched bass shelf
/// walks to the cap. At the cap a pair can remain above the 1 µs target (the
/// `dt770_80` CLI case returns 4,096 samples and 23.4 µs) but stays inside the published
/// 35 µs dichotic threshold (Møller et al. 2007). Measured on the shipped curves: a
/// 0.5 dB trim stops at 1,324 samples / 0.72 µs at the 16,384-tap test geometry and
/// 1,531 / 0.62 µs at the 65,536-tap production geometry; a 4 dB shelf reaches
/// 8,192 / 0.13 µs and 31,366 / 0.29 µs. Both channels use the same delay and the same
/// fade length, so the pair remains sample-aligned.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_stereo_phase_matched_ir(
    left_ctrl: &[(f64, f64)],
    right_ctrl: &[(f64, f64)],
    fs: u32,
    n_fft: usize,
    n_taps: usize,
    n_tail: usize,
    headroom_db: f64,
    gauss_apodize: bool,
    kaiser_beta: f64,
) -> Result<(IrResult, IrResult, usize), IrError> {
    if fs == 0 {
        return Err(IrError("sample rate must be positive (got 0)".to_string()));
    }
    if left_ctrl.len() < 2 || right_ctrl.len() < 2 {
        return Err(IrError(
            "control curve needs at least two knots to interpolate".to_string(),
        ));
    }
    if n_fft < 4 || !n_fft.is_multiple_of(2) {
        return Err(IrError(format!(
            "n_fft must be even and >= 4 (got {n_fft})"
        )));
    }
    if n_taps < 4 || n_taps > n_fft {
        return Err(IrError(format!(
            "n_taps must be in 4..=n_fft for phase-matched stereo (got {n_taps} taps, n_fft {n_fft})"
        )));
    }

    // Split each ear into the common correction `(L+R)/2` and the L/R differential
    // `(L-R)/2`. The LF taper is applied to the common part only. Tapering the
    // differential would put the 10–20 Hz raised-cosine transition into the
    // zero-phase ratio `D(f)`, whose pre-ring is long relative to the tap budget;
    // measured against the crate it raises the peak IGD of a 4 dB bass shelf from
    // 0.17 µs to 12.48 µs at the 16,384-tap test geometry even at the n_taps/2 cap,
    // so the existing < 1 µs guarantee and a per-ear taper cannot both hold here.
    // The differential is precisely what this mode preserves, and below 10 Hz it is
    // the only correction left (the common part is 0 dB).
    let freqs = rfftfreq(n_fft, fs as f64);
    let left_raw = eval_curve_db(left_ctrl, fs, n_fft, gauss_apodize);
    let right_raw = eval_curve_db(right_ctrl, fs, n_fft, gauss_apodize);
    let mut target_l_db = Vec::with_capacity(left_raw.len());
    let mut target_r_db = Vec::with_capacity(left_raw.len());
    let mut diff_db = Vec::with_capacity(left_raw.len());
    for (i, &f) in freqs.iter().enumerate() {
        let common_db = 0.5 * (left_raw[i] + right_raw[i]);
        // Half the L/R difference is the log-magnitude of the zero-phase differential
        // `D(f) = sqrt(M_L/M_R)`; it is kept untapered and drives both the exact per-bin
        // ratio and the ring that seeds the delay search.
        let half_diff_db = 0.5 * (left_raw[i] - right_raw[i]);
        let tapered_common = common_db * low_frequency_taper_weight(f);
        target_l_db.push(tapered_common + half_diff_db);
        target_r_db.push(tapered_common - half_diff_db);
        diff_db.push(half_diff_db);
    }
    let max_l = target_l_db
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let max_r = target_r_db
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let shared_max_boost = max_l.max(max_r);
    let shared_preamp = headroom_db - shared_max_boost;

    let mag_l: Vec<f64> = target_l_db
        .iter()
        .map(|db| 10f64.powf((db + shared_preamp) / 20.0))
        .collect();
    let mag_r: Vec<f64> = target_r_db
        .iter()
        .map(|db| 10f64.powf((db + shared_preamp) / 20.0))
        .collect();
    // Compute geometric-mean magnitude and differential ratios directly in dB space to avoid
    // intermediate `mag_l * mag_r` f64 underflow on deeply apodized ultrasonic bins.
    let mag_c: Vec<f64> = target_l_db
        .iter()
        .zip(&target_r_db)
        .map(|(&l_db, &r_db)| 10f64.powf((0.5 * (l_db + r_db) + shared_preamp) / 20.0))
        .collect();

    let hc_full = minimum_phase_spectrum(&mag_c, n_fft)?;
    let half = n_fft / 2;
    let mut hl_full = Vec::with_capacity(n_fft);
    let mut hr_full = Vec::with_capacity(n_fft);
    for (k, &hc) in hc_full.iter().enumerate() {
        let bin = if k <= half { k } else { n_fft - k };
        let mc = mag_c[bin];
        // A common magnitude below -360 dBFS is numerically silent: `minimum_phase_spectrum`
        // has already floored its log at 1e-18, so a differential ratio applied here would
        // be a ratio of nothing. This is reachable through the public API - `headroom_db`
        // is only required to be finite (main.rs), and e.g. -400 dB puts every bin below
        // 1e-18 - so the guard stays even though the apodizer alone bottoms out near -16 dB.
        let (dl, dr) = if mc > 1e-18 {
            let ratio = 10f64.powf(diff_db[bin] / 20.0);
            (ratio, 1.0 / ratio)
        } else {
            (1.0, 1.0)
        };
        hl_full.push(hc * dl);
        hr_full.push(hc * dr);
    }

    let ir_l_full: Vec<f64> = ifft(&hl_full).iter().map(|c| c.re).collect();
    let ir_r_full: Vec<f64> = ifft(&hr_full).iter().map(|c| c.re).collect();

    // The differential's amplitude/energy ring is only a *floor* for the delay, not a
    // guarantee. The half-Kaiser fades are applied at the two ends of the output, so they
    // are symmetric about the zero-phase differential only when the delay is n_taps/2;
    // off-centre, the differential's long low-frequency tails are windowed asymmetrically
    // and the measured IGD grows even when the ring is a few hundred samples (a 4 dB bass
    // shelf has a 288-sample ring but 424 µs IGD at the ring-derived delay). The search
    // therefore measures the actual pair's IGD, growing from `ring + max(guard, fade)`
    // until the 0.9 µs stop (10% margin under the 1 µs target) holds or the cap is
    // reached. The cap is n_taps/2: at that
    // point the window is symmetric about the differential, this architecture cannot do
    // better with more delay, and the old fixed value is exactly the cap. The target can
    // remain unmet at the cap (the `dt770_80` CLI case returns 23.4 µs there, inside the
    // 35 µs published threshold). Both channels share the delay and the taper length, so
    // the pair stays sample-aligned.
    let margin = (n_tail / 32).max(64);
    let ring = differential_ring_samples(&diff_db, n_fft);
    let cap = (n_taps / 2).max(1);
    // The leading half-Kaiser fade has the same length as the trailing one,
    // `min(n_tail, delay/4)`, and it must not reach into the differential's pre-ring:
    // the ring occupies `[delay - ring, delay + ring]`, so the fade has to end at or
    // before `delay - ring`. Starting from the guard alone is not enough — for the
    // shipped `dt770_80` CLI case at 8,192 taps the guard is 64 samples but
    // `delay/4` is 280, so the fade reached 216 samples into a 1,058-sample ring and
    // the measured IGD was 722 µs. Grow the start until `delay - ring` covers the
    // fade; the fixed point exists because the right-hand side grows by at most
    // `ring + n_tail` and the cap is `n_taps/2`.
    let mut start = (ring + margin).min(cap).max(1);
    loop {
        let lead = n_tail.min(start / 4);
        let needed = ring.saturating_add(margin.max(lead));
        if needed <= start || start >= cap {
            break;
        }
        start = needed.min(cap);
    }

    let build_ir = |full: &[f64], delay: usize| -> Vec<f64> {
        let mut ir = Vec::with_capacity(n_taps);
        for i in 0..n_taps {
            ir.push(full[(i + n_fft - delay) % n_fft]);
        }
        let edge = n_tail.min(delay / 4);
        if edge > 0 {
            ir[..edge].reverse();
            half_kaiser_tail_apply(&mut ir[..edge], edge, kaiser_beta);
            ir[..edge].reverse();
            half_kaiser_tail_apply(&mut ir, edge, kaiser_beta);
        }
        ir
    };

    let mut delay = start;
    let (ir_l, ir_r) = loop {
        let l = build_ir(&ir_l_full, delay);
        let r = build_ir(&ir_r_full, delay);
        let within_guarantee = matches!(
            crate::stereo::measure_interaural_group_delay(
                &l,
                &r,
                fs,
                crate::stereo::IGD_BAND_LO_HZ,
                crate::stereo::IGD_BAND_HI_HZ,
            ),
            Some(igd) if igd.max_igd_us <= IGD_SEARCH_STOP_US
        );
        if within_guarantee || delay >= cap {
            break (l, r);
        }
        let next = delay + delay / 2;
        delay = (if next <= delay { delay + 1 } else { next }).min(cap);
    };

    let finish = |full: &[f64], ir: Vec<f64>, mag_lin: Vec<f64>, max_boost_db: f64| -> IrResult {
        // The unwindowed floor is the same extraction before the edge fades, so the report
        // keeps its "fade effect" meaning; the windowed floor is measured on the returned IR.
        let mut raw = Vec::with_capacity(n_taps);
        for i in 0..n_taps {
            raw.push(full[(i + n_fft - delay) % n_fft]);
        }
        let unwindowed_floor_dbfs =
            db_floor(&raw[..raw.len().min(128)], 128).max(db_floor(&raw, 128));
        let windowed_floor_dbfs = db_floor(&ir[..ir.len().min(100)], 100).max(db_floor(&ir, 100));
        let energy_in = crate::accum::sum_of_squares(&ir);
        let energy_full = crate::accum::sum_of_squares(full);
        let energy_pct = if energy_full > 0.0 {
            energy_in / energy_full * 100.0
        } else {
            100.0
        };
        IrResult {
            ir,
            mag_lin,
            max_boost_db,
            preamp_db: shared_preamp,
            energy_pct,
            unwindowed_floor_dbfs,
            windowed_floor_dbfs,
        }
    };

    let left = finish(&ir_l_full, ir_l, mag_l, max_l);
    let right = finish(&ir_r_full, ir_r, mag_r, max_r);
    Ok((left, right, delay))
}

/// `20·log10(max|last n taps| + eps)` — the decay at the truncation point. The `eps`
/// is what keeps a perfectly-zero tail at a finite (very negative) number instead of
/// `-inf`, exactly as the Python's `+ 1e-25` / `+ 1e-25` does.
#[must_use]
pub fn db_floor(ir: &[f64], n: usize) -> f64 {
    let k = n.min(ir.len());
    let peak = ir[ir.len() - k..]
        .iter()
        .cloned()
        .fold(0.0f64, |a, v| a.max(v.abs()));
    20.0 * (peak + 1e-25).log10()
}

/// The linear-phase counterpart of a synthesis, for the plot's pre-ringing trace.
///
/// This is the *centred* transform, `fftshift(irfft(mag_lin, n_fft))`, matching
/// `ir_lin_centered` in `hypreq.py`: the energy sits at `n_fft / 2`, so the plot's time
/// axis (which is zero at that index) shows the pre-ringing on the left. Callers must not
/// shift it again.
#[must_use]
pub fn linear_phase_ir_centered(mag_lin: &[f64], n_fft: usize) -> Vec<f64> {
    // NumPy accepts a real array here and reads it as a spectrum whose imaginary
    // part is zero everywhere — a linear phase. Handing `irfft` the same thing is
    // the whole translation; the magnitude itself is untouched.
    let spec: Vec<crate::fft::Complex64> = mag_lin
        .iter()
        .map(|&m| crate::fft::Complex64::new(m, 0.0))
        .collect();
    let t = irfft(&spec, n_fft);
    let half = n_fft / 2;
    let mut shifted = Vec::with_capacity(n_fft);
    shifted.extend_from_slice(&t[half..]);
    shifted.extend_from_slice(&t[..half]);
    shifted
}

/// Raised-cosine blending weight `w(f) ∈ [0, 1]` for the concha notch band `[f_lo, f_hi]`.
/// Transition skirt has width `skirt_oct` octaves (centered on `f_lo` and `f_hi`, with `±skirt_oct/2`).
#[must_use]
pub fn notch_blend_weight(f: f64, f_lo: f64, f_hi: f64, skirt_oct: f64) -> f64 {
    if !f.is_finite() || !f_lo.is_finite() || !f_hi.is_finite() || !skirt_oct.is_finite() {
        return 0.0;
    }
    if f <= 0.0 || f_lo <= 0.0 || f_hi <= f_lo || skirt_oct <= 0.0 {
        return if f >= f_lo && f <= f_hi { 1.0 } else { 0.0 };
    }
    let band_oct = (f_hi / f_lo).log2();
    let effective_skirt = skirt_oct.min(band_oct);
    let half_skirt = effective_skirt * 0.5;
    let lo_start = f_lo * 2.0f64.powf(-half_skirt);
    let lo_end = f_lo * 2.0f64.powf(half_skirt);
    let hi_start = f_hi * 2.0f64.powf(-half_skirt);
    let hi_end = f_hi * 2.0f64.powf(half_skirt);

    let w_lo = if f <= lo_start {
        0.0
    } else if f >= lo_end {
        1.0
    } else {
        let t = (f / lo_start).log2() / effective_skirt;
        0.5 * (1.0 - (std::f64::consts::PI * t).cos())
    };

    let w_hi = if f <= hi_start {
        1.0
    } else if f >= hi_end {
        0.0
    } else {
        let t = (hi_end / f).log2() / effective_skirt;
        0.5 * (1.0 - (std::f64::consts::PI * t).cos())
    };

    w_lo * w_hi
}

/// Apply the concha-notch policy to a control curve.
///
/// Boosts inside the notch band `notch_range_hz` are capped with smooth raised-cosine
/// blending skirts at the band edges to prevent discontinuous resonance cliffs.
/// `Safe` rounds to 0.0001 dB because the `tanh` result is otherwise a different float
/// on every platform, and a control curve that is not reproducible is not auditable.
pub fn apply_notch_mode(
    ctrl_pts: &[(f64, f64)],
    mode: NotchMode,
    safe_cap_db: f64,
    notch_range_hz: Option<(f64, f64)>,
) -> Result<Vec<(f64, f64)>, IrError> {
    if mode == NotchMode::Original || notch_range_hz.is_none() {
        return Ok(ctrl_pts.to_vec());
    }
    if mode == NotchMode::Safe && !(safe_cap_db.is_finite() && safe_cap_db > 0.0) {
        return Err(IrError(format!(
            "safe_cap_db must be positive for notch-mode=safe (got {safe_cap_db})"
        )));
    }
    let (f_lo, f_hi) = notch_range_hz.unwrap();
    let skirt_oct = 0.20;
    let mut out = Vec::with_capacity(ctrl_pts.len());
    for &(f, g) in ctrl_pts {
        let w = notch_blend_weight(f, f_lo, f_hi, skirt_oct);
        if w > 0.0 && g > 0.0 {
            // `Original` returned above, so only `Zero` and `Safe` reach this loop.
            let blended = if mode == NotchMode::Zero {
                (1.0 - w) * g
            } else {
                let capped = safe_cap_db * (g / safe_cap_db).tanh();
                (1.0 - w) * g + w * capped
            };
            out.push((f, round4(blended)));
        } else {
            out.push((f, g));
        }
    }
    Ok(out)
}

/// Write the auditable table: frequency, raw measurement, target, raw error, applied
/// EQ — all sampled at the *control* knots, so the rows are the numbers the filter was
/// actually built from.
///
/// CRLF-terminated and formatted to the same decimal places as the Python's
/// `csv.writer`, so the two files diff empty.
pub fn export_audit_csv(
    model_key: &str,
    raw_pts: &[Point],
    harm_pts: &[(f64, f64)],
    harm_offset: f64,
    ctrl_pts: &[(f64, f64)],
) -> Result<PathBuf, std::io::Error> {
    export_audit_csv_in(
        Path::new(""),
        model_key,
        raw_pts,
        harm_pts,
        harm_offset,
        ctrl_pts,
    )
}

/// [`export_audit_csv`] with the table written inside `dir` instead of the process's
/// working directory. `cargo test` runs tests in parallel in one process, and the working
/// directory is process-global state: a test that changes it can move every other test's
/// relative paths out from under it.
pub fn export_audit_csv_in(
    dir: &Path,
    model_key: &str,
    raw_pts: &[Point],
    harm_pts: &[(f64, f64)],
    harm_offset: f64,
    ctrl_pts: &[(f64, f64)],
) -> Result<PathBuf, std::io::Error> {
    let file_name = format!("{model_key}_audit_data.csv");
    let f_ctrl: Vec<f64> = ctrl_pts.iter().map(|p| p.0).collect();
    let g_ctrl: Vec<f64> = ctrl_pts.iter().map(|p| p.1).collect();

    let f_raw: Vec<f64> = raw_pts.iter().map(|p| p[0]).collect();
    // The ear-mean accessor, not `p.last()`: a two-ear audit table would otherwise be written out
    // as its right channel and the audit would disagree with the filter it claims to describe.
    let g_raw: Vec<f64> = raw_pts
        .iter()
        .map(|p| crate::model::point_gain(p))
        .collect();
    let raw_at_ctrl = crate::pchip::pchip_log_interp(&f_raw, &g_raw, &f_ctrl);

    let f_h: Vec<f64> = harm_pts.iter().map(|p| p.0).collect();
    let g_h: Vec<f64> = harm_pts.iter().map(|p| p.1 + harm_offset).collect();
    let harm_at_ctrl = crate::pchip::pchip_log_interp(&f_h, &g_h, &f_ctrl);

    let mut s = String::from("frequency_hz,raw_dBr,target_dBr,raw_error_dB,applied_eq_dB\r\n");
    for (((freq, r_val), h_val), eq_val) in f_ctrl
        .iter()
        .zip(&raw_at_ctrl)
        .zip(&harm_at_ctrl)
        .zip(&g_ctrl)
    {
        s.push_str(&format!(
            "{:.1},{:.2},{:.2},{:.2},{:.2}\r\n",
            freq,
            r_val,
            h_val,
            h_val - r_val,
            eq_val
        ));
    }
    let path = dir.join(file_name);
    std::fs::write(&path, s)?;
    Ok(path)
}

/// `max(65536, 1 << (taps*4 - 1).bit_length())` — the offline/mpv synthesis FFT size.
#[must_use]
pub fn mpv_n_fft(taps: usize) -> usize {
    // `taps * 4 - 1` is computed on a usize, so a tap count of 0 used to wrap to
    // usize::MAX; the reference's `1 << (taps * 4 - 1).bit_length()` has no such problem
    // and lands on the 65536 floor. Saturating gets the same answer without the panic.
    65536usize.max(fft::shl_bit_length(
        taps.saturating_mul(4).saturating_sub(1),
    ))
}

/// Scale-clamped Gaussian apodizer `(f_start_hz, width_hz)` for sample rate `fs`.
///
/// Roll-off is `w(f) = 2^(-0.5 * x^2)` where `x = (f - f_start) / width` (approx.
/// `-3.0103 * x^2` dB, i.e. `-3.0103` dB at `x = 1`). The 24 kHz Nyquist floor keeps
/// 44.1 kHz runs from moving `f_start` down to 18.559 kHz, which would attenuate audible
/// 19–20.2 kHz treble by up to 3.521 dB. At 48 kHz and above the original arithmetic is
/// preserved verbatim so shipped 48 kHz IRs remain bit-identical.
#[must_use]
pub fn gauss_apodize_params(fs: u32) -> (f64, f64) {
    let f_nyq = f64::from(fs) / 2.0;
    if f_nyq >= 24_000.0 {
        let f_start = f_nyq * (20_200.0 / 24_000.0);
        (f_start, (f_nyq - f_start) / (3_800.0 / 1_650.0))
    } else {
        (20_200.0, 1_650.0)
    }
}

/// Knot gain at `notch_ref_hz` — the number the concha callout prints. A knot at
/// exactly that frequency wins over the interpolant, matching the Python.
#[must_use]
pub fn notch_db_at(ctrl_pts: &[(f64, f64)], notch_ref_hz: Option<f64>) -> f64 {
    let Some(ref_hz) = notch_ref_hz else {
        return 0.0;
    };
    if let Some((_, g)) = ctrl_pts.iter().find(|(f, _)| *f == ref_hz) {
        return *g;
    }
    let f: Vec<f64> = ctrl_pts.iter().map(|p| p.0).collect();
    let g: Vec<f64> = ctrl_pts.iter().map(|p| p.1).collect();
    crate::pchip::pchip_eval1(&f, &g, ref_hz)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat() -> Vec<(f64, f64)> {
        vec![
            (20.0, 0.0),
            (100.0, 0.0),
            (1000.0, 0.0),
            (10000.0, 0.0),
            (20000.0, 0.0),
        ]
    }

    #[test]
    fn a_flat_curve_is_an_impulse() {
        // 0 dB everywhere, -1.5 dB headroom ⇒ the filter is 10^(-1.5/20) at sample 0
        // and nothing anywhere else: minimum-phase of a constant is a scaled delta.
        let r = synthesize_minimum_phase_ir(&flat(), 48000, 4096, 1024, 128, -1.5, false, 18.0)
            .unwrap();
        // Reference values from the NumPy implementation on the same inputs:
        // ir[0] = 0.8413951416451951, every other tap exactly 0.0, and the whole
        // ||h||_1 sits at the headroom (-1.5 dB) because a flat curve is a gain.
        let expect = 0.841_395_141_645_195_1f64;
        assert_eq!(r.ir[0], expect);
        let tail: f64 = r.ir[1..]
            .iter()
            .cloned()
            .fold(0.0f64, |a, v| a.max(v.abs()));
        assert_eq!(tail, 0.0, "off-peak energy {tail}");
        assert_eq!(r.max_boost_db, 0.0);
        assert_eq!(r.preamp_db, -1.5);
        assert_eq!(r.energy_pct, 100.0);
        // A tail of exact zeros floors at 20·log10(1e-25) = -500 dBFS, not -inf.
        assert_eq!(r.unwindowed_floor_dbfs, -500.0);
        assert_eq!(r.windowed_floor_dbfs, -500.0);
        assert!(
            (l1_gain_db(&r.ir) + 1.5).abs() < 1e-12,
            "L1 {}",
            l1_gain_db(&r.ir)
        );
    }

    #[test]
    fn impulse_peak_is_at_sample_zero_with_no_pre_ringing() {
        let mut c = flat();
        for (_, g) in c.iter_mut() {
            *g = 0.0;
        }
        c[2].1 = 6.0; // a broad 1 kHz shelf
        let r = synthesize_minimum_phase_ir(&c, 48000, 8192, 2048, 256, -1.5, false, 18.0).unwrap();
        let peak =
            r.ir.iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
        assert!(peak.0 <= 1, "peak landed at {}", peak.0);
        let pre: f64 = r.ir[2..]
            .iter()
            .cloned()
            .fold(0.0f64, |a, v| a.max(v.abs()));
        assert!(pre < r.ir[0].abs(), "nothing before the peak may rival it");
    }

    #[test]
    fn preamp_normalises_the_largest_boost_to_headroom() {
        let mut c = flat();
        c[1].1 = 4.25;
        c[3].1 = -7.5;
        let r = synthesize_minimum_phase_ir(&c, 48000, 4096, 512, 64, -1.5, false, 18.0).unwrap();
        // The curve's peak is not the knot's 4.25 dB: `max_boost_db` is the maximum
        // of the PCHIP curve sampled on the rfft grid, whose spacing here is
        // 48000/4096 = 11.72 Hz, so the grid straddles the 100 Hz knot and lands a
        // hair under it. Reference: 4.246121547481881.
        assert_eq!(r.max_boost_db, 4.246_121_547_481_881);
        // The invariant is what the preamp is for: peak gain + preamp == headroom.
        assert_eq!(r.preamp_db, -1.5 - r.max_boost_db);
        // And ||h||_1 is *not* bounded by the headroom — a minimum-phase filter with
        // a boost rings up in the time domain. Reference (Fritsch-Carlson PCHIP): +1.5099703362312815 dB.
        assert!(
            (l1_gain_db(&r.ir) - 1.509_970_336_231_281_5).abs() < 1e-9,
            "L1 {}",
            l1_gain_db(&r.ir)
        );
    }

    #[test]
    fn tail_fade_lowers_the_windowed_floor() {
        let mut c = flat();
        c[2].1 = -6.0;
        let faded =
            synthesize_minimum_phase_ir(&c, 48000, 4096, 1024, 256, -1.5, false, 18.0).unwrap();
        let raw = synthesize_minimum_phase_ir(&c, 48000, 4096, 1024, 0, -1.5, false, 18.0).unwrap();
        // Both report the same unwindowed floor; only the faded one gets a deeper
        // measured floor, which is the fade's entire job.
        assert!(
            (faded.unwindowed_floor_dbfs - raw.unwindowed_floor_dbfs).abs() < 1e-9,
            "the reported unwindowed floor is a property of the truncation"
        );
        assert!(
            faded.windowed_floor_dbfs < raw.windowed_floor_dbfs - 1.0,
            "{} vs {}",
            faded.windowed_floor_dbfs,
            raw.windowed_floor_dbfs
        );
    }

    #[test]
    fn stereo_synthesis_preserves_interaural_level_difference() {
        let l_curve = vec![(20.0, 1.0), (1000.0, 1.0), (20000.0, 1.0)];
        let r_curve = vec![(20.0, -1.0), (1000.0, -1.0), (20000.0, -1.0)];
        let (l, r) = synthesize_stereo_minimum_phase_ir(
            &l_curve, &r_curve, 48000, 4096, 512, 0, -1.5, false, 18.0,
        )
        .unwrap();
        assert_eq!(
            l.preamp_db, r.preamp_db,
            "preamp must be identical on both channels"
        );
        assert!((l.preamp_db - -2.5).abs() < 1e-9);
        let peak_l = l.ir.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        let peak_r = r.ir.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
        let diff_db = 20.0 * (peak_l / peak_r).log10();
        assert!(
            (diff_db - 2.0).abs() < 0.05,
            "expected 2.0 dB L/R difference, got {diff_db:.3} dB"
        );
    }

    #[test]
    fn gauss_apodizer_pulls_only_above_20200_hz() {
        let c = flat();
        let no = synthesize_minimum_phase_ir(&c, 48000, 4096, 512, 0, 0.0, false, 18.0).unwrap();
        let yes = synthesize_minimum_phase_ir(&c, 48000, 4096, 512, 0, 0.0, true, 18.0).unwrap();
        let freqs = rfftfreq(4096, 48000.0);
        let below = freqs.iter().position(|&f| f > 20200.0).unwrap();
        for (i, (&a, &b)) in no.mag_lin[1..below]
            .iter()
            .zip(&yes.mag_lin[1..below])
            .enumerate()
        {
            assert!((a - b).abs() < 1e-15, "bin {} changed", freqs[i + 1]);
        }
        assert!(
            yes.mag_lin[yes.mag_lin.len() - 1] < no.mag_lin[no.mag_lin.len() - 1],
            "Nyquist must come down"
        );
    }

    #[test]
    fn gauss_apodizer_keeps_44_1khz_audible_band_flat() {
        let c = flat();
        let no = synthesize_minimum_phase_ir(&c, 44100, 4096, 512, 0, 0.0, false, 18.0).unwrap();
        let yes = synthesize_minimum_phase_ir(&c, 44100, 4096, 512, 0, 0.0, true, 18.0).unwrap();
        let freqs = rfftfreq(4096, 44100.0);
        let below = freqs.iter().position(|&f| f > 20_200.0).unwrap();
        for (i, (&a, &b)) in no.mag_lin[1..below]
            .iter()
            .zip(&yes.mag_lin[1..below])
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1e-15,
                "44.1 kHz bin {} Hz changed by the apodizer",
                freqs[i + 1]
            );
        }
        assert!(
            yes.mag_lin[yes.mag_lin.len() - 1] < no.mag_lin[no.mag_lin.len() - 1],
            "the remaining ultrasonic band to Nyquist must still come down"
        );
    }

    #[test]
    fn gauss_apodizer_keeps_48khz_bit_identical_to_the_shipped_assets() {
        let c = flat();
        let no = synthesize_minimum_phase_ir(&c, 48000, 4096, 512, 0, 0.0, false, 18.0).unwrap();
        let yes = synthesize_minimum_phase_ir(&c, 48000, 4096, 512, 0, 0.0, true, 18.0).unwrap();
        let freqs = rfftfreq(4096, 48000.0);
        // The pre-clamp formula, retained verbatim for rates at or above 48 kHz.
        let f_nyq = 24000.0;
        let old_start = f_nyq * (20_200.0 / 24_000.0);
        let old_width = (f_nyq - old_start) / (3_800.0 / 1_650.0);
        for (i, &f) in freqs.iter().enumerate() {
            let x = (f - old_start) / old_width;
            let apod_db = if f > old_start { -3.0103 * x * x } else { 0.0 };
            let want = no.mag_lin[i] * 10f64.powf(apod_db / 20.0);
            assert_eq!(
                yes.mag_lin[i], want,
                "48 kHz bin {f} Hz: the scale clamp must not perturb shipped 48 kHz IRs"
            );
        }
    }

    #[test]
    fn gauss_apodize_params_clamps_below_48khz_and_scales_above() {
        let (s44, w44) = gauss_apodize_params(44_100);
        assert_eq!(s44, 20_200.0);
        assert_eq!(w44, 1_650.0);

        let (s48, w48) = gauss_apodize_params(48_000);
        assert!((s48 - 20_200.0).abs() < 1e-12);
        assert!((w48 - 1_650.0).abs() < 1e-12);

        let (s96, w96) = gauss_apodize_params(96_000);
        assert!((s96 - 40_400.0).abs() < 1e-12);
        assert!((w96 - 3_300.0).abs() < 1e-12);
    }

    #[test]
    fn notch_blend_weight_reaches_full_weight_on_narrow_bands_and_guards_non_finite() {
        // Guard against non-finite values leaking NaN
        assert_eq!(notch_blend_weight(f64::NAN, 3000.0, 5000.0, 0.20), 0.0);
        assert_eq!(notch_blend_weight(4000.0, f64::NAN, 5000.0, 0.20), 0.0);
        assert_eq!(notch_blend_weight(4000.0, 3000.0, f64::NAN, 0.20), 0.0);
        assert_eq!(notch_blend_weight(4000.0, 3000.0, 5000.0, f64::NAN), 0.0);

        // Narrow band [3900, 4100] (0.072 octaves < 0.20 octaves) must reach full w = 1.0 at geometric center
        let f_center = (3900.0 * 4100.0_f64).sqrt();
        let w = notch_blend_weight(f_center, 3900.0, 4100.0, 0.20);
        assert!(
            (w - 1.0).abs() < 1e-12,
            "narrow band peak weight must be 1.0, got {w}"
        );

        // Outside band must taper to 0.0
        assert_eq!(notch_blend_weight(3500.0, 3900.0, 4100.0, 0.20), 0.0);
        assert_eq!(notch_blend_weight(4500.0, 3900.0, 4100.0, 0.20), 0.0);
    }

    /// The inaudible-band taper forces the DC correction to 0 dB regardless of what the
    /// curve's lowest knot says. Knot order must still not matter, because the PCHIP query
    /// at 0 Hz is clamped to the lowest sorted knot either way and the taper multiplies it
    /// by exactly zero.
    #[test]
    fn dc_bin_is_the_tapered_zero_correction_for_sorted_and_unsorted_knots() {
        let descending = vec![(20000.0, 10.0), (1000.0, 5.0), (20.0, -3.0)];
        let ascending = vec![(20.0, -3.0), (1000.0, 5.0), (20000.0, 10.0)];
        let res_desc =
            synthesize_minimum_phase_ir(&descending, 48000, 4096, 512, 0, 0.0, false, 18.0)
                .unwrap();
        let res_asc =
            synthesize_minimum_phase_ir(&ascending, 48000, 4096, 512, 0, 0.0, false, 18.0).unwrap();
        assert!(
            (res_desc.mag_lin[0] - res_asc.mag_lin[0]).abs() < 1e-12,
            "DC bin must match between sorted and unsorted knots: desc={}, asc={}",
            res_desc.mag_lin[0],
            res_asc.mag_lin[0]
        );
        for (label, res) in [("desc", &res_desc), ("asc", &res_asc)] {
            let no_correction = 10f64.powf(res.preamp_db / 20.0);
            assert!(
                (res.mag_lin[0] - no_correction).abs() < 1e-15,
                "{label}: DC must carry no correction, mag={} expected={no_correction}",
                res.mag_lin[0]
            );
        }
    }

    /// A +6 dB demand at 20 Hz must be gone at 10 Hz and untouched at 20 Hz: the taper is
    /// 0 dB at ≤10 Hz, a raised cosine to full at ≥20 Hz. Compare the realised curve with
    /// the preamp taken back out, so the assertion is about correction, not level.
    #[test]
    fn the_inaudible_band_taper_removes_the_sub_20hz_correction() {
        let ctrl = [(20.0, 6.0), (1000.0, 0.0), (20000.0, 0.0)];
        // 48 kHz FFT over 48,000 samples gives exactly 1 Hz bins, so 10 Hz and 20 Hz are
        // real bins rather than a straddled approximation.
        let r = synthesize_minimum_phase_ir(&ctrl, 48000, 48000, 8192, 0, 0.0, false, 18.0)
            .expect("synthesis");
        let shape_db = |hz: usize| 20.0 * r.mag_lin[hz].log10() - r.preamp_db;
        assert!(
            shape_db(10).abs() < 1e-9,
            "10 Hz must be tapered to 0 dB, got {:+.6} dB",
            shape_db(10)
        );
        assert!(
            (shape_db(20) - 6.0).abs() < 1e-9,
            "20 Hz must carry the full +6 dB, got {:+.6} dB",
            shape_db(20)
        );
        // Halfway through the raised-cosine ramp the correction is exactly half.
        assert!(
            (shape_db(15) - 3.0).abs() < 0.01,
            "15 Hz must be the half-weight point, got {:+.6} dB",
            shape_db(15)
        );
        // Above the ramp the control curve is applied unchanged.
        assert!(
            shape_db(1000).abs() < 1e-9,
            "1 kHz must be untouched, got {:+.6} dB",
            shape_db(1000)
        );
    }

    #[test]
    fn notch_modes_only_touch_the_window_and_the_positive_knots() {
        let c = vec![
            (1000.0, 3.0),
            (3000.0, 4.0),
            (3703.0, 8.0),
            (4300.0, 2.0),
            (4400.0, -5.0),
            (5000.0, 6.0),
        ];
        let range = Some((2800.0, 4400.0));
        let orig = apply_notch_mode(&c, NotchMode::Original, 1.5, range).unwrap();
        assert_eq!(orig, c, "original is a pass-through");
        let safe = apply_notch_mode(&c, NotchMode::Safe, 1.5, range).unwrap();
        assert_eq!(safe[0], (1000.0, 3.0), "below the range");
        assert_eq!(safe[5], (5000.0, 6.0), "above the range");
        assert_eq!(safe[4], (4400.0, -5.0), "a negative knot inside the range");
        // Reference (NumPy `round(1.5*tanh(g/1.5), 4)`): g=8 → 1.4999, g=4 → 1.4856,
        // g=2 → 1.3051. The 4-decimal grid is what makes the curve reproducible, so
        // the assert is exact, and the saturating shape is checked by the ordering.
        assert_eq!(safe[2].1, 1.499_9, "g=8 capped in core band");
        assert_eq!(safe[1].1, 1.485_6, "g=4 capped in core band");
        assert_eq!(safe[3].1, 1.479_6, "g=2 smoothly blended on skirt");
        assert!(
            safe[1].1 > 1.48 && safe[3].1 < 2.0,
            "the cap is monotonic in the requested boost: {:?} {:?}",
            safe[1].1,
            safe[3].1
        );
        let zero = apply_notch_mode(&c, NotchMode::Zero, 1.5, range).unwrap();
        assert!(zero[1].1 <= 0.001);
        assert_eq!(zero[2], (3703.0, 0.0));
        let none_range = apply_notch_mode(&c, NotchMode::Safe, 1.5, None).unwrap();
        assert_eq!(
            none_range, c,
            "a model with no notch range is never touched"
        );
    }

    #[test]
    fn notch_blend_weight_is_smooth_and_avoids_discontinuities() {
        let f_lo = 4300.0;
        let f_hi = 6300.0;
        let skirt = 0.20;
        // Outside the skirts
        assert_eq!(notch_blend_weight(3500.0, f_lo, f_hi, skirt), 0.0);
        assert_eq!(notch_blend_weight(7500.0, f_lo, f_hi, skirt), 0.0);
        // Core band
        assert_eq!(notch_blend_weight(5000.0, f_lo, f_hi, skirt), 1.0);
        assert_eq!(notch_blend_weight(5365.9, f_lo, f_hi, skirt), 1.0);
        // Center of edges has weight exactly 0.5
        let w_lo = notch_blend_weight(f_lo, f_lo, f_hi, skirt);
        let w_hi = notch_blend_weight(f_hi, f_lo, f_hi, skirt);
        assert!((w_lo - 0.5).abs() < 1e-6);
        assert!((w_hi - 0.5).abs() < 1e-6);
        // Monotonic ramp in lower skirt
        let w1 = notch_blend_weight(4100.0, f_lo, f_hi, skirt);
        let w2 = notch_blend_weight(4200.0, f_lo, f_hi, skirt);
        assert!(w1 < w2 && w2 < w_lo);

        // Narrow band test (5000 to 5200 Hz, span < skirt_oct): continuous, bounded, no cliff
        let mut prev = notch_blend_weight(4500.0, 5000.0, 5200.0, skirt);
        for f in (4501..6000).step_by(2) {
            let w = notch_blend_weight(f as f64, 5000.0, 5200.0, skirt);
            assert!(
                (w - prev).abs() < 0.02,
                "narrow band discontinuity at {f} Hz: prev={prev}, curr={w}"
            );
            assert!((0.0..=1.0).contains(&w));
            prev = w;
        }
    }

    /// A ceiling that is not a positive finite number is not a ceiling. The guard read
    /// `safe_cap_db <= 0.0`, which NaN fails outright, and `+inf * tanh(g / +inf)` is `inf * 0` —
    /// so both non-finite caps passed the guard and painted NaN over every knot in the notch band,
    /// which the filter then carried into its coefficients.
    #[test]
    fn a_non_finite_safe_ceiling_is_refused_rather_than_spreading_nan() {
        let c = [(3703.0, 8.0), (4000.0, 2.0)];
        let range = Some((2800.0, 4400.0));
        for cap in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.5] {
            let e = apply_notch_mode(&c, NotchMode::Safe, cap, range)
                .err()
                .unwrap_or_else(|| panic!("a ceiling of {cap} was accepted"));
            assert!(
                e.to_string().contains("safe_cap_db"),
                "the refusal did not name the field: {e}"
            );
        }
        // When mode is Safe and a range is set, safe_cap_db must be validated before the loop
        // even if knots inside the band have non-positive gain or sit outside the range:
        let non_positive_knots = [(3703.0, -2.0), (4000.0, 0.0)];
        assert!(apply_notch_mode(&non_positive_knots, NotchMode::Safe, -5.0, range).is_err());
        assert!(apply_notch_mode(&non_positive_knots, NotchMode::Safe, f64::NAN, range).is_err());
        let outside = [(1000.0, 8.0)];
        assert!(apply_notch_mode(&outside, NotchMode::Safe, f64::NAN, range).is_err());
        assert_eq!(
            apply_notch_mode(&c, NotchMode::Original, f64::NAN, range).unwrap(),
            c,
            "original mode never consults the ceiling"
        );
        assert_eq!(
            apply_notch_mode(&c, NotchMode::Safe, f64::NAN, None).unwrap(),
            c,
            "no notch range never consults the ceiling"
        );
    }

    #[test]
    fn notch_mode_round_trips_names() {
        for name in NotchMode::CHOICES {
            let m = NotchMode::parse(name).expect("a choice names a mode");
            assert_eq!(m.as_str(), name);
            assert_eq!(m.to_string(), name);
        }
        assert!(
            NotchMode::parse("  safe ").is_some(),
            "surrounding space is trimmed"
        );
        assert!(
            NotchMode::parse("SAFE").is_some(),
            "case is folded for library callers; the CLI validates exactly"
        );
        assert!(NotchMode::parse("aggressive").is_none());
    }

    /// `--notch-mode` trusts `CHOICES` to be the whole vocabulary: the argument phase rejects
    /// anything outside it, and the mode is then read with an infallible fallback instead of a
    /// second error message. That is only honest if the list and the variants cover each other, so
    /// it is checked rather than asserted in a comment.
    #[test]
    fn the_choice_list_and_the_variants_cover_each_other() {
        let parsed: Vec<NotchMode> = NotchMode::CHOICES
            .iter()
            .map(|c| NotchMode::parse(c).unwrap_or_else(|| panic!("'{c}' names nothing")))
            .collect();
        let all = [NotchMode::Safe, NotchMode::Original, NotchMode::Zero];
        assert_eq!(parsed.len(), all.len());
        for m in all {
            assert!(
                parsed.contains(&m),
                "{} is not reachable from CHOICES {:?}",
                m.as_str(),
                NotchMode::CHOICES
            );
        }
        // And nothing in the list folds onto another entry, or two names would mean one mode.
        let names: Vec<&str> = parsed.iter().map(|m| m.as_str()).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "two choices name one mode");
    }

    #[test]
    fn notch_db_lookup_prefers_an_exact_knot() {
        let c = vec![(3700.0, 1.0), (3703.0, 2.5), (3800.0, 0.0)];
        assert_eq!(notch_db_at(&c, Some(3703.0)), 2.5);
        assert_eq!(notch_db_at(&c, None), 0.0);
        let interp = notch_db_at(&c, Some(3751.5));
        assert!(interp > 1.0 && interp < 2.5, "{interp}");
    }

    #[test]
    fn mpv_fft_size_matches_the_python_expression() {
        // Reference: max(65536, 1 << (taps*4 - 1).bit_length()) → 65536 taps need
        // 262144, 16384 taps land exactly on the 65536 floor.
        assert_eq!(mpv_n_fft(65536), 262144);
        assert_eq!(mpv_n_fft(16384), 65536);
        assert_eq!(
            mpv_n_fft(256),
            65536,
            "the 65536 floor dominates for small taps"
        );
        // Zero taps is not an error here: `(0*4 - 1)` underflows to a huge width in the
        // reference's own arithmetic, so the floor is the answer. Pinned because the
        // snippet is printed even for a bypass run whose filter is trivially short.
        assert_eq!(mpv_n_fft(0), 65536, "zero taps lands on the floor");
        assert!(
            mpv_n_fft(usize::MAX) >= 65536,
            "an absurd tap count saturates instead of wrapping"
        );
    }

    #[test]
    fn rejects_degenerate_curves_and_sizes() {
        assert!(synthesize_minimum_phase_ir(
            &[(1000.0, 0.0)],
            48000,
            4096,
            512,
            0,
            -1.5,
            false,
            18.0
        )
        .is_err());
        assert!(
            synthesize_minimum_phase_ir(&flat(), 48000, 4095, 512, 0, -1.5, false, 18.0).is_err()
        );
        assert!(
            synthesize_minimum_phase_ir(&flat(), 48000, 4096, 5000, 0, -1.5, false, 18.0).is_err()
        );
    }

    /// A raw curve can carry the two ears as `[freq, left, right]`. This table is what a reviewer
    /// diffs the shipped filter against, so a row scored by its last column prints one ear under a
    /// heading the rest of the report computes as the ear mean.
    #[test]
    fn the_audit_table_scores_a_two_ear_raw_curve_by_its_ear_mean() {
        let dir = std::env::temp_dir().join(format!("hypreq_audit_ears_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let raw = vec![
            Point::from(vec![20.0, -6.0, -2.0]),
            Point::from(vec![1000.0, 1.0, 3.0]),
        ];
        let target = vec![(20.0, 0.0), (1000.0, 0.0)];
        let ctrl = vec![(20.0, 0.0), (1000.0, 0.0)];
        let p = export_audit_csv_in(&dir, "earmodel", &raw, &target, 0.0, &ctrl).unwrap();
        let text = std::fs::read_to_string(&p).unwrap();
        let raw_dbr = |line: &str| {
            line.split(',')
                .nth(1)
                .unwrap_or_else(|| panic!("no raw column in {line:?}"))
                .trim()
                .parse::<f64>()
                .unwrap_or_else(|e| panic!("raw column is not a number in {line:?}: {e}"))
        };
        let rows: Vec<&str> = text
            .lines()
            .skip(1)
            .filter(|l| !l.trim().is_empty())
            .collect();
        assert_eq!(rows.len(), 2, "{text}");
        assert_eq!(
            raw_dbr(rows[0]),
            -4.0,
            "the 20 Hz row must be the ear mean, not the right ear"
        );
        assert_eq!(
            raw_dbr(rows[1]),
            2.0,
            "the 1 kHz row must be the ear mean, not the right ear"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn audit_csv_is_crlf_and_fixed_width() {
        let dir = std::env::temp_dir().join(format!("hypreq_audit_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let raw = vec![
            Point::from(vec![20.0, -1.26]),
            Point::from(vec![1000.0, 0.0]),
        ];
        let target = vec![(20.0, 1.41), (1000.0, 0.0)];
        let ctrl = vec![(20.0, 0.12), (1000.0, -0.34)];
        // Written by path, never by moving the process's working directory: that is
        // process-global state and `cargo test` runs this test beside every other one.
        let p = export_audit_csv_in(&dir, "unitmodel", &raw, &target, 0.0, &ctrl).unwrap();
        let text = std::fs::read_to_string(&p).unwrap();
        assert!(text.starts_with("frequency_hz,raw_dBr,target_dBr,raw_error_dB,applied_eq_dB\r\n"));
        assert!(text.ends_with("\r\n"));
        let row1 = text.lines().nth(1).unwrap();
        assert!(row1.starts_with("20.0,"), "{row1}");
        assert_eq!(row1.split(',').count(), 5);
        assert_eq!(p.file_name().unwrap(), "unitmodel_audit_data.csv");
        assert_eq!(
            p.parent().unwrap(),
            dir,
            "the table lands where it was asked to"
        );
        // The relative-path form still writes beside the caller, which is what the command
        // line relies on to keep filenames next to the convolvers.
        let rel = export_audit_csv("unitmodel_rel", &raw, &target, 0.0, &ctrl).unwrap();
        assert_eq!(rel, PathBuf::from("unitmodel_rel_audit_data.csv"));
        std::fs::remove_file(&rel).ok();
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod linear_probe_tests {
    use super::*;

    #[test]
    fn linear_phase_ir_is_centred() {
        // A flat magnitude with zero phase is the identity filter: `irfft` puts a single
        // sample at index 0, and the centring moves it to `n_fft / 2`. Off by one shift in
        // either direction and this lands at 0 or at the far end instead.
        let n = 4096usize;
        let ir = linear_phase_ir_centered(&vec![1.0; n / 2 + 1], n);
        let peak = ir.iter().enumerate().fold((0usize, 0.0f64), |a, (i, &v)| {
            if v.abs() > a.1 {
                (i, v.abs())
            } else {
                a
            }
        });
        assert_eq!(peak.0, n / 2, "energy must sit at the centre sample");
        assert!((peak.1 - 1.0).abs() < 1e-9, "peak magnitude {}", peak.1);
        assert!(ir[..n / 2 - 1].iter().all(|&v| v.abs() < 1e-9));
        assert!(ir[n / 2 + 1..].iter().all(|&v| v.abs() < 1e-9));
    }

    #[test]
    fn a_zero_tap_count_and_a_zero_rate_are_answered_not_wrapped() {
        // `taps * 4 - 1` on a usize wraps to usize::MAX at taps = 0, which then asks
        // shl_bit_length for a shift nobody can serve. The reference's formula has no such
        // trouble and floors at 65536.
        assert_eq!(mpv_n_fft(0), 65_536);
        assert_eq!(mpv_n_fft(1), 65_536);
        assert_eq!(mpv_n_fft(2), 65_536);
        assert_eq!(mpv_n_fft(16_384), 65_536);
        assert_eq!(mpv_n_fft(65_536), 262_144);

        // A zero sample rate is the one rate error the reference names, and it names it
        // the same way here.
        let e = synthesize_minimum_phase_ir(
            &[(20.0, 0.0), (1000.0, 0.0)],
            0,
            65_536,
            1024,
            128,
            -1.5,
            false,
            18.0,
        )
        .unwrap_err()
        .to_string();
        assert_eq!(e, "sample rate must be positive (got 0)");
    }

    #[test]
    fn phase_matched_stereo_eliminates_dichotic_igd_while_preserving_lr_magnitudes() {
        // Asymmetric bass shelf (L = +4 dB below 150 Hz, R = 0 dB): independent minimum-phase
        // L/R filters induce > 35 µs of interaural group delay; phase-matched split must keep
        // IGD near 0 µs while matching both L and R target magnitudes.
        let left_ctrl = [
            (20.0, 4.0),
            (60.0, 4.0),
            (120.0, 2.0),
            (250.0, 0.0),
            (1000.0, 0.0),
            (20000.0, 0.0),
        ];
        let right_ctrl = [
            (20.0, 0.0),
            (60.0, 0.0),
            (120.0, 0.0),
            (250.0, 0.0),
            (1000.0, 0.0),
            (20000.0, 0.0),
        ];
        let (ind_l, ind_r) = synthesize_stereo_minimum_phase_ir(
            &left_ctrl,
            &right_ctrl,
            48000,
            32768,
            16384,
            4096,
            -1.5,
            false,
            16.0,
        )
        .expect("independent stereo");
        let igd_ind = crate::stereo::measure_interaural_group_delay(
            &ind_l.ir,
            &ind_r.ir,
            48000,
            crate::stereo::IGD_BAND_LO_HZ,
            crate::stereo::IGD_BAND_HI_HZ,
        )
        .expect("ind igd");
        assert!(
            igd_ind.exceeds_threshold,
            "Sabotage check: 4 dB bass mismatch should exceed 35 µs on independent min-phase split (got {:.1} µs)",
            igd_ind.max_igd_us
        );

        let (pm_l, pm_r, delay) = synthesize_stereo_phase_matched_ir(
            &left_ctrl,
            &right_ctrl,
            48000,
            32768,
            16384,
            4096,
            -1.5,
            false,
            16.0,
        )
        .expect("phase-matched stereo");
        // This is the worst case: a 4 dB bass shelf is exactly the differential whose
        // off-centre windowing climbs to the n_taps/2 cap (the near-identical case stops
        // far below it; see `phase_matched_delay_tracks_...`). The old fixed choice was
        // also 8192, so this pair is unchanged - the derived delay wins where the ears
        // are close, which is the common case.
        assert!(
            delay <= 16384 / 2,
            "delay {delay} must not exceed the symmetric-window cap"
        );
        let igd_pm = crate::stereo::measure_interaural_group_delay(
            &pm_l.ir,
            &pm_r.ir,
            48000,
            crate::stereo::IGD_BAND_LO_HZ,
            crate::stereo::IGD_BAND_HI_HZ,
        )
        .expect("pm igd");
        assert!(
            igd_pm.max_igd_us < 1.0 && !igd_pm.exceeds_threshold,
            "phase-matched stereo should have < 1 µs IGD (got {:.4} µs)",
            igd_pm.max_igd_us
        );

        // Verify both L and R realized magnitudes still track their distinct target curves.
        let n = 32768;
        let hl = crate::fft::rfft(&pm_l.ir, n);
        let hr = crate::fft::rfft(&pm_r.ir, n);
        let freqs = rfftfreq(n, 48000.0);
        let mut max_err_l = 0.0_f64;
        let mut max_err_r = 0.0_f64;
        for (k, &f) in freqs.iter().enumerate() {
            if (20.0..=20000.0).contains(&f) {
                let err_l = (20.0 * (hl[k].norm() / pm_l.mag_lin[k]).log10()).abs();
                let err_r = (20.0 * (hr[k].norm() / pm_r.mag_lin[k]).log10()).abs();
                max_err_l = max_err_l.max(err_l);
                max_err_r = max_err_r.max(err_r);
            }
        }
        assert!(max_err_l < 0.02, "left magnitude error {max_err_l:.4} dB");
        assert!(max_err_r < 0.02, "right magnitude error {max_err_r:.4} dB");
    }

    #[test]
    fn phase_matched_stereo_with_identical_ears_produces_identical_irs_and_zero_igd() {
        let ctrl = [
            (20.0, 3.0),
            (100.0, 1.5),
            (1000.0, 0.0),
            (6000.0, -2.5),
            (20000.0, 0.0),
        ];
        let (pm_l, pm_r, delay) = synthesize_stereo_phase_matched_ir(
            &ctrl, &ctrl, 48000, 16384, 8192, 2048, -1.5, false, 16.0,
        )
        .expect("identical phase-matched");
        // No differential to ring, so the delay is only the guard: 64 samples here.
        // The old fixed choice was exactly 4096 (half the taps).
        assert!(
            delay <= 8192 / 32,
            "identical ears need only the guard, got delay {delay}"
        );
        let max_diff = pm_l
            .ir
            .iter()
            .zip(&pm_r.ir)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-15,
            "identical ears differed by {max_diff:.2e}"
        );
        let igd = crate::stereo::measure_interaural_group_delay(
            &pm_l.ir,
            &pm_r.ir,
            48000,
            crate::stereo::IGD_BAND_LO_HZ,
            crate::stereo::IGD_BAND_HI_HZ,
        )
        .expect("igd");
        assert!(igd.max_igd_us < 1e-6);
    }

    /// The delay must follow what the differential actually does. A fraction of a
    /// decibel of L/R mismatch is a short ring and stops far inside the filter; a 4 dB
    /// bass shelf is the hard case and, at this geometry, walks all the way to the
    /// symmetric-window cap (`n_taps/2`, where the old fixed choice sat) because nothing
    /// shorter measured below the 1 µs target. The pair must also remain sample-aligned
    /// and finite at both edges.
    #[test]
    fn phase_matched_delay_tracks_the_differential_ring_not_half_the_taps() {
        // Pair 1: the ears differ by only 0.5 dB below 100 Hz.
        let near_l = [(20.0, 0.5), (100.0, 0.5), (1000.0, 0.0), (20000.0, 0.0)];
        let near_r = [(20.0, 0.0), (100.0, 0.0), (1000.0, 0.0), (20000.0, 0.0)];
        // Pair 2: a 4 dB bass shelf, the case the phase-matched mode exists for.
        let shelf_l = [
            (20.0, 4.0),
            (60.0, 4.0),
            (120.0, 2.0),
            (250.0, 0.0),
            (1000.0, 0.0),
            (20000.0, 0.0),
        ];
        let shelf_r = [
            (20.0, 0.0),
            (60.0, 0.0),
            (120.0, 0.0),
            (250.0, 0.0),
            (1000.0, 0.0),
            (20000.0, 0.0),
        ];
        let n_fft = 32768;
        let n_taps = 16384;
        let (near_l_res, near_r_res, near_delay) = synthesize_stereo_phase_matched_ir(
            &near_l, &near_r, 48000, n_fft, n_taps, 4096, -1.5, false, 16.0,
        )
        .expect("near-identical phase-matched");
        let (shelf_l_res, shelf_r_res, shelf_delay) = synthesize_stereo_phase_matched_ir(
            &shelf_l, &shelf_r, 48000, n_fft, n_taps, 4096, -1.5, false, 16.0,
        )
        .expect("4 dB shelf phase-matched");

        assert!(
            near_delay < n_taps / 4,
            "0.5 dB mismatch must ring for far less than half the filter, got {near_delay}"
        );
        assert!(
            shelf_delay > near_delay,
            "a 4 dB shelf must need more delay than a 0.5 dB trim: {shelf_delay} vs {near_delay}"
        );
        assert!(
            shelf_delay <= n_taps / 2,
            "the shelf must stop at the symmetric-window cap n_taps/2 = {}, got {shelf_delay}",
            n_taps / 2
        );
        for (label, delay) in [("near", near_delay), ("shelf", shelf_delay)] {
            assert!(delay > 0, "{label}: the delay is still causal");
            assert!(
                delay <= n_taps / 2,
                "{label}: the cap must hold, got {delay}"
            );
        }

        for (label, res) in [
            ("near-left", &near_l_res),
            ("near-right", &near_r_res),
            ("shelf-left", &shelf_l_res),
            ("shelf-right", &shelf_r_res),
        ] {
            assert_eq!(res.ir.len(), n_taps, "{label}: identical channel lengths");
            assert!(
                res.ir.iter().all(|v| v.is_finite()),
                "{label}: non-finite sample in IR"
            );
            let peak = res.ir.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            assert!(peak > 0.0, "{label}: silent IR");
            assert!(
                res.ir[0].abs() < 1e-4 * peak,
                "{label}: the leading taper must start at least 80 dB below the peak, got {}",
                res.ir[0].abs() / peak
            );
        }

        let igd = crate::stereo::measure_interaural_group_delay(
            &shelf_l_res.ir,
            &shelf_r_res.ir,
            48000,
            crate::stereo::IGD_BAND_LO_HZ,
            crate::stereo::IGD_BAND_HI_HZ,
        )
        .expect("igd");
        assert!(
            igd.max_igd_us < 1.0,
            "shared delay must keep the L/R group delay difference at 0, got {:.4} µs",
            igd.max_igd_us
        );
    }

    /// A pathological differential can ring longer than the tap budget can pay for, so
    /// the delay must be clamped. A hard 12 dB step at 1 kHz has a measured ring of
    /// thousands of samples; at 1,024 taps the search clamps to the symmetric-window
    /// centre, `n_taps/2 = 512`, because any shorter delay windows the differential's
    /// pre-ring asymmetrically.
    #[test]
    fn phase_matched_delay_is_capped_for_a_pathological_differential() {
        let left_ctrl = [(20.0, 0.0), (999.0, 0.0), (1001.0, 12.0), (20000.0, 12.0)];
        let right_ctrl = [(20.0, 0.0), (20000.0, 0.0)];
        let n_taps = 1024;
        let (l, r, delay) = synthesize_stereo_phase_matched_ir(
            &left_ctrl,
            &right_ctrl,
            48000,
            32768,
            n_taps,
            128,
            -1.5,
            false,
            18.0,
        )
        .expect("pathological phase-matched");
        assert_eq!(
            delay,
            n_taps / 2,
            "the uncapped ring (thousands of samples) must clamp to the n_taps/2 cap"
        );
        assert!(l.ir.iter().chain(&r.ir).all(|v| v.is_finite()));
    }

    /// MEDIUM 9 in the phase-matched path: the 10-20 Hz raised-cosine taper acts on the
    /// common correction only. At 10 Hz the +10 dB common demand is gone, so the pair
    /// carries just its differential (+-5 dB around the shared -11.5 dB preamp); at
    /// 20 Hz the taper is fully open and the common +5 dB is restored. The differential
    /// is deliberately not tapered: a 10-20 Hz transition in the zero-phase ratio has a
    /// pre-ring long enough to blow past the < 1 µs IGD target (measured 0.17 -> 12.48
    /// µs at this geometry with a per-ear taper).
    #[test]
    fn phase_matched_stereo_tapers_only_the_common_correction_below_20hz() {
        let left_ctrl = [
            (10.0, 10.0),
            (20.0, 10.0),
            (60.0, 10.0),
            (120.0, 4.0),
            (250.0, 0.0),
            (1000.0, 0.0),
            (20000.0, 0.0),
        ];
        let right_ctrl = [
            (10.0, 0.0),
            (20.0, 0.0),
            (60.0, 0.0),
            (120.0, 0.0),
            (250.0, 0.0),
            (1000.0, 0.0),
            (20000.0, 0.0),
        ];
        let n = 32768;
        let (pm_l, pm_r, delay) = synthesize_stereo_phase_matched_ir(
            &left_ctrl,
            &right_ctrl,
            48000,
            n,
            16384,
            4096,
            -1.5,
            false,
            16.0,
        )
        .expect("tapered phase-matched");
        assert!(delay <= 16384 / 2, "delay {delay} past the cap");
        // Shared preamp: -1.5 dB headroom minus the 10 dB peak demand.
        assert!(
            (pm_l.preamp_db - (-11.5)).abs() < 1e-9,
            "preamp {}",
            pm_l.preamp_db
        );
        let hl = crate::fft::rfft(&pm_l.ir, n);
        let hr = crate::fft::rfft(&pm_r.ir, n);
        let freqs = rfftfreq(n, 48000.0);
        let nearest = |hz: f64| {
            let mut best = 0usize;
            let mut best_err = f64::INFINITY;
            for (k, &f) in freqs.iter().enumerate() {
                let err = (f - hz).abs();
                if err < best_err {
                    best_err = err;
                    best = k;
                }
            }
            best
        };
        // 10 Hz: common fully tapered, differential intact -> about -6.5 / -16.5 dBFS.
        // Without the taper the pair would sit 5 dB hotter at -1.5 / -11.5.
        let k10 = nearest(10.0);
        let l10 = 20.0 * hl[k10].norm().log10();
        let r10 = 20.0 * hr[k10].norm().log10();
        assert!(
            (l10 - (-6.5)).abs() < 0.25,
            "left at {:.2} Hz: {l10:+.4} dBFS, expected about -6.5",
            freqs[k10]
        );
        assert!(
            (r10 - (-16.5)).abs() < 0.25,
            "right at {:.2} Hz: {r10:+.4} dBFS, expected about -16.5",
            freqs[k10]
        );
        assert!(
            ((l10 - r10) - 10.0).abs() < 0.1,
            "the L/R differential must survive the taper, got {:+.4} dB",
            l10 - r10
        );
        // 20 Hz: the taper is fully open and the common +5 dB is back.
        let k20 = nearest(20.0);
        let l20 = 20.0 * hl[k20].norm().log10();
        let r20 = 20.0 * hr[k20].norm().log10();
        assert!(
            (l20 - (-1.5)).abs() < 0.25,
            "left at {:.2} Hz: {l20:+.4} dBFS, expected about -1.5",
            freqs[k20]
        );
        assert!(
            (r20 - (-11.5)).abs() < 0.25,
            "right at {:.2} Hz: {r20:+.4} dBFS, expected about -11.5",
            freqs[k20]
        );
        // This pair's sub-20 Hz common transition is the hardest IGD case here: the
        // search cannot reach its 1 µs target at the 16,384-tap geometry and returns
        // the n_taps/2 cap (measured 1.41 µs), still far inside the 35 µs dichotic spec.
        let igd = crate::stereo::measure_interaural_group_delay(
            &pm_l.ir,
            &pm_r.ir,
            48000,
            crate::stereo::IGD_BAND_LO_HZ,
            crate::stereo::IGD_BAND_HI_HZ,
        )
        .expect("igd");
        assert!(
            igd.max_igd_us < 5.0 && !igd.exceeds_threshold,
            "tapered pair IGD {:.4} µs",
            igd.max_igd_us
        );
    }

    /// The `mc > 1e-18` guard is not dead. The public API only requires `headroom_db` to
    /// be finite (`main.rs` checks no range), and a very negative headroom puts every
    /// common-magnitude bin below the guard, where the differential ratio would be a
    /// ratio of nothing.
    #[test]
    fn the_silent_common_magnitude_guard_is_reachable_through_the_public_api() {
        let left_ctrl = [(20.0, 0.0), (1000.0, 6.0), (20000.0, 6.0)];
        let right_ctrl = [(20.0, 0.0), (1000.0, 0.0), (20000.0, 0.0)];
        let headroom_db = -400.0;
        let (l, r, _) = synthesize_stereo_phase_matched_ir(
            &left_ctrl,
            &right_ctrl,
            48000,
            4096,
            1024,
            128,
            headroom_db,
            false,
            18.0,
        )
        .expect("silent common magnitude");
        // The hottest bin is +6 dB on the left and 0 dB on the right; the shared preamp
        // is headroom - max_boost = -406 dB, so the geometric mean is -403 dBFS there.
        let hottest_mc = 10f64.powf((0.5 * (6.0 + 0.0) - 406.0) / 20.0);
        assert!(
            hottest_mc < 1e-18 && hottest_mc > 0.0,
            "guard precondition failed: hottest common magnitude {hottest_mc:e}"
        );
        assert!(
            (l.preamp_db - (-406.0)).abs() < 1e-9,
            "shared preamp {}",
            l.preamp_db
        );
        // With the ratio suppressed both channels must carry the common response exactly.
        assert_eq!(l.ir, r.ir, "the guard must leave both channels on M_c");
        assert!(l.ir.iter().all(|v| v.is_finite()));
        assert!(r.ir.iter().all(|v| v.is_finite()));
    }
}
