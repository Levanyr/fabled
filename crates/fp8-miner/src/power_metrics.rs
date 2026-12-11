//! Power / efficiency metrics shared by `bench-pipeline`, the watchdog/telemetry path and
//! (Wave 5) the Pareto tuner (R2 Wave 0, commit 0d).
//!
//! Kept out of `autotune.rs` on purpose (plan ruling R24): T5's `--pareto-2d` consumes these.

use crate::nvml::{
    NVML_CLOCKS_EVENT_REASON_APPLICATIONS_CLOCKS_SETTING,
    NVML_CLOCKS_EVENT_REASON_DISPLAY_CLOCK_SETTING, NVML_CLOCKS_EVENT_REASON_GPU_IDLE,
    NVML_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN, NVML_CLOCKS_EVENT_REASON_HW_SLOWDOWN,
    NVML_CLOCKS_EVENT_REASON_HW_THERMAL_SLOWDOWN, NVML_CLOCKS_EVENT_REASON_KNOWN_MASK,
    NVML_CLOCKS_EVENT_REASON_NONE, NVML_CLOCKS_EVENT_REASON_SW_POWER_CAP,
    NVML_CLOCKS_EVENT_REASON_SW_THERMAL_SLOWDOWN, NVML_CLOCKS_EVENT_REASON_SYNC_BOOST,
};

/// Blackwell `sm_120` dense FP8 tensor peak: 4 tensor cores x 512 FLOP/clk = 2,048 FLOP/clk/SM.
pub const SM120_FP8_DENSE_FLOPS_PER_CLK_PER_SM: f64 = 2048.0;
/// Blackwell `sm_120` dense FP8 tensor peak in MACs: 1,024 dense FP8 MAC/clk/SM (= 2,048 FLOP/clk/SM).
pub const SM120_FP8_DENSE_MACS_PER_CLK_PER_SM: f64 = 1024.0;

/// Decodes an NVML clocks-event (throttle) reason mask into a stable `|`-joined tag string.
///
/// Bits 0x001..=0x100 are decoded by name. Anything above (on R580+ drivers `nvml.h` defines
/// BoardLimit = 0x200 "VOp" and Reliability = 0x400 "VRel") is surfaced as `EXT(0x..)` rather
/// than guessed or dropped, per the R2 plan (0d).
pub fn decode_throttle_reasons(mask: u64) -> String {
    if mask == NVML_CLOCKS_EVENT_REASON_NONE {
        return "NONE".to_string();
    }
    const NAMES: [(u64, &str); 9] = [
        (NVML_CLOCKS_EVENT_REASON_SW_POWER_CAP, "SW_PWR_CAP"),
        (NVML_CLOCKS_EVENT_REASON_HW_SLOWDOWN, "HW_SLOWDOWN"),
        (
            NVML_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN,
            "HW_PWR_BRAKE",
        ),
        (NVML_CLOCKS_EVENT_REASON_SW_THERMAL_SLOWDOWN, "SW_THERM"),
        (NVML_CLOCKS_EVENT_REASON_HW_THERMAL_SLOWDOWN, "HW_THERM"),
        (
            NVML_CLOCKS_EVENT_REASON_APPLICATIONS_CLOCKS_SETTING,
            "APP_CLK",
        ),
        (NVML_CLOCKS_EVENT_REASON_DISPLAY_CLOCK_SETTING, "DISP_CLK"),
        (NVML_CLOCKS_EVENT_REASON_SYNC_BOOST, "SYNC_BOOST"),
        (NVML_CLOCKS_EVENT_REASON_GPU_IDLE, "IDLE"),
    ];
    let mut parts: Vec<String> = NAMES
        .iter()
        .filter(|(bit, _)| mask & bit != 0)
        .map(|(_, name)| (*name).to_string())
        .collect();
    let ext = mask & !NVML_CLOCKS_EVENT_REASON_KNOWN_MASK;
    if ext != 0 {
        parts.push(format!("EXT(0x{ext:x})"));
    }
    parts.join("|")
}

/// Dense FP8 `% of peak at the measured SM clock` for `sm_120`.
pub fn compute_fp8_peak_pct_at_clk(
    sm_count: i32,
    avg_sm_mhz: f64,
    effective_tflops: f64,
) -> Option<f64> {
    if sm_count <= 0
        || !avg_sm_mhz.is_finite()
        || avg_sm_mhz <= 0.0
        || !effective_tflops.is_finite()
    {
        return None;
    }
    let peak_tf = f64::from(sm_count) * SM120_FP8_DENSE_FLOPS_PER_CLK_PER_SM * avg_sm_mhz * 1e-6;
    (peak_tf > 0.0 && effective_tflops > 0.0).then_some(100.0 * effective_tflops / peak_tf)
}

/// Dense FP8 tensor peak in TMAC/s (= Pearl TH/s) at the live median SM clock:
/// `peak = sm_count * 1024 dense FP8 MAC/clk * median_sm_mhz * 1e-6`.
pub fn compute_fp8_tensor_peak_tmacs(sm_count: i32, median_sm_mhz: f64) -> Option<f64> {
    if sm_count <= 0 || !median_sm_mhz.is_finite() || median_sm_mhz <= 0.0 {
        return None;
    }
    Some(f64::from(sm_count) * SM120_FP8_DENSE_MACS_PER_CLK_PER_SM * median_sm_mhz * 1e-6)
}

/// `% of dense FP8 tensor peak` for a measured TMAC/s (kernel-only) or Pearl TH/s (full-wall)
/// against `sm_count * 1024 dense FP8 MAC/clk * median_sm_mhz`.
pub fn compute_fp8_peak_pct_tmacs(
    sm_count: i32,
    median_sm_mhz: f64,
    measured_tmacs: f64,
) -> Option<f64> {
    if !measured_tmacs.is_finite() || measured_tmacs <= 0.0 {
        return None;
    }
    let peak_tmacs = compute_fp8_tensor_peak_tmacs(sm_count, median_sm_mhz)?;
    (peak_tmacs > 0.0).then_some(100.0 * measured_tmacs / peak_tmacs)
}

/// Board energy per FP8 MAC in pJ: `2 * W / (TFLOP/s)` (1 MAC = 2 FLOP).
pub fn compute_pj_per_mac(avg_power_w: f64, effective_tflops: f64) -> Option<f64> {
    if !avg_power_w.is_finite()
        || !effective_tflops.is_finite()
        || avg_power_w <= 0.0
        || effective_tflops <= 0.0
    {
        return None;
    }
    Some(2.0 * avg_power_w / effective_tflops)
}

/// Reported SM clock over a steady-state window (R3-08 §4): mean, median and range of the 5 Hz
/// NVML polls. Use the mean for `% peak/rep-MHz`; a median on the 7.5 MHz grid hides bin
/// dithering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmClockStats {
    pub mean_mhz: f64,
    pub median_mhz: f64,
    pub min_mhz: u32,
    pub max_mhz: u32,
    pub samples: usize,
}

impl SmClockStats {
    pub fn from_samples(samples_mhz: &[u32]) -> Option<Self> {
        if samples_mhz.is_empty() {
            return None;
        }
        let mut sorted = samples_mhz.to_vec();
        sorted.sort_unstable();
        let n = sorted.len();
        let sum: u64 = sorted.iter().map(|&v| u64::from(v)).sum();
        let median_mhz = if n % 2 == 1 {
            f64::from(sorted[n / 2])
        } else {
            0.5 * (f64::from(sorted[n / 2 - 1]) + f64::from(sorted[n / 2]))
        };
        Some(Self {
            mean_mhz: sum as f64 / n as f64,
            median_mhz,
            min_mhz: sorted[0],
            max_mhz: sorted[n - 1],
            samples: n,
        })
    }

    /// `2271.4 mean / 2265 med [2257..2280] MHz`.
    pub fn describe(&self) -> String {
        format!(
            "{:.1} mean / {:.0} med [{}..{}] MHz",
            self.mean_mhz, self.median_mhz, self.min_mhz, self.max_mhz
        )
    }
}

/// Hidden throughput loss of a V/f offset step against the +0 anchor at the same shape, clock
/// cap and memory clock (R3-08 §4): throughput per reported MHz relative to the anchor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClockStretchCheck {
    /// Positive = TF/s per reported MHz fell below the +0 anchor (%).
    pub stretch_loss_pct: f64,
    /// Effective SM clock implied by the anchor's FLOP per reported cycle.
    pub implied_eff_mhz: f64,
    pub stretched: bool,
}

pub fn eval_clock_stretch_against_anchor(
    anchor_tflops: f64,
    anchor_mean_sm_mhz: f64,
    step_tflops: f64,
    step_mean_sm_mhz: f64,
    max_stretch_loss_pct: f64,
) -> Option<ClockStretchCheck> {
    if ![
        anchor_tflops,
        anchor_mean_sm_mhz,
        step_tflops,
        step_mean_sm_mhz,
    ]
    .into_iter()
    .all(|v| v.is_finite() && v > 0.0)
    {
        return None;
    }
    let anchor_eta = anchor_tflops / anchor_mean_sm_mhz;
    let step_eta = step_tflops / step_mean_sm_mhz;
    let stretch_loss_pct = (1.0 - step_eta / anchor_eta) * 100.0;
    Some(ClockStretchCheck {
        stretch_loss_pct,
        implied_eff_mhz: step_tflops / anchor_eta,
        stretched: stretch_loss_pct > max_stretch_loss_pct,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sm_clock_stats_report_mean_median_and_range() {
        let s = SmClockStats::from_samples(&[2265, 2250, 2265, 2257]).unwrap();
        assert!((s.mean_mhz - 2259.25).abs() < 1e-9);
        assert!((s.median_mhz - 2261.0).abs() < 1e-9);
        assert_eq!((s.min_mhz, s.max_mhz, s.samples), (2250, 2265, 4));
        assert!(s.describe().contains("[2250..2265]"));
        assert_eq!(SmClockStats::from_samples(&[]), None);
        assert_eq!(
            SmClockStats::from_samples(&[1717]).unwrap().median_mhz,
            1717.0
        );
    }

    /// R3-08: a +420 step that holds the reported clock but loses TF/s is a stretched point;
    /// Max +530 (oc3: more TF/s at the same reported clock) is not.
    #[test]
    fn clock_stretch_guard_flags_hidden_throughput_loss() {
        let stretched =
            eval_clock_stretch_against_anchor(547.0, 1717.0, 538.8, 1717.0, 0.5).unwrap();
        assert!(stretched.stretched, "{stretched:?}");
        assert!((stretched.stretch_loss_pct - 1.4991).abs() < 1e-3);
        let max = eval_clock_stretch_against_anchor(731.44, 2265.0, 736.26, 2264.8, 0.5).unwrap();
        assert!(!max.stretched && max.stretch_loss_pct < 0.0, "{max:?}");
        assert!(eval_clock_stretch_against_anchor(0.0, 1717.0, 1.0, 1.0, 0.5).is_none());
    }

    // B6's five tests (internal test notes B6.md section 3) ...
    #[test]
    fn peak_pct_at_clk_matches_fp8_max_baseline() {
        let pct = compute_fp8_peak_pct_at_clk(170, 2294.0, 731.77).unwrap();
        assert!((pct - 91.62).abs() < 0.01, "{pct}");
    }

    #[test]
    fn pj_per_mac_matches_fp8_max_baseline() {
        let pj = compute_pj_per_mac(555.4, 731.77).unwrap();
        assert!((pj - 1.518).abs() < 0.001, "{pj}");
    }

    #[test]
    fn decode_none() {
        assert_eq!(decode_throttle_reasons(0x0), "NONE");
    }

    #[test]
    fn decode_sw_power_cap_and_hw_slowdown() {
        assert_eq!(decode_throttle_reasons(0x0C), "SW_PWR_CAP|HW_SLOWDOWN");
    }

    #[test]
    fn decode_unknown_upper_bit_as_ext() {
        assert_eq!(decode_throttle_reasons(0x0200), "EXT(0x200)");
    }

    // ... plus the plan's 0x1FF test: all nine named bits, no EXT.
    #[test]
    fn decode_all_nine_known_bits() {
        let s = decode_throttle_reasons(0x1FF);
        let parts: Vec<&str> = s.split('|').collect();
        assert_eq!(parts.len(), 9, "{s}");
        for name in [
            "SW_PWR_CAP",
            "HW_SLOWDOWN",
            "HW_PWR_BRAKE",
            "SW_THERM",
            "HW_THERM",
            "APP_CLK",
            "DISP_CLK",
            "SYNC_BOOST",
            "IDLE",
        ] {
            assert!(parts.contains(&name), "{name} missing from {s}");
        }
        assert!(!s.contains("EXT"));
        assert_eq!(
            decode_throttle_reasons(0x1FF | 0x600),
            format!("{s}|EXT(0x600)")
        );
    }

    #[test]
    fn invalid_inputs_yield_none() {
        assert_eq!(compute_fp8_peak_pct_at_clk(0, 2294.0, 700.0), None);
        assert_eq!(compute_fp8_peak_pct_at_clk(170, f64::NAN, 700.0), None);
        assert_eq!(compute_fp8_tensor_peak_tmacs(0, 2745.0), None);
        assert_eq!(compute_fp8_tensor_peak_tmacs(36, 0.0), None);
        assert_eq!(compute_fp8_tensor_peak_tmacs(36, f64::NAN), None);
        assert_eq!(compute_fp8_peak_pct_tmacs(36, 2745.0, 0.0), None);
        assert_eq!(compute_fp8_peak_pct_tmacs(36, 2745.0, f64::INFINITY), None);
        assert_eq!(compute_pj_per_mac(0.0, 700.0), None);
        assert_eq!(compute_pj_per_mac(500.0, f64::INFINITY), None);
    }

    #[test]
    fn b14_tensor_peak_tmacs_and_pct_match_fixed_36sm_2745mhz_vector() {
        // 36 SM x 1024 dense FP8 MAC/clk x 2745 MHz = 101.19168 TMAC/s (101.19 TMAC/s).
        let peak = compute_fp8_tensor_peak_tmacs(36, 2745.0).unwrap();
        assert!((peak - 101.19168).abs() < 1e-9, "got {peak}");
        assert_eq!(format!("{peak:.2}"), "101.19");

        // Kernel-only TMAC/s % of peak and full-wall TH/s % of peak (Cyberminer 99.0-99.4% metric).
        let kernel_pct = compute_fp8_peak_pct_tmacs(36, 2745.0, 100.5845).unwrap();
        assert!((kernel_pct - 99.40).abs() < 0.01, "got {kernel_pct}");
        let wall_pct = compute_fp8_peak_pct_tmacs(36, 2745.0, 100.1798).unwrap();
        assert!((wall_pct - 99.00).abs() < 0.01, "got {wall_pct}");
    }
}
