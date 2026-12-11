//! Steady-state power sampling for `bench-pipeline` (R2 Wave 0, commit 0e).
//!
//! The old `--report` read power and clocks from one `poll_device()` call made after the
//! timed loop and after `--verify-hit`, i.e. NVML's ~1 s trailing average while the load was
//! stopping. This sampler polls `poll_device_fast` every 200 ms on its own thread *during* the
//! timed loop only, discards the first 1.0 s (NVML averaging window + clock ramp), and reports
//! nothing (`None`) when fewer than 10 samples remain, rather than a misleading number.
//! pJ/MAC and % peak are derived in `power_metrics`.
//!
//! Where the driver provides them (0d), two independent cross-checks are recorded over the
//! same post-skip window: average power from `nvmlDeviceGetTotalEnergyConsumption` deltas, and
//! min/avg/max of the ~20 ms `nvmlDeviceGetSamples(NVML_TOTAL_POWER_SAMPLES)` buffer.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::nvml::{
    NVML_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN, NVML_CLOCKS_EVENT_REASON_HW_SLOWDOWN,
    NVML_CLOCKS_EVENT_REASON_HW_THERMAL_SLOWDOWN, NVML_CLOCKS_EVENT_REASON_SW_POWER_CAP,
    NvmlFastSample, NvmlGpuHandle, NvmlSession,
};

pub const SAMPLE_INTERVAL: Duration = Duration::from_millis(200);
pub const SKIP_INITIAL: Duration = Duration::from_millis(1000);
pub const MIN_SAMPLES: usize = 10;

const REASON_SW_POWER_CAP: u64 = NVML_CLOCKS_EVENT_REASON_SW_POWER_CAP;
/// Any HW slowdown: `HwSlowdown | HwThermalSlowdown | HwPowerBrakeSlowdown` (0xC8).
const REASON_HW_SLOWDOWN_ANY: u64 = NVML_CLOCKS_EVENT_REASON_HW_SLOWDOWN
    | NVML_CLOCKS_EVENT_REASON_HW_THERMAL_SLOWDOWN
    | NVML_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN;

/// One post-skip sample: seconds since the sampler started, plus the fast NVML poll.
#[derive(Debug, Clone)]
pub struct TimedSample {
    pub t_s: f64,
    pub fast: NvmlFastSample,
}

/// Aggregates over the timed window. Power/clock fields are `None` when `samples < MIN_SAMPLES`.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct PowerWindowSummary {
    pub samples: usize,
    pub window_s: f64,
    pub avg_power_w: Option<f64>,
    pub max_power_w: Option<f64>,
    pub avg_sm_clock_mhz: Option<f64>,
    /// Live median SM clock (MHz) over the timed window (B14 Step 0 tensor-peak reference).
    pub median_sm_clock_mhz: Option<f64>,
    pub avg_temp_c: Option<f64>,
    pub max_temp_c: Option<f64>,
    /// Bitwise OR of every sampled clocks-event (throttle) reason mask.
    pub throttle_mask_or: Option<u64>,
    /// % of samples with `SwPowerCap` set.
    pub sw_pwr_pct: Option<f64>,
    /// % of samples with any HW slowdown (`HwSlowdown | HwThermal | HwPowerBrake`) set.
    pub hw_slow_pct: Option<f64>,
    /// One slow-tier poll taken on the first post-skip tick (memory clock, display state).
    pub mem_clock_mhz: Option<u32>,
    pub display_active: Option<bool>,
    /// Average power from the NVML energy counter over the same window (`None` if unsupported).
    pub energy_avg_power_w: Option<f64>,
    /// ~20 ms driver power samples drained during the window.
    pub buf_samples: usize,
    pub buf_min_w: Option<f64>,
    pub buf_avg_w: Option<f64>,
    pub buf_max_w: Option<f64>,
}

/// Energy-counter and sample-buffer readings gathered by the sampler thread.
#[derive(Debug, Clone, Default)]
pub struct WindowExtras {
    /// `(t_s, energy_mJ)` at the first and last kept tick.
    pub energy_first: Option<(f64, u64)>,
    pub energy_last: Option<(f64, u64)>,
    /// Powers (W) of every driver buffer sample newer than the first kept tick.
    pub buf_powers_w: Vec<f64>,
}

fn mean(v: &[f64]) -> Option<f64> {
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

fn max(v: &[f64]) -> Option<f64> {
    v.iter()
        .copied()
        .fold(None, |m, x| Some(m.map_or(x, |m: f64| m.max(x))))
}

/// Pure aggregation (unit-tested). `mem_clock_mhz` / `display_active` come from the slow poll.
pub fn summarize(
    samples: &[TimedSample],
    mem_clock_mhz: Option<u32>,
    display_active: Option<bool>,
    extras: &WindowExtras,
) -> PowerWindowSummary {
    let n = samples.len();
    let window_s = match (samples.first(), samples.last()) {
        (Some(a), Some(b)) => (b.t_s - a.t_s).max(0.0),
        _ => 0.0,
    };
    let mut out = PowerWindowSummary {
        samples: n,
        window_s,
        mem_clock_mhz,
        display_active,
        buf_samples: extras.buf_powers_w.len(),
        ..Default::default()
    };
    if n < MIN_SAMPLES {
        return out;
    }
    if let (Some((t0, e0)), Some((t1, e1))) = (extras.energy_first, extras.energy_last)
        && t1 - t0 >= 1.0
        && e1 > e0
    {
        out.energy_avg_power_w = Some((e1 - e0) as f64 / 1000.0 / (t1 - t0));
    }
    if extras.buf_powers_w.len() >= MIN_SAMPLES {
        out.buf_avg_w = mean(&extras.buf_powers_w);
        out.buf_max_w = max(&extras.buf_powers_w);
        out.buf_min_w = extras.buf_powers_w.iter().copied().reduce(f64::min);
    }
    let pw: Vec<f64> = samples.iter().filter_map(|s| s.fast.power_w).collect();
    let clk_u32: Vec<u32> = samples
        .iter()
        .filter_map(|s| s.fast.sm_clock_mhz.filter(|&c| c > 0))
        .collect();
    let clk: Vec<f64> = clk_u32.iter().copied().map(f64::from).collect();
    let tc: Vec<f64> = samples.iter().filter_map(|s| s.fast.temp_c).collect();
    let masks: Vec<u64> = samples
        .iter()
        .filter_map(|s| s.fast.throttle_reasons)
        .collect();
    out.avg_power_w = if pw.len() >= MIN_SAMPLES {
        mean(&pw)
    } else {
        None
    };
    out.max_power_w = if pw.len() >= MIN_SAMPLES {
        max(&pw)
    } else {
        None
    };
    out.avg_sm_clock_mhz = if clk.len() >= MIN_SAMPLES {
        mean(&clk)
    } else {
        None
    };
    out.median_sm_clock_mhz = if clk_u32.len() >= MIN_SAMPLES {
        crate::power_metrics::SmClockStats::from_samples(&clk_u32).map(|s| s.median_mhz)
    } else {
        None
    };
    out.avg_temp_c = mean(&tc);
    out.max_temp_c = max(&tc);
    if !masks.is_empty() {
        out.throttle_mask_or = Some(masks.iter().fold(0u64, |a, m| a | m));
        let pct = |bit: u64| {
            100.0 * masks.iter().filter(|m| *m & bit != 0).count() as f64 / masks.len() as f64
        };
        out.sw_pwr_pct = Some(pct(REASON_SW_POWER_CAP));
        out.hw_slow_pct = Some(pct(REASON_HW_SLOWDOWN_ANY));
    }
    out
}

/// What the sampler thread hands back: kept samples, slow-poll mem clock / display state,
/// and the energy-counter / sample-buffer extras.
type SamplerOutput = (Vec<TimedSample>, Option<u32>, Option<bool>, WindowExtras);

/// Background sampler. `start` returns immediately; `finish` stops it and aggregates.
pub struct PowerSampler {
    stop: Arc<AtomicBool>,
    join: JoinHandle<SamplerOutput>,
}

/// Callback invoked on every 5 Hz post-skip sample with `(sample_instant, sm_clock_mhz)`.
pub type SmClockHook = Box<dyn FnMut(Instant, Option<u32>) + Send>;

impl PowerSampler {
    #[allow(dead_code)]
    pub fn start(session: Arc<NvmlSession>, handle: NvmlGpuHandle) -> Self {
        Self::start_with_sm_hook(session, handle, None)
    }

    pub fn start_with_sm_hook(
        session: Arc<NvmlSession>,
        handle: NvmlGpuHandle,
        mut sm_hook: Option<SmClockHook>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_t = Arc::clone(&stop);
        let join = thread::Builder::new()
            .name("bench-power".into())
            .spawn(move || {
                let t0 = Instant::now();
                let mut next = t0 + SAMPLE_INTERVAL;
                let mut out = Vec::new();
                let mut slow: Option<(Option<u32>, Option<bool>)> = None;
                let mut extras = WindowExtras::default();
                let mut buf_ts: Option<u64> = None;
                while !stop_t.load(Ordering::Relaxed) {
                    let now = Instant::now();
                    if now < next {
                        thread::sleep((next - now).min(Duration::from_millis(20)));
                        continue;
                    }
                    next += SAMPLE_INTERVAL;
                    let t = now.duration_since(t0);
                    if t < SKIP_INITIAL {
                        continue;
                    }
                    let fast = session.poll_device_fast(&handle);
                    if let Some(ref mut hook) = sm_hook {
                        hook(now, fast.sm_clock_mhz);
                    }
                    let t_s = t.as_secs_f64();
                    if let Some(mj) = session.total_energy_mj(&handle) {
                        if extras.energy_first.is_none() {
                            extras.energy_first = Some((t_s, mj));
                        }
                        extras.energy_last = Some((t_s, mj));
                    }
                    // First kept tick only sets the high-water mark (older entries predate the
                    // window); later ticks keep every newer ~20 ms sample.
                    if let Some(batch) = session.power_samples_since(&handle, buf_ts.unwrap_or(0)) {
                        let hw = batch.iter().map(|b| b.time_stamp_us).max();
                        if buf_ts.is_some() {
                            extras.buf_powers_w.extend(batch.iter().map(|b| b.power_w));
                        }
                        if let Some(hw) = hw {
                            buf_ts = Some(buf_ts.map_or(hw, |cur: u64| cur.max(hw)));
                        }
                    } else if buf_ts.is_none() {
                        buf_ts = Some(0);
                    }
                    if slow.is_none() {
                        let s = session.poll_device_slow(&handle, false);
                        slow = Some((s.mem_clock_mhz, s.display_active));
                    }
                    out.push(TimedSample { t_s, fast });
                }
                let (mem, disp) = slow.unwrap_or((None, None));
                (out, mem, disp, extras)
            })
            .expect("spawn bench-power sampler thread");
        Self { stop, join }
    }

    pub fn finish(self) -> PowerWindowSummary {
        self.stop.store(true, Ordering::Relaxed);
        match self.join.join() {
            Ok((samples, mem, disp, extras)) => summarize(&samples, mem, disp, &extras),
            Err(_) => PowerWindowSummary::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(t: f64, w: f64, clk: u32, mask: u64) -> TimedSample {
        TimedSample {
            t_s: t,
            fast: NvmlFastSample {
                pci_bus_id: "00000000:01:00.0".into(),
                gpu_lost: false,
                power_w: Some(w),
                temp_c: Some(50.0 + t),
                sm_clock_mhz: Some(clk),
                throttle_reasons: Some(mask),
                fan_pct: None,
            },
        }
    }

    #[test]
    fn fewer_than_ten_samples_reports_no_power() {
        let v: Vec<_> = (0..9)
            .map(|i| s(1.0 + 0.2 * f64::from(i), 555.0, 2294, 0))
            .collect();
        let sum = summarize(&v, Some(14001), Some(false), &WindowExtras::default());
        assert_eq!(sum.samples, 9);
        assert_eq!(sum.avg_power_w, None);
        assert_eq!(sum.avg_sm_clock_mhz, None);
        assert_eq!(sum.median_sm_clock_mhz, None);
        assert_eq!(sum.mem_clock_mhz, Some(14001));
    }

    #[test]
    fn window_aggregates_power_clock_and_throttle_duty() {
        let mut v: Vec<_> = (0..10)
            .map(|i| s(1.0 + 0.2 * f64::from(i), 550.0, 2280, 0x4))
            .collect();
        v.extend((0..10).map(|i| s(3.0 + 0.2 * f64::from(i), 560.0, 2310, 0x0)));
        v[3].fast.throttle_reasons = Some(0x4 | 0x40);
        let extras = WindowExtras {
            energy_first: Some((1.0, 1_000_000)),
            energy_last: Some((4.8, 1_000_000 + 2_109_000)),
            buf_powers_w: (0..40).map(|i| 540.0 + f64::from(i)).collect(),
        };
        let sum = summarize(&v, None, Some(false), &extras);
        assert_eq!(sum.samples, 20);
        assert!((sum.avg_power_w.unwrap() - 555.0).abs() < 1e-9);
        assert_eq!(sum.max_power_w, Some(560.0));
        assert!((sum.avg_sm_clock_mhz.unwrap() - 2295.0).abs() < 1e-9);
        assert!((sum.median_sm_clock_mhz.unwrap() - 2295.0).abs() < 1e-9);
        assert_eq!(sum.throttle_mask_or, Some(0x44));
        assert!((sum.sw_pwr_pct.unwrap() - 50.0).abs() < 1e-9);
        assert!((sum.hw_slow_pct.unwrap() - 5.0).abs() < 1e-9);
        assert!((sum.window_s - 3.8).abs() < 1e-9);
        assert!((sum.energy_avg_power_w.unwrap() - 555.0).abs() < 1e-9);
        assert_eq!(sum.buf_samples, 40);
        assert_eq!(sum.buf_min_w, Some(540.0));
        assert_eq!(sum.buf_max_w, Some(579.0));
        assert!((sum.buf_avg_w.unwrap() - 559.5).abs() < 1e-9);
    }
}
