//! Runtime-loaded in-process NVML client bound strictly by PCI Bus ID.
//!
//! Dynamically loads `libnvidia-ml.so.1` (Unix) or `nvml.dll` (Windows) with zero
//! compile-time NVML SDK dependency, binds each CUDA GPU via
//! `nvmlDeviceGetHandleByPciBusId_v2`, and strictly uses `_v2` process APIs
//! (`nvmlDeviceGetGraphicsRunningProcesses_v2` / `nvmlDeviceGetComputeRunningProcesses_v2`)
//! to avoid NVIDIA's R535 `_v3` ABI mismatch.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_ulonglong, c_void};
use std::mem::{size_of, transmute_copy};
use std::sync::{Arc, OnceLock};

pub const NVML_SUCCESS: c_uint = 0;
pub const NVML_ERROR_NOT_SUPPORTED: c_uint = 3;
pub const NVML_ERROR_NOT_FOUND: c_uint = 6;
pub const NVML_ERROR_INSUFFICIENT_SIZE: c_uint = 7;
pub const NVML_ERROR_GPU_IS_LOST: c_uint = 15;
pub const NVML_ERROR_RESET_REQUIRED: c_uint = 16;

// NVML clocks-event (throttle) reason bits, as defined in nvml.h (`nvmlClocksEventReason*`).
pub const NVML_CLOCKS_EVENT_REASON_NONE: u64 = 0x0000_0000_0000_0000;
pub const NVML_CLOCKS_EVENT_REASON_GPU_IDLE: u64 = 0x0000_0000_0000_0001;
pub const NVML_CLOCKS_EVENT_REASON_APPLICATIONS_CLOCKS_SETTING: u64 = 0x0000_0000_0000_0002;
pub const NVML_CLOCKS_EVENT_REASON_SW_POWER_CAP: u64 = 0x0000_0000_0000_0004;
pub const NVML_CLOCKS_EVENT_REASON_HW_SLOWDOWN: u64 = 0x0000_0000_0000_0008;
pub const NVML_CLOCKS_EVENT_REASON_SYNC_BOOST: u64 = 0x0000_0000_0000_0010;
pub const NVML_CLOCKS_EVENT_REASON_SW_THERMAL_SLOWDOWN: u64 = 0x0000_0000_0000_0020;
pub const NVML_CLOCKS_EVENT_REASON_HW_THERMAL_SLOWDOWN: u64 = 0x0000_0000_0000_0040;
pub const NVML_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN: u64 = 0x0000_0000_0000_0080;
pub const NVML_CLOCKS_EVENT_REASON_DISPLAY_CLOCK_SETTING: u64 = 0x0000_0000_0000_0100;
/// Bits decoded by name in `power_metrics::decode_throttle_reasons`. Higher bits (CUDA 13.4
/// nvml.h: BoardLimit 0x200, Reliability 0x400) are reported as `EXT(..)` per the R2 plan.
pub const NVML_CLOCKS_EVENT_REASON_KNOWN_MASK: u64 = 0x0000_0000_0000_01FF;

/// `NVML_TOTAL_POWER_SAMPLES` (`nvmlSamplingType_t`): total board power samples in mW.
const NVML_TOTAL_POWER_SAMPLES: c_uint = 0;
const NVML_VALUE_TYPE_DOUBLE: c_uint = 0;
const NVML_VALUE_TYPE_UNSIGNED_INT: c_uint = 1;
const NVML_VALUE_TYPE_UNSIGNED_LONG: c_uint = 2;
const NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: c_uint = 3;

const NVML_TEMPERATURE_GPU: c_uint = 0;
const NVML_CLOCK_GRAPHICS: c_uint = 0;
const NVML_CLOCK_SM: c_uint = 1;
const NVML_CLOCK_MEM: c_uint = 2;
const NVML_PSTATE_0: c_uint = 0;
const NVML_FEATURE_ENABLED: c_uint = 1;
const NVML_MEMORY_ERROR_TYPE_UNCORRECTED: c_uint = 1;
const NVML_VOLATILE_ECC: c_uint = 0;

type NvmlDevice = *mut c_void;
type NvmlReturn = c_uint;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct NvmlMemoryV1 {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct NvmlMemoryV2 {
    version: c_uint,
    total: c_ulonglong,
    reserved: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

const NVML_MEMORY_V2_VERSION: c_uint = (size_of::<NvmlMemoryV2>() as c_uint) | (2u32 << 24);

/// Exact ABI layout of `nvmlProcessInfo_v2_t` (24 bytes; strictly NOT `_v3`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct NvmlProcessInfoV2 {
    pid: c_uint,
    used_gpu_memory: c_ulonglong,
    gpu_instance_id: c_uint,
    compute_instance_id: c_uint,
}

/// Exact ABI layout of `nvmlClockOffset_v1_t` (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct NvmlClockOffsetV1 {
    version: c_uint,
    clock_type: c_uint,
    pstate: c_uint,
    clock_offset_mhz: c_int,
    min_clock_offset_mhz: c_int,
    max_clock_offset_mhz: c_int,
}

const NVML_CLOCK_OFFSET_V1_VERSION: c_uint =
    (size_of::<NvmlClockOffsetV1>() as c_uint) | (1u32 << 24);

/// Exact ABI layout of `nvmlProcessUtilizationSample_t` (32 bytes on 64-bit targets:
/// `pid: u32`, 4-byte align pad, `time_stamp: u64`, `sm_util/mem_util/enc_util/dec_util: u32`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct NvmlProcessUtilizationSample {
    pub pid: u32,
    pub time_stamp: u64,
    pub sm_util: u32,
    pub mem_util: u32,
    pub enc_util: u32,
    pub dec_util: u32,
}

/// `nvmlSample_t`: `unsigned long long timeStamp` + 8-byte `nvmlValue_t` union.
#[repr(C)]
#[derive(Clone, Copy)]
struct NvmlSampleRaw {
    time_stamp: u64,
    value: u64,
}

/// One `nvmlDeviceGetSamples(NVML_TOTAL_POWER_SAMPLES)` entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NvmlPowerSample {
    /// Driver timestamp in microseconds.
    pub time_stamp_us: u64,
    pub power_w: f64,
}

fn decode_power_sample_mw(value_type: c_uint, raw: u64) -> Option<f64> {
    let mw = match value_type {
        NVML_VALUE_TYPE_DOUBLE => f64::from_bits(raw),
        NVML_VALUE_TYPE_UNSIGNED_INT => f64::from(raw as u32),
        // `unsigned long` is 64-bit on Linux (LP64) but 32-bit on Windows (LLP64), where the
        // upper half of the 8-byte union is not written by NVML.
        NVML_VALUE_TYPE_UNSIGNED_LONG => (raw as std::ffi::c_ulong) as f64,
        NVML_VALUE_TYPE_UNSIGNED_LONG_LONG => raw as f64,
        _ => return None,
    };
    (mw.is_finite() && mw > 0.0).then_some(mw)
}

type FnGetSamples = unsafe extern "C" fn(
    device: NvmlDevice,
    sample_type: c_uint,
    last_seen_time_stamp: c_ulonglong,
    sample_val_type: *mut c_uint,
    sample_count: *mut c_uint,
    samples: *mut NvmlSampleRaw,
) -> NvmlReturn;
type FnGetTotalEnergyConsumption =
    unsafe extern "C" fn(device: NvmlDevice, energy_mj: *mut c_ulonglong) -> NvmlReturn;

type FnNvmlInitV2 = unsafe extern "C" fn() -> NvmlReturn;
type FnNvmlShutdown = unsafe extern "C" fn() -> NvmlReturn;
type FnGetHandleByPciBusIdV2 =
    unsafe extern "C" fn(pci_bus_id: *const c_char, device: *mut NvmlDevice) -> NvmlReturn;
type FnGetPowerUsage =
    unsafe extern "C" fn(device: NvmlDevice, power_mw: *mut c_uint) -> NvmlReturn;
type FnGetPowerLimit =
    unsafe extern "C" fn(device: NvmlDevice, limit_mw: *mut c_uint) -> NvmlReturn;
type FnGetPowerLimitConstraints = unsafe extern "C" fn(
    device: NvmlDevice,
    min_mw: *mut c_uint,
    max_mw: *mut c_uint,
) -> NvmlReturn;
type FnSetPowerLimit = unsafe extern "C" fn(device: NvmlDevice, limit_mw: c_uint) -> NvmlReturn;
type FnSetLockedClocks =
    unsafe extern "C" fn(device: NvmlDevice, min_mhz: c_uint, max_mhz: c_uint) -> NvmlReturn;
type FnResetLockedClocks = unsafe extern "C" fn(device: NvmlDevice) -> NvmlReturn;
type FnGetClockOffsets =
    unsafe extern "C" fn(device: NvmlDevice, info: *mut NvmlClockOffsetV1) -> NvmlReturn;
type FnSetClockOffsets =
    unsafe extern "C" fn(device: NvmlDevice, info: *mut NvmlClockOffsetV1) -> NvmlReturn;
type FnGetGpcClkVfOffset =
    unsafe extern "C" fn(device: NvmlDevice, offset_mhz: *mut c_int) -> NvmlReturn;
type FnSetGpcClkVfOffset =
    unsafe extern "C" fn(device: NvmlDevice, offset_mhz: c_int) -> NvmlReturn;
type FnGetTemperature = unsafe extern "C" fn(
    device: NvmlDevice,
    sensor_type: c_uint,
    temp_c: *mut c_uint,
) -> NvmlReturn;
type FnGetClockInfo = unsafe extern "C" fn(
    device: NvmlDevice,
    clock_type: c_uint,
    clock_mhz: *mut c_uint,
) -> NvmlReturn;
type FnGetMemoryInfoV2 =
    unsafe extern "C" fn(device: NvmlDevice, memory: *mut NvmlMemoryV2) -> NvmlReturn;
type FnGetMemoryInfoV1 =
    unsafe extern "C" fn(device: NvmlDevice, memory: *mut NvmlMemoryV1) -> NvmlReturn;
type FnGetDisplayActive =
    unsafe extern "C" fn(device: NvmlDevice, is_active: *mut c_uint) -> NvmlReturn;
type FnGetClocksThrottleReasons =
    unsafe extern "C" fn(device: NvmlDevice, reasons: *mut c_ulonglong) -> NvmlReturn;
type FnGetTotalEccErrors = unsafe extern "C" fn(
    device: NvmlDevice,
    error_type: c_uint,
    counter_type: c_uint,
    ecc_counts: *mut c_ulonglong,
) -> NvmlReturn;
type FnGetRunningProcessesV2 = unsafe extern "C" fn(
    device: NvmlDevice,
    info_count: *mut c_uint,
    infos: *mut NvmlProcessInfoV2,
) -> NvmlReturn;
type FnGetSupportedMemoryClocks = unsafe extern "C" fn(
    device: NvmlDevice,
    count: *mut c_uint,
    clocks_mhz: *mut c_uint,
) -> NvmlReturn;
type FnGetProcessUtilization = unsafe extern "C" fn(
    device: NvmlDevice,
    utilization: *mut NvmlProcessUtilizationSample,
    process_samples_count: *mut c_uint,
    last_seen_time_stamp: c_ulonglong,
) -> NvmlReturn;
type FnGetFanSpeed = unsafe extern "C" fn(device: NvmlDevice, speed: *mut c_uint) -> NvmlReturn;
type FnGetDeviceString =
    unsafe extern "C" fn(device: NvmlDevice, buf: *mut c_char, length: c_uint) -> NvmlReturn;
type FnGetSystemString = unsafe extern "C" fn(buf: *mut c_char, length: c_uint) -> NvmlReturn;

/// Result of `nvmlDeviceSetClockOffsets` (`primary`) with the legacy
/// `nvmlDeviceSetGpcClkVfOffset` fallback (`None` = entry point absent). R2 W1-c6: the real
/// failure code is reported instead of being masked by `NOT_SUPPORTED` from a missing fallback
/// or by the fallback's own `NOT_SUPPORTED`.
pub fn combine_offset_rcs(primary: Option<u32>, fallback: Option<u32>) -> Result<(), u32> {
    if primary == Some(NVML_SUCCESS) || fallback == Some(NVML_SUCCESS) {
        return Ok(());
    }
    match (primary, fallback) {
        (Some(p), Some(f)) if f == NVML_ERROR_NOT_SUPPORTED => Err(p),
        (_, Some(f)) => Err(f),
        (Some(p), None) => Err(p),
        (None, None) => Err(NVML_ERROR_NOT_SUPPORTED),
    }
}

/// Canonicalizes CUDA (`0000:01:00.0`) and NVML/`nvidia-smi` (`00000000:01:00.0`)
/// PCI Bus IDs into lowercase 8-hex-digit domain form (`dddddddd:bb:dd.f`).
pub fn normalize_pci_bus_id(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    let mut parts = trimmed.split(':');
    if let (Some(dom), Some(bus), Some(dev_fn), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    {
        if !dom.is_empty() && dom.len() <= 8 && dom.bytes().all(|b| b.is_ascii_hexdigit()) {
            return format!("{dom:0>8}:{bus}:{dev_fn}");
        }
    }
    trimmed
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvmlProcessEntry {
    pub pid: u32,
    pub used_gpu_memory_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub struct MemPstatePair {
    pub max_mem_mhz: u32,
    pub p3_mem_mhz: Option<u32>,
    pub p1_unlocked: bool,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct NvmlFastSample {
    pub pci_bus_id: String,
    pub gpu_lost: bool,
    pub power_w: Option<f64>,
    pub temp_c: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub throttle_reasons: Option<u64>,
    pub fan_pct: Option<u32>,
}

#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct NvmlSlowSample {
    pub gpu_lost: bool,
    pub mem_clock_mhz: Option<u32>,
    pub vram_total_bytes: Option<u64>,
    pub vram_reserved_bytes: Option<u64>,
    pub vram_free_bytes: Option<u64>,
    pub vram_used_bytes: Option<u64>,
    pub display_active: Option<bool>,
    pub ecc_uncorrected: Option<u64>,
    pub graphics_processes: Vec<NvmlProcessEntry>,
    pub compute_processes: Vec<NvmlProcessEntry>,
}

/// Returns whether NVML `_v2` graphics/compute running-process queries should execute for a GPU.
/// Completely skipped when `auto_yield` is off OR the GPU is known headless (`display_active == Some(false)`).
#[inline]
pub fn should_query_nvml_processes(display_active: Option<bool>, auto_yield_enabled: bool) -> bool {
    auto_yield_enabled && display_active != Some(false)
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct NvmlDeviceSample {
    pub pci_bus_id: String,
    pub gpu_lost: bool,
    pub power_w: Option<f64>,
    pub temp_c: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub fan_pct: Option<u32>,
    pub vram_total_bytes: Option<u64>,
    pub vram_reserved_bytes: Option<u64>,
    pub vram_free_bytes: Option<u64>,
    pub vram_used_bytes: Option<u64>,
    pub display_active: Option<bool>,
    pub throttle_reasons: Option<u64>,
    pub ecc_uncorrected: Option<u64>,
    pub graphics_processes: Vec<NvmlProcessEntry>,
    pub compute_processes: Vec<NvmlProcessEntry>,
}

/// Opaque NVML device handle paired with its canonical PCI Bus ID.
#[derive(Debug, Clone)]
pub struct NvmlGpuHandle {
    pci_bus_id: String,
    raw: NvmlDevice,
}

unsafe impl Send for NvmlGpuHandle {}
unsafe impl Sync for NvmlGpuHandle {}

#[allow(dead_code)]
impl NvmlGpuHandle {
    pub fn pci_bus_id(&self) -> &str {
        &self.pci_bus_id
    }

    #[cfg(test)]
    pub fn null_for_test() -> Self {
        Self {
            pci_bus_id: "00000000:00:00.0".into(),
            raw: std::ptr::null_mut(),
        }
    }
}

struct DynLib {
    handle: *mut c_void,
}

impl DynLib {
    #[cfg(unix)]
    fn open_nvml() -> Option<Self> {
        for name in [c"libnvidia-ml.so.1", c"libnvidia-ml.so"] {
            let h = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !h.is_null() {
                return Some(Self { handle: h });
            }
        }
        None
    }

    #[cfg(windows)]
    fn open_nvml() -> Option<Self> {
        const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
        unsafe extern "system" {
            fn LoadLibraryExA(
                lp_lib_file_name: *const c_char,
                h_file: *mut c_void,
                dw_flags: u32,
            ) -> *mut c_void;
        }
        let h = unsafe {
            LoadLibraryExA(
                c"nvml.dll".as_ptr(),
                std::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if !h.is_null() {
            Some(Self { handle: h })
        } else {
            None
        }
    }

    #[cfg(not(any(unix, windows)))]
    fn open_nvml() -> Option<Self> {
        None
    }

    #[cfg(unix)]
    unsafe fn get_symbol<T: Copy>(&self, sym: &CStr) -> Option<T> {
        let ptr = unsafe { libc::dlsym(self.handle, sym.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { transmute_copy(&ptr) })
        }
    }

    #[cfg(windows)]
    unsafe fn get_symbol<T: Copy>(&self, sym: &CStr) -> Option<T> {
        unsafe extern "system" {
            fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        }
        let ptr = unsafe { GetProcAddress(self.handle, sym.as_ptr()) };
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { transmute_copy(&ptr) })
        }
    }

    #[cfg(not(any(unix, windows)))]
    unsafe fn get_symbol<T: Copy>(&self, _sym: &CStr) -> Option<T> {
        None
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if self.handle.is_null() {
            return;
        }
        #[cfg(unix)]
        unsafe {
            libc::dlclose(self.handle);
        }
        #[cfg(windows)]
        unsafe {
            unsafe extern "system" {
                fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
            }
            FreeLibrary(self.handle);
        }
        self.handle = std::ptr::null_mut();
    }
}

/// Active NVML session owning the dynamically loaded library and function table.
pub struct NvmlSession {
    _lib: DynLib,
    shutdown: FnNvmlShutdown,
    get_handle_by_pci_v2: FnGetHandleByPciBusIdV2,
    get_power_usage: Option<FnGetPowerUsage>,
    get_power_limit: Option<FnGetPowerLimit>,
    get_default_power_limit: Option<FnGetPowerLimit>,
    get_power_limit_constraints: Option<FnGetPowerLimitConstraints>,
    set_power_limit: Option<FnSetPowerLimit>,
    set_gpu_locked_clocks: Option<FnSetLockedClocks>,
    reset_gpu_locked_clocks: Option<FnResetLockedClocks>,
    set_mem_locked_clocks: Option<FnSetLockedClocks>,
    reset_mem_locked_clocks: Option<FnResetLockedClocks>,
    get_clock_offsets: Option<FnGetClockOffsets>,
    set_clock_offsets: Option<FnSetClockOffsets>,
    get_gpc_clk_vf_offset: Option<FnGetGpcClkVfOffset>,
    set_gpc_clk_vf_offset: Option<FnSetGpcClkVfOffset>,
    get_temperature: Option<FnGetTemperature>,
    get_clock_info: Option<FnGetClockInfo>,
    get_memory_info_v2: Option<FnGetMemoryInfoV2>,
    get_memory_info_v1: Option<FnGetMemoryInfoV1>,
    get_display_active: Option<FnGetDisplayActive>,
    get_clocks_event_reasons: Option<FnGetClocksThrottleReasons>,
    get_clocks_throttle_reasons: Option<FnGetClocksThrottleReasons>,
    get_total_ecc_errors: Option<FnGetTotalEccErrors>,
    get_graphics_procs_v2: Option<FnGetRunningProcessesV2>,
    get_compute_procs_v2: Option<FnGetRunningProcessesV2>,
    get_supported_memory_clocks: Option<FnGetSupportedMemoryClocks>,
    get_process_utilization: Option<FnGetProcessUtilization>,
    get_fan_speed: Option<FnGetFanSpeed>,
    get_uuid: Option<FnGetDeviceString>,
    get_vbios_version: Option<FnGetDeviceString>,
    get_driver_version: Option<FnGetSystemString>,
    /// Optional (R2 W0 0d): ~20 ms power sample buffer; `None` on drivers without it.
    get_samples: Option<FnGetSamples>,
    /// Optional (R2 W0 0d): cumulative board energy in mJ since driver load.
    get_total_energy_consumption: Option<FnGetTotalEnergyConsumption>,
}

static SHARED_NVML: OnceLock<Option<Arc<NvmlSession>>> = OnceLock::new();

unsafe impl Send for NvmlSession {}
unsafe impl Sync for NvmlSession {}

fn is_gpu_lost_rc(rc: NvmlReturn) -> bool {
    rc == NVML_ERROR_GPU_IS_LOST || rc == NVML_ERROR_RESET_REQUIRED
}

impl NvmlSession {
    /// Returns the process-wide shared NVML singleton initialized once via `nvmlInit_v2`,
    /// eliminating repeated `nvmlInit_v2`/`nvmlShutdown` churn across threads and subsystems.
    pub fn shared() -> Option<Arc<Self>> {
        SHARED_NVML
            .get_or_init(|| Self::try_open().map(Arc::new))
            .clone()
    }

    /// Attempts to dynamically load NVML and initialize it via `nvmlInit_v2`.
    /// Returns `None` if NVML is unavailable on this host.
    pub fn try_open() -> Option<Self> {
        let lib = DynLib::open_nvml()?;
        unsafe {
            let init: FnNvmlInitV2 = lib.get_symbol(c"nvmlInit_v2")?;
            let shutdown: FnNvmlShutdown = lib.get_symbol(c"nvmlShutdown")?;
            let get_handle_by_pci_v2: FnGetHandleByPciBusIdV2 =
                lib.get_symbol(c"nvmlDeviceGetHandleByPciBusId_v2")?;

            let rc = init();
            if rc != NVML_SUCCESS {
                return None;
            }

            Some(Self {
                get_power_usage: lib.get_symbol(c"nvmlDeviceGetPowerUsage"),
                get_power_limit: lib.get_symbol(c"nvmlDeviceGetPowerManagementLimit"),
                get_default_power_limit: lib
                    .get_symbol(c"nvmlDeviceGetPowerManagementDefaultLimit"),
                get_power_limit_constraints: lib
                    .get_symbol(c"nvmlDeviceGetPowerManagementLimitConstraints"),
                set_power_limit: lib.get_symbol(c"nvmlDeviceSetPowerManagementLimit"),
                set_gpu_locked_clocks: lib.get_symbol(c"nvmlDeviceSetGpuLockedClocks"),
                reset_gpu_locked_clocks: lib.get_symbol(c"nvmlDeviceResetGpuLockedClocks"),
                set_mem_locked_clocks: lib.get_symbol(c"nvmlDeviceSetMemoryLockedClocks"),
                reset_mem_locked_clocks: lib.get_symbol(c"nvmlDeviceResetMemoryLockedClocks"),
                get_clock_offsets: lib.get_symbol(c"nvmlDeviceGetClockOffsets"),
                set_clock_offsets: lib.get_symbol(c"nvmlDeviceSetClockOffsets"),
                get_gpc_clk_vf_offset: lib.get_symbol(c"nvmlDeviceGetGpcClkVfOffset"),
                set_gpc_clk_vf_offset: lib.get_symbol(c"nvmlDeviceSetGpcClkVfOffset"),
                get_temperature: lib.get_symbol(c"nvmlDeviceGetTemperature"),
                get_clock_info: lib.get_symbol(c"nvmlDeviceGetClockInfo"),
                get_memory_info_v2: lib.get_symbol(c"nvmlDeviceGetMemoryInfo_v2"),
                get_memory_info_v1: lib.get_symbol(c"nvmlDeviceGetMemoryInfo"),
                get_display_active: lib.get_symbol(c"nvmlDeviceGetDisplayActive"),
                get_clocks_event_reasons: lib.get_symbol(c"nvmlDeviceGetCurrentClocksEventReasons"),
                get_clocks_throttle_reasons: lib
                    .get_symbol(c"nvmlDeviceGetCurrentClocksThrottleReasons"),
                get_total_ecc_errors: lib.get_symbol(c"nvmlDeviceGetTotalEccErrors"),
                get_graphics_procs_v2: lib.get_symbol(c"nvmlDeviceGetGraphicsRunningProcesses_v2"),
                get_compute_procs_v2: lib.get_symbol(c"nvmlDeviceGetComputeRunningProcesses_v2"),
                get_supported_memory_clocks: lib.get_symbol(c"nvmlDeviceGetSupportedMemoryClocks"),
                get_process_utilization: lib.get_symbol(c"nvmlDeviceGetProcessUtilization"),
                get_fan_speed: lib.get_symbol(c"nvmlDeviceGetFanSpeed"),
                get_uuid: lib.get_symbol(c"nvmlDeviceGetUUID"),
                get_vbios_version: lib.get_symbol(c"nvmlDeviceGetVbiosVersion"),
                get_driver_version: lib.get_symbol(c"nvmlSystemGetDriverVersion"),
                get_samples: lib.get_symbol(c"nvmlDeviceGetSamples"),
                get_total_energy_consumption: lib
                    .get_symbol(c"nvmlDeviceGetTotalEnergyConsumption"),
                shutdown,
                get_handle_by_pci_v2,
                _lib: lib,
            })
        }
    }

    /// Binds a CUDA GPU strictly via its PCI Bus ID (`nvmlDeviceGetHandleByPciBusId_v2`).
    pub fn device_by_pci_bus_id(&self, pci_bus_id: &str) -> Result<NvmlGpuHandle, u32> {
        let canonical = normalize_pci_bus_id(pci_bus_id);
        let candidates = [pci_bus_id.trim(), canonical.as_str()];
        let mut last_rc = NVML_SUCCESS;
        for cand in candidates {
            if cand.is_empty() {
                continue;
            }
            let Ok(c_str) = CString::new(cand) else {
                continue;
            };
            let mut raw: NvmlDevice = std::ptr::null_mut();
            let rc = unsafe { (self.get_handle_by_pci_v2)(c_str.as_ptr(), &mut raw) };
            if rc == NVML_SUCCESS && !raw.is_null() {
                return Ok(NvmlGpuHandle {
                    pci_bus_id: canonical.clone(),
                    raw,
                });
            }
            last_rc = rc;
        }
        Err(last_rc)
    }

    fn poll_processes_v2(
        fn_ptr: Option<FnGetRunningProcessesV2>,
        raw: NvmlDevice,
        gpu_lost: &mut bool,
    ) -> Vec<NvmlProcessEntry> {
        let Some(f) = fn_ptr else {
            return Vec::new();
        };
        let mut buf = vec![NvmlProcessInfoV2::default(); 64];
        let mut count = buf.len() as c_uint;
        let mut rc = unsafe { f(raw, &mut count, buf.as_mut_ptr()) };
        if rc == NVML_ERROR_INSUFFICIENT_SIZE && count > 0 {
            buf.resize(
                (count as usize).saturating_add(16),
                NvmlProcessInfoV2::default(),
            );
            count = buf.len() as c_uint;
            rc = unsafe { f(raw, &mut count, buf.as_mut_ptr()) };
        }
        if is_gpu_lost_rc(rc) {
            *gpu_lost = true;
            return Vec::new();
        }
        if rc != NVML_SUCCESS {
            return Vec::new();
        }
        let n = (count as usize).min(buf.len());
        buf[..n]
            .iter()
            .map(|p| NvmlProcessEntry {
                pid: p.pid,
                used_gpu_memory_bytes: p.used_gpu_memory,
            })
            .collect()
    }

    /// Fast-tier NVML poll (`1.0 s`; `0.5 s` near thermal limit): queries only `temp_c`,
    /// `power_w`, `sm_clock_mhz`, `throttle_reasons`, and `fan_pct`.
    pub fn poll_device_fast(&self, dev: &NvmlGpuHandle) -> NvmlFastSample {
        let mut gpu_lost = false;

        let power_w = self.get_power_usage.and_then(|f| {
            let mut mw: c_uint = 0;
            let rc = unsafe { f(dev.raw, &mut mw) };
            if is_gpu_lost_rc(rc) {
                gpu_lost = true;
            }
            (rc == NVML_SUCCESS).then(|| f64::from(mw) / 1000.0)
        });

        let temp_c = self.get_temperature.and_then(|f| {
            let mut tc: c_uint = 0;
            let rc = unsafe { f(dev.raw, NVML_TEMPERATURE_GPU, &mut tc) };
            if is_gpu_lost_rc(rc) {
                gpu_lost = true;
            }
            (rc == NVML_SUCCESS).then(|| f64::from(tc))
        });

        let sm_clock_mhz = self.get_clock_info.and_then(|f| {
            let mut mhz: c_uint = 0;
            let rc = unsafe { f(dev.raw, NVML_CLOCK_SM, &mut mhz) };
            if is_gpu_lost_rc(rc) {
                gpu_lost = true;
            }
            (rc == NVML_SUCCESS).then_some(mhz)
        });

        let throttle_reasons = self
            .get_clocks_event_reasons
            .or(self.get_clocks_throttle_reasons)
            .and_then(|f| {
                let mut mask: c_ulonglong = 0;
                let rc = unsafe { f(dev.raw, &mut mask) };
                if is_gpu_lost_rc(rc) {
                    gpu_lost = true;
                }
                (rc == NVML_SUCCESS).then_some(mask)
            });

        let fan_pct = self.get_fan_speed.and_then(|f| {
            let mut pct: c_uint = 0;
            let rc = unsafe { f(dev.raw, &mut pct) };
            if is_gpu_lost_rc(rc) {
                gpu_lost = true;
            }
            (rc == NVML_SUCCESS).then_some(pct)
        });

        NvmlFastSample {
            pci_bus_id: dev.pci_bus_id.clone(),
            gpu_lost,
            power_w,
            temp_c,
            sm_clock_mhz,
            throttle_reasons,
            fan_pct,
        }
    }

    /// Slow/conditional NVML poll (`4.0 s`): queries `mem_clock_mhz`, `nvmlMemory_v2`,
    /// `display_active`, uncorrected ECC count, and (ONLY when `query_processes == true`)
    /// `_v2` running graphics/compute process tables.
    pub fn poll_device_slow(&self, dev: &NvmlGpuHandle, query_processes: bool) -> NvmlSlowSample {
        let mut gpu_lost = false;

        let mem_clock_mhz = self.get_clock_info.and_then(|f| {
            let mut mhz: c_uint = 0;
            let rc = unsafe { f(dev.raw, NVML_CLOCK_MEM, &mut mhz) };
            if is_gpu_lost_rc(rc) {
                gpu_lost = true;
            }
            (rc == NVML_SUCCESS).then_some(mhz)
        });

        let (vram_total_bytes, vram_reserved_bytes, vram_free_bytes, vram_used_bytes) =
            if let Some(f) = self.get_memory_info_v2 {
                let mut mem = NvmlMemoryV2 {
                    version: NVML_MEMORY_V2_VERSION,
                    ..Default::default()
                };
                let rc = unsafe { f(dev.raw, &mut mem) };
                if is_gpu_lost_rc(rc) {
                    gpu_lost = true;
                }
                if rc == NVML_SUCCESS {
                    (
                        Some(mem.total),
                        Some(mem.reserved),
                        Some(mem.free),
                        Some(mem.used),
                    )
                } else {
                    (None, None, None, None)
                }
            } else if let Some(f) = self.get_memory_info_v1 {
                let mut mem = NvmlMemoryV1::default();
                let rc = unsafe { f(dev.raw, &mut mem) };
                if is_gpu_lost_rc(rc) {
                    gpu_lost = true;
                }
                if rc == NVML_SUCCESS {
                    (Some(mem.total), None, Some(mem.free), Some(mem.used))
                } else {
                    (None, None, None, None)
                }
            } else {
                (None, None, None, None)
            };

        let display_active = self.get_display_active.and_then(|f| {
            let mut state: c_uint = 0;
            let rc = unsafe { f(dev.raw, &mut state) };
            if is_gpu_lost_rc(rc) {
                gpu_lost = true;
            }
            (rc == NVML_SUCCESS).then_some(state == NVML_FEATURE_ENABLED)
        });

        let ecc_uncorrected = self.get_total_ecc_errors.and_then(|f| {
            let mut cnt: c_ulonglong = 0;
            let rc = unsafe {
                f(
                    dev.raw,
                    NVML_MEMORY_ERROR_TYPE_UNCORRECTED,
                    NVML_VOLATILE_ECC,
                    &mut cnt,
                )
            };
            if is_gpu_lost_rc(rc) {
                gpu_lost = true;
            }
            (rc == NVML_SUCCESS).then_some(cnt)
        });

        let (graphics_processes, compute_processes) = if query_processes {
            (
                Self::poll_processes_v2(self.get_graphics_procs_v2, dev.raw, &mut gpu_lost),
                Self::poll_processes_v2(self.get_compute_procs_v2, dev.raw, &mut gpu_lost),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        NvmlSlowSample {
            gpu_lost,
            mem_clock_mhz,
            vram_total_bytes,
            vram_reserved_bytes,
            vram_free_bytes,
            vram_used_bytes,
            display_active,
            ecc_uncorrected,
            graphics_processes,
            compute_processes,
        }
    }

    /// Polls fast and slow NVML telemetry fields for one GPU, skipping process tables on
    /// headless GPUs unless requested via `poll_device_slow(_, true)`.
    pub fn poll_device(&self, dev: &NvmlGpuHandle) -> NvmlDeviceSample {
        let fast = self.poll_device_fast(dev);
        let slow = self.poll_device_slow(dev, false);
        NvmlDeviceSample {
            pci_bus_id: fast.pci_bus_id,
            gpu_lost: fast.gpu_lost || slow.gpu_lost,
            power_w: fast.power_w,
            temp_c: fast.temp_c,
            sm_clock_mhz: fast.sm_clock_mhz,
            mem_clock_mhz: slow.mem_clock_mhz,
            fan_pct: fast.fan_pct,
            vram_total_bytes: slow.vram_total_bytes,
            vram_reserved_bytes: slow.vram_reserved_bytes,
            vram_free_bytes: slow.vram_free_bytes,
            vram_used_bytes: slow.vram_used_bytes,
            display_active: slow.display_active,
            throttle_reasons: fast.throttle_reasons,
            ecc_uncorrected: slow.ecc_uncorrected,
            graphics_processes: slow.graphics_processes,
            compute_processes: slow.compute_processes,
        }
    }

    /// Cumulative board energy in millijoules since the driver loaded
    /// (`nvmlDeviceGetTotalEnergyConsumption`). `None` if unsupported or on any error.
    pub fn total_energy_mj(&self, dev: &NvmlGpuHandle) -> Option<u64> {
        let f = self.get_total_energy_consumption?;
        let mut mj: c_ulonglong = 0;
        let rc = unsafe { f(dev.raw, &mut mj) };
        (rc == NVML_SUCCESS).then_some(mj)
    }

    /// Drains the driver's power sample buffer (`nvmlDeviceGetSamples`,
    /// `NVML_TOTAL_POWER_SAMPLES`, ~20 ms resolution) for samples newer than
    /// `last_seen_time_stamp_us`. `None` if the entry point is missing or the call fails
    /// (including `NVML_ERROR_NOT_FOUND` when no new sample exists yet).
    pub fn power_samples_since(
        &self,
        dev: &NvmlGpuHandle,
        last_seen_time_stamp_us: u64,
    ) -> Option<Vec<NvmlPowerSample>> {
        let f = self.get_samples?;
        let mut value_type: c_uint = 0;
        let mut count: c_uint = 0;
        // First call with a null buffer returns the required count.
        let rc = unsafe {
            f(
                dev.raw,
                NVML_TOTAL_POWER_SAMPLES,
                last_seen_time_stamp_us,
                &mut value_type,
                &mut count,
                std::ptr::null_mut(),
            )
        };
        if rc != NVML_SUCCESS || count == 0 {
            return None;
        }
        let zero = NvmlSampleRaw {
            time_stamp: 0,
            value: 0,
        };
        let mut buf = vec![zero; count as usize];
        let rc = unsafe {
            f(
                dev.raw,
                NVML_TOTAL_POWER_SAMPLES,
                last_seen_time_stamp_us,
                &mut value_type,
                &mut count,
                buf.as_mut_ptr(),
            )
        };
        if rc != NVML_SUCCESS {
            return None;
        }
        buf.truncate(count as usize);
        Some(
            buf.iter()
                .filter(|s| s.time_stamp > last_seen_time_stamp_us)
                .filter_map(|s| {
                    decode_power_sample_mw(value_type, s.value).map(|mw| NvmlPowerSample {
                        time_stamp_us: s.time_stamp,
                        power_w: mw / 1000.0,
                    })
                })
                .collect(),
        )
    }

    #[allow(dead_code)]
    pub fn get_power_limit_mw(&self, dev: &NvmlGpuHandle) -> Result<u32, u32> {
        let f = self.get_power_limit.ok_or(NVML_ERROR_NOT_SUPPORTED)?;
        let mut mw: c_uint = 0;
        let rc = unsafe { f(dev.raw, &mut mw) };
        if rc == NVML_SUCCESS { Ok(mw) } else { Err(rc) }
    }

    #[allow(dead_code)]
    pub fn get_default_power_limit_mw(&self, dev: &NvmlGpuHandle) -> Result<u32, u32> {
        let f = self
            .get_default_power_limit
            .ok_or(NVML_ERROR_NOT_SUPPORTED)?;
        let mut mw: c_uint = 0;
        let rc = unsafe { f(dev.raw, &mut mw) };
        if rc == NVML_SUCCESS { Ok(mw) } else { Err(rc) }
    }

    #[allow(dead_code)]
    pub fn get_power_limit_constraints_mw(&self, dev: &NvmlGpuHandle) -> Result<(u32, u32), u32> {
        let f = self
            .get_power_limit_constraints
            .ok_or(NVML_ERROR_NOT_SUPPORTED)?;
        let mut min_mw: c_uint = 0;
        let mut max_mw: c_uint = 0;
        let rc = unsafe { f(dev.raw, &mut min_mw, &mut max_mw) };
        if rc == NVML_SUCCESS {
            Ok((min_mw, max_mw))
        } else {
            Err(rc)
        }
    }

    #[allow(dead_code)]
    pub fn set_power_limit_mw(&self, dev: &NvmlGpuHandle, limit_mw: u32) -> Result<(), u32> {
        let f = self.set_power_limit.ok_or(NVML_ERROR_NOT_SUPPORTED)?;
        let rc = unsafe { f(dev.raw, limit_mw as c_uint) };
        if rc == NVML_SUCCESS { Ok(()) } else { Err(rc) }
    }

    #[allow(dead_code)]
    pub fn set_gpu_locked_clocks(
        &self,
        dev: &NvmlGpuHandle,
        min_mhz: u32,
        max_mhz: u32,
    ) -> Result<(), u32> {
        let f = self.set_gpu_locked_clocks.ok_or(NVML_ERROR_NOT_SUPPORTED)?;
        let rc = unsafe { f(dev.raw, min_mhz as c_uint, max_mhz as c_uint) };
        if rc == NVML_SUCCESS { Ok(()) } else { Err(rc) }
    }

    #[allow(dead_code)]
    pub fn reset_gpu_locked_clocks(&self, dev: &NvmlGpuHandle) -> Result<(), u32> {
        let f = self
            .reset_gpu_locked_clocks
            .ok_or(NVML_ERROR_NOT_SUPPORTED)?;
        let rc = unsafe { f(dev.raw) };
        if rc == NVML_SUCCESS { Ok(()) } else { Err(rc) }
    }

    #[allow(dead_code)]
    pub fn set_mem_locked_clocks(
        &self,
        dev: &NvmlGpuHandle,
        min_mhz: u32,
        max_mhz: u32,
    ) -> Result<(), u32> {
        let f = self.set_mem_locked_clocks.ok_or(NVML_ERROR_NOT_SUPPORTED)?;
        let rc = unsafe { f(dev.raw, min_mhz as c_uint, max_mhz as c_uint) };
        if rc == NVML_SUCCESS { Ok(()) } else { Err(rc) }
    }

    #[allow(dead_code)]
    pub fn reset_mem_locked_clocks(&self, dev: &NvmlGpuHandle) -> Result<(), u32> {
        let f = self
            .reset_mem_locked_clocks
            .ok_or(NVML_ERROR_NOT_SUPPORTED)?;
        let rc = unsafe { f(dev.raw) };
        if rc == NVML_SUCCESS { Ok(()) } else { Err(rc) }
    }

    #[allow(dead_code)]
    pub fn get_core_clock_offset_mhz(&self, dev: &NvmlGpuHandle) -> Result<i32, u32> {
        if let Some(f) = self.get_clock_offsets {
            let mut info = NvmlClockOffsetV1 {
                version: NVML_CLOCK_OFFSET_V1_VERSION,
                clock_type: NVML_CLOCK_GRAPHICS,
                pstate: NVML_PSTATE_0,
                ..Default::default()
            };
            let rc = unsafe { f(dev.raw, &mut info) };
            if rc == NVML_SUCCESS {
                return Ok(info.clock_offset_mhz);
            }
        }
        if let Some(f) = self.get_gpc_clk_vf_offset {
            let mut off: c_int = 0;
            let rc = unsafe { f(dev.raw, &mut off) };
            if rc == NVML_SUCCESS {
                return Ok(off);
            }
            return Err(rc);
        }
        Err(NVML_ERROR_NOT_SUPPORTED)
    }

    #[allow(dead_code)]
    pub fn set_core_clock_offset_mhz(
        &self,
        dev: &NvmlGpuHandle,
        offset_mhz: i32,
    ) -> Result<(), u32> {
        let primary = self.set_clock_offsets.map(|f| {
            let mut info = NvmlClockOffsetV1 {
                version: NVML_CLOCK_OFFSET_V1_VERSION,
                clock_type: NVML_CLOCK_GRAPHICS,
                pstate: NVML_PSTATE_0,
                clock_offset_mhz: offset_mhz as c_int,
                ..Default::default()
            };
            unsafe { f(dev.raw, &mut info) }
        });
        if primary == Some(NVML_SUCCESS) {
            return Ok(());
        }
        let fallback = self
            .set_gpc_clk_vf_offset
            .map(|f| unsafe { f(dev.raw, offset_mhz as c_int) });
        combine_offset_rcs(primary, fallback)
    }

    /// Queries the full list of NVML-supported memory clock states (MHz) using the
    /// two-call `NVML_ERROR_INSUFFICIENT_SIZE` pattern.
    #[allow(dead_code)]
    pub fn supported_memory_clocks(&self, dev: &NvmlGpuHandle) -> Option<Vec<u32>> {
        let f = self.get_supported_memory_clocks?;
        let mut buf = vec![0u32; 32];
        let mut count = buf.len() as c_uint;
        let mut rc = unsafe { f(dev.raw, &mut count, buf.as_mut_ptr()) };
        if rc == NVML_ERROR_INSUFFICIENT_SIZE && count > 0 {
            buf.resize(count as usize, 0);
            rc = unsafe { f(dev.raw, &mut count, buf.as_mut_ptr()) };
        }
        if rc != NVML_SUCCESS {
            return None;
        }
        let n = (count as usize).min(buf.len());
        buf.truncate(n);
        Some(buf)
    }

    /// Queries the driver-enforced `(min, max)` core clock V/f offset range in MHz when
    /// `nvmlDeviceGetClockOffsets` is supported.
    pub fn get_core_clock_offset_range_mhz(&self, dev: &NvmlGpuHandle) -> Option<(i32, i32)> {
        let f = self.get_clock_offsets?;
        let mut info = NvmlClockOffsetV1 {
            version: NVML_CLOCK_OFFSET_V1_VERSION,
            clock_type: NVML_CLOCK_GRAPHICS,
            pstate: NVML_PSTATE_0,
            ..Default::default()
        };
        let rc = unsafe { f(dev.raw, &mut info) };
        if rc == NVML_SUCCESS && info.max_clock_offset_mhz >= info.min_clock_offset_mhz {
            Some((info.min_clock_offset_mhz, info.max_clock_offset_mhz))
        } else {
            None
        }
    }

    pub fn get_uuid(&self, dev: &NvmlGpuHandle) -> Option<String> {
        let f = self.get_uuid?;
        let mut buf = [0 as c_char; 96];
        let rc = unsafe { f(dev.raw, buf.as_mut_ptr(), buf.len() as c_uint) };
        if rc != NVML_SUCCESS {
            return None;
        }
        buf[buf.len() - 1] = 0;
        let s = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .trim()
            .to_string();
        (!s.is_empty()).then_some(s)
    }

    pub fn get_vbios_version(&self, dev: &NvmlGpuHandle) -> Option<String> {
        let f = self.get_vbios_version?;
        let mut buf = [0 as c_char; 64];
        let rc = unsafe { f(dev.raw, buf.as_mut_ptr(), buf.len() as c_uint) };
        if rc != NVML_SUCCESS {
            return None;
        }
        buf[buf.len() - 1] = 0;
        let s = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .trim()
            .to_string();
        (!s.is_empty()).then_some(s)
    }

    pub fn get_driver_version(&self) -> Option<String> {
        let f = self.get_driver_version?;
        let mut buf = [0 as c_char; 80];
        let rc = unsafe { f(buf.as_mut_ptr(), buf.len() as c_uint) };
        if rc != NVML_SUCCESS {
            return None;
        }
        buf[buf.len() - 1] = 0;
        let s = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .trim()
            .to_string();
        (!s.is_empty()).then_some(s)
    }

    /// Selects the lowest supported memory clock `>= 4000 MHz` (above the P5 810 MHz XBAR cliff,
    /// typically `7001 MHz` P3 on GDDR7 Blackwell GPUs).
    pub fn select_p3_mem_clock_mhz(clocks: &[u32]) -> Option<u32> {
        clocks.iter().copied().filter(|&mhz| mhz >= 4000).min()
    }

    /// Selects a safe `(P1 unlocked native compute, P3 mid-tier L2/XBAR)` memory P-state pair:
    /// - Hard-bans `< 2,500 MHz` (permanently excluding `P5 810 MHz` and `P8 405 MHz`).
    /// - Uses unlocked native compute clock for `P1` (recording `max_mem_mhz`).
    /// - Picks the supported clock in `[4_500..=8_500] MHz` closest to `0.5 * max_mem_mhz` for `P3`.
    /// - Fail-closed: sets `p3_mem_mhz = None` whenever `display_active != Some(false)`.
    pub fn select_mem_pstate_pair(
        clocks: &[u32],
        display_active: Option<bool>,
    ) -> Option<MemPstatePair> {
        let safe_clocks: Vec<u32> = clocks.iter().copied().filter(|&mhz| mhz >= 2500).collect();
        let max_mem_mhz = safe_clocks.iter().copied().max()?;
        let p3_mem_mhz = if matches!(display_active, Some(false)) {
            let half = f64::from(max_mem_mhz) * 0.5;
            safe_clocks
                .iter()
                .copied()
                .filter(|&mhz| (4500..=8500).contains(&mhz))
                .min_by(|&a, &b| {
                    let da = (f64::from(a) - half).abs();
                    let db = (f64::from(b) - half).abs();
                    da.total_cmp(&db).then_with(|| a.cmp(&b))
                })
        } else {
            None
        };
        Some(MemPstatePair {
            max_mem_mhz,
            p3_mem_mhz,
            p1_unlocked: true,
        })
    }

    /// Dynamically discovers the safe `(P1 unlocked, P3 mid-tier)` memory P-state pair for `dev`.
    pub fn discover_mem_pstate_pair(
        &self,
        dev: &NvmlGpuHandle,
        display_active: Option<bool>,
    ) -> Option<MemPstatePair> {
        let clocks = self.supported_memory_clocks(dev)?;
        Self::select_mem_pstate_pair(&clocks, display_active)
    }

    /// Dynamically discovers the lowest safe P3 memory clock (`>= 4000 MHz`) for `dev`.
    #[allow(dead_code)]
    pub fn discover_p3_mem_clock_mhz(&self, dev: &NvmlGpuHandle) -> Option<u32> {
        let clocks = self.supported_memory_clocks(dev)?;
        Self::select_p3_mem_clock_mhz(&clocks)
    }

    /// Computes max `(sm_util, enc_util, dec_util)` across non-self PIDs from NVML process
    /// utilization samples, advancing `*last_seen_ts` monotonically.
    pub fn compute_external_max_util(
        samples: &[NvmlProcessUtilizationSample],
        own_pid: u32,
        last_seen_ts: &mut u64,
    ) -> u32 {
        let mut max_ts = *last_seen_ts;
        let mut max_util = 0u32;
        for s in samples {
            if s.time_stamp > max_ts {
                max_ts = s.time_stamp;
            }
            if s.pid == 0 || s.pid == own_pid {
                continue;
            }
            // Guard against NVML sentinel values (> 100) for unsupported engines.
            let sm = if s.sm_util <= 100 { s.sm_util } else { 0 };
            let enc = if s.enc_util <= 100 { s.enc_util } else { 0 };
            let dec = if s.dec_util <= 100 { s.dec_util } else { 0 };
            max_util = max_util.max(sm).max(enc).max(dec);
        }
        *last_seen_ts = max_ts;
        max_util
    }

    /// Queries per-process GPU utilization since `*last_seen_ts` and returns the max
    /// `(sm_util, enc_util, dec_util)` across all non-self PIDs.
    ///
    /// Treats `NVML_ERROR_NOT_FOUND` (code 6) as idle (`Some(0)`), NOT an error.
    pub fn external_process_max_util(
        &self,
        dev: &NvmlGpuHandle,
        own_pid: u32,
        last_seen_ts: &mut u64,
    ) -> Option<u32> {
        let f = self.get_process_utilization?;
        let mut buf = vec![NvmlProcessUtilizationSample::default(); 64];
        let mut count = buf.len() as c_uint;
        let mut rc = unsafe { f(dev.raw, buf.as_mut_ptr(), &mut count, *last_seen_ts) };
        if rc == NVML_ERROR_INSUFFICIENT_SIZE && count > 0 {
            buf.resize(
                (count as usize).saturating_add(16),
                NvmlProcessUtilizationSample::default(),
            );
            count = buf.len() as c_uint;
            rc = unsafe { f(dev.raw, buf.as_mut_ptr(), &mut count, *last_seen_ts) };
        }
        if rc == NVML_ERROR_NOT_FOUND {
            return Some(0);
        }
        if rc != NVML_SUCCESS {
            return None;
        }
        let n = (count as usize).min(buf.len());
        Some(Self::compute_external_max_util(
            &buf[..n],
            own_pid,
            last_seen_ts,
        ))
    }
}

/// Resolves the OS process executable name (`comm`) for a running PID to support
/// NVML `--auto-yield` compositor allowlisting without shelling out.
pub fn process_name_for_pid(pid: u32) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(comm) = std::fs::read_to_string(format!("/proc/{pid}/comm")) {
            let trimmed = comm.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        if let Ok(cmdline) = std::fs::read(format!("/proc/{pid}/cmdline")) {
            let first = cmdline.split(|&b| b == 0).next().unwrap_or(&[]);
            if !first.is_empty() {
                let s = String::from_utf8_lossy(first);
                let base = std::path::Path::new(s.as_ref())
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(s.as_ref());
                if !base.is_empty() {
                    return Some(base.to_string());
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

impl Drop for NvmlSession {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.shutdown)();
        }
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn nvml_sample_abi_and_power_value_decoding() {
        assert_eq!(size_of::<NvmlSampleRaw>(), 16);
        assert_eq!(
            decode_power_sample_mw(NVML_VALUE_TYPE_UNSIGNED_INT, 555_400),
            Some(555_400.0)
        );
        assert_eq!(
            decode_power_sample_mw(NVML_VALUE_TYPE_DOUBLE, 431_250.5f64.to_bits()),
            Some(431_250.5)
        );
        assert_eq!(
            decode_power_sample_mw(NVML_VALUE_TYPE_UNSIGNED_LONG_LONG, 342_200),
            Some(342_200.0)
        );
        assert_eq!(
            decode_power_sample_mw(NVML_VALUE_TYPE_UNSIGNED_INT, 0),
            None
        );
        // `unsigned long`: only the bytes NVML writes on this platform are read.
        let dirty_upper = (0xDEAD_BEEFu64 << 32) | 342_200;
        let expected = if size_of::<std::ffi::c_ulong>() == 4 {
            342_200.0
        } else {
            dirty_upper as f64
        };
        assert_eq!(
            decode_power_sample_mw(NVML_VALUE_TYPE_UNSIGNED_LONG, dirty_upper),
            Some(expected)
        );
        assert_eq!(decode_power_sample_mw(5, 1), None);
        assert_eq!(NVML_CLOCKS_EVENT_REASON_KNOWN_MASK, 0x1FF);
    }

    use super::*;

    #[test]
    fn normalize_pci_bus_id_handles_4_and_8_digit_domains() {
        assert_eq!(normalize_pci_bus_id("0000:01:00.0"), "00000000:01:00.0");
        assert_eq!(normalize_pci_bus_id("00000000:01:00.0"), "00000000:01:00.0");
        assert_eq!(normalize_pci_bus_id("0000:AB:0C.1"), "00000000:ab:0c.1");
        assert_eq!(normalize_pci_bus_id(" 0001:02:00.0 "), "00000001:02:00.0");
    }

    #[test]
    fn nvml_abi_struct_sizes_match_nvidia_headers() {
        assert_eq!(size_of::<NvmlMemoryV2>(), 40);
        assert_eq!(NVML_MEMORY_V2_VERSION, (2u32 << 24) | 40u32);
        assert_eq!(size_of::<NvmlProcessInfoV2>(), 24);
        assert_eq!(size_of::<NvmlClockOffsetV1>(), 24);
        assert_eq!(NVML_CLOCK_OFFSET_V1_VERSION, (1u32 << 24) | 24u32);
        assert_eq!(size_of::<NvmlProcessUtilizationSample>(), 32);
    }

    #[test]
    fn p3_mem_clock_discovery_skips_p5_cliff_and_picks_lowest_above_4000() {
        assert_eq!(
            NvmlSession::select_p3_mem_clock_mhz(&[14001, 7001, 5001, 810, 405]),
            Some(5001)
        );
        assert_eq!(
            NvmlSession::select_p3_mem_clock_mhz(&[14001, 7001, 810, 405]),
            Some(7001)
        );
        assert_eq!(NvmlSession::select_p3_mem_clock_mhz(&[810, 405]), None);
    }

    #[test]
    fn mem_pstate_pair_bans_p5_picks_half_max_p3_and_fails_closed_on_display() {
        // RTX 5090 (28 Gbps): closest to 7000.5 MHz in [4500..=8500] is 7001 MHz.
        assert_eq!(
            NvmlSession::select_mem_pstate_pair(&[14001, 7001, 5001, 810, 405], Some(false)),
            Some(MemPstatePair {
                max_mem_mhz: 14001,
                p3_mem_mhz: Some(7001),
                p1_unlocked: true,
            })
        );
        // RTX 5080 (30 Gbps): closest to 7500.5 MHz is 7501 MHz.
        assert_eq!(
            NvmlSession::select_mem_pstate_pair(&[15001, 7501, 7001, 810, 405], Some(false)),
            Some(MemPstatePair {
                max_mem_mhz: 15001,
                p3_mem_mhz: Some(7501),
                p1_unlocked: true,
            })
        );
        // Display active or unknown -> fail-closed P3 = None, P1 unlocked still allowed.
        assert_eq!(
            NvmlSession::select_mem_pstate_pair(&[14001, 7001, 810], Some(true)),
            Some(MemPstatePair {
                max_mem_mhz: 14001,
                p3_mem_mhz: None,
                p1_unlocked: true,
            })
        );
        assert_eq!(
            NvmlSession::select_mem_pstate_pair(&[14001, 7001, 810], None),
            Some(MemPstatePair {
                max_mem_mhz: 14001,
                p3_mem_mhz: None,
                p1_unlocked: true,
            })
        );
        // P5/P8-only clocks (< 2500 MHz) rejected completely.
        assert_eq!(
            NvmlSession::select_mem_pstate_pair(&[810, 405], Some(false)),
            None
        );
    }

    #[test]
    fn external_process_max_util_ignores_own_pid_and_sentinels_and_advances_ts() {
        let samples = [
            NvmlProcessUtilizationSample {
                pid: 4242,
                time_stamp: 1000,
                sm_util: 99,
                mem_util: 80,
                enc_util: 0,
                dec_util: 0,
            },
            NvmlProcessUtilizationSample {
                pid: 9001,
                time_stamp: 1200,
                sm_util: 14,
                mem_util: 50,
                enc_util: 28,
                dec_util: u32::MAX,
            },
            NvmlProcessUtilizationSample {
                pid: 9002,
                time_stamp: 1500,
                sm_util: 6,
                mem_util: 10,
                enc_util: 0,
                dec_util: 33,
            },
        ];
        let mut last_ts = 500u64;
        let max_u = NvmlSession::compute_external_max_util(&samples, 4242, &mut last_ts);
        assert_eq!(max_u, 33);
        assert_eq!(last_ts, 1500);
    }

    #[test]
    fn process_name_for_own_pid_resolves_on_linux() {
        #[cfg(target_os = "linux")]
        {
            let name = process_name_for_pid(std::process::id());
            assert!(name.as_deref().is_some_and(|n| !n.is_empty()));
        }
    }

    #[test]
    fn split_cadence_skips_process_queries_on_headless_or_auto_yield_off() {
        assert!(!should_query_nvml_processes(Some(false), false));
        assert!(!should_query_nvml_processes(Some(false), true));
        assert!(!should_query_nvml_processes(Some(true), false));
        assert!(!should_query_nvml_processes(None, false));
        assert!(should_query_nvml_processes(Some(true), true));
        assert!(should_query_nvml_processes(None, true));
    }

    #[test]
    fn nvml_runtime_polls_live_gpu_by_pci_bus_id_with_zero_vram() {
        let Some(nvml) = NvmlSession::shared() else {
            return;
        };
        let nvml2 = NvmlSession::shared().expect("shared singleton returns same instance");
        assert!(Arc::ptr_eq(&nvml, &nvml2));
        // Discover GPU 0 PCI Bus ID cleanly without creating a CUDA context (0 B VRAM).
        let smi_samples = crate::telemetry::poll_nvidia_smi_stats();
        let Some(first) = smi_samples.first() else {
            return;
        };
        let handle = nvml
            .device_by_pci_bus_id(&first.pci_bus_id)
            .expect("bind live GPU by PCI Bus ID via nvmlDeviceGetHandleByPciBusId_v2");
        let sample = nvml.poll_device(&handle);
        assert_eq!(handle.pci_bus_id(), sample.pci_bus_id);
        assert!(!sample.gpu_lost);
        assert!(sample.temp_c.is_some(), "expected live NVML temperature");
        assert!(sample.power_w.is_some(), "expected live NVML power_w");
        assert!(sample.sm_clock_mhz.is_some(), "expected live NVML SM clock");
        assert!(
            sample.vram_total_bytes.unwrap_or(0) > 0,
            "expected live nvmlMemory_v2 total"
        );
        assert!(
            sample.display_active.is_some(),
            "expected live display_active"
        );
        // Exercise _v2 process arrays via slow poll explicitly.
        let slow = nvml.poll_device_slow(&handle, true);
        let _ = (
            slow.vram_reserved_bytes,
            slow.graphics_processes.len(),
            slow.compute_processes.len(),
        );
    }
}
