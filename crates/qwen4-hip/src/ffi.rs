#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::path::{Path, PathBuf};

use libloading::Library;
use thiserror::Error;

pub type hipError_t = c_int;
pub type hipDevice_t = c_int;
pub type hipStream_t = *mut c_void;
pub type hipEvent_t = *mut c_void;
pub type hipModule_t = *mut c_void;
pub type hipFunction_t = *mut c_void;
pub type hipGraph_t = *mut c_void;
pub type hipGraphExec_t = *mut c_void;
pub type hipGraphNode_t = *mut c_void;

pub const HIP_SUCCESS: hipError_t = 0;

// Verified against ROCm 7.2 hip_runtime_api.h via clang++
pub const HIP_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY: c_int = 3;
pub const HIP_DEVICE_ATTRIBUTE_CLOCK_RATE: c_int = 5;
pub const HIP_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH: c_int = 10;
pub const HIP_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 16;
pub const HIP_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 19;
pub const HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 23;
pub const HIP_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 60;
pub const HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 61;
pub const HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 63;
pub const HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 74;
pub const HIP_DEVICE_ATTRIBUTE_WARP_SIZE: c_int = 87;

// Verified against ROCm 7.2 driver_types.h
pub const HIP_MEMCPY_HOST_TO_HOST: c_int = 0;
pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const HIP_MEMCPY_DEFAULT: c_int = 4;

// Verified against ROCm 7.2 hip_runtime_api.h
pub const HIP_HOST_MALLOC_DEFAULT: c_uint = 0x0;
pub const HIP_HOST_MALLOC_PORTABLE: c_uint = 0x1;
pub const HIP_HOST_MALLOC_MAPPED: c_uint = 0x2;
pub const HIP_HOST_MALLOC_WRITE_COMBINED: c_uint = 0x4;
pub const HIP_HOST_MALLOC_COHERENT: c_uint = 0x4000_0000;
pub const HIP_HOST_MALLOC_NON_COHERENT: c_uint = 0x8000_0000;

pub const HIP_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const HIP_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

#[derive(Debug, Error)]
pub enum HipError {
    #[error("Failed to load amdhip64 DLL: {0}")]
    LibraryLoad(String),
    #[error("Missing HIP symbol `{0}`: {1}")]
    SymbolLoad(&'static str, String),
    #[error("HIP API `{api}` failed with code {code}: {message}")]
    Api {
        api: &'static str,
        code: hipError_t,
        message: String,
    },
}

pub type Result<T> = std::result::Result<T, HipError>;

macro_rules! load_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        let sym = $lib
            .get::<$ty>(concat!($name, "\0").as_bytes())
            .map_err(|e| HipError::SymbolLoad($name, e.to_string()))?;
        *sym
    }};
}

pub struct HipApi {
    _lib: Library,
    pub loaded_path: String,

    pub hipGetDeviceCount: unsafe extern "C" fn(*mut c_int) -> hipError_t,
    pub hipSetDevice: unsafe extern "C" fn(c_int) -> hipError_t,
    pub hipDeviceGet: unsafe extern "C" fn(*mut hipDevice_t, c_int) -> hipError_t,
    pub hipDeviceGetName: unsafe extern "C" fn(*mut c_char, c_int, hipDevice_t) -> hipError_t,
    pub hipDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> hipError_t,
    pub hipMemGetInfo: unsafe extern "C" fn(*mut usize, *mut usize) -> hipError_t,
    pub hipDeviceSynchronize: unsafe extern "C" fn() -> hipError_t,
    pub hipGetErrorString: unsafe extern "C" fn(hipError_t) -> *const c_char,

    pub hipMalloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> hipError_t,
    pub hipFree: unsafe extern "C" fn(*mut c_void) -> hipError_t,
    pub hipHostMalloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> hipError_t,
    pub hipHostFree: unsafe extern "C" fn(*mut c_void) -> hipError_t,
    pub hipHostGetDevicePointer:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, c_uint) -> hipError_t,
    pub hipMemcpy:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> hipError_t,
    pub hipMemcpyAsync:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, hipStream_t) -> hipError_t,
    pub hipMemset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> hipError_t,
    pub hipMemsetAsync:
        unsafe extern "C" fn(*mut c_void, c_int, usize, hipStream_t) -> hipError_t,

    pub hipStreamCreate: unsafe extern "C" fn(*mut hipStream_t) -> hipError_t,
    pub hipStreamDestroy: unsafe extern "C" fn(hipStream_t) -> hipError_t,
    pub hipStreamSynchronize: unsafe extern "C" fn(hipStream_t) -> hipError_t,

    pub hipEventCreate: unsafe extern "C" fn(*mut hipEvent_t) -> hipError_t,
    pub hipEventDestroy: unsafe extern "C" fn(hipEvent_t) -> hipError_t,
    pub hipEventRecord: unsafe extern "C" fn(hipEvent_t, hipStream_t) -> hipError_t,
    pub hipEventSynchronize: unsafe extern "C" fn(hipEvent_t) -> hipError_t,
    pub hipEventElapsedTime: unsafe extern "C" fn(*mut f32, hipEvent_t, hipEvent_t) -> hipError_t,

    pub hipModuleLoadData: unsafe extern "C" fn(*mut hipModule_t, *const c_void) -> hipError_t,
    pub hipModuleUnload: unsafe extern "C" fn(hipModule_t) -> hipError_t,
    pub hipModuleGetFunction:
        unsafe extern "C" fn(*mut hipFunction_t, hipModule_t, *const c_char) -> hipError_t,
    pub hipModuleLaunchKernel: unsafe extern "C" fn(
        hipFunction_t,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        hipStream_t,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> hipError_t,

    pub hipStreamBeginCapture: unsafe extern "C" fn(hipStream_t, c_int) -> hipError_t,
    pub hipStreamEndCapture: unsafe extern "C" fn(hipStream_t, *mut hipGraph_t) -> hipError_t,
    pub hipGraphInstantiate: unsafe extern "C" fn(
        *mut hipGraphExec_t,
        hipGraph_t,
        *mut hipGraphNode_t,
        *mut c_char,
        usize,
    ) -> hipError_t,
    pub hipGraphLaunch: unsafe extern "C" fn(hipGraphExec_t, hipStream_t) -> hipError_t,
    pub hipGraphExecDestroy: unsafe extern "C" fn(hipGraphExec_t) -> hipError_t,
    pub hipGraphDestroy: unsafe extern "C" fn(hipGraph_t) -> hipError_t,
}

fn candidate_dll_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(hip_path) = std::env::var("HIP_PATH") {
        let bin = Path::new(&hip_path).join("bin");
        paths.push(bin.join("amdhip64_7.dll"));
        paths.push(bin.join("amdhip64.dll"));
        paths.push(bin.join("amdhip64_6.dll"));
    }
    paths.push(PathBuf::from(r"C:\Program Files\AMD\ROCm\7.2\bin\amdhip64_7.dll"));
    paths.push(PathBuf::from("amdhip64_7.dll"));
    paths.push(PathBuf::from("amdhip64.dll"));
    paths.push(PathBuf::from("amdhip64_6.dll"));
    paths
}

impl HipApi {
    pub fn load() -> Result<Self> {
        let mut errors = Vec::new();
        for path in candidate_dll_paths() {
            match unsafe { Library::new(&path) } {
                Ok(lib) => {
                    let loaded_path = path.display().to_string();
                    unsafe {
                        return Ok(Self {
                            hipGetDeviceCount: load_sym!(lib, "hipGetDeviceCount", _),
                            hipSetDevice: load_sym!(lib, "hipSetDevice", _),
                            hipDeviceGet: load_sym!(lib, "hipDeviceGet", _),
                            hipDeviceGetName: load_sym!(lib, "hipDeviceGetName", _),
                            hipDeviceGetAttribute: load_sym!(lib, "hipDeviceGetAttribute", _),
                            hipMemGetInfo: load_sym!(lib, "hipMemGetInfo", _),
                            hipDeviceSynchronize: load_sym!(lib, "hipDeviceSynchronize", _),
                            hipGetErrorString: load_sym!(lib, "hipGetErrorString", _),
                            hipMalloc: load_sym!(lib, "hipMalloc", _),
                            hipFree: load_sym!(lib, "hipFree", _),
                            hipHostMalloc: load_sym!(lib, "hipHostMalloc", _),
                            hipHostFree: load_sym!(lib, "hipHostFree", _),
                            hipHostGetDevicePointer: load_sym!(lib, "hipHostGetDevicePointer", _),
                            hipMemcpy: load_sym!(lib, "hipMemcpy", _),
                            hipMemcpyAsync: load_sym!(lib, "hipMemcpyAsync", _),
                            hipMemset: load_sym!(lib, "hipMemset", _),
                            hipMemsetAsync: load_sym!(lib, "hipMemsetAsync", _),
                            hipStreamCreate: load_sym!(lib, "hipStreamCreate", _),
                            hipStreamDestroy: load_sym!(lib, "hipStreamDestroy", _),
                            hipStreamSynchronize: load_sym!(lib, "hipStreamSynchronize", _),
                            hipEventCreate: load_sym!(lib, "hipEventCreate", _),
                            hipEventDestroy: load_sym!(lib, "hipEventDestroy", _),
                            hipEventRecord: load_sym!(lib, "hipEventRecord", _),
                            hipEventSynchronize: load_sym!(lib, "hipEventSynchronize", _),
                            hipEventElapsedTime: load_sym!(lib, "hipEventElapsedTime", _),
                            hipModuleLoadData: load_sym!(lib, "hipModuleLoadData", _),
                            hipModuleUnload: load_sym!(lib, "hipModuleUnload", _),
                            hipModuleGetFunction: load_sym!(lib, "hipModuleGetFunction", _),
                            hipModuleLaunchKernel: load_sym!(lib, "hipModuleLaunchKernel", _),
                            hipStreamBeginCapture: load_sym!(lib, "hipStreamBeginCapture", _),
                            hipStreamEndCapture: load_sym!(lib, "hipStreamEndCapture", _),
                            hipGraphInstantiate: load_sym!(lib, "hipGraphInstantiate", _),
                            hipGraphLaunch: load_sym!(lib, "hipGraphLaunch", _),
                            hipGraphExecDestroy: load_sym!(lib, "hipGraphExecDestroy", _),
                            hipGraphDestroy: load_sym!(lib, "hipGraphDestroy", _),
                            _lib: lib,
                            loaded_path,
                        });
                    }
                }
                Err(e) => errors.push(format!("{}: {e}", path.display())),
            }
        }
        Err(HipError::LibraryLoad(errors.join(" | ")))
    }

    pub fn check(&self, api: &'static str, code: hipError_t) -> Result<()> {
        if code == HIP_SUCCESS {
            return Ok(());
        }
        let message = unsafe {
            let ptr = (self.hipGetErrorString)(code);
            if ptr.is_null() {
                "unknown error".to_string()
            } else {
                std::ffi::CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        Err(HipError::Api { api, code, message })
    }
}
