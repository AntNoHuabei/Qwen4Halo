#![allow(clippy::not_unsafe_ptr_arg_deref)]
//! Minimal, zero-dependency FFI bindings for AMD Ryzen AI 1.7.1 ONNX Runtime C API
//! (`ORT_API_VERSION = 23`) targeting the Strix Halo XDNA2 50 TOPS NPU via
//! `VitisAIExecutionProvider`.

use anyhow::{Context, Result, bail};
use libloading::Library;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;

pub const ORT_API_VERSION: u32 = 23;

#[repr(C)]
pub struct OrtApiBase {
    pub get_api: unsafe extern "C" fn(version: u32) -> *const *const c_void,
    pub get_version_string: unsafe extern "C" fn() -> *const c_char,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OrtLoggingLevel {
    Verbose = 0,
    Info = 1,
    Warning = 2,
    Error = 3,
    Fatal = 4,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GraphOptimizationLevel {
    DisableAll = 0,
    Basic = 1,
    Extended = 2,
    EnableAll = 99,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ONNXTensorElementDataType {
    Undefined = 0,
    Float = 1,
    Uint8 = 2,
    Int8 = 3,
    Uint16 = 4,
    Int16 = 5,
    Int32 = 6,
    Int64 = 7,
    Float16 = 10,
    BFloat16 = 16,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OrtAllocatorType {
    Invalid = -1,
    Device = 0,
    Arena = 1,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OrtMemType {
    CpuInput = -2,
    CpuOutput = -1,
    Default = 0,
}

// Verified exact indices into struct OrtApi (Ryzen AI 1.7.1 onnxruntime_c_api.h, ORT_API_VERSION=23)
const IDX_GET_ERROR_MESSAGE: usize = 2;
const IDX_CREATE_ENV: usize = 3;
const IDX_CREATE_SESSION: usize = 7;
const IDX_CREATE_SESSION_FROM_ARRAY: usize = 8;
const IDX_RUN: usize = 9;
const IDX_CREATE_SESSION_OPTIONS: usize = 10;
const IDX_SET_GRAPH_OPT_LEVEL: usize = 23;
const IDX_SESSION_GET_OUTPUT_NAME: usize = 37;
const IDX_CREATE_TENSOR_WITH_DATA: usize = 49;
const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51;
const IDX_GET_DIMENSIONS_COUNT: usize = 61;
const IDX_GET_DIMENSIONS: usize = 62;
const IDX_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
const IDX_CREATE_CPU_MEMORY_INFO: usize = 69;
const IDX_ALLOCATOR_FREE: usize = 76;
const IDX_GET_DEFAULT_ALLOCATOR: usize = 78;
const IDX_RELEASE_ENV: usize = 92;
const IDX_RELEASE_STATUS: usize = 93;
const IDX_RELEASE_MEMORY_INFO: usize = 94;
const IDX_RELEASE_SESSION: usize = 95;
const IDX_RELEASE_VALUE: usize = 96;
const IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO: usize = 99;
const IDX_RELEASE_SESSION_OPTIONS: usize = 100;
const IDX_SESSION_GET_MODEL_METADATA: usize = 111;
const IDX_MODEL_METADATA_LOOKUP_CUSTOM_MAP: usize = 116;
const IDX_RELEASE_MODEL_METADATA: usize = 118;
const IDX_GET_AVAILABLE_PROVIDERS: usize = 125;
const IDX_RELEASE_AVAILABLE_PROVIDERS: usize = 126;
const IDX_ADD_SESSION_CONFIG_ENTRY: usize = 130;
const IDX_APPEND_EP: usize = 216;
const IDX_REGISTER_CUSTOM_OPS_V2: usize = 228;

type FnGetErrorMessage = unsafe extern "C" fn(status: *const c_void) -> *const c_char;
type FnCreateEnv = unsafe extern "C" fn(
    level: OrtLoggingLevel,
    logid: *const c_char,
    out: *mut *mut c_void,
) -> *mut c_void;
type FnCreateSession = unsafe extern "C" fn(
    env: *const c_void,
    model_path: *const u16,
    options: *const c_void,
    out: *mut *mut c_void,
) -> *mut c_void;
type FnCreateSessionFromArray = unsafe extern "C" fn(
    env: *const c_void,
    model_data: *const c_void,
    model_data_len: usize,
    options: *const c_void,
    out: *mut *mut c_void,
) -> *mut c_void;
type FnRun = unsafe extern "C" fn(
    session: *mut c_void,
    run_options: *const c_void,
    input_names: *const *const c_char,
    inputs: *const *const c_void,
    input_len: usize,
    output_names: *const *const c_char,
    output_names_len: usize,
    outputs: *mut *mut c_void,
) -> *mut c_void;
type FnCreateSessionOptions = unsafe extern "C" fn(out: *mut *mut c_void) -> *mut c_void;
type FnSetGraphOptLevel =
    unsafe extern "C" fn(options: *mut c_void, level: GraphOptimizationLevel) -> *mut c_void;
type FnSessionGetOutputName = unsafe extern "C" fn(
    session: *const c_void,
    index: usize,
    allocator: *mut c_void,
    value: *mut *mut c_char,
) -> *mut c_void;
type FnCreateTensorWithData = unsafe extern "C" fn(
    info: *const c_void,
    p_data: *mut c_void,
    p_data_len: usize,
    shape: *const i64,
    shape_len: usize,
    elem_type: ONNXTensorElementDataType,
    out: *mut *mut c_void,
) -> *mut c_void;
type FnGetTensorMutableData =
    unsafe extern "C" fn(value: *mut c_void, out: *mut *mut c_void) -> *mut c_void;
type FnGetDimensionsCount =
    unsafe extern "C" fn(info: *const c_void, out: *mut usize) -> *mut c_void;
type FnGetDimensions = unsafe extern "C" fn(
    info: *const c_void,
    dim_values: *mut i64,
    dim_values_length: usize,
) -> *mut c_void;
type FnGetTensorTypeAndShape =
    unsafe extern "C" fn(value: *const c_void, out: *mut *mut c_void) -> *mut c_void;
type FnSessionGetModelMetadata =
    unsafe extern "C" fn(session: *const c_void, out: *mut *mut c_void) -> *mut c_void;
type FnModelMetadataLookupCustomMap = unsafe extern "C" fn(
    model_metadata: *const c_void,
    allocator: *mut c_void,
    key: *const c_char,
    value: *mut *mut c_char,
) -> *mut c_void;
type FnCreateCpuMemoryInfo = unsafe extern "C" fn(
    alloc_type: OrtAllocatorType,
    mem_type: OrtMemType,
    out: *mut *mut c_void,
) -> *mut c_void;
type FnAllocatorFree = unsafe extern "C" fn(alloc: *mut c_void, p: *mut c_void) -> *mut c_void;
type FnGetDefaultAllocator = unsafe extern "C" fn(out: *mut *mut c_void) -> *mut c_void;
type FnRelease = unsafe extern "C" fn(ptr: *mut c_void);
type FnGetAvailableProviders =
    unsafe extern "C" fn(out_ptr: *mut *mut *mut c_char, len: *mut c_int) -> *mut c_void;
type FnReleaseAvailableProviders =
    unsafe extern "C" fn(ptr: *mut *mut c_char, len: c_int) -> *mut c_void;
type FnAppendEp = unsafe extern "C" fn(
    options: *mut c_void,
    provider_name: *const c_char,
    keys: *const *const c_char,
    values: *const *const c_char,
    num_keys: usize,
) -> *mut c_void;
type FnRegisterCustomOpsV2 =
    unsafe extern "C" fn(options: *mut c_void, library_name: *const u16) -> *mut c_void;
type FnAddSessionConfigEntry = unsafe extern "C" fn(
    options: *mut c_void,
    config_key: *const c_char,
    config_value: *const c_char,
) -> *mut c_void;

pub struct OrtApiTable {
    _lib: Library,
    vtable: *const *const c_void,
    pub version: String,
    pub install_dir: PathBuf,
}

unsafe impl Send for OrtApiTable {}
unsafe impl Sync for OrtApiTable {}

#[cfg(windows)]
fn add_dll_dirs(dirs: &[PathBuf]) {
    // Prepend Ryzen AI deployment + xrt directories to PATH instead of calling
    // SetDefaultDllDirectories, so XRT's DriverStore `xrt_core.dll` can still resolve
    // its sibling driver DLLs normally!
    let mut parts: Vec<String> = dirs
        .iter()
        .map(|d| d.to_string_lossy().into_owned())
        .collect();
    if let Ok(cur) = std::env::var("PATH") {
        parts.push(cur);
    }
    let joined = parts.join(";");
    // SAFETY: called during single-threaded NPU runtime initialization
    unsafe {
        std::env::set_var("PATH", joined);
    }
}

#[cfg(not(windows))]
fn add_dll_dirs(_dirs: &[PathBuf]) {}

pub fn detect_ryzen_ai_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("RYZEN_AI_INSTALLATION_PATH") {
        let p = PathBuf::from(env_dir);
        if p.join("deployment").join("onnxruntime.dll").exists() {
            return Some(p);
        }
    }
    let root = Path::new(r"C:\Program Files\RyzenAI");
    if let Ok(entries) = std::fs::read_dir(root) {
        let mut versions: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.join("deployment").join("onnxruntime.dll").exists())
            .collect();
        versions.sort();
        if let Some(latest) = versions.pop() {
            return Some(latest);
        }
    }
    None
}

impl OrtApiTable {
    pub fn load() -> Result<Self> {
        let install_dir = detect_ryzen_ai_dir().context(
            "Ryzen AI SDK not found (expected C:\\Program Files\\RyzenAI\\<ver>\\deployment\\onnxruntime.dll)",
        )?;
        let deploy_dir = install_dir.join("deployment");
        let xrt_dir = install_dir.join("xrt");
        add_dll_dirs(&[deploy_dir.clone(), xrt_dir.clone()]);

        // Also ensure RYZEN_AI_INSTALLATION_PATH is set for VitisAI EP internal lookup
        if std::env::var_os("RYZEN_AI_INSTALLATION_PATH").is_none() {
            // SAFETY: called during single-threaded NPU runtime initialization
            unsafe {
                std::env::set_var("RYZEN_AI_INSTALLATION_PATH", &install_dir);
            }
        }

        let dll_path = deploy_dir.join("onnxruntime.dll");
        let lib = unsafe {
            Library::new(&dll_path)
                .with_context(|| format!("failed to load {}", dll_path.display()))?
        };
        let get_base: unsafe extern "C" fn() -> *const OrtApiBase = unsafe {
            *lib.get(b"OrtGetApiBase\0")
                .context("OrtGetApiBase symbol missing in onnxruntime.dll")?
        };
        let base = unsafe { &*get_base() };
        let version = unsafe { CStr::from_ptr((base.get_version_string)()) }
            .to_string_lossy()
            .into_owned();
        let vtable = unsafe { (base.get_api)(ORT_API_VERSION) };
        if vtable.is_null() {
            bail!(
                "OrtGetApiBase()->GetApi({ORT_API_VERSION}) returned null (ORT version: {version})"
            );
        }
        Ok(Self {
            _lib: lib,
            vtable,
            version,
            install_dir,
        })
    }

    #[inline]
    unsafe fn slot<T: Copy>(&self, idx: usize) -> T {
        unsafe { std::mem::transmute_copy(&*self.vtable.add(idx)) }
    }

    pub fn check_status(&self, status: *mut c_void, ctx: &str) -> Result<()> {
        if status.is_null() {
            return Ok(());
        }
        let msg = unsafe {
            let f: FnGetErrorMessage = self.slot(IDX_GET_ERROR_MESSAGE);
            let s = CStr::from_ptr(f(status)).to_string_lossy().into_owned();
            let rel: FnRelease = self.slot(IDX_RELEASE_STATUS);
            rel(status);
            s
        };
        bail!("ORT {ctx} failed: {msg}")
    }

    pub fn available_providers(&self) -> Result<Vec<String>> {
        let mut ptrs: *mut *mut c_char = ptr::null_mut();
        let mut len: c_int = 0;
        let st = unsafe {
            let f: FnGetAvailableProviders = self.slot(IDX_GET_AVAILABLE_PROVIDERS);
            f(&mut ptrs, &mut len)
        };
        self.check_status(st, "GetAvailableProviders")?;
        let mut out = Vec::with_capacity(len.max(0) as usize);
        unsafe {
            for i in 0..(len.max(0) as usize) {
                let p = *ptrs.add(i);
                if !p.is_null() {
                    out.push(CStr::from_ptr(p).to_string_lossy().into_owned());
                }
            }
            let rel: FnReleaseAvailableProviders = self.slot(IDX_RELEASE_AVAILABLE_PROVIDERS);
            let _ = rel(ptrs, len);
        }
        Ok(out)
    }

    pub fn create_env(&self, level: OrtLoggingLevel, logid: &str) -> Result<*mut c_void> {
        let c_id = CString::new(logid)?;
        let mut env: *mut c_void = ptr::null_mut();
        let st = unsafe {
            let f: FnCreateEnv = self.slot(IDX_CREATE_ENV);
            f(level, c_id.as_ptr(), &mut env)
        };
        self.check_status(st, "CreateEnv")?;
        Ok(env)
    }

    pub fn create_session_options(&self) -> Result<*mut c_void> {
        let mut opts: *mut c_void = ptr::null_mut();
        let st = unsafe {
            let f: FnCreateSessionOptions = self.slot(IDX_CREATE_SESSION_OPTIONS);
            f(&mut opts)
        };
        self.check_status(st, "CreateSessionOptions")?;
        Ok(opts)
    }

    pub fn set_graph_opt_level(
        &self,
        opts: *mut c_void,
        level: GraphOptimizationLevel,
    ) -> Result<()> {
        let st = unsafe {
            let f: FnSetGraphOptLevel = self.slot(IDX_SET_GRAPH_OPT_LEVEL);
            f(opts, level)
        };
        self.check_status(st, "SetSessionGraphOptimizationLevel")
    }

    pub fn append_ep(
        &self,
        opts: *mut c_void,
        provider: &str,
        kv: &[(&str, &str)],
    ) -> Result<()> {
        let c_prov = CString::new(provider)?;
        let c_keys: Vec<CString> = kv
            .iter()
            .map(|(k, _)| CString::new(*k))
            .collect::<std::result::Result<_, _>>()?;
        let c_vals: Vec<CString> = kv
            .iter()
            .map(|(_, v)| CString::new(*v))
            .collect::<std::result::Result<_, _>>()?;
        let k_ptrs: Vec<*const c_char> = c_keys.iter().map(|s| s.as_ptr()).collect();
        let v_ptrs: Vec<*const c_char> = c_vals.iter().map(|s| s.as_ptr()).collect();
        let st = unsafe {
            let f: FnAppendEp = self.slot(IDX_APPEND_EP);
            f(
                opts,
                c_prov.as_ptr(),
                if k_ptrs.is_empty() { ptr::null() } else { k_ptrs.as_ptr() },
                if v_ptrs.is_empty() { ptr::null() } else { v_ptrs.as_ptr() },
                kv.len(),
            )
        };
        self.check_status(st, &format!("AppendExecutionProvider({provider})"))
    }

    pub fn register_custom_ops_library(&self, opts: *mut c_void, dll_path: &Path) -> Result<()> {
        let mut wide: Vec<u16> = dll_path.to_string_lossy().encode_utf16().collect();
        wide.push(0);
        let st = unsafe {
            let f: FnRegisterCustomOpsV2 = self.slot(IDX_REGISTER_CUSTOM_OPS_V2);
            f(opts, wide.as_ptr())
        };
        self.check_status(st, "RegisterCustomOpsLibrary_V2")
    }

    pub fn add_session_config_entry(
        &self,
        opts: *mut c_void,
        key: &str,
        value: &str,
    ) -> Result<()> {
        let ck = CString::new(key)?;
        let cv = CString::new(value)?;
        let st = unsafe {
            let f: FnAddSessionConfigEntry = self.slot(IDX_ADD_SESSION_CONFIG_ENTRY);
            f(opts, ck.as_ptr(), cv.as_ptr())
        };
        self.check_status(st, &format!("AddSessionConfigEntry({key})"))
    }

    pub fn create_session_from_file(
        &self,
        env: *const c_void,
        path: &Path,
        opts: *const c_void,
    ) -> Result<*mut c_void> {
        let mut wide: Vec<u16> = path.to_string_lossy().encode_utf16().collect();
        wide.push(0);
        let mut sess: *mut c_void = ptr::null_mut();
        let st = unsafe {
            let f: FnCreateSession = self.slot(IDX_CREATE_SESSION);
            f(env, wide.as_ptr(), opts, &mut sess)
        };
        self.check_status(st, "CreateSession")?;
        Ok(sess)
    }

    pub fn create_session_from_bytes(
        &self,
        env: *const c_void,
        bytes: &[u8],
        opts: *const c_void,
    ) -> Result<*mut c_void> {
        let mut sess: *mut c_void = ptr::null_mut();
        let st = unsafe {
            let f: FnCreateSessionFromArray = self.slot(IDX_CREATE_SESSION_FROM_ARRAY);
            f(env, bytes.as_ptr() as *const c_void, bytes.len(), opts, &mut sess)
        };
        self.check_status(st, "CreateSessionFromArray")?;
        Ok(sess)
    }

    pub fn create_cpu_memory_info(&self) -> Result<*mut c_void> {
        let mut info: *mut c_void = ptr::null_mut();
        let st = unsafe {
            let f: FnCreateCpuMemoryInfo = self.slot(IDX_CREATE_CPU_MEMORY_INFO);
            f(OrtAllocatorType::Arena, OrtMemType::Default, &mut info)
        };
        self.check_status(st, "CreateCpuMemoryInfo")?;
        Ok(info)
    }

    pub fn create_tensor_with_data(
        &self,
        mem_info: *const c_void,
        data: *mut c_void,
        byte_len: usize,
        shape: &[i64],
        elem_type: ONNXTensorElementDataType,
    ) -> Result<*mut c_void> {
        let mut val: *mut c_void = ptr::null_mut();
        let st = unsafe {
            let f: FnCreateTensorWithData = self.slot(IDX_CREATE_TENSOR_WITH_DATA);
            f(mem_info, data, byte_len, shape.as_ptr(), shape.len(), elem_type, &mut val)
        };
        self.check_status(st, "CreateTensorWithDataAsOrtValue")?;
        Ok(val)
    }

    pub fn get_tensor_mutable_data(&self, val: *mut c_void) -> Result<*mut c_void> {
        let mut p: *mut c_void = ptr::null_mut();
        let st = unsafe {
            let f: FnGetTensorMutableData = self.slot(IDX_GET_TENSOR_MUTABLE_DATA);
            f(val, &mut p)
        };
        self.check_status(st, "GetTensorMutableData")?;
        Ok(p)
    }

    pub fn get_tensor_shape(&self, val: *const c_void) -> Result<Vec<i64>> {
        let mut info: *mut c_void = ptr::null_mut();
        let st = unsafe {
            let f: FnGetTensorTypeAndShape = self.slot(IDX_GET_TENSOR_TYPE_AND_SHAPE);
            f(val, &mut info)
        };
        self.check_status(st, "GetTensorTypeAndShape")?;
        let res = (|| -> Result<Vec<i64>> {
            let mut rank: usize = 0;
            let st = unsafe {
                let f: FnGetDimensionsCount = self.slot(IDX_GET_DIMENSIONS_COUNT);
                f(info, &mut rank)
            };
            self.check_status(st, "GetDimensionsCount")?;
            let mut dims = vec![0i64; rank];
            if rank > 0 {
                let st = unsafe {
                    let f: FnGetDimensions = self.slot(IDX_GET_DIMENSIONS);
                    f(info, dims.as_mut_ptr(), rank)
                };
                self.check_status(st, "GetDimensions")?;
            }
            Ok(dims)
        })();
        unsafe {
            (self.slot::<FnRelease>(IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO))(info);
        }
        res
    }

    pub fn session_get_custom_metadata(
        &self,
        sess: *const c_void,
        key: &str,
    ) -> Result<Option<String>> {
        let mut alloc: *mut c_void = ptr::null_mut();
        let st = unsafe {
            let f: FnGetDefaultAllocator = self.slot(IDX_GET_DEFAULT_ALLOCATOR);
            f(&mut alloc)
        };
        self.check_status(st, "GetAllocatorWithDefaultOptions")?;

        let mut meta: *mut c_void = ptr::null_mut();
        let st = unsafe {
            let f: FnSessionGetModelMetadata = self.slot(IDX_SESSION_GET_MODEL_METADATA);
            f(sess, &mut meta)
        };
        self.check_status(st, "SessionGetModelMetadata")?;

        let c_key = CString::new(key)?;
        let mut val_ptr: *mut c_char = ptr::null_mut();
        let st = unsafe {
            let f: FnModelMetadataLookupCustomMap =
                self.slot(IDX_MODEL_METADATA_LOOKUP_CUSTOM_MAP);
            f(meta, alloc, c_key.as_ptr(), &mut val_ptr)
        };
        unsafe {
            (self.slot::<FnRelease>(IDX_RELEASE_MODEL_METADATA))(meta);
        }
        self.check_status(st, "ModelMetadataLookupCustomMetadataMap")?;

        if val_ptr.is_null() {
            return Ok(None);
        }
        let s = unsafe { CStr::from_ptr(val_ptr).to_string_lossy().into_owned() };
        unsafe {
            let free: FnAllocatorFree = self.slot(IDX_ALLOCATOR_FREE);
            let _ = free(alloc, val_ptr as *mut c_void);
        }
        Ok(Some(s))
    }

    pub fn session_get_output_name(&self, sess: *const c_void, idx: usize) -> Result<String> {
        let mut alloc: *mut c_void = ptr::null_mut();
        let st = unsafe {
            let f: FnGetDefaultAllocator = self.slot(IDX_GET_DEFAULT_ALLOCATOR);
            f(&mut alloc)
        };
        self.check_status(st, "GetAllocatorWithDefaultOptions")?;
        let mut name_ptr: *mut c_char = ptr::null_mut();
        let st = unsafe {
            let f: FnSessionGetOutputName = self.slot(IDX_SESSION_GET_OUTPUT_NAME);
            f(sess, idx, alloc, &mut name_ptr)
        };
        self.check_status(st, "SessionGetOutputName")?;
        let name = unsafe { CStr::from_ptr(name_ptr).to_string_lossy().into_owned() };
        unsafe {
            let free: FnAllocatorFree = self.slot(IDX_ALLOCATOR_FREE);
            let _ = free(alloc, name_ptr as *mut c_void);
        }
        Ok(name)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        sess: *mut c_void,
        in_names: &[*const c_char],
        inputs: &[*const c_void],
        out_names: &[*const c_char],
        outputs: &mut [*mut c_void],
    ) -> Result<()> {
        let st = unsafe {
            let f: FnRun = self.slot(IDX_RUN);
            f(
                sess,
                ptr::null(),
                in_names.as_ptr(),
                inputs.as_ptr(),
                inputs.len(),
                out_names.as_ptr(),
                out_names.len(),
                outputs.as_mut_ptr(),
            )
        };
        self.check_status(st, "Run")
    }

    pub fn release_env(&self, p: *mut c_void) {
        if !p.is_null() {
            unsafe { (self.slot::<FnRelease>(IDX_RELEASE_ENV))(p) }
        }
    }
    pub fn release_session_options(&self, p: *mut c_void) {
        if !p.is_null() {
            unsafe { (self.slot::<FnRelease>(IDX_RELEASE_SESSION_OPTIONS))(p) }
        }
    }
    pub fn release_session(&self, p: *mut c_void) {
        if !p.is_null() {
            unsafe { (self.slot::<FnRelease>(IDX_RELEASE_SESSION))(p) }
        }
    }
    pub fn release_memory_info(&self, p: *mut c_void) {
        if !p.is_null() {
            unsafe { (self.slot::<FnRelease>(IDX_RELEASE_MEMORY_INFO))(p) }
        }
    }
    pub fn release_value(&self, p: *mut c_void) {
        if !p.is_null() {
            unsafe { (self.slot::<FnRelease>(IDX_RELEASE_VALUE))(p) }
        }
    }
}
