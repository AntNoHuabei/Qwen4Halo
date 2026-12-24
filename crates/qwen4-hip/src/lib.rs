pub mod ffi;

use std::ffi::{CString, c_int, c_uint, c_void};
use std::ptr;
use std::sync::Arc;

use ffi::*;
pub use ffi::{HipError, Result};

/// Embedded `gfx1151` code objects compiled by `build.rs`.
pub const BENCH_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bench_kernels.hsaco"));
pub const ELEMENTWISE_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/elementwise.hsaco"));
pub const HC_MISC_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hc_and_misc.hsaco"));
pub const GEMV_BF16_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_bf16.hsaco"));
pub const GEMV_QUANT_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_quant.hsaco"));
pub const GEMV_BATCH2_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemv_batch2.hsaco"));
pub const MOE_GEMV_BF16_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/moe_gemv_bf16.hsaco"));
pub const WMMA_GEMM_BF16_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wmma_gemm_bf16.hsaco"));
pub const PREFILL_Q4_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/prefill_q4.hsaco"));
pub const PREFILL_WMMA_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/prefill_wmma.hsaco"));
pub const MROPE_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mrope.hsaco"));
pub const LINEAR_ATTN_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/linear_attn.hsaco"));
pub const FULL_ATTN_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/full_attn.hsaco"));
pub const SPEC_ATTN2_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/spec_attn2.hsaco"));
pub const VISION_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vision.hsaco"));

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub ordinal: i32,
    pub name: String,
    pub arch_major: i32,
    pub arch_minor: i32,
    pub multiprocessor_count: i32,
    pub warp_size: i32,
    pub clock_khz: i32,
    pub memory_clock_khz: i32,
    pub l2_cache_bytes: i32,
    pub shared_mem_per_block: i32,
    pub is_integrated: bool,
    pub can_map_host_memory: bool,
    pub cooperative_launch: bool,
    pub free_mem_bytes: usize,
    pub total_mem_bytes: usize,
}

#[derive(Clone)]
pub struct HipRuntime {
    api: Arc<HipApi>,
}

impl HipRuntime {
    pub fn init(device_ordinal: i32) -> Result<Self> {
        let api = Arc::new(HipApi::load()?);
        unsafe {
            api.check("hipSetDevice", (api.hipSetDevice)(device_ordinal))?;
        }
        Ok(Self { api })
    }

    pub fn loaded_dll(&self) -> &str {
        &self.api.loaded_path
    }

    pub fn device_count(&self) -> Result<i32> {
        let mut count: c_int = 0;
        unsafe {
            self.api
                .check("hipGetDeviceCount", (self.api.hipGetDeviceCount)(&mut count))?;
        }
        Ok(count)
    }

    fn attr(&self, attr: c_int, device: i32) -> Result<i32> {
        let mut val: c_int = 0;
        unsafe {
            self.api.check(
                "hipDeviceGetAttribute",
                (self.api.hipDeviceGetAttribute)(&mut val, attr, device),
            )?;
        }
        Ok(val)
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let mut free: usize = 0;
        let mut total: usize = 0;
        unsafe {
            self.api
                .check("hipMemGetInfo", (self.api.hipMemGetInfo)(&mut free, &mut total))?;
        }
        Ok((free, total))
    }

    pub fn device_info(&self, ordinal: i32) -> Result<DeviceInfo> {
        let mut dev: hipDevice_t = 0;
        let mut name_buf = [0u8; 256];
        unsafe {
            self.api
                .check("hipDeviceGet", (self.api.hipDeviceGet)(&mut dev, ordinal))?;
            self.api.check(
                "hipDeviceGetName",
                (self.api.hipDeviceGetName)(
                    name_buf.as_mut_ptr() as *mut _,
                    name_buf.len() as c_int,
                    dev,
                ),
            )?;
        }
        let end = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
        let name = String::from_utf8_lossy(&name_buf[..end]).into_owned();
        let (free_mem_bytes, total_mem_bytes) = self.mem_info()?;

        Ok(DeviceInfo {
            ordinal,
            name,
            arch_major: self.attr(HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, ordinal)?,
            arch_minor: self.attr(HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, ordinal)?,
            multiprocessor_count: self.attr(HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, ordinal)?,
            warp_size: self.attr(HIP_DEVICE_ATTRIBUTE_WARP_SIZE, ordinal)?,
            clock_khz: self.attr(HIP_DEVICE_ATTRIBUTE_CLOCK_RATE, ordinal)?,
            memory_clock_khz: self.attr(HIP_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE, ordinal)?,
            l2_cache_bytes: self.attr(HIP_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, ordinal)?,
            shared_mem_per_block: self.attr(HIP_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, ordinal)?,
            is_integrated: self.attr(HIP_DEVICE_ATTRIBUTE_INTEGRATED, ordinal)? != 0,
            can_map_host_memory: self.attr(HIP_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, ordinal)? != 0,
            cooperative_launch: self.attr(HIP_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, ordinal)? != 0,
            free_mem_bytes,
            total_mem_bytes,
        })
    }

    pub fn device_synchronize(&self) -> Result<()> {
        unsafe {
            self.api
                .check("hipDeviceSynchronize", (self.api.hipDeviceSynchronize)())
        }
    }

    pub fn alloc_device(&self, bytes: usize) -> Result<DeviceBuffer> {
        let mut ptr: *mut c_void = ptr::null_mut();
        unsafe {
            self.api
                .check("hipMalloc", (self.api.hipMalloc)(&mut ptr, bytes))?;
        }
        Ok(DeviceBuffer {
            api: self.api.clone(),
            ptr,
            len: bytes,
        })
    }

    pub fn alloc_host_mapped(&self, bytes: usize, flags: u32) -> Result<HostMappedBuffer> {
        let mut host_ptr: *mut c_void = ptr::null_mut();
        let mut dev_ptr: *mut c_void = ptr::null_mut();
        unsafe {
            self.api.check(
                "hipHostMalloc",
                (self.api.hipHostMalloc)(&mut host_ptr, bytes, flags as c_uint),
            )?;
            if let Err(e) = self.api.check(
                "hipHostGetDevicePointer",
                (self.api.hipHostGetDevicePointer)(&mut dev_ptr, host_ptr, 0),
            ) {
                let _ = (self.api.hipHostFree)(host_ptr);
                return Err(e);
            }
        }
        Ok(HostMappedBuffer {
            api: self.api.clone(),
            host_ptr,
            dev_ptr,
            len: bytes,
        })
    }

    pub fn create_stream(&self) -> Result<HipStream> {
        let mut raw: hipStream_t = ptr::null_mut();
        unsafe {
            self.api
                .check("hipStreamCreate", (self.api.hipStreamCreate)(&mut raw))?;
        }
        Ok(HipStream {
            api: self.api.clone(),
            raw,
        })
    }

    pub fn create_event(&self) -> Result<HipEvent> {
        let mut raw: hipEvent_t = ptr::null_mut();
        unsafe {
            self.api
                .check("hipEventCreate", (self.api.hipEventCreate)(&mut raw))?;
        }
        Ok(HipEvent {
            api: self.api.clone(),
            raw,
        })
    }

    pub fn load_module(&self, hsaco: &[u8]) -> Result<HipModule> {
        let mut raw: hipModule_t = ptr::null_mut();
        unsafe {
            self.api.check(
                "hipModuleLoadData",
                (self.api.hipModuleLoadData)(&mut raw, hsaco.as_ptr() as *const c_void),
            )?;
        }
        Ok(HipModule {
            api: self.api.clone(),
            raw,
        })
    }
}

pub struct DeviceBuffer {
    api: Arc<HipApi>,
    ptr: *mut c_void,
    len: usize,
}

impl DeviceBuffer {
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn zero(&self) -> Result<()> {
        unsafe {
            self.api
                .check("hipMemset", (self.api.hipMemset)(self.ptr, 0, self.len))
        }
    }

    pub fn zero_on(&self, stream: &HipStream) -> Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        unsafe {
            self.api.check(
                "hipMemsetAsync",
                (self.api.hipMemsetAsync)(self.ptr, 0, self.len, stream.raw()),
            )
        }
    }

    pub fn copy_from_host_bytes(&self, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        assert!(
            src.len() <= self.len,
            "copy_from_host_bytes: src len {} > device buf len {}",
            src.len(),
            self.len
        );
        unsafe {
            self.api.check(
                "hipMemcpy(H2D)",
                (self.api.hipMemcpy)(
                    self.ptr,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    HIP_MEMCPY_HOST_TO_DEVICE,
                ),
            )
        }
    }

    /// Stream-ordered H2D copy on `stream` (never touches legacy stream 0).
    /// Synchronizes `stream` after queueing so temporary Rust stack/heap slices stay valid.
    pub fn copy_from_host_bytes_on(&self, stream: &HipStream, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        assert!(
            src.len() <= self.len,
            "copy_from_host_bytes_on: src len {} > device buf len {}",
            src.len(),
            self.len
        );
        unsafe {
            self.api.check(
                "hipMemcpyAsync(H2D)",
                (self.api.hipMemcpyAsync)(
                    self.ptr,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    stream.raw(),
                ),
            )?;
        }
        stream.synchronize()
    }

    pub fn copy_to_host_bytes(&self, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        assert!(
            dst.len() <= self.len,
            "copy_to_host_bytes: dst len {} > device buf len {}",
            dst.len(),
            self.len
        );
        unsafe {
            self.api.check(
                "hipMemcpy(D2H)",
                (self.api.hipMemcpy)(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr as *const c_void,
                    dst.len(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                ),
            )
        }
    }

    /// Stream-ordered D2H copy on `stream` followed by `stream.synchronize()` (never touches legacy stream 0).
    pub fn copy_to_host_bytes_on(&self, stream: &HipStream, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        assert!(
            dst.len() <= self.len,
            "copy_to_host_bytes_on: dst len {} > device buf len {}",
            dst.len(),
            self.len
        );
        unsafe {
            self.api.check(
                "hipMemcpyAsync(D2H)",
                (self.api.hipMemcpyAsync)(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr as *const c_void,
                    dst.len(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    stream.raw(),
                ),
            )?;
        }
        stream.synchronize()
    }

    /// Stream-ordered async H2D copy WITHOUT synchronizing `stream`.
    ///
    /// # Safety
    /// Caller MUST guarantee `src` remains alive and unmodified until `stream.synchronize()` completes.
    pub unsafe fn copy_from_slice_async_on<T: Copy>(&self, stream: &HipStream, src: &[T]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
        };
        if bytes.is_empty() {
            return Ok(());
        }
        assert!(
            bytes.len() <= self.len,
            "copy_from_slice_async_on: src len {} > device buf len {}",
            bytes.len(),
            self.len
        );
        unsafe {
            self.api.check(
                "hipMemcpyAsync(H2D)",
                (self.api.hipMemcpyAsync)(
                    self.ptr,
                    bytes.as_ptr() as *const c_void,
                    bytes.len(),
                    HIP_MEMCPY_HOST_TO_DEVICE,
                    stream.raw(),
                ),
            )
        }
    }

    /// Stream-ordered async D2H copy WITHOUT synchronizing `stream`.
    ///
    /// # Safety
    /// Caller MUST guarantee `dst` remains alive and is not read until `stream.synchronize()` completes.
    pub unsafe fn copy_to_slice_async_on<T: Copy>(&self, stream: &HipStream, dst: &mut [T]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(dst),
            )
        };
        if bytes.is_empty() {
            return Ok(());
        }
        assert!(
            bytes.len() <= self.len,
            "copy_to_slice_async_on: dst len {} > device buf len {}",
            bytes.len(),
            self.len
        );
        unsafe {
            self.api.check(
                "hipMemcpyAsync(D2H)",
                (self.api.hipMemcpyAsync)(
                    bytes.as_mut_ptr() as *mut c_void,
                    self.ptr as *const c_void,
                    bytes.len(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                    stream.raw(),
                ),
            )
        }
    }

    pub fn copy_from_slice<T: Copy>(&self, src: &[T]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
        };
        self.copy_from_host_bytes(bytes)
    }

    pub fn copy_from_slice_on<T: Copy>(&self, stream: &HipStream, src: &[T]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
        };
        self.copy_from_host_bytes_on(stream, bytes)
    }

    pub fn copy_to_slice<T: Copy>(&self, dst: &mut [T]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(dst),
            )
        };
        self.copy_to_host_bytes(bytes)
    }

    pub fn copy_to_slice_on<T: Copy>(&self, stream: &HipStream, dst: &mut [T]) -> Result<()> {
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr() as *mut u8,
                std::mem::size_of_val(dst),
            )
        };
        self.copy_to_host_bytes_on(stream, bytes)
    }

    pub fn copy_from_device(&self, src: &DeviceBuffer) -> Result<()> {
        self.copy_from_device_region(0, src, 0, src.len)
    }

    pub fn copy_from_device_on(&self, stream: &HipStream, src: &DeviceBuffer) -> Result<()> {
        self.copy_from_device_region_on(stream, 0, src, 0, src.len)
    }

    pub fn copy_from_device_region(
        &self,
        dst_offset: usize,
        src: &DeviceBuffer,
        src_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        assert!(
            dst_offset + bytes <= self.len,
            "copy_from_device_region: dst range {}..{} > {}",
            dst_offset,
            dst_offset + bytes,
            self.len
        );
        assert!(
            src_offset + bytes <= src.len,
            "copy_from_device_region: src range {}..{} > {}",
            src_offset,
            src_offset + bytes,
            src.len
        );
        unsafe {
            let dst_p = (self.ptr as *mut u8).add(dst_offset) as *mut c_void;
            let src_p = (src.ptr as *const u8).add(src_offset) as *const c_void;
            self.api.check(
                "hipMemcpy(D2D)",
                (self.api.hipMemcpy)(dst_p, src_p, bytes, HIP_MEMCPY_DEVICE_TO_DEVICE),
            )
        }
    }

    /// Stream-ordered async D2D copy on `stream` (zero cross-stream sync hazards with HIP Graphs).
    pub fn copy_from_device_region_on(
        &self,
        stream: &HipStream,
        dst_offset: usize,
        src: &DeviceBuffer,
        src_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        assert!(
            dst_offset + bytes <= self.len,
            "copy_from_device_region_on: dst range {}..{} > {}",
            dst_offset,
            dst_offset + bytes,
            self.len
        );
        assert!(
            src_offset + bytes <= src.len,
            "copy_from_device_region_on: src range {}..{} > {}",
            src_offset,
            src_offset + bytes,
            src.len
        );
        unsafe {
            let dst_p = (self.ptr as *mut u8).add(dst_offset) as *mut c_void;
            let src_p = (src.ptr as *const u8).add(src_offset) as *const c_void;
            self.api.check(
                "hipMemcpyAsync(D2D)",
                (self.api.hipMemcpyAsync)(
                    dst_p,
                    src_p,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream.raw(),
                ),
            )
        }
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.hipFree)(self.ptr);
            }
        }
    }
}

pub struct HostMappedBuffer {
    api: Arc<HipApi>,
    host_ptr: *mut c_void,
    dev_ptr: *mut c_void,
    len: usize,
}

impl HostMappedBuffer {
    pub fn host_ptr(&self) -> *mut c_void {
        self.host_ptr
    }

    pub fn device_ptr(&self) -> *mut c_void {
        self.dev_ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn zero(&self) {
        unsafe {
            std::ptr::write_bytes(self.host_ptr as *mut u8, 0, self.len);
        }
    }
}

impl Drop for HostMappedBuffer {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe {
                let _ = (self.api.hipHostFree)(self.host_ptr);
            }
        }
    }
}

pub struct HipStream {
    api: Arc<HipApi>,
    raw: hipStream_t,
}

impl HipStream {
    pub fn raw(&self) -> hipStream_t {
        self.raw
    }

    pub fn synchronize(&self) -> Result<()> {
        unsafe {
            self.api
                .check("hipStreamSynchronize", (self.api.hipStreamSynchronize)(self.raw))
        }
    }

    pub fn record(&self, event: &HipEvent) -> Result<()> {
        unsafe {
            self.api
                .check("hipEventRecord", (self.api.hipEventRecord)(event.raw, self.raw))
        }
    }

    pub fn begin_capture(&self) -> Result<()> {
        unsafe {
            self.api.check(
                "hipStreamBeginCapture",
                (self.api.hipStreamBeginCapture)(self.raw, HIP_STREAM_CAPTURE_MODE_GLOBAL),
            )
        }
    }

    pub fn end_capture(&self) -> Result<HipGraphExec> {
        let mut graph: hipGraph_t = ptr::null_mut();
        let mut graph_exec: hipGraphExec_t = ptr::null_mut();
        unsafe {
            self.api.check(
                "hipStreamEndCapture",
                (self.api.hipStreamEndCapture)(self.raw, &mut graph),
            )?;
            let inst_res = self.api.check(
                "hipGraphInstantiate",
                (self.api.hipGraphInstantiate)(
                    &mut graph_exec,
                    graph,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                ),
            );
            let _ = (self.api.hipGraphDestroy)(graph);
            inst_res?;
        }
        Ok(HipGraphExec {
            api: self.api.clone(),
            raw: graph_exec,
        })
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.api.hipStreamDestroy)(self.raw);
            }
        }
    }
}

pub struct HipEvent {
    api: Arc<HipApi>,
    raw: hipEvent_t,
}

impl HipEvent {
    pub fn synchronize(&self) -> Result<()> {
        unsafe {
            self.api
                .check("hipEventSynchronize", (self.api.hipEventSynchronize)(self.raw))
        }
    }

    pub fn elapsed_ms(&self, end: &HipEvent) -> Result<f32> {
        let mut ms: f32 = 0.0;
        unsafe {
            self.api.check(
                "hipEventElapsedTime",
                (self.api.hipEventElapsedTime)(&mut ms, self.raw, end.raw),
            )?;
        }
        Ok(ms)
    }
}

impl Drop for HipEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.api.hipEventDestroy)(self.raw);
            }
        }
    }
}

pub struct HipModule {
    api: Arc<HipApi>,
    raw: hipModule_t,
}

impl HipModule {
    pub fn get_function(&self, name: &str) -> Result<HipFunction> {
        let cname = CString::new(name).expect("kernel name must not contain NUL");
        let mut func: hipFunction_t = ptr::null_mut();
        unsafe {
            self.api.check(
                "hipModuleGetFunction",
                (self.api.hipModuleGetFunction)(&mut func, self.raw, cname.as_ptr()),
            )?;
        }
        Ok(HipFunction {
            api: self.api.clone(),
            raw: func,
        })
    }
}

impl Drop for HipModule {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.api.hipModuleUnload)(self.raw);
            }
        }
    }
}

pub struct HipFunction {
    api: Arc<HipApi>,
    raw: hipFunction_t,
}

impl HipFunction {
    /// Launch kernel with raw argument pointer list (`kernelParams`).
    ///
    /// # Safety
    /// Caller must ensure `params` match the kernel's exact ABI and remain valid until launch returns.
    pub unsafe fn launch(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        stream: &HipStream,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        unsafe {
            self.api.check(
                "hipModuleLaunchKernel",
                (self.api.hipModuleLaunchKernel)(
                    self.raw,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared_mem_bytes,
                    stream.raw(),
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
            )
        }
    }
}

pub struct HipGraphExec {
    api: Arc<HipApi>,
    raw: hipGraphExec_t,
}

impl HipGraphExec {
    pub fn launch(&self, stream: &HipStream) -> Result<()> {
        unsafe {
            self.api
                .check("hipGraphLaunch", (self.api.hipGraphLaunch)(self.raw, stream.raw()))
        }
    }
}

impl Drop for HipGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.api.hipGraphExecDestroy)(self.raw);
            }
        }
    }
}
