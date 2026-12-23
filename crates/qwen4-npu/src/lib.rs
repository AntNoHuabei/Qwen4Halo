//! AMD Strix Halo XDNA2 NPU backend (`qwen4-npu`) powered by Ryzen AI 1.7.1 ONNX Runtime
//! (`VitisAIExecutionProvider`) for heterogeneous GPU + NPU execution.

pub mod asr;
pub mod onnx_builder;
pub mod ort_ffi;

pub use asr::{AsrTranscription, NpuAsrEngine};

use anyhow::{Context, Result};
use ort_ffi::{
    GraphOptimizationLevel, ONNXTensorElementDataType, OrtApiTable, OrtLoggingLevel,
};
use std::ffi::{CString, c_void};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;
use std::time::Instant;

pub struct NpuRuntime {
    api: Arc<OrtApiTable>,
    env: *mut c_void,
    mem_info: *mut c_void,
}

unsafe impl Send for NpuRuntime {}
unsafe impl Sync for NpuRuntime {}

impl NpuRuntime {
    pub fn init() -> Result<Arc<Self>> {
        let api = Arc::new(OrtApiTable::load()?);
        let env = api.create_env(OrtLoggingLevel::Warning, "qwen4halo_npu")?;
        let mem_info = api.create_cpu_memory_info()?;
        Ok(Arc::new(Self { api, env, mem_info }))
    }

    pub fn version(&self) -> &str {
        &self.api.version
    }

    pub fn install_dir(&self) -> PathBuf {
        self.api.install_dir.clone()
    }

    pub fn available_providers(&self) -> Result<Vec<String>> {
        self.api.available_providers()
    }

    /// Run Ryzen AI 1.7.1's `quicktest/test_model.onnx` on `VitisAIExecutionProvider`
    /// to verify live XDNA2 NPU execution end-to-end.
    pub fn run_quicktest(&self, iters: usize) -> Result<f64> {
        let model_path = self.api.install_dir.join("quicktest").join("test_model.onnx");
        let opts = self.api.create_session_options()?;
        let res = (|| -> Result<f64> {
            self.api
                .set_graph_opt_level(opts, GraphOptimizationLevel::EnableAll)?;
            self.api.append_ep(opts, "VitisAI", &[])?;
            let sess = self
                .api
                .create_session_from_file(self.env, &model_path, opts)?;
            let out_name = self.api.session_get_output_name(sess, 0)?;
            let c_in = CString::new("input")?;
            let c_out = CString::new(out_name)?;

            let mut data = vec![0.5f32; 3 * 32 * 32];
            let shape = [1i64, 3, 32, 32];
            let in_val = self.api.create_tensor_with_data(
                self.mem_info,
                data.as_mut_ptr() as *mut c_void,
                data.len() * 4,
                &shape,
                ONNXTensorElementDataType::Float,
            )?;

            let in_names = [c_in.as_ptr()];
            let out_names = [c_out.as_ptr()];
            let inputs = [in_val as *const c_void];

            // Warmup
            let mut outputs = [ptr::null_mut()];
            self.api
                .run(sess, &in_names, &inputs, &out_names, &mut outputs)?;
            self.api.release_value(outputs[0]);

            let t0 = Instant::now();
            for _ in 0..iters {
                let mut outs = [ptr::null_mut()];
                self.api
                    .run(sess, &in_names, &inputs, &out_names, &mut outs)?;
                self.api.release_value(outs[0]);
            }
            let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters.max(1) as f64);

            self.api.release_value(in_val);
            self.api.release_session(sess);
            Ok(avg_ms)
        })();
        self.api.release_session_options(opts);
        res
    }
}

impl Drop for NpuRuntime {
    fn drop(&mut self) {
        self.api.release_memory_info(self.mem_info);
        self.api.release_env(self.env);
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NpuDtype {
    F32,
    F16,
    Bf16,
}

/// A compiled XDNA2 NPU `MatMulNBits` (Q4_G64) session for a fixed `(M, K, N)` projection.
pub struct NpuMatMulQ4 {
    rt: Arc<NpuRuntime>,
    sess: *mut c_void,
    in_name: CString,
    out_name: CString,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub dtype: NpuDtype,
}

unsafe impl Send for NpuMatMulQ4 {}
unsafe impl Sync for NpuMatMulQ4 {}

impl NpuMatMulQ4 {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rt: Arc<NpuRuntime>,
        m: usize,
        k: usize,
        n: usize,
        w_qs: &[u8],
        w_scales_f32: &[f32],
        dtype: NpuDtype,
        use_ryzenai_custom_ops: bool,
        domain: &str,
        op_type: &str,
    ) -> Result<Self> {
        let elem_type = match dtype {
            NpuDtype::F32 => 1i64,
            NpuDtype::F16 => 10i64,
            NpuDtype::Bf16 => 16i64,
        };
        let model_bytes = onnx_builder::build_matmul_nbits_q4g64_onnx(
            m as i64,
            k as i64,
            n as i64,
            w_qs,
            w_scales_f32,
            elem_type,
            domain,
            op_type,
        );
        let opts = rt.api.create_session_options()?;
        let sess_res = (|| -> Result<*mut c_void> {
            rt.api
                .set_graph_opt_level(opts, GraphOptimizationLevel::EnableAll)?;
            if use_ryzenai_custom_ops {
                let cache_dir = std::env::temp_dir().join("qwen4halo_dd_cache");
                let _ = std::fs::create_dir_all(&cache_dir);
                let dummy_ext = cache_dir.join("dummy_ext.bin");
                if !dummy_ext.exists() {
                    let _ = std::fs::write(&dummy_ext, [0u8; 64]);
                }
                rt.api
                    .add_session_config_entry(opts, "hybrid_opt_execution_mode", "npu")?;
                rt.api
                    .add_session_config_entry(opts, "dd_cache", &cache_dir.to_string_lossy())?;
                rt.api.add_session_config_entry(
                    opts,
                    "external_data_file",
                    &dummy_ext.to_string_lossy(),
                )?;
                rt.api
                    .add_session_config_entry(opts, "hybrid_opt_init_prompt_size", &m.to_string())?;
                rt.api
                    .add_session_config_entry(opts, "hybrid_opt_max_seq_length", &m.to_string())?;
                let custom_dll = rt.api.install_dir.join("deployment").join("onnx_custom_ops.dll");
                rt.api
                    .register_custom_ops_library(opts, &custom_dll)
                    .with_context(|| format!("failed to register {}", custom_dll.display()))?;
            }
            rt.api
                .create_session_from_bytes(rt.env, &model_bytes, opts)
        })();
        rt.api.release_session_options(opts);
        let sess = sess_res?;
        Ok(Self {
            rt,
            sess,
            in_name: CString::new("X")?,
            out_name: CString::new("Y")?,
            m,
            k,
            n,
            dtype,
        })
    }

    pub fn execute_f32(&self, x: &[f32], y: &mut [f32]) -> Result<()> {
        assert_eq!(self.dtype, NpuDtype::F32);
        assert_eq!(x.len(), self.m * self.k);
        assert_eq!(y.len(), self.m * self.n);
        let shape = [self.m as i64, self.k as i64];
        let in_val = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            x.as_ptr() as *mut c_void,
            x.len() * 4,
            &shape,
            ONNXTensorElementDataType::Float,
        )?;
        let out_shape = [self.m as i64, self.n as i64];
        let out_val = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            y.as_mut_ptr() as *mut c_void,
            y.len() * 4,
            &out_shape,
            ONNXTensorElementDataType::Float,
        )?;
        let in_names = [self.in_name.as_ptr()];
        let out_names = [self.out_name.as_ptr()];
        let inputs = [in_val as *const c_void];
        let mut outputs = [out_val];
        let r = self
            .rt
            .api
            .run(self.sess, &in_names, &inputs, &out_names, &mut outputs);
        self.rt.api.release_value(in_val);
        self.rt.api.release_value(out_val);
        r
    }

    pub fn execute_u16(&self, x_u16: &[u16], y_u16: &mut [u16]) -> Result<()> {
        let ort_ty = match self.dtype {
            NpuDtype::F16 => ONNXTensorElementDataType::Float16,
            NpuDtype::Bf16 => ONNXTensorElementDataType::BFloat16,
            NpuDtype::F32 => anyhow::bail!("use execute_f32 for F32 session"),
        };
        assert_eq!(x_u16.len(), self.m * self.k);
        assert_eq!(y_u16.len(), self.m * self.n);
        let shape = [self.m as i64, self.k as i64];
        let in_val = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            x_u16.as_ptr() as *mut c_void,
            x_u16.len() * 2,
            &shape,
            ort_ty,
        )?;
        let out_shape = [self.m as i64, self.n as i64];
        let out_val = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            y_u16.as_mut_ptr() as *mut c_void,
            y_u16.len() * 2,
            &out_shape,
            ort_ty,
        )?;
        let in_names = [self.in_name.as_ptr()];
        let out_names = [self.out_name.as_ptr()];
        let inputs = [in_val as *const c_void];
        let mut outputs = [out_val];
        let r = self
            .rt
            .api
            .run(self.sess, &in_names, &inputs, &out_names, &mut outputs);
        self.rt.api.release_value(in_val);
        self.rt.api.release_value(out_val);
        r
    }
}

impl Drop for NpuMatMulQ4 {
    fn drop(&mut self) {
        self.rt.api.release_session(self.sess);
    }
}

/// A compiled XDNA2 NPU INT8 QDQ `MatMul` session running on `VitisAIExecutionProvider`.
pub struct NpuMatMulQdqI8 {
    rt: Arc<NpuRuntime>,
    sess: *mut c_void,
    in_name: CString,
    out_name: CString,
    pub m: usize,
    pub k: usize,
    pub n: usize,
}

unsafe impl Send for NpuMatMulQdqI8 {}
unsafe impl Sync for NpuMatMulQdqI8 {}

impl NpuMatMulQdqI8 {
    pub fn new(rt: Arc<NpuRuntime>, m: usize, k: usize, n: usize, w_i8: &[i8]) -> Result<Self> {
        let model_bytes = onnx_builder::build_qdq_matmul_i8_onnx(m as i64, k as i64, n as i64, w_i8);
        let opts = rt.api.create_session_options()?;
        let sess_res = (|| -> Result<*mut c_void> {
            rt.api
                .set_graph_opt_level(opts, GraphOptimizationLevel::EnableAll)?;
            rt.api.append_ep(opts, "VitisAI", &[])?;
            rt.api
                .create_session_from_bytes(rt.env, &model_bytes, opts)
        })();
        rt.api.release_session_options(opts);
        let sess = sess_res?;
        Ok(Self {
            rt,
            sess,
            in_name: CString::new("X")?,
            out_name: CString::new("Y")?,
            m,
            k,
            n,
        })
    }

    pub fn execute_f32(&self, x: &[f32], y: &mut [f32]) -> Result<()> {
        assert_eq!(x.len(), self.m * self.k);
        assert_eq!(y.len(), self.m * self.n);
        let shape = [self.m as i64, self.k as i64];
        let in_val = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            x.as_ptr() as *mut c_void,
            x.len() * 4,
            &shape,
            ONNXTensorElementDataType::Float,
        )?;
        let out_shape = [self.m as i64, self.n as i64];
        let out_val = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            y.as_mut_ptr() as *mut c_void,
            y.len() * 4,
            &out_shape,
            ONNXTensorElementDataType::Float,
        )?;
        let in_names = [self.in_name.as_ptr()];
        let out_names = [self.out_name.as_ptr()];
        let inputs = [in_val as *const c_void];
        let mut outputs = [out_val];
        let r = self
            .rt
            .api
            .run(self.sess, &in_names, &inputs, &out_names, &mut outputs);
        self.rt.api.release_value(in_val);
        self.rt.api.release_value(out_val);
        r
    }
}

impl Drop for NpuMatMulQdqI8 {
    fn drop(&mut self) {
        self.rt.api.release_session(self.sess);
    }
}

/// Dynamic-weight INT8 `MatMul(X_i8[M, K], W_i8[K, N]) -> Y[M, N]` compiled once and reused across all layers.
pub struct NpuDynamicMatMulI8 {
    rt: Arc<NpuRuntime>,
    sess: *mut c_void,
    x_name: CString,
    w_name: CString,
    y_name: CString,
    pub m: usize,
    pub k: usize,
    pub n: usize,
}

unsafe impl Send for NpuDynamicMatMulI8 {}
unsafe impl Sync for NpuDynamicMatMulI8 {}

impl NpuDynamicMatMulI8 {
    pub fn new(rt: Arc<NpuRuntime>, m: usize, k: usize, n: usize) -> Result<Self> {
        let model_bytes =
            onnx_builder::build_dynamic_qdq_matmul_i8_onnx(m as i64, k as i64, n as i64);
        let opts = rt.api.create_session_options()?;
        let sess_res = (|| -> Result<*mut c_void> {
            rt.api
                .set_graph_opt_level(opts, GraphOptimizationLevel::EnableAll)?;
            rt.api.append_ep(opts, "VitisAI", &[])?;
            rt.api
                .create_session_from_bytes(rt.env, &model_bytes, opts)
        })();
        rt.api.release_session_options(opts);
        let sess = sess_res?;
        Ok(Self {
            rt,
            sess,
            x_name: CString::new("X")?,
            w_name: CString::new("W")?,
            y_name: CString::new("Y")?,
            m,
            k,
            n,
        })
    }

    pub fn execute_i8(&self, x: &[i8], w: &[i8], y: &mut [f32]) -> Result<()> {
        assert_eq!(x.len(), self.m * self.k);
        assert_eq!(w.len(), self.k * self.n);
        assert_eq!(y.len(), self.m * self.n);
        let sx = [self.m as i64, self.k as i64];
        let sw = [self.k as i64, self.n as i64];
        let sy = [self.m as i64, self.n as i64];
        let vx = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            x.as_ptr() as *mut c_void,
            x.len(),
            &sx,
            ONNXTensorElementDataType::Int8,
        )?;
        let vw = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            w.as_ptr() as *mut c_void,
            w.len(),
            &sw,
            ONNXTensorElementDataType::Int8,
        )?;
        let vy = self.rt.api.create_tensor_with_data(
            self.rt.mem_info,
            y.as_mut_ptr() as *mut c_void,
            y.len() * 4,
            &sy,
            ONNXTensorElementDataType::Float,
        )?;
        let in_names = [self.x_name.as_ptr(), self.w_name.as_ptr()];
        let out_names = [self.y_name.as_ptr()];
        let inputs = [vx as *const c_void, vw as *const c_void];
        let mut outputs = [vy];
        let r = self
            .rt
            .api
            .run(self.sess, &in_names, &inputs, &out_names, &mut outputs);
        self.rt.api.release_value(vx);
        self.rt.api.release_value(vw);
        self.rt.api.release_value(vy);
        r
    }
}

impl Drop for NpuDynamicMatMulI8 {
    fn drop(&mut self) {
        self.rt.api.release_session(self.sess);
    }
}
