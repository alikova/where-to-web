// The only setting to fill in before publishing: where the model weights are on Hugging Face.
// The page loads https://huggingface.co/<HF_USER>/<MODEL_REPO> (folder hf_model/ of this project, uploaded there).
export const CONFIG = {
  HF_USER: "alenkaz",
  MODEL_REPO: "qwen3.5-0.8b-travel-v2-q4f16_1-MLC",
  // WebLLM's prebuilt WebGPU library for Qwen3.5-0.8B (q4f16_1); our weights have exactly its layout
  MODEL_LIB: "https://raw.githubusercontent.com/mlc-ai/binary-mlc-llm-libs/main/web-llm-models/v0_2_87/base/Qwen3.5-0.8B-q4f16_1_cs1k-webgpu.wasm",
  CONTEXT: 16384,
  PYODIDE: "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/",
};
