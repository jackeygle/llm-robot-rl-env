# source this: cluster LLM env (vLLM, torch) + project venv layered on top
source /etc/profile >/dev/null 2>&1
module load scicomp-llm-env/2026.1 >/dev/null 2>&1
# the module's own libstdc++ must win over the (older) system one, or vLLM's libzmq fails to load
_ENVP=$(dirname "$(dirname "$(command -v python)")")
export LD_LIBRARY_PATH="$_ENVP/lib:${LD_LIBRARY_PATH:-}"
_PROJ=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source $_PROJ/.venv/bin/activate
export PYTHONPATH="$_PROJ:${PYTHONPATH:-}"
export PIP_CACHE_DIR=$_PROJ/.cache/pip
export HF_HOME=$_PROJ/.cache/hf
export MPLCONFIGDIR=$_PROJ/.cache/mpl
# models come from the cluster's shared, read-only Hugging Face cache (no downloads)
export HF_HUB_CACHE=/scratch/shareddata/dldata/huggingface-hub-cache/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=$_PROJ/.cache/vllm
export TRITON_CACHE_DIR=$_PROJ/.cache/triton
# JIT kernel builds (flashinfer, triton) link against -lcuda; compute nodes only ship libcuda.so.1
if [ -e /usr/lib64/libcuda.so.1 ] && [ ! -e /usr/lib64/libcuda.so ]; then
  mkdir -p "$_PROJ/.cache/libcuda" && ln -sf /usr/lib64/libcuda.so.1 "$_PROJ/.cache/libcuda/libcuda.so"
  export LIBRARY_PATH="$_PROJ/.cache/libcuda:${LIBRARY_PATH:-}"
fi
