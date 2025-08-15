export UV_TORCH_BACKEND=cu126
if [ ! -d .arc ]; then
    uv venv --no-project --relocatable --python 3.11 .arc
    source .arc/bin/activate
fi
uv pip install --link-mode=copy packaging setuptools wheel
uv pip install --link-mode=copy torch==2.6.0
uv pip install --link-mode=copy awscli pydantic
uv pip install --link-mode=copy --no-build-isolation axolotl[deepspeed,flash-attn,vllm]