#!/usr/bin/env bash
# 在一台新机器（Mac mini 或 Linux）上装好实测工具。不需要 Homebrew，不需要管理员权限。
# 用法：bash eval/安装.sh        装完后：source eval/.venv/bin/activate
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# 声纹模型要装 PyTorch（几百 MB）。网络慢时可以先跳过：ZOE_SKIP_VOICEPRINT=1 bash 安装.sh
if [ -z "${ZOE_SKIP_VOICEPRINT:-}" ]; then
  if [ "$(uname)" = "Darwin" ]; then
    uv pip install --python .venv/bin/python torch torchaudio "pyannote.audio>=4"
  else
    uv pip install --python .venv/bin/python -r requirements-声纹.txt --index-strategy unsafe-best-match
  fi
fi
command -v ffmpeg >/dev/null 2>&1 || echo "提示：没有找到 ffmpeg，转换录音格式时需要它。"
.venv/bin/python -m pytest -q tests
echo "装好了。"
