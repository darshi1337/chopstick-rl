# Create an isolated Intel XPU environment OUTSIDE the OneDrive-synced repo.
# Repo venvs inside OneDrive can develop reparse-point lock issues on Windows.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_xpu_env.ps1
#
# Optional: -VenvPath C:\path\to\venv

param(
    [string]$VenvPath = "$env:USERPROFILE\chopstick-xpu-venv",
    [string]$UvPath = "$env:APPDATA\Python\Python313\Scripts\uv.exe"
)

$ErrorActionPreference = "Stop"
$env:UV_LINK_MODE = "copy"

Write-Host "Creating venv at $VenvPath"
& $UvPath venv --python 3.12.14 $VenvPath
$python = Join-Path $VenvPath "Scripts\python.exe"

Write-Host "Installing core dependencies"
& $UvPath pip install --python $python `
    numpy==2.2.6 gymnasium==1.0.0 pyyaml tensorboard matplotlib pandas tqdm pytest

Write-Host "Installing PyTorch with Intel XPU support"
& $UvPath pip install --python $python torch==2.10.0 `
    --index-url https://download.pytorch.org/whl/xpu

Write-Host "Installing the project without replacing the XPU torch build"
& $UvPath pip install --python $python --no-deps -e python

& $python -c "import torch; print('torch', torch.__version__); print('xpu_available', torch.xpu.is_available()); assert torch.xpu.is_available(), 'XPU unavailable - check Intel GPU driver'"
Write-Host "XPU environment ready: $python"
