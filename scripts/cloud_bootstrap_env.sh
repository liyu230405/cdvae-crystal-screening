#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-cdvae}"
PYTHON_VERSION="${PYTHON_VERSION:-3.9}"

if ! command -v conda >/dev/null 2>&1; then
  echo "[cloud] conda not found. Install Miniforge/Miniconda first." >&2
  exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION" pip
fi

conda activate "$ENV_NAME"

python -m pip install --upgrade pip

# Core CUDA stack used by the Windows/WSL experiments.
python -m pip install \
  torch==2.2.0+cu121 \
  torchvision==0.17.0+cu121 \
  torchaudio==2.2.0+cu121 \
  --index-url https://download.pytorch.org/whl/cu121

python -m pip install \
  torch-scatter==2.1.2+pt22cu121 \
  torch-sparse==0.6.18+pt22cu121 \
  -f https://data.pyg.org/whl/torch-2.2.0+cu121.html

python -m pip install \
  torch-geometric==2.0.1 \
  pytorch-lightning==1.3.8 \
  torchmetrics==0.3.2 \
  hydra-core==1.1.0 \
  hydra-joblib-launcher==1.1.5 \
  pymatgen==2024.8.9 \
  ase==3.26.0 \
  smact==2.2.1 \
  wandb \
  tensorboard \
  future \
  protobuf==3.20.3 \
  numpy==1.26.4 \
  pandas \
  scipy \
  scikit-learn \
  matplotlib \
  plotly \
  tqdm \
  p-tqdm \
  python-dotenv

# Lightning 1.3.8 expects older PyYAML. Prefer conda-forge because building the
# old wheel on modern Python stacks can be brittle.
conda install -y -c conda-forge "pyyaml=5.4.1"

python -m pip install -e .

python - <<'PY'
import torch
import torch_geometric
import torch_scatter
import torch_sparse
import pytorch_lightning
import hydra
import pymatgen
import ase
print("[cloud] deps ok")
print("[cloud] cuda:", torch.cuda.is_available(), torch.version.cuda)
print("[cloud] gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY

echo "[cloud] Environment ready: conda activate $ENV_NAME"
