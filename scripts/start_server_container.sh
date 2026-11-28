#!/usr/bin/env bash
# Run on the authorized Ascend server. Exposes one assigned physical card (default: 0).
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
: "${TRUTHGUARD_IMAGE:?Set TRUTHGUARD_IMAGE to the administrator-provided Ascend image}"
docker run -d --name "${TRUTHGUARD_CONTAINER:-truthguard-lab}" \
  --user "${TRUTHGUARD_CONTAINER_USER:-$(id -u):$(id -g)}" --cpus "${TRUTHGUARD_CPUS:-16}" --memory "${TRUTHGUARD_MEMORY:-32g}" --shm-size "${TRUTHGUARD_SHM_SIZE:-4g}" \
  --device "/dev/davinci${TRUTHGUARD_DEVICE:-0}" --device /dev/davinci_manager \
  --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$project_dir:/work" -w /work \
  -e HF_HOME=/work/cache/huggingface -e PIP_CACHE_DIR=/work/cache/pip \
  -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false \
  --entrypoint sleep "$TRUTHGUARD_IMAGE" infinity
