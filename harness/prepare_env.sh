#!/usr/bin/env bash
set -euo pipefail
R="$1"; PROJECT="$2"
export PIP_CACHE_DIR="$R/cache/pip"
python3 -m venv "$R/envs/base"
"$R/envs/base/bin/python" -m pip install -r "$PROJECT/configs/environments/base-freeze.txt" --extra-index-url https://download.pytorch.org/whl/rocm7.2
for item in vista shared; do
 folder="$item"; if [ "$item" = shared ]; then folder=fam; fi
 "$R/envs/base/bin/python" -m pip install --no-deps --target "$R/overlays/$folder" -r "$PROJECT/configs/environments/$item-overlay.txt" --extra-index-url https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/
done
python3 -m venv "$R/envs/cosmos312"
BASE_SITE=$("$R/envs/base/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
COSMOS_SITE=$("$R/envs/cosmos312/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
printf '%s
' "$BASE_SITE" > "$COSMOS_SITE/reviewed-base.pth"
"$R/envs/cosmos312/bin/python" -m pip install --no-deps --target "$R/overlays/cosmos" -r "$PROJECT/configs/environments/cosmos-overlay.txt" --extra-index-url https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/
"$R/envs/cosmos312/bin/python" -m pip install --no-deps -e "$R/sources/cosmos/packages/cosmos-cuda" -e "$R/sources/cosmos/packages/cosmos-oss"
"$R/envs/base/bin/python" -m pip install --no-deps --target "$R/overlays/cv-headless" -r "$PROJECT/configs/environments/cv-headless-overlay.txt"
bash "$R/stage_compat.sh" "$R"
