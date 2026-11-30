#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTOLABEL_ROOT="${AUTOLABEL_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
CVAT_DIR="${CVAT_DIR:-/Users/hung/cvat-day2}"
VF_PATCH="${VF_PATCH:-/Users/hung/cvat-vf-overlay/vf-ego-vehicle.patch}"
UI_IMAGE_TAG="${CVAT_AUTOLABEL_UI_IMAGE:-sual/cvat-ui:v2.74.1-vf-autolabel}"
BACKEND_IMAGE_TAG="${CVAT_AUTOLABEL_BACKEND_IMAGE:-sual/cvat-lidar-3d-backend:latest}"
DASHBOARD_URL="${AUTOLABEL_DASHBOARD_URL:-/autolabel}"
TORCH_VARIANT="${TORCH_VARIANT:-cpu}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"

BUILD_ONLY=0
BUILD_UI=1
BUILD_BACKEND=1
APPLY_VF=1
USE_GPU=0

for arg in "$@"; do
  case "$arg" in
    --build-only)
      BUILD_ONLY=1
      ;;
    --ui-only)
      BUILD_BACKEND=0
      ;;
    --backend-only)
      BUILD_UI=0
      ;;
    --gpu)
      USE_GPU=1
      if [ "$TORCH_VARIANT" = "cpu" ]; then
        TORCH_VARIANT="cu124"
      fi
      ;;
    --no-vf)
      APPLY_VF=0
      ;;
    -h|--help)
      cat <<'USAGE'
Usage: ./build-and-deploy.sh [options]

Options:
  --build-only     Build Docker image(s) without running docker compose up
  --ui-only        Build & deploy only cvat_ui
  --backend-only   Build & deploy only cvat_autolabel backend
  --gpu            Build PyTorch CUDA image (cu124 default) and enable NVIDIA GPU passthrough
  --no-vf          Skip applying vf-ego-vehicle.patch onto cvat-ui/cvat-canvas3d

Environment overrides:
  CVAT_DIR                       Path to CVAT v2.74.1 source & docker-compose.yml (default: /Users/hung/cvat-day2)
  VF_PATCH                       Path to vf-ego-vehicle.patch (default: /Users/hung/cvat-vf-overlay/vf-ego-vehicle.patch)
  CVAT_AUTOLABEL_UI_IMAGE        UI image tag (default: sual/cvat-ui:v2.74.1-vf-autolabel)
  CVAT_AUTOLABEL_BACKEND_IMAGE   Backend image tag (default: sual/autolabel-backend:latest)
  AUTOLABEL_DASHBOARD_URL        Dashboard URL baked into cvat-ui (default: /autolabel)
  TORCH_VARIANT                  cpu (default) or cu121/cu124/cu126
  TORCH_INDEX_URL                Optional custom PyTorch wheel index URL
USAGE
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

if [ ! -f "$CVAT_DIR/docker-compose.yml" ]; then
  echo "CVAT compose file not found: $CVAT_DIR/docker-compose.yml" >&2
  exit 1
fi

STAGE_DIR=""
cleanup() {
  if [ -n "$STAGE_DIR" ] && [ -d "$STAGE_DIR" ]; then
    rm -rf "$STAGE_DIR"
  fi
}
trap cleanup EXIT

if [ "$BUILD_UI" -eq 1 ]; then
  if [ ! -d "$CVAT_DIR/cvat-ui" ]; then
    echo "CVAT UI source directory not found: $CVAT_DIR/cvat-ui" >&2
    exit 1
  fi

  STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sual-cvat-ui-build.XXXXXX")"

  echo "[UI 1/5] Staging CVAT frontend packages from $CVAT_DIR into $STAGE_DIR..."
  cp "$CVAT_DIR/.yarnrc.yml" "$CVAT_DIR/package.json" "$CVAT_DIR/yarn.lock" "$STAGE_DIR/"
  for pkg in cvat-data cvat-core cvat-canvas cvat-canvas3d cvat-ui; do
    cp -R "$CVAT_DIR/$pkg" "$STAGE_DIR/$pkg"
  done
  rm -rf "$STAGE_DIR"/*/node_modules "$STAGE_DIR/cvat-ui/dist"

  git -C "$STAGE_DIR" init -q
  git -C "$STAGE_DIR" config user.email "builder@local"
  git -C "$STAGE_DIR" config user.name "Builder"
  git -C "$STAGE_DIR" add -A
  git -C "$STAGE_DIR" commit -q -m "base"

  if [ "$APPLY_VF" -eq 1 ] && [ -f "$VF_PATCH" ]; then
    echo "[UI 2/5] Applying VF LiDAR 3D overlay patch: $VF_PATCH"
    git -C "$STAGE_DIR" apply --check "$VF_PATCH"
    git -C "$STAGE_DIR" apply "$VF_PATCH"
  else
    echo "[UI 2/5] Skipping VF LiDAR 3D overlay patch (disabled or not found)."
  fi

  echo "[UI 3/5] Applying native Auto Label Drawer UI integration..."
  mkdir -p "$STAGE_DIR/cvat-ui/src/components/common"
  cp "$SCRIPT_DIR/src/components/common/auto-label-button.tsx" \
     "$STAGE_DIR/cvat-ui/src/components/common/auto-label-button.tsx"
  git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/autolabel-ui.patch"
  git -C "$STAGE_DIR" apply "$SCRIPT_DIR/autolabel-ui.patch"

  if [ -f "$SCRIPT_DIR/point-cloud-appearance.patch" ]; then
    echo "[UI 4/5] Applying 3D Point Cloud Appearance controls patch..."
    if git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/point-cloud-appearance.patch"; then
      git -C "$STAGE_DIR" apply "$SCRIPT_DIR/point-cloud-appearance.patch"
    elif [ "$APPLY_VF" -eq 0 ]; then
      echo "WARNING: point-cloud-appearance.patch requires VF patch (--no-vf was set); skipping." >&2
    else
      echo "ERROR: point-cloud-appearance.patch failed to apply." >&2
      exit 1
    fi
  fi

  cp "$SCRIPT_DIR/Dockerfile.cvat-ui" "$STAGE_DIR/Dockerfile.cvat-ui"

  echo "[UI 5/5] Building UI image $UI_IMAGE_TAG (dashboard URL: $DASHBOARD_URL)..."
  docker build \
    --file "$STAGE_DIR/Dockerfile.cvat-ui" \
    --build-arg "REACT_APP_AUTOLABEL_DASHBOARD_URL=$DASHBOARD_URL" \
    --tag "$UI_IMAGE_TAG" \
    "$STAGE_DIR"
fi

if [ "$BUILD_BACKEND" -eq 1 ]; then
  echo "[Backend] Building image $BACKEND_IMAGE_TAG (TORCH_VARIANT=$TORCH_VARIANT)..."
  docker build \
    --file "$AUTOLABEL_ROOT/Dockerfile.backend" \
    --build-arg "TORCH_VARIANT=$TORCH_VARIANT" \
    --build-arg "TORCH_INDEX_URL=$TORCH_INDEX_URL" \
    --tag "$BACKEND_IMAGE_TAG" \
    "$AUTOLABEL_ROOT"
fi

if [ "$BUILD_ONLY" -eq 1 ]; then
  echo "--build-only set; skipping docker compose deploy."
  exit 0
fi

COMPOSE_FILES=(-f "$CVAT_DIR/docker-compose.yml" -f "$SCRIPT_DIR/docker-compose.autolabel.yml")
SERVICES=()
if [ "$BUILD_UI" -eq 1 ]; then
  SERVICES+=(cvat_ui)
fi
if [ "$BUILD_BACKEND" -eq 1 ]; then
  SERVICES+=(cvat_autolabel)
fi

if [ "$USE_GPU" -eq 1 ]; then
  COMPOSE_FILES+=(-f "$SCRIPT_DIR/docker-compose.autolabel.gpu.yml")
fi

POSE_FRUSTUM_HOST_DIR="${AUTOLABEL_POSE_FRUSTUM_HOST_DIR:-}"
if [ -z "$POSE_FRUSTUM_HOST_DIR" ]; then
  if [ -d "$AUTOLABEL_ROOT/pose-frustum-3d/pose_frustum" ]; then
    POSE_FRUSTUM_HOST_DIR="$AUTOLABEL_ROOT/pose-frustum-3d"
  elif [ -d "$AUTOLABEL_ROOT/../pose-frustum-3d/pose_frustum" ]; then
    POSE_FRUSTUM_HOST_DIR="$(cd "$AUTOLABEL_ROOT/../pose-frustum-3d" && pwd)"
  fi
fi
if [ -n "$POSE_FRUSTUM_HOST_DIR" ] && [ -d "$POSE_FRUSTUM_HOST_DIR" ]; then
  COMPOSE_FILES+=(-f "$SCRIPT_DIR/docker-compose.autolabel.pose-frustum.yml")
  export AUTOLABEL_POSE_FRUSTUM_HOST_DIR="$POSE_FRUSTUM_HOST_DIR"
fi

export AUTOLABEL_ROOT
export CVAT_AUTOLABEL_UI_IMAGE="$UI_IMAGE_TAG"
export CVAT_AUTOLABEL_BACKEND_IMAGE="$BACKEND_IMAGE_TAG"

echo "[Deploy] Starting ${SERVICES[*]} via Docker Compose..."
docker compose "${COMPOSE_FILES[@]}" up -d --no-deps --pull never "${SERVICES[@]}"

echo "Done! Services deployed: ${SERVICES[*]}"
