# CVAT 3D LiDAR Auto-Labeling Tool

Focused, non-destructive 3D point cloud cuboid auto-labeling platform natively embedded into CVAT UI (`cvat_ui`) via a slide-over Drawer (`/autolabel/`) and backed by a portable Docker sidecar (`cvat_autolabel`).

> **Note:** The legacy 2D + 3D standalone archive lives separately in `super-ultra-auto-labeling-tool`.

## Quick Start (All-in-One Docker with CVAT)

1. Configure local CVAT credentials in `.env` (gitignored, never commit `.env`):
   ```bash
   cp .env.example .env
   # Set CVAT_USERNAME / CVAT_PASSWORD (or valid CVAT_TOKEN)
   ```

2. Build & deploy `cvat_ui` (with native **Auto Label** Drawer + VF LiDAR 3D overlay) and `cvat_autolabel`:
   ```bash
   # CPU / Apple Silicon / standard Linux:
   ./cvat-ui-integration/build-and-deploy.sh

   # Linux server with NVIDIA GPU (CUDA):
   ./cvat-ui-integration/build-and-deploy.sh --gpu
   ```
   - Routes `http://<cvat-host>:8080/autolabel/` to `cvat_autolabel` via Traefik ([docker-compose.autolabel.yml](cvat-ui-integration/docker-compose.autolabel.yml)).
   - Open any CVAT 3D Task or Job at `http://localhost:8080` and click **Auto Label** in the top bar.

3. Optional host dev mode (`http://127.0.0.1:8766`):
   ```bash
   ./run.sh
   ```

## Capabilities (`det_lidar_3d`)

- **Pose-Frustum-3D Dual-Branch:** KITTI / calibrated point cloud + context image (`yolov8s-seg.pt` + `yolov8s-pose.pt` + L-Shape fitting + 3D MOT).
- **nuScenes 6-Camera LiDAR-First:** 360° 6-camera (`CAM_FRONT*` / `CAM_BACK*`) with `0.20m` BEV voxelized OBB fitting, pedestrian detachment, heavy-vehicle density-weighted track length locking, and open-vocab `yolov8s-worldv2.pt` + offline `clip/ViT-B-32.pt`.
- **360° LiDAR-Only Fallback:** Automatic calibration-free fallback for multi-camera / uncalibrated 1080p tasks with 2-stage front/rear heading disambiguation and configurable `min_vehicle_points` filtering.
- **Track Anchor-Frame Refinement:** Automatically selects each track's best-observed anchor frame (point density, completeness, range, and size consistency) and propagates consistent dimensions, class, and heading across the track while re-anchoring centers on the sensor-facing face.
- **3D Point Cloud Appearance Controls:** Native CVAT Appearance controls for LiDAR point brightness, point size, colormap mode (`Original`, `Distance`, `Height`, `Intensity`), distance range slider with `30m / 50m / 80m / All` presets, height range filter, 3D→2D camera cuboid projection (`Project selected cuboid only`), `Show distance to ego`, and customizable concentric `Show range rings`.
- **Non-Destructive CVAT Merger:** Chunked `PATCH ?action=create`, 3D BEV IoU deduplication, manual-work preservation, pre-upload snapshots, and one-click Surgical Receipt Undo.

## Testing

```bash
./.venv/bin/python -m unittest discover -s tests -v
```
