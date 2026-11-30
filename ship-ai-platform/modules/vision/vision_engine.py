import os
import shutil
import subprocess
import tempfile
import cv2
import numpy as np

try:
    import imageio_ffmpeg
    FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG_EXE = shutil.which("ffmpeg")


def optimize_video(
    input_path: str,
    output_path: str,
    max_sec: int = 15,
    target_fps: int = 12,
    max_side: int = 1280
):
    """
    업로드된 영상을 최대 15초, 12 FPS, 긴 변 1280px 이하로 경량화합니다.
    (RunPod Serverless 페이로드 제한 통과용)
    """
    cap = cv2.VideoCapture(input_path)
    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    scale = min(1.0, max_side / max(width, height))
    new_w = int(round(width * scale)) // 2 * 2
    new_h = int(round(height * scale)) // 2 * 2

    frame_step = max(1, int(round(orig_fps / target_fps)))
    max_frames = int(orig_fps * max_sec)

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), target_fps, (new_w, new_h))

    frame_idx = 0
    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_step == 0:
            if scale < 1.0:
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()


def convert_to_h264(raw_mp4: str, final_mp4: str):
    """웹 브라우저(<video>) 재생 호환을 위해 H.264(libx264)로 변환합니다."""
    if FFMPEG_EXE:
        cmd = [
            FFMPEG_EXE, "-y", "-i", raw_mp4,
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-pix_fmt", "yuv420p", final_mp4
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    else:
        shutil.copyfile(raw_mp4, final_mp4)


def draw_box_with_label(
    img: np.ndarray,
    box_coords: tuple,
    label: str,
    box_color: tuple,
    text_color: tuple = (0, 0, 0),
    thickness: int = 3,
    font_scale: float = 0.8,
    pad_x: int = 6,
    pad_y: int = 6
):
    x1, y1, x2, y2 = box_coords
    cv2.rectangle(img, (x1, y1), (x2, y2), box_color, thickness)

    font = cv2.FONT_HERSHEY_DUPLEX
    font_thickness = max(1, int(round(thickness * 0.65)))
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)

    badge_h = th + baseline + pad_y * 2
    badge_w = tw + pad_x * 2

    if y1 - badge_h >= 0:
        bg_y1, bg_y2 = y1 - badge_h, y1
    else:
        bg_y1, bg_y2 = y1, y1 + badge_h

    bg_x1 = max(0, x1)
    bg_x2 = min(img.shape[1], bg_x1 + badge_w)

    cv2.rectangle(img, (bg_x1, bg_y1), (bg_x2, bg_y2), box_color, -1)
    cv2.putText(
        img, label,
        (bg_x1 + pad_x, bg_y2 - baseline - pad_y),
        font, font_scale, text_color, font_thickness, cv2.LINE_AA
    )


def merge_and_extract_weld_paths(
    res,
    model_names: dict,
    min_area_px: float = 300.0,
    angle_thresh_deg: float = 15.0,
    line_dist_thresh_px: float = 35.0,
    gap_thresh_px: float = 120.0,
    num_waypoints: int = 12
):
    if res.masks is None or len(res.boxes) == 0:
        return []

    seam_items = []
    for idx, box in enumerate(res.boxes):
        cls_id = int(box.cls[0])
        if model_names[cls_id] != "weld_seam":
            continue

        pts = res.masks.xy[idx]
        if len(pts) < 5:
            continue

        pts_f = pts.astype(np.float32)
        if cv2.contourArea(pts_f) < min_area_px:
            continue

        vx, vy, x0, y0 = cv2.fitLine(pts_f, cv2.DIST_L2, 0, 0.01, 0.01)
        vx, vy, x0, y0 = float(vx[0]), float(vy[0]), float(x0[0]), float(y0[0])
        angle = np.degrees(np.arctan2(vy, vx)) % 180.0

        seam_items.append({"pts": pts_f, "angle": angle, "conf": float(box.conf[0])})

    if not seam_items:
        return []

    merged_groups = []
    used = [False] * len(seam_items)

    for i in range(len(seam_items)):
        if used[i]:
            continue

        group_pts = [seam_items[i]["pts"]]
        group_confs = [seam_items[i]["conf"]]
        used[i] = True

        changed = True
        while changed:
            changed = False
            cur_all_pts = np.vstack(group_pts)
            vx, vy, x0, y0 = cv2.fitLine(cur_all_pts, cv2.DIST_L2, 0, 0.01, 0.01)
            vx, vy, x0, y0 = float(vx[0]), float(vy[0]), float(x0[0]), float(y0[0])
            cur_angle = np.degrees(np.arctan2(vy, vx)) % 180.0

            for j in range(len(seam_items)):
                if used[j]:
                    continue
                cand = seam_items[j]
                angle_diff = min(abs(cur_angle - cand["angle"]), 180.0 - abs(cur_angle - cand["angle"]))
                if angle_diff > angle_thresh_deg:
                    continue

                cand_center = np.mean(cand["pts"], axis=0)
                perp_dist = abs((cand_center[0] - x0) * (-vy) + (cand_center[1] - y0) * vx)
                if perp_dist > line_dist_thresh_px:
                    continue

                dists = np.linalg.norm(cur_all_pts[:, None, :] - cand["pts"][None, :, :], axis=-1)
                if np.min(dists) <= gap_thresh_px:
                    group_pts.append(cand["pts"])
                    group_confs.append(cand["conf"])
                    used[j] = True
                    changed = True

        merged_groups.append((group_pts, max(group_confs)))

    h, w = res.orig_img.shape[:2]
    final_paths = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    for poly_list, max_conf in merged_groups:
        int_polys = [p.astype(np.int32) for p in poly_list]
        mask_canvas = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask_canvas, int_polys, 255)
        mask_canvas = cv2.morphologyEx(mask_canvas, cv2.MORPH_OPEN, kernel)

        ys, xs = np.where(mask_canvas > 0)
        if len(xs) < 10:
            continue

        coords = np.column_stack((xs, ys)).astype(np.float32)
        mean_pt = np.mean(coords, axis=0)
        _, eigenvectors = cv2.PCACompute(coords, mean=mean_pt.reshape(1, 2))
        main_dir = eigenvectors[0]

        proj = (coords - mean_pt) @ main_dir
        min_p, max_p = np.min(proj), np.max(proj)
        bins = np.linspace(min_p, max_p, num_waypoints + 1)

        waypoints = []
        for b in range(num_waypoints):
            in_bin = (proj >= bins[b]) & (proj <= bins[b + 1]) if b == num_waypoints - 1 else (proj >= bins[b]) & (proj < bins[b + 1])
            if np.any(in_bin):
                center = np.mean(coords[in_bin], axis=0)
                waypoints.append((int(round(center[0])), int(round(center[1]))))

        if len(waypoints) >= 2:
            final_paths.append({
                "polys": int_polys,
                "waypoints": waypoints,
                "start_pt": waypoints[0],
                "end_pt": waypoints[-1],
                "conf": max_conf
            })

    return final_paths


class ShipyardVisionEngine:
    def __init__(self, yard_model_path: str, weld_model_path: str):
        from ultralytics import YOLO  # 원격 전용 환경에서 import 에러 방지
        self.yard_model = YOLO(yard_model_path)
        self.weld_model = YOLO(weld_model_path)
        self.yard_colors = {
            "block": ((255, 130, 30), (255, 255, 255)),
            "crane": ((230, 210, 0), (0, 0, 0)),
            "worker": ((50, 210, 255), (0, 0, 0)),
            "transporter": ((0, 140, 255), (255, 255, 255)),
            "robot": ((180, 90, 255), (255, 255, 255)),
        }

    @staticmethod
    def _filter_nested_blocks(boxes, model_names: dict, contain_thresh: float = 0.65):
        block_items = []
        other_items = []

        for box in boxes:
            cls_name = model_names[int(box.cls[0])]
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            area = max(1.0, (x2 - x1) * (y2 - y1))
            item = {"box": box, "cls": cls_name, "coords": (x1, y1, x2, y2), "area": area}
            if cls_name == "block":
                block_items.append(item)
            else:
                other_items.append(item)

        block_items.sort(key=lambda x: x["area"], reverse=True)
        kept_blocks = []

        for cand in block_items:
            cx1, cy1, cx2, cy2 = cand["coords"]
            is_nested = False
            for kept in kept_blocks:
                kx1, ky1, kx2, ky2 = kept["coords"]
                inter_w = max(0.0, min(cx2, kx2) - max(cx1, kx1))
                inter_h = max(0.0, min(cy2, ky2) - max(cy1, ky1))
                if ((inter_w * inter_h) / cand["area"]) >= contain_thresh:
                    is_nested = True
                    break
            if not is_nested:
                kept_blocks.append(cand)

        all_items = kept_blocks + other_items
        all_items.sort(key=lambda x: x["area"], reverse=True)
        return [x["box"] for x in all_items]

    def render_frame(self, frame: np.ndarray, mode: str) -> tuple[np.ndarray, dict]:
        h, w = frame.shape[:2]
        scale_factor = max(w, h) / 1000.0
        box_thick = max(2, int(round(2.5 * scale_factor)))
        font_scale = max(0.55, round(0.7 * scale_factor, 2))
        line_thick = max(2, int(round(3.0 * scale_factor)))
        pt_radius = max(5, int(round(6.0 * scale_factor)))

        if mode == "weld":
            res = self.weld_model.predict(source=frame, imgsz=640, conf=0.25, iou=0.5, verbose=False)[0]
            weld_paths = merge_and_extract_weld_paths(res, self.weld_model.names)

            overlay = frame.copy()
            for item in weld_paths:
                for poly in item["polys"]:
                    cv2.fillPoly(overlay, [poly], color=(100, 255, 100))
            vis_img = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

            counts = {"weld_seam": len(weld_paths), "torch": 0, "spark": 0}
            paths_meta = []

            if res.boxes is not None:
                for box in res.boxes:
                    cls_name = self.weld_model.names[int(box.cls[0])]
                    if cls_name == "weld_seam":
                        continue
                    counts[cls_name] = counts.get(cls_name, 0) + 1
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    b_color, t_color = ((255, 210, 0), (0, 0, 0)) if cls_name == "torch" else ((0, 140, 255), (255, 255, 255))
                    draw_box_with_label(vis_img, (x1, y1, x2, y2), f"{cls_name} {conf:.2f}", b_color, t_color, box_thick, font_scale)

            for item in weld_paths:
                all_pts = np.vstack(item["polys"])
                bx1, by1 = np.min(all_pts, axis=0)
                bx2, by2 = np.max(all_pts, axis=0)
                draw_box_with_label(
                    vis_img, (int(bx1), int(by1), int(bx2), int(by2)),
                    f"weld_seam {item['conf']:.2f}", (255, 255, 255), (0, 0, 0), box_thick, font_scale
                )
                pts_arr = np.array(item["waypoints"], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(vis_img, [pts_arr], False, (0, 0, 255), line_thick, cv2.LINE_AA)
                cv2.circle(vis_img, item["start_pt"], pt_radius, (0, 230, 0), -1, cv2.LINE_AA)
                cv2.circle(vis_img, item["end_pt"], pt_radius, (255, 60, 0), -1, cv2.LINE_AA)
                paths_meta.append({
                    "start": list(item["start_pt"]),
                    "end": list(item["end_pt"]),
                    "waypoints": [list(p) for p in item["waypoints"]],
                })

            return vis_img, {"mode": "weld", "counts": counts, "paths": paths_meta}

        else:
            res = self.yard_model.predict(source=frame, imgsz=1280, conf=0.42, iou=0.5, verbose=False)[0]
            vis_img = frame.copy()
            counts = {}

            if res.boxes is not None and len(res.boxes) > 0:
                filtered_boxes = self._filter_nested_blocks(res.boxes, self.yard_model.names, contain_thresh=0.65)
                drawn_badges = []

                for box in filtered_boxes:
                    cls_name = self.yard_model.names[int(box.cls[0])]
                    conf = float(box.conf[0])
                    counts[cls_name] = counts.get(cls_name, 0) + 1
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    b_color, t_color = self.yard_colors.get(cls_name, ((0, 255, 0), (0, 0, 0)))

                    draw_y1 = y1
                    for bx1, by1, bx2, by2 in drawn_badges:
                        if abs(x1 - bx1) < 120 and abs(draw_y1 - by1) < 35:
                            draw_y1 = min(y2 - 10, by2 + 28)

                    if cls_name == "worker":
                        draw_box_with_label(
                            vis_img, (x1, draw_y1, x2, y2), f"W {conf:.2f}",
                            b_color, t_color, max(1, box_thick - 1), max(0.38, round(font_scale * 0.55, 2)), 3, 2
                        )
                    else:
                        draw_box_with_label(
                            vis_img, (x1, draw_y1, x2, y2), f"{cls_name} {conf:.2f}",
                            b_color, t_color, box_thick, font_scale, 5, 5
                        )
                    drawn_badges.append((x1, draw_y1, x1 + 140, draw_y1 + 30))

            return vis_img, {"mode": "yard", "counts": counts}

    def process_image(self, input_path: str, output_path: str, mode: str) -> dict:
        img = cv2.imread(input_path)
        vis_img, meta = self.render_frame(img, mode)
        cv2.imwrite(output_path, vis_img)
        return meta

    def process_video(self, input_path: str, output_path: str, mode: str, max_frames: int | None = None) -> dict:
        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_target = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        tmp_raw = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
        out = cv2.VideoWriter(tmp_raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        max_counts = {}
        last_paths = []
        total_frames = 0

        while cap.isOpened():
            if max_frames is not None and total_frames >= max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break
            vis_img, meta = self.render_frame(frame, mode)
            out.write(vis_img)
            total_frames += 1

            if total_frames % 15 == 0:
                print(f"   -> [{mode}] 진행 중: {total_frames} / {total_target} frames")

            for k, v in meta.get("counts", {}).items():
                max_counts[k] = max(max_counts.get(k, 0), v)
            if meta.get("paths"):
                last_paths = meta["paths"]

        cap.release()
        out.release()

        convert_to_h264(tmp_raw, output_path)
        if os.path.exists(tmp_raw):
            os.remove(tmp_raw)

        result = {"mode": mode, "processed_frames": total_frames, "peak_counts": max_counts}
        if last_paths:
            result["paths"] = last_paths
        return result