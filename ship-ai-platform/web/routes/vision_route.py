# web/routes/vision_route.py
import base64
import json
import os
import threading
import time
import uuid
import requests
import urllib3
from datetime import datetime, timedelta
from pathlib import Path
from dotenv import load_dotenv
from flask import (
    Blueprint,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)

from modules.vision.vision_engine import ShipyardVisionEngine, optimize_video
from web.models import (
    B2BCompanyLocation,
    B2BDaehanMaterial,
    B2BDonghaeWorker,
    B2BHankookEquipment,
    ErpBlockMaster,
    ErpBranch,
    ErpCompany,
    RobotExecution,
    User,
    VisionAnalysis,
    VisionDetection,
    VisionInspection,
    WorkOrder,
    db,
)

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

vision_bp = Blueprint("vision", __name__, url_prefix="/vision")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=True)

# .env에서 VISION_USE_LOCAL=true 설정 시 로컬 모델 실행, 기본값은 False (RunPod Serverless 호출)
USE_LOCAL_ENGINE = os.getenv("VISION_USE_LOCAL", "false").strip().lower() in ("1", "true", "yes")
LOCAL_YARD_MODEL = os.getenv("LOCAL_YARD_MODEL", r"C:\vision\detect_best.pt").strip()
LOCAL_WELD_MODEL = os.getenv("LOCAL_WELD_MODEL", r"C:\vision\seg_best.pt").strip()
LOCAL_SAMPLE_DIR = os.getenv("LOCAL_SAMPLE_DIR", r"C:\vision\samples").strip()

RUNPOD_ENDPOINT_ID = (os.getenv("RUNPOD_ENDPOINT_ID") or "").strip()
RUNPOD_API_KEY = (os.getenv("RUNPOD_API_KEY") or "").strip()
RUNPOD_RUNSYNC_URL = (
    f"https://api.runpod.ai/v2/{RUNPOD_ENDPOINT_ID}/runsync" if RUNPOD_ENDPOINT_ID else ""
)
RUNPOD_STATUS_URL = (
    f"https://api.runpod.ai/v2/{RUNPOD_ENDPOINT_ID}/status" if RUNPOD_ENDPOINT_ID else ""
)

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

_ENGINE_LOCK = threading.Lock()
_LOCAL_ENGINE: ShipyardVisionEngine | None = None

_RUNPOD_STATE_LOCK = threading.Lock()
_RUNPOD_STATE: dict = {
    "stage": "yard",
    "bay_id": "",
    "image_bytes": b"",
    "detection_data": {"image": {"width": 1280, "height": 720}, "source": "WAIT", "predictions": []},
    "updated_at": 0.0,
}
_CAMERA_RUNPOD_STATES: dict[str, dict] = {}

_TRACKER_LOCK = threading.Lock()
_SEEN_JOINT_TRACKER_KEYS: set[tuple[str, int]] = set()
_SEEN_OCR_KEYS: set[tuple[str, str]] = set()
_CAMERA_AUTOSAVE_LOCK = threading.Lock()
_LAST_CAMERA_AUTOSAVE_TS: dict[str, float] = {}
AUTOSAVE_COOLDOWN_SEC = 10.0
_LAST_MANUAL_SAVE_TS: dict[str, float] = {}
MANUAL_SAVE_COOLDOWN_SEC = 3.0

MAX_DISK_FILES_PER_FOLDER = 40
RECORDS_PER_PAGE = 5
VISION_CAPTURE_DIR = Path(__file__).resolve().parents[1] / "static" / "captures"

CLASS_LABEL_KO = {
    "weld_joint": "용접선",
    "weld_seam": "용접선",
    "ship_block": "선박블록",
    "block": "선박블록",
    "transporter": "트랜스포터",
    "crane": "크레인",
    "worker": "작업자",
    "spark": "용접스파크",
    "torch": "용접토치",
    "robot": "용접로봇",
}


def _get_local_engine() -> ShipyardVisionEngine:
    global _LOCAL_ENGINE
    with _ENGINE_LOCK:
        if _LOCAL_ENGINE is None:
            _LOCAL_ENGINE = ShipyardVisionEngine(LOCAL_YARD_MODEL, LOCAL_WELD_MODEL)
    return _LOCAL_ENGINE


def _resolve_sample_path(sample_dir: str, sample_name: str) -> str | None:
    exact_path = os.path.join(sample_dir, sample_name)
    if os.path.exists(exact_path):
        return exact_path

    stem, req_ext = os.path.splitext(sample_name)
    for ext in (".png", ".jpg", ".jpeg", ".webp", ".mp4", ".avi", ".mov"):
        cand = os.path.join(sample_dir, stem + ext)
        if os.path.exists(cand):
            return cand

    if req_ext.lower() in VIDEO_EXTS and os.path.isdir(sample_dir):
        for fname in os.listdir(sample_dir):
            if os.path.splitext(fname)[1].lower() in VIDEO_EXTS:
                return os.path.join(sample_dir, fname)
    return None


def _call_runpod_worker(
    mode: str,
    source_type: str,
    file_path: str | None = None,
    sample_name: str | None = None,
) -> dict:
    if not RUNPOD_RUNSYNC_URL or not RUNPOD_API_KEY:
        raise RuntimeError(".env 파일에 RUNPOD_ENDPOINT_ID 또는 RUNPOD_API_KEY가 설정되지 않았습니다.")

    payload_input: dict = {
        "mode": mode,
        "source_type": source_type,
    }
    if source_type.startswith("sample"):
        payload_input["sample_name"] = sample_name
    else:
        with open(file_path, "rb") as f:
            payload_input["file_b64"] = base64.b64encode(f.read()).decode("utf-8")

    headers = {
        "Authorization": f"Bearer {RUNPOD_API_KEY}",
        "Content-Type": "application/json",
    }

    res = requests.post(RUNPOD_RUNSYNC_URL, headers=headers, json={"input": payload_input}, timeout=180)
    res.raise_for_status()
    data = res.json()

    job_id = data.get("id")
    for _ in range(45):
        if data.get("status") not in ("IN_QUEUE", "IN_PROGRESS"):
            break
        time.sleep(2)
        st = requests.get(f"{RUNPOD_STATUS_URL}/{job_id}", headers=headers, timeout=30)
        st.raise_for_status()
        data = st.json()

    if data.get("status") != "COMPLETED":
        raise RuntimeError(f"RunPod 추론 실패: {data.get('status')}")

    output = data.get("output") or {}
    if "error" in output:
        raise RuntimeError(str(output["error"]))
    return output


def _build_predictions_from_summary(summary: dict) -> list[dict]:
    """신규 엔진 summary를 기존 DB 적재 및 Agent 참조용 predictions 포맷으로 변환"""
    counts = summary.get("peak_counts") or summary.get("counts") or {}
    paths = summary.get("paths") or []
    preds: list[dict] = []

    for cls_name, cnt in counts.items():
        mapped_cls = "weld_joint" if cls_name == "weld_seam" else cls_name
        for idx in range(int(cnt)):
            item: dict = {
                "class": mapped_cls,
                "class_ko": CLASS_LABEL_KO.get(mapped_cls, mapped_cls),
                "confidence": 0.95,
                "box": {},
            }
            if mapped_cls == "weld_joint" and idx < len(paths):
                item["centerline_waypoints"] = paths[idx].get("waypoints", [])
            preds.append(item)
    return preds


def _get_default_work_id() -> int | None:
    try:
        wo = WorkOrder.query.order_by(WorkOrder.work_id.desc()).first()
        if wo:
            return wo.work_id
    except Exception:
        pass
    return None


def _prune_old_disk_files(folder: Path, max_keep: int = MAX_DISK_FILES_PER_FOLDER):
    if not folder.exists():
        return
    try:
        files = sorted(
            (p for p in folder.iterdir() if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old_file in files[max_keep:]:
            old_file.unlink(missing_ok=True)
    except Exception:
        pass


def _extract_valid_ocr_text(predictions: list[dict]) -> str | None:
    for p in predictions:
        raw = str(p.get("block_id") or p.get("ocr_text") or p.get("ocr_id") or "").strip()
        if raw and raw.lower() not in ("scanning...", "none", "null", "-"):
            return raw[:100]
    return None


def _format_detected_objects_ko(dets: list) -> str:
    if not dets:
        return "객체 없음"
    counts: dict[str, int] = {}
    for d in dets:
        raw = (d.class_name or "unknown").lower()
        label = CLASS_LABEL_KO.get(raw, d.class_name or "객체")
        counts[label] = counts.get(label, 0) + 1
    return ", ".join(f"{k} {v}" for k, v in counts.items())


def _query_inspections_paginated(
    page: int = 1,
    per_page: int = RECORDS_PER_PAGE,
    camera_filter: str = "ALL",
    date_filter: str = "",
    keyword: str = "",
    branch_filter: str = "ALL",
) -> dict:
    try:
        page = max(1, int(page))
    except Exception:
        page = 1

    base_q = (
        db.session.query(VisionInspection, VisionAnalysis, WorkOrder)
        .join(VisionAnalysis, VisionInspection.analysis_id == VisionAnalysis.analysis_id)
        .outerjoin(WorkOrder, VisionInspection.work_id == WorkOrder.work_id)
    )
    if camera_filter and camera_filter != "ALL":
        base_q = base_q.filter(VisionAnalysis.camera_code == camera_filter)
    if branch_filter and branch_filter != "ALL":
        base_q = base_q.filter(WorkOrder.work_region == branch_filter)
    if date_filter:
        try:
            d0 = datetime.strptime(date_filter.strip(), "%Y-%m-%d")
            base_q = base_q.filter(
                VisionInspection.created_at >= d0,
                VisionInspection.created_at < d0 + timedelta(days=1),
            )
        except Exception:
            pass
    if keyword:
        kw = f"%{keyword.strip()}%"
        base_q = base_q.filter(
            db.or_(
                VisionAnalysis.camera_code.ilike(kw),
                VisionInspection.ocr_text.ilike(kw),
                WorkOrder.block_code.ilike(kw),
                WorkOrder.work_no.ilike(kw),
            )
        )

    total_count = base_q.count()
    total_pages = max(1, (total_count + per_page - 1) // per_page)
    page = min(page, total_pages)
    rows = (
        base_q.order_by(VisionInspection.inspection_id.desc())
        .offset((page - 1) * per_page)
        .limit(per_page)
        .all()
    )

    analysis_ids = [ana.analysis_id for _, ana, _ in rows]
    det_map: dict[int, list] = {}
    if analysis_ids:
        for det in VisionDetection.query.filter(VisionDetection.analysis_id.in_(analysis_ids)).all():
            det_map.setdefault(det.analysis_id, []).append(det)

    items = []
    for insp, ana, wo in rows:
        dets = det_map.get(ana.analysis_id, [])
        items.append({
            "inspection_id": insp.inspection_id,
            "analysis_id": ana.analysis_id,
            "camera_code": ana.camera_code,
            "work_no": wo.work_no if wo else "-",
            "block_code": wo.block_code if wo else "-",
            "ocr_text": insp.ocr_text or "-",
            "detected_summary": _format_detected_objects_ko(dets),
            "safety_clearance_yn": insp.safety_clearance_yn,
            "inspection_status": insp.inspection_status,
            "created_at": insp.created_at.strftime("%Y-%m-%d %H:%M") if insp.created_at else "-",
        })

    return {
        "items": items,
        "page": page,
        "total_pages": total_pages,
        "total_count": total_count,
    }


# ---------------------------------------------------------------------
# 1. 현장 관제 메인 페이지 (/vision/)
# ---------------------------------------------------------------------
@vision_bp.route("/")
def index():
    if "user_id" not in session:
        flash("해당 서비스는 로그인 후 이용하실 수 있습니다.", "warning")
        return redirect(url_for("auth.login"))

    user = User.query.get_or_404(session["user_id"])
    robots = RobotExecution.query.order_by(RobotExecution.robot_exec_id.asc()).all()
    branches = ErpBranch.query.filter_by(status_code="ACTIVE").order_by(ErpBranch.branch_code.asc()).all()
    initial_records = _query_inspections_paginated(page=1, per_page=RECORDS_PER_PAGE)

    active_orders_raw = (
        WorkOrder.query
        .filter(WorkOrder.status_code.in_(["IN_PROGRESS", "READY"]))
        .order_by(WorkOrder.work_id.desc())
        .all()
    )
    all_orders_summary = [
        {
            "work_id": wo.work_id,
            "work_no": wo.work_no,
            "work_title": wo.work_title,
            "ship_code": wo.ship_code,
            "block_code": wo.block_code,
            "work_region": wo.work_region,
            "work_zone": wo.work_zone,
            "process_code": wo.process_code,
            "material_grade": wo.material_grade,
            "thickness_mm": float(wo.thickness_mm) if wo.thickness_mm is not None else 0.0,
            "weld_position": wo.weld_position,
            "status_code": wo.status_code,
        }
        for wo in active_orders_raw
    ]

    all_blocks = ErpBlockMaster.query.order_by(ErpBlockMaster.ship_code.asc(), ErpBlockMaster.block_id.asc()).all()

    branch_cards = []
    for br in branches:
        br_orders = [o for o in all_orders_summary if o["work_region"] == br.branch_code]
        br_blocks = [b for b in all_blocks if b.branch_code == br.branch_code]

        if br_orders:
            primary_ship = br_orders[0]["ship_code"]
            primary_block = br_orders[0]["block_code"]
            primary_work_id = br_orders[0]["work_id"]
        elif br_blocks:
            primary_ship = br_blocks[0].ship_code
            primary_block = br_blocks[0].block_id
            primary_work_id = active_orders_raw[0].work_id if active_orders_raw else (_get_default_work_id() or 0)
        else:
            primary_ship = "-"
            primary_block = "-"
            primary_work_id = active_orders_raw[0].work_id if active_orders_raw else (_get_default_work_id() or 0)

        branch_cards.append({
            "branch_code": br.branch_code,
            "branch_name": br.branch_name,
            "region_name": br.region_name,
            "address": br.address or "",
            "camera_code": br.camera_code or f"CAM-{br.branch_code}",
            "primary_ship": primary_ship,
            "primary_block": primary_block,
            "primary_work_id": primary_work_id,
            "active_order_count": len(br_orders),
            "orders": br_orders,
        })

    selected_branch = request.args.get("branch", "").strip()
    if not selected_branch and branch_cards:
        selected_branch = branch_cards[0]["branch_code"]
    current_card = next((c for c in branch_cards if c["branch_code"] == selected_branch), branch_cards[0] if branch_cards else None)

    coords = [(float(b.latitude), float(b.longitude)) for b in branches if b.latitude is not None and b.longitude is not None]
    map_center = [
        round(sum(c[0] for c in coords) / len(coords), 4),
        round(sum(c[1] for c in coords) / len(coords), 4),
    ] if coords else [35.18, 129.07]

    return render_template(
        "service/vision.html",
        map_center=map_center,
        me=user,
        initial_records=initial_records,
        robots=robots,
        branches=branches,
        branch_cards=branch_cards,
        current_card=current_card,
        active_orders=all_orders_summary,
        selected_branch=selected_branch,
    )


# ---------------------------------------------------------------------
# 2. 듀얼 모드(관제 / 용접) 추론 및 결과 다운로드 API
# ---------------------------------------------------------------------
@vision_bp.route("/infer", methods=["POST"])
def infer_vision():
    """
    관제모드(yard) / 용접모드(weld) 전환, 샘플 영상·이미지 실행, 사용자 파일 업로드를 처리합니다.
    """
    upload_dir = os.path.join(current_app.static_folder, "uploads")
    result_dir = os.path.join(current_app.static_folder, "results")
    os.makedirs(upload_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    task_id = uuid.uuid4().hex[:8]
    temp_files = []

    try:
        if request.files and "file" in request.files:
            file_storage = request.files["file"]
            mode = request.form.get("mode", "yard").lower()
            bay_id = request.form.get("bay_id", "BAY-01")
            source_type = "upload"
            sample_name = None
        else:
            data = request.get_json(silent=True) or {}
            mode = data.get("mode", "yard").lower()
            bay_id = data.get("bay_id", "BAY-01")
            source_type = data.get("source_type", "sample_video")
            sample_name = data.get("sample_name", "sample_composite.mp4")

        if mode not in ("yard", "weld"):
            mode = "yard"

        is_video = False
        target_input_path = None
        effective_source_type = source_type

        if source_type == "upload":
            orig_name = file_storage.filename or f"upload_{task_id}.png"
            ext = os.path.splitext(orig_name)[1].lower()

            if ext in VIDEO_EXTS:
                raw_path = os.path.join(upload_dir, f"raw_{task_id}{ext}")
                file_storage.save(raw_path)
                temp_files.append(raw_path)

                is_video = True
                effective_source_type = "upload_video"
                opt_path = os.path.join(upload_dir, f"opt_{task_id}.mp4")
                optimize_video(raw_path, opt_path, max_sec=15, target_fps=12, max_side=1280)
                temp_files.append(opt_path)
                target_input_path = opt_path

            elif ext in IMAGE_EXTS:
                raw_path = os.path.join(upload_dir, f"raw_{task_id}{ext}")
                file_storage.save(raw_path)
                temp_files.append(raw_path)

                is_video = False
                effective_source_type = "upload_image"
                target_input_path = raw_path

            else:
                return jsonify({
                    "status": "error",
                    "message": f"지원하지 않는 파일 형식입니다: {ext} (지원: PNG, JPG, WEBP, MP4 등)"
                }), 400
        else:
            is_video = (source_type == "sample_video")
            if USE_LOCAL_ENGINE:
                sample_path = _resolve_sample_path(LOCAL_SAMPLE_DIR, sample_name)
                if not sample_path:
                    return jsonify({
                        "status": "error",
                        "message": f"샘플 파일을 찾을 수 없습니다: {os.path.join(LOCAL_SAMPLE_DIR, sample_name)}"
                    }), 404

                if is_video:
                    opt_sample_path = os.path.join(upload_dir, f"opt_sample_{task_id}.mp4")
                    optimize_video(sample_path, opt_sample_path, max_sec=15, target_fps=12, max_side=1280)
                    temp_files.append(opt_sample_path)
                    target_input_path = opt_sample_path
                else:
                    target_input_path = sample_path

        out_ext = ".mp4" if is_video else ".jpg"
        result_filename = f"res_{mode}_{task_id}{out_ext}"
        result_save_path = os.path.join(result_dir, result_filename)
        infer_t0 = time.time()

        if USE_LOCAL_ENGINE:
            engine = _get_local_engine()
            if is_video:
                summary = engine.process_video(target_input_path, result_save_path, mode=mode, max_frames=None)
            else:
                summary = engine.process_image(target_input_path, result_save_path, mode=mode)
        else:
            output = _call_runpod_worker(
                mode=mode,
                source_type=effective_source_type,
                file_path=target_input_path,
                sample_name=sample_name,
            )
            with open(result_save_path, "wb") as f:
                f.write(base64.b64decode(output["result_b64"]))
            summary = output.get("summary", {})

        _prune_old_disk_files(Path(result_dir), max_keep=MAX_DISK_FILES_PER_FOLDER)

        summary["bay_id"] = bay_id
        summary["engine"] = "LOCAL_CPU" if USE_LOCAL_ENGINE else "RUNPOD_SERVERLESS"
        summary["elapsed_sec"] = round(time.time() - infer_t0, 2)

        # 기존 DB 스냅샷 저장 및 /vision/detections 호환 상태 갱신
        preds = _build_predictions_from_summary(summary)
        img_bytes = b""
        if not is_video and os.path.exists(result_save_path):
            img_bytes = Path(result_save_path).read_bytes()

        preview_url = f"/static/results/{result_filename}"
        download_url = f"/vision/download/{result_filename}"
        det_payload = {
            "image": {"width": 1280, "height": 720},
            "source": summary["engine"],
            "stage": mode,
            "mode": mode,
            "bay_id": bay_id,
            "is_video": is_video,
            "preview_url": preview_url,
            "download_url": download_url,
            "predictions": preds,
            "summary": summary,
        }
        now_ts = time.time()
        with _RUNPOD_STATE_LOCK:
            _RUNPOD_STATE["stage"] = mode
            _RUNPOD_STATE["bay_id"] = bay_id
            _RUNPOD_STATE["image_bytes"] = img_bytes
            _RUNPOD_STATE["detection_data"] = det_payload
            _RUNPOD_STATE["updated_at"] = now_ts
            if bay_id:
                _CAMERA_RUNPOD_STATES[bay_id] = {
                    "stage": mode,
                    "bay_id": bay_id,
                    "image_bytes": img_bytes,
                    "detection_data": det_payload,
                    "updated_at": now_ts,
                }

        return jsonify({
            "status": "ok",
            "mode": mode,
            "is_video": is_video,
            "preview_url": f"/static/results/{result_filename}",
            "download_url": f"/vision/download/{result_filename}",
            "summary": summary,
        })

    except Exception as e:
        print("❌ Vision 추론 에러:", e)
        return jsonify({"status": "error", "message": str(e)}), 500

    finally:
        for p in temp_files:
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


@vision_bp.route("/download/<filename>", methods=["GET"])
def download_result(filename):
    result_dir = os.path.join(current_app.static_folder, "results")
    return send_from_directory(result_dir, filename, as_attachment=True)


@vision_bp.route("/detections", methods=["GET"])
def get_detections():
    req_bay = (request.args.get("bay_id") or "").strip()
    with _RUNPOD_STATE_LOCK:
        if req_bay:
            cam_state = _CAMERA_RUNPOD_STATES.get(req_bay)
            if cam_state:
                return jsonify(cam_state["detection_data"])
            return jsonify({
                "image": {"width": 1280, "height": 720},
                "source": "WAIT",
                "bay_id": req_bay,
                "predictions": [],
            })
        return jsonify(_RUNPOD_STATE["detection_data"])


# ---------------------------------------------------------------------
# 3. 야드 및 협력사 위치 지도 API (기존 유지)
# ---------------------------------------------------------------------
@vision_bp.route("/api/map-markers", methods=["GET"])
def get_map_markers():
    if "user_id" not in session:
        return jsonify({"status": "ERROR"}), 401

    user = User.query.get_or_404(session["user_id"])
    can_see_partners = (user.can_access_erp == "Y" or user.role in ("ADMIN", "MANAGER"))

    active_branches = (
        ErpBranch.query
        .filter(ErpBranch.status_code == "ACTIVE", ErpBranch.latitude.isnot(None))
        .order_by(ErpBranch.branch_code.asc())
        .all()
    )

    hq_branches = [
        {
            "branch_code": br.branch_code,
            "branch_name": br.branch_name,
            "region": br.region_name,
            "lat": float(br.latitude),
            "lng": float(br.longitude),
            "address": br.address or "",
            "camera_code": br.camera_code or f"CAM-{br.branch_code}",
        }
        for br in active_branches
    ]

    partner_markers = []
    if can_see_partners:
        active_hq_contracts = (
            ErpCompany.query
            .filter(ErpCompany.company_type != "HQ", ErpCompany.contract_status == "ACTIVE")
            .all()
        )
        active_company_map = {c.company_code: c for c in active_hq_contracts}
        if active_company_map:
            try:
                pg_locations = (
                    B2BCompanyLocation.query
                    .filter(B2BCompanyLocation.partner_id.in_(active_company_map.keys()))
                    .all()
                )
                daehan_items = B2BDaehanMaterial.query.all()
                donghae_workers = B2BDonghaeWorker.query.all()
                hankook_equips = B2BHankookEquipment.query.all()

                for loc in pg_locations:
                    hq_comp = active_company_map.get(loc.partner_id)
                    my_mats = [m for m in daehan_items if m.partner_id == loc.partner_id]
                    my_workers = [w for w in donghae_workers if w.partner_id == loc.partner_id]
                    my_equips = [e for e in hankook_equips if e.partner_id == loc.partner_id]

                    if my_mats:
                        shared_info = f"가용 자재 {len(my_mats)}종 (" + ", ".join(
                            f"{m.item_name} {int(m.available_qty)}{m.unit}" for m in my_mats[:2]
                        ) + ")"
                    elif my_workers:
                        shared_info = f"파견 가능 인력 {len(my_workers)}명 (" + ", ".join(
                            f"{w.worker_name}[{w.cert_code}]" for w in my_workers[:2]
                        ) + ")"
                    elif my_equips:
                        shared_info = f"대기 장비 {len(my_equips)}대 (" + ", ".join(
                            f"{e.asset_name}" for e in my_equips[:2]
                        ) + ")"
                    else:
                        shared_info = f"전문 분야: {loc.specialty_desc}"

                    partner_markers.append({
                        "company_code": loc.partner_id,
                        "company_name": loc.company_name,
                        "company_type": loc.specialty_desc,
                        "representative": loc.representative,
                        "phone": hq_comp.contact_phone if hq_comp else "-",
                        "contract_period": loc.contract_period,
                        "contract_status": hq_comp.contract_status if hq_comp else "ACTIVE",
                        "address": loc.address,
                        "lat": float(loc.latitude),
                        "lng": float(loc.longitude),
                        "shared_b2b_resources": shared_info,
                    })
            except Exception as e:
                print("[협력사 지도 조회 참고]:", e)

    return jsonify({
        "status": "SUCCESS",
        "can_see_partners": can_see_partners,
        "hq_branches": hq_branches,
        "partners": partner_markers,
    })


# ---------------------------------------------------------------------
# 4. DB 중복 방지 기록 저장 및 조회 (기존 유지)
# ---------------------------------------------------------------------
def _insert_vision_records(
    *,
    work_id: int,
    camera_code: str,
    source_uri: str,
    orig_img_uri: str,
    vis_img_uri: str,
    width: int,
    height: int,
    inference_ms: float,
    predictions: list[dict],
) -> int:
    has_arc_flame = any(
        str(p.get("class", "")).lower() in ("flame", "arc", "welding_arc", "spark")
        for p in predictions
    )
    welding_state = "IN_WELDING" if has_arc_flame else "BEFORE_WELD"

    new_analysis = VisionAnalysis(
        work_id=int(work_id) if work_id else 1,
        camera_code=camera_code,
        source_stream_uri=source_uri[:500],
        original_image_uri=orig_img_uri[:500],
        visualized_image_uri=vis_img_uri[:500],
        image_width=int(width or 1280),
        image_height=int(height or 720),
        inference_time_ms=float(inference_ms or 0.0),
        welding_state=welding_state,
        status_code="COMPLETED",
    )
    db.session.add(new_analysis)
    db.session.flush()

    interfering = any(
        str(p.get("class", "")).lower() in ("worker", "person", "obstacle")
        for p in predictions
    )
    safety_yn = "N" if interfering else "Y"
    frame_ocr_text = _extract_valid_ocr_text(predictions)

    first_det_id = None
    first_waypoints = None
    det_has_ocr_col = hasattr(VisionDetection, "ocr_text")
    insp_has_ocr_col = hasattr(VisionInspection, "ocr_text")

    for pred in predictions:
        cls_name = str(pred.get("class", "unknown"))
        cls_id = int(pred.get("class_id", 0))
        conf = round(float(pred.get("confidence", 0.0)), 4)
        trk_id = pred.get("tracker_id")
        box = pred.get("box") or {}

        raw_ocr = str(pred.get("block_id") or pred.get("ocr_text") or "").strip()
        pred_ocr = raw_ocr[:100] if raw_ocr and raw_ocr.lower() not in ("scanning...", "none", "null") else None

        waypoints = pred.get("centerline_waypoints")
        waypoints_json_str = (
            json.dumps(waypoints, ensure_ascii=False)
            if cls_name == "weld_joint" and waypoints
            else None
        )

        det_kwargs = dict(
            analysis_id=new_analysis.analysis_id,
            class_id=cls_id,
            class_name=cls_name,
            confidence=conf,
            tracker_id=int(trk_id) if trk_id is not None else None,
            bbox_x=round(float(box.get("x", 0.0)), 2),
            bbox_y=round(float(box.get("y", 0.0)), 2),
            bbox_width=round(float(box.get("width", 0.0)), 2),
            bbox_height=round(float(box.get("height", 0.0)), 2),
            centerline_waypoints_json=waypoints_json_str,
        )
        if det_has_ocr_col:
            det_kwargs["ocr_text"] = pred_ocr

        det_row = VisionDetection(**det_kwargs)
        db.session.add(det_row)
        db.session.flush()

        if first_det_id is None:
            first_det_id = det_row.detection_id

        if cls_name == "weld_joint" and waypoints and len(waypoints) >= 2:
            if trk_id is not None:
                with _TRACKER_LOCK:
                    _SEEN_JOINT_TRACKER_KEYS.add((camera_code, int(trk_id)))
            insp_kwargs = dict(
                analysis_id=new_analysis.analysis_id,
                detection_id=det_row.detection_id,
                work_id=int(work_id) if work_id else 1,
                start_point_json=json.dumps(waypoints[0]),
                end_point_json=json.dumps(waypoints[-1]),
                safety_clearance_yn=safety_yn,
                inspection_status="BEFORE_WELD",
                defect_detail_json=None,
            )
            if insp_has_ocr_col:
                insp_kwargs["ocr_text"] = pred_ocr or frame_ocr_text
            db.session.add(VisionInspection(**insp_kwargs))
            first_waypoints = waypoints

    if first_waypoints is None and first_det_id is not None:
        insp_kwargs = dict(
            analysis_id=new_analysis.analysis_id,
            detection_id=first_det_id,
            work_id=int(work_id) if work_id else 1,
            start_point_json="[0, 0]",
            end_point_json="[0, 0]",
            safety_clearance_yn=safety_yn,
            inspection_status="BEFORE_WELD",
            defect_detail_json=None,
        )
        if insp_has_ocr_col:
            insp_kwargs["ocr_text"] = frame_ocr_text
        db.session.add(VisionInspection(**insp_kwargs))

    if frame_ocr_text:
        with _TRACKER_LOCK:
            _SEEN_OCR_KEYS.add((camera_code, frame_ocr_text))

    db.session.commit()
    return new_analysis.analysis_id


@vision_bp.route("/api/save-snapshot", methods=["POST"])
def save_vision_snapshot():
    payload = request.get_json(silent=True) or {}
    work_id = payload.get("work_id") or _get_default_work_id()
    camera_code = payload.get("camera_code") or "CAM-UNASSIGNED"
    video_name = payload.get("video_name", "live")
    auto_mode = payload.get("auto_mode", True)
    detection_data = payload.get("detection_data") or {}

    if not detection_data or not detection_data.get("predictions"):
        with _RUNPOD_STATE_LOCK:
            cam_st = _CAMERA_RUNPOD_STATES.get(camera_code)
            detection_data = (cam_st or _RUNPOD_STATE).get("detection_data") or {}

    image_meta = detection_data.get("image") or {"width": 1280, "height": 720}
    predictions = detection_data.get("predictions") or []
    if not predictions:
        return jsonify({"status": "SKIPPED", "message": "현재 화면에 탐지된 대상이 없습니다."})

    if not auto_mode:
        now_ts = time.time()
        with _CAMERA_AUTOSAVE_LOCK:
            if now_ts - _LAST_MANUAL_SAVE_TS.get(camera_code, 0.0) < MANUAL_SAVE_COOLDOWN_SEC:
                return jsonify({"status": "THROTTLED", "message": "방금 기록을 남겼습니다. 3초 뒤에 다시 시도해 주세요."})
            _LAST_MANUAL_SAVE_TS[camera_code] = now_ts

    VISION_CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    snap_name = f"snap_{camera_code}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    snap_path = VISION_CAPTURE_DIR / snap_name
    img_uri = "/static/captures/placeholder.jpg"

    with _RUNPOD_STATE_LOCK:
        cam_st = _CAMERA_RUNPOD_STATES.get(camera_code)
        cached_bytes = (cam_st or _RUNPOD_STATE).get("image_bytes") or b""
    if cached_bytes:
        snap_path.write_bytes(cached_bytes)
        _prune_old_disk_files(VISION_CAPTURE_DIR)
        img_uri = f"/static/captures/{snap_name}"

    try:
        analysis_id = _insert_vision_records(
            work_id=work_id,
            camera_code=camera_code,
            source_uri=f"{RUNPOD_RUNSYNC_URL or 'LOCAL_ENGINE'} ({video_name})",
            orig_img_uri=img_uri,
            vis_img_uri=img_uri,
            width=int(image_meta.get("width") or 1280),
            height=int(image_meta.get("height") or 720),
            inference_ms=0.0,
            predictions=predictions,
        )
        return jsonify({"status": "SAVED", "analysis_id": analysis_id})
    except Exception as e:
        db.session.rollback()
        return jsonify({"status": "ERROR", "message": str(e)}), 500


@vision_bp.route("/api/db-records", methods=["GET"])
def get_vision_db_records():
    if "user_id" not in session:
        return jsonify({"status": "ERROR"}), 401
    page = request.args.get("page", 1, type=int)
    camera = request.args.get("camera", "ALL")
    date_str = request.args.get("date", "")
    keyword = request.args.get("keyword", "")
    branch = request.args.get("branch", "ALL")
    return jsonify(_query_inspections_paginated(
        page=page,
        camera_filter=camera,
        date_filter=date_str,
        keyword=keyword,
        branch_filter=branch,
    ))