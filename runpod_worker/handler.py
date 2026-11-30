import base64
import os
import tempfile
import runpod
from vision_engine import ShipyardVisionEngine

YARD_MODEL_PATH = "/app/models/detect_best.pt"
WELD_MODEL_PATH = "/app/models/seg_best.pt"
SAMPLE_DIR = "/app/samples"

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

print("[Worker] ShipyardVisionEngine GPU 모델 로딩 시작...", flush=True)
engine = ShipyardVisionEngine(YARD_MODEL_PATH, WELD_MODEL_PATH)
print("[Worker] GPU 모델 로딩 완료. 요청 대기 중.", flush=True)


def resolve_sample(sample_name: str) -> str | None:
    """요청된 샘플 파일명이 없으면 동일 파일명의 다른 확장자나 폴더 내 첫 번째 영상을 탐색합니다."""
    exact = os.path.join(SAMPLE_DIR, sample_name)
    if os.path.exists(exact):
        return exact

    stem, req_ext = os.path.splitext(sample_name)
    for ext in (".png", ".jpg", ".jpeg", ".webp", ".mp4", ".avi", ".mov"):
        cand = os.path.join(SAMPLE_DIR, stem + ext)
        if os.path.exists(cand):
            return cand

    if req_ext.lower() in VIDEO_EXTS and os.path.isdir(SAMPLE_DIR):
        for fname in os.listdir(SAMPLE_DIR):
            if os.path.splitext(fname)[1].lower() in VIDEO_EXTS:
                return os.path.join(SAMPLE_DIR, fname)

    return None


def handler(job: dict) -> dict:
    job_input = job.get("input", {})
    mode = str(job_input.get("mode", "yard")).lower()
    if mode not in ("yard", "weld"):
        mode = "yard"

    source_type = str(job_input.get("source_type", "sample_video"))
    sample_name = str(job_input.get("sample_name", "sample_composite.mp4"))
    file_b64 = job_input.get("file_b64")

    is_video = source_type.endswith("video")
    temp_files = []

    try:
        # 1. 입력 파일 준비 (내장 샘플 vs 사용자 업로드 Base64)
        if source_type.startswith("sample"):
            input_path = resolve_sample(sample_name)
            if not input_path:
                return {"error": f"컨테이너 내 샘플 파일을 찾을 수 없습니다: {sample_name}"}
        else:
            if not file_b64:
                return {"error": "업로드된 file_b64 데이터가 비어 있습니다."}

            # Data URL 접두사(data:...;base64,)가 포함된 경우 제거
            if "," in file_b64:
                file_b64 = file_b64.split(",", 1)[1]

            in_suffix = ".mp4" if is_video else ".jpg"
            in_tmp = tempfile.NamedTemporaryFile(suffix=in_suffix, delete=False).name
            with open(in_tmp, "wb") as f:
                f.write(base64.b64decode(file_b64))
            temp_files.append(in_tmp)
            input_path = in_tmp

        # 2. GPU 추론 및 H.264 인코딩 실행
        out_suffix = ".mp4" if is_video else ".jpg"
        out_tmp = tempfile.NamedTemporaryFile(suffix=out_suffix, delete=False).name
        temp_files.append(out_tmp)

        print(f"[Worker] 추론 시작 | mode={mode}, source_type={source_type}, is_video={is_video}", flush=True)
        if is_video:
            summary = engine.process_video(input_path, out_tmp, mode=mode, max_frames=None)
        else:
            summary = engine.process_image(input_path, out_tmp, mode=mode)
        print(f"[Worker] 추론 완료 | summary={summary}", flush=True)

        # 3. 결과 파일 Base64 인코딩 후 반환
        with open(out_tmp, "rb") as f:
            result_b64 = base64.b64encode(f.read()).decode("utf-8")

        return {
            "result_b64": result_b64,
            "summary": summary,
        }

    except Exception as e:
        print(f"[Worker] 추론 에러: {e}", flush=True)
        return {"error": str(e)}

    finally:
        for p in temp_files:
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


runpod.serverless.start({"handler": handler})