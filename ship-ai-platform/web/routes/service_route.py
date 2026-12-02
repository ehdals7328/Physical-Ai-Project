# web/routes/service_route.py
import sys
import json
import time
import uuid
import ast
import threading
import traceback
from pathlib import Path
from functools import wraps
import math
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

from flask import (
    Blueprint,
    render_template,
    request,
    session,
    redirect,
    url_for,
    flash,
    jsonify,
    abort,
    send_from_directory,
    send_file,
    current_app,
)
from sqlalchemy import func, or_, text
from langchain_core.messages import HumanMessage

# 프로젝트 루트 경로 및 .env 로드
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from web.models import (
    db,
    User,
    WorkOrder,
    WorkInstruction,
    AgentChatHistory,
    AgentExecution,
    CommunityBoard,
    CadDrawing,
    WorkPlan,
    RobotExecution,
    VisionAnalysis,
    VisionDetection,
    VisionInspection,
    ErpBranch,
    ErpBlockMaster,
    ErpBomInventory,
    ErpWorkerCert,
    ErpVehiclesEquipment,
    MesWorkOrderDispatch,
    DocumentMetadata,
    ErpCompany,
    B2BCompanyLocation,
    B2BDaehanMaterial,
    B2BDonghaeWorker,
    B2BHankookEquipment,
    B2BSalesOrder,
)

service_bp = Blueprint("service", __name__, url_prefix="/service")


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("해당 서비스는 임직원 및 협력사 로그인 후 이용하실 수 있습니다.", "warning")
            return redirect(url_for("auth.login"))
        curr_user = User.query.get(session["user_id"])
        if not curr_user or curr_user.is_active != "Y":
            session.clear()
            flash("비활성화(사용 중지)된 계정입니다. 관리자에게 문의하세요.", "danger")
            return redirect(url_for("auth.login"))
        return f(*args, **kwargs)
    return decorated_function

def _is_low_stock(mat, avail: float) -> bool:
    """자재 분류/단위별 안전재고 기준선(ROP) 판정"""
    cat = (getattr(mat, "material_category", "") or "").upper()
    unit = (getattr(mat, "unit", "") or "").upper()
    if cat == "STEEL_PLATE" or unit == "SHEET":
        return avail <= 15.0   # 강판: 15장 이하 부족
    if cat == "SHIELDING_GAS" or unit == "EA":
        return avail <= 20.0   # 차폐가스: 20병 이하 부족
    return avail <= 50.0       # 용접 와이어(KG) 등: 50kg 이하 부족

def _receive_po_into_yard_inventory(po, target_branch_code: str) -> tuple[bool, str]:
    """
    발주(PO) 입고 시 대상 야드 창고에 재고 반영.
    - 해당 야드에 품번이 있으면 보유량(total_qty) 합산
    - 해당 야드에 품번이 없으면 강판·와이어·가스 구분 없이 신규 행 자동 INSERT
    """
    qty_val = float(getattr(po, "order_qty", 0) or 0)
    item_code = str(getattr(po, "ordered_ref_code", "") or "").strip()
    if not item_code or qty_val <= 0:
        return False, ""

    b_code = (target_branch_code or "").strip() or _get_default_branch_code()
    inv_row = ErpBomInventory.query.filter_by(item_code=item_code, branch_code=b_code).first()
    if inv_row:
        inv_row.total_qty = round(float(inv_row.total_qty or 0) + qty_val, 2)
        return True, f"{item_code} +{qty_val:g}{inv_row.unit or ''}"

    # 대상 야드에 행이 없을 때: 협력사 카탈로그 → 타 야드 마스터 → 코드 패턴 순으로 메타정보 자동 조회
    ref_b2b = None
    try:
        ref_b2b = B2BDaehanMaterial.query.filter_by(hq_item_code=item_code).first()
    except Exception:
        ref_b2b = None
    ref_other = ErpBomInventory.query.filter_by(item_code=item_code).first()

    ic_up = item_code.upper()
    if ref_other:
        item_name = ref_other.item_name
        mat_cat = ref_other.material_category
        unit_val = ref_other.unit
        sup_code = ref_other.supplier_code
    elif ref_b2b:
        item_name = ref_b2b.item_name
        mat_cat = ref_b2b.material_category
        unit_val = ref_b2b.unit
        sup_code = ref_b2b.partner_id
    else:
        item_name = item_code
        mat_cat = "STEEL_PLATE" if ic_up.startswith("MAT-") else ("SHIELDING_GAS" if ic_up.startswith("GAS-") else "FILLER_WIRE")
        unit_val = "SHEET" if mat_cat == "STEEL_PLATE" else ("EA" if mat_cat == "SHIELDING_GAS" else "KG")
        sup_code = getattr(po, "partner_id", None) or "VEND-DAEHAN-MAT"

    if mat_cat not in ("STEEL_PLATE", "FILLER_WIRE", "SHIELDING_GAS"):
        mat_cat = "FILLER_WIRE"

    # UK_ERP_BOM_LOT 유니크 제약조건 충돌 방지
    raw_lot = str(getattr(po, "allocated_lot_or_id", "") or "").strip()
    base_lot = raw_lot if (raw_lot and raw_lot != "B2B-ALLOC") else f"LOT-{item_code}-{datetime.now().strftime('%y%m%d')}"
    lot_no = base_lot[:50]
    if ErpBomInventory.query.filter_by(lot_no=lot_no).first():
        suffix = f"-{b_code.split('-')[1] if '-' in b_code else b_code}-{uuid.uuid4().hex[:4].upper()}"
        lot_no = f"{base_lot[:50 - len(suffix)]}{suffix}"

    new_inv = ErpBomInventory(
        item_code=item_code[:50],
        item_name=str(item_name or item_code)[:100],
        material_category=mat_cat[:30],
        lot_no=lot_no[:50],
        supplier_code=str(sup_code or "VEND-DAEHAN-MAT")[:50],
        branch_code=b_code[:50],
        total_qty=round(qty_val, 2),
        reserved_qty=0.0,
        unit=str(unit_val or "KG")[:20],
    )
    db.session.add(new_inv)
    return True, f"{item_code} 신규입고 +{qty_val:g}{new_inv.unit}"

def _build_page_items(page: int, total_pages: int) -> list:
    """10페이지 초과 시 중간을 '...'으로 축약하는 스마트 페이지네이션"""
    if total_pages <= 10:
        return list(range(1, total_pages + 1))
    items = [1]
    if page > 4:
        items.append("...")
    for p in range(max(2, page - 2), min(total_pages, page + 3)):
        items.append(p)
    if page < total_pages - 3:
        items.append("...")
    items.append(total_pages)
    return items



import re as _re

_HARD_MOJIBAKE_RE = _re.compile(r"[\u2500-\u259f\u0400-\u04ff\ufffd\u2116]")
_SVC_MOJIBAKE_RE = _re.compile(
    r"[\u2500-\u259f\u0400-\u04ff\u0080-\u00a3\u00a5-\u00af\u00b2-\u00b6\u00b8-\u00d6\u00d8-\u00ff\u0100-\u024f\ufffd\u2116]"
)


def _mojibake_score(s: str) -> int:
    return len(_HARD_MOJIBAKE_RE.findall(s or ""))


def _repair_mojibake_text(text_val: str | None) -> str:
    """CP949 한글이 CP866/CP437/CP1252/Latin1로 오디코딩된 깨진 문서명을 원본 한글로 자동 복원"""
    s = (text_val or "").strip()
    if not s or not _SVC_MOJIBAKE_RE.search(s):
        return s

    orig_bad = _mojibake_score(s)

    # 1차: 전체 문자열 무손실 역변환
    for src_enc in ("cp866", "cp437", "cp1252", "latin1"):
        for dst_enc in ("cp949", "euc-kr", "utf-8"):
            try:
                fixed = s.encode(src_enc).decode(dst_enc).strip()
                if fixed and any("\uac00" <= ch <= "\ud7a3" for ch in fixed) and _mojibake_score(fixed) < orig_bad:
                    return fixed
            except Exception:
                continue

    # 2차: 일부 바이트가 손상된 경우에도 세그먼트 단위로 최대한 한글 복원
    best = s
    best_han = 0
    for src_enc in ("cp866", "cp437", "cp1252", "latin1"):
        buf = bytearray()
        parts: list[str] = []

        def _flush():
            if buf:
                parts.append(buf.decode("cp949", errors="ignore"))
                buf.clear()

        for ch in s:
            if ord(ch) < 128:
                _flush()
                parts.append(ch)
            else:
                try:
                    buf.extend(ch.encode(src_enc))
                except UnicodeEncodeError:
                    _flush()
        _flush()
        cand = _re.sub(r"\s{2,}", " ", "".join(parts)).strip()
        han_cnt = sum(1 for ch in cand if "\uac00" <= ch <= "\ud7a3")
        if han_cnt > best_han and _mojibake_score(cand) < orig_bad:
            best = cand
            best_han = han_cnt
    return best


def _clean_doc_title(raw_title: str | None, original_file_name: str | None) -> str:
    title = _repair_mojibake_text(raw_title)
    fname = _repair_mojibake_text(original_file_name)
    fallback = Path(fname).stem.replace("_", " ").strip() if fname else title
    if not title or _HARD_MOJIBAKE_RE.search(title):
        return fallback or title or "제목 없음"
    return title


def _clean_doc_filename(original_file_name: str | None, raw_title: str | None = None) -> str:
    fname = _repair_mojibake_text(original_file_name)
    if fname and not _HARD_MOJIBAKE_RE.search(fname):
        return fname
    clean_t = _clean_doc_title(raw_title, original_file_name)
    ext = Path(original_file_name or "").suffix or ".pdf"
    if clean_t and not _HARD_MOJIBAKE_RE.search(clean_t):
        return f"{clean_t}{ext}"
    return fname or (original_file_name or "")


def _format_top_sources(raw_sources: list, limit: int = 3) -> list[dict]:
    """참고 기준서 깨진 한글 자동 복원 + 중복 제거 + 상위 3개만 깔끔하게 반환"""
    if not raw_sources:
        return []
    doc_title_by_code = {}
    try:
        codes = [str(s.get("doc_code") or "").strip() for s in raw_sources if isinstance(s, dict) and s.get("doc_code")]
        if codes:
            for d in DocumentMetadata.query.filter(DocumentMetadata.document_code.in_(set(codes))).all():
                doc_title_by_code[d.document_code] = _clean_doc_title(d.document_title, d.original_file_name)
    except Exception:
        pass

    cleaned: list[dict] = []
    seen: set[tuple] = set()
    for s in raw_sources:
        if not isinstance(s, dict):
            continue
        code = str(s.get("doc_code") or "DOC-RAG").strip()
        raw_t = str(s.get("title") or "").strip()
        fixed_t = doc_title_by_code.get(code) or _repair_mojibake_text(raw_t) or code
        page_val = s.get("page") or 1
        key = (fixed_t, str(page_val))
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({
            "doc_code": code,
            "title": fixed_t,
            "page": page_val,
            "collection_type": s.get("collection_type") or "PUBLIC",
        })
        if len(cleaned) >= limit:
            break
    return cleaned


def _infer_yard_stage(branch, br_orders: list | None = None) -> str:
    """DB의 DEFAULT_VIDEO 및 WORK_ORDERS 상태 기반으로 야드 공정 단계를 동적 판별 (하드코딩 제거)"""
    raw_vid = (getattr(branch, "default_video", None) or "").strip().lower()
    if "ocr" in raw_vid or "transport" in raw_vid:
        return "TRANSPORT"
    if br_orders:
        has_in_prog = any(o.status_code == "IN_PROGRESS" for o in br_orders)
        has_ready = any(o.status_code == "READY" for o in br_orders)
        if not has_in_prog and has_ready:
            return "TRANSPORT"
    return "WORKING"


def _match_cad_for_block(blk, cad_docs: list[dict], idx: int) -> dict | None:
    """블록명·호선에 포함된 선박 모델 키워드로 실제 CAD 도면을 동적 매칭"""
    if not cad_docs:
        return None
    hint = f"{blk.ship_code or ''} {blk.block_name or ''} {blk.block_id or ''}".lower()
    for vk in ("gunnerus", "kcs", "kvlcc2", "kvlcc1", "5415"):
        if vk in hint:
            matched = [
                c for c in cad_docs
                if vk in f"{c.get('document_title','')} {c.get('original_file_name','')} {c.get('vessel_name','')}".lower()
            ]
            if matched:
                return matched[idx % len(matched)]
    return cad_docs[idx % len(cad_docs)]


def _get_default_branch_code(user=None) -> str:
    if user and getattr(user, "erp_branch_code", None):
        return user.erp_branch_code
    first_br = ErpBranch.query.filter_by(status_code="ACTIVE").order_by(ErpBranch.branch_code.asc()).first()
    return first_br.branch_code if first_br else ""


def _get_default_work_zone(branch_code: str | None = None, user=None) -> str:
    if user and getattr(user, "default_workspace", None):
        return str(user.default_workspace).strip()
    br = None
    if branch_code:
        br = ErpBranch.query.filter_by(branch_code=branch_code).first()
    if not br:
        br = ErpBranch.query.filter_by(status_code="ACTIVE").order_by(ErpBranch.branch_code.asc()).first()
    if br and br.work_zones_json:
        try:
            zones = json.loads(_read_clob(br.work_zones_json))
            if isinstance(zones, list) and zones:
                return str(zones[0])
        except Exception:
            pass
    return ""


def _get_hq_company_code() -> str:
    hq = ErpCompany.query.filter_by(company_type="HQ").first()
    return hq.company_code if hq else ""

INQUIRY_CATEGORIES = ("공식문의", "계정/권한", "자재/장비", "현장기술", "오류신고")

def _read_clob(val) -> str:
    """Oracle CLOB(oracledb.LOB) 객체 또는 문자열을 안전하게 str로 변환"""
    if val is None:
        return ""
    if hasattr(val, "read"):
        return val.read() or ""
    return str(val)


def _normalize_file_urls(files_dict: dict | None) -> dict:
    """document_tools.py 반환 경로(/api/files/download/...)에 /service 접두사 통일"""
    if not isinstance(files_dict, dict):
        return {}
    out = dict(files_dict)
    for key in ("download_pdf_url", "download_docx_url", "download_po_pdf_url"):
        val = str(out.get(key) or "").strip()
        if val.startswith("/api/files/download/"):
            out[key] = f"/service{val}"
    return out


def _parse_json_or_literal(val) -> list:
    """Oracle CLOB에서 읽은 JSON(쌍따옴표/홑따옴표 모두 허용)을 안전하게 list로 파싱"""
    raw_str = _read_clob(val).strip()
    if not raw_str:
        return []
    try:
        parsed = json.loads(raw_str)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        try:
            parsed = ast.literal_eval(raw_str)
            return parsed if isinstance(parsed, list) else []
        except Exception as e:
            print(f"⚠️ [retrieval_chunks_json 파싱 경고]: {e}")
            return []


def _check_session_running(user_id: int, thread_id: str) -> bool:
    """해당 대화방에 현재 백그라운드 실행 중(RUNNING)인 작업이 있는지 확인합니다."""
    latest_exec = (
        AgentExecution.query
        .filter_by(user_id=user_id, session_id=thread_id)
        .order_by(AgentExecution.execution_id.desc())
        .first()
    )
    if not latest_exec or latest_exec.status_code != "RUNNING":
        return False

    # 서버 강제 종료 등으로 5분(300초) 이상 멈춘 고아 RUNNING 상태는 FAILED로 자동 정리
    if latest_exec.created_at:
        try:
            elapsed_sec = (datetime.utcnow() - latest_exec.created_at).total_seconds()
            if elapsed_sec > 300:
                latest_exec.status_code = "ERROR"
                latest_exec.current_state = "TIMEOUT"
                latest_exec.error_message = "백그라운드 작업 시간 초과(300초)"
                db.session.commit()
                return False
        except Exception:
            db.session.rollback()
    return True


# =====================================================================
# 1. AI 통합 어시스턴트 (/service/assistant) - 대화방 목록 & 스마트 빌더 연동
# =====================================================================
def _get_user_session_list(user_id: int, hidden_list: list = None):
    """
    DB에 저장된 대화 세션 목록을 추출하되,
    사용자가 목록에서 지운 세션(ROLE_CODE='SYSTEM', CONTENT='HIDDEN_BY_USER')은 영구 제외!
    """
    rows = (
        AgentChatHistory.query
        .filter(
            AgentChatHistory.user_id == user_id,
            AgentChatHistory.session_id != "BOARD_FAQ",
        )
        .order_by(AgentChatHistory.message_id.asc())
        .all()
    )

    db_hidden_sids = {
        r.session_id for r in rows
        if r.role_code == "SYSTEM" and str(r.content or "").strip() == "HIDDEN_BY_USER"
    }
    if hidden_list:
        db_hidden_sids.update(hidden_list)

    sessions_map = {}
    for r in rows:
        sid = r.session_id
        if sid in db_hidden_sids or r.role_code == "SYSTEM":
            continue
        if sid not in sessions_map:
            title = r.content.strip().split("\n")[0][:26] if r.role_code == "USER" else "새 대화"
            sessions_map[sid] = {
                "session_id": sid,
                "title": title,
                "updated_at": r.created_at.strftime("%m/%d %H:%M") if r.created_at else "",
                "last_id": r.message_id,
            }
        else:
            if sessions_map[sid]["title"] == "새 대화" and r.role_code == "USER":
                sessions_map[sid]["title"] = r.content.strip().split("\n")[0][:26]
            sessions_map[sid]["updated_at"] = r.created_at.strftime("%m/%d %H:%M") if r.created_at else ""
            sessions_map[sid]["last_id"] = r.message_id

    return sorted(sessions_map.values(), key=lambda x: x["last_id"], reverse=True)


@service_bp.route("/assistant", methods=["GET"])
@service_bp.route("/qna", methods=["GET"])
@login_required
def assistant_page():
    prompt = request.args.get("prompt", "").strip()
    if prompt:
        return redirect(url_for("service.workspace_page", prompt=prompt))
    return redirect(url_for("service.workspace_page"))


@service_bp.route("/api/assistant/history", methods=["GET"])
@login_required
def get_global_assistant_history():
    """모든 HTML 페이지에서 동일한 대화 세션을 유지하기 위한 서버 이력 조회 API"""
    user = User.query.get_or_404(session["user_id"])
    thread_id = session.get("assistant_thread_id")
    if not thread_id:
        last_msg = (
            AgentChatHistory.query
            .filter_by(user_id=user.user_id)
            .order_by(AgentChatHistory.message_id.desc())
            .first()
        )
        if last_msg:
            thread_id = last_msg.session_id
            session["assistant_thread_id"] = thread_id
        else:
            thread_id = f"ast_{user.username}_{uuid.uuid4().hex[:6]}"
            session["assistant_thread_id"] = thread_id

    rows = (
        AgentChatHistory.query
        .filter_by(user_id=user.user_id, session_id=thread_id)
        .order_by(AgentChatHistory.message_id.asc())
        .all()
    )
    messages = []
    for r in rows[-40:]:
        sources, files_meta, approval_st, doc_meta = [], None, "DRAFT", None
        if r.retrieval_chunks_json:
            for item in _parse_json_or_literal(r.retrieval_chunks_json):
                if isinstance(item, dict) and item.get("_type") == "WORK_ORDER_FILES":
                    files_meta = item.get("files")
                    approval_st = item.get("approval_status", "DRAFT")
                    doc_meta = item.get("doc")
                else:
                    sources.append(item)
        messages.append({
            "role": "user" if r.role_code == "USER" else "assistant",
            "content": _read_clob(r.content),
            "sources": sources,
            "files": files_meta,
            "approval_status": approval_st,
            "doc": doc_meta,
        })
    return jsonify({
        "status": "SUCCESS",
        "session_id": thread_id,
        "is_running": _check_session_running(user.user_id, thread_id),
        "messages": messages,
    })


def _unused_legacy_assistant_page():
    user = User.query.get_or_404(session["user_id"])
    hidden_sessions = list(session.get("hidden_assistant_sessions", []))

    req_sid = request.args.get("sid", "").strip()
    if req_sid:
        session["assistant_thread_id"] = req_sid
    elif "assistant_thread_id" not in session or session["assistant_thread_id"] in hidden_sessions:
        session["assistant_thread_id"] = f"ast_{user.username}_{uuid.uuid4().hex[:6]}"

    thread_id = session["assistant_thread_id"]
    is_running = _check_session_running(user.user_id, thread_id)

    chat_logs = (
        AgentChatHistory.query
        .filter(
            AgentChatHistory.user_id == user.user_id,
            AgentChatHistory.session_id == thread_id,
            AgentChatHistory.role_code != "SYSTEM",
        )
        .order_by(AgentChatHistory.message_id.asc())
        .all()
    )

    formatted_logs = []
    for log in chat_logs:
        chunks = []
        saved_files = None
        saved_status = "DRAFT"
        saved_doc = None
        raw_list = _parse_json_or_literal(log.retrieval_chunks_json)
        for item in raw_list:
            if isinstance(item, dict) and item.get("_type") == "WORK_ORDER_FILES":
                saved_files = item.get("files")
                saved_status = item.get("approval_status", "DRAFT")
                saved_doc = item.get("doc")
            else:
                chunks.append(item)

        formatted_logs.append({
            "role_code": log.role_code,
            "content": _read_clob(log.content),
            "sources": chunks,
            "files": saved_files,
            "approval_status": saved_status,
            "pending_doc": saved_doc,
            "created_at": log.created_at.strftime("%H:%M") if log.created_at else "",
        })

    session_list = _get_user_session_list(user.user_id, hidden_sessions)

    active_branches = (
        ErpBranch.query
        .filter_by(status_code="ACTIVE")
        .order_by(ErpBranch.branch_code.asc())
        .all()
    )

    return render_template(
        "service/assistant.html",
        me=user,
        thread_id=thread_id,
        chat_logs=formatted_logs,
        session_list=session_list,
        branches=active_branches,
        is_running=is_running,
    )


@service_bp.route("/api/assistant/reset", methods=["POST"])
@login_required
def reset_assistant_session():
    """새 대화방 생성"""
    user = User.query.get_or_404(session["user_id"])
    new_sid = f"ast_{user.username}_{uuid.uuid4().hex[:6]}"
    session["assistant_thread_id"] = new_sid
    return jsonify({"status": "SUCCESS", "thread_id": new_sid})

@service_bp.route("/api/assistant/cancel", methods=["POST"])
@login_required
def cancel_assistant_execution():
    """진행 중인 백그라운드 AI 에이전트 작업 즉시 취소"""
    user = User.query.get_or_404(session["user_id"])
    data = request.get_json(silent=True) or {}
    target_sid = (data.get("session_id") or "").strip()

    q = AgentExecution.query.filter_by(user_id=user.user_id, status_code="RUNNING")
    if target_sid:
        q = q.filter_by(session_id=target_sid)

    running_rows = q.all()
    for row in running_rows:
        row.status_code = "ERROR"
        row.current_state = "CANCELLED"
        row.error_message = "사용자 요청으로 작업이 취소되었습니다."
    db.session.commit()

    return jsonify({"status": "CANCELLED", "cancelled_count": len(running_rows)})

@service_bp.route("/api/assistant/hide-session", methods=["POST"])
@login_required
def hide_assistant_session():
    """X 버튼 클릭 시 대화방 영구 숨김 처리"""
    data = request.get_json(silent=True) or {}
    target_sid = str(data.get("session_id") or "").strip()
    user = User.query.get_or_404(session["user_id"])

    hidden = list(session.get("hidden_assistant_sessions", []))
    if target_sid and target_sid not in hidden:
        hidden.append(target_sid)
        session["hidden_assistant_sessions"] = hidden
        session.modified = True

    if target_sid:
        try:
            exists = AgentChatHistory.query.filter_by(
                session_id=target_sid,
                user_id=user.user_id,
                role_code="SYSTEM",
            ).first()
            if not exists:
                hide_marker = AgentChatHistory(
                    session_id=target_sid,
                    user_id=user.user_id,
                    role_code="SYSTEM",
                    content="HIDDEN_BY_USER",
                    retrieval_chunks_json="[]",
                )
                db.session.add(hide_marker)
                db.session.commit()
        except Exception as e:
            db.session.rollback()
            print("세션 숨김 DB 마커 저장 참고:", e)

    is_current = (session.get("assistant_thread_id") == target_sid)
    new_sid = None
    if is_current:
        new_sid = f"ast_{user.username}_{uuid.uuid4().hex[:6]}"
        session["assistant_thread_id"] = new_sid

    return jsonify({
        "status": "SUCCESS",
        "was_current": is_current,
        "new_thread_id": new_sid,
    })


def _run_assistant_background(
    app,
    user_id: int,
    thread_id: str,
    exec_id: int,
    question: str,
    state_input: dict,
):
    """브라우저 페이지 이동과 무관하게 백그라운드 스레드에서 에이전트를 끝까지 실행하고 DB에 커밋합니다."""
    start_ts = time.time()
    with app.app_context():
        try:
            from modules.agent.supervisor import ship_agent_app

            config = {"configurable": {"thread_id": thread_id}}

            # 👇 [수정] invoke 대신 stream(stream_mode="updates")으로 단계별 진행 상태 실시간 기록
            for event in ship_agent_app.stream(state_input, config=config, stream_mode="updates"):
                db.session.expire_all()
                step_exec = AgentExecution.query.get(exec_id)
                if step_exec and step_exec.current_state == "CANCELLED":
                    print(f"🛑 [Background Agent 취소 중단] session={thread_id}, exec_id={exec_id}")
                    return
                for node_name in event.keys():
                    try:
                        if step_exec and step_exec.status_code == "RUNNING":
                            step_exec.current_state = str(node_name)
                            db.session.commit()
                    except Exception:
                        db.session.rollback()

            db.session.expire_all()
            check_exec = AgentExecution.query.get(exec_id)
            if check_exec and check_exec.current_state == "CANCELLED":
                print(f"🛑 [Background Agent 완료 직전 취소] session={thread_id}, exec_id={exec_id}")
                return

            final_snapshot = ship_agent_app.get_state(config)
            result = dict(final_snapshot.values) if final_snapshot and final_snapshot.values else {}
            elapsed_ms = round((time.time() - start_ts) * 1000, 2)

            user = User.query.get(user_id)
            exec_log = AgentExecution.query.get(exec_id)

            answer_text = result.get("final_answer") or "응답을 생성하지 못했습니다."
            task_type = result.get("task_type") or "knowledge_qa"
            retrieved_docs = result.get("retrieved_docs") or []
            generated_doc = result.get("generated_document")
            cad_staging = result.get("cad_staging_result")

            if generated_doc and isinstance(generated_doc.get("files"), dict):
                generated_doc["files"] = _normalize_file_urls(generated_doc["files"])

            # 1) 인용된 RAG 문서 출처 정리
            sources = []
            for d in retrieved_docs:
                meta = d.get("metadata") or {}
                sources.append({
                    "doc_code": meta.get("document_code") or "DOC-RAG",
                    "title": meta.get("document_name") or "기술규격 문서",
                    "page": meta.get("page") or 1,
                    "collection_type": meta.get("collection_type") or "PUBLIC",
                })

            sources = _format_top_sources(sources, limit=3)

            # 2) AI 답변 DB 저장 (3종 문서 메타 + Team 4 CAD 스테이징 포함)
            chunks_to_save = list(sources)
            if generated_doc and generated_doc.get("files"):
                doc_snapshot = {
                    k: generated_doc.get(k)
                    for k in (
                        "title", "doc_type", "is_standalone_po", "business_type",
                        "plan_id", "wps_code", "revision_no",
                        "status", "approval_status", "execution_type",
                        "work_order_number", "allocated_lot_no", "assigned_vehicle_code",
                        "wire_item_code", "reserve_wire_kg", "parameters",
                        "welding_params_json", "lifting_capacity_eval", "lifting_plan_json",
                        "source_refs_json", "external_env_json",
                        "weather", "vision_inspection", "reviewed_by",
                        "erp_resource_status", "erp_commit", "partner_erp_plan",
                        "instruction_text", "content", "files",
                    )
                    if generated_doc.get(k) is not None
                }
                chunks_to_save.append({
                    "_type": "WORK_ORDER_FILES",
                    "files": generated_doc["files"],
                    "approval_status": generated_doc.get("approval_status", "DRAFT"),
                    "doc": doc_snapshot,
                })

            if isinstance(cad_staging, dict) and cad_staging.get("status") == "STAGING_SUCCESS":
                cad_compact = {
                    k: v for k, v in cad_staging.items()
                    if k not in ("preview_svg", "drawing_image_b64")
                }
                cad_compact["confirmed"] = False
                chunks_to_save.append({
                    "_type": "CAD_STAGING_PLAN",
                    "staging": cad_compact,
                })

            chunks_to_save.append({
                "_type": "UI_RESULT_BLOCKS",
                "task_type": task_type,
                "extracted_params": result.get("extracted_params") or {},
                "erp_resource_status": result.get("erp_resource_status"),
                "vision_data": result.get("vision_data"),
                "partner_erp_plan": result.get("partner_erp_plan"),
                "weather_data": result.get("weather_data"),
                "tool_trace": result.get("tool_trace") or [],
                "reasoning_summary": result.get("agent_reasoning_summary") or "",
                "replan_count": result.get("replan_count") or 0,
                "cad_staging_status": (cad_staging or {}).get("status") if isinstance(cad_staging, dict) else None,
            })

            ai_msg = AgentChatHistory(
                session_id=thread_id,
                user_id=user_id,
                role_code="ASSISTANT",
                content=answer_text,
                retrieval_chunks_json=json.dumps(chunks_to_save, ensure_ascii=False, default=str) if chunks_to_save else None,
            )
            db.session.add(ai_msg)

            # 3) 3종 초안(용접지시서 / 중량물계획서 / 단독PO) DRAFT 선적재
            draft_work_id = None
            if generated_doc and generated_doc.get("approval_status") == "DRAFT":
                params_draft = generated_doc.get("parameters") or {}
                erp_commit_draft = generated_doc.get("erp_commit") or {}
                is_standalone_draft = bool(generated_doc.get("is_standalone_po"))
                is_lifting_draft = generated_doc.get("doc_type") == "HEAVY_LIFTING_PLAN"
                first_blk_d = ErpBlockMaster.query.first()
                block_id_draft = params_draft.get("block_id") or (
                    "DIRECT-PO" if is_standalone_draft else (first_blk_d.block_id if first_blk_d else "UNASSIGNED")
                )
                base_wo_no = (
                    generated_doc.get("work_order_number")
                    or erp_commit_draft.get("work_order_number")
                    or f"WO-DRAFT-{block_id_draft}"
                )
                draft_wo_no = f"{base_wo_no}-{uuid.uuid4().hex[:4].upper()}"[:50]

                raw_thick = str(params_draft.get("thickness", "0" if (is_standalone_draft or is_lifting_draft) else "20")).upper().replace("T", "").replace("MM", "").strip()
                thickness_val = float(raw_thick) if raw_thick.replace(".", "", 1).isdigit() else (0.0 if (is_standalone_draft or is_lifting_draft) else 20.0)

                # 같은 블록의 기존 미결재 초안(DRAFT)이 있으면 자동 교체(중복 누적 방지)
                if not is_standalone_draft and block_id_draft and block_id_draft != "UNASSIGNED":
                    old_drafts = (
                        WorkOrder.query
                        .filter_by(block_code=str(block_id_draft)[:50], status_code="READY")
                        .all()
                    )
                    for old_wo in old_drafts:
                        old_insts = WorkInstruction.query.filter_by(work_id=old_wo.work_id, approval_status="DRAFT").all()
                        if old_insts:
                            for oi in old_insts:
                                oi.approval_status = "REJECTED"
                            old_wo.status_code = "SUSPENDED"
                            old_wo.work_title = str(old_wo.work_title or "").replace("[DRAFT]", "[SUPERSEDED]")

                draft_wo = WorkOrder(
                    work_no=draft_wo_no,
                    work_title=(generated_doc.get("title") or f"[DRAFT] {block_id_draft} 자동용접 작업지시")[:200],
                    work_description=f"AI 어시스턴트 기안 ({user.full_name if user else '담당자'} 요청 · 관리자 결재 대기)",
                    ship_code=(params_draft.get("ship_code") or ("N/A" if is_standalone_draft else (first_blk_d.ship_code if first_blk_d else "UNASSIGNED")))[:50],
                    block_code=str(block_id_draft)[:50],
                    work_region=(params_draft.get("branch_code") or (user.erp_branch_code if user else None) or _get_default_branch_code(user))[:50],
                    work_zone=(params_draft.get("work_zone") or _get_default_work_zone(params_draft.get("branch_code"), user) or "-")[:50],
                    process_code=("LIFTING" if is_lifting_draft else (params_draft.get("process") or ("N/A" if is_standalone_draft else "FCAW")))[:30],
                    material_grade=(params_draft.get("material") or ("N/A" if is_standalone_draft else (first_blk_d.steel_type if first_blk_d else "N/A")))[:30],
                    thickness_mm=thickness_val,
                    weld_position=(params_draft.get("weld_position") or ("N/A" if (is_standalone_draft or is_lifting_draft) else "1G"))[:30],
                    status_code="READY",
                    requested_by=user_id,
                )
                db.session.add(draft_wo)
                db.session.flush()
                draft_work_id = draft_wo.work_id

                # 외주(OUTSOURCED_B2B) 연계 초안인 경우: 발주 주문서(PO) 초안 PDF 함께 생성
                is_draft_outsourced = (
                    not is_standalone_draft
                    and generated_doc.get("execution_type") == "OUTSOURCED_B2B"
                )
                already_has_po_pdf = bool((generated_doc.get("files") or {}).get("download_po_pdf_url"))
                if is_draft_outsourced and not already_has_po_pdf:
                    try:
                        from modules.agent.tools.document_tools import export_outsourcing_po_pdf
                        draft_po_payload = dict(generated_doc)
                        draft_po_payload["work_order_number"] = draft_wo_no
                        draft_po_payload["approval_status"] = "DRAFT"
                        po_draft_raw = export_outsourcing_po_pdf.invoke({"document_data": draft_po_payload})
                        po_draft_res = json.loads(po_draft_raw) if isinstance(po_draft_raw, str) else {}
                        if po_draft_res.get("status") == "SUCCESS":
                            files_dict = generated_doc.setdefault("files", {})
                            files_dict["po_pdf_path"] = po_draft_res.get("po_pdf_path")
                            files_dict["download_po_pdf_url"] = po_draft_res.get("download_po_pdf_url")
                            generated_doc["files"] = _normalize_file_urls(files_dict)
                            for c in chunks_to_save:
                                if isinstance(c, dict) and c.get("_type") == "WORK_ORDER_FILES":
                                    c["files"] = generated_doc["files"]
                                    if isinstance(c.get("doc"), dict):
                                        c["doc"]["files"] = generated_doc["files"]
                            ai_msg.retrieval_chunks_json = json.dumps(chunks_to_save, ensure_ascii=False, default=str)
                    except Exception as po_draft_err:
                        print(f"⚠️ [PO 초안 PDF 생성 참고]: {po_draft_err}")

                params_json_payload = (
                    generated_doc.get("lifting_plan_json")
                    if is_lifting_draft
                    else (generated_doc.get("welding_params_json") or params_draft)
                )
                draft_inst = WorkInstruction(
                    work_id=draft_wo.work_id,
                    revision_no=generated_doc.get("revision_no") or "Rev.1",
                    instruction_text=generated_doc.get("instruction_text") or generated_doc.get("content") or "작업지침 본문",
                    welding_params_json=json.dumps(params_json_payload or {}, ensure_ascii=False, default=str),
                    source_refs_json=json.dumps(generated_doc.get("source_refs_json") or [], ensure_ascii=False, default=str),
                    external_env_json=json.dumps({
                        "weather": generated_doc.get("external_env_json") or {},
                        "files": generated_doc.get("files") or {},
                        "_draft_payload": generated_doc,
                        "_source_session_id": thread_id,
                    }, ensure_ascii=False, default=str),
                    approval_status="DRAFT",
                    approved_by=None,
                )
                db.session.add(draft_inst)
                db.session.flush()
                generated_doc["work_id"] = draft_wo.work_id
                generated_doc["instruction_id"] = draft_inst.instruction_id

                # [수정] 실제로 초안(draft_wo)이 생성되어 승인 대기(DRAFT) 상태일 때만 결재 요청 메일 발송
                if draft_wo and draft_wo_no and generated_doc.get("approval_status") == "DRAFT":
                    try:
                        from modules.agent.tools.gmail_mcp_client import send_approval_request_email

                        draft_files = generated_doc.get("files") or {}
                        draft_attachments = list(dict.fromkeys(
                            p for p in [draft_files.get("pdf_path"), draft_files.get("po_pdf_path")] if p
                        ))
                        requester_str = f"{user.full_name} ({user.erp_employee_code or user.username})"

                        send_approval_request_email(
                            work_order_number=draft_wo_no,
                            title=draft_wo.work_title,
                            requester_label=requester_str,
                            block_id=block_id_draft,
                            branch_name=draft_wo.work_region,
                            work_zone=draft_wo.work_zone,
                            execution_type=generated_doc.get("execution_type") or "IN_HOUSE",
                            summary_text=generated_doc.get("instruction_text") or generated_doc.get("content") or "",
                            pdf_paths=draft_attachments,
                        )
                    except Exception as notify_err:
                        print(f"⚠️ [결재 상신 알림 메일(비차단)]: {notify_err}")   

                # 채팅창 결재 버튼(pending_doc)과 DB 스냅샷에도 work_id / instruction_id 동기화
                for c in chunks_to_save:
                    if isinstance(c, dict) and c.get("_type") == "WORK_ORDER_FILES" and isinstance(c.get("doc"), dict):
                        c["doc"]["work_id"] = draft_wo.work_id
                        c["doc"]["instruction_id"] = draft_inst.instruction_id
                ai_msg.retrieval_chunks_json = json.dumps(chunks_to_save, ensure_ascii=False, default=str)

                draft_inst.external_env_json = json.dumps({
                    "weather": generated_doc.get("external_env_json") or {},
                    "files": generated_doc.get("files") or {},
                    "_draft_payload": generated_doc,
                    "_source_session_id": thread_id,
                }, ensure_ascii=False, default=str)

            # 4) AGENT_EXECUTIONS 상태를 RUNNING -> SUCCESS로 갱신
            intent_map = {
                "doc_generation": "DOC_GENERATION",
                "cad_planning": "CAD_PLANNING",
                "knowledge_qa": "WPS_LOOKUP",
                "vision_inspection_qa": "MCP_TOOL",
                "erp_resource_qa": "MCP_TOOL",
                "hr_worker_qa": "MCP_TOOL",
                "hr_safety_qa": "MCP_TOOL",
                "scm_partner_qa": "MCP_TOOL",
            }
            if exec_log:
                exec_log.work_id = draft_work_id
                exec_log.intent_type = intent_map.get(task_type, "QA")
                exec_log.current_state = f"COMPLETED_{task_type.upper()}"
                exec_log.selected_tools_json = json.dumps(
                    {"task_type": task_type, "rag_count": len(sources)}, ensure_ascii=False
                )
                exec_log.execution_time_ms = elapsed_ms
                exec_log.status_code = "SUCCESS"
                exec_log.error_message = None

            db.session.commit()
            print(f"✅ [Background Agent 완료] session={thread_id}, task={task_type}, 소요={elapsed_ms}ms")

        except Exception as e:
            db.session.rollback()
            traceback.print_exc()
            try:
                exec_log = AgentExecution.query.get(exec_id)
                if exec_log:
                    exec_log.status_code = "FAILED"
                    exec_log.current_state = "ERROR"
                    exec_log.error_message = f"{type(e).__name__}: {str(e)}"
                err_msg = AgentChatHistory(
                    session_id=thread_id,
                    user_id=user_id,
                    role_code="ASSISTANT",
                    content=f"❌ 에이전트 처리 중 오류가 발생했습니다: {type(e).__name__} - {str(e)}",
                    retrieval_chunks_json=None,
                )
                db.session.add(err_msg)
                db.session.commit()
            except Exception:
                db.session.rollback()
        finally:
            db.session.remove()


@service_bp.route("/api/assistant/ask", methods=["POST"])
@login_required
def ask_assistant_agent():
    """사용자 질문을 DB에 기록하고 백그라운드 스레드에서 에이전트를 비동기 실행합니다."""
    try:
        data = request.get_json(silent=True) or {}
        question = (data.get("question") or data.get("message") or "").strip()
        page_ctx = data.get("page_context") or {}
        if not question:
            return jsonify({"status": "ERROR", "message": "질문이나 작업지시 내용을 입력해 주세요."}), 400

        user = User.query.get_or_404(session["user_id"])
        req_sid = (data.get("session_id") or "").strip()
        if req_sid:
            thread_id = req_sid
            if thread_id.startswith("wf_"):
                session["workflow_thread_id"] = thread_id
            else:
                session["assistant_thread_id"] = thread_id
        elif data.get("new_session"):
            thread_id = f"wf_{user.username}_{uuid.uuid4().hex[:8]}"
            session["workflow_thread_id"] = thread_id
        else:
            existing_ast = (session.get("assistant_thread_id") or "").strip()
            if not existing_ast or existing_ast.startswith("wf_"):
                existing_ast = f"ast_{user.username}_{uuid.uuid4().hex[:6]}"
            thread_id = existing_ast
            session["assistant_thread_id"] = thread_id
        session["last_agent_thread_id"] = thread_id

        # 이미 같은 대화방에 실행 중인 작업이 있으면 중복 실행 방지
        if _check_session_running(user.user_id, thread_id):
            return jsonify({
                "status": "RUNNING",
                "session_id": thread_id,
                "message": "이전 요청을 백그라운드에서 처리 중입니다.",
            }), 202

        # 1) 사용자 질문 및 RUNNING 상태 실행 로그 즉시 커밋
        user_msg = AgentChatHistory(
            session_id=thread_id,
            user_id=user.user_id,
            role_code="USER",
            content=question,
            retrieval_chunks_json=None,
        )
        db.session.add(user_msg)

        exec_log = AgentExecution(
            session_id=thread_id,
            user_id=user.user_id,
            work_id=None,
            intent_type="QA",
            current_state="RUNNING_AGENT",
            selected_tools_json=None,
            execution_time_ms=0.0,
            status_code="RUNNING",
            error_message=None,
        )
        db.session.add(exec_log)
        db.session.commit()

        ctx_prefix = ""
        if isinstance(page_ctx, dict) and page_ctx:
            ctx_parts = []
            if page_ctx.get("page_title"):
                ctx_parts.append(f"현재화면={page_ctx.get('page_title')}")
            sel = page_ctx.get("selected_work") or {}
            if isinstance(sel, dict) and sel.get("block_id"):
                sel_parts = []
                if sel.get("branch_code"):
                    sel_parts.append(f"야드={sel.get('branch_code')}")
                if sel.get("ship_code"):
                    sel_parts.append(f"호선={sel.get('ship_code')}")
                sel_parts.append(f"블록={sel.get('block_id')}")
                ctx_parts.append(" ".join(sel_parts))
            if page_ctx.get("summary"):
                ctx_parts.append(f"화면요약={page_ctx.get('summary')}")
            if ctx_parts:
                ctx_prefix = "[현재 화면 컨텍스트: " + " | ".join(ctx_parts) + "]\n"

        enriched_query = f"{ctx_prefix}{question}" if ctx_prefix else question
        ctx_branch = (
            (page_ctx.get("selected_work") or {}).get("branch_code")
            or page_ctx.get("branch_code")
            or user.erp_branch_code
            or _get_default_branch_code(user)
        )

        today_kst = _fmt_kst(datetime.utcnow(), "%Y-%m-%d")
        page_ctx["today_work_queue"] = _get_today_work_queue_for_agent(today_kst)

        state_input = {
            "messages": [HumanMessage(content=enriched_query)],
            "user_query": enriched_query,
            "user_id": str(user.user_id),
            "user_name": f"{user.full_name} ({user.erp_employee_code or user.username})",
            "user_role": user.role,
            "user_type": user.user_type,
            "can_access_erp": user.can_access_erp or "N",
            "can_access_internal_rag": user.can_access_internal_rag or "N",
            "can_control_robot": user.can_control_robot or "N",
            "default_workspace": _get_default_work_zone(ctx_branch, user),
            "branch_code": ctx_branch,
            "work_id": str((page_ctx.get("selected_work") or {}).get("work_id") or "") or None,
            "page_context": page_ctx,
            "cad_dxf_path": (data.get("cad_dxf_path") or "").strip() or None,
            "cad_pdf_path": (data.get("cad_pdf_path") or "").strip() or None,
            "hitl_approved": False,
            "generated_document": None,
            "weather_data": None,
            "vision_data": None,
            "partner_erp_plan": None,
            "team2_plan": None,
        }

        app_obj = current_app._get_current_object()
        worker = threading.Thread(
            target=_run_assistant_background,
            args=(app_obj, user.user_id, thread_id, exec_log.execution_id, question, state_input),
            daemon=True,
        )
        worker.start()

        return jsonify({
            "status": "RUNNING",
            "session_id": thread_id,
            "execution_id": exec_log.execution_id,
        }), 202

    except Exception as e:
        db.session.rollback()
        traceback.print_exc()
        return jsonify({
            "status": "ERROR",
            "message": f"요청 접수 중 오류 발생: {type(e).__name__} - {str(e)}"
        }), 500

STEP_STATUS_LABELS = {
    "RUNNING_AGENT": "요청 내용과 기존 문서 중복 여부를 확인하고 있습니다.",
    "top_supervisor_init": "작업 조건과 세션 상태를 초기화하고 있습니다.",
    "team1_analysis": "야드 자재 재고·작업자 자격·설비 가용 상태를 점검하고 있습니다.",
    "team2_search": "용접 규격서·현장 기상·비전 정보·협력사 A2A 협의를 진행하고 있습니다.",
    "team2_knowledge": "용접 규격서·현장 기상·비전 정보·협력사 자원을 조회하고 있습니다.",
    "team3_docgen": "거버넌스 안전 인터록 검증 후 공식 문서를 생성하고 있습니다.",
    "team4_planning": "CAD 선체 구조 도면을 해석하고 블록 분할 및 APS 공정을 편성하고 있습니다.",
}

STEP_PROGRESS_MAP = {
    "RUNNING_AGENT": 18,
    "top_supervisor_init": 25,
    "team1_analysis": 48,
    "team2_search": 72,
    "team2_knowledge": 72,
    "team3_docgen": 92,
    "team4_planning": 80,
}


@service_bp.route("/api/assistant/status/<session_id>", methods=["GET"])
@login_required
def get_assistant_execution_status(session_id):
    """백그라운드 에이전트 실행 상태 및 완료 결과를 조회하는 경량 폴링 API"""
    user = User.query.get_or_404(session["user_id"])

    if _check_session_running(user.user_id, session_id):
        running_exec = (
            AgentExecution.query
            .filter_by(user_id=user.user_id, session_id=session_id, status_code="RUNNING")
            .order_by(AgentExecution.execution_id.desc())
            .first()
        )
        raw_state = (running_exec.current_state if running_exec else "") or "RUNNING_AGENT"
        step_msg = STEP_STATUS_LABELS.get(raw_state, "🤖 AI 어시스턴트가 에이전트 협업 작업을 처리 중입니다...")
        return jsonify({
            "status": "RUNNING",
            "session_id": session_id,
            "current_state": raw_state,
            "progress_pct": STEP_PROGRESS_MAP.get(raw_state, 35),
            "step_message": step_msg,
        })

    latest_exec = (
        AgentExecution.query
        .filter_by(user_id=user.user_id, session_id=session_id)
        .order_by(AgentExecution.execution_id.desc())
        .first()
    )
    if not latest_exec:
        return jsonify({"status": "IDLE", "session_id": session_id})

    last_ai = (
        AgentChatHistory.query
        .filter_by(user_id=user.user_id, session_id=session_id, role_code="ASSISTANT")
        .order_by(AgentChatHistory.message_id.desc())
        .first()
    )

    sources = []
    saved_files = None
    saved_status = "DRAFT"
    saved_doc = None
    result_blocks = {}
    if last_ai and last_ai.retrieval_chunks_json:
        raw_list = _parse_json_or_literal(last_ai.retrieval_chunks_json)
        for item in raw_list:
            if isinstance(item, dict) and item.get("_type") == "WORK_ORDER_FILES":
                saved_files = item.get("files")
                saved_status = item.get("approval_status", "DRAFT")
                saved_doc = item.get("doc")
            elif isinstance(item, dict) and item.get("_type") == "UI_RESULT_BLOCKS":
                result_blocks = item
            else:
                sources.append(item)

    if saved_doc and saved_files and not saved_doc.get("files"):
        saved_doc["files"] = saved_files

    task_type = "knowledge_qa"
    if latest_exec.selected_tools_json:
        try:
            meta = json.loads(_read_clob(latest_exec.selected_tools_json))
            task_type = meta.get("task_type") or task_type
        except Exception:
            pass

    return jsonify({
        "status": latest_exec.status_code,
        "execution_id": latest_exec.execution_id,
        "session_id": session_id,
        "answer": _read_clob(last_ai.content) if last_ai else (latest_exec.error_message or "응답이 없습니다."),
        "task_type": task_type,
        "execution_time_ms": latest_exec.execution_time_ms or 0.0,
        "sources": _format_top_sources(sources, limit=3),
        "files": saved_files,
        "approval_status": saved_status,
        "generated_document": saved_doc,
        "result_blocks": result_blocks,
    })


@service_bp.route("/api/assistant/active", methods=["GET"])
@login_required
def get_active_assistant_task():
    """
    다른 페이지로 이동했다가 돌아와도 백그라운드에서 진행 중이거나 방금 완료된
    Agent 비동기 작업 상태를 끊김 없이 복원하기 위한 전역 조회 API
    """
    user = User.query.get_or_404(session["user_id"])

    # 1) 현재 사용자의 RUNNING 작업 우선 조회
    running_exec = (
        AgentExecution.query
        .filter_by(user_id=user.user_id, status_code="RUNNING")
        .order_by(AgentExecution.execution_id.desc())
        .first()
    )
    if running_exec and _check_session_running(user.user_id, running_exec.session_id):
        last_u = (
            AgentChatHistory.query
            .filter_by(user_id=user.user_id, session_id=running_exec.session_id, role_code="USER")
            .order_by(AgentChatHistory.message_id.desc())
            .first()
        )
        raw_state = running_exec.current_state or "RUNNING_AGENT"
        is_wf = str(running_exec.session_id or "").startswith("wf_")
        ret_url = (
            url_for("service.agent_analyze_page", session_id=running_exec.session_id)
            if is_wf else url_for("service.workspace_page", resume=1)
        )
        return jsonify({
            "status": "RUNNING",
            "session_id": running_exec.session_id,
            "is_workflow": is_wf,
            "return_url": ret_url,
            "progress_pct": STEP_PROGRESS_MAP.get(raw_state, 35),
            "question": _read_clob(last_u.content) if last_u else "",
            "current_state": raw_state,
            "step_message": STEP_STATUS_LABELS.get(raw_state, "요청 내용을 백그라운드에서 분석 중입니다..."),
        })

    # 2) 현재 브라우저 세션에서 방금 완료된 마지막 에이전트 작업 복원
    sid = session.get("last_agent_thread_id") or session.get("assistant_thread_id")
    if not sid:
        return jsonify({"status": "IDLE"})

    latest_exec = (
        AgentExecution.query
        .filter_by(user_id=user.user_id, session_id=sid)
        .order_by(AgentExecution.execution_id.desc())
        .first()
    )
    if not latest_exec:
        return jsonify({"status": "IDLE"})

    last_u = (
        AgentChatHistory.query
        .filter_by(user_id=user.user_id, session_id=sid, role_code="USER")
        .order_by(AgentChatHistory.message_id.desc())
        .first()
    )
    last_ai = (
        AgentChatHistory.query
        .filter_by(user_id=user.user_id, session_id=sid, role_code="ASSISTANT")
        .order_by(AgentChatHistory.message_id.desc())
        .first()
    )
    sources, saved_files, saved_status, saved_doc, result_blocks = [], None, "DRAFT", None, {}
    if last_ai and last_ai.retrieval_chunks_json:
        for item in _parse_json_or_literal(last_ai.retrieval_chunks_json):
            if isinstance(item, dict) and item.get("_type") == "WORK_ORDER_FILES":
                saved_files = item.get("files")
                saved_status = item.get("approval_status", "DRAFT")
                saved_doc = item.get("doc")
            elif isinstance(item, dict) and item.get("_type") == "UI_RESULT_BLOCKS":
                result_blocks = item
            else:
                sources.append(item)

    if saved_doc and saved_files and not saved_doc.get("files"):
        saved_doc["files"] = saved_files

    task_type = "knowledge_qa"
    if latest_exec.selected_tools_json:
        try:
            meta = json.loads(_read_clob(latest_exec.selected_tools_json))
            task_type = meta.get("task_type") or task_type
        except Exception:
            pass

    is_wf = str(sid or "").startswith("wf_")
    ret_url = (
        url_for("service.agent_plan_page", session_id=sid)
        if is_wf else url_for("service.workspace_page", resume=1)
    )
    return jsonify({
        "status": latest_exec.status_code,
        "execution_id": latest_exec.execution_id,
        "session_id": sid,
        "is_workflow": is_wf,
        "return_url": ret_url,
        "progress_pct": 100 if latest_exec.status_code == "SUCCESS" else 0,
        "question": _read_clob(last_u.content) if last_u else "",
        "answer": _read_clob(last_ai.content) if last_ai else (latest_exec.error_message or ""),
        "task_type": task_type,
        "sources": _format_top_sources(sources, limit=3),
        "files": saved_files,
        "approval_status": saved_status,
        "generated_document": saved_doc,
        "result_blocks": result_blocks,
    })


@service_bp.route("/api/assistant/approve", methods=["POST"])
@login_required
def approve_work_instruction():
    """생성된 작업지시서 초안(DRAFT)을 관리자가 최종 승인(APPROVED)하여 ERP 및 DB에 커밋"""
    user = User.query.get_or_404(session["user_id"])
    if user.role not in ("ADMIN", "MANAGER"):
        return jsonify({"status": "ERROR", "message": "작업지시 최종 승인은 관리자(ADMIN/MANAGER)만 가능합니다."}), 403

    payload = request.get_json(silent=True) or {}
    action = payload.get("action", "APPROVE")
    doc = payload.get("doc") or {}

    work_id = payload.get("work_id") or doc.get("work_id")
    instruction_id = payload.get("instruction_id") or doc.get("instruction_id")

    target_wo = WorkOrder.query.get(work_id) if work_id else None
    target_inst = WorkInstruction.query.get(instruction_id) if instruction_id else (
        WorkInstruction.query.filter_by(work_id=target_wo.work_id).order_by(WorkInstruction.instruction_id.desc()).first()
        if target_wo else None
    )

    source_session_id = None
    if target_inst and target_inst.external_env_json:
        raw_env = _read_clob(target_inst.external_env_json).strip()
        env_meta = None
        if raw_env:
            try:
                env_meta = json.loads(raw_env)
            except Exception:
                try:
                    env_meta = ast.literal_eval(raw_env)
                except Exception as e:
                    print(f"⚠️ [_draft_payload 복원 경고]: {e}")
        if isinstance(env_meta, dict):
            saved_payload = env_meta.get("_draft_payload")
            if isinstance(saved_payload, dict) and not doc.get("welding_params_json"):
                doc = saved_payload
            source_session_id = env_meta.get("_source_session_id")

    # 2차 안전장치: external_env_json에서 복원 못 했을 경우 해당 세션의 AI 메시지 청크에서 복원
    if not doc.get("welding_params_json") and source_session_id:
        last_draft_ai = (
            AgentChatHistory.query
            .filter_by(session_id=source_session_id, role_code="ASSISTANT")
            .order_by(AgentChatHistory.message_id.desc())
            .first()
        )
        if last_draft_ai:
            for item in _parse_json_or_literal(last_draft_ai.retrieval_chunks_json):
                if isinstance(item, dict) and item.get("_type") == "WORK_ORDER_FILES" and isinstance(item.get("doc"), dict):
                    doc = item["doc"]
                    break

    params = doc.get("parameters") or {}
    partner_plan = doc.get("partner_erp_plan") or {}
    is_outsourced = (
        doc.get("execution_type") == "OUTSOURCED_B2B"
        or bool((doc.get("erp_commit") or {}).get("is_outsourced"))
    )

    if not target_wo and doc.get("work_order_number"):
        target_wo = WorkOrder.query.filter(
            WorkOrder.work_no.like(f"{doc.get('work_order_number')}%")
        ).first()
    if target_wo and not target_inst:
        target_inst = (
            WorkInstruction.query.filter_by(work_id=target_wo.work_id)
            .order_by(WorkInstruction.instruction_id.desc())
            .first()
        )

    if action == "REJECT":
        if target_inst:
            target_inst.approval_status = "REJECTED"
            target_inst.approved_by = user.user_id
        if target_wo:
            target_wo.status_code = "SUSPENDED"
            target_wo.work_title = str(target_wo.work_title or "").replace("[DRAFT]", "[REJECTED]")

        # 반려된 초안의 블록·작업자를 LangGraph 세션 메모리(drafted_*_history)에서도 즉시 해제
        reject_sid = source_session_id or session.get("assistant_thread_id")
        if reject_sid:
            try:
                from modules.agent.supervisor import ship_agent_app

                cfg = {"configurable": {"thread_id": reject_sid}}
                snap = ship_agent_app.get_state(cfg)
                cur_vals = (snap.values or {}) if snap else {}

                rej_blk = str(
                    (params.get("block_id") if isinstance(params, dict) else "")
                    or (target_wo.block_code if target_wo else "")
                ).strip().upper()
                rej_wrk = str(
                    (doc.get("erp_commit") or {}).get("worker_name")
                    or (params.get("worker_name") if isinstance(params, dict) else "")
                ).strip()

                new_blks = [b for b in (cur_vals.get("drafted_blocks_history") or []) if str(b).upper() != rej_blk]
                new_wrks = [w for w in (cur_vals.get("drafted_workers_history") or []) if str(w) != rej_wrk]
                new_ex_blks = [b for b in (cur_vals.get("excluded_blocks") or []) if str(b).upper() != rej_blk]
                new_ex_wrks = [w for w in (cur_vals.get("excluded_workers") or []) if str(w) != rej_wrk]

                ship_agent_app.update_state(
                    cfg,
                    {
                        "generated_document": None,
                        "drafted_blocks_history": new_blks,
                        "drafted_workers_history": new_wrks,
                        "excluded_blocks": new_ex_blks,
                        "excluded_workers": new_ex_wrks,
                    },
                )
            except Exception as state_err:
                print(f"⚠️ [반려 시 세션 이력 해제 경고]: {state_err}")

        db.session.commit()
        return jsonify({
            "status": "REJECTED",
            "message": f"❌ [요청 반려] {user.full_name} 관리자에 의해 요청이 반려 처리되었습니다."
        })

    if target_inst and target_inst.approval_status in ("APPROVED", "REJECTED"):
        return jsonify({"status": "CONFLICT", "message": f"이미 처리 완료된 문서입니다 ({target_inst.approval_status})."}), 409

    try:
        from modules.agent.tools.erp_tools import commit_erp_work_order
        from modules.agent.tools.partner_mcp_client import dispatch_partner_b2b_order_via_mcp
        from modules.agent.tools.document_tools import (
            export_work_order_file,
            export_outsourcing_po_pdf,
            export_heavy_lifting_plan_pdf,
            log_inspection_history,
        )
        from modules.agent.tools.gmail_mcp_client import send_work_order_dispatch_email

        selected_partner = (partner_plan.get("selected_partner") or {}) if partner_plan else {}
        a2a_prop = (partner_plan.get("a2a_negotiation") or {}).get("proposal") or {}
        erp_commit_draft = doc.get("erp_commit") or {}
        erp_res_status = doc.get("erp_resource_status") or {}
        worker_qual = erp_res_status.get("worker_qualification") or {}

        is_lifting_plan = (
            doc.get("doc_type") == "HEAVY_LIFTING_PLAN"
            or str(doc.get("work_order_number") or "").upper().startswith("HLP-")
            or (target_wo is not None and str(target_wo.process_code or "").upper() == "LIFTING")
        )
        is_standalone_po = bool(
            doc.get("is_standalone_po")
            or erp_commit_draft.get("is_standalone_po")
            or (doc.get("welding_params_json") or {}).get("standalone_po")
            or str(doc.get("work_order_number") or "").upper().startswith("PO-")
        )

        lot_no = (
            "HEAVY-LIFTING" if is_lifting_plan
            else (doc.get("allocated_lot_no") or erp_commit_draft.get("allocated_lot_no") or erp_res_status.get("assigned_lot_no") or "LOT-E71T1-202610-01")
        )
        first_blk_a = ErpBlockMaster.query.first()
        block_id = params.get("block_id") or (target_wo.block_code if target_wo else (first_blk_a.block_id if first_blk_a else "UNASSIGNED"))
        worker_id = erp_commit_draft.get("worker_id") or worker_qual.get("worker_id")
        worker_name = erp_commit_draft.get("worker_name") or params.get("worker_name") or worker_qual.get("worker_name") or user.full_name
        vehicle_code = (
            a2a_prop.get("assigned_vehicle_code")
            or doc.get("assigned_vehicle_code")
            or erp_commit_draft.get("assigned_vehicle_code")
            or erp_res_status.get("assigned_vehicle_code")
        )
        wire_code = None if is_lifting_plan else (doc.get("wire_item_code") or doc.get("item_code") or erp_res_status.get("selected_wire_code"))
        req_wire_kg = 0.0 if is_lifting_plan else float(doc.get("reserve_wire_kg") or doc.get("order_qty_kg") or erp_commit_draft.get("reserved_wire_kg") or 15.0)
        branch_default_zone = (erp_res_status.get("branch_info") or {}).get("default_zone")
        delivery_zone = (
            params.get("work_zone")
            or branch_default_zone
            or (target_wo.work_zone if target_wo else None)
            or user.default_workspace
            or _get_default_work_zone(user=user)
        )
        resolved_partner_id = (
            a2a_prop.get("partner_id")
            or selected_partner.get("partner_id")
            or doc.get("partner_id")
            or erp_commit_draft.get("partner_id")
            or _get_hq_company_code()
        )

        if is_standalone_po:
            po_no_now = f"PO-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            mcp_res = dispatch_partner_b2b_order_via_mcp(
                po_no=po_no_now,
                wo_no=po_no_now,
                partner_id=resolved_partner_id,
                ordered_ref_code=wire_code or vehicle_code or worker_id or "MATERIAL",
                order_qty=req_wire_kg if req_wire_kg > 0 else 1.0,
                allocated_lot_or_id=lot_no or worker_id or "B2B-ALLOC",
                delivery_yard_zone=delivery_zone or "ZONE-A-BAY1",
            )
            if mcp_res.get("status") not in ("CONFIRMED", "SUCCESS"):
                db.session.rollback()
                return jsonify({
                    "status": "ERROR",
                    "message": f"협력사 발주 접수 실패: {mcp_res.get('error_message') or mcp_res}",
                }), 409
            commit_res = {
                "erp_transaction_status": "COMMITTED",
                "work_order_number": po_no_now,
                "po_number": po_no_now,
                "b2b_po_ack": mcp_res.get("b2b_ack") or po_no_now,
                "execution_type": "OUTSOURCED_B2B",
                "partner_id": resolved_partner_id,
                "reserved_wire_kg": req_wire_kg,
            }
        else:
            commit_res = commit_erp_work_order.invoke({
                "block_id": block_id,
                "material": params.get("material") or (target_wo.material_grade if target_wo else "AH36"),
                "allocated_lot_no": lot_no,
                "worker_name": worker_name,
                "worker_id": worker_id,
                "assigned_vehicle_code": None if vehicle_code == "-" else vehicle_code,
                "wire_item_code": wire_code,
                "is_outsourced": is_outsourced,
                "partner_id": resolved_partner_id,
                "reserve_wire_kg": req_wire_kg,
                "delivery_yard_zone": delivery_zone or "ZONE-A-BAY1",
            })
            if commit_res.get("erp_transaction_status") != "COMMITTED":
                db.session.rollback()
                return jsonify({
                    "status": "ERROR",
                    "message": f"ERP 원장 커밋 실패({commit_res.get('erp_transaction_status')}): {commit_res.get('error_message') or '자원 충돌 또는 재고 부족'}",
                }), 409

        wo_no = commit_res.get("work_order_number") or f"WO-{uuid.uuid4().hex[:8].upper()}"
        if is_lifting_plan and wo_no.startswith("WO-"):
            wo_no = "HLP-" + wo_no[3:]
        approver_label = f"{user.full_name} ({user.erp_employee_code or user.username})"

        if not target_wo and doc.get("work_order_number"):
            target_wo = WorkOrder.query.filter_by(work_no=doc.get("work_order_number")).first()

        requester_user = User.query.get(target_wo.requested_by) if (target_wo and target_wo.requested_by) else user
        reviewer_label = f"{requester_user.full_name} ({requester_user.erp_employee_code or requester_user.username})"

        final_doc_data = dict(doc)
        final_doc_data["work_order_number"] = wo_no
        final_doc_data["erp_commit"] = commit_res
        final_doc_data["status"] = "APPROVED"
        final_doc_data["approval_status"] = "APPROVED"
        final_doc_data["reviewed_by"] = reviewer_label
        final_doc_data["approved_by"] = approver_label

        # [추가] PO PDF 품목명·품번·납품야드·구역 누락 방지 보강
        merged_params = dict(final_doc_data.get("parameters") or {})
        resolved_branch_code = (
            merged_params.get("branch_code")
            or (target_wo.work_region if target_wo else None)
            or user.erp_branch_code
            or _get_default_branch_code(user)
        )
        merged_params["branch_code"] = resolved_branch_code
        merged_params["work_zone"] = delivery_zone
        final_doc_data["parameters"] = merged_params

        if wire_code and not final_doc_data.get("wire_item_code"):
            final_doc_data["wire_item_code"] = wire_code
        if req_wire_kg and not final_doc_data.get("reserve_wire_kg"):
            final_doc_data["reserve_wire_kg"] = req_wire_kg

        # 야드명(branch_name) 및 품목명(item_name) 보강
        br_obj = ErpBranch.query.filter_by(branch_code=resolved_branch_code).first()
        if br_obj:
            erp_st = dict(final_doc_data.get("erp_resource_status") or {})
            b_info = dict(erp_st.get("branch_info") or {})
            b_info.setdefault("branch_code", br_obj.branch_code)
            b_info.setdefault("branch_name", br_obj.branch_name)
            erp_st["branch_info"] = b_info
            final_doc_data["erp_resource_status"] = erp_st

        if is_standalone_po and wire_code:
            p_plan = dict(final_doc_data.get("partner_erp_plan") or {})
            sel_p = dict(p_plan.get("selected_partner") or {})
            sel_p.setdefault("hq_item_code", wire_code)
            if not sel_p.get("item_name"):
                b2b_m = B2BDaehanMaterial.query.filter_by(hq_item_code=wire_code).first()
                inv_m = ErpBomInventory.query.filter_by(item_code=wire_code).first()
                sel_p["item_name"] = (b2b_m.item_name if b2b_m else None) or (inv_m.item_name if inv_m else wire_code)
            p_plan["selected_partner"] = sel_p
            final_doc_data["partner_erp_plan"] = p_plan
            
        if not final_doc_data.get("weather") and final_doc_data.get("external_env_json"):
            final_doc_data["weather"] = final_doc_data["external_env_json"]

        if is_standalone_po:
            file_links = {"status": "SUCCESS"}
        elif is_lifting_plan:
            hlp_raw = export_heavy_lifting_plan_pdf.invoke({
                "document_data": final_doc_data,
                "file_prefix": f"heavy_lifting_plan_{block_id}",
            })
            file_links = json.loads(hlp_raw) if isinstance(hlp_raw, str) else {}
        else:
            export_raw = export_work_order_file.invoke({
                "document_data": final_doc_data,
                "file_prefix": f"weld_order_{block_id}",
            })
            file_links = json.loads(export_raw) if isinstance(export_raw, str) else {}

        po_pdf_path = None
        resolved_po_no = commit_res.get("po_number")
        if is_outsourced or is_standalone_po:
            po_raw = export_outsourcing_po_pdf.invoke({
                "document_data": final_doc_data,
            })
            po_res = json.loads(po_raw) if isinstance(po_raw, str) else {}
            if po_res.get("status") == "SUCCESS":
                resolved_po_no = po_res.get("po_number") or resolved_po_no
                po_pdf_path = po_res.get("po_pdf_path")
                file_links["po_pdf_path"] = po_pdf_path
                file_links["download_po_pdf_url"] = po_res.get("download_po_pdf_url")
                if is_standalone_po and not file_links.get("download_pdf_url"):
                    file_links["pdf_path"] = po_pdf_path
                    file_links["download_pdf_url"] = po_res.get("download_po_pdf_url")

        file_links = _normalize_file_urls(file_links)

        # 해외 공개 Gmail MCP (@gongrzhe/server-gmail-autoauth-mcp) 자동 메일 발송
        gmail_result = None
        if is_outsourced or is_standalone_po:
            attachments_to_send = list(dict.fromkeys(
                p for p in [file_links.get("pdf_path"), po_pdf_path] if p
            ))
            partner_display_name = (
                selected_partner.get("partner_name")
                or resolved_partner_id
                or "외주협력사"
            )
            gmail_result = send_work_order_dispatch_email(
                work_order_number=wo_no,
                po_number=resolved_po_no,
                partner_name=partner_display_name,
                block_id=block_id,
                branch_name=params.get("branch_code") or user.erp_branch_code or _get_default_branch_code(user),
                work_zone=delivery_zone,
                process_code=params.get("process") or "-",
                material_grade=params.get("material") or "-",
                thickness_mm=params.get("thickness") or "-",
                worker_name=worker_name,
                approver_label=approver_label,
                pdf_paths=attachments_to_send,
            )

        log_inspection_history.invoke({
            "session_id": wo_no,
            "query": f"HITL 관리자 승인 완료 ({approver_label}): {block_id}",
            "status": "APPROVED",
        })

        raw_thick = str(params.get("thickness", "20")).upper().replace("T", "").replace("MM", "").strip()
        thickness_val = float(raw_thick) if raw_thick.replace(".", "", 1).isdigit() else 20.0
        clean_title = str(doc.get("title") or f"{block_id} 자동용접 작업지시").replace("[DRAFT]", "[APPROVED]")

        if target_wo:
            target_wo.work_no = wo_no
            target_wo.work_title = clean_title
            target_wo.work_description = f"AI 어시스턴트 발행 ({approver_label} 승인)"
            target_wo.work_zone = delivery_zone
            target_wo.status_code = "IN_PROGRESS"
            if is_standalone_po:
                target_wo.requested_at = datetime.utcnow()
            target_wo.updated_at = datetime.utcnow()
            db.session.flush()
            active_wo = target_wo
        else:
            active_wo = WorkOrder(
                work_no=wo_no,
                work_title=clean_title,
                work_description=f"AI 어시스턴트 발행 ({approver_label} 승인)",
                ship_code=params.get("ship_code") or (first_blk_a.ship_code if first_blk_a else "UNASSIGNED"),
                block_code=block_id,
                work_region=params.get("branch_code") or user.erp_branch_code or _get_default_branch_code(user),
                work_zone=delivery_zone,
                process_code=params.get("process") or "FCAW",
                material_grade=params.get("material") or (target_wo.material_grade if target_wo else "N/A"),
                thickness_mm=thickness_val,
                weld_position=params.get("weld_position") or "1G",
                status_code="IN_PROGRESS",
                requested_by=user.user_id,
            )
            db.session.add(active_wo)
            db.session.flush()

        if not target_inst:
            target_inst = (
                WorkInstruction.query
                .filter_by(work_id=active_wo.work_id)
                .order_by(WorkInstruction.instruction_id.desc())
                .first()
            )

        if target_inst:
            target_inst.approval_status = "APPROVED"
            target_inst.approved_by = user.user_id
            try:
                prev_env = json.loads(_read_clob(target_inst.external_env_json)) if target_inst.external_env_json else {}
                if not isinstance(prev_env, dict):
                    prev_env = {"weather": prev_env}
            except Exception:
                prev_env = {}
            merged_files = dict(prev_env.get("files") or {})
            merged_files.update({k: v for k, v in file_links.items() if v})
            prev_env["files"] = _normalize_file_urls(merged_files)
            target_inst.external_env_json = json.dumps(prev_env, ensure_ascii=False, default=str)
        else:
            target_inst = WorkInstruction(
                work_id=active_wo.work_id,
                revision_no="Rev.1",
                instruction_text=doc.get("instruction_text") or doc.get("content") or "작업지침 본문",
                welding_params_json=json.dumps(doc.get("welding_params_json") or params, ensure_ascii=False),
                source_refs_json=json.dumps(doc.get("source_refs_json") or [], ensure_ascii=False),
                external_env_json=json.dumps({
                    "weather": doc.get("external_env_json") or {},
                    "files": file_links,
                }, ensure_ascii=False),
                approval_status="APPROVED",
                approved_by=user.user_id,
            )
            db.session.add(target_inst)

        # 기안자의 원래 대화방 말풍선도 APPROVED 상태로 동기화
        target_sid = source_session_id or session.get("assistant_thread_id")
        if target_sid and file_links:
            last_ai_msg = (
                AgentChatHistory.query
                .filter_by(session_id=target_sid, role_code="ASSISTANT")
                .order_by(AgentChatHistory.message_id.desc())
                .first()
            )
            if last_ai_msg:
                existing_chunks = _parse_json_or_literal(last_ai_msg.retrieval_chunks_json)
                existing_chunks = [
                    c for c in existing_chunks
                    if not (isinstance(c, dict) and c.get("_type") == "WORK_ORDER_FILES")
                ]
                existing_chunks.append({
                    "_type": "WORK_ORDER_FILES",
                    "files": file_links,
                    "approval_status": "APPROVED",
                    "doc": None,
                })
                last_ai_msg.retrieval_chunks_json = json.dumps(existing_chunks, ensure_ascii=False, default=str)

                prev_content = _read_clob(last_ai_msg.content)
                draft_wo_no = erp_commit_draft.get("work_order_number") or f"WO-DRAFT-{block_id}"
                updated_content = prev_content.replace(draft_wo_no, wo_no)

                mail_note = ""
                if gmail_result and gmail_result.get("status") == "SUCCESS":
                    to_addr = ", ".join(gmail_result.get("to") or [])
                    mail_note = f" (📧 Gmail MCP 발송 완료: `{to_addr}`, 발주서 `{resolved_po_no}` 첨부)"

                draft_notice_prefix = "> ⚠️ **[관리자 결재 대기 (`APPROVAL_STATUS: DRAFT`)]**"
                committed_notice = (
                    f"> ✅ **[원장 커밋 완료 (`STATUS: COMMITTED`)]** {approver_label} 결재로 "
                    f"공식 작업지시 번호 `{wo_no}`의 `MES_WORK_ORDER_DISPATCH` 배정 및 자재 선점이 확정되었습니다.{mail_note}"
                )

                if draft_notice_prefix in updated_content:
                    updated_content = updated_content.split(draft_notice_prefix)[0].rstrip() + "\n\n" + committed_notice
                elif "[원장 커밋 완료" not in updated_content:
                    updated_content = updated_content + "\n\n" + committed_notice

                last_ai_msg.content = updated_content
        db.session.commit()

        res_msg = f"✅ [최종 승인 완료] {approver_label} 결재로 작업번호 [{wo_no}] ERP 자원 배정 및 지침서 등록이 확정되었습니다!"
        if gmail_result and gmail_result.get("status") == "SUCCESS":
            res_msg += f" (📧 협력사 메일 및 발주서 [{resolved_po_no}] 자동 발송 완료)"

        return jsonify({
            "status": "APPROVED",
            "message": res_msg,
            "files": file_links,
            "gmail_dispatch": gmail_result,
        })
    except Exception as e:
        db.session.rollback()
        traceback.print_exc()
        return jsonify({"status": "ERROR", "message": f"승인 커밋 오류: {str(e)}"}), 500


@service_bp.route("/api/files/download/<date_str>/<filename>", methods=["GET"])
@login_required
def download_generated_work_order(date_str, filename):
    target_dir = PROJECT_ROOT / "generated_docs" / "outputs" / date_str
    target_file = target_dir / filename
    if not target_file.exists():
        abort(404)

    is_pdf = filename.lower().endswith(".pdf")
    return send_from_directory(
        str(target_dir),
        filename,
        as_attachment=not is_pdf,
    )


# =====================================================================
# 2. 공통 유틸리티 (CAD/WORK_PLANS 안전 조회 · 문서 파일 · 진척률)
# =====================================================================
_KST = timezone(timedelta(hours=9))
_NON_HULL_CAD_KEYWORDS = (
    "propeller", "prop", "openwater", "marin", "sva",
    "kp505", "kp458", "rudder", "rud", "blade", "nozzle", "boss", "hub", "skeg",
)


def _now_kst() -> datetime:
    return datetime.now(_KST)


def _today_kst_str() -> str:
    return _now_kst().strftime("%Y-%m-%d")


def _to_kst(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc).astimezone(_KST)
    return dt.astimezone(_KST)


def _fmt_kst(dt: datetime | None, fmt: str = "%Y-%m-%d %H:%M") -> str:
    kst_dt = _to_kst(dt)
    return kst_dt.strftime(fmt) if kst_dt else "-"


def _is_non_hull_cad_file(file_name: str | None, storage_uri: str | None = None) -> bool:
    from urllib.parse import unquote
    raw = unquote(f"{file_name or ''} {storage_uri or ''}").lower()
    tokens = set(_re.split(r"[^a-z0-9]+", raw))
    if any(k in tokens for k in _NON_HULL_CAD_KEYWORDS):
        return True
    return any(sub in raw for sub in ("propeller", "openwater", "rudder", "kp505", "kp458", "nozzle"))


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return r * 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _calc_nav_eta(
    origin_lat,
    origin_lng,
    dest_lat,
    dest_lng,
    base_dt: datetime | None = None,
    prep_hours: float = 1.0,
) -> dict:
    """출발지(협력사)와 도착지(야드) DB 좌표를 이용해 도로 굴곡계수(1.28) · 화물차 평균속도(55km/h) 기반 네비게이션 ETA 계산"""
    base_kst = _to_kst(base_dt) or _now_kst()
    straight_km = None
    road_km = None
    drive_hours = 1.0

    try:
        if all(v is not None for v in (origin_lat, origin_lng, dest_lat, dest_lng)):
            straight_km = round(_haversine_km(float(origin_lat), float(origin_lng), float(dest_lat), float(dest_lng)), 1)
            road_km = round(max(1.5, straight_km * 1.28), 1)
            # 화물/중량물 운송 평균 시속 55km/h (최소 이동시간 20분)
            drive_hours = max(20.0 / 60.0, road_km / 55.0)
    except Exception:
        straight_km = None
        road_km = None
        drive_hours = 1.0

    total_hours = float(prep_hours or 0.0) + drive_hours
    eta_kst = base_kst + timedelta(hours=total_hours)
    drive_min = int(round(drive_hours * 60))
    drive_h_part, drive_m_part = divmod(drive_min, 60)
    drive_label = f"{drive_h_part}시간 {drive_m_part}분" if drive_h_part else f"{drive_m_part}분"

    return {
        "straight_km": straight_km,
        "road_km": road_km,
        "drive_minutes": drive_min,
        "drive_label": drive_label,
        "prep_hours": round(float(prep_hours or 0.0), 1),
        "total_hours": round(total_hours, 2),
        "eta_kst": eta_kst,
        "eta_str": eta_kst.strftime("%Y-%m-%d %H:%M"),
    }


def _sync_work_plan_to_erp_block_master(plan, drawing=None) -> bool:
    """WORK_PLANS에 등록된 블록이 ERP_BLOCK_MASTER에 없으면 DB 값 그대로 자동 동기화(UPSERT)하여 작업지시 생성 차단 방지"""
    if not plan or not plan.block_code:
        return False
    try:
        exists = ErpBlockMaster.query.filter_by(block_id=plan.block_code).first()
        if exists:
            return True
        ship_code = (drawing.ship_code if drawing and drawing.ship_code else None)
        if not ship_code and plan.drawing_id:
            dwg = CadDrawing.query.filter_by(drawing_id=plan.drawing_id).first()
            ship_code = dwg.ship_code if dwg else None
        if not ship_code:
            ship_code = f"HN-{plan.drawing_id[:10]}" if plan.drawing_id else "HN-PLAN"

        thick_val = float(plan.thickness_mm) if plan.thickness_mm is not None else 20.0
        thick_str = f"{int(thick_val)}T" if thick_val.is_integer() else f"{thick_val}T"

        new_blk = ErpBlockMaster(
            block_id=plan.block_code[:50],
            ship_code=ship_code[:50],
            block_name=(plan.block_name or plan.block_code)[:100],
            steel_type=(plan.material_grade or "N/A")[:50],
            thickness_mm=thick_str[:20],
            joint_type=(plan.joint_type or "BUTT")[:50],
            process=(plan.process_code or "FCAW")[:50],
            target_dock=(plan.work_zone or _get_default_work_zone(branch_code=plan.branch_code) or "ZONE-A-BAY1")[:50],
            branch_code=(plan.branch_code or _get_default_branch_code())[:50],
            weight_ton=plan.est_weight_ton if plan.est_weight_ton is not None else 10.0,
        )
        db.session.add(new_blk)
        db.session.commit()
        return True
    except Exception:
        db.session.rollback()
        return False


def _calc_cert_days_left(expiry_str: str | None) -> int | None:
    if not expiry_str:
        return None
    s = str(expiry_str).strip()[:10]
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d"):
        try:
            dt = datetime.strptime(s, fmt).date()
            return (dt - _now_kst().date()).days
        except ValueError:
            continue
    return None


def _format_cert_dday(days: int | None) -> tuple[str, str]:
    """만료일 D-Day 표시 문구 및 상태 코드 반환 (D--683 같은 이중 마이너스 방지)"""
    if days is None:
        return "-", "NORMAL"
    if days < 0:
        return f"만료됨 ({abs(days)}일 경과)", "EXPIRED"
    if days == 0:
        return "오늘 만료", "EXPIRED"
    if days <= 90:
        return f"D-{days} (임박)", "EXPIRING"
    return f"정상 (D-{days})", "NORMAL"


def _resolve_doc_abs_path(storage_uri: str | None, original_file_name: str | None = None) -> Path | None:
    uri = (storage_uri or "").strip().replace("\\", "/")
    if uri and not uri.startswith(("http://", "https://", "s3://")) and uri != "ARCHIVED_HISTORY":
        p = Path(uri)
        candidates = [p] if p.is_absolute() else [PROJECT_ROOT / uri]
        dpos = uri.lower().find("/data/")
        if dpos != -1:
            candidates.append(PROJECT_ROOT / uri[dpos + 1:])
        for cand in candidates:
            try:
                resolved = cand.resolve()
                if (PROJECT_ROOT.resolve() in resolved.parents or resolved == PROJECT_ROOT.resolve()) and resolved.is_file():
                    return resolved
            except Exception:
                continue
    if original_file_name:
        fname = Path(original_file_name).name
        data_root = PROJECT_ROOT / "data"
        for sub in ("cad_drawings", "internal_pdfs", "raw_pdfs"):
            sdir = data_root / sub
            if sdir.exists():
                for found in sdir.rglob(fname):
                    if found.is_file():
                        return found.resolve()
    return None


def _load_env_meta(inst) -> dict:
    if not inst or not inst.external_env_json:
        return {}
    raw_str = _read_clob(inst.external_env_json).strip()
    if not raw_str:
        return {}
    try:
        meta = json.loads(raw_str)
    except Exception:
        try:
            meta = ast.literal_eval(raw_str)
        except Exception:
            meta = {}
    return meta if isinstance(meta, dict) else {}


def _extract_inst_pdf_url(inst) -> str:
    """물리 PDF가 있으면 해당 경로를, 없으면 DB 원장 기반 공식 작업지시서 뷰 URL을 반환해 클릭 불가를 원천 차단"""
    if not inst:
        return ""
    meta = _load_env_meta(inst)
    files = meta.get("files") or (meta.get("_draft_payload") or {}).get("files") or {}
    raw_url = files.get("download_pdf_url") or ""
    if raw_url:
        parts = raw_url.strip("/").split("/")
        if len(parts) >= 2:
            date_str, filename = parts[-2], parts[-1]
            if (PROJECT_ROOT / "generated_docs" / "outputs" / date_str / filename).exists():
                return raw_url if raw_url.startswith("/service/") else f"/service{raw_url}"
    if getattr(inst, "instruction_id", None):
        return f"/service/work-instruction/{inst.instruction_id}/view"
    return ""


def _extract_inst_po_pdf_url(inst) -> str:
    if not inst:
        return ""
    meta = _load_env_meta(inst)
    files = meta.get("files") or (meta.get("_draft_payload") or {}).get("files") or {}
    raw_url = files.get("download_po_pdf_url") or ""
    if not raw_url:
        return ""
    parts = raw_url.strip("/").split("/")
    if len(parts) >= 2:
        date_str, filename = parts[-2], parts[-1]
        if not (PROJECT_ROOT / "generated_docs" / "outputs" / date_str / filename).exists():
            return ""
    return raw_url if raw_url.startswith("/service/") else f"/service{raw_url}"


def _is_plan_scheduled_today(plan, today_str: str) -> bool:
    """WORK_PLANS의 계획 시작/종료일(또는 생성일 KST)을 기준으로 오늘까지(이월 포함) 처리 대상 블록인지 판별"""
    s_date = (plan.planned_start_date or "").strip()[:10]
    e_date = (plan.planned_end_date or "").strip()[:10]
    if s_date:
        return s_date <= today_str
    if e_date:
        return True
    if plan.created_at:
        return _fmt_kst(plan.created_at, "%Y-%m-%d") <= today_str
    return False


def _calc_plan_overdue_days(plan, today_str: str) -> int:
    """미완료 블록의 지연 일수 계산 (PENDING은 시작일 기준, IN_PROGRESS는 종료일 기준)"""
    s_date = (plan.planned_start_date or "").strip()[:10]
    e_date = (plan.planned_end_date or "").strip()[:10]
    ref_date = s_date if plan.plan_state == "PENDING" else (e_date or s_date)
    if not ref_date or ref_date >= today_str:
        return 0
    try:
        t_dt = datetime.strptime(today_str, "%Y-%m-%d").date()
        r_dt = datetime.strptime(ref_date, "%Y-%m-%d").date()
        return max(0, (t_dt - r_dt).days)
    except ValueError:
        return 0

def _get_today_work_queue_for_agent(today_kst: str) -> list:
    """대시보드 '오늘 할 작업'과 100% 동일한 진행 중/착수 대기/대기 중 + 지연(D+N) 큐 반환"""
    all_active_plans = (
        WorkPlan.query
        .filter(WorkPlan.plan_state.in_(["IN_PROGRESS", "READY", "PENDING"]))
        .all()
    )
    today_plans = [p for p in all_active_plans if _is_plan_scheduled_today(p, today_kst)]
    sorted_plans = sorted(
        today_plans,
        key=lambda p: (
            0 if _calc_plan_overdue_days(p, today_kst) > 0 else 1,
            p.priority_rank or 999,
            (p.planned_start_date or today_kst),
        ),
    )

    active_wos = WorkOrder.query.filter(WorkOrder.status_code.in_(["IN_PROGRESS", "READY"])).all()
    wo_by_no = {w.work_no: w for w in active_wos if w.work_no}
    wo_by_blk = {w.block_code: w for w in active_wos if w.block_code}

    queue = []
    for p in sorted_plans[:8]:
        linked_wo = wo_by_no.get(p.assigned_wo_number) or wo_by_blk.get(p.block_code)
        state = (
            linked_wo.status_code
            if (linked_wo and linked_wo.status_code in ("IN_PROGRESS", "READY"))
            else "PENDING"
        )
        overdue_days = _calc_plan_overdue_days(p, today_kst)
        queue.append({
            "priority_rank": p.priority_rank,
            "block_code": p.block_code,
            "block_name": p.block_name,
            "branch_code": p.branch_code,
            "process_code": p.process_code,
            "material_grade": p.material_grade,
            "thickness_mm": float(p.thickness_mm) if p.thickness_mm is not None else 0.0,
            "state": state,  # IN_PROGRESS / READY / PENDING
            "is_overdue": overdue_days > 0,
            "overdue_days": overdue_days,
            "planned_start_date": p.planned_start_date or today_kst,
            "planned_end_date": p.planned_end_date or today_kst,
            "wo_no": p.assigned_wo_number or (linked_wo.work_no if linked_wo else ""),
        })
    return queue

def run_due_mrp_check_for_today(
    branch_code: str,
    today_kst: str,
    lead_time_days: int = 1,
    safety_buffer_kg: float = 50.0,
    requested_by: str = "system_mrp",
) -> list:
    """오늘 또는 리드타임 이내 착수 예정인 PENDING 계획의 자재 부족을 점검해 미발주 PO 초안만 생성"""
    if not branch_code:
        return []
    try:
        from modules.agent.tools.cad_tools import _create_proactive_po_draft
        from modules.agent.tools.erp_tools import erp_engine
        from modules.agent.tools.vision_tools import user_engine
    except Exception:
        return []

    if user_engine is None or erp_engine is None:
        return []

    cutoff_dt = (datetime.strptime(today_kst, "%Y-%m-%d") + timedelta(days=lead_time_days)).strftime("%Y-%m-%d")
    demand_by_wire: dict[str, float] = {}
    blocks_by_wire: dict[str, list[str]] = {}
    drawing_by_wire: dict[str, str] = {}

    due_plans = [
        p for p in _safe_query_work_plans(branch_code=branch_code, states=["PENDING"], today_only=False)
        if (p.planned_start_date or "")[:10] <= cutoff_dt
    ]
    for p in due_plans:
        w_code = (p.wire_mat_code or "").strip()
        if not w_code:
            continue
        kg = float(p.est_wire_kg or 0.0)
        demand_by_wire[w_code] = demand_by_wire.get(w_code, 0.0) + kg
        blocks_by_wire.setdefault(w_code, []).append(p.block_code)
        drawing_by_wire.setdefault(w_code, p.drawing_id or "DUE-MRP")

    created_drafts: list[dict] = []
    if not demand_by_wire:
        return created_drafts

    with erp_engine.connect() as erp_conn, user_engine.connect() as u_conn:
        for w_code, req_kg in demand_by_wire.items():
            existing_po = u_conn.execute(
                text("""
                    SELECT COUNT(*) FROM WORK_ORDERS
                    WHERE WORK_REGION = :b_code
                      AND MATERIAL_GRADE = :mat_code
                      AND WORK_NO LIKE 'PO-%'
                      AND STATUS_CODE IN ('READY', 'IN_PROGRESS')
                """),
                {"b_code": branch_code, "mat_code": w_code},
            ).scalar() or 0
            if existing_po > 0:
                continue

            inv_row = erp_conn.execute(
                text("""
                    SELECT (TOTAL_QTY - RESERVED_QTY) AS AVAILABLE_QTY
                    FROM ERP_BOM_INVENTORY
                    WHERE BRANCH_CODE = :b_code AND ITEM_CODE = :i_code
                """),
                {"b_code": branch_code, "i_code": w_code},
            ).mappings().first()

            avail_qty = float(inv_row["available_qty"]) if inv_row else 0.0
            target_need = round(req_kg + safety_buffer_kg, 2)
            if avail_qty < target_need:
                shortage_kg = round(max(target_need - avail_qty, req_kg), 1)
                draft = _create_proactive_po_draft(
                    user_engine=user_engine,
                    branch_code=branch_code,
                    drawing_id=drawing_by_wire[w_code],
                    wire_mat_code=w_code,
                    shortage_kg=shortage_kg,
                    current_avail_kg=avail_qty,
                    requested_by=requested_by,
                    source_blocks=blocks_by_wire.get(w_code),
                )
                created_drafts.append(draft)

    return created_drafts

def _safe_query_work_plans(branch_code: str | None = None, states: list[str] | None = None, today_only: bool = False):
    """CAD_DRAWINGS / WORK_PLANS DDL 미적용 DB에서도 안전하게 빈 목록 반환"""
    try:
        with db.session.begin_nested():
            q = WorkPlan.query
            if states:
                q = q.filter(WorkPlan.plan_state.in_(states))
            else:
                q = q.filter(WorkPlan.plan_state.in_(["PENDING", "IN_PROGRESS"]))
            if branch_code:
                q = q.filter(WorkPlan.branch_code == branch_code)
            rows = q.order_by(WorkPlan.priority_rank.asc(), WorkPlan.created_at.asc()).all()
            if today_only:
                today_str = _today_kst_str()
                rows = [p for p in rows if _is_plan_scheduled_today(p, today_str)]
            return rows
    except Exception:
        return []


def _safe_query_cad_drawings(limit: int = 10):
    try:
        with db.session.begin_nested():
            return CadDrawing.query.order_by(CadDrawing.created_at.desc()).limit(limit).all()
    except Exception:
        return []


def _safe_get_wo_progress_map(work_ids: list[int]) -> dict[int, dict]:
    """WORK_ORDERS.PROGRESS_PCT / PLAN_ID 존재 시 읽고, 미적용 DB면 안전 fallback"""
    if not work_ids:
        return {}
    try:
        with db.session.begin_nested():
            placeholders = ", ".join(f":id_{i}" for i in range(len(work_ids)))
            params = {f"id_{i}": int(wid) for i, wid in enumerate(work_ids)}
            rows = db.session.execute(
                text(f"SELECT WORK_ID, PLAN_ID, PROGRESS_PCT FROM WORK_ORDERS WHERE WORK_ID IN ({placeholders})"),
                params,
            ).fetchall()
            return {
                int(r[0]): {"plan_id": r[1], "progress_pct": int(r[2]) if r[2] is not None else None}
                for r in rows
            }
    except Exception:
        return {}


def _safe_update_wo_progress(work_id: int, progress_pct: int) -> bool:
    try:
        with db.session.begin_nested():
            db.session.execute(
                text("UPDATE WORK_ORDERS SET PROGRESS_PCT = :pct WHERE WORK_ID = :wid"),
                {"pct": int(progress_pct), "wid": int(work_id)},
            )
        return True
    except Exception:
        return False


def _resolve_progress_pct(wo, latest_inst, prog_map: dict) -> tuple[int, list[dict]]:
    """DB 컬럼(PROGRESS_PCT) 및 지침서 메타(_progress_meta)를 통합해 정확한 진척률·이력 반환"""
    meta = _load_env_meta(latest_inst)
    pmeta = meta.get("_progress_meta") if isinstance(meta.get("_progress_meta"), dict) else {}
    timeline = pmeta.get("timeline") if isinstance(pmeta.get("timeline"), list) else []

    db_pct = prog_map.get(wo.work_id, {}).get("progress_pct")
    if db_pct is not None:
        return int(db_pct), timeline
    if "progress_pct" in pmeta and pmeta["progress_pct"] is not None:
        return int(pmeta["progress_pct"]), timeline
    if wo.status_code == "COMPLETED":
        return 100, timeline
    if wo.status_code == "IN_PROGRESS":
        return 40, timeline
    return 0, timeline


# =====================================================================
# 3. [W-01a ~ W-01e] 통합 업무 (동적 단일 페이지 AI + ERP 허브)
# =====================================================================
@service_bp.route("/work-instruction/<int:instruction_id>/view", methods=["GET"])
@login_required
def view_work_instruction_doc(instruction_id: int):
    """물리 PDF 파일이 없거나 다른 PC에서 생성된 경우에도 DB 원장으로 공식 작업지시서를 즉시 열람"""
    inst = WorkInstruction.query.get_or_404(instruction_id)
    wo = WorkOrder.query.get_or_404(inst.work_id)
    branch = ErpBranch.query.filter_by(branch_code=wo.work_region).first()
    dispatch_info = MesWorkOrderDispatch.query.filter_by(wo_number=wo.work_no).first()
    welding_params = {}
    if inst.welding_params_json:
        try:
            parsed = json.loads(_read_clob(inst.welding_params_json))
            if isinstance(parsed, dict):
                welding_params = parsed
        except Exception:
            welding_params = {}
    return render_template(
        "service/work_instruction_view.html",
        wo=wo,
        inst=inst,
        branch_name=branch.branch_name if branch else wo.work_region,
        dispatch_info=dispatch_info,
        welding_params=welding_params,
        instruction_text=_read_clob(inst.instruction_text),
        issued_at_kst=_fmt_kst(wo.requested_at),
    )


@service_bp.route("/agent/plan-by-work/<int:work_id>", methods=["GET"])
@login_required
def agent_plan_by_work(work_id: int):
    """승인 대기 작업지시서(DRAFT)를 세션 최신 응답이 아닌 해당 work_id DB 원장 기준으로 직접 검토/승인 화면에 연결"""
    user = User.query.get_or_404(session["user_id"])
    wo = WorkOrder.query.get_or_404(work_id)
    inst = (
        WorkInstruction.query
        .filter_by(work_id=wo.work_id)
        .order_by(WorkInstruction.instruction_id.desc())
        .first()
    )
    meta = _load_env_meta(inst)
    src_sid = meta.get("_source_session_id") or f"work_{wo.work_id}"

    saved_doc = meta.get("_draft_payload") if isinstance(meta.get("_draft_payload"), dict) else {}
    saved_doc = dict(saved_doc)
    saved_doc["work_id"] = wo.work_id
    saved_doc["instruction_id"] = inst.instruction_id if inst else None
    saved_doc["work_order_number"] = wo.work_no
    saved_doc["title"] = wo.work_title
    saved_doc["approval_status"] = inst.approval_status if inst else "DRAFT"
    params = dict(saved_doc.get("parameters") or {})
    params.setdefault("block_id", wo.block_code)
    params.setdefault("ship_code", wo.ship_code)
    params.setdefault("material", wo.material_grade)
    params.setdefault("thickness", f"{wo.thickness_mm}mm")
    params.setdefault("process", wo.process_code)
    params.setdefault("branch_code", wo.work_region)
    params.setdefault("work_zone", wo.work_zone)
    saved_doc["parameters"] = params

    saved_doc["files"] = _normalize_file_urls(saved_doc.get("files"))
    pdf_url = _extract_inst_pdf_url(inst)
    if pdf_url:
        saved_doc.setdefault("files", {})["download_pdf_url"] = pdf_url

    answer = _read_clob(inst.instruction_text) if inst else (wo.work_description or "작업지시서 초안 내용")
    quick_workers = ErpWorkerCert.query.filter_by(status="VALID").order_by(ErpWorkerCert.worker_name.asc()).limit(8).all()
    quick_blocks = ErpBlockMaster.query.order_by(ErpBlockMaster.block_id.asc()).limit(8).all()

    return render_template(
        "service/agent_plan.html",
        me=user,
        session_id=src_sid,
        answer=answer,
        doc=saved_doc,
        ui_blocks={},
        sources=[],
        quick_workers=quick_workers,
        quick_blocks=quick_blocks,
        cancel_url=url_for("service.workspace_page"),
        can_approve=(user.role in ("ADMIN", "MANAGER")),
    )


@service_bp.route("/workspace", methods=["GET"])
@login_required
def workspace_page():
    user = User.query.get_or_404(session["user_id"])
    branches = ErpBranch.query.filter_by(status_code="ACTIVE").order_by(ErpBranch.branch_code.asc()).all()
    first_block = ErpBlockMaster.query.order_by(ErpBlockMaster.block_id.asc()).first()
    first_branch = branches[0] if branches else None
    sample_placeholder = (
        f"업무 요청 입력 (Enter 전송 · Shift+Enter 줄바꿈) — 예: {first_branch.branch_name} {first_block.block_id} 자재와 용접 기준 확인해줘"
        if (first_branch and first_block)
        else "업무 요청 입력 (Enter 전송 · Shift+Enter 줄바꿈) — 선박·블록·자재·규격·작업지시를 자유롭게 입력하세요"
    )
    initial_prompt = (request.args.get("prompt") or "").strip()

    return render_template(
        "service/workspace.html",
        me=user,
        branches=branches,
        can_erp=(user.can_access_erp == "Y" or user.role in ("ADMIN", "MANAGER")),
        can_internal_rag=(user.can_access_internal_rag == "Y" or user.role in ("ADMIN", "MANAGER")),
        can_issue_wo=(user.role in ("ADMIN", "MANAGER")),
        sample_placeholder=sample_placeholder,
        initial_prompt=initial_prompt,
    )


@service_bp.route("/api/workspace/summary", methods=["GET"])
@login_required
def api_workspace_summary():
    """W-01a 종합 현황: 한국시간(KST) 기준 오늘 작업 예정 블록 · 승인 대기 직결 · 야드별 카드 · 부족 자원"""
    db.session.expire_all()
    user = User.query.get_or_404(session["user_id"])
    can_erp = (user.can_access_erp == "Y" or user.role in ("ADMIN", "MANAGER"))
    today_kst = _today_kst_str()

    branches_raw = ErpBranch.query.filter_by(status_code="ACTIVE").order_by(ErpBranch.branch_code.asc()).all()
    branch_map = {b.branch_code: b.branch_name for b in branches_raw}
    all_orders = WorkOrder.query.order_by(WorkOrder.work_id.desc()).all()
    prog_map = _safe_get_wo_progress_map([o.work_id for o in all_orders])

    # 1) WORK_PLANS 조회 & ERP_BLOCK_MASTER 자동 동기화 + 오늘(KST) 예정 블록 엄격 분리
    all_active_plans = _safe_query_work_plans(states=["PENDING", "IN_PROGRESS"], today_only=False)
    for p in all_active_plans:
        _sync_work_plan_to_erp_block_master(p)

    today_plans = [p for p in all_active_plans if _is_plan_scheduled_today(p, today_kst)]
    other_date_plans_cnt = max(0, len(all_active_plans) - len(today_plans))

    if can_erp and today_plans:
        try:
            due_branches = {p.branch_code for p in today_plans if p.branch_code}
            new_due_pos = 0
            for b_cd in due_branches:
                drafts = run_due_mrp_check_for_today(
                    branch_code=b_cd,
                    today_kst=today_kst,
                    requested_by=user.username,
                )
                new_due_pos += sum(1 for d in drafts if d.get("db_saved"))
            if new_due_pos > 0:
                db.session.expire_all()
        except Exception as due_mrp_err:
            print(f"⚠️ [일정 도래 자동 MRP 점검 경고]: {due_mrp_err}")

    wo_by_no = {o.work_no: o for o in all_orders}
    wo_by_blk = {}
    for o in all_orders:
        if o.block_code not in wo_by_blk and o.status_code in ("READY", "IN_PROGRESS"):
            wo_by_blk[o.block_code] = o

    active_queue = []
    if all_active_plans:
        # 오늘까지(지연 이월 포함) 처리할 블록을 지연 건 우선 → 우선순위 순으로 정렬
        sorted_plans = sorted(
            today_plans,
            key=lambda p: (
                0 if _calc_plan_overdue_days(p, today_kst) > 0 else 1,
                p.priority_rank or 999,
                (p.planned_start_date or today_kst),
            ),
        )
        for p in sorted_plans[:8]:
            linked_wo = wo_by_no.get(p.assigned_wo_number) or wo_by_blk.get(p.block_code)
            overdue_days = _calc_plan_overdue_days(p, today_kst)
            active_queue.append({
                "plan_id": p.plan_id,
                "priority_rank": p.priority_rank,
                "block_code": p.block_code,
                "block_name": p.block_name,
                "branch_code": p.branch_code,
                "branch_name": branch_map.get(p.branch_code, p.branch_code),
                "material_grade": p.material_grade,
                "thickness_mm": float(p.thickness_mm) if p.thickness_mm is not None else 0.0,
                "process_code": p.process_code,
                "state": (
                    linked_wo.status_code
                    if (linked_wo and linked_wo.status_code in ("IN_PROGRESS", "READY"))
                    else "PENDING"
                ),
                "planned_start_date": p.planned_start_date or today_kst,
                "planned_end_date": p.planned_end_date or today_kst,
                "is_overdue": overdue_days > 0,
                "overdue_days": overdue_days,
                "wo_no": p.assigned_wo_number or (linked_wo.work_no if linked_wo else ""),
                "work_id": linked_wo.work_id if linked_wo else None,
            })
    else:
        # WORK_PLANS 자체가 비어 있으면 오늘(KST) 생성된 활성 작업지시서만 표시
        today_orders = [
            o for o in all_orders
            if o.status_code in ("READY", "IN_PROGRESS")
            and _fmt_kst(o.requested_at, "%Y-%m-%d") == today_kst
        ]
        other_date_plans_cnt = sum(
            1 for o in all_orders
            if o.status_code in ("READY", "IN_PROGRESS")
            and _fmt_kst(o.requested_at, "%Y-%m-%d") != today_kst
        )
        for idx, wo in enumerate(today_orders[:8], 1):
            active_queue.append({
                "plan_id": prog_map.get(wo.work_id, {}).get("plan_id") or "",
                "priority_rank": idx,
                "block_code": wo.block_code,
                "block_name": wo.work_title,
                "ship_code": wo.ship_code,
                "branch_code": wo.work_region,
                "branch_name": branch_map.get(wo.work_region, wo.work_region),
                "material_grade": wo.material_grade,
                "thickness_mm": float(wo.thickness_mm) if wo.thickness_mm is not None else 0.0,
                "process_code": wo.process_code,
                "state": wo.status_code,
                "planned_start_date": _fmt_kst(wo.requested_at, "%Y-%m-%d"),
                "planned_end_date": _fmt_kst(wo.requested_at, "%Y-%m-%d"),
                "wo_no": wo.work_no,
                "work_id": wo.work_id,
            })

    all_blocks = ErpBlockMaster.query.order_by(ErpBlockMaster.branch_code.asc(), ErpBlockMaster.block_id.asc()).all()

    # 2) 야드별 주의 자원 (권한자)
    low_materials, expiring_workers = [], []
    all_mats, all_equips = [], []
    comp_map = {c.company_code: c.company_name for c in ErpCompany.query.all()}
    if can_erp:
        all_mats = ErpBomInventory.query.all()
        all_equips = ErpVehiclesEquipment.query.all()
        for m in all_mats:
            avail = float(m.total_qty or 0) - float(m.reserved_qty or 0)
            if _is_low_stock(m, avail):
                low_materials.append({
                    "item_code": m.item_code,
                    "item_name": m.item_name,
                    "supplier_name": comp_map.get(m.supplier_code, m.supplier_code),
                    "branch_code": m.branch_code,
                    "branch_name": branch_map.get(m.branch_code, m.branch_code),
                    "available_qty": avail,
                    "unit": m.unit,
                })
        for w in ErpWorkerCert.query.order_by(ErpWorkerCert.cert_expiry_date.asc()).all():
            days = _calc_cert_days_left(w.cert_expiry_date)
            label, level = _format_cert_dday(days)
            if level in ("EXPIRED", "EXPIRING"):
                expiring_workers.append({
                    "worker_id": w.worker_id,
                    "worker_name": w.worker_name,
                    "cert_code": w.cert_code,
                    "weld_process": w.weld_process,
                    "cert_expiry_date": w.cert_expiry_date,
                    "days_left": days,
                    "dday_label": label,
                    "level": level,
                    "branch_code": w.branch_code,
                    "branch_name": branch_map.get(w.branch_code, w.branch_code),
                })

    # 3) 야드별 운영 요약 카드 (DB ERP_BRANCHES 기반 동적 생성)
    yard_cards = []
    for b in branches_raw:
        b_blocks = [x for x in all_blocks if x.branch_code == b.branch_code]
        b_orders = [o for o in all_orders if o.work_region == b.branch_code and o.status_code in ("READY", "IN_PROGRESS")]
        b_low = [m for m in low_materials if m["branch_code"] == b.branch_code]
        b_eq = [e for e in all_equips if e.branch_code == b.branch_code]
        yard_cards.append({
            "branch_code": b.branch_code,
            "branch_name": b.branch_name,
            "region_name": b.region_name,
            "camera_code": b.camera_code or "-",
            "block_count": len(b_blocks),
            "active_order_count": len(b_orders),
            "low_mat_count": len(b_low),
            "equip_count": len(b_eq),
            "primary_block": b_blocks[0].block_id if b_blocks else "-",
            "primary_ship": b_blocks[0].ship_code if b_blocks else "-",
        })

    # 4) 결재 대기(DRAFT) 목록 직결 및 최신 문서 현황
    draft_insts = (
        WorkInstruction.query
        .filter_by(approval_status="DRAFT")
        .order_by(WorkInstruction.instruction_id.desc())
        .all()
    )
    pending_docs = []
    for inst in draft_insts:
        wo = WorkOrder.query.get(inst.work_id)
        if not wo:
            continue
        review_url = f"/service/agent/plan-by-work/{wo.work_id}"
        pending_docs.append({
            "work_id": wo.work_id,
            "instruction_id": inst.instruction_id,
            "work_no": wo.work_no,
            "work_title": wo.work_title,
            "is_po": str(wo.work_no or "").upper().startswith("PO-") or wo.block_code == "DIRECT-PO",
            "ship_code": wo.ship_code,
            "block_code": wo.block_code,
            "branch_name": branch_map.get(wo.work_region, wo.work_region),
            "revision_no": inst.revision_no,
            "created_at_kst": _fmt_kst(inst.created_at),
            "review_url": review_url,
            "pdf_url": _extract_inst_pdf_url(inst),
        })

    recent_docs = []
    for wo in all_orders[:5]:
        inst = WorkInstruction.query.filter_by(work_id=wo.work_id).order_by(WorkInstruction.instruction_id.desc()).first()
        is_draft = (inst is not None and inst.approval_status == "DRAFT")
        recent_docs.append({
            "work_id": wo.work_id,
            "work_no": wo.work_no,
            "ship_code": wo.ship_code,
            "block_code": wo.block_code,
            "branch_name": branch_map.get(wo.work_region, wo.work_region),
            "status_code": wo.status_code,
            "revision_no": inst.revision_no if inst else "Rev.1",
            "approval_status": inst.approval_status if inst else "DRAFT",
            "requested_at_kst": _fmt_kst(wo.requested_at),
            "pdf_url": _extract_inst_pdf_url(inst),
            "review_url": f"/service/agent/plan-by-work/{wo.work_id}" if is_draft else f"/service/work-status?work_id={wo.work_id}",
        })

    # 5) DB 기반 동적 빠른 질문 (슬림 퀵바 옆 한 줄 배치용 간결 라벨)
    quick_prompts = []
    if all_blocks:
        fb = all_blocks[0]
        quick_prompts.append({
            "label": f"{fb.steel_type} 기준",
            "prompt": f"{fb.steel_type} {fb.thickness_mm} {fb.process} 용접 예열 및 시공 기준 알려줘",
        })
        quick_prompts.append({
            "label": f"{fb.block_id} 자원",
            "prompt": f"{fb.block_id} 블록 자재 재고와 작업자 확인해줘",
        })
    if expiring_workers and can_erp:
        quick_prompts.append({
            "label": "자격 안내",
            "prompt": "용접 자격 만료 및 임박 작업자 갱신 안내 메일 써줘",
        })
    if low_materials and can_erp:
        quick_prompts.append({
            "label": "부족 발주",
            "prompt": "부족한 자재 발주 메일 써줘",
        })

    robots_cnt = RobotExecution.query.count()

    return jsonify({
        "status": "SUCCESS",
        "can_erp": can_erp,
        "today_kst": today_kst,
        "other_date_plans_cnt": other_date_plans_cnt,
        "kpi": {
            "active_orders": sum(1 for o in all_orders if o.status_code == "IN_PROGRESS"),
            "completed_orders": sum(1 for o in all_orders if o.status_code == "COMPLETED"),
            "active_queue_cnt": len(active_queue),
            "low_materials_cnt": len(low_materials),
            "expiring_workers_cnt": len(expiring_workers),
            "pending_approvals": len(pending_docs),
            "robots_cnt": robots_cnt,
            "yards_cnt": len(branches_raw),
        },
        "yard_cards": yard_cards,
        "active_queue": active_queue,
        "low_materials": low_materials[:6],
        "expiring_workers": expiring_workers[:6],
        "pending_approvals": len(pending_docs),
        "pending_docs": pending_docs,
        "recent_docs": recent_docs,
        "quick_prompts": quick_prompts[:4],
    })


@service_bp.route("/api/workspace/qa-context", methods=["GET"])
@login_required
def api_workspace_qa_context():
    """W-01b: 권한별 열람 가능한 공통 기술문서 / 사내 규정 / 선박 도면(PDF만) 분리 반환"""
    user = User.query.get_or_404(session["user_id"])
    is_admin = user.role in ("ADMIN", "MANAGER")
    can_internal = (user.can_access_internal_rag == "Y") or is_admin

    pub_rows = (
        DocumentMetadata.query
        .filter(DocumentMetadata.is_active == "Y", DocumentMetadata.collection_type == "PUBLIC")
        .order_by(DocumentMetadata.document_id.desc())
        .limit(8)
        .all()
    )
    int_rows = []
    cad_pdf_rows = []
    if can_internal:
        int_rows = (
            DocumentMetadata.query
            .filter(
                DocumentMetadata.is_active == "Y",
                DocumentMetadata.collection_type == "INTERNAL",
                DocumentMetadata.category_code != "CAD_DRAWING",
            )
            .order_by(DocumentMetadata.document_id.desc())
            .limit(8)
            .all()
        )
        cad_all = (
            DocumentMetadata.query
            .filter(
                DocumentMetadata.is_active == "Y",
                DocumentMetadata.category_code == "CAD_DRAWING",
            )
            .order_by(DocumentMetadata.document_id.desc())
            .all()
        )
        for c in cad_all:
            if (c.original_file_name or "").lower().endswith(".pdf") and not _is_non_hull_cad_file(c.original_file_name, c.storage_uri):
                cad_pdf_rows.append(c)
                if len(cad_pdf_rows) >= 6:
                    break

    def _ser(d):
        return {
            "document_id": d.document_id,
            "document_code": d.document_code,
            "document_title": _clean_doc_title(d.document_title, d.original_file_name),
            "original_file_name": _clean_doc_filename(d.original_file_name, d.document_title),
            "collection_type": d.collection_type,
            "category_code": d.category_code,
        }

    return jsonify({
        "status": "SUCCESS",
        "can_internal": can_internal,
        "public_docs": [_ser(d) for d in pub_rows],
        "internal_docs": [_ser(d) for d in int_rows],
        "cad_pdf_docs": [_ser(d) for d in cad_pdf_rows],
    })


@service_bp.route("/api/workspace/route-command", methods=["POST"])
@login_required
def api_workspace_route_command():
    """
    통합 업무 자연어 명령 스마트 라우터:
    - 특정 야드 ERP 요청 -> 해당 야드 ERP 화면으로 즉시 전환
    - 메일 작성 / 발주 메일 요청 -> DB 조회 기반 수정 가능한 메일 미리보기 + 발송 버튼만 즉시 표시
    - 오늘 업무 조회 요청 -> 오늘 활성 작업 목록 표시 (없으면 생성 버튼 안내)
    - 그 외(용접 규격 질의, 작업지시서 생성 등) -> 기존 LangGraph Agent(ship_agent_app)로 전달
    """
    user = User.query.get_or_404(session["user_id"])
    can_erp = (user.can_access_erp == "Y" or user.role in ("ADMIN", "MANAGER"))
    data = request.get_json(silent=True) or {}
    q = (data.get("question") or "").strip()
    if not q:
        return jsonify({"action": "ERROR", "message": "요청 내용을 입력해 주세요."}), 400

    ql = q.lower()
    branches = ErpBranch.query.filter_by(status_code="ACTIVE").order_by(ErpBranch.branch_code.asc()).all()
    branch_map = {b.branch_code: b.branch_name for b in branches}

    matched_branch = None
    for b in branches:
        bname = (b.branch_name or "").lower()
        reg = (b.region_name or "").lower()
        bcode = (b.branch_code or "").lower()
        if bcode in ql or (reg and reg in ql) or any(tok and tok in ql for tok in bname.split() if len(tok) >= 2):
            matched_branch = b
            break

    # [Agentic 직행 우선 규칙] 중량물/작업지시/A2A 협의/CAD 공정계획/자동 편성/수량 지정 발주는 LangGraph 에이전트로 바로 전달
    agent_priority_keywords = (
        "작업지시", "중량물", "인양", "양중", "취급 계획", "운반 계획",
        "협의", "a2a", "도면", "공정 계획", "공정계획", "우선순위", "브리핑",
        "자동 편성", "알아서", "예열", "규격", "기준", "자격 검증", "투입 가능",
    )
    if any(k in ql for k in agent_priority_keywords) or _re.search(r"\d+\s*(kg|톤|ton|대|명)", ql):
        return jsonify({"action": "USE_AGENT"})

    # 0) 특정 야드 CCTV / 카메라 / 현장 영상 보기 요청 감지
    is_cam_req = any(k in ql for k in ("cctv", "카메라", "현장 영상", "현장 보", "현장보", "로봇캠", "robotcam"))
    if is_cam_req and not any(k in q for k in ("작업지시서", "작업 지시서")):
        target_br = matched_branch or (branches[0] if branches else None)
        br_blocks = [b for b in ErpBlockMaster.query.all() if target_br and b.branch_code == target_br.branch_code]
        return jsonify({
            "action": "SHOW_VISION",
            "branch_code": target_br.branch_code if target_br else "",
            "branch_name": target_br.branch_name if target_br else "",
            "block_code": br_blocks[0].block_id if br_blocks else "",
        })

    # 1) 메일 / 발주 요청 감지 ("발주" 단독 입력도 즉시 발주 메일 미리보기로 연결)
    is_mail_req = any(k in q for k in ("메일", "이메일", "발주", "안내 보내", "갱신 안내"))
    if is_mail_req and not any(k in q for k in ("작업지시서", "작업 지시서", "용접 기준", "예열")):
        if not can_erp:
            return jsonify({"action": "FORBIDDEN", "message": "메일 및 발주 요청은 담당자 권한이 필요합니다."}), 403

        is_po = any(k in q for k in ("발주", "자재", "와이어", "강판", "가스"))
        if is_po:
            mats = ErpBomInventory.query.all()
            if matched_branch:
                mats = [m for m in mats if m.branch_code == matched_branch.branch_code] or mats
            low_mats = [m for m in mats if (float(m.total_qty or 0) - float(m.reserved_qty or 0)) <= 50.0]
            target_mats = low_mats or mats[:1]
            comp_map = {c.company_code: c.company_name for c in ErpCompany.query.all()}
            if target_mats:
                m0 = target_mats[0]
                sup_name = comp_map.get(m0.supplier_code, m0.supplier_code)
                b_name = branch_map.get(m0.branch_code, m0.branch_code)
                lines = "\n".join(
                    f"- {m.item_name} ({m.item_code}) | 현재 가용: {float(m.total_qty or 0) - float(m.reserved_qty or 0)}{m.unit} | 야드: {branch_map.get(m.branch_code, m.branch_code)}"
                    for m in target_mats[:5]
                )
                return jsonify({
                    "action": "SHOW_DRAFT",
                    "draft": {
                        "type": "PO",
                        "recipient": f"{sup_name} 영업담당자",
                        "subject": f"[긴급 발주 요청] {m0.item_name} 외 {len(target_mats)-1}건" if len(target_mats) > 1 else f"[긴급 발주 요청] {m0.item_name} ({m0.item_code})",
                        "body": f"안녕하세요, {sup_name} 담당자님.\n{b_name} 현장 공정용 자재 재고가 부족하여 아래와 같이 긴급 발주를 요청드립니다.\n\n{lines}\n\n가능한 납품 일정을 회신해 주시기 바랍니다.",
                    },
                })

        workers = ErpWorkerCert.query.order_by(ErpWorkerCert.cert_expiry_date.asc()).all()
        named_worker = next((w for w in workers if w.worker_name and w.worker_name in q), None)
        if named_worker:
            return jsonify({
                "action": "SHOW_DRAFT",
                "draft": {
                    "type": "EMAIL",
                    "recipient": f"{named_worker.worker_name} ({named_worker.worker_id})",
                    "subject": f"[업무 안내] {named_worker.worker_name}님 확인 요청",
                    "body": f"안녕하세요, {named_worker.worker_name}님.\n보유 자격({named_worker.cert_code} / 만료일 {named_worker.cert_expiry_date}) 및 현장 투입 일정 관련하여 안내드립니다.\n\n확인 후 회신 부탁드립니다.",
                },
            })

        alert_workers = []
        for w in workers:
            days = _calc_cert_days_left(w.cert_expiry_date)
            dday_label, level = _format_cert_dday(days)
            if level in ("EXPIRED", "EXPIRING"):
                alert_workers.append((w, dday_label))
        if alert_workers:
            recips = ", ".join(f"{w.worker_name}({w.worker_id})" for w, _ in alert_workers)
            lines = "\n".join(
                f"- {w.worker_name} ({w.cert_code} / {w.weld_process}, 만료일 {w.cert_expiry_date}, {lbl})"
                for w, lbl in alert_workers
            )
            return jsonify({
                "action": "SHOW_DRAFT",
                "draft": {
                    "type": "EMAIL",
                    "recipient": recips,
                    "subject": f"[일괄 안내] 용접 자격 만료 및 갱신 요청 ({len(alert_workers)}명)",
                    "body": f"안녕하세요. 운영지원팀입니다.\n아래 작업자분들의 용접 자격 만료일이 도래하거나 경과하여 갱신 안내를 드립니다.\n\n{lines}\n\n갱신 완료 후 자격증 사본을 담당 팀장에게 제출해 주시기 바랍니다.",
                },
            })
        return jsonify({
            "action": "SHOW_DRAFT",
            "draft": {
                "type": "EMAIL",
                "recipient": "",
                "subject": "[업무 안내]",
                "body": f"요청 내용: {q}\n\n내용을 수정하신 뒤 아래 [승인 후 발송] 버튼을 눌러 주세요.",
            },
        })

    # 2) 특정 야드 ERP / 자재 / 인력 / 장비 조회 요청 감지
    is_erp_req = any(k in ql for k in ("erp", "재고", "자재", "인력", "작업자", "장비", "로봇 현황"))
    if is_erp_req and not any(k in q for k in ("작업지시", "발행", "생성", "예열", "규격", "기준")):
        if not can_erp:
            return jsonify({"action": "FORBIDDEN", "message": "야드 자재·인력 조회 권한이 없는 계정입니다."}), 403
        subtab = "materials"
        if any(k in q for k in ("인력", "작업자", "자격", "면허")):
            subtab = "workers"
        elif any(k in q for k in ("장비", "차량", "로봇", "크레인")):
            subtab = "equipment"
        elif any(k in q for k in ("협력사", "외주", "b2b")):
            subtab = "b2b"
        return jsonify({
            "action": "SHOW_ERP",
            "branch_code": matched_branch.branch_code if matched_branch else "ALL",
            "subtab": subtab,
        })

    # 3) 오늘 업무 / 할 일 조회 요청 감지
    if any(k in q for k in ("오늘 업무", "오늘 할일", "오늘 할 일", "오늘 작업", "당일 업무", "진행 중인 작업")):
        orders_q = WorkOrder.query.filter(WorkOrder.status_code.in_(["READY", "IN_PROGRESS"]))
        if matched_branch:
            orders_q = orders_q.filter(WorkOrder.work_region == matched_branch.branch_code)
        orders = orders_q.order_by(WorkOrder.work_id.desc()).all()
        items = [
            {
                "work_id": o.work_id,
                "work_no": o.work_no,
                "work_title": o.work_title,
                "ship_code": o.ship_code,
                "block_code": o.block_code,
                "branch_code": o.work_region,
                "branch_name": branch_map.get(o.work_region, o.work_region),
                "process_code": o.process_code,
                "material_grade": o.material_grade,
                "thickness_mm": float(o.thickness_mm) if o.thickness_mm is not None else 0.0,
                "status_code": o.status_code,
            }
            for o in orders
        ]
        return jsonify({
            "action": "SHOW_TODAY_WORK",
            "branch_name": matched_branch.branch_name if matched_branch else "전체 야드",
            "branch_code": matched_branch.branch_code if matched_branch else "",
            "orders": items,
        })

    return jsonify({"action": "USE_AGENT"})


@service_bp.route("/api/workspace/erp-yard", methods=["GET"])
@login_required
def api_workspace_erp_yard():
    """W-01c: 전사/야드별 전문 ERP 조회 (자재 BOM · 작업자 자격 · 장비/로봇 · 협력사 B2B)"""
    db.session.expire_all()
    user = User.query.get_or_404(session["user_id"])
    if not (user.can_access_erp == "Y" or user.role in ("ADMIN", "MANAGER")):
        return jsonify({"status": "FORBIDDEN", "message": "자원(ERP) 조회 권한이 없는 계정입니다."}), 403

    branch_code = (request.args.get("branch_code") or "ALL").strip()
    branches = ErpBranch.query.filter_by(status_code="ACTIVE").order_by(ErpBranch.branch_code.asc()).all()
    branch_map = {b.branch_code: b.branch_name for b in branches}
    comp_map = {c.company_code: c.company_name for c in ErpCompany.query.all()}

    mat_q = ErpBomInventory.query
    wrk_q = ErpWorkerCert.query
    eq_q = ErpVehiclesEquipment.query
    if branch_code and branch_code != "ALL":
        mat_q = mat_q.filter_by(branch_code=branch_code)
        wrk_q = wrk_q.filter_by(branch_code=branch_code)
        eq_q = eq_q.filter_by(branch_code=branch_code)

    mats_raw = mat_q.order_by(ErpBomInventory.branch_code.asc(), ErpBomInventory.item_code.asc()).all()
    workers_raw = wrk_q.order_by(ErpWorkerCert.cert_expiry_date.asc()).all()
    equips_raw = eq_q.order_by(ErpVehiclesEquipment.branch_code.asc(), ErpVehiclesEquipment.asset_code.asc()).all()
    worker_name_map = {w.worker_id: w.worker_name for w in ErpWorkerCert.query.all()}

    open_po_codes = set()
    open_po_eta_map = {}
    branch_obj_map = {b.branch_code: b for b in branches}
    partner_loc_map = {}
    lead_hours_map = {}
    b2b_materials, b2b_workers, b2b_equipment = [], [], []
    try:
        for loc in B2BCompanyLocation.query.all():
            partner_loc_map[loc.partner_id] = loc
        for dm in B2BDaehanMaterial.query.all():
            lead_hours_map[dm.hq_item_code] = float(dm.lead_time_hours or 1.0)
        now_kst = _now_kst()
        auto_delivered = False
        open_pos = (
            B2BSalesOrder.query
            .filter(B2BSalesOrder.order_status.in_(["PENDING", "CONFIRMED", "SHIPPED"]))
            .order_by(B2BSalesOrder.created_at.desc())
            .all()
        )
        for po in open_pos:
            ploc = partner_loc_map.get(po.partner_id)
            wo_match = WorkOrder.query.filter_by(work_no=po.hq_wo_number).first()
            # 이미 완료/중단된 작업지시서에 묶인 B2B 주문은 '발주중'에서 제외하고 완료 동기화
            if wo_match and wo_match.status_code in ("COMPLETED", "SUSPENDED"):
                po.order_status = "DELIVERED" if wo_match.status_code == "COMPLETED" else "CANCELLED"
                auto_delivered = True
                continue
            dest_br = branch_obj_map.get(wo_match.work_region) if wo_match else (branches[0] if branches else None)
            nav = _calc_nav_eta(
                ploc.latitude if ploc else None,
                ploc.longitude if ploc else None,
                dest_br.latitude if dest_br else None,
                dest_br.longitude if dest_br else None,
                base_dt=po.created_at,
                prep_hours=lead_hours_map.get(po.ordered_ref_code, 1.0),
            )

            # 도착 예정 시각이 현재 시각을 지났으면 자동 입고 완료 처리 + 대상 야드 창고 반영(없으면 신규 생성)
            if nav["eta_kst"] <= now_kst:
                po.order_status = "DELIVERED"
                _receive_po_into_yard_inventory(po, dest_br.branch_code if dest_br else "")
                po_wo = (
                    WorkOrder.query.filter_by(work_no=po.b2b_order_no).first()
                    or WorkOrder.query.filter_by(work_no=po.hq_wo_number).first()
                )
                if po_wo and (str(po_wo.work_no or "").upper().startswith("PO-") or po_wo.block_code == "DIRECT-PO"):
                    po_wo.status_code = "COMPLETED"
                    po_wo.updated_at = datetime.utcnow()
                auto_delivered = True
                continue

            # 아직 도착 전인 건만 '발주중' 배지 및 ETA 표시 (야드 + 품번 기준 분리)
            dest_bcode = dest_br.branch_code if dest_br else ""
            po_key = (dest_bcode, po.ordered_ref_code)
            open_po_codes.add(po_key)
            if po_key not in open_po_eta_map:
                open_po_eta_map[po_key] = {
                    "eta_str": nav["eta_str"],
                    "road_km": nav["road_km"],
                    "drive_label": nav["drive_label"],
                    "partner_name": comp_map.get(po.partner_id, po.partner_id),
                    "order_qty": float(po.order_qty or 0),
                    "lot_no": po.allocated_lot_or_id or "-",
                }

        if auto_delivered:
            db.session.commit()
            mats_raw = mat_q.order_by(ErpBomInventory.branch_code.asc(), ErpBomInventory.item_code.asc()).all()
        for m in B2BDaehanMaterial.query.all():
            b2b_materials.append({
                "partner_name": comp_map.get(m.partner_id, m.partner_id),
                "hq_item_code": m.hq_item_code,
                "item_name": m.item_name,
                "available_qty": float(m.available_qty or 0),
                "unit": m.unit,
                "unit_price_krw": int(m.unit_price_krw or 0),
                "lead_time_hours": m.lead_time_hours,
            })
        for w in B2BDonghaeWorker.query.all():
            b2b_workers.append({
                "partner_name": comp_map.get(w.partner_id, w.partner_id),
                "worker_name": w.worker_name,
                "specialty_role": w.specialty_role,
                "cert_code": w.cert_code,
                "weld_process": w.weld_process,
                "current_region": w.current_region,
                "daily_rate_krw": int(w.daily_rate_krw or 0),
            })
        for e in B2BHankookEquipment.query.all():
            b2b_equipment.append({
                "partner_name": comp_map.get(e.partner_id, e.partner_id),
                "asset_name": e.asset_name,
                "asset_category": e.asset_category,
                "current_region": e.current_region,
                "max_load_ton": float(e.max_load_ton or 0),
                "hourly_rental_krw": int(e.hourly_rental_krw or 0),
            })
    except Exception:
        pass

    materials = []
    for m in mats_raw:
        total_q = round(float(m.total_qty or 0), 2)
        reserved_q = round(float(m.reserved_qty or 0), 2)
        avail = round(total_q - reserved_q, 2)
        materials.append({
            "item_code": m.item_code,
            "item_name": m.item_name,
            "material_category": m.material_category,
            "lot_no": m.lot_no,
            "supplier_name": comp_map.get(m.supplier_code, m.supplier_code),
            "branch_code": m.branch_code,
            "branch_name": branch_map.get(m.branch_code, m.branch_code),
            "total_qty": total_q,
            "reserved_qty": reserved_q,
            "available_qty": avail,
            "unit": m.unit,
            "is_low": _is_low_stock(m, avail),
            "has_open_po": (m.branch_code, m.item_code) in open_po_codes,
            "open_po_eta": open_po_eta_map.get((m.branch_code, m.item_code)),
        })

    # 해당 야드 창고에 아직 행이 없는 신규 발주중(PO) 자재도 보유량 0 · 발주중으로 함께 표시
    existing_mat_keys = {(x["branch_code"], x["item_code"]) for x in materials}
    b2b_mat_lookup = {m["hq_item_code"]: m for m in b2b_materials if m.get("hq_item_code")}
    other_inv_lookup = {m.item_code: m for m in ErpBomInventory.query.all()}

    for (po_bcode, po_icode), po_eta in open_po_eta_map.items():
        if not po_bcode or not po_icode:
            continue
        if branch_code and branch_code != "ALL" and po_bcode != branch_code:
            continue
        if (po_bcode, po_icode) in existing_mat_keys:
            continue

        # 인력 파견(EXT-...)·장비 배차 건은 제외하고 자재 품목만 추가
        ic_up = str(po_icode).upper()
        b2b_ref = b2b_mat_lookup.get(po_icode)
        inv_ref = other_inv_lookup.get(po_icode)
        if not b2b_ref and not inv_ref and not ic_up.startswith(("WIRE-", "MAT-", "GAS-")):
            continue

        item_name = (
            (inv_ref.item_name if inv_ref else None)
            or (b2b_ref.get("item_name") if b2b_ref else None)
            or po_icode
        )
        mat_cat = (
            (inv_ref.material_category if inv_ref else None)
            or ("STEEL_PLATE" if ic_up.startswith("MAT-") else ("SHIELDING_GAS" if ic_up.startswith("GAS-") else "FILLER_WIRE"))
        )
        unit_val = (
            (b2b_ref.get("unit") if b2b_ref else None)
            or (inv_ref.unit if inv_ref else None)
            or ("SHEET" if mat_cat == "STEEL_PLATE" else ("EA" if mat_cat == "SHIELDING_GAS" else "KG"))
        )

        materials.append({
            "item_code": po_icode,
            "item_name": item_name,
            "material_category": mat_cat,
            "lot_no": po_eta.get("lot_no") or "입고예정",
            "supplier_name": po_eta.get("partner_name") or "-",
            "branch_code": po_bcode,
            "branch_name": branch_map.get(po_bcode, po_bcode),
            "total_qty": 0.0,
            "reserved_qty": 0.0,
            "available_qty": 0.0,
            "unit": unit_val,
            "is_low": True,
            "has_open_po": True,
            "open_po_eta": po_eta,
        })

    materials.sort(key=lambda x: (x["branch_code"], x["item_code"]))

    # 현재 투입 중인 작업(MES_WORK_ORDER_DISPATCH) 및 운행 중 장비 매핑
    active_task_by_id = {}
    active_task_by_name = {}
    try:
        committed_dps = (
            MesWorkOrderDispatch.query
            .filter(func.upper(MesWorkOrderDispatch.status) == "COMMITTED")
            .all()
        )
        dp_wo_nos = [d.wo_number for d in committed_dps if d.wo_number]
        wo_id_map = (
            {
                wo.work_no: wo.work_id
                for wo in WorkOrder.query.filter(WorkOrder.work_no.in_(dp_wo_nos)).all()
            }
            if dp_wo_nos else {}
        )
        for dp in committed_dps:
            t_info = {
                "type": "WORK",
                "label": dp.block_id or dp.wo_number,
                "wo_number": dp.wo_number,
                "work_id": wo_id_map.get(dp.wo_number),
            }
            if dp.worker_id and str(dp.execution_type or "").upper() == "IN_HOUSE":
                active_task_by_id[str(dp.worker_id).strip()] = t_info
            if dp.worker_name:
                active_task_by_name[str(dp.worker_name).strip()] = t_info

    except Exception:
        pass

    # 최근 자격 갱신 안내 메일 발송 이력 매핑
    notified_date_by_wid = {}
    try:
        sent_logs = (
            AgentExecution.query
            .filter_by(intent_type="HITL_DRAFT_SEND")
            .order_by(AgentExecution.execution_id.desc())
            .limit(50)
            .all()
        )
        for slog in sent_logs:
            if not slog.selected_tools_json:
                continue
            try:
                smeta = json.loads(_read_clob(slog.selected_tools_json))
            except Exception:
                continue
            if str(smeta.get("draft_type") or "").upper() != "EMAIL":
                continue
            recip_str = str(smeta.get("recipient") or "")
            sent_md = _fmt_kst(slog.created_at, "%m-%d")
            for w_chk in workers_raw:
                wid_s = str(w_chk.worker_id or "").strip()
                if wid_s and wid_s in recip_str and wid_s not in notified_date_by_wid:
                    notified_date_by_wid[wid_s] = sent_md
    except Exception:
        pass

    workers = []
    for w in workers_raw:
        days = _calc_cert_days_left(w.cert_expiry_date)
        dday_label, level = _format_cert_dday(days)
        wid_s = str(w.worker_id or "").strip()
        wnm_s = str(w.worker_name or "").strip()
        current_task = active_task_by_id.get(wid_s) or active_task_by_name.get(wnm_s)
        workers.append({
            "worker_id": w.worker_id,
            "worker_name": w.worker_name,
            "employment_type": w.employment_type,
            "company_name": comp_map.get(w.company_code, w.company_code),
            "branch_code": w.branch_code,
            "branch_name": branch_map.get(w.branch_code, w.branch_code),
            "department_name": w.department_name or "-",
            "role": w.role,
            "phone": w.phone or "-",
            "cert_code": w.cert_code,
            "weld_process": w.weld_process,
            "cert_expiry_date": w.cert_expiry_date,
            "days_left": days,
            "dday_label": dday_label,
            "level": level,
            "status": w.status,
            "current_task": current_task,
            "notified_at": notified_date_by_wid.get(wid_s) or "",
        })

    equipment = []
    for eq in equips_raw:
        equipment.append({
            "asset_code": eq.asset_code,
            "asset_name": eq.asset_name,
            "asset_category": eq.asset_category,
            "company_name": comp_map.get(eq.company_code, eq.company_code),
            "branch_code": eq.branch_code,
            "branch_name": branch_map.get(eq.branch_code, eq.branch_code),
            "current_zone": eq.current_zone or "-",
            "max_load_ton": float(eq.max_load_ton or 0),
            "driver_name": worker_name_map.get(eq.driver_worker_id, eq.driver_worker_id or "-"),
            "operation_status": eq.operation_status,
        })

    return jsonify({
        "status": "SUCCESS",
        "branch_code": branch_code,
        "branch_name": "전체 야드" if branch_code == "ALL" else branch_map.get(branch_code, branch_code),
        "kpi": {
            "material_count": len(materials),
            "low_material_count": sum(1 for m in materials if m["is_low"]),
            "worker_count": len(workers),
            "alert_worker_count": sum(1 for w in workers if w["level"] in ("EXPIRED", "EXPIRING")),
            "equipment_count": len(equipment),
            "standby_equipment_count": sum(1 for e in equipment if e["operation_status"] == "STANDBY"),
            "b2b_count": len(b2b_materials) + len(b2b_workers) + len(b2b_equipment),
        },
        "materials": materials,
        "workers": workers,
        "equipment": equipment,
        "b2b": {
            "materials": b2b_materials,
            "workers": b2b_workers,
            "equipment": b2b_equipment,
        },
    })


@service_bp.route("/api/workspace/draft-center", methods=["GET"])
@login_required
def api_workspace_draft_center():
    """W-01d: 메일 / 발주계획서 / 승인 대기 초안 전용 센터 (야드 ERP 조회와 완전 분리)"""
    db.session.expire_all()
    user = User.query.get_or_404(session["user_id"])
    if not (user.can_access_erp == "Y" or user.role in ("ADMIN", "MANAGER")):
        return jsonify({"status": "FORBIDDEN", "message": "메일/문서 초안 권한이 없는 계정입니다."}), 403

    branch_map = {b.branch_code: b.branch_name for b in ErpBranch.query.all()}
    comp_map = {c.company_code: c.company_name for c in ErpCompany.query.all()}

    # 1) 만료·임박 자격 작업자 목록 (개별/일괄 메일 발송 대상)
    alert_workers = []
    for w in ErpWorkerCert.query.order_by(ErpWorkerCert.cert_expiry_date.asc()).all():
        days = _calc_cert_days_left(w.cert_expiry_date)
        dday_label, level = _format_cert_dday(days)
        if level in ("EXPIRED", "EXPIRING"):
            alert_workers.append({
                "worker_id": w.worker_id,
                "worker_name": w.worker_name,
                "company_name": comp_map.get(w.company_code, w.company_code),
                "branch_name": branch_map.get(w.branch_code, w.branch_code),
                "cert_code": w.cert_code,
                "weld_process": w.weld_process,
                "cert_expiry_date": w.cert_expiry_date,
                "dday_label": dday_label,
                "level": level,
            })

    # 2) 부족 자재 목록 (발주 초안 대상)
    open_po_codes = set()
    try:
        open_po_codes = {
            po.ordered_ref_code
            for po in B2BSalesOrder.query.filter(B2BSalesOrder.order_status.in_(["PENDING", "CONFIRMED"])).all()
        }
    except Exception:
        pass

    low_materials = []
    for m in ErpBomInventory.query.all():
        avail = float(m.total_qty or 0) - float(m.reserved_qty or 0)
        if _is_low_stock(m, avail):
            low_materials.append({
                "item_code": m.item_code,
                "item_name": m.item_name,
                "branch_name": branch_map.get(m.branch_code, m.branch_code),
                "supplier_name": comp_map.get(m.supplier_code, m.supplier_code),
                "available_qty": avail,
                "unit": m.unit,
                "has_open_po": m.item_code in open_po_codes,
            })

    # 3) 승인 대기 작업지시서 초안(DRAFT)
    draft_insts = (
        WorkInstruction.query
        .filter_by(approval_status="DRAFT")
        .order_by(WorkInstruction.instruction_id.desc())
        .limit(10)
        .all()
    )
    pending_docs = []
    for inst in draft_insts:
        wo = WorkOrder.query.get(inst.work_id)
        if not wo:
            continue
        meta = _load_env_meta(inst)
        pending_docs.append({
            "work_id": wo.work_id,
            "instruction_id": inst.instruction_id,
            "work_no": wo.work_no,
            "work_title": wo.work_title,
            "ship_code": wo.ship_code,
            "block_code": wo.block_code,
            "branch_name": branch_map.get(wo.work_region, wo.work_region),
            "revision_no": inst.revision_no,
            "pdf_url": _extract_inst_pdf_url(inst),
            "session_id": meta.get("_source_session_id") or "",
        })

    # 4) 최근 발송/처리 이력
    sent_rows = (
        AgentExecution.query
        .filter_by(intent_type="HITL_DRAFT_SEND")
        .order_by(AgentExecution.execution_id.desc())
        .limit(8)
        .all()
    )
    sent_history = []
    for r in sent_rows:
        info = {}
        if r.selected_tools_json:
            try:
                info = json.loads(_read_clob(r.selected_tools_json))
            except Exception:
                info = {}
        sent_history.append({
            "execution_id": r.execution_id,
            "draft_type": info.get("draft_type") or "EMAIL",
            "recipient": info.get("recipient") or "-",
            "subject": info.get("subject") or "-",
            "created_at": r.created_at.strftime("%Y-%m-%d %H:%M") if r.created_at else "-",
        })

    return jsonify({
        "status": "SUCCESS",
        "alert_workers": alert_workers,
        "low_materials": low_materials,
        "pending_docs": pending_docs,
        "sent_history": sent_history,
    })


@service_bp.route("/api/workspace/send-draft", methods=["POST"])
@login_required
def api_workspace_send_draft():
    """W-01d HITL: 사용자 검토·수정 완료된 메일/발주계획서 초안 승인 발송"""
    user = User.query.get_or_404(session["user_id"])
    if not (user.can_access_erp == "Y" or user.role in ("ADMIN", "MANAGER")):
        return jsonify({"status": "FORBIDDEN", "message": "발송 권한이 없습니다."}), 403

    data = request.get_json(silent=True) or {}
    draft_type = (data.get("draft_type") or "EMAIL").upper()
    recipient = (data.get("recipient") or "").strip()
    subject = (data.get("subject") or "").strip()
    body = (data.get("body") or "").strip()
    if not recipient or not subject or not body:
        return jsonify({"status": "ERROR", "message": "수신자, 제목, 본문을 모두 입력해 주세요."}), 400

    gmail_status = "LOGGED_ONLY"
    try:
        import os as _os
        from modules.agent.tools.gmail_mcp_client import _call_gmail_mcp_send_email, _run_async
        to_email = recipient if "@" in recipient else (
            _os.getenv("PARTNER_NOTIFY_EMAIL") or _os.getenv("ADMIN_NOTIFY_EMAIL") or ""
        ).strip()
        if to_email:
            g_res = _run_async(_call_gmail_mcp_send_email(to_list=[to_email], subject=subject, body=body))
            gmail_status = (g_res or {}).get("status", "SKIPPED")
    except Exception as mail_err:
        print(f"⚠️ [단독 메일 발송 참고(비차단)]: {mail_err}")

    exec_log = AgentExecution(
        session_id=f"hitl_draft_{uuid.uuid4().hex[:8]}",
        user_id=user.user_id,
        intent_type="HITL_DRAFT_SEND",
        current_state=f"SENT_{draft_type}_{gmail_status}",
        selected_tools_json=json.dumps(
            {"draft_type": draft_type, "recipient": recipient, "subject": subject, "gmail_status": gmail_status, "body_preview": body[:200]},
            ensure_ascii=False,
        ),
        status_code="SUCCESS",
    )
    db.session.add(exec_log)
    db.session.commit()
    suffix = " (Gmail 실발송 완료)" if gmail_status == "SUCCESS" else ""
    return jsonify({"status": "SUCCESS", "message": f"[{subject}] 발송이 정상 처리되었습니다.{suffix}"})

@service_bp.route("/api/workspace/renew-worker-cert", methods=["POST"])
@login_required
def api_workspace_renew_worker_cert():
    """관리자 확인 후 작업자 용접 자격 만료일 갱신 및 VALID 복귀 반영"""
    user = User.query.get_or_404(session["user_id"])
    if user.role not in ("ADMIN", "MANAGER"):
        return jsonify({"status": "FORBIDDEN", "message": "자격 갱신 등록은 관리자/담당자만 가능합니다."}), 403

    data = request.get_json(silent=True) or {}
    worker_id = (data.get("worker_id") or "").strip()
    new_expiry = (data.get("new_expiry_date") or "").strip()[:10]
    if not worker_id or not new_expiry:
        return jsonify({"status": "ERROR", "message": "작업자 사번과 새 만료일을 입력해 주세요."}), 400

    try:
        exp_dt = datetime.strptime(new_expiry, "%Y-%m-%d").date()
        if exp_dt <= _now_kst().date():
            return jsonify({"status": "ERROR", "message": "새 만료일은 오늘 이후 날짜로 입력해 주세요."}), 400
    except ValueError:
        return jsonify({"status": "ERROR", "message": "날짜 형식이 올바르지 않습니다 (YYYY-MM-DD)."}), 400

    worker = ErpWorkerCert.query.filter_by(worker_id=worker_id).first()
    if not worker:
        return jsonify({"status": "ERROR", "message": f"작업자({worker_id})를 찾을 수 없습니다."}), 404

    worker.cert_expiry_date = new_expiry
    worker.status = "VALID"
    db.session.commit()
    return jsonify({
        "status": "SUCCESS",
        "message": f"{worker.worker_name}({worker.worker_id}) 자격 만료일이 {new_expiry}로 갱신되었습니다.",
    })

@service_bp.route("/api/workspace/check-duplicate", methods=["POST"])
@login_required
def api_workspace_check_duplicate():
    """W-01e: DB 작업 계획(WORK_PLANS) 기반 대상 블록만 조회 + ERP_BLOCK_MASTER 자동 동기화 + 당일(KST) 중복 검증"""
    db.session.expire_all()
    data = request.get_json(silent=True) or {}
    branch_code = (data.get("branch_code") or "").strip()
    block_code = (data.get("block_code") or "").strip()
    today_kst = _today_kst_str()

    # 1) 진행 중(IN_PROGRESS) 작업지시서 및 DB 작업 계획(WORK_PLANS) 조회
    in_prog_wos = (
        WorkOrder.query
        .filter(WorkOrder.status_code == "IN_PROGRESS")
        .order_by(WorkOrder.work_id.desc())
        .all()
    )
    in_prog_wo_nos = {w.work_no for w in in_prog_wos if w.work_no}
    in_prog_wo_blks = {w.block_code for w in in_prog_wos if w.block_code}

    all_plans = _safe_query_work_plans(states=["PENDING", "IN_PROGRESS"], today_only=False)
    for p in all_plans:
        _sync_work_plan_to_erp_block_master(p)

    in_prog_plans = [
        p for p in all_plans
        if p.plan_state == "IN_PROGRESS"
        or (p.assigned_wo_number and p.assigned_wo_number in in_prog_wo_nos)
        or (p.block_code in in_prog_wo_blks)
    ]
    target_plans = sorted(
        in_prog_plans,
        key=lambda p: (
            0 if _calc_plan_overdue_days(p, today_kst) > 0 else 1,
            p.priority_rank or 999,
            (p.planned_start_date or today_kst),
        ),
    )

    erp_block_map = {b.block_id: b for b in ErpBlockMaster.query.all()}
    branch_name_map = {br.branch_code: br.branch_name for br in ErpBranch.query.all()}
    dwg_map = {}
    try:
        dwg_map = {d.drawing_id: d for d in CadDrawing.query.all()}
    except Exception:
        dwg_map = {}

    block_options = []
    block_dict_map = {}

    if target_plans:
        for p in target_plans:
            if p.block_code in block_dict_map:
                continue
            eb = erp_block_map.get(p.block_code)
            dwg = dwg_map.get(p.drawing_id)
            ship_cd = (eb.ship_code if eb else None) or (dwg.ship_code if dwg else f"HN-{p.drawing_id[:8]}")
            thick_val = float(p.thickness_mm) if p.thickness_mm is not None else 20.0
            thick_str = eb.thickness_mm if eb else (f"{int(thick_val)}T" if thick_val.is_integer() else f"{thick_val}T")
            item = {
                "block_id": p.block_code,
                "ship_code": ship_cd,
                "branch_code": p.branch_code,
                "branch_name": branch_name_map.get(p.branch_code, p.branch_code),
                "block_name": p.block_name or p.block_code,
                "steel_type": p.material_grade,
                "thickness_mm": thick_str,
                "process": p.process_code,
                "joint_type": p.joint_type,
                "weight_ton": float(p.est_weight_ton or 0.0),
                "planned_date": p.planned_start_date or today_kst,
                "is_today": _is_plan_scheduled_today(p, today_kst),
            }
            block_options.append(item)
            block_dict_map[p.block_code] = item
    else:
        # 진행 중 WORK_PLANS가 없는 경우: 진행 중(IN_PROGRESS) 작업지시서 블록 우선
        active_wos = in_prog_wos
        if active_wos:
            for wo in active_wos:
                if wo.block_code in block_dict_map:
                    continue
                eb = erp_block_map.get(wo.block_code)
                item = {
                    "block_id": wo.block_code,
                    "ship_code": wo.ship_code,
                    "branch_code": wo.work_region,
                    "branch_name": branch_name_map.get(wo.work_region, wo.work_region),
                    "block_name": eb.block_name if eb else wo.work_title,
                    "steel_type": wo.material_grade,
                    "thickness_mm": f"{wo.thickness_mm}mm",
                    "process": wo.process_code,
                    "joint_type": eb.joint_type if eb else "BUTT",
                    "weight_ton": float(eb.weight_ton or 0.0) if eb else 0.0,
                    "planned_date": _fmt_kst(wo.requested_at, "%Y-%m-%d"),
                    "is_today": _fmt_kst(wo.requested_at, "%Y-%m-%d") == today_kst,
                }
                block_options.append(item)
                block_dict_map[wo.block_code] = item
        else:
            for eb in ErpBlockMaster.query.order_by(ErpBlockMaster.branch_code.asc(), ErpBlockMaster.block_id.asc()).all():
                item = {
                    "block_id": eb.block_id,
                    "ship_code": eb.ship_code,
                    "branch_code": eb.branch_code,
                    "branch_name": branch_name_map.get(eb.branch_code, eb.branch_code),
                    "block_name": eb.block_name,
                    "steel_type": eb.steel_type,
                    "thickness_mm": eb.thickness_mm,
                    "process": eb.process,
                    "joint_type": eb.joint_type,
                    "weight_ton": float(eb.weight_ton or 0.0),
                    "planned_date": today_kst,
                    "is_today": True,
                }
                block_options.append(item)
                block_dict_map[eb.block_id] = item

    block = None
    if block_code and block_code in block_dict_map:
        block = block_dict_map[block_code]
    elif block_code and block_code in erp_block_map:
        eb = erp_block_map[block_code]
        block = {
            "block_id": eb.block_id,
            "ship_code": eb.ship_code,
            "branch_code": eb.branch_code,
            "branch_name": branch_name_map.get(eb.branch_code, eb.branch_code),
            "block_name": eb.block_name,
            "steel_type": eb.steel_type,
            "thickness_mm": eb.thickness_mm,
            "process": eb.process,
            "joint_type": eb.joint_type,
            "weight_ton": float(eb.weight_ton or 0.0),
            "planned_date": today_kst,
            "is_today": True,
        }
    if not block and branch_code:
        block = next((b for b in block_options if b["branch_code"] == branch_code), None)
    if not block and block_options:
        block = block_options[0]

    if not block:
        return jsonify({
            "status": "SUCCESS",
            "today_kst": today_kst,
            "exists": False,
            "block": None,
            "block_options": [],
            "existing_wo": None,
            "ship_plan_exists": False,
            "vision": None,
        })

    target_branch = branch_code or block["branch_code"]
    branch = ErpBranch.query.filter_by(branch_code=target_branch).first()

    existing_wo = (
        WorkOrder.query
        .filter(
            WorkOrder.block_code == block["block_id"],
            WorkOrder.status_code.in_(["READY", "IN_PROGRESS"]),
        )
        .order_by(WorkOrder.work_id.desc())
        .first()
    )
    existing_wo_info = None
    if existing_wo:
        latest_inst = (
            WorkInstruction.query
            .filter_by(work_id=existing_wo.work_id)
            .order_by(WorkInstruction.instruction_id.desc())
            .first()
        )
        req_date_kst = _fmt_kst(existing_wo.requested_at, "%Y-%m-%d")
        existing_wo_info = {
            "work_id": existing_wo.work_id,
            "work_no": existing_wo.work_no,
            "status_code": existing_wo.status_code,
            "revision_no": latest_inst.revision_no if latest_inst else "Rev.1",
            "requested_at_kst": _fmt_kst(existing_wo.requested_at),
            "is_today_kst": (req_date_kst == today_kst),
            "pdf_url": _extract_inst_pdf_url(latest_inst),
        }

    ship_wo = (
        WorkOrder.query
        .filter(WorkOrder.ship_code == block["ship_code"], WorkOrder.status_code.in_(["READY", "IN_PROGRESS"]))
        .order_by(WorkOrder.work_id.desc())
        .first()
    )

    latest_va = None
    if branch and branch.camera_code:
        latest_va = (
            VisionAnalysis.query
            .filter_by(camera_code=branch.camera_code)
            .order_by(VisionAnalysis.analysis_id.desc())
            .first()
        )

    vision_summary = None
    if latest_va:
        dets = VisionDetection.query.filter_by(analysis_id=latest_va.analysis_id).all()
        ocr_vals = [d.ocr_text for d in dets if d.ocr_text]
        vision_summary = {
            "camera_code": latest_va.camera_code,
            "image_uri": latest_va.visualized_image_uri or latest_va.original_image_uri,
            "ocr_text": ocr_vals[0] if ocr_vals else "",
            "detected_objects": [d.class_name for d in dets],
            "welding_state": latest_va.welding_state,
            "captured_at": _fmt_kst(latest_va.created_at),
        }

    import os as _os
    raw_vid = (branch.default_video or "").lower() if branch else ""
    is_transport_br = ("ocr" in raw_vid or "video2" in raw_vid or "transport" in raw_vid)
    use_serverless_flag = bool((_os.getenv("RUNPOD_ENDPOINT_ID") or "").strip() and (_os.getenv("RUNPOD_API_KEY") or "").strip())

    return jsonify({
        "status": "SUCCESS",
        "today_kst": today_kst,
        "plan_based": bool(target_plans),
        "exists": existing_wo_info is not None,
        "ship_plan_exists": ship_wo is not None,
        "ship_code": block["ship_code"],
        "branch": {
            "branch_code": target_branch,
            "branch_name": branch.branch_name if branch else target_branch,
            "camera_code": (branch.camera_code if (branch and branch.camera_code) else f"CAM-{target_branch}"),
            "work_stage": "TRANSPORT" if is_transport_br else "WORKING",
            "init_stage": "transport" if is_transport_br else "assembly",
            "default_vision_mode": "yard" if is_transport_br else "weld",
        },
        "use_serverless": use_serverless_flag,
        "work_id": existing_wo.work_id if existing_wo else None,
        "block": block,
        "block_options": block_options,
        "existing_wo": existing_wo_info,
        "vision": vision_summary,
    })


# =====================================================================
# 4. [SA-01 / SA-02] 에이전트 분석 & 통합 실행안 (요청 시 자동 진입)
# =====================================================================
@service_bp.route("/agent/analyze", methods=["GET"])
@login_required
def agent_analyze_page():
    user = User.query.get_or_404(session["user_id"])
    resume_session_id = (request.args.get("session_id") or "").strip()
    continue_session_id = (request.args.get("continue_session_id") or "").strip()
    cad_drawing_id = (request.args.get("cad_drawing_id") or "").strip()
    prompt = (request.args.get("prompt") or "").strip()
    mode = (request.args.get("mode") or "NEW").strip().upper()
    branch_code = (request.args.get("branch_code") or "").strip()
    block_code = (request.args.get("block_code") or "").strip()
    work_id = request.args.get("work_id", type=int)
    return_to = (request.args.get("from") or "workspace").strip().lower()
    cancel_url = url_for("vision.index", branch=branch_code) if return_to == "vision" else url_for("service.workspace_page")

    cad_dxf_path, cad_pdf_path = "", ""
    if cad_drawing_id:
        dwg = CadDrawing.query.filter_by(drawing_id=cad_drawing_id).first()
        if dwg:
            abs_dxf = _resolve_doc_abs_path(dwg.dxf_file_path)
            abs_pdf = _resolve_doc_abs_path(dwg.pdf_file_path) if dwg.pdf_file_path else None
            if abs_dxf:
                cad_dxf_path = str(abs_dxf)
            if abs_pdf:
                cad_pdf_path = str(abs_pdf)
            branch_code = branch_code or dwg.branch_code
            if not prompt:
                prompt = f"[CAD_REANALYZE:{dwg.drawing_id}] [{dwg.drawing_title}] 선체 구조 CAD 도면을 재해석해 자율 블록 분할 및 공정 계획을 수립해줘"

    # 다른 화면에서 돌아온 경우 기존 백그라운드 session_id 그대로 복원 (중복 실행 방지)
    if resume_session_id:
        if not _check_session_running(user.user_id, resume_session_id):
            has_ai = (
                AgentChatHistory.query
                .filter_by(user_id=user.user_id, session_id=resume_session_id, role_code="ASSISTANT")
                .first()
            )
            if has_ai:
                return redirect(url_for("service.agent_plan_page", session_id=resume_session_id, **{"from": return_to}))
        last_u = (
            AgentChatHistory.query
            .filter_by(user_id=user.user_id, session_id=resume_session_id, role_code="USER")
            .order_by(AgentChatHistory.message_id.desc())
            .first()
        )
        return render_template(
            "service/agent_analyze.html",
            me=user,
            prompt=_read_clob(last_u.content) if last_u else "",
            mode=mode,
            branch_code=branch_code,
            block_code=block_code,
            work_id=work_id,
            return_to=return_to,
            cancel_url=cancel_url,
            resume_session_id=resume_session_id,
            revise_waiting_input=False,
            existing_wo=None,
            existing_inst=None,
            existing_dispatch=None,
            sample_worker_name="",
        )

    if not prompt and not block_code and not work_id:
        flash("작업 준비 요청을 입력해 주세요.", "info")
        return redirect(cancel_url)

    # 작업 계획(WORK_PLANS) 블록이면 ERP_BLOCK_MASTER에 자동 동기화 후 분석 진행
    if block_code:
        try:
            wp = WorkPlan.query.filter_by(block_code=block_code).first()
            if wp:
                _sync_work_plan_to_erp_block_master(wp)
        except Exception:
            pass

    if return_to == "vision" and prompt:
        work_keywords = ("작업", "용접", "블록", "선박", "지시", "준비", "자재", "인력", "로봇", "크레인", "도면", "예열", "검토", "개정", "발주", "배정", "fcaw", "saw", "gmaw")
        if not any(k in prompt.lower() for k in work_keywords):
            flash("현장 관제에서는 용접·블록·작업지시 등 현장 업무 요청만 입력할 수 있습니다.", "warning")
            return redirect(cancel_url)

    existing_wo = WorkOrder.query.get(work_id) if work_id else None
    if not existing_wo and block_code:
        existing_wo = (
            WorkOrder.query
            .filter(WorkOrder.block_code == block_code, WorkOrder.status_code.in_(["READY", "IN_PROGRESS"]))
            .order_by(WorkOrder.work_id.desc())
            .first()
        )
    existing_inst = (
        WorkInstruction.query.filter_by(work_id=existing_wo.work_id).order_by(WorkInstruction.instruction_id.desc()).first()
        if existing_wo else None
    )
    existing_dispatch = (
        MesWorkOrderDispatch.query.filter_by(wo_number=existing_wo.work_no).first()
        if existing_wo else None
    )

    # REVISE 모드인데 사용자가 변경 조건을 아직 입력하지 않았다면, 자동 실행하지 않고 조건 변경 전용 채팅창을 표시
    revise_waiting_input = (mode == "REVISE" and not prompt)

    if not prompt and not revise_waiting_input:
        if mode == "HLP":
            prompt = f"{branch_code} 야드 {block_code} 블록 반출용 중량물 취급 작업계획서 초안 작성해줘"
        else:
            prompt = f"{branch_code} {block_code} 용접 작업지시서와 취급 계획을 발행하기 위해 규격, 자재, 인력, 로봇, 기상을 통합 분석해줘"
    elif mode == "REVISE" and prompt and existing_wo:
        prompt = (
            f"[기존 작업지시서 조건 변경·개정 요청] 대상: {existing_wo.work_no} "
            f"(선박 {existing_wo.ship_code} / 블록 {existing_wo.block_code} / 현재 버전 {existing_inst.revision_no if existing_inst else 'Rev.1'})\n"
            f"변경 요청 사항: {prompt}\n"
            f"위 변경 조건만 반영하여 개정 작업지시서 초안을 산출해줘."
        )

    return render_template(
        "service/agent_analyze.html",
        me=user,
        prompt=prompt,
        mode=mode,
        branch_code=branch_code or (existing_wo.work_region if existing_wo else ""),
        block_code=block_code or (existing_wo.block_code if existing_wo else ""),
        work_id=work_id or (existing_wo.work_id if existing_wo else None),
        return_to=return_to,
        cancel_url=cancel_url,
        revise_waiting_input=revise_waiting_input,
        existing_wo=existing_wo,
        existing_inst=existing_inst,
        existing_dispatch=existing_dispatch,
        resume_session_id="",
        continue_session_id=continue_session_id,
        cad_dxf_path=cad_dxf_path,
        cad_pdf_path=cad_pdf_path,
        sample_worker_name=(
            (ErpWorkerCert.query.filter_by(status="VALID").order_by(ErpWorkerCert.worker_id.asc()).first().worker_name)
            if ErpWorkerCert.query.filter_by(status="VALID").first() else "담당 작업자"
        ),
    )


@service_bp.route("/agent/plan/<session_id>", methods=["GET"])
@login_required
def agent_plan_page(session_id: str):
    user = User.query.get_or_404(session["user_id"])
    last_ai = (
        AgentChatHistory.query
        .filter_by(user_id=user.user_id, session_id=session_id, role_code="ASSISTANT")
        .order_by(AgentChatHistory.message_id.desc())
        .first()
    )
    if not last_ai:
        flash("분석 결과를 찾을 수 없습니다. 다시 요청해 주세요.", "warning")
        return redirect(url_for("service.workspace_page"))

    answer = _read_clob(last_ai.content)
    saved_doc, ui_blocks, cad_staging, sources = {}, {}, {}, []
    if last_ai.retrieval_chunks_json:
        for item in _parse_json_or_literal(last_ai.retrieval_chunks_json):
            if isinstance(item, dict) and item.get("_type") == "WORK_ORDER_FILES":
                saved_doc = item.get("doc") or {}
                if item.get("files") and not saved_doc.get("files"):
                    saved_doc["files"] = item.get("files")
            elif isinstance(item, dict) and item.get("_type") == "CAD_STAGING_PLAN":
                cad_staging = item.get("staging") or {}
            elif isinstance(item, dict) and item.get("_type") == "UI_RESULT_BLOCKS":
                ui_blocks = item
            else:
                sources.append(item)

    if isinstance(saved_doc.get("files"), dict):
        saved_doc["files"] = _normalize_file_urls(saved_doc["files"])

    quick_workers = []
    quick_blocks = []
    try:
        quick_workers = (
            ErpWorkerCert.query
            .filter_by(status="VALID")
            .order_by(ErpWorkerCert.worker_name.asc())
            .limit(8)
            .all()
        )
        quick_blocks = (
            ErpBlockMaster.query
            .order_by(ErpBlockMaster.block_id.asc())
            .limit(8)
            .all()
        )
    except Exception:
        pass

    return render_template(
        "service/agent_plan.html",
        me=user,
        session_id=session_id,
        answer=answer,
        doc=saved_doc,
        ui_blocks=ui_blocks,
        cad_staging=cad_staging,
        sources=_format_top_sources(sources, limit=3),
        quick_workers=quick_workers,
        quick_blocks=quick_blocks,
        cancel_url=url_for("vision.index") if request.args.get("from") == "vision" else url_for("service.workspace_page"),
        can_approve=(user.role in ("ADMIN", "MANAGER")),
    )

@service_bp.route("/api/cad/confirm", methods=["POST"])
@login_required
def api_confirm_cad_plan():
    """Team 4 CAD 자율 블록 분할 스테이징 결과를 WORK_PLANS/CAD_DRAWINGS에 확정 + 단기 MRP 선제 PO 생성"""
    user = User.query.get_or_404(session["user_id"])
    if user.role not in ("ADMIN", "MANAGER"):
        return jsonify({"status": "FORBIDDEN", "message": "공정 계획 확정은 담당자/관리자만 가능합니다."}), 403

    data = request.get_json(silent=True) or {}
    session_id = (
        data.get("session_id")
        or session.get("workflow_thread_id")
        or session.get("last_agent_thread_id")
        or ""
    ).strip()
    confirm_mode = (data.get("confirm_mode") or "ACTIVE").strip().upper()
    drawing_meta = data.get("drawing_meta") or {}
    edited_packages = data.get("work_packages") or []

    # 프론트에서 work_packages/drawing_meta가 비어 넘어오면 DB에 저장된 CAD_STAGING_PLAN에서 자동 복원
    if (not edited_packages or not drawing_meta) and session_id:
        last_ai = (
            AgentChatHistory.query
            .filter_by(user_id=user.user_id, session_id=session_id, role_code="ASSISTANT")
            .order_by(AgentChatHistory.message_id.desc())
            .first()
        )
        if last_ai and last_ai.retrieval_chunks_json:
            for c in _parse_json_or_literal(last_ai.retrieval_chunks_json):
                if isinstance(c, dict) and c.get("_type") == "CAD_STAGING_PLAN":
                    st = c.get("staging") or {}
                    if not drawing_meta:
                        drawing_meta = st.get("drawing_meta") or {}
                    if not edited_packages:
                        edited_packages = st.get("work_packages") or []
                    break

    if not edited_packages:
        return jsonify({"status": "ERROR", "message": "확정할 분할 블록 목록이 비어 있습니다."}), 400

    try:
        from modules.agent.tools.cad_tools import confirm_cad_work_plan
        from modules.agent.tools.erp_tools import erp_engine
        from modules.agent.tools.vision_tools import user_engine

        res = confirm_cad_work_plan(
            drawing_meta=drawing_meta,
            edited_packages=edited_packages,
            confirm_mode=confirm_mode,
            uploaded_by=user.username,
            user_engine=user_engine,
            erp_engine=erp_engine,
        )

        for po in res.get("proactive_po_drafts") or []:
            if isinstance(po.get("files"), dict):
                po["files"] = _normalize_file_urls(po["files"])
                po["download_pdf_url"] = po["files"].get("download_pdf_url") or po.get("download_pdf_url")

        if session_id:
            last_ai = (
                AgentChatHistory.query
                .filter_by(user_id=user.user_id, session_id=session_id, role_code="ASSISTANT")
                .order_by(AgentChatHistory.message_id.desc())
                .first()
            )
            if last_ai and last_ai.retrieval_chunks_json:
                chunks = _parse_json_or_literal(last_ai.retrieval_chunks_json)
                for c in chunks:
                    if isinstance(c, dict) and c.get("_type") == "CAD_STAGING_PLAN":
                        c.setdefault("staging", {})["confirmed"] = True
                        c["staging"]["confirmed_drawing_id"] = res.get("drawing_id")
                last_ai.retrieval_chunks_json = json.dumps(chunks, ensure_ascii=False, default=str)
                db.session.commit()

        po_drafts = res.get("proactive_po_drafts") or []
        saved_po_cnt = sum(1 for p in po_drafts if p.get("db_saved"))
        failed_pos = [p for p in po_drafts if not p.get("db_saved")]

        msg = f"공정 계획 {len(res.get('created_plans') or [])}개 블록이 확정되었습니다 ({confirm_mode})."
        if saved_po_cnt:
            msg += f" 자재 부족 감지로 선제 발주서 초안 {saved_po_cnt}건이 결재 대기함에 등록되었습니다."
        if failed_pos:
            reasons = ", ".join(
                f"{p.get('item_code')}({p.get('error') or p.get('quote_status') or 'DB 저장 실패'})"
                for p in failed_pos
            )
            msg += f" ⚠️ 선제 PO 미등록 {len(failed_pos)}건: {reasons}"
        return jsonify({"status": "SUCCESS", "message": msg, **res})
    except Exception as e:
        db.session.rollback()
        traceback.print_exc()
        return jsonify({"status": "ERROR", "message": f"공정 계획 확정 중 오류: {str(e)}"}), 500

# =====================================================================
# 5. [SA-03] 작업 현황 (다일 진척률 · 상태 수정 · 확인 기반 완료 · 자동 활성화)
# =====================================================================
@service_bp.route("/b2b-po/<b2b_order_no>/view", methods=["GET"])
@login_required
def b2b_po_view_page(b2b_order_no: str):
    """PostgreSQL b2b_sales_orders 원장 기반 발주 계획서 인라인 뷰어 (PDF 인쇄/저장 지원)"""
    po = B2BSalesOrder.query.filter_by(b2b_order_no=b2b_order_no).first_or_404()
    wo = (
        WorkOrder.query.filter_by(work_no=po.hq_wo_number).first()
        or WorkOrder.query.filter_by(work_no=po.b2b_order_no).first()
    )
    partner = ErpCompany.query.filter_by(company_code=po.partner_id).first()
    partner_loc = B2BCompanyLocation.query.filter_by(partner_id=po.partner_id).first()
    branch = ErpBranch.query.filter_by(branch_code=wo.work_region).first() if wo else None

    ref_up = str(po.ordered_ref_code or "").upper()
    if po.order_type == "WELDING_MATERIAL" or any(k in ref_up for k in ("WIRE", "MAT", "GAS")):
        type_ko = "자재 발주"
    elif po.order_type == "OUTSOURCED_WORKER" or any(k in ref_up for k in ("WELD", "EXT-WELD")):
        type_ko = "인력 파견"
    else:
        type_ko = "장비 배차"

    return render_template(
        "service/b2b_po_view.html",
        po=po,
        wo=wo,
        partner=partner,
        partner_loc=partner_loc,
        branch=branch,
        type_ko=type_ko,
        ordered_at_kst=_fmt_kst(po.created_at),
    )


@service_bp.route("/work-status", methods=["GET"])
@login_required
def work_status_page():
    db.session.expire_all()
    user = User.query.get_or_404(session["user_id"])
    is_manager = user.role in ("ADMIN", "MANAGER")
    status_filter = (request.args.get("status") or "ALL").strip().upper()

    wo_q = WorkOrder.query
    if not is_manager:
        wo_q = wo_q.filter_by(requested_by=user.user_id)
    all_orders_raw = wo_q.order_by(WorkOrder.work_id.desc()).all()

    valid_orders_raw = [o for o in all_orders_raw if o.status_code != "SUSPENDED"]
    kpi = {
        "total": len(valid_orders_raw),
        "in_progress": sum(1 for o in valid_orders_raw if o.status_code == "IN_PROGRESS"),
        "ready": sum(1 for o in valid_orders_raw if o.status_code == "READY"),
        "completed": sum(1 for o in valid_orders_raw if o.status_code == "COMPLETED"),
        "suspended": sum(1 for o in all_orders_raw if o.status_code == "SUSPENDED"),
    }

    if status_filter == "ALL":
        orders_raw = valid_orders_raw
    else:
        orders_raw = [o for o in all_orders_raw if o.status_code == status_filter]

    prog_map = _safe_get_wo_progress_map([wo.work_id for wo in orders_raw])
    branches_all = ErpBranch.query.all()
    branch_map = {b.branch_code: b.branch_name for b in branches_all}
    branch_obj_map = {b.branch_code: b for b in branches_all}
    comp_map = {c.company_code: c.company_name for c in ErpCompany.query.all()}
    selected_id = request.args.get("work_id", type=int) or (orders_raw[0].work_id if orders_raw else None)

    all_plans_by_block = {}
    for p in _safe_query_work_plans(states=["PENDING", "IN_PROGRESS", "COMPLETED"], today_only=False):
        all_plans_by_block[p.block_code] = p

    po_work_nos = [
        o.work_no for o in orders_raw
        if str(o.work_no or "").upper().startswith("PO-") or o.block_code == "DIRECT-PO"
    ]
    b2b_created_map = {}
    if po_work_nos:
        try:
            for bpo in B2BSalesOrder.query.filter(
                or_(
                    B2BSalesOrder.b2b_order_no.in_(po_work_nos),
                    B2BSalesOrder.hq_wo_number.in_(po_work_nos),
                )
            ).all():
                if bpo.created_at:
                    if bpo.b2b_order_no:
                        b2b_created_map[bpo.b2b_order_no] = bpo.created_at
                    if bpo.hq_wo_number:
                        b2b_created_map[bpo.hq_wo_number] = bpo.created_at
        except Exception:
            pass

    orders_data, selected_detail = [], None
    for wo in orders_raw:
        insts = (
            WorkInstruction.query
            .filter_by(work_id=wo.work_id)
            .order_by(WorkInstruction.instruction_id.desc())
            .all()
        )
        latest_inst = insts[0] if insts else None
        pct, progress_timeline = _resolve_progress_pct(wo, latest_inst, prog_map)

        is_po_item = str(wo.work_no or "").upper().startswith("PO-") or wo.block_code == "DIRECT-PO"

        # 작업 지시 시간(KST) 및 예상 납기 시간 / 완료 시 실제 납기 시간 (PO는 협력사 실제 접수 시각 우선)
        raw_req_dt = b2b_created_map.get(wo.work_no) if is_po_item else None
        issued_kst_dt = _to_kst(raw_req_dt or wo.requested_at) or _now_kst()
        issued_at_kst = issued_kst_dt.strftime("%Y-%m-%d %H:%M")
        linked_plan = all_plans_by_block.get(wo.block_code)
        if wo.status_code == "COMPLETED":
            expected_due_kst = _fmt_kst(wo.updated_at or wo.requested_at)
        elif linked_plan and linked_plan.planned_end_date:
            expected_due_kst = f"{linked_plan.planned_end_date} 18:00 (예상)"
        else:
            est_days = int(linked_plan.est_duration_days or 1) if linked_plan else 1
            expected_due_kst = (issued_kst_dt + timedelta(days=est_days)).strftime("%Y-%m-%d %H:%M") + " (예상)"
        item = {
            "wo": wo,
            "is_po": is_po_item,
            "branch_name": branch_map.get(wo.work_region, wo.work_region),
            "progress_pct": pct,
            "progress_timeline": progress_timeline,
            "plan_id": prog_map.get(wo.work_id, {}).get("plan_id") or "",
            "latest_inst": latest_inst,
            "revisions": insts,
            "pdf_url": _extract_inst_pdf_url(latest_inst),
            "po_pdf_url": _extract_inst_po_pdf_url(latest_inst),
            "issued_at_kst": issued_at_kst,
            "expected_due_kst": expected_due_kst,
        }
        orders_data.append(item)
        if wo.work_id == selected_id:
            selected_detail = item

    if not selected_detail and orders_data:
        selected_detail = orders_data[0]

    selected_branch_code = selected_detail["wo"].work_region if selected_detail else None
    queued_plans = _safe_query_work_plans(
        branch_code=selected_branch_code,
        states=["PENDING"],
        today_only=False,
    )
    queued_plan_groups = []
    _q_group_map = {}
    for qp in queued_plans:
        b_code = qp.branch_code or "UNASSIGNED"
        if b_code not in _q_group_map:
            grp = {
                "branch_code": b_code,
                "branch_name": branch_map.get(b_code, b_code),
                "plans": [],
            }
            _q_group_map[b_code] = grp
            queued_plan_groups.append(grp)
        _q_group_map[b_code]["plans"].append(qp)
    dispatch_info, robot_info = None, None
    cad_doc_info = None
    po_summary = None
    yard_po_docs = []
    partner_tabs = []
    all_timeline_events = []
    partner_nav_cards = []

    if selected_detail:
        wo = selected_detail["wo"]
        is_selected_po = bool(selected_detail.get("is_po"))
        yard_code = wo.work_region
        dest_branch = branch_obj_map.get(yard_code)

        # 작업지시서(WO)일 때만 배정 작업자 · 용접 로봇 · 선박 CAD 도면 조회
        if not is_selected_po:
            dispatch_info = (
                MesWorkOrderDispatch.query.filter_by(wo_number=wo.work_no).first()
                or MesWorkOrderDispatch.query.filter_by(block_id=wo.block_code, status="COMMITTED")
                .order_by(MesWorkOrderDispatch.created_at.desc())
                .first()
            )
            if not dispatch_info and selected_detail.get("latest_inst"):
                env_m = _load_env_meta(selected_detail["latest_inst"])
                dp = env_m.get("_draft_payload") if isinstance(env_m.get("_draft_payload"), dict) else {}
                dp_params = dp.get("parameters") or {}
                dp_commit = dp.get("erp_commit") or {}
                dp_res = dp.get("erp_resource_status") or {}
                w_name = (
                    dp_commit.get("worker_name")
                    or dp_params.get("worker_name")
                    or (dp_res.get("worker_qualification") or {}).get("worker_name")
                )
                lot_val = (
                    dp.get("allocated_lot_no")
                    or dp_commit.get("allocated_lot_no")
                    or dp_res.get("assigned_lot_no")
                )
                if w_name or lot_val:
                    dispatch_info = {
                        "worker_name": w_name or "배정 대기",
                        "allocated_lot_no": lot_val or "-",
                    }
            robot_info = RobotExecution.query.filter_by(work_id=wo.work_id).first()

            # 1) 실제 선박 선체 CAD 도면 선택 (프로펠러 등 비선체 부품 제외 + 호선/야드 매칭 우선)
            if is_manager or user.can_access_internal_rag == "Y":
                cad_rows_raw = (
                    DocumentMetadata.query
                    .filter(DocumentMetadata.category_code == "CAD_DRAWING", DocumentMetadata.is_active == "Y")
                    .order_by(DocumentMetadata.document_id.desc())
                    .all()
                )
                cad_rows = [c for c in cad_rows_raw if not _is_non_hull_cad_file(c.original_file_name, c.storage_uri)]

                chosen_cad = None
                try:
                    dwg = (
                        CadDrawing.query.filter_by(ship_code=wo.ship_code).order_by(CadDrawing.created_at.desc()).first()
                        or CadDrawing.query.filter_by(branch_code=yard_code).order_by(CadDrawing.created_at.desc()).first()
                    )
                    if dwg:
                        for c in cad_rows:
                            if (dwg.file_sha256 and c.file_hash_sha256 == dwg.file_sha256) or (
                                dwg.dxf_file_path and Path(dwg.dxf_file_path).name == c.original_file_name
                            ):
                                chosen_cad = c
                                break
                except Exception:
                    pass

                if not chosen_cad:
                    for c in cad_rows:
                        if Path(c.original_file_name or "").suffix.lower() == ".pdf":
                            chosen_cad = c
                            break
                if not chosen_cad and cad_rows:
                    chosen_cad = cad_rows[0]

                if chosen_cad:
                    abs_c = _resolve_doc_abs_path(chosen_cad.storage_uri, chosen_cad.original_file_name)
                    c_ext = Path(chosen_cad.original_file_name or "").suffix.lower()
                    twin_pdf = bool(abs_c and abs_c.with_suffix(".pdf").is_file() and not _is_non_hull_cad_file(abs_c.with_suffix(".pdf").name))
                    has_viewable_pdf = (c_ext == ".pdf") or twin_pdf
                    cad_doc_info = {
                        "document_id": chosen_cad.document_id,
                        "title": _clean_doc_title(chosen_cad.document_title, chosen_cad.original_file_name),
                        "file_name": chosen_cad.original_file_name,
                        "ext": "PDF" if has_viewable_pdf else (c_ext.lstrip(".").upper() or "CAD"),
                        "has_pdf": has_viewable_pdf,
                        "pdf_url": (f"/api/document/file/{chosen_cad.document_id}" if c_ext == ".pdf" else f"/api/document/file/{chosen_cad.document_id}?preview_pdf=1") if has_viewable_pdf else "",
                        "download_url": f"/api/document/file/{chosen_cad.document_id}?download=1",
                    }

        # 2) 현재 선택 건의 실제 발주 계획서 PDF 수집 (단독 PO는 자신의 발주서 PDF도 포함)
        seen_po_urls = set()
        if wo.status_code != "SUSPENDED":
            for y_inst in selected_detail["revisions"]:
                if y_inst.approval_status == "REJECTED":
                    continue
                purl = _extract_inst_po_pdf_url(y_inst)
                wo_url = _extract_inst_pdf_url(y_inst)
                if purl and (not is_selected_po) and purl != wo_url and purl not in seen_po_urls:
                    seen_po_urls.add(purl)
                    yard_po_docs.append({
                        "title": f"{wo.work_no} 외주 발주 주문서" if is_selected_po else f"{wo.work_no} ({wo.block_code}) 발주 계획서",
                        "pdf_url": purl,
                        "revision_no": y_inst.revision_no,
                        "created_at": _fmt_kst(y_inst.created_at),
                        "is_current": True,
                    })

        # 3) 협력사 발주 납기 및 처리 이력 (hq_wo_number 또는 b2b_order_no 매칭)
        b2b_rows = []
        partner_loc_map = {}
        lead_hours_map = {}
        mat_info_map = {}
        try:
            for loc in B2BCompanyLocation.query.all():
                partner_loc_map[loc.partner_id] = loc
            for m in B2BDaehanMaterial.query.all():
                lead_hours_map[m.hq_item_code] = float(m.lead_time_hours or 1.5)
                mat_info_map[m.hq_item_code] = {"name": m.item_name, "unit": m.unit or "KG"}
            b2b_rows = (
                B2BSalesOrder.query
                .filter(or_(
                    B2BSalesOrder.hq_wo_number == wo.work_no,
                    B2BSalesOrder.b2b_order_no == wo.work_no,
                ))
                .order_by(B2BSalesOrder.created_at.desc())
                .all()
            )
        except Exception:
            b2b_rows = []

        partner_groups: dict[str, dict] = {}
        for po in b2b_rows:
            pid = po.partner_id
            pname = comp_map.get(pid, pid)
            ploc = partner_loc_map.get(pid)
            if pid not in partner_groups:
                partner_groups[pid] = {
                    "partner_id": pid,
                    "partner_name": pname,
                    "order_count": 0,
                    "events": [],
                }
            partner_groups[pid]["order_count"] += 1

            base_kst = _to_kst(po.created_at) or _now_kst()
            dt_str = base_kst.strftime("%Y-%m-%d %H:%M")
            prep_h = lead_hours_map.get(po.ordered_ref_code, 1.0)
            nav = _calc_nav_eta(
                ploc.latitude if ploc else None,
                ploc.longitude if ploc else None,
                dest_branch.latitude if dest_branch else None,
                dest_branch.longitude if dest_branch else None,
                base_dt=po.created_at,
                prep_hours=prep_h,
            )
            ref_up = str(po.ordered_ref_code or "").upper()
            if po.order_type == "WELDING_MATERIAL" or "WIRE" in ref_up or "MAT" in ref_up or "GAS" in ref_up:
                type_ko = "자재 발주"
            elif po.order_type == "OUTSOURCED_WORKER" or "WELD" in ref_up or "EXT-" in ref_up:
                type_ko = "인력 파견"
            else:
                type_ko = "장비 배차"
            is_done = po.order_status in ("DELIVERED", "COMPLETED")
            dist_desc = (
                f"예상 도로거리 {nav['road_km']}km · 예상 이동 {nav['drive_label']} (출하준비 {nav['prep_hours']}h 포함)"
                if nav["road_km"] is not None
                else f"예상 이동 {nav['drive_label']} (출하준비 {nav['prep_hours']}h 포함)"
            )

            po_view_url = f"/service/b2b-po/{po.b2b_order_no}/view"
            if not yard_po_docs and po_view_url not in seen_po_urls:
                seen_po_urls.add(po_view_url)
                yard_po_docs.append({
                    "title": f"[{po.b2b_order_no}] {pname} · {po.ordered_ref_code} ({type_ko})",
                    "pdf_url": po_view_url,
                    "revision_no": po.order_status,
                    "created_at": dt_str,
                    "is_current": True,
                })

            partner_nav_cards.append({
                "b2b_order_no": po.b2b_order_no,
                "partner_name": pname,
                "type_ko": type_ko,
                "ref_code": po.ordered_ref_code,
                "qty": float(po.order_qty or 1),
                "origin_addr": ploc.address if (ploc and ploc.address) else pname,
                "dest_addr": dest_branch.address if (dest_branch and dest_branch.address) else branch_map.get(yard_code, yard_code),
                "road_km": nav["road_km"],
                "drive_label": nav["drive_label"],
                "ordered_at_kst": dt_str,
                "eta_str": nav["eta_str"],
                "is_done": is_done,
                "order_status": po.order_status,
            })

            ev1 = {
                "time": dt_str,
                "title": f"[{po.b2b_order_no}] {type_ko} 접수",
                "detail": f"품목/코드 {po.ordered_ref_code} (수량 {po.order_qty:g}) · 납품 구역 {po.delivery_yard_zone}",
                "state": "done",
                "partner_name": pname,
            }
            ev2 = {
                "time": (base_kst + timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M"),
                "title": f"{pname} 수주 확인 및 출하 이동 ({po.order_status})",
                "detail": f"배정 Lot/식별번호: {po.allocated_lot_or_id} · {dist_desc}",
                "state": "done" if po.order_status in ("CONFIRMED", "SHIPPED", "DELIVERED", "COMPLETED") else "active",
                "partner_name": pname,
            }
            ev3 = {
                "time": nav["eta_str"] + (" (납기 완료)" if is_done else " (예상 도착)"),
                "title": "야드 도착 및 현장 입고 검수" + (" 완료" if is_done else " 예정"),
                "detail": f"도착 야드: {branch_map.get(yard_code, yard_code)} · {po.delivery_yard_zone}",
                "state": "done" if is_done else "pending",
                "partner_name": pname,
            }

            partner_groups[pid]["events"].extend([ev1, ev2, ev3])
            all_timeline_events.extend([ev1, ev2, ev3])

        # 단독 PO 전용 요약 데이터 조립 + 실제 네비 ETA로 예상 도착 시각 교정
        if is_selected_po:
            env_m = _load_env_meta(selected_detail.get("latest_inst"))
            dp = env_m.get("_draft_payload") if isinstance(env_m.get("_draft_payload"), dict) else {}
            sel_p = (dp.get("partner_erp_plan") or {}).get("selected_partner") or {}
            a2a_p = ((dp.get("partner_erp_plan") or {}).get("a2a_negotiation") or {}).get("proposal") or {}
            first_po = b2b_rows[0] if b2b_rows else None

            ref_code = (first_po.ordered_ref_code if first_po else None) or dp.get("wire_item_code") or wo.material_grade or "-"
            mat_meta = mat_info_map.get(ref_code) or {}
            item_name = mat_meta.get("name") or sel_p.get("item_name") or ref_code
            unit_txt = mat_meta.get("unit") or a2a_p.get("unit") or sel_p.get("unit") or ""
            qty_val = float(first_po.order_qty) if first_po else float(dp.get("reserve_wire_kg") or 0)
            partner_name = (
                comp_map.get(first_po.partner_id, first_po.partner_id) if first_po
                else (sel_p.get("partner_name") or a2a_p.get("partner_name") or "협력사")
            )
            lot_txt = (first_po.allocated_lot_or_id if first_po else None) or sel_p.get("partner_lot_no") or dp.get("allocated_lot_no") or "-"
            is_po_delivered = bool(partner_nav_cards and partner_nav_cards[0]["is_done"])

            if partner_nav_cards:
                nav0 = partner_nav_cards[0]
                selected_detail["issued_at_kst"] = nav0["ordered_at_kst"]
                selected_detail["expected_due_kst"] = nav0["eta_str"] + (" (입고 완료)" if nav0["is_done"] else " (예상 도착)")

            po_summary = {
                "partner_name": partner_name,
                "item_code": ref_code,
                "item_name": item_name,
                "qty_label": f"{qty_val:g} {unit_txt}".strip() if qty_val > 0 else "-",
                "lot_no": lot_txt,
                "delivery_zone": (first_po.delivery_yard_zone if first_po else None) or wo.work_zone or "-",
                "order_status": first_po.order_status if first_po else wo.status_code,
                "is_delivered": is_po_delivered,
            }

        # 본사 승인/개정 이력 (PO와 WO 명칭 분리)
        for rev in reversed(selected_detail["revisions"]):
            r_time = _fmt_kst(rev.created_at)
            st_txt = "승인 완료" if rev.approval_status == "APPROVED" else ("반려됨" if rev.approval_status == "REJECTED" else "승인 대기")
            all_timeline_events.append({
                "time": r_time,
                "title": f"외주 발주 주문서 ({st_txt})" if is_selected_po else f"작업지시서 {rev.revision_no} ({st_txt})",
                "detail": (
                    f"발주번호 {wo.work_no} · {branch_map.get(wo.work_region, wo.work_region)} {wo.work_zone}"
                    if is_selected_po
                    else f"작업번호 {wo.work_no} · {wo.ship_code} / {wo.block_code}"
                ),
                "state": "done" if rev.approval_status == "APPROVED" else "active",
                "partner_name": "본사 승인",
            })

        all_timeline_events.sort(key=lambda x: x["time"])
        partner_tabs = list(partner_groups.values())

    existing_hlp_wo = None
    if selected_detail and not selected_detail.get("is_po"):
        sel_wo = selected_detail["wo"]
        if sel_wo.process_code != "LIFTING" and not str(sel_wo.work_no or "").startswith("HLP-"):
            existing_hlp_wo = next(
                (
                    o for o in all_orders_raw
                    if o.block_code == sel_wo.block_code
                    and o.status_code != "SUSPENDED"
                    and (o.process_code == "LIFTING" or str(o.work_no or "").startswith("HLP-"))
                ),
                None,
            )

    return render_template(
        "service/work_status.html",
        me=user,
        is_manager=is_manager,
        kpi=kpi,
        status_filter=status_filter,
        orders=orders_data,
        selected=selected_detail,
        existing_hlp_wo=existing_hlp_wo,
        po_summary=po_summary,
        queued_plans=queued_plans,
        queued_plan_groups=queued_plan_groups,
        dispatch_info=dispatch_info,
        robot_info=robot_info,
        cad_doc_info=cad_doc_info,
        yard_po_docs=yard_po_docs,
        partner_tabs=partner_tabs,
        partner_nav_cards=partner_nav_cards,
        all_timeline_events=all_timeline_events,
    )


@service_bp.route("/api/work-status/progress", methods=["POST"])
@login_required
def api_update_work_progress():
    """다일 공정 진척률·상태 수정 (100% 완료 후에도 되돌리기/재조정 가능, 완료 시 다음 블록 자동 활성화)"""
    user = User.query.get_or_404(session["user_id"])
    if user.role not in ("ADMIN", "MANAGER"):
        return jsonify({"status": "FORBIDDEN", "message": "진척률 제어는 담당자/관리자만 가능합니다."}), 403

    data = request.get_json(silent=True) or {}
    work_id = data.get("work_id")
    progress_pct = max(0, min(100, int(data.get("progress_pct", 0))))
    requested_status = (data.get("status_code") or "").strip().upper()
    note = (data.get("note") or "").strip()
    completion_type = (data.get("completion_type") or "").strip().upper()

    wo = WorkOrder.query.get_or_404(work_id)

    # 상태 결정 (명시적 상태가 오면 반영하고, 진척률과 정합성 맞춤)
    if requested_status in ("READY", "IN_PROGRESS", "COMPLETED", "SUSPENDED"):
        wo.status_code = requested_status
        if requested_status == "COMPLETED":
            progress_pct = 100
        elif requested_status == "READY" and progress_pct == 100:
            progress_pct = 0
        elif requested_status == "IN_PROGRESS" and progress_pct == 100:
            progress_pct = 90
    else:
        if progress_pct >= 100:
            wo.status_code = "COMPLETED"
        elif progress_pct > 0:
            wo.status_code = "IN_PROGRESS"

    wo.updated_at = datetime.utcnow()

    # 1) WORK_ORDERS.PROGRESS_PCT 컬럼이 있으면 저장 (SAVEPOINT로 안전 처리)
    _safe_update_wo_progress(wo.work_id, progress_pct)

    # 2) 최신 WORK_INSTRUCTIONS의 EXTERNAL_ENV_JSON에도 진척률·이력 영구 기록 (미마이그레이션 DB에서도 100% 유지)
    latest_inst = (
        WorkInstruction.query
        .filter_by(work_id=wo.work_id)
        .order_by(WorkInstruction.instruction_id.desc())
        .first()
    )
    if latest_inst:
        meta = _load_env_meta(latest_inst)
        pmeta = meta.get("_progress_meta") if isinstance(meta.get("_progress_meta"), dict) else {}
        timeline = pmeta.get("timeline") if isinstance(pmeta.get("timeline"), list) else []
        tag = "조기 완료" if completion_type == "EARLY" else ("정상 완료" if completion_type == "NORMAL" else "진척 수정")
        timeline.insert(0, {
            "at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "actor": user.full_name,
            "tag": tag,
            "progress_pct": progress_pct,
            "status_code": wo.status_code,
            "note": note or f"진척률 {progress_pct}% ({wo.status_code}) 반영",
        })
        pmeta["progress_pct"] = progress_pct
        pmeta["timeline"] = timeline[:20]
        meta["_progress_meta"] = pmeta
        latest_inst.external_env_json = json.dumps(meta, ensure_ascii=False, default=str)

    # 3) WORK_PLANS 연동 (완료 시 다음 순위 활성화, 되돌리기 시 IN_PROGRESS 복원)
    activated_next_block = None
    try:
        with db.session.begin_nested():
            plan = WorkPlan.query.filter(
                or_(WorkPlan.assigned_wo_number == wo.work_no, WorkPlan.block_code == wo.block_code)
            ).first()
            if plan:
                plan.progress_pct = progress_pct
                if wo.status_code == "COMPLETED":
                    plan.plan_state = "COMPLETED"
                    next_plan = (
                        WorkPlan.query
                        .filter(
                            WorkPlan.drawing_id == plan.drawing_id,
                            WorkPlan.plan_state == "PENDING",
                            WorkPlan.priority_rank > plan.priority_rank,
                        )
                        .order_by(WorkPlan.priority_rank.asc())
                        .first()
                    )
                    if next_plan:
                        activated_next_block = next_plan.block_code
                elif wo.status_code == "READY":
                    plan.plan_state = "PENDING"
                else:
                    plan.plan_state = "IN_PROGRESS"
    except Exception:
        pass

    # 4) 단독 외주 발주(PO) 입고 완료 처리 시: B2BSalesOrder -> DELIVERED & 본사 창고 재고 합산
    is_po_wo = str(wo.work_no or "").upper().startswith("PO-") or wo.block_code == "DIRECT-PO"
    stock_added_msg = ""
    if is_po_wo and wo.status_code == "COMPLETED":
        try:
            linked_pos = B2BSalesOrder.query.filter(
                or_(
                    B2BSalesOrder.b2b_order_no == wo.work_no,
                    B2BSalesOrder.hq_wo_number == wo.work_no,
                )
            ).all()
            added_parts = []
            for po in linked_pos:
                if str(po.order_status or "").upper() not in ("DELIVERED", "COMPLETED"):
                    po.order_status = "DELIVERED"
                    try:
                        with db.session.begin_nested():
                            ok, added_label = _receive_po_into_yard_inventory(po, wo.work_region or "")
                            db.session.flush()
                        if ok and added_label:
                            added_parts.append(added_label)
                    except Exception as inv_err:
                        print(f"⚠️ [PO 신규 재고 INSERT 폴백 - 기존 품번 합산 시도]: {inv_err}")
                        # ITEM_CODE 유니크 제약 등으로 신규 INSERT 불가 시 기존 품번 행에 합산
                        fallback_row = ErpBomInventory.query.filter_by(
                            item_code=str(getattr(po, "ordered_ref_code", "") or "").strip()
                        ).first()
                        qty_v = float(getattr(po, "order_qty", 0) or 0)
                        if fallback_row and qty_v > 0:
                            fallback_row.total_qty = round(float(fallback_row.total_qty or 0) + qty_v, 2)
                            added_parts.append(f"{fallback_row.item_code} +{qty_v:g}{fallback_row.unit or ''}")
            if added_parts:
                stock_added_msg = ", ".join(added_parts)
        except Exception as po_fin_err:
            print(f"⚠️ [PO 입고 완료 동기화 경고]: {po_fin_err}")

    # 5) 현장 작업지시서(WO/HLP) 완료·중단 시: 작업자·장비 해제 + 선점 자재 실소모/예약 해제
    if not is_po_wo and wo.status_code in ("COMPLETED", "SUSPENDED", "IN_PROGRESS"):
        try:
            erp_stat = (
                "COMPLETED" if wo.status_code == "COMPLETED"
                else ("ROLLED_BACK" if wo.status_code == "SUSPENDED" else "COMMITTED")
            )
            dispatches = MesWorkOrderDispatch.query.filter_by(wo_number=wo.work_no).all()
            for dp in dispatches:
                dp.status = erp_stat
                if wo.status_code in ("COMPLETED", "SUSPENDED") and dp.assigned_vehicle_code:
                    eq_row = ErpVehiclesEquipment.query.filter_by(asset_code=dp.assigned_vehicle_code).first()
                    if eq_row:
                        eq_row.operation_status = "STANDBY"

            # 사내 직영(IN_HOUSE) 와이어 선점분 정산 (중복 차감 방지 플래그 포함)
            if wo.status_code in ("COMPLETED", "SUSPENDED") and latest_inst:
                meta = _load_env_meta(latest_inst)
                dp_payload = meta.get("_draft_payload") if isinstance(meta.get("_draft_payload"), dict) else {}
                exec_type = str(dp_payload.get("execution_type") or "IN_HOUSE").upper()
                wire_cd = dp_payload.get("wire_item_code")
                wire_kg = float(dp_payload.get("reserve_wire_kg") or 0)
                if exec_type == "IN_HOUSE" and wire_cd and wire_kg > 0 and not meta.get("_inventory_settled"):
                    inv_q = ErpBomInventory.query.filter_by(item_code=wire_cd)
                    inv_row = (
                        inv_q.filter_by(branch_code=wo.work_region).first()
                        if wo.work_region else None
                    ) or inv_q.first()
                    if inv_row:
                        inv_row.reserved_qty = max(0.0, round(float(inv_row.reserved_qty or 0) - wire_kg, 2))
                        if wo.status_code == "COMPLETED":
                            inv_row.total_qty = max(0.0, round(float(inv_row.total_qty or 0) - wire_kg, 2))
                        meta["_inventory_settled"] = True
                        latest_inst.external_env_json = json.dumps(meta, ensure_ascii=False, default=str)
        except Exception as disp_err:
            print(f"⚠️ [MES 배정/자재 정산 동기화 경고]: {disp_err}")

    try:
        db.session.commit()
    except Exception as commit_err:
        db.session.rollback()
        traceback.print_exc()
        return jsonify({"status": "ERROR", "message": f"상태 저장 중 DB 오류: {str(commit_err)}"}), 500
    return jsonify({
        "status": "SUCCESS",
        "work_id": wo.work_id,
        "progress_pct": progress_pct,
        "status_code": wo.status_code,
        "activated_next_block": activated_next_block,
        "stock_added": stock_added_msg,
    })


@service_bp.route("/api/work-status/<int:work_id>/robot-payload", methods=["GET"])
@login_required
def api_work_robot_payload(work_id: int):
    """2차 프로젝트(ROS2 / MoveIt2 / VLM / VLA / Manipulator) 연동용 표준 JSON 계약"""
    wo = WorkOrder.query.get_or_404(work_id)
    inst = WorkInstruction.query.filter_by(work_id=wo.work_id).order_by(WorkInstruction.instruction_id.desc()).first()
    insp = VisionInspection.query.filter_by(work_id=wo.work_id).order_by(VisionInspection.inspection_id.desc()).first()
    det = VisionDetection.query.get(insp.detection_id) if insp else None
    robot = RobotExecution.query.filter_by(work_id=wo.work_id).first()

    welding_params = {}
    if inst and inst.welding_params_json:
        try:
            welding_params = json.loads(_read_clob(inst.welding_params_json))
        except Exception:
            welding_params = {}

    return jsonify({
        "schema_version": "phase2-ros2-vla-1.0",
        "work_order": {
            "work_id": wo.work_id,
            "work_no": wo.work_no,
            "ship_code": wo.ship_code,
            "block_code": wo.block_code,
            "branch_code": wo.work_region,
            "work_zone": wo.work_zone,
            "process_code": wo.process_code,
            "material_grade": wo.material_grade,
            "thickness_mm": float(wo.thickness_mm) if wo.thickness_mm is not None else 0.0,
            "weld_position": wo.weld_position,
            "status_code": wo.status_code,
        },
        "instruction": {
            "instruction_id": inst.instruction_id if inst else None,
            "revision_no": inst.revision_no if inst else None,
            "approval_status": inst.approval_status if inst else None,
            "welding_params": welding_params,
        },
        "vision_trajectory": {
            "inspection_id": insp.inspection_id if insp else None,
            "ocr_text": insp.ocr_text if insp else None,
            "start_point": json.loads(insp.start_point_json) if (insp and insp.start_point_json) else None,
            "end_point": json.loads(insp.end_point_json) if (insp and insp.end_point_json) else None,
            "centerline_waypoints": json.loads(_read_clob(det.centerline_waypoints_json)) if (det and det.centerline_waypoints_json) else [],
            "safety_clearance": (insp.safety_clearance_yn == "Y") if insp else False,
        },
        "robot_telemetry": {
            "equipment_code": robot.equipment_code if robot else None,
            "robot_status": robot.robot_status if robot else "UNASSIGNED",
            "ros2_node_status": robot.ros2_node_status if robot else "DISCONNECTED",
            "emergency_stop": (robot.emergency_stop_yn == "Y") if robot else False,
        },
    })


# =====================================================================
# 6. [SR-01a / SR-01b / SR-01c] 자료실 · DB 동기화 · PDF 적재 · CAD AI 큐
# =====================================================================
def _group_cad_documents(cad_rows: list[DocumentMetadata]) -> list[dict]:
    """같은 선박·도면 모델의 여러 파일 형식(PDF/DXF/IGS/STEP 등)을 하나의 카드로 묶어 반환"""
    from modules.knowledge.cad_parser import detect_vessel_context

    groups: dict[str, dict] = {}
    for d in cad_rows:
        if _is_non_hull_cad_file(d.original_file_name, d.storage_uri):
            continue
        abs_p = _resolve_doc_abs_path(d.storage_uri, d.original_file_name)
        p_obj = abs_p or Path(d.storage_uri or d.original_file_name or "")
        ext = Path(d.original_file_name or "").suffix.lstrip(".").upper() or "FILE"
        stem = Path(d.original_file_name or "").stem
        vessel_name, vessel_desc = detect_vessel_context(p_obj)
        vessel_desc = vessel_desc.replace("·프로펠러(KP505)·러더", "").replace("·프로펠러(KP458)·러더", "")

        # 같은 파일명(확장자만 다름) 또는 같은 선박 모델 폴더 단위로 묶음
        norm_key = vessel_name.strip().lower() if vessel_name and vessel_name != "선박 도면" else stem.strip().lower()
        if norm_key not in groups:
            groups[norm_key] = {
                "group_title": vessel_name if (vessel_name and vessel_name != "선박 도면") else _clean_doc_title(d.document_title, d.original_file_name),
                "group_desc": vessel_desc,
                "primary_doc_id": d.document_id,
                "pdf_doc_id": None,
                "dxf_doc_id": None,
                "formats": [],
                "files": [],
                "is_active": d.is_active,
                "ingest_status": d.ingest_status,
                "created_at": d.created_at.strftime("%Y-%m-%d") if d.created_at else "-",
            }

        g = groups[norm_key]
        if ext not in g["formats"]:
            g["formats"].append(ext)
        if ext == "PDF" and not g["pdf_doc_id"]:
            g["pdf_doc_id"] = d.document_id
        if ext == "DXF" and not g["dxf_doc_id"]:
            g["dxf_doc_id"] = d.document_id
        # PDF가 없더라도 같은 경로에 동명 .pdf가 있으면 미리보기 우선 지정
        if not g["pdf_doc_id"] and abs_p and abs_p.with_suffix(".pdf").is_file():
            g["pdf_doc_id"] = d.document_id

        g["files"].append({
            "document_id": d.document_id,
            "document_code": d.document_code,
            "title": _clean_doc_title(d.document_title, d.original_file_name),
            "file_name": _clean_doc_filename(d.original_file_name, d.document_title),
            "ext": ext,
            "is_active": d.is_active,
        })

    result = list(groups.values())
    for g in result:
        # 실제 도면 PDF가 있는 경우만 웹 PDF 미리보기 제공 (DXF/IGS 가짜 렌더링 차단)
        g["preview_doc_id"] = g["pdf_doc_id"] or g["primary_doc_id"]
        g["has_pdf"] = bool(g["pdf_doc_id"])
    return result


@service_bp.route("/library", methods=["GET"])
@login_required
def library_page():
    db.session.expire_all()
    user = User.query.get_or_404(session["user_id"])
    is_admin = user.role in ("ADMIN", "MANAGER")
    can_internal = (user.can_access_internal_rag == "Y") or is_admin

    # 사내 보안 탭 제거 -> 공통 기술문서 / 사내 규정 / 선박 도면(CAD) 3개 깔끔 구성
    allowed_tabs = ["public"]
    if can_internal:
        allowed_tabs.append("internal")
    if is_admin or can_internal:
        allowed_tabs.append("cad")

    tab = (request.args.get("tab") or "public").strip().lower()
    if tab not in allowed_tabs:
        tab = allowed_tabs[0]
    q = (request.args.get("q") or "").strip()
    page = max(1, request.args.get("page", 1, type=int))
    per_page = 10

    base_q = DocumentMetadata.query if is_admin else DocumentMetadata.query.filter(DocumentMetadata.is_active == "Y")
    all_cad_rows_raw = (
        DocumentMetadata.query
        .filter(DocumentMetadata.category_code == "CAD_DRAWING", DocumentMetadata.is_active == "Y")
        .order_by(DocumentMetadata.document_id.desc())
        .all()
    )
    all_cad_rows = [r for r in all_cad_rows_raw if not _is_non_hull_cad_file(r.original_file_name, r.storage_uri)]
    cad_groups_all = _group_cad_documents(all_cad_rows)

    tab_counts = {
        "public": base_q.filter(DocumentMetadata.collection_type == "PUBLIC").count(),
        "internal": base_q.filter(
            DocumentMetadata.collection_type == "INTERNAL",
            DocumentMetadata.category_code != "CAD_DRAWING",
        ).count() if can_internal else 0,
        "cad": len(cad_groups_all) if (is_admin or can_internal) else 0,
    }

    docs = []
    cad_groups = []
    if tab == "cad":
        filtered = cad_groups_all
        if q:
            ql = q.lower()
            filtered = [
                g for g in cad_groups_all
                if ql in g["group_title"].lower()
                or any(ql in (f["file_name"] or "").lower() or ql in (f["title"] or "").lower() for f in g["files"])
            ]
        total = len(filtered)
        total_pages = max(1, (total + per_page - 1) // per_page)
        page = min(page, total_pages)
        cad_groups = filtered[(page - 1) * per_page : page * per_page]
    else:
        doc_q = base_q
        if tab == "public":
            doc_q = doc_q.filter(DocumentMetadata.collection_type == "PUBLIC")
        else:
            doc_q = doc_q.filter(
                DocumentMetadata.collection_type == "INTERNAL",
                DocumentMetadata.category_code != "CAD_DRAWING",
            )
        if q:
            like_q = f"%{q}%"
            doc_q = doc_q.filter(or_(
                DocumentMetadata.document_title.ilike(like_q),
                DocumentMetadata.document_code.ilike(like_q),
                DocumentMetadata.original_file_name.ilike(like_q),
            ))
        total = doc_q.count()
        total_pages = max(1, (total + per_page - 1) // per_page)
        page = min(page, total_pages)
        docs_raw = (
            doc_q.order_by(DocumentMetadata.document_id.desc())
            .offset((page - 1) * per_page)
            .limit(per_page)
            .all()
        )
        docs = [
            {
                "document_id": d.document_id,
                "document_code": d.document_code,
                "document_title": _clean_doc_title(d.document_title, d.original_file_name),
                "collection_type": d.collection_type,
                "category_code": d.category_code,
                "original_file_name": _clean_doc_filename(d.original_file_name, d.document_title),
                "ingest_status": d.ingest_status,
                "is_active": d.is_active,
                "created_at": d.created_at.strftime("%Y-%m-%d") if d.created_at else "-",
            }
            for d in docs_raw
        ]

    return render_template(
        "service/library.html",
        me=user,
        is_admin=is_admin,
        allowed_tabs=allowed_tabs,
        tab_counts=tab_counts,
        tab=tab,
        q=q,
        docs=docs,
        cad_groups=cad_groups,
        page=page,
        total_pages=total_pages,
        total_count=total,
        page_items=_build_page_items(page, total_pages),
    )



def _extract_iges_wireframe(igs_path: Path, max_segments: int = 1200) -> dict:
    """
    순수 파이썬 IGES(.igs/.iges) 3D 와이어프레임 추출기 (브라우저 Canvas 3D 뷰어용).
    Entity 110(Line), 126(B-Spline Curve), 128(B-Spline Surface)에서 3D 선분을 샘플링합니다.
    """
    try:
        raw_lines = igs_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return {"segments": [], "entity_count": 0}

    # Parameter Data(col 73 == 'P')을 엔티티 포인터(col 65..72) 기준으로 결합
    param_chunks: dict[str, list[str]] = {}
    for ln in raw_lines:
        if len(ln) >= 73 and ln[72] == "P":
            ptr = ln[64:72].strip()
            body = ln[:64].strip()
            if ptr:
                param_chunks.setdefault(ptr, []).append(body)

    segments: list[list[float]] = []
    entity_count = 0

    def _to_float(tok: str) -> float | None:
        try:
            return float(tok.replace("D", "E").replace("d", "e"))
        except Exception:
            return None

    for ptr, parts in param_chunks.items():
        if len(segments) >= max_segments:
            break
        joined = "".join(parts)
        if ";" in joined:
            joined = joined.split(";", 1)[0]
        tokens = [t.strip() for t in joined.split(",") if t.strip() != ""]
        if not tokens:
            continue
        etype = tokens[0]
        if etype == "110" and len(tokens) >= 7:
            vals = [_to_float(tokens[i]) for i in range(1, 7)]
            if all(v is not None for v in vals):
                segments.append([vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]])
                entity_count += 1
        elif etype == "126" and len(tokens) >= 12:
            # 126, K, M, prop1..4, knots(K+M+2), weights(K+1), ctrl_pts(3*(K+1))
            try:
                k_val = int(float(tokens[1]))
                m_val = int(float(tokens[2]))
            except Exception:
                continue
            if k_val < 1 or k_val > 500 or m_val < 0 or m_val > 20:
                continue
            n_pts = k_val + 1
            knot_cnt = k_val + m_val + 2
            start_idx = 7 + knot_cnt + n_pts
            if start_idx + n_pts * 3 > len(tokens):
                continue
            pts = []
            step = max(1, n_pts // 16)
            for idx in range(0, n_pts, step):
                base = start_idx + idx * 3
                x = _to_float(tokens[base])
                y = _to_float(tokens[base + 1])
                z = _to_float(tokens[base + 2])
                if x is not None and y is not None and z is not None:
                    pts.append((x, y, z))
            # 끝점 포함
            if (n_pts - 1) % step != 0:
                base = start_idx + (n_pts - 1) * 3
                x = _to_float(tokens[base])
                y = _to_float(tokens[base + 1])
                z = _to_float(tokens[base + 2])
                if x is not None and y is not None and z is not None:
                    pts.append((x, y, z))
            for i in range(len(pts) - 1):
                if len(segments) >= max_segments:
                    break
                p1, p2 = pts[i], pts[i + 1]
                segments.append([p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]])
            if pts:
                entity_count += 1
        elif etype == "128" and len(tokens) >= 20:
            # 128, K1, K2, M1, M2, prop1..5, knots1(K1+M1+2), knots2(K2+M2+2), weights((K1+1)*(K2+1)), ctrl_pts
            try:
                k1 = int(float(tokens[1]))
                k2 = int(float(tokens[2]))
                m1 = int(float(tokens[3]))
                m2 = int(float(tokens[4]))
            except Exception:
                continue
            if k1 < 1 or k2 < 1 or k1 > 120 or k2 > 120:
                continue
            n1, n2 = k1 + 1, k2 + 1
            start_idx = 10 + (k1 + m1 + 2) + (k2 + m2 + 2) + (n1 * n2)
            if start_idx + n1 * n2 * 3 > len(tokens):
                continue
            # 외곽 경계 u=0, u=k1, v=0, v=k2 만 추출해 선체 윤곽선 표현
            grid = {}
            for j in range(n2):
                for i in range(n1):
                    if i in (0, k1) or j in (0, k2) or (i % max(1, n1 // 4) == 0 and j % max(1, n2 // 4) == 0):
                        base = start_idx + (j * n1 + i) * 3
                        x = _to_float(tokens[base])
                        y = _to_float(tokens[base + 1])
                        z = _to_float(tokens[base + 2])
                        if x is not None and y is not None and z is not None:
                            grid[(i, j)] = (x, y, z)
            for j in (0, k2):
                prev = None
                for i in range(n1):
                    cur = grid.get((i, j))
                    if cur and prev and len(segments) < max_segments:
                        segments.append([prev[0], prev[1], prev[2], cur[0], cur[1], cur[2]])
                    if cur:
                        prev = cur
            for i in (0, k1):
                prev = None
                for j in range(n2):
                    cur = grid.get((i, j))
                    if cur and prev and len(segments) < max_segments:
                        segments.append([prev[0], prev[1], prev[2], cur[0], cur[1], cur[2]])
                    if cur:
                        prev = cur
            entity_count += 1

    if not segments:
        return {"segments": [], "entity_count": entity_count}

    # 좌표 정규화 (-1.0 ~ 1.0)
    xs = [s[0] for s in segments] + [s[3] for s in segments]
    ys = [s[1] for s in segments] + [s[4] for s in segments]
    zs = [s[2] for s in segments] + [s[5] for s in segments]
    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    cz = (min(zs) + max(zs)) / 2.0
    span = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 1e-6)
    scale = 1.8 / span

    norm_segs = [
        [
            round((s[0] - cx) * scale, 4),
            round((s[1] - cy) * scale, 4),
            round((s[2] - cz) * scale, 4),
            round((s[3] - cx) * scale, 4),
            round((s[4] - cy) * scale, 4),
            round((s[5] - cz) * scale, 4),
        ]
        for s in segments
    ]
    return {
        "segments": norm_segs,
        "entity_count": entity_count,
        "raw_bbox": {
            "x": round(max(xs) - min(xs), 2),
            "y": round(max(ys) - min(ys), 2),
            "z": round(max(zs) - min(zs), 2),
        },
    }


@service_bp.route("/api/cad/preview/<int:doc_id>", methods=["GET"])
@login_required
def cad_preview_api(doc_id: int):
    """선박 도면(CAD) 미리보기 API — 실제 도면 PDF만 인라인 표시, 원본 CAD(.dxf/.igs/.stp)는 가짜 렌더링 차단 및 원본 다운로드 안내"""
    user = User.query.get_or_404(session["user_id"])
    if not (user.role in ("ADMIN", "MANAGER") or user.can_access_internal_rag == "Y"):
        return jsonify({"status": "FORBIDDEN", "message": "열람 권한이 없습니다."}), 403

    doc = DocumentMetadata.query.filter_by(document_id=doc_id).first_or_404()
    abs_p = _resolve_doc_abs_path(doc.storage_uri, doc.original_file_name)
    title = _clean_doc_title(doc.document_title, doc.original_file_name)
    if not abs_p or not abs_p.exists():
        return jsonify({
            "status": "SUCCESS",
            "title": title,
            "file_name": doc.original_file_name,
            "mode": "missing",
            "pdf_url": "",
            "download_url": "",
        })

    ext = abs_p.suffix.lower()
    if ext == ".pdf" and not _is_non_hull_cad_file(abs_p.name, str(abs_p)):
        return jsonify({
            "status": "SUCCESS",
            "title": title,
            "file_name": doc.original_file_name,
            "mode": "pdf",
            "pdf_url": f"/api/document/file/{doc.document_id}",
            "download_url": f"/api/document/file/{doc.document_id}?download=1",
        })

    twin_pdf = abs_p.with_suffix(".pdf")
    if twin_pdf.is_file() and not _is_non_hull_cad_file(twin_pdf.name, str(twin_pdf)):
        return jsonify({
            "status": "SUCCESS",
            "title": title,
            "file_name": twin_pdf.name,
            "mode": "pdf",
            "pdf_url": f"/api/document/file/{doc.document_id}?preview_pdf=1",
            "download_url": f"/api/document/file/{doc.document_id}?download=1",
        })

    # ezdxf 부분 선분 SVG / IGS 가짜 3D 와이어프레임 렌더링 차단 -> 원본 다운로드 안내
    size_kb = round(abs_p.stat().st_size / 1024.0, 1)
    return jsonify({
        "status": "SUCCESS",
        "title": title,
        "file_name": doc.original_file_name,
        "mode": "unsupported_cad",
        "ext": ext.lstrip(".").upper(),
        "size_kb": size_kb,
        "pdf_url": "",
        "download_url": f"/api/document/file/{doc.document_id}?download=1",
    })


@service_bp.route("/api/library/sync-db", methods=["POST"])
@login_required
def api_library_sync_db():
    """자료실 폴더(raw_pdfs / internal_pdfs / cad_drawings) ↔ DB(DOCUMENT_METADATA) 통합 동기화"""
    import hashlib
    user = User.query.get_or_404(session["user_id"])
    if user.role not in ("ADMIN", "MANAGER"):
        return jsonify({"status": "FORBIDDEN", "message": "DB 동기화는 관리자/담당자만 실행할 수 있습니다."}), 403

    try:
        synced_pdf, synced_cad, deactivated = 0, 0, 0

        # 1) 디스크에서 삭제된 문서 비활성화 처리 (DB 이력 보존)
        for row in DocumentMetadata.query.all():
            abs_p = _resolve_doc_abs_path(row.storage_uri)
            is_non_hull = (row.category_code == "CAD_DRAWING" and _is_non_hull_cad_file(row.original_file_name, row.storage_uri))
            if abs_p is None or not abs_p.exists() or is_non_hull:
                if row.is_active == "Y":
                    row.is_active = "N"
                    deactivated += 1

        # 2) PDF 폴더 동기화 (raw_pdfs -> PUBLIC, internal_pdfs -> INTERNAL)
        pdf_specs = [
            (PROJECT_ROOT / "data" / "raw_pdfs", "PUBLIC", "col_public_weld_std"),
            (PROJECT_ROOT / "data" / "internal_pdfs", "INTERNAL", "col_internal_ship_sop"),
        ]
        for folder, col_type, vec_col in pdf_specs:
            if not folder.exists():
                continue
            for p in sorted(folder.rglob("*.pdf")):
                if not p.is_file():
                    continue
                fhash = hashlib.sha256(p.read_bytes()).hexdigest()
                rel_uri = p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()[:500]
                clean_fname = _clean_doc_filename(p.name)
                clean_title = _clean_doc_title(p.stem.replace("_", " "), p.name)[:200]
                existing = DocumentMetadata.query.filter_by(file_hash_sha256=fhash, collection_type=col_type).first()
                if existing:
                    existing.storage_uri = rel_uri
                    existing.is_active = "Y"
                    existing.ingest_status = "COMPLETED"
                    if _HARD_MOJIBAKE_RE.search(existing.document_title or ""):
                        existing.document_title = clean_title
                    if _HARD_MOJIBAKE_RE.search(existing.original_file_name or ""):
                        existing.original_file_name = clean_fname[:255]
                else:
                    prefix = "DOC-PUB" if col_type == "PUBLIC" else "DOC-INT"
                    cat = "SAFETY" if any(k in clean_fname.lower() for k in ("안전", "kosha", "osha", "화기")) else "WELDING_SOP"
                    code = f"{prefix}-{fhash[:10].upper()}"
                    if DocumentMetadata.query.filter_by(document_code=code).first():
                        code = f"{prefix}-{uuid.uuid4().hex[:10].upper()}"
                    db.session.add(DocumentMetadata(
                        document_code=code,
                        document_title=clean_title,
                        collection_type=col_type,
                        category_code=cat,
                        original_file_name=clean_fname[:255],
                        storage_uri=rel_uri,
                        file_hash_sha256=fhash,
                        vector_collection=vec_col,
                        ingest_status="COMPLETED",
                        is_active="Y",
                        uploaded_by=user.user_id,
                    ))
                    synced_pdf += 1

        # 3) CAD 폴더 동기화 (data/cad_drawings)
        cad_dir = PROJECT_ROOT / "data" / "cad_drawings"
        supported_cad = {".dxf", ".pdf", ".igs", ".iges", ".stp", ".step", ".stl", ".dwg"}
        if cad_dir.exists():
            for p in sorted(cad_dir.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in supported_cad:
                    continue
                if any(ex in {pt.lower() for pt in p.parts} for ex in ("github_pygem", "__macosx")):
                    continue
                if _is_non_hull_cad_file(p.name, str(p)):
                    continue
                fhash = hashlib.sha256(p.read_bytes()).hexdigest()
                rel_uri = p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()[:500]
                existing = DocumentMetadata.query.filter_by(file_hash_sha256=fhash, category_code="CAD_DRAWING").first()
                if existing:
                    existing.storage_uri = rel_uri
                    existing.is_active = "Y"
                else:
                    code = f"CAD-INT-{fhash[:10].upper()}"
                    if DocumentMetadata.query.filter_by(document_code=code).first():
                        code = f"CAD-INT-{uuid.uuid4().hex[:10].upper()}"
                    db.session.add(DocumentMetadata(
                        document_code=code,
                        document_title=f"{p.stem} ({p.suffix.lstrip('.').upper()})"[:200],
                        collection_type="INTERNAL",
                        category_code="CAD_DRAWING",
                        original_file_name=p.name[:255],
                        storage_uri=rel_uri,
                        file_hash_sha256=fhash,
                        vector_collection="col_internal_ship_sop",
                        ingest_status="COMPLETED",
                        is_active="Y",
                        uploaded_by=user.user_id,
                    ))
                    synced_cad += 1

        db.session.commit()
        return jsonify({
            "status": "SUCCESS",
            "message": f"DB 동기화 완료 — 신규 PDF {synced_pdf}건, 신규 CAD {synced_cad}건 등록, 미존재 비활성 {deactivated}건 처리됨.",
        })
    except Exception as e:
        db.session.rollback()
        return jsonify({"status": "ERROR", "message": f"DB 동기화 중 오류: {str(e)}"}), 500


@service_bp.route("/library/upload-pdf", methods=["GET"])
@login_required
def library_upload_pdf_page():
    user = User.query.get_or_404(session["user_id"])
    if user.role not in ("ADMIN", "MANAGER"):
        flash("문서 등록은 담당자(관리자/팀장)만 이용할 수 있습니다.", "warning")
        return redirect(url_for("service.library_page"))
    return render_template("service/library_upload_pdf.html", me=user)


@service_bp.route("/library/upload-cad", methods=["GET"])
@login_required
def library_upload_cad_page():
    user = User.query.get_or_404(session["user_id"])
    if user.role not in ("ADMIN", "MANAGER"):
        flash("선박 도면 등록은 담당자만 이용할 수 있습니다.", "warning")
        return redirect(url_for("service.library_page"))
    branches = ErpBranch.query.filter_by(status_code="ACTIVE").order_by(ErpBranch.branch_code.asc()).all()
    branch_map = {b.branch_code: b.branch_name for b in branches}
    existing_drawings = _safe_query_cad_drawings(limit=20)
    branch_zones_map = {}
    for b in branches:
        z_list = []
        if b.work_zones_json:
            try:
                parsed = json.loads(_read_clob(b.work_zones_json))
                if isinstance(parsed, list):
                    z_list = [str(z) for z in parsed if z]
            except Exception:
                z_list = []
        branch_zones_map[b.branch_code] = z_list

    return render_template(
        "service/library_upload_cad.html",
        me=user,
        branches=branches,
        branch_map=branch_map,
        branch_zones_map=branch_zones_map,
        existing_drawings=existing_drawings,
    )


@service_bp.route("/api/library/cad-upload", methods=["POST"])
@login_required
def api_library_cad_upload():
    """
    선박 CAD 도면(DXF / PDF) 등록 API:
    - SHA-256 해시로 DOCUMENT_METADATA 및 CAD_DRAWINGS 중복 여부를 엄격히 검사
    - 이미 등록된 동일 파일이면 즉시 409 거절 (중복 적재 차단)
    - 작업 순서 산출/질의는 통합 업무(AI Agent)에서 수행
    """
    import hashlib
    from werkzeug.utils import secure_filename

    user = User.query.get_or_404(session["user_id"])
    if user.role not in ("ADMIN", "MANAGER"):
        return jsonify({"status": "FORBIDDEN", "message": "권한이 없습니다."}), 403

    dxf_file = request.files.get("dxf_file")
    pdf_file = request.files.get("pdf_file")
    branch_code = (request.form.get("branch_code") or "").strip()
    ship_code = (request.form.get("ship_code") or "").strip()
    work_zone = (request.form.get("work_zone") or _get_default_work_zone(user=user)).strip()
    custom_title = (request.form.get("drawing_title") or "").strip()

    if not dxf_file or not dxf_file.filename:
        return jsonify({"status": "ERROR", "message": "등록할 CAD 도면 파일(DXF)을 선택해 주세요."}), 400
    if not branch_code:
        return jsonify({"status": "ERROR", "message": "배치 야드를 선택해 주세요."}), 400

    dxf_bytes = dxf_file.read()
    if not dxf_bytes:
        return jsonify({"status": "ERROR", "message": "빈 파일은 등록할 수 없습니다."}), 400

    sha256 = hashlib.sha256(dxf_bytes).hexdigest()

    # 1) DOCUMENT_METADATA 중복 검사 (이미 data/cad_drawings 등에 적재된 동일 파일 차단)
    dup_meta = DocumentMetadata.query.filter_by(file_hash_sha256=sha256).first()
    if dup_meta:
        return jsonify({
            "status": "DUPLICATE",
            "message": f"이미 등록된 동일한 CAD 도면 파일입니다. ({dup_meta.original_file_name} / {dup_meta.document_code}) 중복 업로드는 거절됩니다.",
        }), 409

    # 2) CAD_DRAWINGS 중복 검사
    try:
        dup_cad = CadDrawing.query.filter_by(file_sha256=sha256).first()
        if dup_cad:
            return jsonify({
                "status": "DUPLICATE",
                "message": f"이미 등록된 동일한 CAD 도면입니다. (도면번호: {dup_cad.drawing_id}, 호선: {dup_cad.ship_code}) 중복 업로드는 거절됩니다.",
            }), 409
    except Exception:
        db.session.rollback()

    # 3) PDF 첨부 시 PDF도 중복 검사
    pdf_bytes = None
    if pdf_file and pdf_file.filename:
        pdf_bytes = pdf_file.read()
        if pdf_bytes:
            pdf_sha = hashlib.sha256(pdf_bytes).hexdigest()
            dup_pdf = DocumentMetadata.query.filter_by(file_hash_sha256=pdf_sha).first()
            if dup_pdf:
                return jsonify({
                    "status": "DUPLICATE",
                    "message": f"첨부한 도면 PDF가 이미 등록되어 있습니다. ({dup_pdf.original_file_name} / {dup_pdf.document_code})",
                }), 409

    # 4) 신규 파일 저장
    upload_dir = PROJECT_ROOT / "data" / "cad_drawings" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_dxf = secure_filename(dxf_file.filename) or f"cad_{uuid.uuid4().hex[:6]}.dxf"
    dxf_path = upload_dir / f"{uuid.uuid4().hex[:6]}_{safe_dxf}"
    dxf_path.write_bytes(dxf_bytes)
    dxf_rel = dxf_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()[:500]

    pdf_rel = None
    if pdf_bytes and pdf_file and pdf_file.filename:
        safe_pdf = secure_filename(pdf_file.filename) or f"cad_{uuid.uuid4().hex[:6]}.pdf"
        pdf_path = upload_dir / f"{uuid.uuid4().hex[:6]}_{safe_pdf}"
        pdf_path.write_bytes(pdf_bytes)
        pdf_rel = pdf_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()[:500]

    drawing_title = (custom_title or Path(safe_dxf).stem)[:200]
    resolved_ship_code = (ship_code or f"HN-{_re.sub(r'[^A-Za-z0-9]', '', Path(safe_dxf).stem)[:12].upper() or 'SHIP01'}")[:30]
    drawing_id = f"DWG-{uuid.uuid4().hex[:10].upper()}"
    doc_code = f"CAD-INT-{sha256[:10].upper()}"
    if DocumentMetadata.query.filter_by(document_code=doc_code).first():
        doc_code = f"CAD-INT-{uuid.uuid4().hex[:10].upper()}"

    try:
        # DOCUMENT_METADATA 등록
        db.session.add(DocumentMetadata(
            document_code=doc_code,
            document_title=f"{drawing_title} (DXF)"[:200],
            collection_type="INTERNAL",
            category_code="CAD_DRAWING",
            original_file_name=dxf_file.filename[:255],
            storage_uri=dxf_rel,
            file_hash_sha256=sha256,
            vector_collection="col_internal_ship_sop",
            ingest_status="COMPLETED",
            is_active="Y",
            uploaded_by=user.user_id,
        ))
        # CAD_DRAWINGS 등록 (테이블 존재 시)
        try:
            with db.session.begin_nested():
                db.session.add(CadDrawing(
                    drawing_id=drawing_id,
                    ship_code=resolved_ship_code,
                    drawing_title=drawing_title,
                    dxf_file_path=dxf_rel,
                    pdf_file_path=pdf_rel,
                    file_sha256=sha256,
                    revision_no=0,
                    branch_code=branch_code,
                    work_zone=work_zone,
                    plan_status="ACTIVE",
                    uploaded_by=user.username,
                ))
        except Exception:
            pass

        db.session.commit()
    except Exception as e:
        db.session.rollback()
        return jsonify({"status": "ERROR", "message": f"도면 등록 중 오류가 발생했습니다: {str(e)}"}), 500

    return jsonify({
        "status": "SUCCESS",
        "drawing_id": drawing_id,
        "ship_code": resolved_ship_code,
        "message": f"[{drawing_title}] 선박 도면이 등록되었습니다. 작업 순서나 작업지시 준비는 통합 업무에서 요청해 주세요.",
    })

@service_bp.route("/api/library/cad-delete/<drawing_id>", methods=["DELETE"])
@login_required
def api_library_cad_delete(drawing_id: str):
    """등록된 CAD 도면 및 착수 전(PENDING/QUEUED/LOCKED) 공정 계획 삭제 (진행 중 작업 있으면 차단)"""
    user = User.query.get_or_404(session["user_id"])
    if user.role not in ("ADMIN", "MANAGER"):
        return jsonify({"status": "FORBIDDEN", "message": "도면 삭제 권한이 없습니다."}), 403

    dwg = CadDrawing.query.filter_by(drawing_id=drawing_id).first()
    if not dwg:
        return jsonify({"status": "ERROR", "message": "해당 CAD 도면을 찾을 수 없습니다."}), 404

    # 현장에서 이미 진행 중(IN_PROGRESS)인 작업이 있으면 삭제 차단
    in_progress_cnt = db.session.execute(
        text("""
            SELECT COUNT(*) FROM WORK_PLANS
            WHERE DRAWING_ID = :d_id AND PLAN_STATE = 'IN_PROGRESS'
        """),
        {"d_id": drawing_id},
    ).scalar() or 0

    if in_progress_cnt > 0:
        return jsonify({
            "status": "ERROR",
            "message": f"이미 현장에서 진행 중인 작업({in_progress_cnt}건)이 있어 삭제할 수 없습니다.",
        }), 409

    try:
        # 1) 연결된 대기/확정 전 공정 계획 삭제
        db.session.execute(
            text("DELETE FROM WORK_PLANS WHERE DRAWING_ID = :d_id"),
            {"d_id": drawing_id},
        )
        # 2) 동일 파일 재업로드가 가능하도록 DOCUMENT_METADATA의 해당 해시 레코드 정리
        if dwg.file_sha256:
            DocumentMetadata.query.filter_by(
                file_hash_sha256=dwg.file_sha256,
                category_code="CAD_DRAWING",
            ).delete(synchronize_session=False)
        # 3) CAD_DRAWINGS 레코드 삭제
        db.session.delete(dwg)
        db.session.commit()
        return jsonify({
            "status": "SUCCESS",
            "message": f"도면({drawing_id})과 연결된 대기 공정 계획이 삭제되었습니다.",
        })
    except Exception as e:
        db.session.rollback()
        return jsonify({"status": "ERROR", "message": f"삭제 중 오류가 발생했습니다: {str(e)}"}), 500
    
@service_bp.route("/api/cad/file/<int:doc_id>", methods=["GET"])
@login_required
def cad_raw_file(doc_id: int):
    user = User.query.get_or_404(session["user_id"])
    if not (user.role in ("ADMIN", "MANAGER") or user.can_access_internal_rag == "Y"):
        abort(403)
    doc = DocumentMetadata.query.filter_by(document_id=doc_id, category_code="CAD_DRAWING").first_or_404()
    abs_p = _resolve_doc_abs_path(doc.storage_uri)
    if not abs_p or not abs_p.exists():
        abort(404)
    if request.args.get("preview_pdf") == "1" and abs_p.with_suffix(".pdf").exists():
        return send_file(abs_p.with_suffix(".pdf"), mimetype="application/pdf", as_attachment=False)
    as_dl = request.args.get("download", "0") == "1"
    if not as_dl and abs_p.suffix.lower() == ".pdf":
        return send_file(abs_p, mimetype="application/pdf", as_attachment=False)
    return send_file(abs_p, as_attachment=as_dl, download_name=doc.original_file_name)


# =====================================================================
# 7. [C-01a ~ C-04] FAQ / QNA 목록 · 상세 · 작성 · 수정 · 삭제
# =====================================================================
FAQ_CATEGORY = "FAQ"
QNA_CATEGORIES = ("일반문의", "계정/권한", "자재/장비", "현장기술", "커뮤니티")


@service_bp.route("/faq", methods=["GET"])
@login_required
def faq_board():
    user = User.query.get_or_404(session["user_id"])
    tab = (request.args.get("tab") or "faq").strip().lower()
    if tab not in ("faq", "qna"):
        tab = "faq"
    q = (request.args.get("q") or "").strip()
    page = max(1, request.args.get("page", 1, type=int))
    per_page = 10

    query = CommunityBoard.query.filter(CommunityBoard.parent_id.is_(None))
    if tab == "faq":
        query = query.filter(CommunityBoard.category == FAQ_CATEGORY)
    else:
        query = query.filter(CommunityBoard.category != FAQ_CATEGORY)

    if q:
        like_q = f"%{q}%"
        query = query.filter(or_(
            CommunityBoard.title.ilike(like_q),
            CommunityBoard.content.ilike(like_q),
            CommunityBoard.writer_display.ilike(like_q),
        ))

    total_count = query.count()
    total_pages = max(1, (total_count + per_page - 1) // per_page)
    page = min(page, total_pages)
    posts = (
        query.order_by(CommunityBoard.board_id.desc())
        .offset((page - 1) * per_page)
        .limit(per_page)
        .all()
    )

    reply_counts = dict(
        db.session.query(CommunityBoard.parent_id, func.count(CommunityBoard.board_id))
        .filter(CommunityBoard.parent_id.isnot(None))
        .group_by(CommunityBoard.parent_id)
        .all()
    )

    return render_template(
        "community/faq_board.html",
        me=user,
        tab=tab,
        q=q,
        posts=posts,
        reply_counts=reply_counts,
        page=page,
        total_pages=total_pages,
        total_count=total_count,
        page_items=_build_page_items(page, total_pages),
    )


@service_bp.route("/faq/<int:board_id>", methods=["GET"])
@login_required
def faq_detail(board_id):
    user = User.query.get_or_404(session["user_id"])
    post = CommunityBoard.query.filter_by(board_id=board_id, parent_id=None).first_or_404()
    post.view_count = (post.view_count or 0) + 1
    db.session.commit()

    is_faq = (post.category == FAQ_CATEGORY)
    replies = [] if is_faq else (
        CommunityBoard.query
        .filter_by(parent_id=post.board_id)
        .order_by(CommunityBoard.board_id.asc())
        .all()
    )
    is_community = (post.category == "커뮤니티")
    can_reply = True if is_community else (user.role in ("ADMIN", "MANAGER"))
    can_edit = (user.role == "ADMIN") if is_faq else (post.writer_id == user.user_id)
    can_delete = (user.role == "ADMIN") or (post.writer_id == user.user_id)

    return render_template(
        "community/faq_detail.html",
        me=user,
        post=post,
        replies=replies,
        is_faq=is_faq,
        can_reply=can_reply,
        can_edit=can_edit,
        can_delete=can_delete,
    )


@service_bp.route("/faq/write", methods=["GET", "POST"])
@login_required
def faq_write():
    user = User.query.get_or_404(session["user_id"])
    if request.method == "GET":
        mode = (request.args.get("tab") or "qna").strip().lower()
        if mode == "faq" and user.role != "ADMIN":
            mode = "qna"
        return render_template(
            "community/faq_write.html",
            me=user,
            mode=mode,
            categories=QNA_CATEGORIES,
        )

    mode = (request.form.get("mode") or "qna").strip().lower()
    category = FAQ_CATEGORY if (mode == "faq" and user.role == "ADMIN") else (request.form.get("category") or "일반문의").strip()
    title = (request.form.get("title") or "").strip()
    content = (request.form.get("content") or "").strip()

    if not title or not content:
        flash("제목과 내용을 모두 입력해 주세요.", "warning")
        return redirect(url_for("service.faq_write", tab=mode))

    new_post = CommunityBoard(
        parent_id=None,
        category=category,
        title=title,
        content=content,
        writer_id=user.user_id,
        writer_display=user.display_name or user.full_name,
        is_anonymous="N",
        view_count=0,
    )
    db.session.add(new_post)
    db.session.commit()
    return redirect(url_for("service.faq_detail", board_id=new_post.board_id))


@service_bp.route("/faq/edit/<int:board_id>", methods=["POST"])
@login_required
def faq_edit(board_id):
    user = User.query.get_or_404(session["user_id"])
    post = CommunityBoard.query.filter_by(board_id=board_id, parent_id=None).first_or_404()
    is_faq = (post.category == FAQ_CATEGORY)
    if (is_faq and user.role != "ADMIN") or (not is_faq and post.writer_id != user.user_id):
        flash("수정 권한이 없습니다.", "danger")
        return redirect(url_for("service.faq_detail", board_id=board_id))

    title = (request.form.get("title") or "").strip()
    content = (request.form.get("content") or "").strip()
    if title and content:
        post.title = title
        post.content = content
        post.updated_at = datetime.utcnow()
        db.session.commit()
        flash("수정되었습니다.", "success")
    return redirect(url_for("service.faq_detail", board_id=board_id))


@service_bp.route("/faq/reply/<int:board_id>", methods=["POST"])
@login_required
def faq_reply(board_id):
    parent_post = CommunityBoard.query.filter_by(board_id=board_id, parent_id=None).first_or_404()
    user = User.query.get_or_404(session["user_id"])
    if parent_post.category == FAQ_CATEGORY:
        return redirect(url_for("service.faq_detail", board_id=board_id))

    if parent_post.category != "커뮤니티" and user.role not in ("ADMIN", "MANAGER"):
        flash("문의 답변은 담당자 또는 관리자만 작성할 수 있습니다.", "danger")
        return redirect(url_for("service.faq_detail", board_id=board_id))

    content = (request.form.get("reply_content") or "").strip()
    if not content:
        flash("답변 내용을 입력해 주세요.", "warning")
        return redirect(url_for("service.faq_detail", board_id=board_id))

    db.session.add(CommunityBoard(
        parent_id=parent_post.board_id,
        category=parent_post.category,
        title=None,
        content=content,
        writer_id=user.user_id,
        writer_display=user.display_name or user.full_name,
        is_anonymous="N",
    ))
    db.session.commit()
    return redirect(url_for("service.faq_detail", board_id=board_id))


@service_bp.route("/faq/delete/<int:board_id>", methods=["POST"])
@login_required
def faq_delete(board_id):
    item = CommunityBoard.query.get_or_404(board_id)
    if item.writer_id != session["user_id"] and session.get("role") != "ADMIN":
        flash("삭제 권한이 없습니다.", "danger")
        return redirect(url_for("service.faq_board"))

    if item.parent_id is not None:
        pid = item.parent_id
        db.session.delete(item)
        db.session.commit()
        return redirect(url_for("service.faq_detail", board_id=pid))

    tab = "faq" if item.category == FAQ_CATEGORY else "qna"
    CommunityBoard.query.filter_by(parent_id=item.board_id).delete()
    db.session.delete(item)
    db.session.commit()
    return redirect(url_for("service.faq_board", tab=tab))


# =====================================================================
# 8. 구버전 URL 호환 리다이렉트
# =====================================================================
@service_bp.route("/vision")
@login_required
def vision_page():
    return redirect(url_for("vision.index"))


@service_bp.route("/erp", methods=["GET"])
@login_required
def erp_board_page():
    return redirect(url_for("service.workspace_page"))


@service_bp.route("/yards", methods=["GET"])
@login_required
def yards_page():
    return redirect(url_for("vision.index"))


@service_bp.route("/history", methods=["GET"])
@login_required
def history_page():
    return redirect(url_for("service.work_status_page"))
