# app.py
# SmartEval AI — Minimal, robust implementation for SASES (alignment + auto-evaluation)
# Run: streamlit run app.py

import streamlit as st
from PIL import Image, ImageDraw
import io, os, json, re, math, unicodedata, difflib, time
import numpy as np
import cv2
import fitz  # pymupdf

# ---------------- Page config ----------------
st.set_page_config(layout="wide", page_title="SmartEval AI — SASES")

# ------------------ THEME + STYLES (Dark purple futuristic) ------------------
# Paste this directly after st.set_page_config(...)
THEME_CSS = r"""
<style>
/* Font stack - prefers Inter (if installed) then fallbacks */
:root{
  --bg:#0b0b0f;
  --card:#0f0f16;
  --muted:#9aa3b2;
  --accent1: linear-gradient(135deg, rgba(133,90,255,0.95), rgba(102,45,255,0.85));
  --purple:#7C4DFF;
  --glass: rgba(255,255,255,0.03);
  --glass-strong: rgba(255,255,255,0.06);
  --glow: rgba(124,77,255,0.18);
  --success: #33d17a;
}

/* Base background & main text */
body {
  background: var(--bg) !important;
  color: #e6eef8 !important;
  font-family: Inter, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
}

/* Streamlit header/footer removal tweaks */
.css-1v0mbdj { background: transparent; } /* main block */
.css-1d391kg { background: transparent; } /* sidebar area */

/* Cards */
.card {
  background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
  border-radius: 12px;
  padding: 18px;
  box-shadow: 0 6px 28px rgba(0,0,0,0.6), 0 1px 0 rgba(255,255,255,0.02) inset;
  border: 1px solid rgba(255,255,255,0.03);
  backdrop-filter: blur(8px);
}

/* Header */
.app-header {
  display:flex;
  align-items:center;
  gap:16px;
  padding:18px;
  border-radius:12px;
  margin-bottom:14px;
  background: linear-gradient(90deg, rgba(124,77,255,0.12), rgba(83,45,255,0.06));
  box-shadow: 0 8px 30px rgba(124,77,255,0.08);
}

.app-logo {
  width:68px;
  height:68px;
  border-radius:14px;
  display:flex;
  align-items:center;
  justify-content:center;
  font-size:34px;
  background: linear-gradient(135deg, rgba(133,90,255,0.95), rgba(102,45,255,0.85));
  color:white;
  box-shadow: 0 6px 18px rgba(124,77,255,0.18);
  flex-shrink:0;
}

.app-title {
  font-size:20px;
  font-weight:700;
  margin:0;
  color:#ffffff;
  letter-spacing:0.2px;
}

.app-sub {
  color:var(--muted);
  margin-top:4px;
  font-size:13px;
}

/* Sidebar accent */
[data-testid="stSidebar"] .css-1d391kg {
  background: linear-gradient(180deg, rgba(12,10,18,0.9), rgba(6,6,10,0.88));
  border-right: 1px solid rgba(255,255,255,0.03);
}

/* Buttons (primary look) */
.stButton>button {
  background: linear-gradient(90deg, #8f5bff, #6a33ff) !important;
  color: #fff !important;
  border: none !important;
  padding: 8px 14px !important;
  border-radius: 8px !important;
  box-shadow: 0 6px 18px rgba(106,51,255,0.18) !important;
}

/* File uploader box custom */
.stFileUploader > div {
  border-radius: 10px;
  border: 1px dashed rgba(255,255,255,0.06);
  background: linear-gradient(180deg, rgba(255,255,255,0.01), rgba(255,255,255,0.005));
  padding:10px;
}

/* Small badges */
.badge {
  display:inline-block;
  padding:6px 10px;
  font-size:12px;
  border-radius:999px;
  background: rgba(124,77,255,0.12);
  color: #dfe7ff;
  border: 1px solid rgba(124,77,255,0.12);
  margin-right:6px;
}

/* Footer */
.app-footer {
  margin-top:18px;
  padding:10px;
  color:var(--muted);
  font-size:13px;
  text-align:center;
}

/* ROI overlay text */
.roi-label {
  background: rgba(0,0,0,0.5);
  color: #fff;
  padding:2px 6px;
  border-radius:6px;
  font-size:12px;
}

/* small responsive tweaks */
@media (max-width: 760px){
  .app-title { font-size:18px; }
  .app-logo { width:56px; height:56px; font-size:28px; }
}
</style>
"""

# inject the CSS
st.markdown(THEME_CSS, unsafe_allow_html=True)

# ------------------ Header + helper UI functions ------------------
def render_header():
    header_html = f"""
    <div class="app-header card">
      <div class="app-logo">💜</div>
      <div>
        <div class="app-title">SmartEval AI</div>
        <div class="app-sub">Offline Smart Answer Sheet Alignment & Auto-Evaluation — Dark mode</div>
        <div style="margin-top:8px;">
          <span class="badge">Offline</span>
          <span class="badge">Open-source</span>
          <span class="badge">Multi-page</span>
        </div>
      </div>
      <div style="margin-left:auto; text-align:right;">
        <div style="font-size:12px; color:var(--muted)">Status</div>
        <div style="margin-top:6px; font-weight:700; color:var(--success)">Ready</div>
      </div>
    </div>
    """
    st.markdown(header_html, unsafe_allow_html=True)

def ui_frame(title=None, subtitle=None):
    """Wrap following content into a card visual separator (call before content)."""
    if title:
        st.markdown(f"<div class='card'><h3 style='margin:0 0 6px 0'>{title}</h3><div style='color:var(--muted); margin-bottom:10px'>{subtitle or ''}</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='card' style='padding:12px'>", unsafe_allow_html=True)

def ui_frame_close():
    st.markdown("</div>", unsafe_allow_html=True)

def section_card(title, subtitle=None):
    ui_frame(title, subtitle)
    # caller should put content after calling this

# render header
render_header()

# ---------------- Optional OCR library (graceful fallback) ----------------
OCR_AVAILABLE = False
try:
    from paddleocr import PaddleOCR
    ocr_en = PaddleOCR(use_angle_cls=True, lang='en')
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False

# ---------------- Utilities ----------------
def pil_to_cv2(pil: Image.Image):
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def cv2_to_pil(img_cv):
    return Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

def resize_max(img_cv, max_dim=2000):
    h, w = img_cv.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        img_cv = cv2.resize(img_cv, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img_cv

# ---------------- Alignment helpers ----------------
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def detect_page_contour_and_warp(img_cv, dst_size=None):
    """Detect largest 4-point contour and warp to rectangle. If dst_size provided (w,h), resize result."""
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_cv, None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for c in contours[:5]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4,2)
            rect = order_points(pts)
            (tl, tr, br, bl) = rect
            widthA = np.linalg.norm(br - bl)
            widthB = np.linalg.norm(tr - tl)
            maxWidth = max(int(widthA), int(widthB))
            heightA = np.linalg.norm(tr - br)
            heightB = np.linalg.norm(tl - bl)
            maxHeight = max(int(heightA), int(heightB))
            dst = np.array([[0,0],[maxWidth-1,0],[maxWidth-1,maxHeight-1],[0,maxHeight-1]], dtype="float32")
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(img_cv, M, (maxWidth, maxHeight))
            if dst_size is not None:
                w_dst, h_dst = dst_size
                warped = cv2.resize(warped, (w_dst, h_dst), interpolation=cv2.INTER_LINEAR)
            return warped, M
    return img_cv, None

def estimate_skew_angle(gray):
    """Estimate rotation angle in degrees using Hough line angles (robust)."""
    try:
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        edges = cv2.Canny(blur, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=min(gray.shape)//4, maxLineGap=20)
        if lines is None:
            return 0.0
        angles = []
        for l in lines:
            x1,y1,x2,y2 = l[0]
            ang = math.degrees(math.atan2((y2-y1),(x2-x1)))
            if ang > 90: ang -= 180
            if ang < -90: ang += 180
            angles.append(ang)
        if not angles:
            return 0.0
        return float(np.median(angles))
    except Exception:
        return 0.0

def rotate_image(img_cv, angle_deg):
    (h,w) = img_cv.shape[:2]
    center = (w//2, h//2)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    rotated = cv2.warpAffine(img_cv, M, (w,h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def compute_orb_homography(template_gray, scanned_gray, max_features=2000, lowe_ratio=0.75):
    """Return H (template -> scanned) and match info; None if not enough matches."""
    orb = cv2.ORB_create(nfeatures=max_features)
    kp1, des1 = orb.detectAndCompute(template_gray, None)
    kp2, des2 = orb.detectAndCompute(scanned_gray, None)
    info = {"kp_template": len(kp1) if kp1 is not None else 0, "kp_scanned": len(kp2) if kp2 is not None else 0, "good_matches":0, "inliers":0, "inlier_ratio":0.0}
    if des1 is None or des2 is None or len(des1) < 8 or len(des2) < 8:
        return None, info
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)
    good = []
    for m_n in matches:
        if len(m_n) != 2:
            continue
        m,n = m_n
        if m.distance < lowe_ratio * n.distance:
            good.append(m)
    info["good_matches"] = len(good)
    if len(good) < 8:
        return None, info
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None or mask is None:
        return None, info
    inliers = int(mask.sum())
    info["inliers"] = inliers
    info["inlier_ratio"] = float(inliers) / max(1, len(good))
    return H, info

def homography_to_rotation(H):
    """Approximate rotation (degrees) from homography upper-left 2x2."""
    if H is None:
        return 0.0
    a = H[0,0]; b = H[0,1]; c = H[1,0]; d = H[1,1]
    # Use angle from first column
    angle = math.degrees(math.atan2(c, a))
    return float(angle)

# ---------------- OCR (optional) ----------------
def ocr_image(img_cv):
    """Return list of (text, (x1,y1,x2,y2)), joined text, avg_conf, lang."""
    if not OCR_AVAILABLE:
        return [], "", 0.0, "none"
    try:
        res = ocr_en.ocr(img_cv, cls=True)
        lines=[]; confs=[]
        for r in res:
            box = r[0]; txt = r[1][0] if len(r)>1 else ""; conf = float(r[1][1]) if len(r)>1 else 0.0
            x1 = int(min([p[0] for p in box])); y1 = int(min([p[1] for p in box]))
            x2 = int(max([p[0] for p in box])); y2 = int(max([p[1] for p in box]))
            lines.append((txt, (x1,y1,x2,y2))); confs.append(conf)
        avg = sum(confs)/len(confs) if confs else 0.0
        joined = "\n".join([t for t,_ in lines])
        return lines, joined, avg, "en"
    except Exception:
        return [], "", 0.0, "error"

# ---------------- Segmentation: gap method ----------------
def detect_regions_gap(img_cv, min_area=1200):
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    _,th = cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(30,6))
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regs=[]
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        if w*h < min_area: continue
        pad_x = max(4, int(0.02*w)); pad_y = max(2, int(0.02*h))
        x0=max(0,x-pad_x); y0=max(0,y-pad_y); x1=min(img_cv.shape[1], x+w+pad_x); y1=min(img_cv.shape[0], y+h+pad_y)
        regs.append({"box":(x0,y0,x1-x0,y1-y0), "roi": img_cv[y0:y1, x0:x1]})
    regs = sorted(regs, key=lambda r: r['box'][1])
    return regs

# ---------------- Normalization & scoring ----------------
def normalize_text(text):
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text).strip().lower()
    res=[]
    for ch in t:
        if ch.isalnum():
            res.append(ch)
        else:
            res.append(" ")
    s = " ".join("".join(res).split())
    return s

def fuzzy_ratio(a,b):
    if not a and not b: return 1.0
    if not a or not b: return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()

def short_answer_score(student_text, model_entry, max_marks=2, thresholds=(0.92,0.75)):
    s = normalize_text(student_text)
    candidates = []
    if isinstance(model_entry, str):
        candidates=[model_entry]
    elif isinstance(model_entry, list):
        candidates = model_entry
    elif isinstance(model_entry, dict):
        candidates = model_entry.get("answers", [])
    best_sim=-1.0; best_ans=None
    for cand in candidates:
        cn = normalize_text(cand)
        sim = fuzzy_ratio(s, cn)
        if sim > best_sim:
            best_sim = sim; best_ans = cand
        if sim >= thresholds[0]:
            break
    if best_sim >= thresholds[0]:
        marks = float(max_marks); reason = "exact/synonym"
    elif best_sim >= thresholds[1]:
        marks = round(max_marks * 0.5, 2); reason = "partial-fuzzy"
    else:
        marks = 0.0; reason = "mismatch"
    return {"marks": marks, "best_match": best_ans, "sim": round(best_sim,3), "reason": reason}

# ---------------- Model answers load/save ----------------
def save_model_answers(model_answers, path="model_answers.json"):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(model_answers, f, ensure_ascii=False, indent=2)
        return True, None
    except Exception as e:
        return False, str(e)

def load_model_answers(path="model_answers.json"):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

# ---------------- UI - Title ----------------
st.markdown("""
<div class="card" style="display:flex;align-items:center;gap:14px;padding:12px">
  <div style="width:64px;height:64px;border-radius:12px;background:linear-gradient(135deg,#8f5bff,#6a33ff);display:flex;align-items:center;justify-content:center;font-size:30px">🤖</div>
  <div style="line-height:1">
    <div style="font-size:20px;font-weight:700;color:#fff">SmartEval AI</div>
    <div style="color:var(--muted);font-size:13px">Offline Smart Answer Sheet Alignment & Auto-Evaluation — Dark mode</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ---------------- Teacher section ----------------
with st.expander("📘 Teacher Section — Upload Answer Key (JSON / PDF / Image)", expanded=False):
    st.markdown("<div style='margin-bottom:8px;color:var(--muted)'>Upload the official answer key (JSON, PDF, Image). We auto-extract QIDs or accept JSON model_answers.json directly.</div>", unsafe_allow_html=True)
    # Then keep the rest of your existing uploader logic inside the expander unchanged.

    template_file = st.file_uploader("Upload Template (PDF/JPG/PNG)", type=["pdf","jpg","jpeg","png"], key="template")
    TEMPLATE_CV = None
    if template_file is not None:
        try:
            fname = template_file.name.lower()
            fb = template_file.read()
            if fname.endswith(".pdf"):
                doc = fitz.open(stream=fb, filetype="pdf")
                page0 = doc.load_page(0)
                pix = page0.get_pixmap(dpi=300)
                pil = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            else:
                pil = Image.open(io.BytesIO(fb)).convert("RGB")
            TEMPLATE_CV = pil_to_cv2(pil)
            st.success("Template loaded. Preview:")
            st.image(pil, use_column_width=True)
        except Exception as e:
            st.error("Template load failed: " + str(e))
    # Answer key upload
    ak_file = st.file_uploader("Upload Answer Key (JSON preferred) or (PDF/Image for OCR)", type=["json","pdf","jpg","jpeg","png"], key="ak")
    MODEL_ANSWERS = load_model_answers()
    if ak_file is not None:
        try:
            name = ak_file.name.lower()
            fb = ak_file.read()
            if name.endswith(".json"):
                loaded = json.loads(fb.decode("utf-8"))
                MODEL_ANSWERS = loaded
                ok,err = save_model_answers(MODEL_ANSWERS)
                if ok:
                    st.success("Answer key JSON loaded and saved.")
                else:
                    st.warning("Loaded to memory but failed to save: " + str(err))
            else:
                # OCR-based extract attempt
                extracted = {}
                if name.endswith(".pdf"):
                    doc = fitz.open(stream=fb, filetype="pdf")
                    text_all = ""
                    for p in doc:
                        text_all += p.get_text("text") + "\n"
                else:
                    img = Image.open(io.BytesIO(fb)).convert("RGB")
                    if OCR_AVAILABLE:
                        _, joined, _, _ = ocr_image(pil_to_cv2(img))
                        text_all = joined
                    else:
                        text_all = ""
                        st.warning("PaddleOCR not available: cannot auto-extract from images. Upload JSON for reliable key.")
                # parse simple Qn patterns
                for line in text_all.split("\n"):
                    m = re.match(r"(?:Q\s*\.?\s*(\d+)|(\d+))\s*[:\-\)]\s*(.+)", line.strip(), re.IGNORECASE)
                    if m:
                        num = m.group(1) or m.group(2)
                        ans = m.group(3).strip()
                        qid = f"Q{num}"
                        extracted[qid] = {"max_marks":2, "answers":[ans]}
                if extracted:
                    MODEL_ANSWERS = extracted
                    ok,err = save_model_answers(MODEL_ANSWERS)
                    if ok:
                        st.success(f"Extracted {len(extracted)} answers and saved model_answers.json")
                    else:
                        st.warning("Extraction succeeded but save failed: " + str(err))
                else:
                    st.warning("No answer keys extracted. Use JSON for deterministic results.")
        except Exception as e:
            st.error("Answer key load failed: " + str(e))
    if MODEL_ANSWERS:
        st.write("Preview (first 15 entries):")
        st.json(dict(list(MODEL_ANSWERS.items())[:15]))
    else:
        st.info("No model_answers loaded. Upload JSON or create model_answers.json file.")

# ---------------- Student upload ----------------
st.markdown("---")
with st.expander("📄 Student Section — Upload Scanned Answer Sheets", expanded=True):
    st.markdown("<div style='margin-bottom:8px;color:var(--muted)'>Upload scanned answer sheets (PDF multipage recommended). Use the left panel for settings and teacher uploads.</div>", unsafe_allow_html=True)
    # keep existing uploader inputs below (do not delete)

if 'TEMPLATE_CV' in locals() and TEMPLATE_CV is not None:
    pass
else:
    st.warning("Please upload template in Teacher section first to enable alignment.")
    st.stop()

student_pdf = st.file_uploader("Upload student PDF (multi-page)", type=["pdf"], accept_multiple_files=False, key="student_pdf")
student_imgs = st.file_uploader("Upload student images (optional)", type=["png","jpg","jpeg"], accept_multiple_files=True, key="student_imgs")

if (student_pdf is None) and (student_imgs is None):
    st.info("Upload student PDF or images to proceed.")
    st.stop()

# Sidebar settings for thresholds (small and necessary)
st.sidebar.header("Settings")
max_orb = st.sidebar.slider("Max ORB features", 200, 4000, 1200, step=100)
lowe_ratio = st.sidebar.slider("Lowe ratio (match filtering)", 0.6, 0.9, 0.75, step=0.01)
min_inlier_ratio = st.sidebar.slider("Min inlier ratio to accept homography", 0.05, 0.5, 0.18, step=0.01)
min_region_area = st.sidebar.slider("Min region area px^2 (gap method)", 400, 5000, 1200, step=100)

# load pages
pages_pil = []
if student_pdf:
    try:
        fb = student_pdf.read()
        doc = fitz.open(stream=fb, filetype="pdf")
        for pno in range(len(doc)):
            pix = doc.load_page(pno).get_pixmap(dpi=300)
            pil = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            pages_pil.append(pil)
        st.success(f"Loaded {len(pages_pil)} pages from student PDF.")
    except Exception as e:
        st.error("Failed to read student PDF: " + str(e))
        st.stop()

if student_imgs:
    for f in student_imgs:
        try:
            img = Image.open(io.BytesIO(f.read())).convert("RGB")
            pages_pil.append(img)
        except Exception as e:
            st.warning("Failed to load one student image: " + str(e))

if not pages_pil:
    st.error("No student pages loaded.")
    st.stop()

# Prepare template (first page)
template_cv = resize_max(TEMPLATE_CV.copy(), max_dim=2000)
template_gray = cv2.cvtColor(template_cv, cv2.COLOR_BGR2GRAY)
tpl_h, tpl_w = template_gray.shape

# Process pages
results = []
for idx, pil in enumerate(pages_pil):
    page_no = idx + 1
    st.info(f"Processing page {page_no} ...")
    scanned_cv = pil_to_cv2(pil)
    scanned_cv = resize_max(scanned_cv, max_dim=2000)
    scanned_gray = cv2.cvtColor(scanned_cv, cv2.COLOR_BGR2GRAY)

    # Try homography (template -> scanned)
    H, match_info = compute_orb_homography(template_gray, scanned_gray, max_features=max_orb, lowe_ratio=lowe_ratio)
    used_method = None
    alignment_score = 0.0
    rotation_deg = 0.0
    aligned_cv = None
    homography_matrix = None

    if H is not None and match_info.get("inlier_ratio", 0.0) >= min_inlier_ratio:
        # warp scanned to template space: need inverse homography (scanned -> template) -> use inverse(H)
        try:
            H_inv = np.linalg.inv(H)
            aligned_cv = cv2.warpPerspective(scanned_cv, H_inv, (tpl_w, tpl_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
            used_method = "homography"
            alignment_score = float(match_info.get("inlier_ratio", 0.0))
            rotation_deg = homography_to_rotation(H)
            homography_matrix = H.tolist()
        except Exception:
            aligned_cv = None

    # Fallback 1: page contour warp (perspective correction)
    if aligned_cv is None:
        warped, M = detect_page_contour_and_warp(scanned_cv, dst_size=(tpl_w, tpl_h))
        if warped is not None:
            aligned_cv = warped
            used_method = "contour_warp"
            homography_matrix = M.tolist() if M is not None else None
            # compute rough alignment score via edges correlation
            try:
                t_e = cv2.resize(cv2.Canny(template_gray,50,150), (200,200))
                a_e = cv2.resize(cv2.Canny(cv2.cvtColor(aligned_cv, cv2.COLOR_BGR2GRAY),50,150), (200,200))
                corr = float((t_e.astype(float)*a_e.astype(float)).sum())
                denom = float((t_e.astype(float)**2).sum())+1e-8
                alignment_score = min(1.0, corr / denom)
            except Exception:
                alignment_score = 0.0
            rotation_deg = estimate_skew_angle(cv2.cvtColor(aligned_cv, cv2.COLOR_BGR2GRAY))
        else:
            # Fallback 2: deskew only
            angle = estimate_skew_angle(scanned_gray)
            aligned_cv = rotate_image(scanned_cv, -angle)
            used_method = "deskew-only"
            alignment_score = 0.0
            rotation_deg = angle

    # Whole-page OCR for anchor
    if OCR_AVAILABLE:
        page_lines, page_text, page_conf, lang = ocr_image(aligned_cv)
    else:
        page_lines, page_text, page_conf, lang = [], "", 0.0, "none"

    # ROI detection (gap method)
    regions = detect_regions_gap(aligned_cv, min_area=min_region_area)
    # If no regions detected, fallback to splitting into logical rows (N=8)
    if not regions:
        h,w = aligned_cv.shape[:2]
        N = 8
        for i in range(N):
            y0 = int((i/N)*h)
            y1 = int(((i+1)/N)*h)
            roi = aligned_cv[y0:y1, 0:w]
            regions.append({"box":(0,y0,w,y1-y0), "roi":roi})

    # OCR each ROI and auto-evaluate using MODEL_ANSWERS
    MODEL_ANSWERS = load_model_answers()
    page_result_regions = []
    q_counter = 1
    for r in regions:
        x,y,wbox,hbox = r["box"]
        roi = r["roi"]
        # preprocess ROI for OCR
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        try:
            sharp = cv2.filter2D(gray_roi, -1, np.array([[0,-1,0],[-1,5,-1],[0,-1,0]]))
        except Exception:
            sharp = gray_roi
        try:
            th = cv2.adaptiveThreshold(sharp,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,25,10)
            ocr_in = cv2.cvtColor(cv2.resize(th, (min(2000, max(200, th.shape[1]*2)), min(2000, max(200, th.shape[0]*2)))), cv2.COLOR_GRAY2BGR)
        except Exception:
            ocr_in = roi
        if OCR_AVAILABLE:
            lines_roi, joined_roi, conf_roi, lang_roi = ocr_image(ocr_in)
        else:
            lines_roi, joined_roi, conf_roi, lang_roi = [], "", 0.0, "none"

        qid = f"Q{q_counter}"
        q_counter += 1
        model_entry = MODEL_ANSWERS.get(qid)
        if model_entry:
            ga = short_answer_score(joined_roi, model_entry, max_marks=model_entry.get("max_marks",2), thresholds=(0.92,0.75))
            auto_marks = ga["marks"]
            auto_sim = ga["sim"]
            auto_reason = ga["reason"]
            best = ga["best_match"]
        else:
            auto_marks = None; auto_sim = None; auto_reason = "no-key"; best = None

        page_result_regions.append({
            "qid": qid,
            "box": (int(x),int(y),int(wbox),int(hbox)),
            "roi": roi,
            "ocr_text": joined_roi,
            "ocr_conf": float(conf_roi),
            "auto_marks": auto_marks,
            "auto_sim": auto_sim,
            "auto_reason": auto_reason,
            "best_match": best
        })

    # store results
    # small preview images for UI
    try:
        before_small = cv2.resize(scanned_cv.copy(), (600, int(600*scanned_cv.shape[0]/scanned_cv.shape[1])))
    except Exception:
        before_small = scanned_cv.copy()
    try:
        after_small = cv2.resize(aligned_cv.copy(), (600, int(600*aligned_cv.shape[0]/aligned_cv.shape[1])))
    except Exception:
        after_small = aligned_cv.copy()

    results.append({
        "page_index": page_no,
        "method": used_method,
        "alignment_score": float(alignment_score),
        "rotation_deg": float(rotation_deg),
        "homography": homography_matrix,
        "before_preview": before_small,
        "after_preview": after_small,
        "regions": page_result_regions,
        "page_text": page_text,
        "page_conf": page_conf
    })

st.success("Processing complete. Review results below.")

# ---------------- Display results and finalize ----------------
st.markdown("""
<div class="card" style="padding:10px;margin-top:10px">
  <h3 style="margin:0 0 6px 0">📊 Review & Finalize</h3>
  <div style="color:var(--muted);font-size:13px">Edit OCR text, override marks if needed, then export annotated PDF.</div>
</div>
""", unsafe_allow_html=True)

for page in results:
    st.markdown("---")
    st.subheader(f"Page {page['page_index']} — method: {page['method']} | alignment score: {round(page['alignment_score'],4)} | rotation: {round(page['rotation_deg'],2)}°")
    cols = st.columns([1,1])
    cols[0].image(cv2_to_pil(page['before_preview']), caption="Before (scanned)", use_column_width=True)
    cols[1].image(cv2_to_pil(page['after_preview']), caption="After (aligned)", use_column_width=True)
    st.write("Page OCR conf:", page.get("page_conf", 0.0))
    st.write("Detected ROIs:", len(page["regions"]))
    for r in page["regions"]:
        st.markdown(f"{r['qid']}** — box: {r['box']} — OCR conf: {r['ocr_conf']}")
        c1,c2 = st.columns([1,2])
        c1.image(cv2_to_pil(r["roi"]), use_column_width=True)
        txt_key = f"{r['qid']}text{page['page_index']}"
        new_text = c2.text_area("OCR text (edit)", value=r["ocr_text"], height=100, key=txt_key)
        # recompute scoring live for edited text
        model = load_model_answers().get(r["qid"])
        if model:
            ga = short_answer_score(new_text, model, max_marks=model.get("max_marks",2), thresholds=(0.92,0.75))
            marks_calc = ga["marks"]; sim_calc = ga["sim"]; reason_calc = ga["reason"]; best = ga["best_match"]
        else:
            marks_calc = None; sim_calc = None; reason_calc = "no-key"; best = None
        st.markdown("*Auto-evaluation*")
        if marks_calc is not None:
            st.write(f"- *Marks:* {marks_calc}/{model.get('max_marks',2)}")
            st.write(f"- *Reason:* {reason_calc}")
            st.write(f"- *Confidence (similarity):* {sim_calc}")
            st.write(f"- *Suggested ideal answer:* {best if best else 'N/A'}")
        else:
            st.write("- *No model answer available for this QID*")
        manual_marks = c2.number_input("Manual marks (override)", min_value=0.0, max_value=100.0, value=marks_calc if marks_calc is not None else 0.0, step=0.5, key=f"man_{r['qid']}_{page['page_index']}")
        accept = c2.checkbox("Accept final marks (check)", value=False, key=f"acc_{r['qid']}_{page['page_index']}")
        final_marks = float(manual_marks) if accept else (marks_calc if marks_calc is not None else 0.0)
        c2.markdown(f"### Final marks (current): *{final_marks}*")

# ---------------- Export annotated PDF & JSON ----------------
if st.button("Export final annotated PDF & JSON report"):
    try:
        out_doc = fitz.open()
        report = {"generated_at": time.asctime(), "pages": []}
        for page in results:
            pil_img = cv2_to_pil(page["after_preview"])
            # to full-size aligned image we didn't store; but we can re-generate at template size if needed;
            # for annotation we use the preview resized to its original preview size.
            w,h = pil_img.size
            img_bytes = io.BytesIO(); pil_img.save(img_bytes, format="PNG"); img_bytes.seek(0)
            pg = out_doc.new_page(width=w, height=h)
            img = fitz.Pixmap(fitz.open(stream=img_bytes.getvalue(), filetype="png"))
            pg.insert_image(pg.rect, pixmap=img)
            page_report = {"page_index": page["page_index"], "method": page["method"], "alignment_score": page["alignment_score"], "rotation_deg": page["rotation_deg"], "regions": []}
            for r in page["regions"]:
                x,y,wbox,hbox = r["box"]
                rect = fitz.Rect(x,y,x+wbox,y+hbox)
                pg.draw_rect(rect, color=(1,0,0), width=1)
                model = load_model_answers().get(r["qid"])
                if model:
                    ga = short_answer_score(r["ocr_text"], model, max_marks=model.get("max_marks",2), thresholds=(0.92,0.75))
                    marks_disp = ga["marks"]; reason = ga["reason"]; sim = ga["sim"]
                else:
                    marks_disp = "-"; reason = "no-key"; sim = 0.0
                txt = f"{r['qid']} | marks:{marks_disp} | sim:{sim} | {reason}"
                pg.insert_text((x+3,y+3), txt, fontsize=9, color=(0,0,0))
                page_report["regions"].append({"qid": r["qid"], "box": r["box"], "ocr_text": r["ocr_text"], "marks": marks_disp, "sim": sim, "reason": reason})
            report["pages"].append(page_report)
        pdf_out = "smarteval_annotated.pdf"
        out_doc.save(pdf_out)
        json_out = "smarteval_report.json"
        with open(json_out, "w", encoding="utf-8") as jf:
            json.dump(report, jf, ensure_ascii=False, indent=2)
        with open(pdf_out, "rb") as f:
            st.download_button("Download annotated PDF", f.read(), file_name=pdf_out, mime="application/pdf")
        with open(json_out, "rb") as f:
            st.download_button("Download JSON report", f.read(), file_name=json_out, mime="application/json")
        st.success("Exported annotated PDF and JSON report.")
    except Exception as e:
        st.error("Export failed: " + str(e))

st.info("Done. Use high-quality (>=300 DPI) scans and an accurate template for best alignment. If PaddleOCR is installed, OCR becomes automatic; otherwise edit OCR text fields manually before final export.")