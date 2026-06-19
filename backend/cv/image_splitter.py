"""
image_splitter.py
-----------------
Stage 1 — CV Image Splitter
Detects face region and full-body region from a single uploaded image.
Returns cropped PIL images + metadata for downstream VLM processing.

COMPATIBILITY: Works with ALL mediapipe versions (0.9.x AND 0.10.x+)
Strategy:
  Face → OpenCV Haar Cascade (primary, always works, no mediapipe needed)
  Body → MediaPipe Pose OLD API → MediaPipe Pose NEW API → Heuristic fallback

Dependencies:
    pip install opencv-python-headless mediapipe numpy Pillow
"""

import cv2
import numpy as np
from PIL import Image
from dataclasses import dataclass, field
from typing import Optional
import io
import base64
import logging
import os

# YOLO imports
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# MediaPipe version detection
# ─────────────────────────────────────────────

def _get_mp_version() -> tuple:
    try:
        import mediapipe as mp
        parts = mp.__version__.split(".")
        return (int(parts[0]), int(parts[1]))
    except Exception:
        return (0, 0)

MP_MAJOR, MP_MINOR = _get_mp_version()
MP_NEW_API = (MP_MAJOR, MP_MINOR) >= (0, 10)
logger.info(f"MediaPipe {MP_MAJOR}.{MP_MINOR} detected — {'NEW Tasks API' if MP_NEW_API else 'Legacy solutions API'}")


# ─────────────────────────────────────────────
# YOLO Model Configuration
# ─────────────────────────────────────────────
_YOLO_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models", "yolov8s-seg.pt"
)
# Fallback: auto-download if not in models folder
_YOLO_MODEL_NAME = "yolov8s-seg.pt"
_PERSON_CLASS_ID = 0   # COCO class 0 = person


# ─────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────

@dataclass
class BoundingBox:
    x: int
    y: int
    w: int
    h: int
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h, "confidence": self.confidence}


@dataclass
class SplitResult:
    success: bool
    face_crop: Optional[Image.Image] = None
    body_crop: Optional[Image.Image] = None
    face_bbox: Optional[BoundingBox] = None
    body_bbox: Optional[BoundingBox] = None
    original_size: tuple = (0, 0)
    warnings: list = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "original_size": self.original_size,
            "face_bbox": self.face_bbox.to_dict() if self.face_bbox else None,
            "body_bbox": self.body_bbox.to_dict() if self.body_bbox else None,
            "warnings": self.warnings,
            "error": self.error,
        }

    def face_as_base64(self) -> Optional[str]:
        return _pil_to_base64(self.face_crop)

    def body_as_base64(self) -> Optional[str]:
        return _pil_to_base64(self.body_crop)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _pil_to_base64(img: Optional[Image.Image]) -> Optional[str]:
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _load_image(source) -> np.ndarray:
    """Accept file path, bytes, PIL Image, or numpy array. Returns BGR ndarray."""
    if isinstance(source, np.ndarray):
        return source
    if isinstance(source, Image.Image):
        source = _fix_exif_rotation_pil(source)
        return cv2.cvtColor(np.array(source.convert("RGB")), cv2.COLOR_RGB2BGR)
    if isinstance(source, (bytes, bytearray)):
        arr = np.frombuffer(source, np.uint8)
        raw_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return _fix_exif_rotation_bytes(bytes(source), raw_bgr)
    if isinstance(source, str):
        try:
            from PIL import Image as PILImage
            pil = PILImage.open(source)
            pil = _fix_exif_rotation_pil(pil)
            rgb = np.array(pil.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            img = cv2.imread(source)
            if img is None:
                raise FileNotFoundError(f"Cannot read image: {source}")
            return img
    raise TypeError(f"Unsupported image source type: {type(source)}")


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _fix_exif_rotation_pil(pil_img):
    """Correct image rotation using EXIF orientation data."""
    try:
        from PIL import ImageOps
        return ImageOps.exif_transpose(pil_img)
    except Exception as e:
        logger.warning(f"EXIF transpose skipped: {e}")
        return pil_img


def _fix_exif_rotation_bytes(raw_bytes: bytes, fallback: np.ndarray) -> np.ndarray:
    """Fix EXIF rotation from raw bytes. Returns corrected BGR array."""
    try:
        from PIL import Image as PILImage
        import io
        pil = PILImage.open(io.BytesIO(raw_bytes))
        pil = _fix_exif_rotation_pil(pil)
        rgb = np.array(pil.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as e:
        logger.warning(f"EXIF byte fix failed: {e}")
        return fallback


def _expand_bbox(x, y, w, h, pad_x: float, pad_y: float, img_w: int, img_h: int):
    """Expand bounding box by padding ratio, clamped to image bounds."""
    nx  = max(0, int(x - w * pad_x))
    ny  = max(0, int(y - h * pad_y))
    nx2 = min(img_w, int(x + w + w * pad_x))
    ny2 = min(img_h, int(y + h + h * pad_y))
    return nx, ny, nx2 - nx, ny2 - ny


def _is_valid_face_position(bbox, img_h: int) -> bool:
    """Verify face is in top 70% of image. Rejects wrong detections."""
    face_center_y = bbox.y + bbox.h / 2
    valid = face_center_y < (img_h * 0.70)
    if not valid:
        logger.warning(
            f"Face center at y={face_center_y:.0f} "
            f"(image height={img_h}) — rejected as likely non-face"
        )
    return valid


# ─────────────────────────────────────────────
# Face Detector — OpenCV only (NO mediapipe dependency)
# PRIMARY  : Haar Cascade (always available in OpenCV)
# ─────────────────────────────────────────────

class YOLOBodyExtractor:
    """
    Primary body + face extractor using YOLOv8 segmentation.
    
    Pipeline:
      1. YOLO detects person → pixel-level segmentation mask
      2. Body = image pixels inside mask on white background
      3. Face = Haar cascade inside person bounding box only
      4. Body without face = body with face region blanked
    
    Usage:
        extractor = YOLOBodyExtractor()
        result = extractor.extract(bgr_image)
        # result['face_bgr']      → face crop (BGR numpy)
        # result['body_bgr']      → full body on white bg (BGR numpy)
        # result['body_no_face']  → body without face (BGR numpy)
        # result['face_bbox']     → BoundingBox in original coords
        # result['body_bbox']     → BoundingBox in original coords
        # result['person_found']  → bool
        # result['face_found']    → bool
    """
    
    def __init__(self):
        self._model = None
        self._face_cascade = None
        self._model_loaded = False
        self._load_model()
        self._load_cascade()
    
    def _load_model(self):
        """Load YOLO model — auto-download if needed."""
        try:
            model_path = _YOLO_MODEL_PATH
            if not os.path.exists(model_path):
                logger.info(
                    "yolov8s-seg.pt not found locally — "
                    "auto-downloading from ultralytics (~25MB)..."
                )
                model_path = _YOLO_MODEL_NAME
            self._model = YOLO(model_path)
            self._model_loaded = True
            logger.info("✅ YOLOv8 segmentation model loaded.")
        except Exception as e:
            logger.error(f"YOLO model load failed: {e}")
            logger.warning("Falling back to OpenCV-only detection.")
            self._model = None
            self._model_loaded = False
    
    def _load_cascade(self):
        """Load Haar cascade for face detection."""
        haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(haar_path)
        if self._face_cascade.empty():
            logger.error("Haar cascade not found!")
    
    def _detect_face_in_crop(self, person_crop: np.ndarray) -> tuple:
        """
        Run Haar cascade INSIDE the person crop.
        Returns (face_crop_bgr, fx1, fy1, fx2, fy2) or (None, 0,0,0,0)
        """
        if person_crop is None or person_crop.size == 0:
            return None, 0, 0, 0, 0
        
        gray = cv2.cvtColor(person_crop, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        
        faces = self._face_cascade.detectMultiScale(
            gray_eq,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(30, 30),
        )
        
        if len(faces) == 0:
            # Try with lower threshold
            faces = self._face_cascade.detectMultiScale(
                gray_eq,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(20, 20),
            )
        
        if len(faces) > 0:
            # Pick largest face
            faces = sorted(
                faces, key=lambda x: x[2] * x[3], reverse=True
            )
            fx, fy, fw, fh = faces[0]
            
            # Add padding around face
            pad = int(0.15 * fw)
            fx1 = max(fx - pad, 0)
            fy1 = max(fy - pad, 0)
            fx2 = min(fx + fw + pad, person_crop.shape[1])
            fy2 = min(fy + fh + pad, person_crop.shape[0])
            
            face_crop = person_crop[fy1:fy2, fx1:fx2]
            return face_crop, fx1, fy1, fx2, fy2
        
        return None, 0, 0, 0, 0
    
    def extract(self, bgr: np.ndarray) -> dict:
        """
        Main extraction method.
        
        Input : BGR numpy array (any size)
        Output: dict with keys:
                person_found, face_found,
                face_bgr, body_bgr, body_no_face_bgr,
                face_bbox (BoundingBox), body_bbox (BoundingBox)
        """
        h, w = bgr.shape[:2]
        
        empty_result = {
            "person_found"    : False,
            "face_found"      : False,
            "face_bgr"        : None,
            "body_bgr"        : None,
            "body_no_face_bgr": None,
            "face_bbox"       : None,
            "body_bbox"       : None,
        }
        
        if not self._model_loaded or self._model is None:
            logger.warning("YOLO not available — returning empty result.")
            return empty_result
        
        try:
            # ── Run YOLO inference ──
            results = self._model(bgr, verbose=False)[0]
            
            if results.boxes is None or results.masks is None:
                logger.warning("YOLO found no detections.")
                return empty_result
            
            # ── Find first PERSON detection ──
            best_person_idx = None
            best_area = 0
            
            for i, cls in enumerate(results.boxes.cls):
                if int(cls) == _PERSON_CLASS_ID:
                    x1, y1, x2, y2 = map(int, results.boxes.xyxy[i])
                    area = (x2 - x1) * (y2 - y1)
                    if area > best_area:
                        best_area = area
                        best_person_idx = i
            
            if best_person_idx is None:
                logger.warning("YOLO: No person detected in image.")
                return empty_result
            
            i = best_person_idx
            logger.info(f"YOLO: Person detected (index {i}, area {best_area}px²)")
            
            # ── Extract segmentation mask ──
            mask = results.masks.data[i].cpu().numpy()
            mask = cv2.resize(
                mask, (w, h), interpolation=cv2.INTER_NEAREST
            )
            mask = (mask > 0.5).astype(np.uint8)
            
            # ── Build body on white background ──
            white_bg = np.ones_like(bgr) * 255
            body_bgr = np.where(mask[:, :, None], bgr, white_bg)
            
            # Body bounding box from YOLO
            bx1, by1, bx2, by2 = map(int, results.boxes.xyxy[i])
            body_bbox = BoundingBox(
                x=bx1, y=by1,
                w=bx2 - bx1, h=by2 - by1,
                confidence=float(results.boxes.conf[i]),
            )
            
            logger.info(f"Body extracted: bbox=({bx1},{by1},{bx2},{by2})")
            
            # ── Extract face from person crop ──
            person_crop = bgr[by1:by2, bx1:bx2]
            face_bgr, fx1, fy1, fx2, fy2 = self._detect_face_in_crop(
                person_crop
            )
            
            face_bbox = None
            body_no_face_bgr = body_bgr.copy()
            
            if face_bgr is not None and face_bgr.size > 0:
                # Convert face coords from person-crop space → original image
                global_fx1 = bx1 + fx1
                global_fy1 = by1 + fy1
                global_fx2 = bx1 + fx2
                global_fy2 = by1 + fy2
                
                face_bbox = BoundingBox(
                    x=global_fx1, y=global_fy1,
                    w=global_fx2 - global_fx1,
                    h=global_fy2 - global_fy1,
                    confidence=0.85,
                )
                
                # Blank face area from body image
                body_no_face_bgr[global_fy1:global_fy2, global_fx1:global_fx2] = 255
                
                logger.info(
                    f"Face detected in person crop at "
                    f"global=({global_fx1},{global_fy1},{global_fx2},{global_fy2})"
                )
            else:
                logger.warning("Face not found in person crop — using top-20% heuristic")
                # Fallback: top 20% of person bbox = face region
                face_h_est = int((by2 - by1) * 0.20)
                face_bgr   = bgr[by1:by1+face_h_est, bx1:bx2]
                face_bbox  = BoundingBox(
                    x=bx1, y=by1,
                    w=bx2 - bx1, h=face_h_est,
                    confidence=0.30,
                )
                body_no_face_bgr[by1:by1+face_h_est, bx1:bx2] = 255
            
            return {
                "person_found"    : True,
                "face_found"      : face_bgr is not None,
                "face_bgr"        : face_bgr,
                "body_bgr"        : body_bgr,
                "body_no_face_bgr": body_no_face_bgr,
                "face_bbox"       : face_bbox,
                "body_bbox"       : body_bbox,
            }
        
        except Exception as e:
            logger.error(f"YOLO extraction error: {e}", exc_info=True)
            return empty_result
    
    def close(self):
        """Release model resources."""
        self._model = None


class FaceDetector:
    """
    Face detection using OpenCV Haar Cascade.
    Does NOT use mediapipe at all — fully version-independent.

    Usage:
        detector = FaceDetector()
        bbox = detector.detect(bgr_image)
    """

    def __init__(self, min_confidence: float = 0.5):
        self.min_confidence = min_confidence
        haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(haar_path)
        if self._haar.empty():
            logger.error("Haar cascade XML not found. Check OpenCV installation.")

    def detect(self, bgr: np.ndarray) -> Optional[BoundingBox]:
        try:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            faces = self._haar.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=4,
                minSize=(50, 50),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            if len(faces) > 0:
                faces_sorted = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
                x, y, fw, fh = faces_sorted[0]
                logger.info(f"Face detected at ({x},{y}) size {fw}x{fh}")
                return BoundingBox(x, y, fw, fh, confidence=0.80)
        except Exception as e:
            logger.warning(f"Face detection error: {e}")

        logger.warning("No face detected.")
        return None

    def close(self):
        pass


# ─────────────────────────────────────────────
# Body Detector — MediaPipe Pose with full version fallback
# PRIMARY  : MediaPipe Legacy API (v0.9.x)
# SECONDARY: MediaPipe New Tasks API (v0.10.x+)
# FALLBACK : Smart heuristic (uses face position if known)
# ─────────────────────────────────────────────

class BodyDetector:
    """
    Body/pose detection — automatically handles both
    mediapipe 0.9.x (mp.solutions.pose)
    and mediapipe 0.10.x+ (Tasks API).

    Usage:
        detector = BodyDetector()
        bbox = detector.detect(bgr_image, face_bbox)
    """

    def __init__(self, min_confidence: float = 0.5):
        self.min_confidence = min_confidence
        self._pose = None
        self._mode = "heuristic"
        self._setup()

    def _setup(self):
        """Try to initialize MediaPipe Pose. Falls back to heuristic if both fail."""

        if not MP_NEW_API:
            # ── Try Legacy API (mediapipe 0.9.x) ──
            try:
                import mediapipe as mp
                self._pose = mp.solutions.pose.Pose(
                    static_image_mode=True,
                    model_complexity=1,
                    min_detection_confidence=self.min_confidence,
                )
                self._mode = "legacy"
                logger.info("Body detector: MediaPipe Legacy API ready.")
                return
            except Exception as e:
                logger.warning(f"Legacy Pose init failed: {e}")

        else:
            # ── Try New Tasks API (mediapipe 0.10+) ──
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision as mp_vision

                model_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "models", "pose_landmarker_lite.task"
                )
                if os.path.exists(model_path):
                    opts = mp_vision.PoseLandmarkerOptions(
                        base_options=mp_python.BaseOptions(model_asset_path=model_path),
                        output_segmentation_masks=False,
                    )
                    self._pose = mp_vision.PoseLandmarker.create_from_options(opts)
                    self._mode = "new"
                    logger.info("Body detector: MediaPipe New Tasks API ready.")
                    return
                else:
                    logger.warning(
                        "pose_landmarker_lite.task not found. "
                        "Using heuristic. To enable pose detection download:\n"
                        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task\n"
                        f"and place it at: {model_path}"
                    )
            except Exception as e:
                logger.warning(f"New Tasks API Pose init failed: {e}")

        # ── Both failed — use heuristic ──
        self._mode = "heuristic"
        logger.info("Body detector: Using heuristic fallback mode.")

    def detect(self, bgr: np.ndarray, face_bbox: Optional[BoundingBox] = None) -> Optional[BoundingBox]:
        h, w = bgr.shape[:2]

        # ── Legacy API ──
        if self._mode == "legacy" and self._pose is not None:
            try:
                import cv2
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                results = self._pose.process(rgb)
                if results.pose_landmarks:
                    xs, ys = [], []
                    for lm in results.pose_landmarks.landmark:
                        if lm.visibility > 0.3:
                            xs.append(int(lm.x * w))
                            ys.append(int(lm.y * h))
                    if xs and ys:
                        logger.info("Body detected via MediaPipe Legacy Pose.")
                        return BoundingBox(min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys), confidence=0.90)
            except Exception as e:
                logger.warning(f"Legacy pose detection failed: {e}")

        # ── New Tasks API ──
        elif self._mode == "new" and self._pose is not None:
            try:
                import mediapipe as mp
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self._pose.detect(mp_img)
                if result.pose_landmarks:
                    lms = result.pose_landmarks[0]
                    xs = [int(lm.x * w) for lm in lms if lm.visibility > 0.3]
                    ys = [int(lm.y * h) for lm in lms if lm.visibility > 0.3]
                    if xs and ys:
                        logger.info("Body detected via MediaPipe New Tasks API.")
                        return BoundingBox(min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys), confidence=0.90)
            except Exception as e:
                logger.warning(f"New Tasks API pose detection failed: {e}")

        # ── Heuristic fallback ──
        logger.info("Using heuristic body region.")
        if face_bbox is not None:
            y_start = max(0, face_bbox.y - int(face_bbox.h * 0.2))
            return BoundingBox(0, y_start, w, h - y_start, confidence=0.45)
        else:
            y_start = int(h * 0.08)
            return BoundingBox(0, y_start, w, h - y_start, confidence=0.35)

    def close(self):
        if self._pose is not None:
            try:
                self._pose.close()
            except Exception:
                pass


# ─────────────────────────────────────────────
# Main Splitter
# ─────────────────────────────────────────────

class ImageSplitter:
    """
    Main entry point for Stage 1.
    Splits an image into face crop and body crop for VLM analysis.
    
    Usage:
        splitter = ImageSplitter()
        result = splitter.split(image_bytes_or_path)
        # result.face_crop → 512×512 PIL Image → LLaVA 7B
        # result.body_crop → 512×768 PIL Image → Gemma 3
    """

    FACE_PAD_X     = 0.35
    FACE_PAD_Y     = 0.50
    BODY_PAD_X     = 0.10
    BODY_PAD_Y     = 0.05
    MIN_FACE_PX    = 50
    MIN_BODY_PX    = 80
    FACE_OUTPUT_SIZE = (512, 512)
    BODY_OUTPUT_SIZE = (512, 768)

    def __init__(self, face_conf: float = 0.5, body_conf: float = 0.5):
        # NEW: YOLO-based extractor (primary)
        self.yolo_extractor = YOLOBodyExtractor()
        # EXISTING: OpenCV-based detectors (fallback)
        self.face_detector = FaceDetector(min_confidence=face_conf)
        self.body_detector = BodyDetector(min_confidence=body_conf)
        logger.info(
            f"ImageSplitter ready — "
            f"Primary: {'YOLO' if self.yolo_extractor._model_loaded else 'OpenCV'} | "
            f"Fallback: OpenCV"
        )

    def split(self, source) -> SplitResult:
        """
        Split image into face and body crops.

        Parameters
        ----------
        source : str | bytes | PIL.Image | np.ndarray

        Returns
        -------
        SplitResult
        """
        warnings_list = []
        
        # ── Load and EXIF-correct the image ──
        try:
            bgr = _load_image(source)
        except Exception as e:
            return SplitResult(success=False, error=f"Image load failed: {e}")
        
        img_h, img_w = bgr.shape[:2]
        
        # ═══════════════════════════════════════════════════════════════
        # PRIMARY PATH: YOLO segmentation
        # ═══════════════════════════════════════════════════════════════
        if self.yolo_extractor._model_loaded:
            logger.info("Using YOLO primary path...")
            yolo_result = self.yolo_extractor.extract(bgr)
            
            if yolo_result["person_found"]:
                face_crop  = None
                body_crop  = None
                face_bbox  = yolo_result["face_bbox"]
                body_bbox  = yolo_result["body_bbox"]
                
                # ── Convert face BGR → PIL → resize to 512x512 ──
                if yolo_result["face_bgr"] is not None:
                    try:
                        face_pil  = _bgr_to_pil(yolo_result["face_bgr"])
                        face_crop = face_pil.resize(
                            self.FACE_OUTPUT_SIZE, Image.LANCZOS
                        )
                        logger.info("Face crop ready (512×512)")
                    except Exception as e:
                        warnings_list.append(f"Face crop resize failed: {e}")
                
                # ── Convert body_no_face BGR → PIL → resize to 512x768 ──
                # Use body_no_face so VLM sees clothing without face confusion
                # FIXED: Use explicit None check instead of 'or' on numpy arrays
                body_no_face = yolo_result.get("body_no_face_bgr")
                body_full = yolo_result.get("body_bgr")
                if body_no_face is not None:
                    body_src = body_no_face
                elif body_full is not None:
                    body_src = body_full
                else:
                    body_src = None
                if body_src is not None:
                    try:
                        body_pil  = _bgr_to_pil(body_src)
                        body_crop = body_pil.resize(
                            self.BODY_OUTPUT_SIZE, Image.LANCZOS
                        )
                        logger.info("Body crop ready (512×768)")
                    except Exception as e:
                        warnings_list.append(f"Body crop resize failed: {e}")
                
                if not yolo_result["face_found"]:
                    warnings_list.append(
                        "Face not clearly detected — used top-region estimate."
                    )
                
                success = face_crop is not None or body_crop is not None
                return SplitResult(
                    success=success,
                    face_crop=face_crop,
                    body_crop=body_crop,
                    face_bbox=face_bbox,
                    body_bbox=body_bbox,
                    original_size=(img_w, img_h),
                    warnings=warnings_list,
                    error=None if success else "YOLO detected person but crops failed.",
                )
            else:
                warnings_list.append(
                    "YOLO: No person detected — falling back to OpenCV."
                )
                logger.warning("YOLO found no person — switching to OpenCV fallback.")
        
        # ═══════════════════════════════════════════════════════════════
        # FALLBACK PATH: OpenCV Haar + MediaPipe
        # (existing code — kept exactly as-is)
        # ═══════════════════════════════════════════════════════════════
        logger.info("Using OpenCV fallback path...")
        
        # ── Face (OpenCV Haar) ──
        face_bbox  = self.face_detector.detect(bgr)
        face_crop  = None
        
        if face_bbox:
            fx, fy, fw, fh = _expand_bbox(
                face_bbox.x, face_bbox.y, face_bbox.w, face_bbox.h,
                self.FACE_PAD_X, self.FACE_PAD_Y, img_w, img_h,
            )
            if fw >= self.MIN_FACE_PX and fh >= self.MIN_FACE_PX:
                face_crop = _bgr_to_pil(bgr[fy:fy+fh, fx:fx+fw]).resize(
                    self.FACE_OUTPUT_SIZE, Image.LANCZOS
                )
                face_bbox = BoundingBox(fx, fy, fw, fh, face_bbox.confidence)
            else:
                warnings_list.append("Face region too small — skipped.")
                face_bbox = None
        else:
            warnings_list.append("No face detected.")
        
        # ── Body (MediaPipe / heuristic) ──
        body_bbox  = self.body_detector.detect(bgr, face_bbox)
        body_crop  = None
        
        if body_bbox:
            bx, by, bw, bh = _expand_bbox(
                body_bbox.x, body_bbox.y, body_bbox.w, body_bbox.h,
                self.BODY_PAD_X, self.BODY_PAD_Y, img_w, img_h,
            )
            if bw >= self.MIN_BODY_PX and bh >= self.MIN_BODY_PX:
                body_crop = _bgr_to_pil(bgr[by:by+bh, bx:bx+bw]).resize(
                    self.BODY_OUTPUT_SIZE, Image.LANCZOS
                )
                body_bbox = BoundingBox(bx, by, bw, bh, body_bbox.confidence)
            else:
                warnings_list.append("Body region too small — skipped.")
                body_bbox = None
        else:
            warnings_list.append("No body detected.")
        
        success = face_crop is not None or body_crop is not None

        return SplitResult(
            success=success,
            face_crop=face_crop,
            body_crop=body_crop,
            face_bbox=face_bbox,
            body_bbox=body_bbox,
            original_size=(img_w, img_h),
            warnings=warnings_list,
            error=None if success else "Could not extract any region.",
        )

    def close(self):
        self.yolo_extractor.close()
        self.face_detector.close()
        self.body_detector.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ─────────────────────────────────────────────
# Quick test:  python image_splitter.py photo.jpg
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"

    with ImageSplitter() as splitter:
        result = splitter.split(path)

    print("\nResult:", result.to_dict())

    if result.face_crop:
        result.face_crop.save("output_face.jpg")
        print("✅ Face crop saved → output_face.jpg")

    if result.body_crop:
        result.body_crop.save("output_body.jpg")
        print("✅ Body crop saved → output_body.jpg")

    for w in result.warnings:
        print(f"⚠️  {w}")

    if result.error:
        print(f"❌  {result.error}")