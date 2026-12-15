import argparse
import ctypes
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

# --- Appearance & Colors (RGB) ---
UI_BG_COLOR = (28, 28, 28)
LABEL_BG_COLOR = (24, 24, 24)
TEXT_PRIMARY_COLOR = (255, 255, 255)
TEXT_SECONDARY_COLOR = (230, 230, 230)
TEXT_MUTED_COLOR = (190, 190, 190)
TEXT_DIM_COLOR = (140, 140, 140)

COLOR_MATCH = (0, 255, 0)
COLOR_BLOCKED = (190, 45, 45)
COLOR_DISPENSING = (40, 150, 40)
COLOR_WARNING = (255, 200, 0)

BTN_SELECTED_FILL = (46, 125, 50)
BTN_SELECTED_BORDER = COLOR_MATCH
BTN_DEFAULT_FILL = (62, 62, 62)
BTN_DEFAULT_BORDER = (130, 130, 130)

# --- Typography ---
FONT_BOLD_CANDIDATES = ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")
FONT_REGULAR_CANDIDATES = (
    "segoeui.ttf",
    "arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "DejaVuSans.ttf",
)
PICKER_TITLE_FONT_SIZE = 24
PICKER_SUBTITLE_FONT_SIZE = 16
PICKER_HINT_FONT_SIZE = 14
PICKER_BUTTON_FONT_SIZE = 16
HUD_STATUS_FONT_SIZE = 18
HUD_TARGET_FONT_SIZE = 17
HUD_LABEL_FONT_SIZE = 15
OVERLAY_NO_CAT_FONT_SIZE = 26
OVERLAY_LABEL_FONT_SIZE = 18

# --- Layout & Spacing (px) ---
BUTTON_HEIGHT = 32
BUTTON_PAD_X = 12
PICKER_WIDTH = 720
PICKER_MIN_HEIGHT = 240
PICKER_PAD_X = 24
PICKER_BUTTONS_TOP = 110
PICKER_BOTTOM_MARGIN = 36
PICKER_BUTTON_GAP = 10

HUD_MIN_WIDTH = 360
HUD_PAD_X = 12
HUD_TOP_Y = 10
HUD_BADGE_HEIGHT = 34
HUD_BADGE_GAP = 16
HUD_LOOK_FOR_X = 108
HUD_BUTTON_GAP = 8
HUD_BOTTOM_PAD = 6
HUD_MIN_HEIGHT_SINGLE_ROW = 96
HUD_MIN_HEIGHT_TWO_ROW = 126
MIN_VIDEO_DISPLAY_HEIGHT = 120
BOX_THICKNESS = 2

# --- Detection & CLI Defaults ---
DEFAULT_THRESHOLD = 0.8
DEFAULT_MAX_HEIGHT = 1080
MIN_MAX_HEIGHT = 240
DEFAULT_VIDEO_FPS = 12.0
BODY_DETECTION_SCORE_THRESHOLD = 0.5


def largest_face(gray, detector, fallback_detector):
    faces = detector.detectMultiScale(
        cv2.equalizeHist(gray), scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )
    if len(faces):
        return tuple(map(int, max(faces, key=lambda box: box[2] * box[3])))

    # Try the standard cascade on unmodified contrast when the first pass misses.
    height, width = gray.shape
    resized_width = min(width, 480)
    resized_height = max(1, round(height * resized_width / width))
    resized = cv2.resize(gray, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
    min_size = max(24, round(48 * resized_width / width))
    faces = fallback_detector.detectMultiScale(
        resized, scaleFactor=1.05, minNeighbors=4, minSize=(min_size, min_size)
    )
    if not len(faces):
        return None

    x, y, face_width, face_height = map(int, max(faces, key=lambda box: box[2] * box[3]))
    left = round(x * width / resized_width)
    top = round(y * height / resized_height)
    right = round((x + face_width) * width / resized_width)
    bottom = round((y + face_height) * height / resized_height)
    return left, top, right - left, bottom - top


_FONT_CACHE = {}


def get_ui_font(size, bold=False):
    """Load and cache a TrueType UI font, or return None if unavailable."""
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    candidates = FONT_BOLD_CANDIDATES if bold else FONT_REGULAR_CANDIDATES
    font = None
    for name in candidates:
        try:
            font = ImageFont.truetype(name, size)
            break
        except OSError:
            continue
    if font is None and bold:
        font = get_ui_font(size, bold=False)
    _FONT_CACHE[key] = font
    return font


def measure_text(text, size, bold=False):
    """Return (width, line_height) in pixels for UI text."""
    font = get_ui_font(size, bold=bold)
    if font is not None:
        _, _, right, _ = font.getbbox(text)
        ascent, descent = font.getmetrics()
        return max(1, right), ascent + descent

    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size / 28.0, 1)
    return width, height + baseline


def draw_texts(rgb_image, items):
    """Render a batch of (text, (x, y), font_size, rgb_color, bold) onto an RGB image."""
    pil_img = None
    draw = None
    for text, (x, y), size, color, bold in items:
        font = get_ui_font(size, bold=bold)
        if font is not None:
            if pil_img is None:
                pil_img = Image.fromarray(rgb_image)
                draw = ImageDraw.Draw(pil_img)
            draw.text((x, y), text, font=font, fill=color)
        else:
            scale = size / 28.0
            (_, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            cv2.putText(rgb_image, text, (x, y + text_h), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, 1, cv2.LINE_AA)
    if pil_img is not None:
        rgb_image[:] = np.asarray(pil_img)


def layout_cat_buttons(
    cat_names, max_width, start_x, start_y, font_size=PICKER_BUTTON_FONT_SIZE, gap=PICKER_BUTTON_GAP
):
    """Compute non-overlapping button rectangles [(name, x1, y1, x2, y2)] wrapping by width."""
    buttons = []
    x = start_x
    y = start_y
    for name in cat_names:
        text_width, _ = measure_text(name, font_size, bold=True)
        btn_width = text_width + BUTTON_PAD_X * 2
        if x > start_x and x + btn_width > max_width - start_x:
            x = start_x
            y += BUTTON_HEIGHT + gap
        buttons.append((name, x, y, x + btn_width, y + BUTTON_HEIGHT))
        x += btn_width + gap
    bottom_y = (buttons[-1][4] if buttons else start_y) + gap
    return buttons, bottom_y


def collect_cat_button_texts(rgb_canvas, buttons, selected_cat, font_size=PICKER_BUTTON_FONT_SIZE):
    """Draw button boxes onto rgb_canvas and return text draw items for batch rendering."""
    text_items = []
    for name, x1, y1, x2, y2 in buttons:
        is_selected = name == selected_cat
        fill = BTN_SELECTED_FILL if is_selected else BTN_DEFAULT_FILL
        border = BTN_SELECTED_BORDER if is_selected else BTN_DEFAULT_BORDER
        cv2.rectangle(rgb_canvas, (x1, y1), (x2, y2), fill, -1)
        cv2.rectangle(rgb_canvas, (x1, y1), (x2, y2), border, BOX_THICKNESS if is_selected else 1)
        _, line_h = measure_text(name, font_size, bold=is_selected)
        text_y = y1 + max(2, (y2 - y1 - line_h) // 2)
        text_items.append((name, (x1 + BUTTON_PAD_X, text_y), font_size, TEXT_PRIMARY_COLOR, is_selected))
    return text_items


def bring_window_to_front(window):
    """Raise an OpenCV window to the foreground without keeping it pinned on top."""
    cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
    cv2.waitKey(1)
    cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 0)
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.FindWindowW(None, window)
            if hwnd:
                user32.ShowWindow(hwnd, 9)
                user32.BringWindowToTop(hwnd)
                user32.SetForegroundWindow(hwnd)
        except Exception:
            pass


def select_target_cat_gui(window, cat_names, state):
    """Show a GUI inside the OpenCV window so the user can pick the target cat."""
    buttons, bottom_y = layout_cat_buttons(
        cat_names, PICKER_WIDTH, start_x=PICKER_PAD_X, start_y=PICKER_BUTTONS_TOP
    )
    canvas_height = max(PICKER_MIN_HEIGHT, bottom_y + PICKER_BOTTOM_MARGIN)
    state["buttons"] = buttons
    state["confirmed"] = False

    shown = False
    while True:
        canvas = np.full((canvas_height, PICKER_WIDTH, 3), UI_BG_COLOR, dtype=np.uint8)
        texts = [
            ("Select Target Cat for Autofeeder", (PICKER_PAD_X, 22),
             PICKER_TITLE_FONT_SIZE, TEXT_PRIMARY_COLOR, True),
            ("Click a subfolder from enrolled_cats/ (or press 1-9) to start:",
             (PICKER_PAD_X, 60), PICKER_SUBTITLE_FONT_SIZE, TEXT_MUTED_COLOR, False),
            ("Press q or Esc to quit", (PICKER_PAD_X, canvas_height - 32),
             PICKER_HINT_FONT_SIZE, TEXT_DIM_COLOR, False),
        ]
        texts.extend(collect_cat_button_texts(canvas, buttons, state.get("target_cat")))
        draw_texts(canvas, texts)

        cv2.imshow(window, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        if not shown:
            bring_window_to_front(window)
            shown = True
        key = cv2.waitKey(30) & 0xFF
        if state["confirmed"]:
            return state["target_cat"]
        if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return None
        if ord("1") <= key <= ord("9"):
            idx = key - ord("1")
            if idx < len(cat_names):
                state["target_cat"] = cat_names[idx]
                return state["target_cat"]


def hud_layout(cat_names, width):
    """Compute consistent HUD height, button positions, and target-label placement."""
    display_width = max(HUD_MIN_WIDTH, width)
    badge_w, _ = measure_text("should_dispense_food: False", HUD_STATUS_FONT_SIZE, bold=True)
    max_badge_right = min(display_width - HUD_PAD_X, HUD_PAD_X + badge_w + BUTTON_PAD_X * 2)
    max_target_w = max(
        measure_text(f"Target: {name}", HUD_TARGET_FONT_SIZE, bold=True)[0] for name in cat_names
    )
    target_on_row1 = max_badge_right + HUD_BADGE_GAP + max_target_w <= display_width - HUD_PAD_X

    buttons_start_y = 54 if target_on_row1 else 84
    buttons, bottom_y = layout_cat_buttons(
        cat_names,
        display_width,
        start_x=HUD_LOOK_FOR_X,
        start_y=buttons_start_y,
        font_size=HUD_LABEL_FONT_SIZE,
        gap=HUD_BUTTON_GAP,
    )
    min_hud_height = HUD_MIN_HEIGHT_SINGLE_ROW if target_on_row1 else HUD_MIN_HEIGHT_TWO_ROW
    hud_height = max(min_hud_height, bottom_y + HUD_BOTTOM_PAD)
    return display_width, hud_height, target_on_row1, buttons_start_y, buttons


def fit_frame_for_display(image, cat_names, max_height):
    """Downscale image so the video plus HUD stays within max_height."""
    orig_h, orig_w = image.shape[:2]
    scale = min(1.0, max(MIN_VIDEO_DISPLAY_HEIGHT, max_height - HUD_MIN_HEIGHT_SINGLE_ROW) / orig_h)
    disp_w = max(1, round(orig_w * scale))
    disp_h = max(1, round(orig_h * scale))
    _, hud_height, _, _, _ = hud_layout(cat_names, disp_w)
    if disp_h + hud_height > max_height:
        scale = min(1.0, max(MIN_VIDEO_DISPLAY_HEIGHT, max_height - hud_height) / orig_h)
        disp_w = max(1, round(orig_w * scale))
        disp_h = max(1, round(orig_h * scale))
    if scale < 1.0:
        return cv2.resize(image, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    return image


def add_feeder_hud(rgb_frame, cat_names, target_cat, should_dispense_food):
    """Prepend a top HUD showing should_dispense_food and live cat-selector buttons."""
    width = rgb_frame.shape[1]
    display_width, hud_height, target_on_row1, buttons_start_y, buttons = hud_layout(cat_names, width)
    pad_right = max(0, display_width - width)
    combined = cv2.copyMakeBorder(
        rgb_frame, hud_height, 0, 0, pad_right, cv2.BORDER_CONSTANT, value=UI_BG_COLOR
    )

    status_text = f"should_dispense_food: {should_dispense_food}"
    status_color = COLOR_DISPENSING if should_dispense_food else COLOR_BLOCKED
    text_width, text_h = measure_text(status_text, HUD_STATUS_FONT_SIZE, bold=True)
    badge_right = min(display_width - HUD_PAD_X, HUD_PAD_X + text_width + BUTTON_PAD_X * 2)
    cv2.rectangle(
        combined, (HUD_PAD_X, HUD_TOP_Y), (badge_right, HUD_TOP_Y + HUD_BADGE_HEIGHT), status_color, -1
    )

    target_label = f"Target: {target_cat}"
    _, target_h = measure_text(target_label, HUD_TARGET_FONT_SIZE, bold=True)
    target_pos = (
        (badge_right + HUD_BADGE_GAP, HUD_TOP_Y + max(2, (HUD_BADGE_HEIGHT - target_h) // 2))
        if target_on_row1
        else (HUD_PAD_X, 52)
    )
    texts = [
        (status_text, (HUD_PAD_X + BUTTON_PAD_X, HUD_TOP_Y + max(2, (HUD_BADGE_HEIGHT - text_h) // 2)),
         HUD_STATUS_FONT_SIZE, TEXT_PRIMARY_COLOR, True),
        (target_label, target_pos, HUD_TARGET_FONT_SIZE, TEXT_SECONDARY_COLOR, True),
        ("Look for:", (HUD_PAD_X, buttons_start_y + 5), HUD_LABEL_FONT_SIZE, TEXT_MUTED_COLOR, False),
    ]

    texts.extend(collect_cat_button_texts(combined, buttons, target_cat, font_size=HUD_LABEL_FONT_SIZE))
    draw_texts(combined, texts)
    return cv2.cvtColor(combined, cv2.COLOR_RGB2BGR), buttons


def main():
    parser = argparse.ArgumentParser(description="Identify a cat from a photo, video, or webcam.")
    parser.add_argument("photo", nargs="?", type=Path, help="Photo to classify. Omit to use the webcam.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--video", type=Path, help="Run detection and identification on a local video.")
    parser.add_argument(
        "--model",
        choices=("resnet18", "convnext"),
        default="resnet18",
        help="Identity model to use (default: resnet18).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Minimum enrollment cosine similarity (default: {DEFAULT_THRESHOLD}).",
    )
    parser.add_argument(
        "--multiframe",
        action="store_true",
        help="Require a match in the current frame and at least 3 of the latest 5 processed frames.",
    )
    parser.add_argument(
        "--target",
        type=str,
        help="Enrolled cat name the autofeeder should dispense food for (skips startup picker).",
    )
    parser.add_argument(
        "--max-height",
        type=int,
        default=DEFAULT_MAX_HEIGHT,
        help=f"Maximum total window height in pixels (default: {DEFAULT_MAX_HEIGHT}).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_VIDEO_FPS,
        help=f"Target max FPS for --video playback; 0 uses source FPS (default: {DEFAULT_VIDEO_FPS:g}).",
    )
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")
    if args.max_height < MIN_MAX_HEIGHT:
        parser.error(f"--max-height must be at least {MIN_MAX_HEIGHT}.")
    if args.fps < 0:
        parser.error("--fps must be 0 or greater.")
    if args.video is not None:
        if args.photo is not None:
            parser.error("Choose either a photo or --video.")
        if not args.video.is_file():
            parser.error(f"Video file not found: {args.video}")

    import torch
    from torch import nn
    from torchvision import models, transforms

    folder = Path(__file__).resolve().parent
    class_to_idx = json.loads((folder / "class_to_idx.json").read_text(encoding="utf-8"))
    idx_to_class = {index: name for name, index in class_to_idx.items()}
    if sorted(class_to_idx.values()) != list(range(len(class_to_idx))):
        parser.error("class_to_idx.json must map identities to consecutive indices starting at zero.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = folder / f"{args.model}_finetuned_best.pth"
    if not checkpoint_path.is_file():
        parser.error(f"Missing checkpoint for --model {args.model}: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    if args.model == "convnext":
        model = models.convnext_tiny(weights=None, num_classes=len(class_to_idx))
        if "classifier.2.1.weight" in state_dict:
            model.classifier[2] = nn.Sequential(nn.Identity(), model.classifier[2])
    else:
        model = models.resnet18(weights=None, num_classes=len(class_to_idx))
        if "fc.1.weight" in state_dict and "fc.weight" not in state_dict:
            model.fc = nn.Sequential(nn.Identity(), model.fc)
    model.load_state_dict(state_dict)
    model.to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    @torch.inference_mode()
    def predict(image):
        logits = model(preprocess(image.convert("RGB")).unsqueeze(0).to(device))
        score, index = logits.softmax(dim=1)[0].max(dim=0)
        return idx_to_class[index.item()], score.item()

    if args.photo is not None:
        with Image.open(args.photo) as image:
            name, score = predict(image)
        print(f"Candidate: {name} | softmax score: {score:.1%}")
        return

    from torchvision.models.detection import (
        SSDLite320_MobileNet_V3_Large_Weights,
        ssdlite320_mobilenet_v3_large,
    )

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalcatface_extended.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        parser.exit(1, f"Could not load cat-face detector: {cascade_path}\n")

    fallback_path = cascade_path.with_name("haarcascade_frontalcatface.xml")
    fallback_detector = cv2.CascadeClassifier(str(fallback_path))
    if fallback_detector.empty():
        parser.exit(1, f"Could not load fallback cat-face detector: {fallback_path}\n")

    # Keep ConvNeXt's pooling, normalization, and flattening for face embeddings.
    if args.model == "convnext":
        model.classifier[2] = nn.Identity()
    else:
        model.fc = nn.Identity()

    @torch.inference_mode()
    def embedding(image):
        features = model(preprocess(image).unsqueeze(0).to(device))
        return nn.functional.normalize(features, dim=1)[0]

    enrollment_dir = folder / "enrolled_cats"
    names, references = [], []
    if enrollment_dir.is_dir():
        for cat_dir in sorted(enrollment_dir.iterdir()):
            if not cat_dir.is_dir() or cat_dir.name.startswith("."):
                continue
            for path in sorted(cat_dir.iterdir()):
                if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                try:
                    with Image.open(path) as source:
                        image = ImageOps.exif_transpose(source).convert("RGB")
                except OSError as error:
                    print(f"Skipping {path.name}: {error}")
                    continue
                face = largest_face(np.asarray(image.convert("L")), detector, fallback_detector)
                if face is not None:
                    x, y, width, height = face
                    image = image.crop((x, y, x + width, y + height))
                else:
                    print(f"No face detected in {cat_dir.name}/{path.name}; using the entire photo.")
                references.append(embedding(image))
                names.append(cat_dir.name)
    if not references:
        parser.exit(1, f"Add registration photos under {enrollment_dir}/<cat name>/ first.\n")
    cat_names = list(dict.fromkeys(names))
    if args.target is not None and args.target not in cat_names:
        parser.exit(1, f"Target cat {args.target!r} not found in {enrollment_dir}/. Available: {', '.join(cat_names)}\n")
    gallery = torch.stack(references).to(device)
    print(f"Loaded {len(names)} photos for {len(cat_names)} cats ({args.model}, {device.type}).")

    body_weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    body_detector = ssdlite320_mobilenet_v3_large(weights=body_weights).to(device).eval()
    body_preprocess = body_weights.transforms()
    cat_label = body_weights.meta["categories"].index("cat")

    @torch.inference_mode()
    def cat_boxes(rgb):
        prediction = body_detector([body_preprocess(Image.fromarray(rgb)).to(device)])[0]
        cats = (prediction["labels"] == cat_label) & (prediction["scores"] >= BODY_DETECTION_SCORE_THRESHOLD)
        height, width = rgb.shape[:2]
        boxes = prediction["boxes"][cats].round().to(torch.int64)
        boxes[:, 0::2].clamp_(0, width)
        boxes[:, 1::2].clamp_(0, height)
        return [box for box in boxes.tolist() if box[0] < box[2] and box[1] < box[3]]

    capture = cv2.VideoCapture(str(args.video) if args.video is not None else args.camera)
    window = "Cat ID (press q to quit)"
    ui_state = {"target_cat": args.target, "buttons": [], "confirmed": False}

    def on_mouse(event, x, y, _flags, _userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for name, x1, y1, x2, y2 in ui_state["buttons"]:
            if x1 <= x <= x2 and y1 <= y <= y2:
                ui_state["target_cat"] = name
                ui_state["confirmed"] = True
                break

    try:
        if not capture.isOpened():
            if args.video is not None:
                parser.exit(1, f"Cannot open video: {args.video}\n")
            parser.exit(1, f"Cannot open camera {args.camera}. Check macOS Camera permissions.\n")

        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, on_mouse)
        if ui_state["target_cat"] is None:
            if select_target_cat_gui(window, cat_names, ui_state) is None:
                return
        ui_state["buttons"] = []

        source_fps = capture.get(cv2.CAP_PROP_FPS) if args.video is not None else 0.0
        if args.video is not None and source_fps > 0:
            effective_fps = min(source_fps, args.fps) if args.fps > 0 else source_fps
            frame_step = source_fps / effective_fps
            frame_interval_s = 1.0 / effective_fps
        else:
            frame_step = 1.0
            frame_interval_s = 0.0
        grab_debt = 0.0
        read_frame = False
        first_frame = True
        next_frame_time = None
        match_history = deque(maxlen=5)
        history_target = None
        while True:
            ok, frame = capture.read()
            if not ok:
                if args.video is not None:
                    if not read_frame:
                        parser.exit(1, f"Could not read any frames from {args.video}.\n")
                    break
                parser.exit(1, "Could not read a frame from the webcam.\n")
            read_frame = True

            target_cat = ui_state["target_cat"]
            should_dispense_food = False

            frame = fit_frame_for_display(frame, cat_names, args.max_height)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            annotated = rgb.copy()
            frame_texts = []
            bodies = cat_boxes(rgb)
            if not bodies:
                frame_texts.append(("No cat", (12, 12), OVERLAY_NO_CAT_FONT_SIZE, COLOR_WARNING, True))
            for left, top, right, bottom in bodies:
                body = rgb[top:bottom, left:right]
                gray = cv2.cvtColor(body, cv2.COLOR_RGB2GRAY)
                face = largest_face(gray, detector, fallback_detector)
                label = "Cat detected - Face not found"
                color = COLOR_WARNING
                if face is not None:
                    x, y, width, height = face
                    crop = body[y:y + height, x:x + width]
                    score, index = (gallery @ embedding(Image.fromarray(crop))).max(dim=0)
                    label = "Unknown cat"
                    if score.item() >= args.threshold:
                        matched_cat = names[index.item()]
                        if matched_cat == target_cat:
                            should_dispense_food = len(bodies) == 1
                            label = f"{matched_cat} ({score.item():.2f})"
                            color = COLOR_MATCH
                        else:
                            label = f"{matched_cat} ({score.item():.2f}) - Wrong cat"
                            color = COLOR_BLOCKED
                    cv2.rectangle(annotated, (left + x, top + y),
                                  (left + x + width - 1, top + y + height - 1), color, BOX_THICKNESS)
                cv2.rectangle(annotated, (left, top), (right - 1, bottom - 1), color, BOX_THICKNESS)
                text_width, text_height = measure_text(label, OVERLAY_LABEL_FONT_SIZE, bold=True)
                label_x = min(left, max(0, annotated.shape[1] - text_width - 4))
                label_y = max(4, top - text_height - 6)
                cv2.rectangle(annotated, (label_x - 2, label_y - 2),
                              (label_x + text_width + 4, label_y + text_height + 2),
                              LABEL_BG_COLOR, -1)
                frame_texts.append((label, (label_x, label_y), OVERLAY_LABEL_FONT_SIZE, color, True))

            if frame_texts:
                draw_texts(annotated, frame_texts)

            if args.multiframe:
                if target_cat != history_target or len(bodies) > 1:
                    match_history.clear()
                history_target = target_cat
                if len(bodies) > 1:
                    should_dispense_food = False
                else:
                    match_history.append(should_dispense_food)
                    should_dispense_food = should_dispense_food and sum(match_history) >= 3

            display_frame, ui_state["buttons"] = add_feeder_hud(
                annotated, cat_names, target_cat, should_dispense_food
            )
            cv2.imshow(window, display_frame)
            if first_frame:
                if args.target is not None:
                    bring_window_to_front(window)
                first_frame = False
            if frame_interval_s > 0:
                if next_frame_time is None:
                    next_frame_time = time.perf_counter()
                next_frame_time += frame_interval_s
                wait_ms = max(1, round((next_frame_time - time.perf_counter()) * 1000.0))
            else:
                wait_ms = 1
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("1") <= key <= ord("9"):
                idx = key - ord("1")
                if idx < len(cat_names):
                    ui_state["target_cat"] = cat_names[idx]
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break

            if frame_interval_s > 0:
                now = time.perf_counter()
                overrun_s = max(0.0, now - next_frame_time)
                if overrun_s > 0.0:
                    next_frame_time = now
                grab_debt += (frame_step - 1.0) + overrun_s * source_fps
                eof = False
                while grab_debt >= 1.0:
                    if not capture.grab():
                        eof = True
                        break
                    grab_debt -= 1.0
                if eof:
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
