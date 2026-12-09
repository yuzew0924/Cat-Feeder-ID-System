import argparse
import json
from pathlib import Path


def largest_face(gray, detector, fallback_detector):
    import cv2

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


def main():
    parser = argparse.ArgumentParser(description="Identify a cat from a photo, video, or webcam.")
    parser.add_argument("photo", nargs="?", type=Path, help="Photo to classify. Omit to use the webcam.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--video", type=Path, help="Run detection and identification on a local video.")
    parser.add_argument("--threshold", type=float, default=0.8, help="Minimum enrollment cosine similarity (default: 0.8).")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")
    if args.video is not None:
        if args.photo is not None:
            parser.error("Choose either a photo or --video.")
        if not args.video.is_file():
            parser.error(f"Video file not found: {args.video}")

    import torch
    from PIL import Image, ImageOps
    from torch import nn
    from torchvision import models, transforms

    folder = Path(__file__).resolve().parent
    class_to_idx = json.loads((folder / "class_to_idx.json").read_text(encoding="utf-8"))
    idx_to_class = {index: name for name, index in class_to_idx.items()}
    if sorted(class_to_idx.values()) != list(range(len(class_to_idx))):
        parser.error("class_to_idx.json must map identities to consecutive indices starting at zero.")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    checkpoint = torch.load(
        folder / "resnet18_finetuned_best.pth", map_location="cpu", weights_only=True
    )
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    # The fine-tuned model saved its linear classifier at index 1.
    if "fc.1.weight" in state_dict and "fc.weight" not in state_dict:
        model.fc = nn.Sequential(nn.Identity(), model.fc)
    model.load_state_dict(state_dict)
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    @torch.inference_mode()
    def predict(image):
        logits = model(preprocess(image.convert("RGB")).unsqueeze(0))
        score, index = logits.softmax(dim=1)[0].max(dim=0)
        return idx_to_class[index.item()], score.item()

    if args.photo is not None:
        with Image.open(args.photo) as image:
            name, score = predict(image)
        print(f"Candidate: {name} | softmax score: {score:.1%}")
        return

    import cv2
    import numpy as np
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

    model.fc = nn.Identity()

    @torch.inference_mode()
    def embedding(image):
        features = model(preprocess(image).unsqueeze(0))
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
    gallery = torch.stack(references)
    print(f"Loaded {len(names)} photos for {len(set(names))} cats.")

    body_weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    body_detector = ssdlite320_mobilenet_v3_large(weights=body_weights).eval()
    body_preprocess = body_weights.transforms()
    cat_label = body_weights.meta["categories"].index("cat")

    @torch.inference_mode()
    def cat_boxes(rgb):
        prediction = body_detector([body_preprocess(Image.fromarray(rgb))])[0]
        cats = (prediction["labels"] == cat_label) & (prediction["scores"] >= 0.5)
        height, width = rgb.shape[:2]
        boxes = prediction["boxes"][cats].round().to(torch.int64)
        boxes[:, 0::2].clamp_(0, width)
        boxes[:, 1::2].clamp_(0, height)
        return [box for box in boxes.tolist() if box[0] < box[2] and box[1] < box[3]]

    capture = cv2.VideoCapture(str(args.video) if args.video is not None else args.camera)
    window = "Cat ID (press q to quit)"
    try:
        if not capture.isOpened():
            if args.video is not None:
                parser.exit(1, f"Cannot open video: {args.video}\n")
            parser.exit(1, f"Cannot open camera {args.camera}. Check macOS Camera permissions.\n")
        fps = capture.get(cv2.CAP_PROP_FPS) if args.video is not None else 0
        delay = max(1, round(1000 / fps)) if fps > 0 else 1
        read_frame = False
        while True:
            ok, frame = capture.read()
            if not ok:
                if args.video is not None:
                    if not read_frame:
                        parser.exit(1, f"Could not read any frames from {args.video}.\n")
                    break
                parser.exit(1, "Could not read a frame from the webcam.\n")
            read_frame = True

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            bodies = cat_boxes(rgb)
            if not bodies:
                cv2.putText(frame, "No cat", (12, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1.1, (0, 200, 255), 3, cv2.LINE_AA)
            for left, top, right, bottom in bodies:
                body = rgb[top:bottom, left:right]
                gray = cv2.cvtColor(body, cv2.COLOR_RGB2GRAY)
                face = largest_face(gray, detector, fallback_detector)
                label = "Cat detected - Face not found"
                color = (0, 200, 255)
                if face is not None:
                    x, y, width, height = face
                    crop = body[y:y + height, x:x + width]
                    score, index = (gallery @ embedding(Image.fromarray(crop))).max(dim=0)
                    label = "Unknown cat"
                    if score.item() >= args.threshold:
                        label = f"{names[index.item()]} ({score.item():.2f})"
                        color = (0, 255, 0)
                    cv2.rectangle(frame, (left + x, top + y),
                                  (left + x + width - 1, top + y + height - 1), color, 2)
                cv2.rectangle(frame, (left, top), (right - 1, bottom - 1), color, 2)
                text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
                cv2.putText(frame, label, (min(left, max(0, frame.shape[1] - text_width - 4)),
                                           max(25, top - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, color, 2, cv2.LINE_AA)
            cv2.imshow(window, frame)
            if cv2.waitKey(delay) & 0xFF in (ord("q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
