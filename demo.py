import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Identify an enrolled cat from a photo or webcam.")
    parser.add_argument("photo", nargs="?", type=Path, help="Photo to classify. Omit to use the webcam.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    args = parser.parse_args()

    import torch
    from PIL import Image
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

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalcatface_extended.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        parser.exit(1, f"Could not load cat-face detector: {cascade_path}\n")

    camera = cv2.VideoCapture(args.camera)
    window = "Cat ID (press q to quit)"
    try:
        if not camera.isOpened():
            parser.exit(1, f"Cannot open camera {args.camera}. Check macOS Camera permissions.\n")
        while True:
            ok, frame = camera.read()
            if not ok:
                parser.exit(1, "Could not read a frame from the webcam.\n")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(
                cv2.equalizeHist(gray), scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
            )
            label = "No cat"
            color = (0, 200, 255)
            if len(faces):
                x, y, width, height = map(int, max(faces, key=lambda box: box[2] * box[3]))
                crop = frame[y:y + height, x:x + width]
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                name, score = predict(Image.fromarray(rgb))
                label = f"Candidate: {name} ({score:.1%})"
                color = (0, 255, 0)
                cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
            cv2.putText(
                frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2,
            )
            cv2.imshow(window, frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
