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
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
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

    camera = cv2.VideoCapture(args.camera)
    window = "Cat ID (press q to quit)"
    try:
        if not camera.isOpened():
            parser.exit(1, f"Cannot open camera {args.camera}. Check macOS Camera permissions.\n")
        while True:
            ok, frame = camera.read()
            if not ok:
                parser.exit(1, "Could not read a frame from the webcam.\n")

            height, width = frame.shape[:2]
            side = max(1, min(height, width) // 2)
            x, y = (width - side) // 2, (height - side) // 2
            crop = frame[y:y + side, x:x + side]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            name, score = predict(Image.fromarray(rgb))

            cv2.rectangle(frame, (x, y), (x + side, y + side), (0, 255, 0), 2)
            cv2.putText(
                frame, f"Candidate: {name} ({score:.1%})", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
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
