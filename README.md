# CSE 455 Final Project

Cat Feeder ID System is a computer vision demo that detects cats in webcam or video footage and matches their faces against locally enrolled cats. It also includes a still-photo classification mode.

## Setup

The demo was tested with Python 3.11.7. From the repository root, install the pinned dependencies in your Python environment.

```bash
python -m pip install -r requirements.txt
```

The repository includes the fine-tuned ResNet18 checkpoint and its class mapping. On the first webcam or video run, torchvision downloads the pretrained SSDLite weights.

## Run the demo

For webcam or video identification, add one or more reference photos per cat under `enrolled_cats/<cat-name>/`. The folder name becomes the displayed identity. Reference photos can be JPEG, PNG, or WebP. Keep your photos and videos in your local checkout.

```bash
python demo.py
python demo.py --camera 1
python demo.py --video /path/to/clip.mov
python demo.py --video /path/to/clip.mov --threshold 0.85
```

Press **q** or **Esc** to close the demo window. The default identity similarity threshold is `0.8`.

To classify a still photo with the checkpoint's original class labels, pass it as a positional argument. This mode reports the top candidate and its softmax score.

```bash
python demo.py /path/to/photo.jpg
```

## How video identification works

1. Pretrained SSDLite detects cat bodies in each frame.
2. OpenCV searches for a cat face inside each body box. If it misses, the demo still draws the body box and displays `Cat detected - Face not found`.
3. ResNet18 encodes each detected face and compares it with the enrolled references using cosine similarity. The demo displays the best match when it meets the threshold, or `Unknown cat` when it falls below it.
