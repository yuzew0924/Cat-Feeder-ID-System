# CSE 455 Final Project

Cat Feeder ID System is a computer vision demo that detects cats in webcam or video footage, matches their faces against locally enrolled cats, and simulates an autofeeder (`should_dispense_food`) for a selected target cat. It also includes a still-photo classification mode.

## Setup

The demo was tested with Python 3.11.7. From the repository root, install the pinned dependencies in your Python environment:

```bash
python -m pip install -r requirements.txt
```

### Optional: Enable CUDA GPU acceleration

`demo.py` automatically uses `cuda` when PyTorch detects a compatible GPU and falls back to `cpu` otherwise. On Windows/Linux, installing from PyPI via `requirements.txt` alone installs the CPU-only build of PyTorch. If you have an NVIDIA GPU, install the CUDA-enabled PyTorch wheels (`cu121` or `cu118`) after installing `requirements.txt`:

```bash
python -m pip install --force-reinstall torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
```

The repository includes the fine-tuned ResNet18 checkpoint and its class mapping. On the first webcam or video run, torchvision downloads the pretrained SSDLite weights.

To try the fine-tuned ConvNeXt-Tiny model, place `convnext_finetuned_best.pth` next to `demo.py` and run `python demo.py --model convnext`. The model flag also works with `--video` and still photos.

## Run the demo

For webcam or video identification, add one or more clear, front-facing reference photos per cat under `enrolled_cats/<cat-name>/`. The folder name becomes the cat's identity in the GUI. Reference photos can be JPEG, PNG, or WebP. Keep your photos and videos in your local checkout.

```bash
python demo.py
python demo.py --camera 1
python demo.py --video /path/to/clip.mp4
python demo.py --video /path/to/clip.mp4 --threshold 0.85 --target gus
python demo.py --video /path/to/clip.mp4 --fps 8 --max-height 960
```

### Interactive GUI controls

- **Startup cat picker:** Unless `--target` is passed, a GUI picker lists all loaded subfolders from `enrolled_cats/`. Click a cat (or press `1`–`9`) to start.
- **Live autofeeder HUD:** The top bar shows whether feeding is allowed under the selected voting mode. Click any `Look for:` button (or press `1`–`9`) to switch the target cat.
- **Window & quit:** The display window height is capped at `--max-height` (default `1080` px). Press **q** or **Esc** (or close the window) to quit.

### CLI options

| Flag | Default | Description |
| --- | --- | --- |
| `photo` | *(none)* | Optional still photo path; runs original checkpoint class prediction and exits. |
| `--camera` | `0` | Uses webcam to classify cats live. |
| `--video` | *(none)* | Path to a local video file to process instead of the webcam. |
| `--model` | `resnet18` | Identity model to use. Choose `resnet18` or `convnext`. |
| `--threshold` | `0.8` | Minimum cosine similarity (`0.0`–`1.0`) required to match an enrolled cat. |
| `--multiframe` | Off | Require the current frame to pass and at least 3 of the latest 5 processed frames to pass. |
| `--target` | *(GUI picker)* | Pre-select the enrolled cat name to dispense food for and skip the startup picker. |
| `--max-height` | `1080` | Maximum total window height in pixels (minimum `240`), including the top HUD. |
| `--fps` | `12.0` | Target max FPS for `--video` playback (skips intermediate frames for speed; pass `0` for native video FPS). |

### Multi-frame voting

The webcam and video demo use single-frame decisions by default. A frame passes when exactly one cat is detected and its face matches the selected target at or above `--threshold`. Add `--multiframe` to enable voting.

```bash
python demo.py --multiframe --target gus
python demo.py --video /path/to/clip.mp4 --multiframe --target gus
```

With voting enabled, feeding is allowed only when the current frame passes and at least 3 of the latest 5 processed frames, including the current frame, pass. Feeding stops as soon as the current frame fails. Detecting multiple cats stops feeding immediately and clears the vote history. Switching the target cat also clears the history.

### Still-photo classification mode

To classify a still photo with the checkpoint's original class labels, pass it as a positional argument. This mode reports the top candidate and its softmax score.

```bash
python demo.py /path/to/photo.jpg
```

## How video identification works

1. Pretrained SSDLite detects cat bodies in each frame.
2. OpenCV searches for a cat face inside each body box. If it misses, the demo still draws the body box and displays `Cat detected - Face not found`.
3. The selected identity model encodes each detected face and compares it with the enrolled references using cosine similarity.
4. The feeding decision uses the current frame by default and also uses recent votes when `--multiframe` is enabled. Other enrolled cats are marked `Wrong cat`, and matches below `--threshold` are labeled `Unknown cat`.
