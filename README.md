# Motion Pattern Classification (KNN)

Classifies human motion — **Walking, Standing, Sitting, Running** — from still images or video clips, using classical computer-vision features (Canny edges -> HOG -> FFT) feeding a K-Nearest Neighbors classifier, with a Random Forest trained alongside for comparison.

No deep learning and no GPU required — this is a feature-engineering approach you can run on a laptop.

## Pipeline

1. **Preprocess** — each frame/image is resized to 128x128 and converted to grayscale.
2. **Edge detection** — Canny edge detection isolates the subject's outline from the background.
3. **HOG features** — a Histogram of Oriented Gradients descriptor captures the shape/pose in the edge map.
4. **Frequency transform** — an FFT is applied to the HOG vector, making the representation more robust to small shifts in framing.
5. **Classification** — the feature vector is classified with KNN (the project's namesake model) and a Random Forest, trained and scored side by side.

## Project layout

```
.
├── main.py                  # CLI entry point
├── src/
│   ├── features.py          # edge detection, HOG, FFT
│   ├── data_loading.py       # load labeled data from an image or video folder
│   └── classify.py          # train/evaluate KNN + Random Forest, plots, CSV summary
├── requirements.txt
├── LICENSE
└── outputs.pdf               # example output from an earlier run
```

## Setup

```bash
git clone https://github.com/kavin-57/MotionDetection_KNN.git
cd MotionDetection_KNN
pip install -r requirements.txt
```

## Dataset

This repo doesn't ship a dataset — point it at your own folder of images or short video clips. **Each filename must contain one of the four motion keywords** (case-insensitive), e.g.:

```
data/images/
├── person1_walking.jpg
├── person1_standing.jpg
├── person2_sitting.png
└── person2_running.jpg
```

The same convention applies to video files (`.mp4`, `.avi`, etc.) when using `--source videos`.

## Usage

Classify from a folder of images:
```bash
python main.py --source images --path data/images
```

Classify from a folder of videos (every frame is sampled by default — use `--frame-stride` to subsample):
```bash
python main.py --source videos --path data/videos --frame-stride 5
```

Options:

| Flag | Default | Description |
|---|---|---|
| `--source` | — (required) | `images` or `videos` |
| `--path` | — (required) | Folder of labeled images/videos |
| `--k` | 5 | Number of neighbors for KNN |
| `--frame-stride` | 1 | Sample every Nth frame (videos only) |
| `--output-dir` | `.` | Where plots/CSV are written |

## Output

Each run prints training/test/validation accuracy for both models and writes:

- `confusion_matrix.png` — KNN confusion matrix on the test set
- `model_comparison.png` — KNN vs. Random Forest test accuracy
- `motion_detection_summary.csv` — per-class sample counts across the train/test/validation split

`outputs.pdf` in this repo is a saved example from an earlier run against the author's own dataset.

## Limitations

- With a small, user-supplied dataset, some classes may have too few samples to stratify a train/test/validation split; the code detects this and falls back to a plain random split (and says so).
- HOG is computed with OpenCV's default descriptor parameters (tuned for pedestrian detection), not re-tuned for this specific framing/resolution.
- Each frame is classified independently — there's no temporal modeling across a video clip, so a short, noisy clip can get a few frames misclassified even when the overall motion is clear. A sliding-window majority vote or a sequence model would likely improve on this.

## License

MIT — see [LICENSE](LICENSE).
