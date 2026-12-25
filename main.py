"""Motion pattern classification from images or video using HOG + FFT features.

Usage:
    python main.py --source images --path data/images
    python main.py --source videos --path data/videos --frame-stride 5
"""
import argparse

from src.data_loading import load_from_images, load_from_videos
from src.classify import train_and_evaluate


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["images", "videos"], required=True)
    parser.add_argument("--path", required=True, help="Folder of labeled images or videos")
    parser.add_argument("--frame-stride", type=int, default=1, help="Sample every Nth frame (videos only)")
    parser.add_argument("--k", type=int, default=5, help="Number of neighbors for KNN")
    parser.add_argument("--output-dir", default=".", help="Where to write plots and the summary CSV")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.source == "images":
        X, y = load_from_images(args.path)
    else:
        X, y = load_from_videos(args.path, frame_stride=args.frame_stride)

    if len(X) == 0:
        print(
            "No valid motion data was collected. Check that filenames contain "
            "one of: walking, standing, sitting, running."
        )
        return

    train_and_evaluate(X, y, k=args.k, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
