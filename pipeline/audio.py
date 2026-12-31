import glob
import os
import sys
from pathlib import Path

root_dir = str(Path(__file__).resolve().parent.parent)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from ingestion.audio import transcribe_video


if __name__ == "__main__":
    video_path = sys.argv[1] if len(sys.argv) > 1 else None
    if not video_path:
        candidates = sorted(glob.glob("data/raw/*.mp4"))
        video_path = candidates[0] if candidates else "data/raw/meeting.mp4"

    output_path = "data/processed/transcript.json"
    if not os.path.exists(video_path):
        print(f"Error: {video_path} does not exist. Place a talk video in data/raw/.")
    else:
        transcribe_video(video_path, output_path)
