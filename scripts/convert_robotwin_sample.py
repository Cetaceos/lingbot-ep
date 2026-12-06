"""Convert only selected RoboTwin ZIP episodes to a local LeRobot v3 dataset."""

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


CAMERAS = {
    "head_camera": "observation.images.cam_high",
    "left_camera": "observation.images.cam_left_wrist",
    "right_camera": "observation.images.cam_right_wrist",
}
WIDTH, HEIGHT = 640, 480
JOINTS = [*(f"left_joint_{i}" for i in range(6)), "left_gripper",
          *(f"right_joint_{i}" for i in range(6)), "right_gripper"]


def find_member(archive, relative):
    matches = [name for name in archive.namelist() if name == relative or name.endswith(f"/{relative}")]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one archive member for {relative}, found {len(matches)}")
    return matches[0]


def iter_episode(archive, episode, frame_limit):
    import h5py
    import numpy as np
    from PIL import Image

    path = find_member(archive, f"data/episode{episode}.hdf5")
    instruction_path = find_member(archive, f"instructions/episode{episode}.json")
    candidates = json.loads(archive.read(instruction_path))["seen"]
    task = next((text.strip() for text in candidates if isinstance(text, str) and text.strip()), None)
    if task is None:
        raise ValueError(f"Episode {episode} has no usable seen instruction")

    with h5py.File(io.BytesIO(archive.read(path)), "r") as raw:
        joints = raw["joint_action"]
        left_arm, right_arm = joints["left_arm"], joints["right_arm"]
        left_gripper, right_gripper = joints["left_gripper"], joints["right_gripper"]
        count = len(left_arm)
        if count < 2 or any(len(part) != count for part in (right_arm, left_gripper, right_gripper)):
            raise ValueError(f"Episode {episode} has inconsistent joint trajectories")
        frames = count - 1 if frame_limit is None else min(count - 1, frame_limit)
        positions = np.concatenate((
            left_arm[:frames + 1], left_gripper[:frames + 1].reshape(-1, 1),
            right_arm[:frames + 1], right_gripper[:frames + 1].reshape(-1, 1),
        ), axis=1).astype(np.float32)
        if positions.shape != (frames + 1, len(JOINTS)) or not np.isfinite(positions).all():
            raise ValueError(f"Episode {episode} does not contain valid 14-D ALOHA joints")
        images = {target: raw[f"observation/{sensor}/rgb"] for sensor, target in CAMERAS.items()}
        if any(len(camera) < frames for camera in images.values()):
            raise ValueError(f"Episode {episode} has fewer camera frames than joint observations")

        for i in range(frames):
            frame = {"observation.state": positions[i], "action": positions[i + 1], "task": task}
            for sensor, encoded in images.items():
                with Image.open(io.BytesIO(bytes(encoded[i]))) as image:
                    rgb = image.convert("RGB")
                    if rgb.size != (WIDTH, HEIGHT):
                        rgb = rgb.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
                    frame[sensor] = np.asarray(rgb)
            yield frame


def convert(archive_path, output, episodes, frame_limit):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {key: {"dtype": "float32", "shape": (len(JOINTS),), "names": JOINTS}
                for key in ("observation.state", "action")}
    features.update({key: {"dtype": "image", "shape": (HEIGHT, WIDTH, 3),
                           "names": ["height", "width", "channels"]}
                     for key in CAMERAS.values()})

    with ZipFile(archive_path) as archive:
        for episode in episodes:
            find_member(archive, f"data/episode{episode}.hdf5")
            find_member(archive, f"instructions/episode{episode}.json")
        dataset = LeRobotDataset.create(
            repo_id="local/robotwin_validation", root=output, robot_type="aloha-agilex",
            fps=30, features=features, use_videos=False, video_backend="pyav",
        )
        try:
            for episode in episodes:
                count = 0
                for frame in iter_episode(archive, episode, frame_limit):
                    dataset.add_frame(frame)
                    count += 1
                dataset.save_episode()
                print(f"Saved source episode {episode}: {count} frames", flush=True)
        finally:
            dataset.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--frame-limit", type=int, default=64)
    args = parser.parse_args()
    if min(args.episodes) < 0 or len(set(args.episodes)) != len(args.episodes) or args.frame_limit < 1:
        parser.error("Episode IDs must be distinct and nonnegative. The frame limit must be positive.")
    if not args.zip.is_file():
        parser.error(f"RoboTwin ZIP not found: {args.zip}")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Select a fresh directory.")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary).resolve() / "dataset"
        if staging.parent.parent != output.parent:
            raise RuntimeError(f"Unexpected staging directory: {staging}")
        convert(args.zip, staging, args.episodes, args.frame_limit)
        staging.rename(output)
    print(f"LeRobot dataset: {output}", flush=True)


if __name__ == "__main__":
    main()
