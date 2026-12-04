"""Write original tracker frames and their PC capture times for one approved shot."""

import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import shutil
from tempfile import TemporaryDirectory
import time

import cv2


class ShotRecorder:
    def __init__(self):
        self.requests = SimpleQueue()
        self.folder = None
        self.writer = None
        self.timestamps = None
        self.staging = None
        self.frames = 0

    def _event(self, event, **data):
        print("@record " + json.dumps(dict(event=event, folder=str(self.folder), **data)), flush=True)

    def _open(self, frame, fps):
        fps = fps if math.isfinite(fps) and fps >= 1 else 30.0
        size = frame.shape[1], frame.shape[0]
        codec = cv2.VideoWriter_fourcc(*"MJPG")
        self.writer = cv2.VideoWriter(str(self.folder / "camera.avi"), codec, fps, size)
        if not self.writer.isOpened():
            self.writer.release()
            # Some Windows OpenCV backends cannot open paths containing non-ASCII characters.
            self.staging = TemporaryDirectory(prefix="pool_camera_")
            self.writer = cv2.VideoWriter(str(Path(self.staging.name) / "camera.avi"), codec, fps, size)
            if not self.writer.isOpened():
                raise OSError("Could not open the camera video writer")
        self.timestamps = (self.folder / "camera_frames.csv").open("w", encoding="ascii", buffering=1)
        self.timestamps.write("frame,pc_unix_ns\n")

    def capture(self, frame, fps):
        stamp = time.time_ns()
        while True:
            try:
                request = self.requests.get_nowait()
            except Empty:
                break
            if request["action"] == "record":
                self.close()
                self.folder = Path(request["folder"])
            elif Path(request["folder"]) == self.folder:
                self.close()
        if self.folder is None:
            return
        try:
            if self.writer is None:
                self._open(frame, fps)
            self.writer.write(frame)
            self.timestamps.write(f"{self.frames},{stamp}\n")
            self.frames += 1
            if self.frames == 1:
                self._event("started")
        except (cv2.error, OSError, ValueError) as error:
            self._event("error", message=str(error))
            self.close()

    def close(self):
        try:
            if self.writer is not None:
                self.writer.release()
            if self.timestamps is not None:
                self.timestamps.close()
            if self.frames:
                if self.staging is not None:
                    shutil.move(Path(self.staging.name) / "camera.avi", self.folder / "camera.avi")
                self._event("saved", frames=self.frames)
        except (cv2.error, OSError) as error:
            self._event("error", message=str(error))
        finally:
            if self.staging is not None:
                self.staging.cleanup()
            self.folder = self.writer = self.timestamps = self.staging = None
            self.frames = 0
