"""Two real threads: a cleanup that is unloading while a job calls start_model().

Run inside the image with the patched tree on PYTHONPATH. Exit 0 when the job ends up with a
model that was NOT the one being unloaded, exit 1 when it is handed the unloading one.
"""

import sys
import threading
import time

import faster_whisper

import subgen


class Model:
    def __init__(self, name):
        self.name = name
        self.unloaded = False
        self.model = self

    def unload_model(self):
        time.sleep(1.0)
        self.unloaded = True


old = Model("old")
subgen.model = old
subgen.transcribe_backend = "faster-whisper"
subgen.transcribe_device = "cpu"
subgen.clear_vram_on_complete = True
subgen._preload_cuda_libraries = lambda: None
subgen._model_on_disk = lambda: True
faster_whisper.WhisperModel = lambda *a, **k: Model("new")

cleanup = threading.Thread(target=subgen.perform_model_cleanup)
cleanup.start()
time.sleep(0.3)  # the cleanup has read "idle" and is inside the unload
subgen.start_model()
got = subgen.model
cleanup.join()
print(
    "job got:",
    getattr(got, "name", got),
    "| unloaded:",
    getattr(got, "unloaded", None),
    "| model now:",
    getattr(subgen.model, "name", subgen.model),
)
ok = got is not None and got is not old and not got.unloaded and subgen.model is got
print("RESULT:", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
