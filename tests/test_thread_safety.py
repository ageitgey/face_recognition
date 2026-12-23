import os
import subprocess
import sys
import textwrap
import unittest

import numpy as np

from face_recognition import api


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(api.__file__)))

_DETECTOR_CONCURRENCY_PROBE = r'''
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import dlib
import numpy as np

lock = threading.Lock()
detectors = []


class TrackingDetector(object):
    def __init__(self):
        self.active = 0
        self.max_active = 0

    def __call__(self, image, number_of_times_to_upsample):
        with lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.5)
        with lock:
            self.active -= 1
        return []


def make_detector():
    detector = TrackingDetector()
    with lock:
        detectors.append(detector)
    return detector


# Intercept detector creation so the initial module-global detector and any
# per-thread detectors are tracked from the moment face_recognition imports.
dlib.get_frontal_face_detector = make_detector
from face_recognition import api

mode = sys.argv[1]
image = np.zeros((8, 8, 3), dtype=np.uint8)
start = threading.Barrier(2)


def detect():
    start.wait(5)
    if mode == 'public_api':
        result = api.face_locations(image, 0)
    else:
        result = api.face_detector(image, 0)
    if result != []:
        raise AssertionError(result)


with ThreadPoolExecutor(max_workers=2) as pool:
    futures = [pool.submit(detect) for _ in range(2)]
    for future in futures:
        future.result(timeout=5)

if not detectors:
    raise AssertionError('no HOG detector was created')
if not any(d.max_active > 0 for d in detectors):
    raise AssertionError('no detector was exercised')
if not all(d.max_active <= 1 for d in detectors):
    raise AssertionError(
        'A detector instance handled concurrent calls (%s): %r' %
        (mode, [d.max_active for d in detectors]),
    )
'''


class TestThreadSafety(unittest.TestCase):
    def _assert_detector_not_used_concurrently(self, mode):
        env = os.environ.copy()
        pythonpath = env.get('PYTHONPATH')
        env['PYTHONPATH'] = (
            REPO_ROOT if not pythonpath else REPO_ROOT + os.pathsep + pythonpath
        )
        env['PYTHONWARNINGS'] = 'ignore'
        process = subprocess.run(
            [sys.executable, '-c', textwrap.dedent(_DETECTOR_CONCURRENCY_PROBE), mode],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            env=env,
            timeout=30,
        )
        self.assertEqual(process.returncode, 0, process.stdout)

    def test_hog_detector_is_not_used_concurrently_by_multiple_threads(self):
        self._assert_detector_not_used_concurrently('public_api')

    def test_exported_face_detector_is_thread_local(self):
        self._assert_detector_not_used_concurrently('face_detector_attribute')

    def test_replacing_face_detector_after_import_is_honored(self):
        calls = []

        class ReplacementDetector(object):
            def __call__(self, image, number_of_times_to_upsample):
                calls.append(number_of_times_to_upsample)
                return []

        old_detector = api.face_detector
        try:
            api.face_detector = ReplacementDetector()
            result = api.face_locations(np.zeros((8, 8, 3), dtype=np.uint8), 0)
        finally:
            api.face_detector = old_detector

        self.assertEqual(result, [])
        self.assertEqual(calls, [0])
