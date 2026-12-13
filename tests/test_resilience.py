import ctypes
from ctypes import wintypes
import errno
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import queue
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import fitz

from pdfscanfix_app import App
from pdfscanfix_core import AppError, Settings
from pdfscanfix_deskew_engine import DeskewResult, retry_deskew
from pdfscanfix_worker import ProcessingJob, process_document, run_worker


class ProcessResilienceTests(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(tempfile.TemporaryDirectory(prefix='보정 검증 ', dir='.'))
        self.directory = Path(self.folder).resolve()
        self.enterContext(patch.dict(os.environ, {'LOCALAPPDATA': self.folder}))
        self.source = self.directory / '입력 문서.pdf'
        self.temp = tempfile.TemporaryDirectory(prefix='.pdfscanfix-', dir=self.directory)
        self.addCleanup(self.temp.cleanup)
        self.staging = Path(self.temp.name) / 'staged.pdf'

    def document(self, *, pages=1, encrypted=False):
        with fitz.open() as document:
            for index in range(1, pages + 1):
                page = document.new_page(width=144, height=216)
                page.insert_text((20, 40), f'Preserve page {index}')
            options = {}
            if encrypted:
                options = dict(encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw='fixture-owner', user_pw='fixture-user')
            document.save(self.source, **options)
        return hashlib.sha256(self.source.read_bytes()).hexdigest()

    def spawn(self, *, cancel_at_first_page=False):
        ctx = mp.get_context('spawn')
        receiver, sender = ctx.Pipe(duplex=False)
        previews, stop = ctx.Queue(maxsize=3), ctx.Event()
        job = ProcessingJob(
            (str(self.source),),
            Settings(horizontal=False, vertical=False, photo=False, edge=False, deskew=False,
                     sharpen=True, output_dpi=600),
            str(self.staging),
        )
        token = uuid4().hex
        process = ctx.Process(target=run_worker, args=(job, sender, previews, stop, token))
        process.start()
        sender.close()

        def close_worker_if_needed():
            if self.state.process is not None:
                if process.is_alive():
                    process.terminate()
                process.join()
                process.close()
                receiver.close()
                previews.close()

        self.completed, self.errors, self.returned_home = [], [], []
        self.state = SimpleNamespace(
            process=process, reader=receiver, previews=previews,
            page_bar=SimpleNamespace(stop=lambda: None), terminal=None,
            cancel_at=None, staging=self.staging, source=SimpleNamespace(directory=self.directory),
            output_name=self.source.name, temp=self.temp, token=token, closing=False, count=1,
            home=lambda: self.returned_home.append(True), notice=lambda _title, message: self.errors.append(message),
            overall=SimpleNamespace(configure=lambda **_options: None),
            overall_text=SimpleNamespace(configure=lambda **_options: None),
            status=SimpleNamespace(configure=lambda **_options: None),
            root=SimpleNamespace(after=lambda _time, callback, *args: callback(*args)),
            complete=self.completed.append,
        )
        self.addCleanup(close_worker_if_needed)
        events = []
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if not receiver.poll(0.1):
                if not process.is_alive():
                    break
                continue
            try:
                packet = receiver.recv()
            except EOFError:
                break
            events.append(packet)
            if cancel_at_first_page and packet[0] == 'complete_page' and packet[1] == 1:
                self.state.cancel_at = time.monotonic()
                stop.set()
            if packet[0] in {'ready', 'cancelled', 'error'}:
                self.state.terminal = (packet[0], packet[1] if len(packet) > 1 else None)
                break
        process.join(max(0, deadline - time.monotonic()))
        self.assertEqual(process.exitcode, 0)
        self.assertIsNotNone(self.state.terminal)
        return events

    def finish(self):
        App.finish_job(self.state)
        self.assertIsNone(self.state.process)
        self.assertFalse(Path(self.temp.name).exists())

    def assert_original(self, expected_hash):
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), expected_hash)

    def test_spawn_completion_preserves_original_and_numbers_existing_name(self):
        original_hash = self.document(pages=2)
        events = self.spawn()

        self.assertEqual(events[-2:], [('saving', 2), ('ready',)])
        self.assertTrue(self.staging.is_file())
        self.finish()

        expected = self.directory / '입력 문서 (1).pdf'
        self.assertEqual(self.completed, [expected])
        self.assertEqual(self.errors, [])
        self.assert_original(original_hash)
        with fitz.open(expected) as corrected:
            self.assertEqual(len(corrected), 2)
            self.assertEqual(corrected[0].get_images()[0][2:4], (1200, 1800))

    def test_cancel_after_first_page_discards_staging_and_leaves_source(self):
        original_hash = self.document(pages=8)
        events = self.spawn(cancel_at_first_page=True)

        self.assertIn(('complete_page', 1, 8), events)
        self.assertEqual(events[-1], ('cancelled',))
        self.assertTrue(self.staging.is_file())
        self.finish()

        self.assertEqual(self.completed, [])
        self.assertEqual(self.errors, [])
        self.assertEqual(list(self.directory.glob('*.pdf')), [self.source])
        self.assert_original(original_hash)

    def test_blocked_staging_path_reports_storage_error_and_discards_staging(self):
        original_hash = self.document()
        self.staging.mkdir()
        self.spawn()
        self.finish()

        self.assertEqual(self.completed, [])
        self.assertEqual(len(self.errors), 1)
        self.assertIn('저장', self.errors[0])
        self.assertNotIn('Traceback', self.errors[0])
        self.assertEqual(list(self.directory.glob('*.pdf')), [self.source])
        self.assert_original(original_hash)

    def test_disk_full_during_staged_write_has_space_guidance(self):
        original_hash = self.document()
        options = Settings(horizontal=False, vertical=False, photo=False, edge=False, deskew=False, sharpen=False)
        job = ProcessingJob((str(self.source),), options, str(self.staging))

        with (patch('pdfscanfix_worker.insert_staged_page', side_effect=OSError(errno.ENOSPC, 'fixture disk full')),
              self.assertLogs('pdfscanfix_worker', level='ERROR') as diagnostics):
            with self.assertRaisesRegex(AppError, '저장 공간이 부족합니다'):
                process_document(job, lambda *_args: None)

        self.assertNotIn('fixture disk full', ''.join(diagnostics.output))
        self.assertFalse(self.staging.exists())
        self.assert_original(original_hash)

    def test_encrypted_source_reports_read_failure_without_staging(self):
        original_hash = self.document(encrypted=True)
        self.spawn()
        self.assertFalse(self.staging.exists())
        self.finish()

        self.assertEqual(self.completed, [])
        self.assertEqual(len(self.errors), 1)
        self.assertIn('암호', self.errors[0])
        self.assert_original(original_hash)

    @unittest.skipUnless(os.name == 'nt', 'Windows file sharing semantics')
    def test_no_share_input_lock_reports_read_error(self):
        original_hash = self.document()
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        open_handle = kernel.CreateFileW
        open_handle.restype = wintypes.HANDLE
        open_handle.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        read_access, no_share, open_existing, normal_attributes = 0x80000000, 0, 3, 0x80
        handle = open_handle(str(self.source), read_access, no_share, None, open_existing, normal_attributes, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        try:
            self.spawn()
        finally:
            kernel.CloseHandle(handle)
        self.assertFalse(self.staging.exists())
        self.finish()

        self.assertEqual(self.completed, [])
        self.assertEqual(len(self.errors), 1)
        self.assertIn('읽을 권한', self.errors[0])
        self.assert_original(original_hash)


def measured(angle):
    return DeskewResult(angle, 0.9, True)


def unmeasured():
    return DeskewResult(None, 0.0, False, 'Unavailable')


class DeskewRetryTests(unittest.TestCase):
    def test_three_measurement_retries_leave_one_correction_and_five_extra_attempts(self):
        base = object()
        steps = []
        observations = iter([unmeasured()] * 3 + [measured(a) for a in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)])

        def rotate(frame, angle):
            self.assertIs(frame, base)
            steps.append(angle)
            return object()

        _, total, _, _, passes, _, measure_retries = retry_deskew(
            base, lambda _frame: next(observations), rotate, 0.15, 5.0,
        )

        self.assertEqual(measure_retries, 3)
        self.assertEqual(len(passes), 6)
        self.assertTrue(all(entry['accepted'] for entry in passes))
        self.assertEqual([round(a, 2) for a in steps], [0.9, 1.7, 2.4, 3.0, 3.5, 3.9])
        self.assertAlmostEqual(total, 3.9)

    def test_reversed_residual_can_be_corrected_from_original(self):
        base = object()
        observations = iter([measured(0.8), measured(-0.35), measured(0.10)])
        steps = []

        def rotate(frame, angle):
            self.assertIs(frame, base)
            steps.append(angle)
            return object()

        _, total, _, residual, passes, _, _ = retry_deskew(
            base, lambda _frame: next(observations), rotate, 0.15, 5.0,
        )

        self.assertTrue(all(entry['accepted'] for entry in passes))
        self.assertEqual([round(a, 2) for a in steps], [0.8, 0.45])
        self.assertAlmostEqual(total, 0.45)
        self.assertAlmostEqual(residual.angle, 0.10)

    def test_worsened_and_unmeasured_candidates_keep_last_verified_image(self):
        base = object()
        frames = [object(), object(), object()]
        results = iter(frames)
        observations = iter([measured(1.0), measured(0.42), measured(0.55)] + [unmeasured()] * 4)

        output, total, _, residual, passes, _, retries = retry_deskew(
            base, lambda _frame: next(observations), lambda _frame, _angle: next(results),
            0.15, 5.0, max_retries=2,
        )

        self.assertIs(output, frames[0])
        self.assertEqual(residual.angle, 0.42)
        self.assertEqual([entry['accepted'] for entry in passes], [True, False, False])
        self.assertEqual(total, 1.0)
        self.assertEqual(retries, 3)


class AppPollingTests(unittest.TestCase):
    def test_closed_pipe_during_final_poll_still_finishes_dead_worker(self):
        app = App.__new__(App)
        app.process = SimpleNamespace(is_alive=lambda: False)
        app.reader = SimpleNamespace(poll=Mock(side_effect=(False, BrokenPipeError('child exited'))))
        app.previews = SimpleNamespace(get_nowait=Mock(side_effect=queue.Empty))
        app.cancel_at = app.terminal = None
        app.resume_frames_at = 0
        app.finish_job = Mock()

        app.poll()

        app.finish_job.assert_called_once_with()
