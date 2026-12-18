"""Unit tests for sharpness/burst grouping, night tolerance, and XMP sidecar export."""

from __future__ import annotations

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from app.analyzer import PhotoMetrics, analyze_image, group_and_suggest
from app.xmp import read_xmp_decision, write_xmp_decision


class TestAnalyzerAndXmp(unittest.TestCase):
    def test_sharp_beats_blurry_in_burst(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sharp_path = tmp / "IMG_001.jpg"
            blurry_path = tmp / "IMG_002.jpg"

            img = Image.new("RGB", (800, 600), (20, 20, 20))
            draw = ImageDraw.Draw(img)
            for x in range(40, 760, 24):
                draw.rectangle([x, 80, x + 10, 520], fill=(240, 240, 240))
            img.save(sharp_path, quality=95)

            blurred = img.filter(ImageFilter.GaussianBlur(radius=6))
            blurred.save(blurry_path, quality=95)

            m_sharp = analyze_image(sharp_path)
            m_blur = analyze_image(blurry_path)
            m_blur.timestamp = m_sharp.timestamp + 0.5

            self.assertGreater(m_sharp.sharpness, m_blur.sharpness * 2)
            grouped = group_and_suggest([m_blur, m_sharp])
            by_name = {g["filename"]: g for g in grouped}
            self.assertEqual(by_name["IMG_001.jpg"]["burst_id"], by_name["IMG_002.jpg"]["burst_id"])
            self.assertEqual(by_name["IMG_001.jpg"]["suggestion"], "best")
            self.assertEqual(by_name["IMG_002.jpg"]["suggestion"], "reject")

    def test_tripod_shots_not_grouped_by_default(self) -> None:
        m1 = PhotoMetrics(
            path="a.arw", filename="a.arw", timestamp=100.0, width=1600, height=1080,
            sharpness=200.0, subject_sharpness=200.0, face_count=0, person_count=0, animal_count=0,
            face_sharpness=None, face_visibility=0.0, face_box=None, person_box=None,
            animal_box=None, animal_label=None, focus_source="sharpness_map", focus_x=0.5,
            focus_y=0.5, is_night=True, misfocus=False, blurry=False, dhash=123456789,
        )
        m2 = PhotoMetrics(
            path="b.arw", filename="b.arw", timestamp=108.0, width=1600, height=1080,
            sharpness=210.0, subject_sharpness=210.0, face_count=0, person_count=0, animal_count=0,
            face_sharpness=None, face_visibility=0.0, face_box=None, person_box=None,
            animal_box=None, animal_label=None, focus_source="sharpness_map", focus_x=0.5,
            focus_y=0.5, is_night=True, misfocus=False, blurry=False, dhash=123456789,
        )
        default_grouped = group_and_suggest([m1, m2], burst_gap_sec=2.5, group_static_dups=False)
        self.assertIsNone(default_grouped[0]["burst_id"])
        self.assertIsNone(default_grouped[1]["burst_id"])

        static_grouped = group_and_suggest([m1, m2], burst_gap_sec=2.5, group_static_dups=True)
        self.assertIsNotNone(static_grouped[0]["burst_id"])
        self.assertEqual(static_grouped[0]["burst_id"], static_grouped[1]["burst_id"])

    def test_sharp_duplicate_not_marked_reject_by_outlier(self) -> None:
        m_high = PhotoMetrics(
            path="high.arw", filename="high.arw", timestamp=100.0, width=1600, height=1080,
            sharpness=600.0, subject_sharpness=600.0, face_count=0, person_count=0, animal_count=0,
            face_sharpness=None, face_visibility=0.0, face_box=None, person_box=None,
            animal_box=None, animal_label=None, focus_source="sharpness_map", focus_x=0.5,
            focus_y=0.5, is_night=False, misfocus=False, blurry=False, dhash=999999,
        )
        m_good = PhotoMetrics(
            path="good.arw", filename="good.arw", timestamp=100.5, width=1600, height=1080,
            sharpness=220.0, subject_sharpness=220.0, face_count=0, person_count=0, animal_count=0,
            face_sharpness=None, face_visibility=0.0, face_box=None, person_box=None,
            animal_box=None, animal_label=None, focus_source="sharpness_map", focus_x=0.5,
            focus_y=0.5, is_night=False, misfocus=False, blurry=False, dhash=999999,
        )
        grouped = group_and_suggest([m_high, m_good], blur_threshold=82.0)
        by_name = {g["filename"]: g for g in grouped}
        self.assertEqual(by_name["high.arw"]["suggestion"], "best")
        self.assertEqual(by_name["good.arw"]["suggestion"], "duplicate")
        self.assertFalse(by_name["good.arw"]["blurry"])

    def test_burst_prefers_sharp_with_visible_face(self) -> None:
        m_back = PhotoMetrics(
            path="back.arw", filename="back.arw", timestamp=100.0, width=1080, height=1616,
            sharpness=260.0, subject_sharpness=260.0, face_count=0, person_count=1, animal_count=0,
            face_sharpness=None, face_visibility=0.1, face_box=None, person_box=[0.3, 0.3, 0.2, 0.3],
            animal_box=None, animal_label=None, focus_source="person", focus_x=0.4, focus_y=0.4,
            is_night=False, misfocus=False, blurry=False, dhash=55555,
        )
        m_profile = PhotoMetrics(
            path="profile.arw", filename="profile.arw", timestamp=100.4, width=1080, height=1616,
            sharpness=240.0, subject_sharpness=240.0, face_count=1, person_count=1, animal_count=0,
            face_sharpness=240.0, face_visibility=0.85, face_box=[0.38, 0.32, 0.06, 0.08],
            person_box=[0.3, 0.3, 0.2, 0.3], animal_box=None, animal_label=None,
            focus_source="face", focus_x=0.41, focus_y=0.36, is_night=False,
            misfocus=False, blurry=False, dhash=55555,
        )
        grouped = group_and_suggest([m_back, m_profile])
        by_name = {g["filename"]: g for g in grouped}
        self.assertEqual(by_name["profile.arw"]["suggestion"], "best")
        self.assertEqual(by_name["back.arw"]["suggestion"], "duplicate")

    def test_multithreaded_analyze_does_not_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            paths = []
            for i in range(16):
                p = tmp / f"IMG_{i:02d}.jpg"
                img = Image.new("RGB", (600, 400), (40 + i, 80, 120))
                ImageDraw.Draw(img).rectangle([100, 80, 300, 300], fill=(230, 230, 230))
                img.save(p, quality=90)
                paths.append(p)
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(analyze_image, paths))
            self.assertEqual(len(results), 16)

    def test_review_and_folder_done_tracking(self) -> None:
        import app.main as main_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_cache = main_mod.CACHE_BASE
            main_mod.CACHE_BASE = tmp / ".cache"
            try:
                folder = tmp / "2026-01 Test"
                folder.mkdir()
                (folder / "a.arw").write_bytes(b"")
                (folder / "b.arw").write_bytes(b"")
                items = [
                    {"path": str(folder / "a.arw"), "burst_id": "B001", "decision": "best", "reviewed": False},
                    {"path": str(folder / "b.arw"), "burst_id": "B001", "decision": "duplicate", "reviewed": False},
                ]
                main_mod._save_state_to_cache(folder, items)
                with main_mod._state_lock:
                    main_mod._scan_state["folder"] = str(folder)
                    main_mod._scan_state["items"] = [dict(i) for i in items]

                main_mod.mark_reviewed(main_mod.MarkReviewedRequest(burst_id="B001", reviewed=True))
                summary = main_mod._summarize_cached_state(folder)
                self.assertEqual(summary["bursts_total"], 1)
                self.assertEqual(summary["bursts_done"], 1)

                meta = main_mod.set_folder_done(main_mod.FolderDoneRequest(folder=str(folder), done=True))
                self.assertTrue(meta["folder_done"])

                res_miss = main_mod.start_scan(main_mod.ScanRequest(folder=str(folder), only_cached=True))
                # Since state.json exists, only_cached should hit the cache
                self.assertTrue(res_miss["cached"])
                empty_dir = tmp / "2026-02 Empty"
                empty_dir.mkdir()
                res_empty = main_mod.start_scan(main_mod.ScanRequest(folder=str(empty_dir), only_cached=True))
                self.assertFalse(res_empty["cached"])
                self.assertFalse(res_empty["started"])
            finally:
                main_mod.CACHE_BASE = orig_cache

    def test_orient_point_rotations(self) -> None:
        from app.preview import _orient_point

        self.assertEqual(_orient_point(0.2, 0.3, 1), (0.2, 0.3))
        x8, y8 = _orient_point(0.2, 0.3, 8)
        self.assertAlmostEqual(x8, 0.3)
        self.assertAlmostEqual(y8, 0.8)
        x6, y6 = _orient_point(0.2, 0.3, 6)
        self.assertAlmostEqual(x6, 0.7)
        self.assertAlmostEqual(y6, 0.2)

    def test_xmp_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = Path(tmpdir) / "DSC00001.ARW"
            raw_path.write_bytes(b"")

            write_xmp_decision(raw_path, "best")
            self.assertEqual(read_xmp_decision(raw_path), "best")

            write_xmp_decision(raw_path, "reject")
            self.assertEqual(read_xmp_decision(raw_path), "reject")


if __name__ == "__main__":
    unittest.main()
