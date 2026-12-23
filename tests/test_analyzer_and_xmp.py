"""Unit tests for sharpness/burst grouping, night tolerance, and XMP sidecar export."""

from __future__ import annotations

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from app.analyzer import (
    PhotoMetrics,
    analyze_image,
    compute_histogram_and_clipping,
    group_and_suggest,
    merge_burst_with_previous,
    split_burst_items,
)
from app.preview import (
    _extract_iso,
    _format_aperture,
    _format_exposure_bias,
    _format_focal_length,
    _format_shutter_speed,
)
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

    def test_split_burst_2_and_2_and_standalone(self) -> None:
        metrics = [
            PhotoMetrics(
                path=f"img{i}.arw", filename=f"img{i}.arw", timestamp=100.0 + i * 0.3,
                width=1600, height=1080, sharpness=s, subject_sharpness=s,
                face_count=0, person_count=0, animal_count=0, face_sharpness=None,
                face_visibility=0.0, face_box=None, person_box=None, animal_box=None,
                animal_label=None, focus_source="sharpness_map", focus_x=0.5, focus_y=0.5,
                is_night=False, misfocus=False, blurry=False, dhash=11111,
            )
            for i, s in enumerate([200.0, 150.0, 180.0, 220.0])
        ]
        grouped = group_and_suggest(metrics)
        self.assertTrue(all(it["burst_id"] == "B001" for it in grouped))

        split_burst_items(grouped, "B001", "img2.arw")
        self.assertEqual(grouped[0]["burst_id"], "B001")
        self.assertEqual(grouped[1]["burst_id"], "B001")
        self.assertEqual(grouped[0]["decision"], "best")
        self.assertEqual(grouped[1]["decision"], "duplicate")

        self.assertEqual(grouped[2]["burst_id"], "B001-2")
        self.assertEqual(grouped[3]["burst_id"], "B001-2")
        self.assertEqual(grouped[2]["decision"], "duplicate")
        self.assertEqual(grouped[3]["decision"], "best")

        split_burst_items(grouped, "B001-2", "img3.arw")
        self.assertIsNone(grouped[2]["burst_id"])
        self.assertIsNone(grouped[3]["burst_id"])
        self.assertEqual(grouped[2]["decision"], "ok")
        self.assertEqual(grouped[3]["decision"], "ok")

    def test_split_burst_api_persists_cache(self) -> None:
        import app.main as main_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_cache = main_mod.CACHE_BASE
            main_mod.CACHE_BASE = tmp / ".cache"
            try:
                folder = tmp / "2026-01 SplitTest"
                folder.mkdir()
                items = [
                    {
                        "path": str(folder / f"DSC00{i}.ARW"),
                        "filename": f"DSC00{i}.ARW",
                        "timestamp": 100.0 + i * 0.2,
                        "width": 1600,
                        "height": 1080,
                        "sharpness": 180.0 + i * 10.0,
                        "subject_sharpness": 180.0 + i * 10.0,
                        "face_sharpness": None,
                        "face_visibility": 0.0,
                        "is_night": False,
                        "misfocus": False,
                        "blurry": False,
                        "burst_id": "B001",
                        "burst_size": 4,
                        "is_burst_best": (i == 3),
                        "suggestion": "best" if i == 3 else "duplicate",
                        "decision": "best" if i == 3 else "duplicate",
                        "reviewed": False,
                    }
                    for i in range(4)
                ]
                main_mod._save_state_to_cache(folder, items)
                with main_mod._state_lock:
                    main_mod._scan_state["folder"] = str(folder)
                    main_mod._scan_state["items"] = [dict(i) for i in items]

                res = main_mod.split_burst(
                    main_mod.SplitBurstRequest(burst_id="B001", split_path=str(folder / "DSC002.ARW"))
                )
                self.assertTrue(res["ok"])
                summary = main_mod._summarize_cached_state(folder)
                self.assertEqual(summary["bursts_total"], 2)
            finally:
                main_mod.CACHE_BASE = orig_cache

    def test_exif_formatting_helpers(self) -> None:
        class Ratio:
            def __init__(self, num: int, den: int) -> None:
                self.num = num
                self.den = den

        class FakeTag:
            def __init__(self, val) -> None:
                self.values = [val]

        self.assertEqual(_format_shutter_speed(FakeTag(Ratio(1, 500))), "1/500 s")
        self.assertEqual(_format_shutter_speed(FakeTag(Ratio(13, 10))), "1.3 s")
        self.assertEqual(_format_shutter_speed(FakeTag(Ratio(4, 1))), "4 s")
        self.assertEqual(_format_aperture(FakeTag(Ratio(14, 5))), "f/2.8")
        self.assertEqual(_format_aperture(FakeTag(Ratio(4, 1))), "f/4")
        self.assertEqual(_extract_iso({"EXIF ISOSpeedRatings": FakeTag(800)}), 800)

    def test_list_folders_newest_year_and_month_first(self) -> None:
        import os
        import app.main as main_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_env = os.environ.get("PHOTO_CULLER_ROOT")
            orig_cache = main_mod.CACHE_BASE
            os.environ["PHOTO_CULLER_ROOT"] = str(tmp)
            main_mod.CACHE_BASE = tmp / ".cache"
            try:
                for sub in [
                    "2025/2025-11 Herbst",
                    "2026/2026-01 Schweden",
                    "2026/2026-10 Klettern",
                    "2026/2026-08 Bleau",
                    "2026/2026-08 JuLei",
                ]:
                    (tmp / sub / "Bearbeitet").mkdir(parents=True)

                res = main_mod.list_folders()
                names = [f["name"] for f in res["folders"]]
                self.assertEqual(
                    names,
                    [
                        "2026-10 Klettern",
                        "2026-08 Bleau",
                        "2026-08 JuLei",
                        "2026-01 Schweden",
                        "2025-11 Herbst",
                    ],
                )
            finally:
                main_mod.CACHE_BASE = orig_cache
                if orig_env is None:
                    os.environ.pop("PHOTO_CULLER_ROOT", None)
                else:
                    os.environ["PHOTO_CULLER_ROOT"] = orig_env

    def test_merge_burst_with_previous(self) -> None:
        metrics = [
            PhotoMetrics(
                path=f"img{i}.arw", filename=f"img{i}.arw", timestamp=100.0 + i * 0.3,
                width=1600, height=1080, sharpness=s, subject_sharpness=s,
                face_count=0, person_count=0, animal_count=0, face_sharpness=None,
                face_visibility=0.0, face_box=None, person_box=None, animal_box=None,
                animal_label=None, focus_source="sharpness_map", focus_x=0.5, focus_y=0.5,
                is_night=False, misfocus=False, blurry=False, dhash=11111,
            )
            for i, s in enumerate([200.0, 150.0, 180.0, 220.0])
        ]
        grouped = group_and_suggest(metrics)
        split_burst_items(grouped, "B001", "img2.arw")
        self.assertEqual(grouped[2]["burst_id"], "B001-2")

        _, merged_bid = merge_burst_with_previous(grouped, "img2.arw")
        self.assertEqual(merged_bid, "B001")
        self.assertTrue(all(it["burst_id"] == "B001" for it in grouped))
        self.assertTrue(all(it["burst_size"] == 4 for it in grouped))
        self.assertEqual(grouped[3]["decision"], "best")

    def test_cache_survives_single_deleted_file(self) -> None:
        import app.main as main_mod

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_cache = main_mod.CACHE_BASE
            main_mod.CACHE_BASE = tmp / ".cache"
            try:
                folder = tmp / "2026-01 CacheTest"
                folder.mkdir()
                f1, f2, f3 = folder / "a.arw", folder / "b.arw", folder / "c.arw"
                for f in (f1, f2, f3):
                    f.write_bytes(b"data")
                items = [
                    {"path": str(f1), "burst_id": "B001", "burst_size": 2, "is_burst_best": True, "decision": "best"},
                    {"path": str(f2), "burst_id": "B001", "burst_size": 2, "is_burst_best": False, "decision": "duplicate"},
                    {"path": str(f3), "burst_id": None, "burst_size": 1, "is_burst_best": False, "decision": "ok"},
                ]
                main_mod._save_state_to_cache(folder, items)
                f2.unlink()

                loaded = main_mod._load_state_from_cache(folder)
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertEqual(len(loaded), 2)
                self.assertIsNone(loaded[0]["burst_id"])
                self.assertEqual(loaded[0]["burst_size"], 1)
            finally:
                main_mod.CACHE_BASE = orig_cache

    def test_histogram_clipping_and_extended_exif_helpers(self) -> None:
        import numpy as np

        gray = np.zeros((100, 100), dtype=np.uint8)
        gray[:20, :] = 255  # 20% highlights, 80% shadows
        hist, clip_h, clip_l = compute_histogram_and_clipping(gray)
        self.assertEqual(len(hist), 32)
        self.assertEqual(clip_h, 20.0)
        self.assertEqual(clip_l, 80.0)

        class Ratio:
            def __init__(self, num: int, den: int) -> None:
                self.num = num
                self.den = den

        class FakeTag:
            def __init__(self, val) -> None:
                self.values = [val]

        self.assertEqual(_format_focal_length(FakeTag(Ratio(65, 1))), "65 mm")
        self.assertEqual(_format_exposure_bias(FakeTag(Ratio(3, 10))), "+0.3 EV")
        self.assertEqual(_format_exposure_bias(FakeTag(Ratio(-7, 10))), "-0.7 EV")
        self.assertEqual(_format_exposure_bias(FakeTag(Ratio(0, 10))), "0 EV")

    def test_burst_prefers_open_eyes_over_blink(self) -> None:
        m_blink = PhotoMetrics(
            path="blink.arw", filename="blink.arw", timestamp=100.0, width=1080, height=1616,
            sharpness=250.0, subject_sharpness=250.0, face_count=1, person_count=1, animal_count=0,
            face_sharpness=250.0, face_visibility=0.95, face_box=[0.3, 0.2, 0.2, 0.2],
            person_box=[0.2, 0.1, 0.5, 0.8], animal_box=None, animal_label=None,
            focus_source="face", focus_x=0.4, focus_y=0.3, is_night=False, misfocus=False,
            blurry=False, dhash=77777, eyes_open=False,
        )
        m_open = PhotoMetrics(
            path="open.arw", filename="open.arw", timestamp=100.3, width=1080, height=1616,
            sharpness=240.0, subject_sharpness=240.0, face_count=1, person_count=1, animal_count=0,
            face_sharpness=240.0, face_visibility=0.95, face_box=[0.3, 0.2, 0.2, 0.2],
            person_box=[0.2, 0.1, 0.5, 0.8], animal_box=None, animal_label=None,
            focus_source="face", focus_x=0.4, focus_y=0.3, is_night=False, misfocus=False,
            blurry=False, dhash=77777, eyes_open=True,
        )
        grouped = group_and_suggest([m_blink, m_open])
        by_name = {g["filename"]: g for g in grouped}
        self.assertEqual(by_name["open.arw"]["suggestion"], "best")
        self.assertEqual(by_name["blink.arw"]["suggestion"], "duplicate")

    def test_undo_and_cache_clear_preserves_state(self) -> None:
        import app.main as main_mod
        from app.preview import get_preview_cache_dir

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            orig_cache = main_mod.CACHE_BASE
            main_mod.CACHE_BASE = tmp / ".cache"
            try:
                folder = tmp / "2026-01 UndoTest"
                folder.mkdir()
                f1 = folder / "a.arw"
                f1.write_bytes(b"raw")
                items = [{"path": str(f1), "burst_id": None, "decision": "ok", "reviewed": False}]
                main_mod._save_state_to_cache(folder, items)

                cdir = get_preview_cache_dir(main_mod.CACHE_BASE, folder)
                preview_jpg = cdir / "a_3_0_v2.jpg"
                preview_jpg.write_bytes(b"fake-jpeg-bytes")

                with main_mod._state_lock:
                    main_mod._scan_state["folder"] = str(folder)
                    main_mod._scan_state["items"] = [dict(i) for i in items]
                    main_mod._undo_stack.clear()

                main_mod.update_decision(main_mod.DecisionRequest(path=str(f1), decision="reject"))
                self.assertEqual(main_mod._scan_state["items"][0]["decision"], "reject")

                undo_res = main_mod.undo_last_action()
                self.assertTrue(undo_res["ok"])
                self.assertEqual(undo_res["items"][0]["decision"], "ok")

                clr = main_mod.clear_preview_cache()
                self.assertEqual(clr["deleted"], 1)
                self.assertFalse(preview_jpg.exists())
                self.assertTrue((cdir / "state.json").is_file())
            finally:
                main_mod.CACHE_BASE = orig_cache

    def test_focus_peaking_and_sequence_composite(self) -> None:
        import numpy as np
        from app.preview import apply_focus_peaking
        from app.sequence import build_sequence_composite

        # Sharp vertical stripes should trigger green peaking pixels
        sharp = Image.new("RGB", (200, 120), (30, 30, 30))
        d = ImageDraw.Draw(sharp)
        for x in range(20, 180, 20):
            d.rectangle([x, 20, x + 8, 100], fill=(240, 240, 240))
        peaked = apply_focus_peaking(sharp)
        p_arr = np.asarray(peaked)
        # Green channel should exceed red significantly along peaked edges
        self.assertGreater(int(np.sum((p_arr[:, :, 1].astype(int) - p_arr[:, :, 0].astype(int)) > 80)), 50)

        # Flat image should remain unchanged
        flat = Image.new("RGB", (100, 100), (80, 80, 80))
        self.assertEqual(np.asarray(apply_focus_peaking(flat)).tolist(), np.asarray(flat).tolist())

        # Sequence stroboscope: moving bright square at 3 x positions on static background
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            paths = []
            positions = [30, 110, 190]
            for idx, xpos in enumerate(positions):
                im = Image.new("RGB", (260, 140), (40, 50, 60))
                ImageDraw.Draw(im).rectangle([xpos, 40, xpos + 30, 100], fill=(245, 220, 40))
                p = tmp / f"seq_{idx}.jpg"
                im.save(p, quality=95)
                paths.append(p)
            comp = build_sequence_composite(paths)
            c_arr = np.asarray(comp)
            for xpos in positions:
                patch_mean = float(np.mean(c_arr[55:85, xpos + 5 : xpos + 25, 0]))
                self.assertGreater(patch_mean, 160.0)


if __name__ == "__main__":
    unittest.main()
