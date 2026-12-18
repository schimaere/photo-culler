"""Unit tests for SD/folder import scanning, day grouping, duplicate check, and copying."""

from __future__ import annotations

import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from app.importer import (
    collect_source_media,
    execute_import_selections,
    scan_import_source,
)


def _set_mtime(path: Path, dt: datetime) -> None:
    ts = dt.timestamp()
    os.utime(path, (ts, ts))


class TestImporter(unittest.TestCase):
    def test_sony_card_skips_thmbnl_and_clusters_nearby_days(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            card = tmp / "card"
            dcim = card / "DCIM" / "100MSDCF"
            clip = card / "PRIVATE" / "M4ROOT" / "CLIP"
            thmb = card / "PRIVATE" / "M4ROOT" / "THMBNL"
            pics_root = tmp / "Bilder"
            vids_root = tmp / "Videos"
            dcim.mkdir(parents=True)
            clip.mkdir(parents=True)
            thmb.mkdir(parents=True)

            # Should be ignored because THMBNL only holds video thumbnails
            (thmb / "C0001T01.JPG").write_bytes(b"thumb")

            # Cluster 1: Dec 12 and Dec 14 (2-day gap <= max_day_gap=2)
            p1 = dcim / "DSC00001.ARW"
            p1.write_bytes(b"photo1-data")
            _set_mtime(p1, datetime(2026, 12, 12, 10, 0))

            p2 = dcim / "DSC00002.ARW"
            p2.write_bytes(b"photo2-data-longer")
            _set_mtime(p2, datetime(2026, 12, 14, 15, 0))

            v1 = clip / "C0001.MP4"
            v1.write_bytes(b"video1-bytes")
            _set_mtime(v1, datetime(2026, 12, 14, 16, 0))

            # Cluster 2: Dec 20 (gap of 6 days -> separate group), already imported
            p3 = dcim / "DSC00003.ARW"
            p3.write_bytes(b"already-imported-bytes")
            _set_mtime(p3, datetime(2026, 12, 20, 11, 0))

            existing_dir = pics_root / "2026" / "2026-12 Schon Da"
            existing_dir.mkdir(parents=True)
            (existing_dir / "DSC00003.ARW").write_bytes(b"already-imported-bytes")

            collected = collect_source_media(card)
            collected_names = {p.name for p in collected}
            self.assertNotIn("C0001T01.JPG", collected_names)
            self.assertEqual(collected_names, {"DSC00001.ARW", "DSC00002.ARW", "C0001.MP4", "DSC00003.ARW"})

            scanned = scan_import_source(card, pics_root, vids_root, max_day_gap=2)
            groups = scanned["groups"]
            self.assertEqual(len(groups), 2)

            g1, g2 = groups[0], groups[1]
            self.assertEqual(g1["start_date"], "2026-12-12")
            self.assertEqual(g1["end_date"], "2026-12-14")
            self.assertEqual(g1["photo_count"], 2)
            self.assertEqual(g1["video_count"], 1)
            self.assertFalse(g1["all_imported"])

            self.assertEqual(g2["start_date"], "2026-12-20")
            self.assertTrue(g2["all_imported"])
            self.assertEqual(g2["suggested_name"], "2026-12 Schon Da")

            # Execute import with videos split & Capture One mode ON
            res = execute_import_selections(
                [
                    {
                        "group_id": g1["group_id"],
                        "start_date": g1["start_date"],
                        "year": "2026",
                        "folder_name": "2026-12 Wintertour",
                        "video_folder_name": "2026-12 Wintertour",
                        "files": g1["files"],
                    }
                ],
                pictures_root=pics_root,
                videos_root=vids_root,
                split_videos=True,
                capture_one_mode=True,
                skip_imported=True,
            )
            self.assertEqual(res["copied_photos"], 2)
            self.assertEqual(res["copied_videos"], 1)
            self.assertTrue((pics_root / "2026" / "2026-12 Wintertour" / "DSC00001.ARW").is_file())
            self.assertTrue((pics_root / "2026" / "2026-12 Wintertour" / "Bearbeitet").is_dir())
            self.assertTrue((vids_root / "2026-12 Wintertour" / "C0001.MP4").is_file())
            # Source files untouched (copy only)
            self.assertTrue(p1.is_file())
            self.assertTrue(v1.is_file())

    def test_import_without_capture_one_and_without_video_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / "src"
            pics_root = tmp / "Bilder"
            vids_root = tmp / "Videos"
            src.mkdir()

            p1 = src / "IMG_10.JPG"
            p1.write_bytes(b"jpg-bytes")
            v1 = src / "CLIP_10.MP4"
            v1.write_bytes(b"mp4-bytes")
            _set_mtime(p1, datetime(2026, 12, 18, 9, 0))
            _set_mtime(v1, datetime(2026, 12, 18, 9, 5))

            scanned = scan_import_source(src, pics_root, vids_root)
            g = scanned["groups"][0]
            res = execute_import_selections(
                [
                    {
                        "group_id": g["group_id"],
                        "start_date": g["start_date"],
                        "year": "2026",
                        "folder_name": "2026-12 Ausflug",
                        "files": g["files"],
                    }
                ],
                pictures_root=pics_root,
                videos_root=vids_root,
                split_videos=False,
                capture_one_mode=False,
                skip_imported=True,
            )
            self.assertEqual(res["copied_photos"], 1)
            self.assertEqual(res["copied_videos"], 1)
            target = pics_root / "2026" / "2026-12 Ausflug"
            self.assertTrue((target / "IMG_10.JPG").is_file())
            self.assertTrue((target / "CLIP_10.MP4").is_file())
            self.assertFalse((target / "Bearbeitet").exists())
            self.assertFalse((vids_root / "2026-12 Ausflug").exists())


if __name__ == "__main__":
    unittest.main()
