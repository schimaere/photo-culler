"""Unit tests for sharpness/burst grouping and XMP sidecar export."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from app.analyzer import analyze_image, group_and_suggest
from app.xmp import read_xmp_decision, write_xmp_decision


class TestAnalyzerAndXmp(unittest.TestCase):
    def test_sharp_beats_blurry_in_burst(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sharp_path = tmp / "IMG_001.jpg"
            blurry_path = tmp / "IMG_002.jpg"

            # High-contrast pattern image
            img = Image.new("RGB", (800, 600), (20, 20, 20))
            draw = ImageDraw.Draw(img)
            for x in range(40, 760, 24):
                draw.rectangle([x, 80, x + 10, 520], fill=(240, 240, 240))
            img.save(sharp_path, quality=95)

            blurred = img.filter(ImageFilter.GaussianBlur(radius=6))
            blurred.save(blurry_path, quality=95)

            m_sharp = analyze_image(sharp_path)
            m_blur = analyze_image(blurry_path)
            m_blur.timestamp = m_sharp.timestamp + 0.5  # simulate burst

            self.assertGreater(m_sharp.sharpness, m_blur.sharpness * 2)
            grouped = group_and_suggest([m_blur, m_sharp])
            by_name = {g["filename"]: g for g in grouped}
            self.assertEqual(by_name["IMG_001.jpg"]["burst_id"], by_name["IMG_002.jpg"]["burst_id"])
            self.assertEqual(by_name["IMG_001.jpg"]["suggestion"], "best")
            self.assertEqual(by_name["IMG_002.jpg"]["suggestion"], "reject")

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
