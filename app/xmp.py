"""Safe XMP sidecar reading and writing compatible with Capture One 20."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

NS_X = "adobe:ns:meta/"
NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
NS_XMP = "http://ns.adobe.com/xap/1.0/"

ET.register_namespace("x", NS_X)
ET.register_namespace("rdf", NS_RDF)
ET.register_namespace("xmp", NS_XMP)

DECISION_TO_XMP = {
    "best": (5, "Green"),
    "ok": (None, None),
    "duplicate": (3, "Yellow"),
    "reject": (1, "Red"),
}


def sidecar_path_for(image_path: Path) -> Path:
    return image_path.with_suffix(".xmp")


def read_xmp_decision(image_path: Path) -> Optional[str]:
    """Read existing rating/label from an .xmp sidecar if present."""
    xmp = sidecar_path_for(image_path)
    if not xmp.is_file():
        return None
    try:
        tree = ET.parse(xmp)
        root = tree.getroot()
        desc = root.find(f".//{{{NS_RDF}}}Description")
        if desc is None:
            return None
        label = desc.attrib.get(f"{{{NS_XMP}}}Label")
        rating = desc.attrib.get(f"{{{NS_XMP}}}Rating")
        if label == "Red" or rating == "1":
            return "reject"
        if label == "Yellow" or rating == "3":
            return "duplicate"
        if label == "Green" or rating == "5":
            return "best"
    except Exception:
        return None
    return None


def write_xmp_decision(image_path: Path, decision: str) -> Optional[Path]:
    """Write or update XMP Rating and Label without touching original RAWs."""
    rating, label = DECISION_TO_XMP.get(decision, (None, None))
    xmp = sidecar_path_for(image_path)

    if rating is None and label is None and not xmp.is_file():
        return None

    if xmp.is_file():
        try:
            tree = ET.parse(xmp)
            root = tree.getroot()
        except Exception:
            root = _new_xmp_root()
            tree = ET.ElementTree(root)
    else:
        root = _new_xmp_root()
        tree = ET.ElementTree(root)

    rdf = root.find(f"{{{NS_RDF}}}RDF")
    if rdf is None:
        rdf = ET.SubElement(root, f"{{{NS_RDF}}}RDF")

    desc = rdf.find(f"{{{NS_RDF}}}Description")
    if desc is None:
        desc = ET.SubElement(rdf, f"{{{NS_RDF}}}Description", {f"{{{NS_RDF}}}about": ""})

    rating_key = f"{{{NS_XMP}}}Rating"
    label_key = f"{{{NS_XMP}}}Label"

    if rating is not None:
        desc.attrib[rating_key] = str(rating)
    else:
        desc.attrib.pop(rating_key, None)

    if label is not None:
        desc.attrib[label_key] = label
    else:
        desc.attrib.pop(label_key, None)

    tmp = xmp.with_suffix(".xmp.tmp")
    tree.write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, xmp)
    return xmp


def _new_xmp_root() -> ET.Element:
    root = ET.Element(f"{{{NS_X}}}xmpmeta")
    rdf = ET.SubElement(root, f"{{{NS_RDF}}}RDF")
    ET.SubElement(rdf, f"{{{NS_RDF}}}Description", {f"{{{NS_RDF}}}about": ""})
    return root
