#!/usr/bin/env python3
"""Render OpenAI's original MRC figures as high-resolution PNGs.

Run: python 05-plot.py
Requires PyMuPDF and network access. Outputs go to the part's images/ directory.

Source: https://openai.com/index/mrc-supercomputer-networking/
The diagrams are preserved; their headings move to the chapter captions.
"""

from pathlib import Path
from urllib.request import urlopen

import fitz

ASSET_BASE = "https://images.ctfassets.net/kftzwdyauwt9/"
FIGURES = {
    "05-flow-collision.png": (
        "2Amv4FWRbv6EAI4PqTtUd6/ea33aef009c0b317bf8cd9eeebb3622a/"
        "Diagram_2_-_desktop_-_light.svg"
    ),
    "05-multipathing.png": (
        "6o8SiUEq5zJnWw7qDwJ5ur/e92de63c6f6fa65555275b6ef48997b9/"
        "Diagram_3_-_desktop_-_light.svg"
    ),
}
WIDTH = 3840


def main():
    output = Path(__file__).resolve().parent.parent / "images"
    output.mkdir(parents=True, exist_ok=True)
    for filename, asset in FIGURES.items():
        with urlopen(ASSET_BASE + asset, timeout=60) as response:
            svg = response.read()
        with fitz.open(stream=svg, filetype="svg") as document:
            page = document[0]
            scale = WIDTH / page.rect.width
            # Move the heading into the chapter caption; keep the diagram intact.
            diagram = fitz.Rect(0, 50, page.rect.width, page.rect.height)
            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(scale, scale), clip=diagram, alpha=False
            )
            pixmap.save(output / filename)
            print(f"{filename}: {pixmap.width} x {pixmap.height}")


if __name__ == "__main__":
    main()
