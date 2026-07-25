#!/usr/bin/env python
"""Build a dependency-free SVG checkpoint comparison chart."""

from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "benchmarks"
OUTPUT = ROOT / "assets" / "benchmark_overview.svg"

SERIES = {
    "Perov-5": [
        (500, "benchmark_rtx4070_perov5_steps500_v2.json"),
        (5000, "benchmark_rtx4070_perov5_steps5000.json"),
        (20000, "benchmark_rtx4070_perov5_steps20000.json"),
        (50000, "benchmark_rtx4070_perov5_steps50000.json"),
    ],
    "Carbon-24": [
        (500, "benchmark_rtx4070_carbon_steps500.json"),
        (2000, "benchmark_rtx4070_carbon_steps2000.json"),
        (5000, "benchmark_rtx4070_carbon_steps5000.json"),
        (20000, "benchmark_rtx4070_carbon_steps20000.json"),
        (50000, "benchmark_rtx4070_carbon_steps50000.json"),
    ],
    "MP-20": [
        (500, "benchmark_cloud_mp20_steps500.json"),
        (2000, "benchmark_cloud_mp20_steps2000.json"),
        (5000, "benchmark_cloud_mp20_steps5000.json"),
        (20000, "benchmark_cloud_mp20_steps20000.json"),
    ],
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def x_position(step: int, x0: float, width: float) -> float:
    low, high = math.log10(500), math.log10(50000)
    return x0 + (math.log10(step) - low) / (high - low) * width


def y_position(rate: float, y0: float, height: float) -> float:
    return y0 + height - rate * height


def polyline(points: list[tuple[float, float]], color: str) -> str:
    value = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    circles = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>'
        for x, y in points
    )
    return (
        f'<polyline points="{value}" fill="none" stroke="{color}" '
        f'stroke-width="3" stroke-linejoin="round"/>{circles}'
    )


def main() -> None:
    width, height = 1200, 390
    panel_width, panel_height = 320, 235
    top, left, gap = 95, 80, 55
    valid_color, vun_color = "#2367a3", "#ef7d32"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#263646}'
        '.title{font-size:24px;font-weight:700}.panel{font-size:18px;font-weight:700}'
        '.axis{font-size:12px;fill:#5f6f7f}.legend{font-size:13px}</style>',
        '<text x="600" y="36" text-anchor="middle" class="title">'
        'Generation quality is not monotonic with training steps</text>',
    ]

    for panel_index, (name, runs) in enumerate(SERIES.items()):
        x0 = left + panel_index * (panel_width + gap)
        y0 = top
        parts.append(
            f'<text x="{x0 + panel_width / 2:.1f}" y="{y0 - 22}" '
            f'text-anchor="middle" class="panel">{name}</text>'
        )
        for tick in range(0, 101, 25):
            y = y_position(tick / 100, y0, panel_height)
            parts.append(
                f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + panel_width}" '
                f'y2="{y:.1f}" stroke="#dce4eb" stroke-width="1"/>'
            )
            if panel_index == 0:
                parts.append(
                    f'<text x="{x0 - 10}" y="{y + 4:.1f}" text-anchor="end" '
                    f'class="axis">{tick}%</text>'
                )

        valid_points, vun_points = [], []
        for step, filename in runs:
            summary = load(RESULTS / filename)
            x = x_position(step, x0, panel_width)
            valid_points.append(
                (x, y_position(summary["valid_rate"], y0, panel_height))
            )
            vun_points.append(
                (x, y_position(summary["strict_vun_rate"], y0, panel_height))
            )
            label = f"{step // 1000}k" if step >= 1000 else str(step)
            parts.append(
                f'<text x="{x:.1f}" y="{y0 + panel_height + 22}" '
                f'text-anchor="middle" class="axis">{label}</text>'
            )
        parts.append(polyline(valid_points, valid_color))
        parts.append(polyline(vun_points, vun_color))
        parts.append(
            f'<text x="{x0 + panel_width / 2:.1f}" y="{height - 18}" '
            f'text-anchor="middle" class="axis">training steps (log scale)</text>'
        )

    parts.extend(
        [
            '<line x1="910" y1="53" x2="945" y2="53" stroke="#2367a3" '
            'stroke-width="3"/><circle cx="928" cy="53" r="4" fill="#2367a3"/>',
            '<text x="954" y="58" class="legend">Valid</text>',
            '<line x1="1015" y1="53" x2="1050" y2="53" stroke="#ef7d32" '
            'stroke-width="3"/><circle cx="1033" cy="53" r="4" fill="#ef7d32"/>',
            '<text x="1059" y="58" class="legend">Strict VUN</text>',
            "</svg>",
        ]
    )
    OUTPUT.write_text("".join(parts), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
