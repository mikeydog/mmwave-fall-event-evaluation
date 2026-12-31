from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "assets" / "fig_framework.png"

WIDTH = 2840
HEIGHT = 840


def font(path: str, size: int):
    return ImageFont.truetype(path, size=size)


def main() -> None:
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    bold = font(r"C:\Windows\Fonts\arialbd.ttf", 50)
    regular = font(r"C:\Windows\Fonts\arial.ttf", 36)
    title = font(r"C:\Windows\Fonts\arialbd.ttf", 46)

    blocks = [
        (
            40,
            "Point-cloud input",
            ["mm-ADL + mm-ADL-Home", "synchronized 3-D radar points"],
            "#DCE8F3",
            "#1F4E79",
        ),
        (
            740,
            "Windowing",
            ["20 FPS alignment", "40 frames, 0.2-s stride"],
            "#DDEFE6",
            "#2E6B4F",
        ),
        (
            1440,
            "Lightweight models",
            ["RF: 99-D statistics", "CNN: 26k parameters"],
            "#F5E8D3",
            "#9A5B13",
        ),
        (
            2140,
            "Event decision",
            ["causal score thresholding", "2 windows + 1.0 s merging"],
            "#E6E0F0",
            "#5B3F88",
        ),
    ]

    y0, y1 = 190, 590
    for x, heading, details, fill, outline in blocks:
        draw.rounded_rectangle(
            (x, y0, x + 600, y1),
            radius=28,
            fill=fill,
            outline=outline,
            width=5,
        )
        draw.text(
            (x + 300, y0 + 75),
            heading,
            font=bold,
            fill="#111111",
            anchor="mm",
        )
        for index, line in enumerate(details):
            draw.text(
                (x + 300, y0 + 205 + index * 72),
                line,
                font=regular,
                fill="#222222",
                anchor="mm",
            )

    for left_x in (640, 1340, 2040):
        draw.line(
            (left_x, (y0 + y1) // 2, left_x + 100, (y0 + y1) // 2),
            fill="#5A5A5A",
            width=8,
        )
        draw.polygon(
            [
                (left_x + 100, (y0 + y1) // 2),
                (left_x + 68, (y0 + y1) // 2 - 28),
                (left_x + 68, (y0 + y1) // 2 + 28),
            ],
            fill="#5A5A5A",
        )

    draw.text(
        (WIDTH / 2, 80),
        "Unified subject-independent and event-level evaluation pipeline",
        font=title,
        fill="#111111",
        anchor="mm",
    )
    draw.text(
        (WIDTH / 2, 690),
        "Protocols: LOSO, LORO, leave-one-record, and zero-shot cross-environment",
        font=regular,
        fill="#333333",
        anchor="mm",
    )
    draw.text(
        (WIDTH / 2, 750),
        "Primary event metrics: recall, false alarms per hour, detection delay",
        font=regular,
        fill="#333333",
        anchor="mm",
    )

    image.save(OUTPUT, dpi=(300, 300), optimize=True)
    print(OUTPUT)


if __name__ == "__main__":
    main()
