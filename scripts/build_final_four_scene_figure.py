#!/usr/bin/env python3
"""Build a 2x2 figure from four previously rendered sharing-level images."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

SCENES = [
    ('frame_candidates/coffee_martini_frame150.png', '(a) Coffee Martini'),
    ('six_scene_selection/cook_spinach_frame216_cam00_sharing_levels.png', '(b) Cook Spinach'),
    ('six_scene_selection/cut_roasted_beef_frame216_cam00_sharing_levels.png', '(c) Cut Roasted Beef'),
    ('frame_candidates/flame_salmon_frame075.png', '(d) Flame Salmon'),
]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--font', default='/System/Library/Fonts/Supplemental/Times New Roman.ttf')
    args = p.parse_args()
    label_font = ImageFont.truetype(args.font, 70)
    legend_font = ImageFont.truetype(args.font, 58)
    w, h, margin, gap, label_h = 1344, 1008, 24, 28, 112
    cw = 2 * margin + 2 * w + gap
    canvas = Image.new('RGB', (cw, 2 * (h + label_h) + 110), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (path, label) in enumerate(SCENES):
        source = args.base / path
        if not source.is_file():
            alternatives = {'frame_candidates/': 'docs/figures/section45_frame_candidates_20261128/',
                            'six_scene_selection/': 'docs/figures/section45_six_scene_candidates/'}
            source = args.base / next(path.replace(k, v, 1) for k, v in alternatives.items() if path.startswith(k))
        im = Image.open(source).convert('RGB').resize((w, h), Image.Resampling.LANCZOS)
        x = margin + (i % 2) * (w + gap)
        y = (i // 2) * (h + label_h)
        canvas.paste(im, (x, y))
        draw.text((x + w / 2, y + h + 13), label, font=label_font, fill='#151515', anchor='mt')
    entries = [('Original: coarse (1–2)', None), ('Medium (3)', (250, 185, 31)), ('Fine (4–5)', (208, 96, 230))]
    total = sum(draw.textlength(text, font=legend_font) + 63 for text, _ in entries) + 130
    x = (cw - total) / 2
    y = 2 * (h + label_h) + 16
    for text, color in entries:
        box = (int(x), y + 15, int(x + 37), y + 52)
        draw.rectangle(box, fill=color or 'white', outline='#777777' if color is None else color, width=2)
        if color is None:
            draw.line((box[0] + 3, box[3] - 3, box[2] - 3, box[1] + 3), fill='#999999', width=2)
        draw.text((int(x + 49), y), text, font=legend_font, fill='#151515')
        x += draw.textlength(text, font=legend_font) + 128
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output, dpi=(600, 600), optimize=True)

if __name__ == '__main__':
    main()
