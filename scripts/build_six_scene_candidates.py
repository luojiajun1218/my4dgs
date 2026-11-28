#!/usr/bin/env python3
"""Visualize decoded sharing levels, leaving coarse pixels in original color."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCENES = [
    ('coffee_martini_168', 'coffee_martini_frame168_cam00', '(a) Coffee Martini'),
    ('cook_spinach_216', 'cook_spinach_frame216_cam00', '(b) Cook Spinach'),
    ('cut_roasted_beef_216', 'cut_roasted_beef_frame216_cam00', '(c) Cut Roasted Beef'),
    ('flame_salmon_168', 'flame_salmon_frame168_cam00', '(d) Flame Salmon'),
    ('flame_steak_168', 'flame_steak_frame168_cam00', '(e) Flame Steak'),
    ('sear_steak_216', 'sear_steak_frame216_cam00', '(f) Sear Steak'),
]
COLORS = np.array([[121, 206, 79], [250, 185, 31], [208, 96, 230]], dtype=np.float32)
OPACITIES = np.array([0., 0.45, 0.50], dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--font', default='/System/Library/Fonts/Supplemental/Times New Roman.ttf')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    width, height, margin, gap, label_height = 1344, 1008, 24, 28, 100
    canvas_width = 2 * margin + 2 * width + gap
    canvas = Image.new('RGB', (canvas_width, 3 * (height + label_height) + 138), 'white')
    draw = ImageDraw.Draw(canvas)
    label_font = ImageFont.truetype(args.font, 67)
    legend_font = ImageFont.truetype(args.font, 55)
    for i, (folder, stem, label) in enumerate(SCENES):
        base = args.data / folder / stem
        rgb = np.asarray(Image.open(str(base) + '_rgb.png').convert('RGB'), dtype=np.float32)
        with np.load(str(base) + '_weights.npz') as data:
            group = data['dominant_group'].astype(np.uint8)
            visible = data['visible'].astype(bool)
        if rgb.shape[:2] != group.shape or group.shape != visible.shape:
            raise ValueError(f'Raster dimensions disagree for {stem}')
        alpha = np.where(visible, OPACITIES[group], 0)[..., None]
        blended = np.rint(rgb * (1 - alpha) + COLORS[group] * alpha).clip(0, 255).astype('uint8')
        original_size = Image.fromarray(blended)
        original_size.save(args.output_dir / f'{stem}_sharing_levels.png', optimize=True)
        im = original_size.resize((width, height), Image.Resampling.LANCZOS)
        x = margin + (i % 2) * (width + gap)
        y = (i // 2) * (height + label_height)
        canvas.paste(im, (x, y))
        draw.text((x + width / 2, y + height + 12), label, font=label_font, fill='#151515', anchor='mt')

    # White outlined swatch means original pixels, not a solid color overlay.
    entries = [('Original: coarse (1–2)', None), ('Medium (3)', (250, 185, 31)), ('Fine (4–5)', (208, 96, 230))]
    row_width = sum(draw.textlength(text, font=legend_font) + 63 for text, _ in entries) + 2 * 65
    x = (canvas_width - row_width) / 2
    y = 3 * (height + label_height) + 18
    for text, color in entries:
        box = (int(x), y + 15, int(x + 37), y + 52)
        draw.rectangle(box, fill=color or 'white', outline='#777777' if color is None else color, width=2)
        if color is None:
            draw.line((box[0] + 3, box[3] - 3, box[2] - 3, box[1] + 3), fill='#999999', width=2)
        draw.text((int(x + 49), y), text, font=legend_font, fill='#151515')
        x += draw.textlength(text, font=legend_font) + 63 + 65
    note_font = ImageFont.truetype(args.font, 38)
    draw.text((canvas_width // 2, y + 75), 'Uncolored pixels also include total opacity < 0.1.',
              font=note_font, fill='#555555', anchor='mt')
    canvas.save(args.output_dir / 'six_scene_contact_sheet.png', dpi=(600, 600), optimize=True)


if __name__ == '__main__':
    main()
