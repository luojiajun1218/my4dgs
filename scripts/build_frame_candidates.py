#!/usr/bin/env python3
"""Show four unaltered decoded frame candidates for each N3DV scene."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCENES = {'coffee_martini':168, 'flame_salmon':168, 'flame_steak':168, 'sear_steak':216}
COLOR = np.asarray([[121,206,79],[250,185,31],[208,96,230]], dtype=np.float32)
OPACITY = np.asarray([0.,.45,.50], dtype=np.float32)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--new-data', type=Path, required=True)
    parser.add_argument('--old-data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--font', default='/System/Library/Fonts/Supplemental/Times New Roman.ttf')
    args=parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    font=ImageFont.truetype(args.font, 57)
    for scene, original in SCENES.items():
        frames=sorted([75,150,240,original])
        w,h,gap,label=1000,750,24,84
        canvas=Image.new('RGB', (2*w+3*gap,2*(h+label)+gap), 'white')
        draw=ImageDraw.Draw(canvas)
        for i,frame in enumerate(frames):
            base=(args.old_data if frame==original else args.new_data)/f'{scene}_{frame:03d}'/f'{scene}_frame{frame:03d}_cam00'
            rgb=np.asarray(Image.open(str(base)+'_rgb.png').convert('RGB'),dtype=np.float32)
            with np.load(str(base)+'_weights.npz') as f:
                group=f['dominant_group'].astype(np.uint8)
                visible=f['visible'].astype(bool)
            if rgb.shape[:2]!=group.shape:
                raise ValueError(f'Image and mask dimensions differ: {base}')
            a=np.where(visible,OPACITY[group],0)[...,None]
            out=Image.fromarray(np.rint(rgb*(1-a)+COLOR[group]*a).clip(0,255).astype(np.uint8))
            out.save(args.output/f'{scene}_frame{frame:03d}.png',optimize=True)
            x=gap+(i%2)*(w+gap); y=gap+(i//2)*(h+label)
            canvas.paste(out.resize((w,h),Image.Resampling.LANCZOS),(x,y))
            label_text=f'Frame {frame}' + (' (previous)' if frame==original else '')
            draw.text((x+w/2,y+h+8),label_text,font=font,fill='#151515',anchor='mt')
        canvas.save(args.output/f'{scene}_candidates.png',optimize=True)

if __name__=='__main__':
    main()
