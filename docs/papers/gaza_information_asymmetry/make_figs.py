"""Redact private individuals' names/avatars (AoIR 2019 practice) and crop exhibits."""
from __future__ import annotations

from PIL import Image, ImageDraw
import sys
U='/root/.claude/uploads/14127a43-5066-54bd-9a43-791c2a56b8bb/'
S=1320/921
def red(src: str, boxes: list[tuple[int, int, int, int]], out: str,
        crop: tuple[int, int, int, int] | None = None) -> Image.Image:
    im=Image.open(U+src).convert('RGB'); d=ImageDraw.Draw(im)
    for (x0,y0,x1,y1) in boxes:
        d.rectangle([x0*S,y0*S,x1*S,y1*S],fill=(60,60,60))
    if crop:
        x0, y0, x1, y1 = (int(c * S) for c in crop)
        im = im.crop((x0, y0, x1, y1))
    im.save('figs/'+out); return im
# Comment threads. Names and avatars are masked in pixel boxes; the "Author" badge and every comment text stay visible.
S_PX = 1320 / 921
def thread(src: str, boxes: list[tuple[int, int, int, int]], out: str) -> None:
    im = Image.open(U + src).convert('RGB'); d = ImageDraw.Draw(im)
    for box in boxes:
        d.rectangle(box, fill=(60, 60, 60))
    im.crop((0, int(560 * S_PX), im.width, int(1915 * S_PX))).save('figs/' + out)
G4 = [(30, 1450, 162, 1584), (178, 1462, 522, 1516)]          # avatar, name
BAR = [(150, 2650, 422, 2708)]                                # name in the "limited who can comment" bar
# Arabic original
thread('3f865e51-image.png', G4 + [(186, 1940, 270, 2024), (600, 1948, 920, 2008), (878, 2024, 1244, 2084),
                                   (30, 2438, 162, 2566), (268, 2446, 738, 2502)] + BAR, 'thread_ar.png')
# Same thread, platform machine translation (the next comment is cut off by the bar)
thread('d9e33192-image.png', G4 + [(186, 2056, 270, 2138), (600, 2062, 920, 2136), (284, 2132, 650, 2194),
                                   (30, 2544, 162, 2600), (268, 2548, 738, 2600)] + BAR, 'thread_mt.png')
# Comment cards
red('1c75dd6d-image.png',[(20,650,372,742),(20,1222,372,1314),(20,1795,420,1832)],'cards.png',(0,640,921,1790))
# Imam clip (public page, public news clip)
red('58455c4a-image.png',[],'imam.png',(0,120,921,1830))
# Wedding reel: keep overlay captions and post caption, drop faces
im=Image.open(U+'bdc715cf-image.png').convert('RGB')
top=im.crop((0,int(265*S),1320,int(535*S)))
bot=im.crop((0,int(1690*S),1320,int(1800*S)))
d=ImageDraw.Draw(bot); d.rectangle([0,0,int(760*S),int(0)],fill=(0,0,0))
c=Image.new('RGB',(1320,top.height+bot.height+20),(255,255,255)); c.paste(top,(0,0)); c.paste(bot,(0,top.height+20)); c.save('figs/wedding_captions.png')
print('ok')
