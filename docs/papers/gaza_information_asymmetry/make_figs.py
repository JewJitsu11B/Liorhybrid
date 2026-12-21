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
# Arabic-original thread
red('3f865e51-image.png',[(20,1012,372,1068),(130,1352,645,1412),(612,1408,868,1458),(20,1700,520,1800),(100,1850,300,1898)],'thread_ar.png',(0,560,921,1915))
# Same thread, platform machine translation
red('d9e33192-image.png',[(20,1012,372,1068),(130,1438,645,1494),(198,1490,455,1538),(20,1775,520,1812),(100,1850,300,1898)],'thread_mt.png',(0,560,921,1915))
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
