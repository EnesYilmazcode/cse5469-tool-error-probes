"""Hero GIF for the README: the pasta call being written, with the probe reading before the value."""
from PIL import Image, ImageDraw, ImageFont
import os

W, H = 1200, 600
BG, BOX, INK, GREY = '#ffffff', '#f2f3f5', '#111111', '#8a8f98'
BLUE, ORANGE = '#2350d8', '#d35f00'
F = 'C:/Windows/Fonts/'
sans = ImageFont.truetype(F + 'arial.ttf', 26)
bold = ImageFont.truetype(F + 'arialbd.ttf', 26)
big = ImageFont.truetype(F + 'arialbd.ttf', 64)
mono = ImageFont.truetype(F + 'consola.ttf', 28)

REQ = 'Give me a recipe for a vegetarian pasta with cheese for 2 servings.'
# (text, colour) pieces of the call as Llama wrote it
PIECES = [("recipe_search(\n    dietary_restriction='Vegetarian',\n    ingredients=[", INK),
          ("'pasta', 'cheese', ", INK), ("'tomato', 'basil'", ORANGE), ("],\n    servings=2)", INK)]
PROBE_AT = len(PIECES[0][0])  # the probe reads the state here, before any value is written
CODE_X, CODE_Y, LINE = 250, 190, 40


def frame(n, note=None, note_col=BLUE, stats=False, cursor=True):
    im = Image.new('RGB', (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((50, 50), 'Request', font=bold, fill=INK)
    d.rectangle((230, 32, 1150, 100), fill=BOX)
    d.text((250, 50), REQ, font=sans, fill=INK)
    d.text((50, CODE_Y), 'Llama call', font=bold, fill=INK)
    d.rectangle((230, 170, 1150, 360), fill=BOX)
    if n >= PROBE_AT:
        # light band over the slot the probe scores, before any value is written
        px = CODE_X + d.textlength('    ingredients=[', font=mono)
        py = CODE_Y + 2 * LINE
        vw = d.textlength("'pasta', 'cheese', 'tomato', 'basil'", font=mono)
        d.rectangle((px - 2, py - 4, px + vw + 2, py + 34), fill='#dfe6fb')
        d.text((px, 372), '^ probe reads layer 18 here, before the value', font=sans, fill=BLUE)
    x, y, left = CODE_X, CODE_Y, n
    for text, col in PIECES:
        for ch in text:
            if left <= 0:
                break
            left -= 1
            if ch == '\n':
                x, y = CODE_X, y + LINE
                continue
            d.text((x, y), ch, font=mono, fill=col)
            x += d.textlength(ch, font=mono)
    if cursor:
        d.rectangle((x + 1, y + 2, x + 4, y + 30), fill=BLUE)
    if note:
        d.text((250, 470), note, font=bold, fill=note_col)
    if stats:
        d.rectangle((0, 400, W, H), fill=BG)
        d.text((250, 400), '0.84', font=big, fill=BLUE)
        d.text((250, 475), 'AUROC, hidden-state probe', font=sans, fill=INK)
        d.text((700, 400), '0.72', font=big, fill=GREY)
        d.text((700, 475), 'AUROC, outside signals', font=sans, fill=INK)
        d.text((250, 530), 'Llama-3.1-8B, scored before the argument value is written', font=sans, fill=GREY)
    return im


frames, durs = [], []
total = sum(len(t) for t, _ in PIECES)
for n in range(0, PROBE_AT + 1, 2):
    frames.append(frame(n)); durs.append(45)
frames.append(frame(PROBE_AT, 'Nothing is written yet, and the probe already gives a score.')); durs.append(2200)
for n in range(PROBE_AT, total + 1, 2):
    frames.append(frame(n)); durs.append(55)
frames.append(frame(total, "Wrong call: tomato and basil were never asked for.", ORANGE, cursor=False)); durs.append(2200)
frames.append(frame(total, stats=True, cursor=False)); durs.append(3600)

out = os.path.join(os.path.dirname(__file__), 'hero.gif')
frames[0].save(out, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True)
print(out, len(frames), os.path.getsize(out) // 1024, 'KB')
