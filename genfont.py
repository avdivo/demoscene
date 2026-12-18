import struct
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
ASCII = "".join(chr(c) for c in range(32, 127))
CYR = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя"
CHARS = ASCII + CYR
SIZE = 72
CELL = 96

font = ImageFont.truetype(FONT, SIZE)
out = bytearray()
out += struct.pack("<ii", len(CHARS), CELL)
for ch in CHARS:
    img = Image.new("L", (CELL, CELL), 0)
    d = ImageDraw.Draw(img)
    bbox = d.textbbox((0, 0), ch, font=font)
    adv = max(1, int(round(font.getlength(ch))))
    d.text((0, 0), ch, font=font, fill=255)
    out += struct.pack("<ii", ord(ch), adv)
    out += img.tobytes()

with open("/home/avdivo/code/demo/font.bin", "wb") as f:
    f.write(out)
print("chars", len(CHARS), "bytes", len(out))
