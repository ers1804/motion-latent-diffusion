"""Edit of Mohan's MotionBricks figure without its sources (they are not in the repository).
Removes the footer line, crops the page to the content, widens it so the last time label is not clipped,
and sets the offset axis in metres like the annotation in the panel. Usage: edit_fig5.py in.pdf out.pdf"""
import sys
import pikepdf

src, dst = sys.argv[1], sys.argv[2]
pdf = pikepdf.open(src)
page = pdf.pages[0]
ops = pikepdf.parse_content_stream(page)

def text_of(operands, op):
    if str(op) == "Tj":
        return bytes(operands[0]).decode("latin-1")
    if str(op) == "TJ":
        return "".join(bytes(x).decode("latin-1") for x in operands[0] if isinstance(x, pikepdf.String))
    return None

done = {"footer": 0, "label": 0, "tick": 0}
last_tm = None
out = []
for operands, op in ops:
    name = str(op)
    if name == "Tm":
        last_tm = [float(x) for x in operands]
    t = text_of(operands, op)
    if t is not None and t.startswith("nuScenes M005_1"):
        done["footer"] += 1
        continue                                            # the footer line is dropped
    if t == "Path offset (cm)":
        operands = [pikepdf.String("Path offset (m)")]; done["label"] += 1
    if t == "40" and last_tm is not None and abs(last_tm[4] - 424.0) < 0.01 and abs(last_tm[5] - 32.3) < 0.01:
        operands = [pikepdf.String("0.4")]; done["tick"] += 1
    out.append((operands, op))
assert done == {"footer": 1, "label": 1, "tick": 1}, done
page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(out))
box = pikepdf.Array([0, 8, 509, 142])                      # bottom 8 pt held only the footer, 5 pt more on the right
page.MediaBox = box
for key in ("/CropBox", "/TrimBox", "/BleedBox", "/ArtBox"):
    if key in page:
        del page[key]
pdf.save(dst)
print("written", dst, done)
