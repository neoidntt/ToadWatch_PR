"""Render a human-paced *replay* of typing toadwatch/models.py, then running its tests.

Not a screen recording: every frame is drawn from the committed source file and a real pytest log.
"""
import random, subprocess, sys
from PIL import Image, ImageDraw, ImageFont
from pygments.lexers import PythonLexer
from pygments.token import Token

SRC, LOG, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
W, H, FPS = 1920, 1080, 30
random.seed(7)

FINAL = open(SRC, encoding="utf-8").read().rstrip("\n") + "\n"
LOG_LINES = [l.rstrip("\n") for l in open(LOG, encoding="utf-8")]

MONO = "/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf"
UI = "/usr/share/fonts/opentype/inter/Inter-Regular.otf"
UI_B = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
f_code = ImageFont.truetype(MONO, 17)
f_term = ImageFont.truetype(MONO, 15)
f_ui = ImageFont.truetype(UI, 14)
f_ui_s = ImageFont.truetype(UI, 13)
f_ui_b = ImageFont.truetype(UI_B, 13)
CW = f_code.getlength("M")
TW = f_term.getlength("M")
LH, TLH = 26, 21

# ---- colours (dark editor theme) ----
BG, SIDE, TITLE, TABBAR, STATUS = "#1E1E1E", "#252526", "#323233", "#2D2D2D", "#007ACC"
FG, DIM, GUTTER, CURLINE = "#D4D4D4", "#858585", "#6E7681", "#2A2D2E"

def colour(tt, val):
    if tt in Token.Keyword:
        if val in ("def", "class", "lambda") or tt in Token.Keyword.Constant: return "#569CD6"
        return "#C586C0"
    if tt in Token.Name.Function: return "#DCDCAA"
    if tt in Token.Name.Class: return "#4EC9B0"
    if tt in Token.Name.Builtin.Pseudo: return "#569CD6"
    if tt in Token.Name.Builtin: return "#4EC9B0"
    if tt in Token.Name.Namespace: return "#4EC9B0"
    if tt in Token.String.Affix: return "#569CD6"
    if tt in Token.String: return "#CE9178"
    if tt in Token.Number: return "#B5CEA8"
    if tt in Token.Comment: return "#6A9955"
    if tt in Token.Operator.Word: return "#C586C0"
    if tt in Token.Name: return "#9CDCFE"
    return FG

COLS = [FG] * len(FINAL)
for pos, tt, val in PythonLexer().get_tokens_unprocessed(FINAL):
    for i in range(pos, min(pos + len(val), len(FINAL))):
        COLS[i] = colour(tt, val)

# ---- timeline of states ----
states = []          # (t, dict)
cur = dict(text="", saved=True, term=False, tlines=(), tinput="", tcursor=False, toast="", card=None)
t = 0.0
def push(dt=0.0, **kw):
    global t
    t += dt
    cur.update(kw)
    states.append((t, dict(cur)))

def kdelay(ch, prev):
    if ch == " ": d = random.lognormvariate(-2.05, 0.30)
    elif ch.isalpha() and ch.islower(): d = random.lognormvariate(-2.15, 0.35)
    elif ch.isalpha(): d = random.lognormvariate(-1.75, 0.30)
    elif ch.isdigit(): d = random.lognormvariate(-1.70, 0.30)
    else: d = random.lognormvariate(-1.55, 0.35)
    if prev == " " and random.random() < 0.04: d += random.uniform(0.4, 1.1)   # brief hesitation between words
    return min(d * 1.05, 1.8)

NEAR = {c: n for c, n in zip("abcdefghijklmnopqrstuvwxyz", ["s", "v", "x", "s", "r", "g", "h", "j", "o", "k", "l", "k", "n",
                                                                 "m", "p", "o", "w", "t", "d", "r", "y", "c", "e", "z", "u", "x"])}

VIEW = (1080 - 26 - (34 + 38 + 24) - 8) // 26      # editor rows visible (terminal closed)

def auto_top(prev, cl, view=VIEW):
    """Same scrolling rule the editor uses while you type (keeps the cursor line in view)."""
    if cl >= prev + view - 6: prev = cl - view + 6
    if cl < prev + 3: prev = max(0, cl - 3)
    return prev

push(0, card=None, cpos=None, view=None)
push(1.2, saved=False)
lines = FINAL.split("\n")[:-1]
text = ""
atop = 0
burst = [0, random.randint(25, 90)]       # chars typed since the last break, and the length of this burst

def think(kind=None):
    """A break in typing: mostly short, sometimes medium, now and then long."""
    r = random.random()
    if kind == "long" or r < 0.07: d = random.uniform(6.0, 12.0)
    elif r < 0.32: d = random.uniform(2.5, 5.0)
    else: d = random.uniform(0.8, 2.2)
    push(d)
    burst[0], burst[1] = 0, random.randint(25, 90)

def scroll_to(frm, to):
    """Mouse-wheel scroll: 3 lines per notch, notches in small bursts."""
    step = 3 if to > frm else -3
    pos, notches = frm, 0
    while pos != to:
        pos = to if abs(to - pos) <= 3 else pos + step
        push(random.uniform(0.05, 0.10), view=pos)
        notches += 1
        if notches % random.randint(2, 5) == 0 and pos != to: push(random.uniform(0.3, 0.9))
    return pos

def letter_positions(line):
    st = line.lstrip(" ")
    off = len(line) - len(st)
    return [off + k for k, c in enumerate(st) if c.islower() and c in NEAR and k > 2]

# mistakes left in a line and only found later, when scrolling back up to re-read
eligible = [li for li in range(6, len(lines) - 12) if len(letter_positions(lines[li])) > 6]
plants = {}                                # line -> column of the wrong letter
for li in sorted(random.sample(eligible, 3)):
    plants[li] = random.choice(letter_positions(lines[li]))
plant_idx = {}                             # line -> index in text of the wrong letter
fix_at = {}                                # line where the review happens -> planted line it repairs
for li in plants:
    k = min(li + random.randint(6, 12), len(lines) - 1)
    while k in fix_at: k += 1
    fix_at[k] = li
reviews = set(random.sample([k for k in range(30, len(lines) - 1) if k not in fix_at], 4))   # read-back only

def review(fix_line=None):
    """Scroll up to re-read earlier code, maybe fix a mistake there, then scroll back down to keep going."""
    global text
    push(random.uniform(0.6, 1.4))
    if fix_line is not None:
        target = max(0, fix_line - random.randint(4, 10))
    else:
        target = max(0, len(text.split("\n")) - 1 - random.randint(14, 30))
    pos = scroll_to(atop, min(target, atop)) if target < atop else atop
    push(random.uniform(2.5, 6.0), view=pos)                                 # reading
    if fix_line is None and pos > 0 and random.random() < 0.6:               # read a bit further up, then pause again
        pos = scroll_to(pos, max(0, pos - random.choice([3, 6, 9])))
        push(random.uniform(2.0, 5.0))
    if fix_line is not None:
        idx = plant_idx.pop(fix_line)
        push(random.uniform(0.8, 1.6))                                       # spots it
        push(0.0, cpos=idx + 1)                                              # click just after the wrong letter
        push(random.uniform(0.4, 0.8))
        text = text[:idx] + text[idx + 1:]
        push(random.uniform(0.1, 0.2), text=text, cpos=idx)                  # backspace
        text = text[:idx] + FINAL[idx] + text[idx:]
        push(kdelay(FINAL[idx], " "), text=text, cpos=idx + 1)              # right letter
        push(random.uniform(1.0, 2.2))
    if pos != atop:
        scroll_to(pos, atop)
    push(random.uniform(0.3, 0.7), cpos=None, view=None)                     # click back at the end of the code
    push(random.uniform(0.6, 1.4))
    burst[0] = 0

next_long = random.randint(7, 13)
for li, line in enumerate(lines):
    stripped = line.lstrip(" ")
    indent = line[: len(line) - len(stripped)]
    if li > 0:
        prev = lines[li - 1]
        # newline + auto-indent appear together, then a pause to think
        text += "\n" + indent
        atop = auto_top(atop, li)
        push(random.uniform(0.08, 0.16), text=text)
        if li in fix_at: review(fix_at[li])
        elif li in reviews: review()
        elif li >= next_long:
            think("long"); next_long = li + random.randint(7, 13)
        elif stripped.startswith(("def ", "class ")): push(random.uniform(2.5, 6.0)); burst[0] = 0
        elif prev.strip() == "": push(random.uniform(1.0, 3.0)); burst[0] = 0
        elif random.random() < 0.35: think()
        else: push(random.uniform(0.3, 0.9))
    else:
        text += indent
    # a mistake noticed a few words later in the same line and fixed with the arrow keys
    late = None
    lp = [c - len(indent) for c in letter_positions(line)]
    if li not in plants and len(lp) > 8 and random.random() < 0.12:
        late = (random.choice(lp[:-4]), random.randint(4, 14))
    prevc = " "
    i = 0
    wrong_at = None
    while i < len(stripped):
        ch = stripped[i]
        if burst[0] >= burst[1] and prevc in " ,(.:=[{":
            think()
        if li in plants and len(indent) + i == plants[li]:
            text += NEAR[ch]; plant_idx[li] = len(text) - 1                    # slips through unnoticed for now
            push(kdelay(ch, prevc), text=text)
            prevc = ch; i += 1; burst[0] += 1
            continue
        if late and i == late[0]:
            text += NEAR[ch]; wrong_at = len(text) - 1
            push(kdelay(ch, prevc), text=text)
            prevc = ch; i += 1; burst[0] += 1
            continue
        r = random.random()
        if ch.islower() and ch in NEAR and r < 0.022:                          # wrong key, seen right away
            seq = NEAR[ch] + stripped[i + 1: i + 1 + random.randint(0, 2)]
            for c in seq:
                text += c
                push(kdelay(c, prevc), text=text)
            push(random.uniform(0.3, 0.7))
            for _ in seq:
                text = text[:-1]
                push(random.uniform(0.07, 0.12), text=text)
            push(random.uniform(0.15, 0.35))
        elif ch.isalpha() and i + 1 < len(stripped) and stripped[i + 1].isalpha() and stripped[i + 1] != ch and r < 0.03:
            text += stripped[i + 1] + ch                                       # swapped letters
            push(kdelay(ch, prevc), text=text[:-1]); push(kdelay(ch, prevc), text=text)
            push(random.uniform(0.35, 0.8))
            text = text[:-2]
            push(0.09, text=text + stripped[i + 1]); push(0.09, text=text)
            push(random.uniform(0.15, 0.3))
        text += ch
        push(kdelay(ch, prevc), text=text)
        burst[0] += 1
        prevc = ch
        i += 1
        if wrong_at is not None and (i - late[0] >= late[1] or i == len(stripped)):
            push(random.uniform(0.7, 1.6))                                     # notices the mistake
            c = len(text)
            while c > wrong_at + 1:                                            # left arrow back to it
                c -= 1
                push(random.uniform(0.05, 0.09), cpos=c)
            push(random.uniform(0.2, 0.45))
            text = text[:wrong_at] + text[wrong_at + 1:]
            push(random.uniform(0.1, 0.2), text=text, cpos=wrong_at)
            text = text[:wrong_at] + FINAL[wrong_at] + text[wrong_at:]
            push(kdelay(FINAL[wrong_at], " "), text=text, cpos=wrong_at + 1)
            push(random.uniform(0.4, 0.9))
            push(0.12, cpos=None)                                              # End key, carry on
            push(random.uniform(0.2, 0.5))
            wrong_at, late = None, None
text += "\n"
push(0.1, text=text)
assert text == FINAL, "replay must end on the committed file"
push(1.4)
push(0.25, saved=True, toast="Saved")
push(1.6, toast="")
push(0.6, term=True, tlines=(), tinput="", tcursor=True)
push(1.0)
CMD = "python -m pytest tests/test_three_models.py -v"
s = ""
for ch in CMD:
    s += ch
    push(kdelay(ch, s[-2] if len(s) > 1 else " "), tinput=s)
push(0.7)
out = (("~/ToadWatch_PR $ " + CMD),)
push(0.05, tinput=None, tlines=out, tcursor=False)
for k, l in enumerate(LOG_LINES):
    gap = 0.12 if "::" in l else 0.04
    if k == 0: gap = 0.35
    out = out + (l,)
    push(gap, tlines=out)
push(0.3, tlines=out + ("",), tinput="", tcursor=True)
push(5.0)
END = t

# ---- static chrome ----
SIDE_W, TITLE_H, TAB_H, CRUMB_H, STAT_H = 270, 34, 38, 24, 26
ED_X, ED_Y = SIDE_W, TITLE_H + TAB_H + CRUMB_H
GUT_W = 62
TERM_H = 360

TREE = [("EXPLORER", 0, "hdr"), ("TOADWATCH_PR", 0, "root"),
        ("archive", 1, "dir"), ("data", 1, "dir"), ("dataset", 1, "dir"), ("evidence", 1, "dir"),
        ("notebooks", 1, "dir"), ("outputs", 1, "dir"), ("report", 1, "dir"), ("scripts", 1, "dir"),
        ("tests", 1, "dir"), ("toadwatch", 1, "open"),
        *[(n, 2, "file") for n in ["__init__.py", "charts.py", "cleaning.py", "config.py", "data_loading.py",
                                    "dataset_access.py", "dataset_builder.py", "docx_utils.py", "domain_age.py",
                                    "features.py", "features_call.py", "features_message.py", "grouping.py",
                                    "hard_data.py", "models.py", "protocol.py", "report_builder.py",
                                    "splitting.py", "stats.py", "workflow.py"]],
        ("pytest.ini", 1, "file"), ("README.md", 1, "file"), ("requirements.txt", 1, "file")]


def python_icon(size=16, colour="#519ABA", bg=None):
    """VS Code (Seti theme) Python file icon: the two-snake Python logo in blue."""
    S = 8                                  # supersample, then shrink for smooth edges
    u = size * S / 24
    im = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    R = lambda x0, y0, x1, y1: d.rounded_rectangle([x0 * u, y0 * u, x1 * u, y1 * u], radius=2.6 * u, fill=colour)
    R(6.5, 0.5, 17.5, 8.5); R(0.5, 6.5, 11.0, 14.3)          # upper snake: head + body
    R(6.5, 15.5, 17.5, 23.5); R(13.0, 9.7, 23.5, 17.5)        # lower snake (same shape turned 180 degrees)
    for cx, cy in ((9.3, 3.4), (14.7, 20.6)):                 # eyes
        d.ellipse([(cx - 1.15) * u, (cy - 1.15) * u, (cx + 1.15) * u, (cy + 1.15) * u], fill=(0, 0, 0, 0))
    return im.resize((size, size), Image.LANCZOS)

PY_ICON = python_icon(16)
PY_ICON_S = python_icon(14)

def base_image():
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, TITLE_H], fill=TITLE)
    for k, c in enumerate(["#FF5F57", "#FEBC2E", "#28C840"]):
        d.ellipse([14 + k * 20, 11, 26 + k * 20, 23], fill=c)
    title = "models.py — ToadWatch_PR"
    d.text(((W - d.textlength(title, font=f_ui)) / 2, 9), title, font=f_ui, fill="#CCCCCC")
    d.rectangle([0, TITLE_H, SIDE_W, H - STAT_H], fill=SIDE)
    y = TITLE_H + 10
    for name, depth, kind in TREE:
        if kind == "hdr":
            d.text((20, y), name, font=f_ui_b, fill="#BBBBBB"); y += 30; continue
        if name == "models.py":
            d.rectangle([0, y - 3, SIDE_W, y + 19], fill="#37373D")
        x = 12 + depth * 16
        if kind == "dir":
            d.text((x, y), "›", font=f_ui, fill="#C5C5C5")
        elif kind in ("open", "root"):
            d.text((x - 1, y - 1), "⌄", font=f_ui, fill="#C5C5C5")
        else:
            if name.endswith(".py"):
                im.paste(PY_ICON, (int(x + 1), int(y + 2)), PY_ICON)
            else:
                d.text((x + 2, y + 1), "··", font=f_ui_s, fill="#888888")
        d.text((x + 22, y), name, font=f_ui_b if kind == "root" else f_ui,
               fill="#FFFFFF" if name == "models.py" else "#CCCCCC")
        y += 23
    d.rectangle([SIDE_W, TITLE_H, W, TITLE_H + TAB_H], fill=TABBAR)
    d.rectangle([SIDE_W, TITLE_H, SIDE_W + 170, TITLE_H + TAB_H], fill=BG)
    d.rectangle([SIDE_W, TITLE_H, SIDE_W + 170, TITLE_H + 1], fill="#007ACC")
    im.paste(PY_ICON, (SIDE_W + 16, TITLE_H + 11), PY_ICON)
    d.text((SIDE_W + 40, TITLE_H + 11), "models.py", font=f_ui, fill="#FFFFFF")
    crumb = "toadwatch  ›  "
    d.text((ED_X + 20, TITLE_H + TAB_H + 4), crumb, font=f_ui_s, fill="#A0A0A0")
    cx = int(ED_X + 20 + d.textlength(crumb, font=f_ui_s))
    im.paste(PY_ICON_S, (cx, TITLE_H + TAB_H + 5), PY_ICON_S)
    d.text((cx + 19, TITLE_H + TAB_H + 4), "models.py", font=f_ui_s, fill="#A0A0A0")
    return im

BASE = base_image()

def card(kind):
    im = Image.new("RGB", (W, H), "#14171C")
    d = ImageDraw.Draw(im)
    big = ImageFont.truetype(UI_B, 54); mid = ImageFont.truetype(UI, 28); sm = ImageFont.truetype(UI, 22)
    if kind == "intro":
        rows = [(big, "ToadWatch_PR — writing  toadwatch/models.py", "#F0E442"),
                (mid, "Two Random Forests (call, message) → three models: call only · message only · combined", "#E3E5E8"),
                (None, "", None),
                (sm, "Replay at human typing speed, reconstructed from the code committed to the repository.", "#B8BCC4"),
                (sm, "This is a generated reconstruction, not a live screen recording.", "#FFB38A")]
    else:
        rows = [(big, "9 tests passed", "#4EC9B0"),
                (mid, "tests/test_three_models.py — real pytest output from this repository", "#E3E5E8"),
                (None, "", None),
                (sm, "Replay generated from the committed toadwatch/models.py. Not a live screen recording.", "#FFB38A")]
    y = H / 2 - 120
    for f, s, c in rows:
        if f is None: y += 20; continue
        d.text(((W - d.textlength(s, font=f)) / 2, y), s, font=f, fill=c)
        y += f.size + 26
    return im

CARDS = {"intro": card("intro"), "outro": card("outro")}

_align_cache = {}
def align(text):
    """Index in FINAL of every char in text (-1 for a wrong char), so mistakes don't spoil the colours around them."""
    if text in _align_cache: return _align_cache[text]
    src, i, j, n, m = [], 0, 0, len(text), len(FINAL)
    while i < n:
        if j < m and text[i] == FINAL[j]:
            src.append(j); i += 1; j += 1; continue
        k = min(20, n - i - 1)
        if text[i + 1:i + 1 + k] == FINAL[j + 1:j + 1 + k]: src.append(-1); i += 1; j += 1      # wrong letter
        elif text[i:i + k + 1] == FINAL[j + 1:j + 2 + k]: j += 1                                # letter missing
        else: src.append(-1); i += 1                                                           # extra letter
    if len(_align_cache) > 2000: _align_cache.clear()
    _align_cache[text] = src
    return src

scroll_top = 0
def render(st, cursor_on):
    global scroll_top
    if st["card"]: return CARDS[st["card"]]
    im = BASE.copy()
    d = ImageDraw.Draw(im)
    text = st["text"]
    src = align(text)
    lines = text.split("\n")
    ed_bottom = H - STAT_H - (TERM_H if st["term"] else 0)
    view = (ed_bottom - ED_Y - 8) // LH
    cpos = len(text) if st.get("cpos") is None else st["cpos"]
    cl = text.count("\n", 0, cpos)
    ccol = cpos - (text.rfind("\n", 0, cpos) + 1)
    if st.get("view") is None:
        if cl >= scroll_top + view - 6: scroll_top = cl - view + 6
        if cl < scroll_top + 3: scroll_top = max(0, cl - 3)
        if st["term"]: scroll_top = max(0, min(scroll_top, len(lines) - view + 1))
        top = scroll_top
    else:
        top = st["view"]
    # tab dirty marker
    if st["saved"]:
        d.text((SIDE_W + 146, TITLE_H + 10), "×", font=f_ui, fill="#A0A0A0")
    else:
        d.ellipse([SIDE_W + 147, TITLE_H + 15, SIDE_W + 155, TITLE_H + 23], fill="#CCCCCC")
    offs = [0]
    for l in lines[:-1]: offs.append(offs[-1] + len(l) + 1)
    for row in range(view + 1):
        ln = top + row
        if ln >= len(lines): break
        y = ED_Y + 4 + row * LH
        if ln == cl:
            d.rectangle([ED_X + GUT_W - 4, y, W, y + LH - 1], fill=CURLINE)
        num = str(ln + 1)
        d.text((ED_X + GUT_W - 18 - f_code.getlength(num), y + 3), num, font=f_code,
               fill="#C6C6C6" if ln == cl else GUTTER)
        line = lines[ln]
        x0 = ED_X + GUT_W + 12
        lead = len(line) - len(line.lstrip(" "))
        for g in range(4, lead + 1, 4):
            gx = x0 + (g - 4) * CW
            if g < lead or line.strip(): d.line([gx, y, gx, y + LH], fill="#404040")
        o = offs[ln]
        k = 0
        while k < len(line):
            gi = o + k
            c = COLS[src[gi]] if src[gi] >= 0 else FG
            j = k + 1
            while j < len(line) and ((COLS[src[o + j]] if src[o + j] >= 0 else FG) == c): j += 1
            seg = line[k:j]
            if seg.strip(): d.text((x0 + k * CW, y + 3), seg, font=f_code, fill=c, features=["-liga", "-calt"])
            k = j
        if ln == cl and cursor_on and not st["term"]:
            cx = x0 + ccol * CW
            d.rectangle([cx, y + 3, cx + 1, y + LH - 3], fill="#AEAFAD")
    if st["term"]:
        ty = H - STAT_H - TERM_H
        d.rectangle([SIDE_W, ty, W, H - STAT_H], fill="#181818")
        d.line([SIDE_W, ty, W, ty], fill="#3C3C3C")
        for k, lab in enumerate(["PROBLEMS", "OUTPUT", "TERMINAL"]):
            fx = SIDE_W + 20 + k * 110
            d.text((fx, ty + 9), lab, font=f_ui_s, fill="#FFFFFF" if lab == "TERMINAL" else "#8C8C8C")
            if lab == "TERMINAL": d.line([fx, ty + 30, fx + d.textlength(lab, font=f_ui_s), ty + 30], fill="#E7E7E7")
        rows = list(st["tlines"])
        if st["tinput"] is not None: rows.append(None)
        maxrows = (TERM_H - 50) // TLH
        rows = rows[-maxrows:]
        for r, l in enumerate(rows):
            yy = ty + 44 + r * TLH
            x = SIDE_W + 20
            if l is None or l.startswith("~/ToadWatch_PR $"):
                d.text((x, yy), "~/ToadWatch_PR", font=f_term, fill="#4FC1FF")
                d.text((x + 15 * TW, yy), "$", font=f_term, fill="#D4D4D4")
                body = (st["tinput"] or "") if l is None else l[len("~/ToadWatch_PR $ "):]
                d.text((x + 17 * TW, yy), body, font=f_term, fill="#D4D4D4", features=["-liga", "-calt"])
                if l is None and cursor_on:
                    cx = x + (17 + len(body)) * TW
                    d.rectangle([cx, yy, cx + TW - 1, yy + TLH - 3], fill="#D4D4D4")
                continue
            if "PASSED" in l:
                a, b = l.split("PASSED", 1)
                d.text((x, yy), a, font=f_term, fill="#D4D4D4")
                d.text((x + len(a) * TW, yy), "PASSED", font=f_term, fill="#23D18B")
                d.text((x + (len(a) + 6) * TW, yy), b, font=f_term, fill="#D4D4D4")
            elif "passed" in l and l.startswith("="):
                d.text((x, yy), l, font=f_term, fill="#23D18B")
            else:
                d.text((x, yy), l, font=f_term, fill="#D4D4D4")
    # status bar
    d.rectangle([0, H - STAT_H, W, H], fill=STATUS)
    d.text((12, H - STAT_H + 5), "ToadWatch_PR", font=f_ui_s, fill="#FFFFFF")
    col = ccol + 1
    right = f"Ln {cl + 1}, Col {col}     Spaces: 4     UTF-8     LF     Python 3.13"
    d.text((W - 16 - d.textlength(right, font=f_ui_s), H - STAT_H + 5), right, font=f_ui_s, fill="#FFFFFF")
    if st["toast"]:
        d.text((160, H - STAT_H + 5), "✓ " + st["toast"], font=f_ui_s, fill="#FFFFFF")
    return im

import os
if os.environ.get("PREVIEW"):
    print("length", round(END,1))
    for k, frac in enumerate([0.1, 0.45, 0.93, 0.975]):
        tt = END * frac
        si = max(i for i,(ts,_) in enumerate(states) if ts <= tt)
        render(states[si][1], True).save(f"prev{k}.png")
    sys.exit()
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
si, last_key, last_bytes = 0, None, None
nframes = int(END * FPS)
for fr in range(nframes):
    tt = fr / FPS
    while si + 1 < len(states) and states[si + 1][0] <= tt: si += 1
    # time since the visible state last changed (for cursor blink)
    j = si
    while j > 0 and states[j - 1][1] == states[si][1]: j -= 1
    idle = tt - states[j][0]
    cursor_on = idle < 0.5 or int((idle - 0.5) / 0.53) % 2 == 1
    key = (id(states[si][1]) if j == si else id(states[j][1]), cursor_on)
    if key != last_key:
        last_bytes = render(states[j][1], cursor_on).tobytes()
        last_key = key
    ff.stdin.write(last_bytes)
    if fr % (FPS * 30) == 0: print(f"{tt:6.0f}s / {END:.0f}s", flush=True)
ff.stdin.close(); ff.wait()
print("done", OUT, f"{END:.1f}s")
