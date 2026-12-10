#!/usr/bin/env python
"""Build the presentation PDF from the project's measured results.

Every number in here is taken from outputs/results/FINDINGS.md and CLAUDE.md,
which are themselves the output of the scripts in this repo. Nothing is
rounded for effect and nothing is invented: where a result is inside the
noise, the slide says so.

Thai text needs a Thai-capable font; Windows ships Leelawadee UI, and the
script fails loudly rather than silently rendering boxes if no such font is
found.

  python scripts/make_slides.py --out outputs/slides.pdf
"""
import argparse
import io
import os
import sys

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import landscape
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas

W, H = 330 * mm, 185.6 * mm            # 16:9
BG = HexColor("#0f1115")
PANEL = HexColor("#171a21")
LINE = HexColor("#2b313d")
INK = HexColor("#e8ecf3")
DIM = HexColor("#98a2b3")
ACC = HexColor("#7aa2f7")
OK = HexColor("#3ddc97")
BAD = HexColor("#ff6b6b")

FONT_CANDIDATES = [
    ("Thai", r"C:\Windows\Fonts\LeelawUI.ttf"),
    ("Thai", r"C:\Windows\Fonts\leelawad.ttf"),
    ("Thai", r"C:\Windows\Fonts\tahoma.ttf"),
]
BOLD_CANDIDATES = [
    ("ThaiB", r"C:\Windows\Fonts\LeelaUIb.ttf"),
    ("ThaiB", r"C:\Windows\Fonts\leelawdb.ttf"),
    ("ThaiB", r"C:\Windows\Fonts\tahomabd.ttf"),
]


def register_fonts():
    reg = bold = None
    for name, path in FONT_CANDIDATES:
        if os.path.exists(path):
            pdfmetrics.registerFont(TTFont(name, path))
            reg = name
            break
    for name, path in BOLD_CANDIDATES:
        if os.path.exists(path):
            pdfmetrics.registerFont(TTFont(name, path))
            bold = name
            break
    if not reg:
        sys.exit("no Thai-capable font found; Thai text would render as boxes")
    return reg, bold or reg


class Deck:
    def __init__(self, path, font, bold):
        self.c = rl_canvas.Canvas(path, pagesize=landscape((H, W)))
        self.c.setPageSize((W, H))
        self.f, self.b = font, bold
        self.n = 0

    # ---- primitives ---------------------------------------------------
    def _bg(self):
        self.c.setFillColor(BG)
        self.c.rect(0, 0, W, H, fill=1, stroke=0)

    def page(self, title, kicker=None):
        if self.n:
            self.c.showPage()
        self.n += 1
        self._bg()
        y = H - 20 * mm
        if kicker is None:
            kicker = "%02d" % self.n          # never hand-typed: it goes stale
        if kicker:
            self.c.setFont(self.f, 11)
            self.c.setFillColor(ACC)
            self.c.drawString(20 * mm, y, kicker)
            y -= 9 * mm
        self.c.setFont(self.b, 25)
        self.c.setFillColor(INK)
        self.c.drawString(20 * mm, y, title)
        self.c.setStrokeColor(LINE)
        self.c.setLineWidth(0.8)
        self.c.line(20 * mm, y - 6 * mm, W - 20 * mm, y - 6 * mm)
        self.c.setFont(self.f, 9)
        self.c.setFillColor(DIM)
        self.c.drawRightString(W - 20 * mm, 10 * mm, str(self.n))
        return y - 16 * mm

    def text(self, x, y, s, size=13, color=INK, bold=False, right=False):
        self.c.setFont(self.b if bold else self.f, size)
        self.c.setFillColor(color)
        (self.c.drawRightString if right else self.c.drawString)(x, y, s)
        return y

    def para(self, x, y, s, size=13, color=INK, bold=False, lead=None,
             right_margin=20 * mm):
        """Draw `s`, wrapped to the page.  Returns the y of the last line."""
        font = self.b if bold else self.f
        room = W - right_margin - x
        words, line, lines = s.split(" "), "", []
        for wd in words:
            trial = wd if not line else line + " " + wd
            if self.c.stringWidth(trial, font, size) <= room or not line:
                line = trial
            else:
                lines.append(line); line = wd
        if line:
            lines.append(line)
        step = (lead if lead is not None else size * 0.42) * mm
        for i, ln in enumerate(lines):
            self.text(x, y - i * step, ln, size, color, bold)
        return y - (len(lines) - 1) * step

    def bullets(self, y, rows, size=14, lead=9.5, x=20 * mm):
        for r in rows:
            if r == "":
                y -= lead * mm * 0.45
                continue
            bold = r.startswith("**")
            s = r.replace("*", "")
            self.c.setFillColor(ACC)
            self.c.setFont(self.f, size)
            self.c.drawString(x, y, "•")
            y = self.para(x + 7 * mm, y, s, size, INK if bold else DIM, bold,
                          lead=size * 0.40)
            y -= lead * mm
        return y

    def table(self, y, cols, rows, widths, x=20 * mm, size=12, hi=None):
        """hi: set of row indices to emphasise."""
        hi = hi or set()
        cx = x
        for c, w in zip(cols, widths):
            self.text(cx, y, c, size - 1.5, DIM)
            cx += w
        y -= 2.5 * mm
        self.c.setStrokeColor(LINE)
        self.c.line(x, y, x + sum(widths), y)
        y -= 7 * mm
        for i, row in enumerate(rows):
            cx = x
            em = i in hi
            for j, (v, w) in enumerate(zip(row, widths)):
                col = INK if em or j == 0 else DIM
                if v.startswith("+"):
                    col = OK
                elif v.startswith("\u2212") or v.startswith("-") and v[1:2].isdigit():
                    col = BAD
                self.text(cx, y, v, size, col, em)
                cx += w
            y -= 7.6 * mm
        return y

    def note(self, s, size=11.5):
        font = self.f
        room = W - 46 * mm - 6 * mm
        n, line = 1, ""
        for wd in s.split(" "):
            trial = wd if not line else line + " " + wd
            if self.c.stringWidth(trial, font, size) <= room or not line:
                line = trial
            else:
                n += 1; line = wd
        h = (15 + (n - 1) * 5.4) * mm
        self.c.setFillColor(PANEL)
        self.c.setStrokeColor(LINE)
        self.c.roundRect(20 * mm, 14 * mm, W - 40 * mm, h, 3 * mm,
                         fill=1, stroke=1)
        self.para(26 * mm, 14 * mm + h - 8.5 * mm, s, size, DIM,
                  lead=5.4, right_margin=26 * mm)

    def big(self, x, y, value, label, color=INK):
        self.text(x, y, value, 34, color, True)
        self.text(x, y - 8 * mm, label, 11, DIM)

    def save(self):
        self.c.showPage()
        self.c.save()


def build(path):
    font, bold = register_fonts()
    d = Deck(path, font, bold)
    c = d.c

    # ---- 1 title ------------------------------------------------------
    d._bg()
    d.n = 1
    d.text(20 * mm, H - 55 * mm, "จำแนกสัตว์ป่าจากภาพกล้องดักถ่าย", 34, INK, True)
    d.text(20 * mm, H - 70 * mm, "ด้วยภาพตัวอย่างเพียงใบเดียว", 34, ACC, True)
    d.text(20 * mm, H - 88 * mm,
           "ปรับ DoRA (video self-supervised, ICLR 2024) ด้วยวิดีโอสัตว์ป่าที่ไม่มี label",
           14, DIM)
    d.text(20 * mm, 30 * mm, "Capstone · One-Shot Wildlife Recognition", 12, DIM)
    d.text(20 * mm, 22 * mm, "ธันวาคม 2026", 12, DIM)

    # ---- 2 research question -----------------------------------------
    y = d.page("คำถามวิจัย")
    y = d.bullets(y, [
        "**การปรับ (fine-tune) โมเดลด้วยวิดีโอสัตว์ป่าที่ไม่มี label**",
        "ช่วยให้จำแนกสปีชีส์จากภาพกล้องดักถ่ายด้วยภาพตัวอย่างใบเดียวได้ดีขึ้นหรือไม่",
        "",
        "ภายใต้ domain shift: คนละกล้อง · กลางวัน/กลางคืน (ภาพอินฟราเรด) · สัตว์ใกล้/ไกล",
    ], 15, 10)
    y -= 6 * mm
    d.text(20 * mm, y, "คำถามนี้แยกเป็นสองข้อที่ตอบไม่เหมือนกัน", 13, INK, True)
    y -= 10 * mm
    y = d.table(y, ["", "คำถาม", "เป็นการเทียบปัจจัยเดียวไหม"],
            [["C vs A", "วิดีโอช่วยไหม", "ไม่ — ข้อมูล วิธี head งบ เปลี่ยนพร้อมกัน"],
             ["C vs A'", "วิธีวิดีโอดีกว่าวิธีภาพนิ่งไหม", "ใช่ — ต่างกันแค่วิธี"]],
            [30 * mm, 95 * mm, 150 * mm], hi={1})
    d.note("one-shot = ลงทะเบียนสปีชีส์ละ 1 ภาพ แล้วทายด้วยระยะ cosine · ไม่มีการเทรนตัวจำแนกเลย")

    # ---- 3 models -----------------------------------------------------
    y = d.page("โมเดลที่เปรียบเทียบ")
    y = d.table(y, ["", "คือ", "ปรับด้วยอะไร", "บทบาท"],
            [["A", "DINO ImageNet ViT-S/16", "ไม่ปรับ", "เส้นฐาน"],
             ["C", "DoRA (วิธีวิดีโอ)", "คลิป MammalNet", "โมเดลของเรา"],
             ["A'", "DINO (วิธีภาพนิ่ง)", "เฟรมจากคลิปชุดเดียวกัน", "ตัวเปรียบเทียบ"]],
            [22 * mm, 80 * mm, 90 * mm, 70 * mm], hi={1})
    y -= 6 * mm
    d.text(20 * mm, y, "ทั้งสามเริ่มจากน้ำหนักเดียวกัน (A) · ข้อมูลเดียวกัน · งบเท่ากัน",
           14, INK, True)
    y -= 9 * mm
    d.bullets(y, [
        "batch 8 · peak lr 1.5625e-5 · ~6,000 steps · fp16 · head 65,536 มิติ สุ่มเหมือนกัน",
        "ต่างกันแค่ objective กับมิติเวลา — จึงเป็นการเทียบปัจจัยเดียวจริง",
    ], 12.5, 8.5)
    d.note("โมเดล B (DoRA ที่ผู้เขียนปล่อย) ใช้ไม่ได้ — ลิงก์ทั้งสี่ตัว HTTP 404 ทุกตัว")

    # ---- 4 data -------------------------------------------------------
    y = d.page("ข้อมูล")
    y = d.table(y, ["", "ชุดข้อมูล", "ขนาด", "หมายเหตุ"],
            [["ฝึก", "MammalNet (คลิป YouTube)", "758 คลิป 11.8 ชม. 10 คลาส",
              "ไม่ใช้ label เลย"],
             ["ทดสอบ", "Caltech Camera Traps", "11 สปีชีส์ 3,337 ภาพ",
              "ภาพตัวอย่างกับภาพทดสอบคนละกล้อง"]],
            [22 * mm, 78 * mm, 85 * mm, 77 * mm])
    y -= 8 * mm
    d.text(20 * mm, y, "ความไม่ตรงกันของสองชุดนี้คือหัวใจของผลทั้งหมด", 14, INK, True)
    y -= 11 * mm
    y = d.table(y, ["", "วิดีโอที่ใช้ฝึก", "ภาพที่ใช้ทดสอบ"],
            [["ขนาดสัตว์", "เต็มจอ", "กลาง 3.1% ของเฟรม"],
             ["สี", "ภาพสี", "62% เป็นอินฟราเรดขาวดำ"],
             ["กล้อง", "เคลื่อนไหว ตามสัตว์", "นิ่ง สัตว์อยู่ไกลในฉากรก"],
             ["สปีชีส์", "10 คลาส", "11 คลาส — ตรงกันแค่ 6"]],
            [40 * mm, 110 * mm, 120 * mm])

    # ---- 5 method -----------------------------------------------------
    y = d.page("วิธีการ")
    d.bullets(y, [
        "**1. ปรับ backbone ด้วยวิดีโอ (ครั้งเดียว)** — self-supervised ไม่ใช้ label",
        "**2. ลงทะเบียน** — ภาพตัวอย่าง 1 ใบต่อสปีชีส์ -> เวกเตอร์ 384 มิติ = prototype",
        "**3. ทาย** — ภาพใหม่ -> เวกเตอร์ -> cosine กับทุก prototype -> ใกล้สุดคือคำตอบ",
        "**4. วัดผล** — สุ่มภาพตัวอย่างใหม่ 100-200 รอบ รายงาน mean ± std",
        "",
        "ไม่มี classifier ไม่มี gradient ตอนใช้งาน — เพิ่มสปีชีส์ที่ 12 คือเพิ่มเวกเตอร์อีกตัว",
    ], 14, 10)
    d.note("การสุ่มภาพตัวอย่างหลายรอบไม่ใช่พิธีกรรม: ความแม่นแกว่ง 7%-27% จากการเปลี่ยนภาพใบเดียว")

    # ---- 6 training ---------------------------------------------------
    y = d.page("การฝึกและเทคนิคที่ต้องใช้")
    d.text(20 * mm, y, "การฝึกแบบตรงไปตรงมาทำให้โมเดลแย่ลง 14.5 pp — ต้องมี 3 เทคนิค",
           14, INK, True)
    y -= 12 * mm
    y = d.table(y, ["เทคนิค", "แก้อะไร", "ได้คืน"],
                [["freeze block 0-8", "ชั้นต้นถูกเขียนทับ", "+9.3 pp"],
                 ["LP-FT (อุ่น head ก่อน)", "head 65,536 มิติ เริ่มจากสุ่ม", "+2.2 pp"],
                 ["grayscale 0.6", "ฝึกเห็นภาพสี 80% แต่ทดสอบเป็น IR 62%", "+2.2 pp"]],
                [62 * mm, 125 * mm, 40 * mm], hi={0, 1, 2})
    y -= 8 * mm
    d.bullets(y, [
        "รวมสามอย่างอธิบายความเสียหายได้ 79% — ไม่ใช่แค่ 'ปรับแล้วแย่ลง' แต่รู้ว่าแย่เพราะอะไร",
        "ทุกตัวอ่านจากซอร์สโค้ดก่อน แล้วค่อยวัด ไม่ใช่ลองสุ่มไปเรื่อย",
    ], 12.5, 8.5)

    # ---- 7 main result ------------------------------------------------
    y = d.page("ผลหลัก")
    y = d.table(y, ["", "k=1", "k=5", "k=10"],
                [["A  (ไม่ปรับ)", "20.5", "34.7", "38.1"],
                 ["C  (วิธีวิดีโอ)", "20.6", "35.2", "38.3"],
                 ["A' (วิธีภาพนิ่ง)", "20.0", "34.3", "37.8"]],
                [70 * mm, 45 * mm, 45 * mm, 45 * mm], hi={1})
    y -= 10 * mm
    d.text(20 * mm, y, "11 คลาส 550 ภาพ 100 episode ร่วมกัน · สุ่มได้ 9.1%", 11.5, DIM)
    y -= 16 * mm
    d.big(20 * mm, y, "6 / 6", "ช่องที่ C ชนะหรือเสมอ A", OK)
    d.big(110 * mm, y, "6 / 6", "ช่องที่ A' แพ้ A", BAD)
    d.big(205 * mm, y, "≤ 0.5 pp", "ความต่างสูงสุดในช่องเดียว", DIM)
    d.note("ไม่มีช่องไหนใหญ่กว่าความแกว่ง 3-4 pp -> อ่านช่องเดียวไม่ได้ "
           "แต่เครื่องหมายไม่พลิกเลยข้าม k 3 ค่า × norm 2 แบบ บน episode ชุดเดียวกัน")

    # ---- 8 the honest framing ----------------------------------------
    y = d.page("คำตอบมีสองส่วน และต้องพูดทั้งคู่")
    y -= 4 * mm
    d.text(20 * mm, y, "1 · ปรับด้วยวิดีโอช่วยไหม", 16, INK, True)
    y -= 10 * mm
    d.text(26 * mm, y, "ช่วยน้อยมาก ประมาณครึ่งแต้ม และอยู่ในช่วงความแกว่งของทุกช่อง",
           14, DIM)
    y -= 16 * mm
    d.text(20 * mm, y, "2 · วิธีวิดีโอดีกว่าวิธีภาพนิ่งไหม", 16, INK, True)
    y -= 10 * mm
    d.text(26 * mm, y, "ดีกว่าอย่างสม่ำเสมอ — C ชนะ A ทั้ง 6 ช่อง ขณะที่ A' แพ้ทั้ง 6 ช่อง",
           14, OK)
    y -= 18 * mm
    d.bullets(y, [
        "พูดข้อแรกอย่างเดียว = ซ่อนว่าทางเลือกอีกทางแย่กว่า",
        "พูดข้อสองอย่างเดียว = อ้างชัยชนะในงานที่ไม่มีวิธีไหนชนะการไม่ทำอะไรเลยชัด ๆ",
    ], 13, 9)

    # ---- 9 specialisation ---------------------------------------------
    y = d.page("ปรับแล้วเกิดอะไรขึ้น: โมเดลเฉพาะทางขึ้น")
    y = d.table(y, ["กลุ่มภาพ", "แนวโน้มตลอด 3,000 steps", "ท้ายสุด"],
                [["สปีชีส์ที่อยู่ในวิดีโอ", "ขึ้นแล้วค้าง", "+0.5 ไม่เคยต่ำกว่า A"],
                 ["ภาพสี", "ขึ้นแล้วค้าง", "+0.5 ไม่เคยต่ำกว่า A"],
                 ["สปีชีส์ที่ไม่อยู่ในวิดีโอ", "ลงตลอด", "\u22121.4"],
                 ["ภาพอินฟราเรด (62%)", "ลงตลอด", "\u22121.0"],
                 ["สปีชีส์ตัวแทนระดับสกุล", "ลงตลอด", "\u22122.0 แย่สุด"]],
                [78 * mm, 110 * mm, 80 * mm], hi={0, 1, 4})
    y -= 8 * mm
    d.text(20 * mm, y, "ไม่มีกลุ่มไหน peak ที่เดียวกับยอดรวม", 14, INK, True)
    y -= 9 * mm
    d.bullets(y, [
        "ยอดรวม peak ที่ 600-900 steps เพราะเป็นจุดที่ฝ่ายได้หยุดชนะฝ่ายเสีย",
        "ไม่ใช่เพราะโมเดลหยุดเรียน — เทรนนานขึ้นจึงไม่ใช่ทางแก้",
    ], 12.5, 8.5)

    # ---- 10 proxy species ---------------------------------------------
    y = d.page("ข้อค้นพบ: ป้ายที่ \u201cเกือบถูก\u201d แย่กว่าไม่มีป้าย")
    y = d.table(y, ["คลาส", "คลิปที่เทรน", "k=5 เทียบ A", "ชนะกี่รอบ"],
                [["พอสสัม", "ไม่มีเลย", "+6.8", "94%"],
                 ["กระรอก", "113 คลิป", "+5.6", "95%"],
                 ["กวาง", "111 คลิป", "+3.1", "84%"],
                 ["สุนัข แรคคูน สกั๊งค์ โคโยตี",
                  "131 / 49 / ไม่มี / 84 (หมาป่า)",
                  "ไม่ขยับ", "30-44%"],
                 ["จิ้งจอก", "83 คลิป", "−1.2", "26%"],
                 ["บ็อบแคท", "69 คลิป", "−1.3", "14%"],
                 ["แมวบ้าน", "3 คลิป และเป็นแมวป่า", "−0.5", "6%"],
                 ["กระต่าย", "14 คลิป และเป็นกระต่ายป่า", "−1.7", "10%"]],
                [56 * mm, 98 * mm, 34 * mm, 28 * mm], hi={0, 7, 8})
    y -= 13 * mm
    d.text(20 * mm, y,
           "วิดีโกมีสัตว์ตัวนั้นหรือไม่ ทำนายไม่ได้ว่าโมเดลจะดีขึ้นกับสัตว์ตัวนั้น",
           14, BAD, True)
    y -= 12 * mm
    d.bullets(y, [
        "**ไม่มีคลาสตัวแทนใดดีขึ้นเลย** สองตัวที่มีแต่คลิปสปีชีส์อื่น — กระต่ายกับแมวบ้าน — แย่ลงใน 90% และ 94% ของรอบ",
        "โคโยตีที่มีคลิปหมาป่า 84 คลิป กลับไม่ขยับ — ความเสียหายขึ้นกับการมีคลิปจริงน้อยแค่ไหน",
        "ค่าเกลี่ยรายกลุ่มกลบเรื่องนี้ไว้ — รายงานแค่ seen/proxy/unseen จะอ้างเป็นลำดับขั้นที่ตัวเลขรายคลาสไม่รองรับ",
    ], 12.5, 8.5)

    # ---- 11 features describe the camera ------------------------------
    y = d.page("ข้อค้นพบ: feature อธิบาย \u201cกล้อง\u201d พอ ๆ กับ \u201cสัตว์\u201d")
    y = d.table(y, ["การทดลอง", "ผล"],
                [["ใช้ภาพตัวอย่างจากชุดข้อมูลอื่น (ENA24 สปีชีส์เดียวกัน)",
                  "\u221210 pp ที่ k=5"],
                 ["ครอปภาพตัวอย่างให้เหลือแต่ตัวสัตว์ (ใช้ bounding box)",
                  "ได้ 0 ไม่ช่วยเลย"],
                 ["เทียบแผนที่ attention ของ A, C, A'", "มองที่เดียวกันหมด"],
                 ["ความเสถียรข้ามกล้องหลังปรับ", "ไม่ดีขึ้นเลยทั้ง 10 checkpoint"]],
                [175 * mm, 90 * mm], hi={0, 1})
    y -= 14 * mm
    d.bullets(y, [
        "**ถ้าจับคู่ที่ตัวสัตว์ ภาพพอร์ตเทรตชัด ๆ ต้องเป็นภาพตัวอย่างที่ดีเยี่ยม — แต่ไม่ช่วยเลย**",
        "การครอปตัดพื้นหลัง แสง และลายเซ็นกล้อง ซึ่งเป็นสิ่งที่การจับคู่ใช้อยู่จริง",
        "DoRA ออกแบบมาเพื่อแก้เรื่องนี้โดยตรง (mask ตัววัตถุ) และวัดได้ว่าไม่ได้แก้",
    ], 12.5, 9)

    # ---- 12 strengths / weaknesses ------------------------------------
    y = d.page("จุดแข็งและจุดอ่อน")
    ys = y
    d.text(20 * mm, ys, "จุดแข็ง", 15, OK, True)
    d.bullets(ys - 10 * mm, [
        "ชนะวิธีภาพนิ่งบนข้อมูล จุดเริ่ม และงบเดียวกัน",
        "ทำซ้ำข้อค้นพบหลักของ DoRA ในโดเมนที่ paper ไม่เคยทดสอบ",
        "ช่วยมากที่สุดตอนภาพตัวอย่างให้ข้อมูลน้อย (ภาพ IR)",
        "อธิบายความเสียหายได้ 79% ไม่ใช่รายงานผลลบเปล่า",
        "เทคนิคที่ใช้ยังลดหน่วยความจำ 62% และเวลา 35%",
    ], 11.5, 7.6, 24 * mm)
    d.text(175 * mm, ys, "จุดอ่อน", 15, BAD, True)
    d.bullets(ys - 10 * mm, [
        "กำไรเล็กมาก ไม่เกิน 0.5 pp ต่อช่อง",
        "ไม่มีสภาพแวดล้อมไหนที่ได้เปรียบจริงเมื่อคุมสปีชีส์",
        "สปีชีส์ตัวแทนแย่ลง 2.0 pp",
        "กลไก object discovery ของ DoRA ไม่ทำงานตามที่อ้าง",
        "เทรนนานขึ้นไม่ช่วย",
        "run ละครั้ง ไม่มี seed ซ้ำ",
    ], 11.5, 7.6, 179 * mm)

    # ---- 13 method lessons --------------------------------------------
    y = d.page("บทเรียนเชิงวิธีวิจัย")
    d.bullets(y, [
        "**ตัววัดแทน (k-NN proxy) ให้เครื่องหมายกลับด้าน** — บอกว่าทุก checkpoint แย่กว่า A "
        "แต่บน metric จริง C ชนะ · ใช้คัด checkpoint ได้ ใช้สรุปไม่ได้",
        "",
        "**effective rank และ mean cosine วัดความมีประโยชน์ไม่ได้** — ขัดแย้งกับความแม่น 5 ครั้ง",
        "",
        "**train loss หลอกเมื่อเทียบข้ามวิธี** — A' loss ต่ำกว่าแต่ feature แย่กว่า 9 pp",
        "",
        "**แกนทุกแกนในชุดทดสอบพันกับสปีชีส์** — \u201cผลเรื่องแสง +0.70 pp\u201d "
        "เหลือ 0.05 pp เมื่อคุมสปีชีส์ คือ 93% เป็นสิ่งลวง",
        "",
        "**เขียนคำทำนายก่อนวัด** — ของเราผิด 3 จาก 5 ข้อ และคงไม่รู้ตัวถ้าไม่ได้เขียนไว้",
    ], 12.5, 7.4)

    # ---- 14 limitations ------------------------------------------------
    y = d.page("ข้อจำกัดและงานต่อไป")
    d.text(20 * mm, y, "ข้อจำกัด", 15, INK, True)
    y = d.bullets(y - 10 * mm, [
        "ไม่มี seed ซ้ำที่ไหนเลย ทุกตัวเลขมาจาก run เดียว",
        "ไม่มี control ที่ฝึกด้วยวิดีโอที่ไม่ใช่สัตว์ จึงแยก \u201cวิดีโอสัตว์\u201d "
        "ออกจาก \u201cวิดีโอเฉย ๆ\u201d ไม่ได้",
        "โมเดล B ใช้ไม่ได้ (ลิงก์ 404) จึงตอบไม่ได้ว่าปรับแล้วดีกว่า DoRA ที่ตีพิมพ์ไหม",
        "เทียบที่จำนวน step ไม่ใช่จำนวนพิกเซล — ต่อ step วิธีวิดีโอเห็นภาพมากกว่าราว 8 เท่า",
        "ชุดฝึก 758 คลิป เล็กกว่าที่ recipe ออกแบบไว้ราว 900 เท่า",
    ], 12, 8, 24 * mm)
    y -= 6 * mm
    d.text(20 * mm, y, "งานต่อไป", 15, INK, True)
    d.bullets(y - 10 * mm, [
        "ขยายคลังวิดีโอให้ครอบคลุมสปีชีส์ตัวจริง แทนการใช้ตัวแทนระดับสกุล",
        "ทดสอบกับชุดข้อมูลที่สปีชีส์ตรงกับวิดีโอมากกว่า เช่น Snapshot Serengeti "
        "ซึ่ง MammalNet รองรับ 18 จาก 25 คลาส",
    ], 12, 8, 24 * mm)

    # ---- 15 demo --------------------------------------------------------
    y = d.page("Demo")
    d.bullets(y, [
        "**หน้าเว็บที่เล่นได้จริง ไม่มี backend** — feature คำนวณไว้ล่วงหน้า cosine ทำใน JS",
        "เลือกภาพตัวอย่างเอง · k = 1-8 · สลับโมเดล A / C / A' · กรองผลตามสภาพภาพ",
        "**อัปโหลดรูปของตัวเอง** — รันโมเดลในเบราว์เซอร์ ภาพไม่ถูกส่งไปไหน",
        "**เพิ่มคลาสของตัวเอง** — ตั้งชื่อ ใส่รูป ใช้ได้ทันที ไม่มีการเทรน",
        "",
        "สิ่งที่อยากให้ผู้ใช้เห็นด้วยตาตัวเอง:",
    ], 13, 9)
    y -= 56 * mm
    d.bullets(y, [
        "กดสุ่มภาพตัวอย่างใหม่ซ้ำ ๆ แล้วเห็นความแม่นแกว่ง 7%-27%",
        "เพิ่มคลาสของตัวเองแล้วเห็นความแม่นรวมลดลง — ราคาของการเพิ่มคลาส",
    ], 12, 8, 24 * mm)

    d.save()
    return d.n


def build_en(path):
    """The same deck in English. Numbers are identical by construction:
    both builders read them from the same source, outputs/results/FINDINGS.md,
    and any edit to one must be mirrored in the other."""
    font, bold = register_fonts()
    d = Deck(path, font, bold)

    # ---- 1 title ------------------------------------------------------
    d._bg()
    d.n = 1
    d.text(20 * mm, H - 52 * mm, "One-Shot Wildlife Recognition", 34, INK, True)
    d.text(20 * mm, H - 67 * mm, "from Camera-Trap Images", 34, ACC, True)
    d.text(20 * mm, H - 85 * mm,
           "Fine-tuning DoRA, a video self-supervised ViT (ICLR 2024), "
           "on unlabelled wildlife video", 14, DIM)
    d.text(20 * mm, 30 * mm, "Capstone Project", 12, DIM)
    d.text(20 * mm, 22 * mm, "December 2026", 12, DIM)

    # ---- 2 research question -----------------------------------------
    y = d.page("Research question")
    y = d.bullets(y, [
        "**Does fine-tuning a backbone on unlabelled wildlife video**",
        "improve one-shot species classification on camera-trap images?",
        "",
        "Under domain shift: different cameras, day vs night (infrared), "
        "animal near vs far",
    ], 15, 10)
    y -= 6 * mm
    d.text(20 * mm, y, "The question splits in two, and the two halves "
                       "do not have the same answer", 13, INK, True)
    y -= 10 * mm
    y = d.table(y, ["", "asks", "one-factor comparison?"],
                [["C vs A", "does video fine-tuning help at all",
                  "no - data, method, head and budget all move"],
                 ["C vs A'", "is the video method better than the image method",
                  "yes - only the method differs"]],
                [30 * mm, 110 * mm, 135 * mm], hi={1})
    d.note("one-shot = register one image per species, classify by cosine "
           "distance - no classifier is trained anywhere in the project")

    # ---- 3 models -----------------------------------------------------
    y = d.page("Models compared")
    y = d.table(y, ["", "what it is", "fine-tuned on", "role"],
                [["A", "DINO ImageNet ViT-S/16", "nothing", "baseline"],
                 ["C", "DoRA (video method)", "MammalNet clips", "our model"],
                 ["A'", "DINO (image method)", "frames from the same clips",
                  "comparison"]],
                [22 * mm, 80 * mm, 90 * mm, 70 * mm], hi={1})
    y -= 6 * mm
    d.text(20 * mm, y, "All three start from the same weights (A), see the "
                       "same data, get the same budget", 14, INK, True)
    y -= 9 * mm
    d.bullets(y, [
        "batch 8 - peak lr 1.5625e-5 - about 6,000 steps - fp16 - "
        "the same random 65,536-dim head",
        "Only the objective and the time dimension differ, which is what "
        "makes C vs A' a one-factor comparison",
    ], 12.5, 8.5)
    d.note("Model B, the published DoRA checkpoint, could not be used: "
           "all four release links return HTTP 404")

    # ---- 4 data -------------------------------------------------------
    y = d.page("Data")
    y = d.table(y, ["", "dataset", "size", "note"],
                [["train", "MammalNet (YouTube clips)",
                  "758 clips, 11.8 h, 10 classes", "no labels used"],
                 ["test", "Caltech Camera Traps", "11 species, 3,337 images",
                  "reference and query from different cameras"]],
                [22 * mm, 78 * mm, 85 * mm, 85 * mm])
    y -= 8 * mm
    d.text(20 * mm, y, "The mismatch between these two sets explains "
                       "every result that follows", 14, INK, True)
    y -= 11 * mm
    y = d.table(y, ["", "training video", "test images"],
                [["animal size", "fills the frame",
                  "median 3.1% of the frame"],
                 ["colour", "colour footage", "62% infrared greyscale"],
                 ["camera", "moving, following the animal",
                  "static, animal small and far in clutter"],
                 ["species", "10 classes", "11 classes - only 6 overlap"]],
                [42 * mm, 112 * mm, 116 * mm])

    # ---- 5 method -----------------------------------------------------
    y = d.page("Method")
    d.bullets(y, [
        "**1. Fine-tune the backbone on video, once** - self-supervised, "
        "no labels",
        "**2. Register** - one reference image per species -> a 384-dim "
        "vector = its prototype",
        "**3. Predict** - new image -> vector -> cosine against every "
        "prototype -> nearest wins",
        "**4. Evaluate** - redraw the reference images 100-200 times, "
        "report mean and standard deviation",
        "",
        "No classifier, no gradients at inference. Adding a twelfth species "
        "means adding one more vector.",
    ], 14, 10)
    d.note("Redrawing the references is not a formality: accuracy swings "
           "between 7% and 27% on the choice of a single image")

    # ---- 5b what DoRA is ----------------------------------------------
    y = d.page("What DoRA does that DINO does not")
    y = d.bullets(y, [
        "Both are **self-supervised distillation**: a student is trained to "
        "match a teacher that is an EMA of itself. No labels anywhere.",
        "DINO shows the student **two crops of one image**.",
        "DoRA shows it **8 frames, 1 per second**, and before that it "
        "**finds the objects**: the [CLS] attention of 3 heads, separated "
        "with Sinkhorn-Knopp, then **tracked across the 8 frames**.",
        "Each tracked object becomes one **masked global view**, so the "
        "student sees 3 masked globals + 6 local crops.",
        "",
        "That is the whole claim under test: an objective that has to follow "
        "an animal through time should learn what the animal is.",
    ], 13.5, 9.5)
    y -= 10 * mm                      # measured from the bullets, never fixed
    d.big(20 * mm, y, "7,128", "tokens per sample, DoRA", INK)
    d.big(95 * mm, y, "694", "tokens per sample, DINO", DIM)
    d.big(165 * mm, y, "10x", "cost per optimiser step", BAD)
    d.note("The attention matrix is built by hand and returned, because the "
           "tracker needs it - so every one of the 12 blocks keeps its full "
           "N x N attention for the backward pass")

    # ---- 5c the run ----------------------------------------------------
    y = d.page("The run")
    y = d.table(y, ["", "model C (DoRA)", "model A' (DINO)"],
                [["GPU", "Colab L4, 22 GiB", "same"],
                 ["batch", "8", "8 - matched on purpose"],
                 ["peak memory", "15.7 GiB", "2.5 GiB"],
                 ["seconds / step", "1.59", "0.158"],
                 ["optimiser steps", "6,000", "5,885 (98%)"],
                 ["wall clock", "2.7 h", "13.5 min"],
                 ["peak learning rate", "1.5625e-5", "1.5625e-5"]],
                [60 * mm, 80 * mm, 80 * mm], hi={1, 4, 6})
    y -= 10 * mm
    d.bullets(y, [
        "**Matched on steps and batch, not on pixels.** Those are what the "
        "optimiser and the lr schedule see; per step DoRA still sees ~8x "
        "more frame views, which is a limitation we state.",
        "**The printed lr is not the real one.** Both trainers apply DINO's "
        "linear scaling rule, lr x batch / 256, so lr: 0.0005 in the log "
        "is **1.5625e-5** in fact - 6-16x below the paper's.",
    ], 12.5, 8.5)

    # ---- 6 training ---------------------------------------------------
    y = d.page("Training, and the three interventions it needed")
    d.text(20 * mm, y, "Fine-tuning the obvious way made the model 14.5 pp "
                       "WORSE than not fine-tuning at all", 14, INK, True)
    y -= 12 * mm
    y = d.table(y, ["intervention", "what it fixes", "recovers"],
                [["freeze blocks 0-8", "early layers being overwritten",
                  "+9.3 pp"],
                 ["LP-FT (warm the head first)",
                  "the 65,536-dim head starts random", "+2.2 pp"],
                 ["grayscale 0.6",
                  "training sees colour 80% of the time, the test set is "
                  "62% infrared", "+2.2 pp"]],
                [70 * mm, 145 * mm, 45 * mm], hi={0, 1, 2})
    y -= 8 * mm
    d.bullets(y, [
        "Together they account for 79% of the damage - not 'fine-tuning "
        "failed' but 'here is what fails, and in what proportion'",
        "Each was read out of the source code first and measured second, "
        "not found by trying settings at random",
    ], 12.5, 8.5)

    # ---- 6b why it failed ---------------------------------------------
    y = d.page("Why the obvious run failed: measured, not guessed")
    y = d.table(y, ["checkpoint", "train loss", "effective rank",
                    "mean cosine", "k-NN macro"],
                [["A (no fine-tuning)", "-", "28.9", "0.344", "33.6%"],
                 ["epoch 0", "11.78", "26.8", "0.386", "32.1%"],
                 ["epoch 3", "10.86", "13.4", "0.566", "27.8%"],
                 ["epoch 6", "3.73", "11.4", "0.590", "19.1%"],
                 ["epoch 19 (last)", "1.39", "12.7", "0.525", "26.1%"]],
                [58 * mm, 42 * mm, 48 * mm, 42 * mm, 42 * mm], hi={0, 3})
    y -= 12 * mm
    d.text(20 * mm, y, "It solved its pretext task perfectly and the "
                       "solution did not transfer", 15, BAD, True)
    y -= 12 * mm
    d.bullets(y, [
        "The loss fell **88%** against ln(65536) = 11.09 for a uniform "
        "guess, while the representation lost **61% of its usable "
        "dimensions**",
        "**Partial collapse, not collapse**: full collapse would read rank "
        "~1 and chance accuracy",
        "The recovery after epoch 6 is **not** the dimensions coming back - "
        "rank moves 11.4 to 12.7 while accuracy gains 7 pp. The surviving "
        "subspace is reorganised, not regrown.",
        "**So neither rank nor mean cosine measures usefulness.** Five times "
        "in this project they moved the wrong way; only the k-NN macro "
        "tracked it every time.",
    ], 12.5, 8.5)

    # ---- 7 main result ------------------------------------------------
    y = d.page("Main result")
    y = d.table(y, ["", "k=1", "k=5", "k=10"],
                [["A   (no fine-tuning)", "20.5", "34.7", "38.1"],
                 ["C   (video method)", "20.6", "35.2", "38.3"],
                 ["A'  (image method)", "20.0", "34.3", "37.8"]],
                [70 * mm, 45 * mm, 45 * mm, 45 * mm], hi={1})
    y -= 10 * mm
    d.text(20 * mm, y, "11 classes, 550 queries, 100 shared episodes - "
                       "chance is 9.1%", 11.5, DIM)
    y -= 16 * mm
    d.big(20 * mm, y, "6 / 6", "cells where C beats or ties A", OK)
    d.big(115 * mm, y, "6 / 6", "cells where A' loses to A", BAD)
    d.big(215 * mm, y, "<= 0.5 pp", "largest gap in any single cell", DIM)
    d.note("No cell is larger than the 3-4 pp spread, so no cell stands on "
           "its own - but the sign never flips across 3 values of k and "
           "2 normalisations, on the same episodes")

    # ---- 8 the honest framing ----------------------------------------
    y = d.page("The answer has two parts, and both must be reported")
    y -= 4 * mm
    d.text(20 * mm, y, "1 - Does video fine-tuning help?", 16, INK, True)
    y -= 10 * mm
    d.text(26 * mm, y, "Barely. About half a point, inside the spread of "
                       "every cell.", 14, DIM)
    y -= 16 * mm
    d.text(20 * mm, y, "2 - Is the video method better than the image "
                       "method?", 16, INK, True)
    y -= 10 * mm
    d.text(26 * mm, y, "Consistently yes. C beats A in all 6 cells while "
                       "A' loses in all 6.", 14, OK)
    y -= 18 * mm
    d.bullets(y, [
        "Reporting only the first hides that the alternative is worse",
        "Reporting only the second claims a win on a task where nothing "
        "clearly beats doing nothing",
    ], 13, 9)

    # ---- 9 specialisation ---------------------------------------------
    y = d.page("What fine-tuning actually does: it specialises")
    y = d.table(y, ["slice of the test set", "trend over 3,000 steps",
                    "at the end"],
                [["species present in the video", "rises, then holds",
                  "+0.5, never below A"],
                 ["colour images", "rises, then holds", "+0.5, never below A"],
                 ["species absent from the video", "falls throughout", "-1.4"],
                 ["infrared images (62% of queries)", "falls throughout",
                  "-1.0"],
                 ["species present only by genus", "falls throughout",
                  "-2.0, the worst"]],
                [86 * mm, 102 * mm, 82 * mm], hi={0, 1, 4})
    y -= 8 * mm
    d.text(20 * mm, y, "No slice peaks where the overall number peaks",
           14, INK, True)
    y -= 9 * mm
    d.bullets(y, [
        "The total peaks at 600-900 steps because that is where the gain "
        "stops outrunning the loss",
        "Not because the model stops learning - so training longer is not "
        "the fix",
    ], 12.5, 8.5)

    # ---- 10 proxy species ---------------------------------------------
    y = d.page("Finding: a near-miss label is worse than no label")
    y = d.table(y, ["class", "video footage of it", "k=5 vs A", "draws won"],
                [["opossum", "none", "+6.8", "94%"],
                 ["squirrel", "113 clips", "+5.6", "95%"],
                 ["deer", "111 clips", "+3.1", "84%"],
                 ["dog, raccoon, skunk, coyote", "131 / 49 / none / 84 wolf",
                  "flat", "30-44%"],
                 ["fox", "83 clips", "-1.2", "26%"],
                 ["bobcat", "69 clips", "-1.3", "14%"],
                 ["cat", "3 clips, and they are wild cats", "-0.5", "6%"],
                 ["rabbit", "14 clips, and they are hares", "-1.7", "10%"]],
                [62 * mm, 98 * mm, 30 * mm, 28 * mm], hi={0, 6, 7})
    y -= 13 * mm
    d.text(20 * mm, y, "Whether the video contained a species does NOT "
                       "predict whether the model improves on it", 14, BAD, True)
    y -= 12 * mm
    d.bullets(y, [
        "**No genus proxy gains.** The two whose only footage was a "
        "different species - rabbit as hare, cat as wild cats - lose in 90% "
        "and 94% of draws",
        "coyote, the proxy with 84 clips, is flat: inside that group the "
        "damage tracks how little real footage there was",
        "The group means hide this. Reporting only "
        "seen/proxy/unseen would have claimed a gradient that the "
        "per-class numbers do not support",
        "On the two-class subset the model still beats a coin flip by only "
        "1.7 pp",
    ], 12.5, 8.5)

    # ---- 11 features describe the camera ------------------------------
    y = d.page("Finding: the features describe the camera as much as "
               "the animal")
    y = d.table(y, ["experiment", "result"],
                [["references taken from a different dataset "
                  "(ENA24, same species)", "-10 pp at k=5"],
                 ["references cropped to the animal using bounding boxes",
                  "no gain at all"],
                 ["attention maps of A, C and A' compared",
                  "all three look in the same places"],
                 ["across-camera stability after fine-tuning",
                  "no better, at any of 10 checkpoints"]],
                [180 * mm, 90 * mm], hi={0, 1})
    y -= 14 * mm
    d.bullets(y, [
        "**If matching were about the animal, a clean close-up would be an "
        "ideal reference - and it is not**",
        "Cropping removes background, lighting and camera signature, which "
        "is what the matching is actually using",
        "DoRA is designed to address exactly this, by masking the discovered "
        "object, and measurably does not",
    ], 12.5, 9)

    # ---- 12 strengths / weaknesses ------------------------------------
    y = d.page("Strengths and weaknesses")
    ys = y
    d.text(20 * mm, ys, "Strengths", 15, OK, True)
    d.bullets(ys - 10 * mm, [
        "Beats the image method on identical data, init and budget",
        "Reproduces DoRA's central claim in a domain the paper never tested",
        "Helps most where the reference carries least information "
        "(infrared references)",
        "79% of the degradation is attributed, not just reported",
        "The interventions also cut memory 62% and time 35%",
    ], 11.5, 7.6, 24 * mm)
    d.text(173 * mm, ys, "Weaknesses", 15, BAD, True)
    d.bullets(ys - 10 * mm, [
        "The gain is tiny: at most 0.5 pp in any cell",
        "No environment favours it once species are controlled",
        "Genus-proxy species get 2.0 pp worse",
        "DoRA's object-discovery mechanism does not deliver what it claims",
        "Training longer does not help",
        "One run each, no seed repeats",
    ], 11.5, 7.6, 177 * mm)

    # ---- 13 method lessons --------------------------------------------
    y = d.page("Lessons about method")
    d.bullets(y, [
        "**The k-NN proxy gave the wrong sign** - it said every checkpoint "
        "was worse than A; on the real metric C wins. Usable for picking a "
        "checkpoint, not for deciding whether fine-tuning helped",
        "",
        "**Effective rank and mean cosine do not measure usefulness** - "
        "they contradicted accuracy five separate times",
        "",
        "**Training loss misleads across methods** - A' reached a lower loss "
        "with features 9 pp worse",
        "",
        "**Every axis of this test set is confounded with species** - an "
        "apparent +0.70 pp lighting effect fell to 0.05 pp once species were "
        "held fixed: 93% of it was an artefact",
        "",
        "**Write predictions down before measuring** - three of our five "
        "were wrong, and we would not have noticed otherwise",
    ], 12.5, 7.4)

    # ---- 14 limitations ------------------------------------------------
    y = d.page("Limitations and future work")
    d.text(20 * mm, y, "Limitations", 15, INK, True)
    y = d.bullets(y - 10 * mm, [
        "No seed repeats anywhere - every number comes from a single run",
        "No control trained on non-animal video, so 'animal video' cannot be "
        "separated from 'video at all'",
        "Model B is unobtainable (404), so we cannot say whether this "
        "improves on the published DoRA",
        "Matched on optimizer steps, not pixels - per step the video method "
        "sees roughly 8x more frame views",
        "758 clips is about 900x smaller than the recipe was designed for",
    ], 12, 8, 24 * mm)
    y -= 6 * mm
    d.text(20 * mm, y, "Future work", 15, INK, True)
    d.bullets(y - 10 * mm, [
        "Build the video corpus around the actual species rather than "
        "genus-level stand-ins",
        "Test on a dataset whose species the video covers better, such as "
        "Snapshot Serengeti, where MammalNet supplies 18 of 25 classes",
    ], 12, 8, 24 * mm)

    # ---- 15 demo --------------------------------------------------------
    y = d.page("Demo")
    d.bullets(y, [
        "**A page that runs with no backend** - features precomputed, "
        "cosine done in JavaScript",
        "Pick your own reference images - k = 1 to 8 - switch between "
        "A, C and A' - filter results by image condition",
        "**Upload your own photo** - the backbone runs in the browser, "
        "the image is never sent anywhere",
        "**Add your own class** - name it, give it images, use it "
        "immediately, nothing is trained",
        "",
        "What we want a visitor to see for themselves:",
    ], 13, 9)
    y -= 56 * mm
    d.bullets(y, [
        "Redraw the references repeatedly and watch accuracy swing "
        "between 7% and 27%",
        "Add a class of your own and watch overall accuracy drop - the "
        "price of another class",
    ], 12, 8, 24 * mm)

    d.save()
    return d.n


def check_glyphs(path, font_name):
    """Every character the deck draws must exist in the font."""
    src = io.open(path, encoding="utf-8").read()
    face = pdfmetrics.getFont(font_name).face
    cmap = getattr(face, "charToGlyph", None)
    if not cmap:
        return []
    used = set()
    for line in src.splitlines():
        t = line.strip()
        if t.startswith("#") or '"' not in line and "'" not in line:
            continue
        used.update(line)
    missing = sorted(ch for ch in used
                     if ord(ch) > 127 and ord(ch) not in cmap)
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=("en", "th"), default="en")
    ap.add_argument("--out")
    a = ap.parse_args()
    if not a.out:
        a.out = "outputs/slides_%s.pdf" % a.lang
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    n = (build_en if a.lang == "en" else build)(a.out)
    missing = check_glyphs(__file__, "Thai")
    if missing:
        sys.exit("font lacks glyphs for: %s -- they would render as boxes"
                 % " ".join("U+%04X %s" % (ord(c), c) for c in missing))
    print("wrote %s (%d slides, %.0f KB)"
          % (a.out, n, os.path.getsize(a.out) / 1024))


if __name__ == "__main__":
    main()
