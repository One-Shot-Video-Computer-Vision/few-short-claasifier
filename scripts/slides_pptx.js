// Render the JSON that scripts/slides_json.py records into a .pptx, so the deck
// can be opened in Canva, PowerPoint or Slides and edited there.
//
// The PDF is the source of the text; this file only decides where it sits.
const fs = require("fs");
const PptxGenJS = require("pptxgenjs");

const arg = (k, d) => {
  const i = process.argv.indexOf(k);
  return i > 0 ? process.argv[i + 1] : d;
};
const IN = arg("--in", "outputs/slides_en.json");
const OUT = arg("--out", "outputs/slides_en.pptx");

const D = JSON.parse(fs.readFileSync(IN, "utf8"));
const MM = 25.4;                       // mm per inch
const W = D.page.w_mm / MM, H = D.page.h_mm / MM;
const C = D.colors;
const M = 20 / MM;                     // the PDF's 20 mm margin

// reportlab measures y from the bottom, to the text baseline; pptx measures a
// box's top from the top.  0.75 of the point size is about the ascent.
const topOf = (yMM, sizePt) => (D.page.h_mm - yMM - 0.75 * sizePt / 2.8346) / MM;

const pres = new PptxGenJS();
pres.defineLayout({name: "CV", width: W, height: H});
pres.layout = "CV";
pres.author = "Capstone";
pres.title = "One-shot wildlife recognition with a video-fine-tuned backbone";

const FONT = "Arial";
const BOLD = "Arial";

function bold(s) { return s.startsWith("**"); }
function plain(s) { return s.replace(/\*/g, ""); }

// Two-column slides put a second element at the same height further right.
// Without this every box took the whole remaining width and sat on its
// neighbour.
function roomMM(sl, e) {
  const y = e.y, x = e.x === undefined ? 20 : e.x;
  let limit = D.page.w_mm - 20;
  for (const o of sl.el) {
    if (o === e || o.x === undefined || o.y === undefined) continue;
    if (o.x > x + 6 && Math.abs(o.y - y) < 16 && o.x < limit) limit = o.x - 5;
  }
  return Math.max(30, limit - x);
}

for (const sl of D.slides) {
  const s = pres.addSlide();
  s.background = {color: C.BG};

  if (sl.title) {
    if (sl.kicker) {
      s.addText(sl.kicker, {
        x: M, y: topOf(D.page.h_mm - 20, 11), w: W - 2 * M, h: 0.22,
        fontFace: FONT, fontSize: 11, color: C.ACC, isTextBox: true, margin: 0,
      });
    }
    s.addText(sl.title, {
      x: M, y: topOf(D.page.h_mm - 29, 25), w: W - 2 * M, h: 0.46,
      fontFace: BOLD, fontSize: 25, bold: true, color: C.INK,
      isTextBox: true, margin: 0,
    });
    s.addShape(pres.ShapeType.line, {
      x: M, y: (35 + 2) / MM, w: W - 2 * M, h: 0,
      line: {color: C.LINE, width: 0.8},
    });
  }

  for (const e of sl.el) {
    if (e.t === "text" || e.t === "para") {
      const lines = e.lines || 1;
      s.addText(plain(e.s), {
        x: e.right ? M : e.x / MM,
        y: topOf(e.y, e.size),
        w: e.right ? e.x / MM - M : roomMM(sl, e) / MM,
        h: lines * (e.size / 72) * 1.3,
        fontFace: e.bold ? BOLD : FONT, fontSize: e.size, bold: e.bold,
        color: e.color, align: e.right ? "right" : "left",
        isTextBox: true, margin: 0, valign: "top",
      });
    } else if (e.t === "bullets") {
      // one text box for the group: PowerPoint wraps, so rows cannot collide
      const rows = e.rows.filter((r, i) => !(r === "" && i === e.rows.length - 1));
      const runs = [];
      rows.forEach((r, i) => {
        const last = i === rows.length - 1;
        if (r === "") {
          runs.push({text: " ", options: {fontSize: e.size * 0.5, bullet: false,
                                          breakLine: !last}});
          return;
        }
        runs.push({
          text: plain(r),
          options: {
            bullet: {code: "2022", indent: 16},
            fontSize: e.size, bold: bold(r),
            color: bold(r) ? C.INK : C.DIM,
            fontFace: bold(r) ? BOLD : FONT,
            paraSpaceAfter: e.size * 0.42,
            breakLine: !last,
          },
        });
      });
      s.addText(runs, {
        x: e.x / MM, y: topOf(e.y, e.size), w: roomMM(sl, e) / MM,
        h: ((e.height_mm || rows.length * e.lead) - e.lead * 0.6) / MM,
        isTextBox: true, margin: 0, valign: "top", lineSpacingMultiple: 1.05,
      });
    } else if (e.t === "table") {
      const head = e.cols.map(c => ({
        text: c,
        options: {bold: true, color: C.DIM, fontSize: 11, fontFace: BOLD,
                  fill: {color: C.BG}},
      }));
      const body = e.rows.map((r, ri) => r.map((cell, ci) => ({
        text: String(cell),
        options: {
          fontSize: 12.5,
          bold: ci === 0 || e.hi.includes(ri),
          color: ci === 0 ? C.INK : (e.hi.includes(ri) ? C.INK : C.DIM),
          fontFace: ci === 0 || e.hi.includes(ri) ? BOLD : FONT,
          fill: {color: e.hi.includes(ri) ? C.PANEL : C.BG},
        },
      })));
      s.addTable([head, ...body], {
        x: e.x !== undefined ? e.x / MM : M,
        y: topOf(e.y, 12) - 0.08,
        colW: e.widths.map(w => w / MM),
        border: {type: "solid", color: C.LINE, pt: 0.5},
        rowH: 0.3, valign: "middle", margin: 4,
      });
    } else if (e.t === "big") {
      const bw = Math.min(3.2, roomMM(sl, e) / MM);
      s.addText(e.value, {
        x: e.x / MM, y: topOf(e.y, 34), w: bw, h: 0.56,
        fontFace: BOLD, fontSize: 34, bold: true, color: e.color,
        isTextBox: true, margin: 0, valign: "top",
      });
      s.addText(e.label, {
        x: e.x / MM, y: topOf(e.y - 8, 11), w: bw, h: 0.46,
        fontFace: FONT, fontSize: 11, color: C.DIM,
        isTextBox: true, margin: 0, valign: "top",
      });
    } else if (e.t === "note") {
      const h = 0.62;
      s.addShape(pres.ShapeType.roundRect, {
        x: M, y: H - 0.55 - h, w: W - 2 * M, h,
        fill: {color: C.PANEL}, line: {color: C.LINE, width: 0.6},
        rectRadius: 0.04,
      });
      s.addText(plain(e.s), {
        x: M + 0.22, y: H - 0.55 - h + 0.1, w: W - 2 * M - 0.44, h: h - 0.2,
        fontFace: FONT, fontSize: e.size, color: C.DIM,
        isTextBox: true, margin: 0, valign: "top",
      });
    }
  }
}

pres.writeFile({fileName: OUT}).then(() => {
  const kb = (fs.statSync(OUT).size / 1024).toFixed(0);
  console.log(`wrote ${OUT} (${D.slides.length} slides, ${kb} KB)`);
});
