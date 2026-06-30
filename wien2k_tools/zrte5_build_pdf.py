#!/usr/bin/env python3
"""
Convert ZrTe5_manuscript.md → ZrTe5_manuscript.pdf using reportlab.
Renders headers, paragraphs, tables, and code blocks. Embeds the four
combined-phase comparison figures as appendix.
"""
import os, re, sys
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm, mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.colors import HexColor, black, white, lightgrey
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, PageBreak, Image, KeepTogether,
                                Preformatted)
from reportlab.lib.enums import TA_LEFT, TA_JUSTIFY

OUT = "/home/shahi/WIEN2k/ZrTe5_manuscript"
MD  = os.path.join(OUT, "ZrTe5_manuscript.md")
PDF = os.path.join(OUT, "ZrTe5_manuscript.pdf")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold",
                          fontSize=16, spaceBefore=18, spaceAfter=10, textColor=HexColor("#1a3a6e")))
styles.add(ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold",
                          fontSize=13, spaceBefore=14, spaceAfter=8, textColor=HexColor("#2a5599")))
styles.add(ParagraphStyle("H3", parent=styles["Heading3"], fontName="Helvetica-Bold",
                          fontSize=11.5, spaceBefore=10, spaceAfter=6, textColor=HexColor("#000000")))
styles.add(ParagraphStyle("Body", parent=styles["BodyText"], fontName="Helvetica",
                          fontSize=10, leading=13.5, alignment=TA_JUSTIFY, spaceAfter=8))
styles.add(ParagraphStyle("Caption", parent=styles["BodyText"], fontName="Helvetica-Oblique",
                          fontSize=9, leading=11, spaceBefore=2, spaceAfter=10))
styles.add(ParagraphStyle("CodeBlock", parent=styles["BodyText"], fontName="Courier",
                          fontSize=8.5, leading=10.5, leftIndent=10, spaceAfter=8,
                          backColor=HexColor("#f0f0f0")))


def md_inline_to_html(text):
    """Convert basic markdown inline to RL-paragraph HTML-like markup."""
    # Math (very basic — use unicode subscripts & italics where possible)
    # $E_F$ → <i>E</i><sub>F</sub>
    text = re.sub(r"\$E_F\$",          r"<i>E</i><sub>F</sub>", text)
    text = re.sub(r"\$E_F = 0\$",     r"<i>E</i><sub>F</sub> = 0", text)
    text = re.sub(r"\$E_g\^\{?\\?rm ind\}?\$", r"<i>E</i><sub>g</sub><sup>ind</sup>", text)
    text = re.sub(r"\$E_g\^\{?\\?rm dir\}?\$", r"<i>E</i><sub>g</sub><sup>dir</sup>", text)
    text = re.sub(r"\$RK_\{?\\?max\}?\$", r"<i>RK</i><sub>max</sub>", text)
    text = re.sub(r"\$E_\{?\\?rm cut\}?\$", r"<i>E</i><sub>cut</sub>", text)
    text = re.sub(r"\$\\Delta E\$",   r"Δ<i>E</i>", text)
    text = re.sub(r"\$\\Delta\\rho\$", r"Δρ", text)
    text = re.sub(r"\$T = 0.0037\$",  r"<i>T</i> = 0.0037", text)
    text = re.sub(r"\$T_c\$",         r"<i>T</i><sub>c</sub>", text)
    text = re.sub(r"\$P\$",           r"<i>P</i>", text)
    text = re.sub(r"\$a\$",           r"<i>a</i>", text)
    text = re.sub(r"\$b\$",           r"<i>b</i>", text)
    text = re.sub(r"\$c\$",           r"<i>c</i>", text)
    text = re.sub(r"\$Cmcm\$",        r"<i>Cmcm</i>", text)
    text = re.sub(r"\$C2/m\$",        r"<i>C</i>2/<i>m</i>", text)
    text = re.sub(r"\$\\Gamma\$",     "Γ", text)
    text = re.sub(r"ZrTe\$_5\$",      "ZrTe<sub>5</sub>", text)
    text = re.sub(r"HfTe\$_5\$",      "HfTe<sub>5</sub>", text)
    text = re.sub(r"Te-5\*p\*",       "Te-5<i>p</i>", text)
    text = re.sub(r"Te-5p",           "Te-5<i>p</i>", text)
    text = re.sub(r"Zr-4\*d\*",       "Zr-4<i>d</i>", text)
    text = re.sub(r"Zr-4d",           "Zr-4<i>d</i>", text)
    # Strip remaining $...$
    text = re.sub(r"\$([^$]+)\$",     r"\1", text)
    # Markdown inline
    text = re.sub(r"\*\*(.+?)\*\*",   r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)([^*]+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+)`",       r'<font face="Courier" size="9">\1</font>', text)
    return text


def parse_md_table(lines, i):
    """Parse a markdown table starting at lines[i]. Returns (rows, last_idx)."""
    rows = []
    while i < len(lines) and lines[i].startswith("|"):
        ln = lines[i].strip()
        if re.match(r"^\|[-: \|]+\|$", ln):
            i += 1
            continue
        cells = [c.strip() for c in ln.split("|")[1:-1]]
        rows.append([md_inline_to_html(c) for c in cells])
        i += 1
    return rows, i


def md_to_story(md_path):
    with open(md_path) as f:
        text = f.read()
    lines = text.split("\n")
    story = []
    i = 0
    in_code = False
    code_buf = []
    while i < len(lines):
        ln = lines[i]
        # Code block
        if ln.startswith("```"):
            if in_code:
                story.append(Preformatted("\n".join(code_buf), styles["CodeBlock"]))
                code_buf = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_buf.append(ln)
            i += 1
            continue
        # Tables
        if ln.startswith("|"):
            rows, i = parse_md_table(lines, i)
            if rows:
                cell_paras = [[Paragraph(c, styles["Body"]) for c in r] for r in rows]
                t = Table(cell_paras, repeatRows=1)
                t.setStyle(TableStyle([
                    ("BACKGROUND", (0,0), (-1,0), HexColor("#d0d8e8")),
                    ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
                    ("FONTSIZE", (0,0), (-1,-1), 8),
                    ("LEADING", (0,0), (-1,-1), 10),
                    ("VALIGN", (0,0), (-1,-1), "TOP"),
                    ("GRID", (0,0), (-1,-1), 0.3, HexColor("#888888")),
                    ("LEFTPADDING", (0,0), (-1,-1), 4),
                    ("RIGHTPADDING", (0,0), (-1,-1), 4),
                    ("TOPPADDING", (0,0), (-1,-1), 3),
                    ("BOTTOMPADDING", (0,0), (-1,-1), 3),
                ]))
                story.append(t)
                story.append(Spacer(1, 8))
            continue
        # Headings
        if ln.startswith("# "):
            story.append(Paragraph(md_inline_to_html(ln[2:]), styles["H1"]))
        elif ln.startswith("## "):
            story.append(Paragraph(md_inline_to_html(ln[3:]), styles["H2"]))
        elif ln.startswith("### "):
            story.append(Paragraph(md_inline_to_html(ln[4:]), styles["H3"]))
        elif ln.startswith("---"):
            story.append(Spacer(1, 6))
        elif ln.startswith("- "):
            story.append(Paragraph("• " + md_inline_to_html(ln[2:]), styles["Body"]))
        elif ln.strip() == "":
            story.append(Spacer(1, 4))
        else:
            story.append(Paragraph(md_inline_to_html(ln), styles["Body"]))
        i += 1
    return story


def add_figures(story):
    """Append both the original (Appendix B, simple-orth path) and v2 (Appendix C, oC path)
    combined-band+DOS figures."""
    # ── Appendix B: original simple-orthogonal path ──
    story.append(PageBreak())
    story.append(Paragraph("Appendix B — Combined band+DOS figures (simple-orth path Γ–X–S–Y–Γ–Z–U–R–T–Z)", styles["H2"]))
    figs_b = [
        ("Ambient", "/home/shahi/WIEN2k/ZrTe5_Amb/ZrTe5_Amb_SOC_combined_4phase_band_dos.png"),
        ("1 GPa",   "/home/shahi/WIEN2k/ZrTe5_1Gpa/ZrTe5_1Gpa_combined_4phase_band_dos.png"),
        ("2 GPa",   "/home/shahi/WIEN2k/ZrTe5_2Gpa/ZrTe5_2Gpa_combined_4phase_band_dos.png"),
        ("3 GPa",   "/home/shahi/WIEN2k/ZrTe5_3Gpa/ZrTe5_3Gpa_combined_4phase_band_dos.png"),
        ("4 GPa",   "/home/shahi/WIEN2k/ZrTe5_4Gpa/ZrTe5_4Gpa_combined_4phase_band_dos.png"),
        ("5 GPa",   "/home/shahi/WIEN2k/ZrTe5_5Gpa/ZrTe5_5Gpa_combined_4phase_band_dos.png"),
        ("6 GPa",   "/home/shahi/WIEN2k/ZrTe5_6Gpa/ZrTe5_6Gpa_combined_4phase_band_dos.png"),
    ]
    for label, path in figs_b:
        if os.path.isfile(path):
            try:
                img = Image(path, width=17*cm, height=12*cm, kind="proportional")
                story.append(KeepTogether([
                    Paragraph(f"<b>Figure B — ZrTe<sub>5</sub> at {label}: 4-phase comparison (simple-orth path).</b> "
                              "Each cell shows band structure (left) + total DOS (right). "
                              "Phases: top-left PBE, top-right PBE+SOC, bottom-left PBE+MBJ, bottom-right PBE+MBJ+SOC. "
                              "Path: Γ–X–S–Y–Γ–Z–U–R–T–Z. Energy referenced to E<sub>F</sub> = 0.", styles["Caption"]),
                    img,
                    Spacer(1, 12),
                ]))
            except Exception as e:
                story.append(Paragraph(f"(Figure load failed for {label}: {e})", styles["Caption"]))
    # ── Appendix C: refined oC path (v2) ──
    story.append(PageBreak())
    story.append(Paragraph("Appendix C — Refined oC band path figures (Γ–X–S–R–A–Z–Γ–Y–X₁–A₁–T–Y)", styles["H2"]))
    figs_c = [
        ("Ambient", "/home/shahi/WIEN2k/ZrTe5_Amb/Amb_combined_4phase_band_dos_v2.png"),
        ("1 GPa",   "/home/shahi/WIEN2k/ZrTe5_1Gpa/1Gpa_combined_4phase_band_dos_v2.png"),
        ("2 GPa",   "/home/shahi/WIEN2k/ZrTe5_2Gpa/2Gpa_combined_4phase_band_dos_v2.png"),
        ("3 GPa",   "/home/shahi/WIEN2k/ZrTe5_3Gpa/3Gpa_combined_4phase_band_dos_v2.png"),
        ("4 GPa",   "/home/shahi/WIEN2k/ZrTe5_4Gpa/4Gpa_combined_4phase_band_dos_v2.png"),
        ("5 GPa",   "/home/shahi/WIEN2k/ZrTe5_5Gpa/5Gpa_combined_4phase_band_dos_v2.png"),
        ("6 GPa",   "/home/shahi/WIEN2k/ZrTe5_6Gpa/6Gpa_combined_4phase_band_dos_v2.png"),
    ]
    for label, path in figs_c:
        if os.path.isfile(path):
            try:
                img = Image(path, width=17*cm, height=12*cm, kind="proportional")
                story.append(KeepTogether([
                    Paragraph(f"<b>Figure C — ZrTe<sub>5</sub> at {label}: 4-phase comparison (refined oC path).</b> "
                              "Each cell shows band structure (left) + total DOS (right). "
                              "Phases: top-left PBE, top-right PBE+SOC, bottom-left PBE+MBJ, bottom-right PBE+MBJ+SOC. "
                              "Path: Γ–X–S–R–A–Z–Γ–Y–X₁–A₁–T–Y (Setyawan-Curtarolo oC). "
                              "Energy referenced to E<sub>F</sub> = 0; window ±2 eV. "
                              "Band-only re-run; SCF data reused from original calculations.", styles["Caption"]),
                    img,
                    Spacer(1, 12),
                ]))
            except Exception as e:
                story.append(Paragraph(f"(Figure load failed for {label}: {e})", styles["Caption"]))
    return story


def main():
    doc = SimpleDocTemplate(PDF, pagesize=A4,
                            leftMargin=2*cm, rightMargin=2*cm,
                            topMargin=2*cm, bottomMargin=2*cm,
                            title="ZrTe5 manuscript",
                            author="P. Shahi")
    story = md_to_story(MD)
    story = add_figures(story)
    doc.build(story)
    print(f"Wrote {PDF}  ({os.path.getsize(PDF)} bytes)")


if __name__ == "__main__":
    main()
