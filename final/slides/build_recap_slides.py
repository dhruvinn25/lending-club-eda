"""Build the opening recap slides for the final presentation (problem, data, cleaning, EDA, bridge to ML).

Uses the mid-presentation deck as the template so the theme, fonts and colours match, removes its slides,
and draws six new ones. Output: final/slides/Final_Recap_Slides.pptx.

Run from the repo root:  python final/slides/build_recap_slides.py
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE.parents[1] / "LendingClub_Mid_Presentation.pptx"  # the mid deck, at the repo root
ASSETS = HERE / "recap_assets"
OUT = HERE / "Final_Recap_Slides.pptx"
GITHUB = "github.com/dhruvinn25/lending-club-eda"

# mid-deck palette
NAVY, INK, MUTED = RGBColor(0x1F, 0x2A, 0x44), RGBColor(0x1C, 0x1F, 0x24), RGBColor(0x5A, 0x62, 0x70)
ACCENT, BLUE, RED = RGBColor(0x2F, 0x4B, 0x7C), RGBColor(0x4C, 0x72, 0xB0), RGBColor(0xC4, 0x4E, 0x52)
CARD, PALE, WHITE = RGBColor(0xEE, 0xF2, 0xF7), RGBColor(0xC9, 0xD4, 0xE5), RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"

prs = Presentation(TEMPLATE)
for sld_id in list(prs.slides._sldIdLst):  # drop the mid deck's slides, keep its masters and theme
    prs.part.drop_rel(sld_id.rId)
    prs.slides._sldIdLst.remove(sld_id)
LAYOUT = next(l for l in prs.slide_layouts if l.name.lower().startswith("title only"))


def text(slide, x, y, w, h, runs, size=15, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.0):
    """Add a text box. `runs` is a string or a list of paragraphs; a paragraph may be a list of (text, overrides) runs."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paragraphs = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        for chunk in ([(para, {})] if isinstance(para, str) else para):
            t, o = chunk if isinstance(chunk, tuple) else (chunk, {})
            r = p.add_run()
            r.text = t
            f = r.font
            f.name, f.size, f.bold = FONT, Pt(o.get("size", size)), o.get("bold", bold)
            f.color.rgb = o.get("color", color)
            if o.get("link"):
                r.hyperlink.address = o["link"]
    return box


def card(slide, x, y, w, h, fill=CARD):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = min(0.5, 0.12 / min(w, h))  # same 0.12-inch corner radius on every card
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def text_card(slide, x, y, w, h, heading, body, body_size=15, heading_color=ACCENT):
    card(slide, x, y, w, h)
    text(slide, x + 0.25, y + 0.2, w - 0.5, 0.4, heading, size=17, color=heading_color, bold=True)
    text(slide, x + 0.25, y + 0.65, w - 0.5, h - 0.8, body, size=body_size, spacing=1.08)


def stat_card(slide, x, y, w, h, number, label, color=ACCENT, number_size=40):
    card(slide, x, y, w, h)
    text(slide, x + 0.15, y + 0.15, w - 0.3, 0.75, number, size=number_size, color=color, bold=True, align=PP_ALIGN.CENTER)
    text(slide, x + 0.2, y + 0.95, w - 0.4, h - 1.05, label, size=14, color=MUTED, align=PP_ALIGN.CENTER)


def content_slide(title, number, notes):
    s = prs.slides.add_slide(LAYOUT)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Emu(508000), Emu(279400), Emu(11176000), Emu(787400)
    tf = t.text_frame
    tf.margin_left = tf.margin_right = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.text = title
    f = tf.paragraphs[0].runs[0].font
    f.name, f.size, f.bold, f.color.rgb = FONT, Pt(28), True, NAVY
    text(s, 12.22, 7.07, 0.56, 0.3, str(number), size=11, color=MUTED, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


# ---------------------------------------------------------------- 1. title
s = prs.slides.add_slide(LAYOUT)
s.background.fill.solid()
s.background.fill.fore_color.rgb = NAVY
t = s.shapes.title
t.left, t.top, t.width, t.height = Inches(0.95), Inches(2.85), Inches(9), Inches(1.1)
t.text_frame.margin_left = 0
t.text_frame.text = "Who gets charged off?"
f = t.text_frame.paragraphs[0].runs[0].font
f.name, f.size, f.bold, f.color.rgb = FONT, Pt(54), True, WHITE
text(s, 0.95, 4.0, 6.9, 1.0, "Predicting loan charge-off from what is known at application", size=24, color=PALE)
text(s, 0.95, 5.15, 8.4, 0.35, "LendingClub accepted loans, 2007 to 2018", size=17, color=WHITE)
text(s, 0.95, 5.55, 8.4, 0.35, "DATA 230 group project  |  Final presentation  |  Fall 2026", size=15, color=PALE)
text(s, 0.95, 5.95, 8.4, 0.35, "Dhruvin  ·  Diljot Singh  ·  Jabez Williams", size=15, color=PALE)
link = text(s, 0.95, 6.4, 6.0, 0.35, [[("Code: ", {"color": PALE}), (GITHUB, {"color": WHITE, "bold": True})]], size=15)
link.click_action.hyperlink.address = "https://" + GITHUB
cell, gap = 0.36, 0.08  # waffle: 15 of 100 loans charged off
for i in range(100):
    r, c = divmod(i, 10)
    sq = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(8.45 + c * (cell + gap)), Inches(1.6 + r * (cell + gap)), Inches(cell), Inches(cell))
    sq.fill.solid()
    sq.fill.fore_color.rgb = RED if i < 15 else BLUE
    sq.line.fill.background()
    sq.shadow.inherit = False
text(s, 8.45, 6.05, 4.3, 0.35, "15 of every 100 loans were charged off", size=14, color=PALE)
s.notes_slide.notes_text_frame.text = (
    "Our project asks one question: when LendingClub approves a loan, can we tell from the application alone whether the "
    "borrower will stop paying? In the squares on the right, each one is a loan; about 15 in every 100 were charged off. "
    "I'll recap the data and the decisions from the mid-presentation in about three minutes, then hand over to the machine "
    "learning results and the two dashboards. All code is on GitHub at the link on this slide.")

# ---------------------------------------------------------------- 2. problem and goal
s = content_slide("The goal: decide who to approve, when a mistake costs money either way", 2,
    "Every lending decision can go wrong in two ways. Approve someone who defaults and the lender loses about five "
    "thousand dollars on average. Turn away someone who would have repaid and the lender gives up about twenty-three "
    "hundred dollars. So this is not about being accurate: approving everyone is already 85% accurate and catches no "
    "defaults. The goal is a risk score for every applicant and a cut-off that keeps the total cost of both mistakes low. "
    "The two dollar figures are our team's estimates, averaged over the training loans; they are assumptions, not "
    "LendingClub's accounts.")
card(s, 0.56, 1.35, 12.22, 1.35)
text(s, 0.81, 1.52, 11.7, 0.4, "Our question", size=17, color=ACCENT, bold=True)
text(s, 0.81, 1.95, 11.7, 0.6, "Using only what is known when the loan is issued, can we predict whether it will be charged off?", size=20)
stat_card(s, 0.56, 2.95, 5.95, 1.75, "$4,977", "lost when we approve a loan that is later charged off", color=RED, number_size=44)
stat_card(s, 6.83, 2.95, 5.95, 1.75, "$2,297", "lost when we turn away a borrower who would have repaid", color=BLUE, number_size=44)
text_card(s, 0.56, 4.95, 12.22, 1.75, "So the goal is a decision, not just accuracy",
          ["Give every applicant a risk score, then choose the approval cut-off that keeps the cost of both mistakes low.",
           "Approving everyone is 84.8% accurate, yet it catches no defaults at all."], body_size=16)
text(s, 0.56, 6.85, 11.0, 0.3, "Costs are the team's per-loan estimates averaged over training loans: assumptions, not net profit.", size=11, color=MUTED)

# ---------------------------------------------------------------- 3. dataset
s = content_slide("The data: 2.26 million real loans, 151 columns, and a lot of mess", 3,
    "The data is LendingClub's public file of accepted loans from 2007 to 2018, from Kaggle: 2.26 million loans and 151 "
    "columns, 1.6 gigabytes. It covers the loan itself, the borrower, and their credit history, and every finished loan "
    "has a real outcome: fully paid or charged off. It is far from clean. Fifty-eight columns are more than 30% empty, "
    "40% of the loans are still open so we cannot know how they end, and some columns were recorded after the loan went "
    "bad, which would let a model cheat.")
stat_card(s, 0.56, 1.3, 3.85, 1.45, "2,260,701", "loans in the raw file")
stat_card(s, 4.74, 1.3, 3.85, 1.45, "151", "columns per loan")
stat_card(s, 8.93, 1.3, 3.85, 1.45, "1.6 GB", "accepted loans, 2007 to 2018")
text_card(s, 0.56, 3.0, 5.95, 3.45, "What a row tells us",
          [[("The loan: ", {"bold": True}), "amount, term, purpose"],
           [("The borrower: ", {"bold": True}), "income, job length, home ownership, state"],
           [("Credit history: ", {"bold": True}), "FICO score, debt-to-income, accounts, inquiries, late payments"],
           [("The outcome: ", {"bold": True}), "fully paid or charged off"]], body_size=18)
text_card(s, 6.83, 3.0, 5.95, 3.45, "Why it is hard",
          ["58 columns are more than 30% empty.",
           "40% of loans are still open: no outcome yet.",
           "17 columns were recorded after the loan was issued and give the outcome away.",
           "Only about 1 loan in 7 was charged off."], body_size=18, heading_color=RED)
text(s, 0.56, 6.7, 12.0, 0.3, "Source: Kaggle, “Lending Club” dataset by wordsforthewise (LendingClub accepted loans, 2007 to 2018 Q4).", size=11, color=MUTED)

# ---------------------------------------------------------------- 4. cleaning decisions
s = content_slide("Cleaning: 776,276 finished loans and 52 predictors known at application", 4,
    "Two decisions shape everything that follows. First, rows: we kept only loans that have ended, and only those old "
    "enough to have run their full term. Keeping young loans would have pushed the charge-off rate up from 15.2% to 20%, "
    "because among young loans, the ones that have already ended are mostly defaults. That leaves 776,276 loans. Second, columns: we dropped mostly empty "
    "columns and every column recorded after issue. FICO shows why: at application the two groups differ by 10 points, "
    "but the latest score differs by 127, because it was pulled after the borrower stopped paying. For the model we also "
    "left out LendingClub's own grade and interest rate, so the model learns from the borrower, not from the lender's "
    "verdict. That leaves 52 predictors.")
pic = s.shapes.add_picture(str(ASSETS / "rows_funnel.png"), Inches(0.4), Inches(1.75), width=Inches(7.3))
pic.crop_top = 0.075  # remove the chart's own title; the slide title says it
pic.height = int(pic.height * (1 - 0.075))
text(s, 0.56, 1.25, 7.0, 0.35, "Rows: 2,260,701 to 776,276", size=17, color=ACCENT, bold=True)
stat_card(s, 0.56, 5.3, 3.45, 1.55, "20.0% → 15.2%", "charge-off rate, before and after the fix", color=RED, number_size=28)
stat_card(s, 4.25, 5.3, 3.45, 1.55, "912,609", "loans still open: no outcome", number_size=28)
text_card(s, 7.95, 1.3, 4.83, 2.65, "Columns: 151 to 52 predictors",
          ["Dropped 58 mostly empty columns.",
           "Dropped 17 recorded after issue (leakage).",
           "Left out duplicates, plus LendingClub's grade and interest rate: the model judges the borrower, not the lender's verdict.",
           "Filled gaps with median or mean, and flagged them."], body_size=14)
card(s, 7.95, 4.15, 4.83, 2.7)
text(s, 8.2, 4.33, 4.4, 0.4, "Why leakage matters: FICO score", size=17, color=ACCENT, bold=True)
for j, head in enumerate(["", "Repaid", "Charged off"]):
    text(s, 8.2 + [0, 1.95, 3.15][j], 4.85, 1.3, 0.3, head, size=13, color=MUTED, bold=True, align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
for i, (lab, a, b, col) in enumerate([("At application", "701", "691", INK), ("Latest, after issue", "701", "574", RED)]):
    y = 5.2 + i * 0.5
    text(s, 8.2, y, 1.9, 0.4, lab, size=14)
    text(s, 10.15, y, 1.3, 0.4, a, size=20, bold=True, align=PP_ALIGN.CENTER)
    text(s, 11.35, y, 1.3, 0.4, b, size=20, bold=True, color=col, align=PP_ALIGN.CENTER)
text(s, 8.2, 6.25, 4.4, 0.5, "A 10-point gap before the loan, 127 after: the later score already knows the answer.", size=13, color=MUTED)

# ---------------------------------------------------------------- 5. EDA findings
s = content_slide("EDA: risk climbs steadily with grade, but no single column predicts it", 5,
    "Three things from the EDA drove the modelling. One: only 15.2% of loans were charged off, about 5.6 to 1, so we "
    "weighted the classes and judged models on cost, recall and precision, never on accuracy. Two: risk is clearly "
    "there. Charge-offs climb from 5.5% for grade A to 39% for grade G, and credit score, debt-to-income, a 60-month term "
    "and small-business loans all push it up. Three: no single column is strong; the best correlation is only 0.21. So we "
    "need a model that combines many weak signals. And because grade is LendingClub's own risk call, it becomes our "
    "benchmark: later we test whether our model, which never sees grade, can match it.")
text(s, 0.56, 1.25, 7.3, 0.35, "Charged off, by LendingClub grade (776,276 loans)", size=17, color=ACCENT, bold=True)
s.shapes.add_picture(str(ASSETS / "chargeoff_by_grade.png"), Inches(0.45), Inches(1.7), width=Inches(7.4))
text_card(s, 8.15, 1.3, 4.63, 1.75, "1 in 7 charged off",
          "15.2%, about 5.6 to 1. We weight the classes and judge on cost, recall and precision, not accuracy.", body_size=14, heading_color=RED)
text_card(s, 8.15, 3.2, 4.63, 1.75, "Many weak signals",
          "Credit score, debt-to-income, 60-month term, small-business loans. Strongest correlation: only 0.21.", body_size=14)
text_card(s, 8.15, 5.1, 4.63, 1.75, "Grade becomes our benchmark",
          "The model never sees grade. Can it rank risk as well as LendingClub's own grade?", body_size=14)

# ---------------------------------------------------------------- 6. bridge to ML
s = content_slide("From EDA to model: how we built and judged the classifier", 6,
    "Here is how the EDA turned into a model. We held back 20% of the loans, 155,256, as a test set nobody touched "
    "until the end. On the other 621,020 we tuned a logistic regression on a GPU: 180 settings, each checked with "
    "5-fold cross-validation and 19 cut-offs. Logistic regression, because it is fast on 600,000 rows and its effects can "
    "be explained. From that search we kept three models for three goals: the lowest cost, a middle ground, and one that "
    "catches at least 80% of defaults. Their risk scores turn out nearly identical, so the real decision is the cut-off. "
    "That is what the next section shows.")
steps = [("1", "Hold back a test set", "20% of loans (155,256) locked away until the end; 621,020 for development."),
         ("2", "Tune on a GPU", ["Logistic regression, balanced class weights", "180 settings × 5 folds × 19 cut-offs"]),
         ("3", "Keep three goals", ["Lowest cost", "A middle ground", "Catch at least 80% of defaults"]),
         ("4", "Judge on cost", "Expected cost per applicant, recall and precision, then the untouched test set.")]
w, gap = 2.86, 0.26
for i, (n, head, body) in enumerate(steps):
    x = 0.56 + i * (w + gap)
    card(s, x, 1.45, w, 3.3)
    circ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.25), Inches(1.7), Inches(0.62), Inches(0.62))
    circ.fill.solid()
    circ.fill.fore_color.rgb = ACCENT
    circ.line.fill.background()
    circ.shadow.inherit = False
    text(s, x + 0.25, 1.7, 0.62, 0.62, n, size=22, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.25, 2.55, w - 0.5, 0.45, head, size=18, color=ACCENT, bold=True)
    text(s, x + 0.25, 3.05, w - 0.5, 1.6, body, size=15, spacing=1.08)
    if i < 3:
        arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + w + 0.03), Inches(2.9), Inches(0.2), Inches(0.35))
        arrow.fill.solid()
        arrow.fill.fore_color.rgb = PALE
        arrow.line.fill.background()
        arrow.shadow.inherit = False
card(s, 0.56, 5.05, 12.22, 1.6, fill=NAVY)
text(s, 0.86, 5.25, 11.6, 0.45, "What we found next", size=17, color=PALE, bold=True)
text(s, 0.86, 5.72, 11.6, 0.8, "The three models score borrowers almost identically: the cut-off changes the outcome.",
     size=20, color=WHITE)

prs.save(OUT)
print("saved", OUT, "|", len(prs.slides), "slides")
