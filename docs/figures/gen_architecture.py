from xml.sax.saxutils import quoteattr
cells = []
F = "fontSize=14;fontFamily=Helvetica;html=1;whiteSpace=wrap;"
BOX = F + "rounded=1;arcSize=5;align=left;verticalAlign=top;spacingLeft=6;spacingRight=4;spacingTop=2;"
BLUE = BOX + "fillColor=#dae8fc;strokeColor=#6c8ebf;"
GREY = BOX + "fillColor=#f5f5f5;strokeColor=#666666;"
YEL = F + "shape=cylinder3;size=10;boundedLbl=1;align=left;verticalAlign=top;spacingLeft=6;spacingTop=2;fillColor=#fff2cc;strokeColor=#d6b656;"
RED = BOX + "fillColor=#f8cecc;strokeColor=#b85450;"
GRN = BOX + "fillColor=#d5e8d4;strokeColor=#82b366;align=center;spacingLeft=2;"
TXT = F + "text;align=left;verticalAlign=top;strokeColor=none;fillColor=none;spacing=2;"
E = "fontSize=13;html=1;endArrow=block;endFill=1;strokeWidth=1.5;labelBackgroundColor=#ffffff;"

def box(i, x, y, w, h, v, s):
    cells.append(f'<mxCell id="{i}" value={quoteattr(v)} style="{s}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')

def edge(i, a, b, s, v="", pts=()):
    p = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts)
    p = f'<Array as="points">{p}</Array>' if p else ""
    cells.append(f'<mxCell id="{i}" value={quoteattr(v)} style="{E}{s}" edge="1" parent="1" source="{a}" target="{b}"><mxGeometry relative="1" as="geometry">{p}</mxGeometry></mxCell>')

def tag(t, c="#1a3d6d"): return f'<b><font color="{c}">{t}</font></b>'

# ---- input column
box("cli", 10, 10, 200, 215, tag("INPUT · clients") + "<br>Harness, labeled trial arms ①:<br>&nbsp;A&nbsp; Real → own ID<br>&nbsp;B&nbsp; Real → other ID<br>&nbsp;C&nbsp; Altered → own ID<br>&nbsp;C′ Altered → other ID<br>Orchestrator: ADK + Gemini, routes only<br>Sends image bytes + claim (subject, hand, finger)", GREY)
box("soc", 10, 245, 200, 160, tag("INPUT · data source") + "<br>SOCOFing: 600 subjects × 10 fingers, 96×103 px BMP, 500 ppi<br>Real + Altered (Easy, Medium, Hard)<br>Subject split 70/15/15", GREY)
edge("e_soc", "soc", "cli", "exitX=0.5;exitY=0;entryX=0.5;entryY=1;", "probe images")
box("leg", 10, 420, 210, 125, "<b>Legend</b><br><font color='#6c8ebf'>■</font> verification pipeline<br><font color='#d6b656'>■</font> template storage<br><font color='#b85450'>■</font> attack (observer)<br><font color='#82b366'>■</font> mitigation<br><font color='#b85450'>⚠</font> leaking component<br>①② conditions varied", TXT + "fontSize=13;")

# ---- controller + storage
box("ctl", 240, 10, 550, 130, tag("CONTROLLER AGENT") + " (A2A skills: enroll, verify)<br>Runs the gates: ≤ 3 preprocessing attempts per presentation, ≤ 3 presentations per session<br>Relays every stage call as an A2A hop. One Docker container per agent, no internet access", BLUE)
box("db", 820, 10, 290, 130, tag("TEMPLATE STORAGE", "#7a5c00") + " (controller-owned)<br>SQLite + .xyt files, keyed by (subject, hand, finger), one active version<br>Enroll: write a new version<br>Verify: 1:1 fetch of the claimed ID, none → NOT_ENROLLED. No 1:N", YEL.replace("fontSize=14", "fontSize=13").replace("spacingTop=2", "spacingTop=-4"))
edge("e_cli", "cli", "ctl", "exitX=1;exitY=0.3;entryX=0;entryY=0.5;startArrow=block;startFill=1;")

# ---- network band (where the attack enters)
box("net", 225, 150, 885, 55, "", "rounded=0;dashed=1;dashPattern=6 4;fillColor=#fafafa;strokeColor=#999999;html=1;")
box("netl", 330, 156, 185, 45, "<b>a2a network</b><br>JSON-RPC over HTTP", TXT + "fontSize=13;align=center;")
box("r1", 552, 158, 160, 40, "<b>R1 ②</b> pad every HTTP body to 8 KiB", GRN + "fontSize=13;")
box("eye", 227, 156, 70, 45, "<b>👁 observer taps here</b>", TXT + "fontSize=12;fontColor=#b85450;align=center;")

# ---- stage row
Y, H = 225, 240
box("q", 240, Y, 150, H, tag("PREPROCESSING 0") + "<br><b>Quality agent</b><br>NFIQ 2 on a 3× bicubic upscale<br>Gate: score ≥ 5, else REJECTED_QUALITY", BLUE)
box("p", 405, Y, 250, H, tag("PREPROCESSING") + " (pyfing, run order)<br><b>Preprocess agent</b><br>1 Normalize: bicubic resample 3×<br>2 Contrast: CLAHE (attempt 3 only)<br>3 Crop: foreground segmentation mask<br>4 Ridge orientation + frequency maps<br>5 Denoise: Gabor or CNN enhancement<br><i>No alignment step: Bozorth3 is rotation and translation invariant</i>", BLUE)
box("x", 670, Y, 130, H, tag("FEATURE EXTRACTION") + "<br><b>Extract agent</b><br>SBMEX minutiae (x, y, θ)", BLUE)
box("a", 815, Y, 140, H, tag("TEMPLATE GENERATION") + "<br><b>Adapter agent</b><br>Undo the 3× scale, deduplicate → .xyt template<br>Gate: ≥ 12 minutiae", BLUE)
box("m", 970, Y, 140, H - 45, tag("MATCHER") + "<br><b>Matcher agent</b><br>Bozorth3 score s<br>s ≥ τ = 43 → MATCH, else NO_MATCH<br>τ set at FMR 0.01 on train + val", BLUE)
box("r2", 970, Y + H - 40, 140, 40, "<b>R2 ②</b> hold response ≥ 1000 ms", GRN + "fontSize=13;")
box("w1", 1060, Y + 4, 48, 24, "⚠", TXT + "fontSize=18;fontColor=#b85450;align=right;")
box("w2", 740, 14, 48, 24, "⚠", TXT + "fontSize=18;fontColor=#b85450;align=right;")

for i, (s, ex) in enumerate([("q", 315), ("p", 530), ("x", 735)]):
    edge(f"v{i}", "ctl", s, f"exitX={(ex-240)/550:.4f};exitY=1;entryX=0.5;entryY=0;startArrow=block;startFill=1;strokeColor=#6c8ebf;")
edge("v3", "a", "db", f"exitX=0.5;exitY=0;entryX={(885-820)/290:.4f};entryY=1;strokeColor=#d6b656;", "enroll")
edge("v4", "db", "m", f"exitX={(1040-820)/290:.4f};exitY=1;entryX=0.5;entryY=0;strokeColor=#d6b656;", "gallery")
for i, (s, t) in enumerate([("q", "p"), ("p", "x"), ("x", "a"), ("a", "m")]):
    edge(f"h{i}", s, t, f"exitX=1;exitY=0.62;entryX=0;entryY={0.62 * H / (H - 45) if t == 'm' else 0.62:.4f};strokeColor=#333333;", "")
edge("retry", "a", "p", "exitX=0.5;exitY=1;entryX=0.5;entryY=1;edgeStyle=orthogonalEdgeStyle;rounded=1;dashed=1;strokeColor=#6c8ebf;",
     "&lt; 12 minutiae: next attempt from the raw image<br>1 traditional (Gabor) · 2 deep (CNN) · 3 deep + CLAHE", [(885, 500), (530, 500)])
box("out", 970, 480, 140, 175, tag("OUTPUT") + "<br>MATCH or NO_MATCH, score, run_id<br>Rejected sample → ask for the next presentation", BLUE)
edge("e_out", "r2", "out", "exitX=0.5;exitY=1;entryX=0.5;entryY=0;")

# ---- attack band
box("atk", 10, 545, 945, 255, "", "rounded=1;arcSize=3;fillColor=#fff5f5;strokeColor=#b85450;dashed=1;html=1;")
box("atkl", 420, 549, 520, 26, tag("ATTACK · passive traffic observer (phases 2–3)", "#b85450"), TXT)
AY, AH = 580, 140
box("k0", 20, AY, 215, AH, "<b>Attacker</b><br>Position: on the a2a network<br>Controls: no input, code or keys; only picks features + classifier<br>Sees T1 sizes, timing · T2 hop structure · T3 payloads", RED)
box("k1", 250, AY, 160, AH, "<b>Telemetry capture</b><br>Every hop, client + server side: bytes, latency, skill, task state", RED)
box("k2", 425, AY, 155, AH, "<b>Feature reducer</b><br>One row per run, grouped into T1, T2, T3", RED)
box("k3", 595, AY, 175, AH, "<b>Observer classifier</b><br>L1 logistic regression or gradient boosting, subject-grouped 5-fold CV; live skill classify_attempt", RED)
box("k4", 785, AY, 160, AH, "<b>Attack output</b><br>P(genuine) per run → AUC<br>Leaks ⚠: response sizes, matcher latency", RED)
for i, (s, t) in enumerate([("k1", "k2"), ("k2", "k3"), ("k3", "k4")]):
    edge(f"ka{i}", s, t, "exitX=1;exitY=0.5;entryX=0;entryY=0.5;strokeColor=#b85450;")
edge("tap", "net", "k1", "exitX=0.008;exitY=1;entryX=0.5;entryY=0;edgeStyle=orthogonalEdgeStyle;dashed=1;strokeColor=#b85450;strokeWidth=2;", "", [(232, 530), (330, 530)])
box("res", 20, 732, 925, 58, "<b>② Mitigation varied</b> → A vs B AUC on T1 features (logistic / boosting):&nbsp; R0 none <b>0.994 / 0.996</b>&nbsp; · &nbsp;R1 pad 8 KiB <b>0.887 / 0.900</b>&nbsp; · &nbsp;R2 pad + matcher floor <b>0.508 / 0.558</b> (chance ≈ 0.5)", GRN + "align=left;spacingLeft=8;verticalAlign=middle;")

xml = ('<mxfile host="drawio"><diagram name="architecture" id="arch"><mxGraphModel dx="1200" dy="900" grid="0" gridSize="10" page="1" pageWidth="1130" pageHeight="820" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
open(__import__("os").path.join(__import__("os").path.dirname(__file__), "architecture.drawio"), "w").write(xml)
