"""Generate supplementary.tex from the result files.

The supplement exists because the main paper reports 7 of 30 ablations, states four times
that the configuration was "selected on the development split" without showing the
selection, and prints no prompt -- three things a reader cannot check and a reviewer will
ask about.

It is generated rather than written. Every number here comes from the same files that fill
the main tables, so the supplement cannot drift from them the way prose did twice during
this project. Run it whenever the results change:

    WASHI_RESULTS=results/final python tools/make_supplement.py
"""
from __future__ import annotations

import collections
import glob
import json
import math
import os
import pathlib
import re

BASE = pathlib.Path(__file__).resolve().parents[1]
R = BASE / os.environ.get("WASHI_RESULTS", "results")
DEV = BASE / "results/nocap/devsweep"
OUT = BASE.parent.parent / "paper" / "supplementary.tex"

TYPES = ["chain", "comparative", "intersection", "aggregation", "temporal",
         "multimodal", "mm_chain"]
TYPE_SHORT = {"chain": "Chain", "comparative": "Comp.", "intersection": "Inter.",
              "aggregation": "Aggr.", "temporal": "Temp.", "multimodal": "MM",
              "mm_chain": "MM-chain"}
BACKBONES = [("Qwen3.5-9B", "qwen9"), ("Gemma-4-12B", "gemma12"),
             ("Qwen3.5-27B", "qwen27"), ("Qwen3.8-27B", "qwen38"),
             ("Gemma-4-31B", "gemma31")]
METHODS = [("Direct", "direct"), ("Know.", "know"), ("Know.$^+$", "know+"),
           ("FMT-RAG", "fmt"), ("GraphRAG", "graph"), ("ReAct", "react"),
           ("WikiWalk", "wikiwalk")]

# readable names for the ablation tags, grouped as they are discussed in the paper
ABL_GROUPS = [
    ("Graph images and search roots", [
        ("text-only-kg", "text-only graph (no images)"),
        ("no-image-roots", "no image roots"),
        ("no-mention-roots", "no mention roots"),
        ("roots1", "1 root per sub-query"),
        ("roots3", "3 roots per sub-query")]),
    ("Search width and depth", [
        ("beam1", "beam width 1"), ("beam3", "beam width 3"),
        ("depth2", "max depth 2"), ("depth3", "max depth 3")]),
    ("Walk organisation", [
        ("subq1", "1 query walker"), ("subq3", "3 query walkers"),
        ("merge-cite-follow", "cite and follow merged"),
        ("pages12", "page budget 12"), ("pages48", "page budget 48")]),
    ("Verification and merging", [
        ("no-verify", "no chain verification"),
        ("verify-question", "verify against the whole question"),
        ("drain-best-chain", "best chain drained, not cycled")]),
    ("Evidence budget", [
        ("budget3", "$K=3$"), ("budget5", "$K=5$"),
        ("budget8", "$K=8$"), ("budget12", "$K=12$")]),
    ("Images and captions", [
        ("answer-images1", "1 image to the answerer"),
        ("answer-images6", "6 images to the answerer"),
        ("nav1", "1 picture to the navigator"),
        ("nav3", "3 pictures to the navigator"),
        ("keep-captions", "captions kept, answer withheld"),
        ("all-captions", "all captions shown")]),
    ("Graph completeness", [
        ("drop10", "10\\% of edges removed"), ("drop25", "25\\% removed"),
        ("drop50", "50\\% removed")]),
]


def rows(path: pathlib.Path) -> list[dict]:
    return json.loads(path.read_text())["rows"]


def mean(path: pathlib.Path, field: str) -> float | None:
    rs = [r for r in rows(path) if r.get(field) is not None]
    if not rs:
        return None
    return sum(bool(r[field]) if field == "correct" else r[field] for r in rs) / len(rs)


def correct_map(path: pathlib.Path) -> dict[str, bool]:
    return {r["qid"]: bool(r["correct"]) for r in rows(path) if r.get("correct") is not None}


def paired_z(a: dict[str, bool], b: dict[str, bool]) -> float:
    """z of the paired difference b - a over the items both answered."""
    q = set(a) & set(b)
    up = sum(1 for k in q if b[k] and not a[k])
    down = sum(1 for k in q if a[k] and not b[k])
    return (up - down) / math.sqrt(up + down) if up + down else 0.0


def by_type(path: pathlib.Path) -> dict[str, float]:
    acc = collections.defaultdict(lambda: [0, 0])
    for r in rows(path):
        if r.get("correct") is None:
            continue
        g = acc[r.get("type")]
        g[0] += bool(r["correct"])
        g[1] += 1
    return {k: v[0] / v[1] for k, v in acc.items() if v[1]}


def f4(x: float) -> str:
    return f"{x:.4f}".lstrip("0")


def f3(x: float) -> str:
    return f"{x:.3f}".lstrip("0")


def signed(x: float) -> str:
    return ("$+$" if x >= 0 else "$-$") + f"{abs(x):.4f}".lstrip("0")


# ------------------------------------------------------------------ S1 dev selection
def sec_dev() -> str:
    pat = re.compile(r"dev-b(\d+)d(\d+)k(\d+)\.json$")
    entries = []
    for p in sorted(DEV.glob("dev-*.json")):
        m = pat.search(p.name)
        if not m:
            continue
        beam, depth, k = (int(g) for g in m.groups())
        cm = correct_map(p)
        entries.append((beam, depth, k, sum(cm.values()) / len(cm),
                        mean(p, "recall"), mean(p, "n_calls"), cm))
    if not entries:
        return ""
    base = next(e for e in entries if (e[0], e[1], e[2]) == (3, 3, 8))
    n = len(base[6])
    # The text below names the settings that clear |z| >= 1.96. Check it against the
    # results instead of trusting it, so a re-measure cannot leave a stale sentence.
    clear = {(b, d, k) for b, d, k, *_, cm in entries
             if (b, d, k) != (3, 3, 8) and abs(paired_z(base[6], cm)) >= 1.96}
    stated = {(b, d, k) for b, d, k, *_ in entries if b == 5 and k >= 12}
    assert clear == stated, f"S1 text is out of date: |z| >= 1.96 for {sorted(clear)}"
    lines = [
        "\\section{Selection of the search configuration}\\label{sec:s1}",
        "",
        "The beam width, search depth and evidence budget reported in the main paper were",
        "chosen on the development split of %d items, before any of them was run on the" % n,
        "test split. Table~\\ref{tab:s_dev} gives every configuration tried. Accuracies on",
        "%d items carry a standard error near $0.05$, so the column to read is not the" % n,
        "ranking but the paired comparison against the smallest configuration tried",
        "(beam 3, depth 3, $K=8$).",
        "",
        "\\textbf{Paired comparison.} Two configurations compared here always answer the",
        "same items, so only the items on which their outcomes differ carry information about",
        "the difference. With $b$ the number of items the variant answers correctly and the",
        "configuration it is compared with does not, and $c$ the number for which the reverse",
        "holds, we report $z = (b - c)/\\sqrt{b + c}$, the normal approximation to McNemar's",
        "test; $|z| \\geq 1.96$ corresponds to a two-sided $p < 0.05$. The same statistic is",
        "used in Section~\\ref{sec:s2}. These comparisons are exploratory: they are not",
        "corrected for multiple testing, and each configuration was run once, so they do not",
        "capture variation across repeated runs.",
        "",
        "Every beam-5 setting with $K$ of 12 or 16 is distinguishable from the smallest",
        "configuration; no beam-3 setting and no setting with $K = 8$ is, which is what the",
        "choice rests on.",
        "",
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Search configurations on the development split (%d items, Gemma-4-31B)." % n,
        "$z$: paired difference against beam 3, depth 3, $K=8$, the smallest configuration",
        "tried. The reported configuration is marked $\\star$.}",
        "\\label{tab:s_dev}",
        "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}ccccccc@{}}",
        "\\toprule",
        "\\textbf{Beam} & \\textbf{Depth} & $\\mathbf{K}$ & \\textbf{Acc} & \\textbf{Re.} &"
        " \\textbf{Calls} & $\\mathbf{z}$ \\\\",
        "\\midrule",
    ]
    for beam, depth, k, acc, rec, calls, cm in sorted(entries, key=lambda e: -e[3]):
        star = "$\\star$" if (beam, depth, k) == (5, 4, 16) else ""
        z = paired_z(base[6], cm)
        zs = "---" if (beam, depth, k) == (3, 3, 8) else f"{z:.2f}"
        lines.append(f"{beam}{star} & {depth} & {k} & {f4(acc)} & {f3(rec)} & "
                     f"{calls:.1f} & {zs} \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ S2 full ablations
def sec_ablations() -> str:
    full = R / "abl-full.test.json"
    fm = correct_map(full)
    fa = sum(fm.values()) / len(fm)
    lines = [
        "\\section{Complete ablation results}\\label{sec:s2}",
        "",
        "Table~\\ref{tab:s_abl} lists every ablation measured, including those that appear",
        "in the main paper only as points in a figure. All use Gemma-4-31B on the {:,} test".format(len(fm)),
        "items with the fixed judge, and differ from the reported configuration in one",
        "setting each. $\\Delta$ is the paired accuracy difference against the first row and",
        "$z$ its paired statistic as defined in Section~\\ref{sec:s1}; $^{\\dagger}$ marks",
        "$|z| < 1.96$, a difference this experiment cannot distinguish from zero.",
        "",
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{All ablations of the reported configuration (Gemma-4-31B, test split,",
        "beam 5, depth 4, $K=16$).}",
        "\\label{tab:s_abl}",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}lcccccc@{}}",
        "\\toprule",
        "\\textbf{Configuration} & \\textbf{Acc} & \\textbf{Pre.} & \\textbf{Re.} &"
        " \\textbf{Calls} & $\\mathbf{\\Delta}$ & $\\mathbf{z}$ \\\\",
        "\\midrule",
        f"Reported configuration & {f4(fa)} & {f3(mean(full,'precision'))} & "
        f"{f3(mean(full,'recall'))} & {mean(full,'n_calls'):.1f} & --- & --- \\\\",
    ]
    for group, tags in ABL_GROUPS:
        lines.append("\\midrule")
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{group}}}}} \\\\")
        for tag, label in tags:
            p = R / f"abl-{tag}.test.json"
            if not p.exists():
                continue
            cm = correct_map(p)
            acc = sum(cm.values()) / len(cm)
            z = paired_z(fm, cm)
            dag = "$^{\\dagger}$" if abs(z) < 1.96 else ""
            lines.append(
                f"\\quad {label} & {f4(acc)} & {f3(mean(p,'precision'))} & "
                f"{f3(mean(p,'recall'))} & {mean(p,'n_calls'):.1f} & "
                f"{signed(acc-fa)}{dag} & {z:.2f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ S3 per-template
def sec_bytype() -> str:
    lines = [
        "\\section{Accuracy by question type for every backbone}\\label{sec:s3}",
        "",
        "Figure~5 of the main paper shows the per-template breakdown for Gemma-4-31B only.",
        "Table~\\ref{tab:s_bytype} gives the same breakdown for all five open-weight backbones.",
        "",
        "\\begin{table*}[h]",
        "\\centering",
        "\\caption{Accuracy by question type, all backbones and methods (test split, fixed judge). {\\revtext MM: the \\emph{multimodal} template; MM-chain: \\emph{multimodal chain}.}}",
        "\\label{tab:s_bytype}",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\footnotesize",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}ll" + "c" * len(TYPES) + "@{}}",
        "\\toprule",
        "\\textbf{Backbone} & \\textbf{Method} & "
        + " & ".join(f"\\textbf{{{TYPE_SHORT[t]}}}" for t in TYPES) + " \\\\",
    ]
    for name, tag in BACKBONES:
        lines.append("\\midrule")
        for i, (label, m) in enumerate(METHODS):
            p = R / f"{m}.test.{tag}.json"
            if not p.exists():
                continue
            bt = by_type(p)
            head = f"\\multirow{{{len(METHODS)}}}{{*}}{{{name}}}" if i == 0 else ""
            lines.append(head + " & " + label + " & "
                         + " & ".join(f3(bt.get(t, 0.0)) for t in TYPES) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table*}", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ S4 prompts
TEX_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
           "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
           "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def esc(text: str) -> str:
    out = "".join(TEX_ESC.get(c, c) for c in text)
    # the prompts use Markdown emphasis, which would otherwise print as literal asterisks
    return re.sub(r"[*]{2}(.+?)[*]{2}", '\\textbf{\\1}', out)


def render_prompt(body: str) -> list[str]:
    """Set a prompt so it can be read rather than merely reproduced.

    These prompts are English prose with a few structured lines in them, and verbatim
    treats both alike: every line monospaced and hard-wrapped at a fixed column, which is
    the right choice for code and the wrong one for paragraphs. Prose is set as prose and
    flows; the JSON shapes and the indented action list stay monospaced, because in those
    the alignment carries meaning.
    """
    out: list[str] = ["\\begin{framed}\\small"]
    for block in re.split(r"\n\s*\n", body.strip()):
        lines = block.split("\n")
        structured = any(l.startswith((" ", "\t")) for l in lines) or "{" in block
        if structured:
            # \footnotesize verbatim fits about 86 columns in this column width; the JSON
            # shapes run past that and would otherwise hang into the margin
            out += ["{\\footnotesize\\begin{verbatim}"]
            for l in lines:
                while len(l) > 86:
                    cut = l.rfind(" ", 0, 86)
                    cut = cut if cut > 40 else 86
                    out.append(l[:cut])
                    l = "    " + l[cut:].lstrip()
                out.append(l)
            out += ["\\end{verbatim}}"]
        else:
            out += [esc(" ".join(l.strip() for l in lines)), ""]
    out.append("\\end{framed}")
    return out


# ------------------------------------------------------------------ S4 the vault
def sec_vault() -> str:
    """Two screenshots of the graph as a reader can browse it.

    The second one matters more than it looks: the entity note is the unit of observation
    the navigator is given, so the figure shows literally what the model reads at each
    step. The vault heading is "Relations" while page.py renders the same block as
    "Facts", and the caption says so rather than letting a reader find the discrepancy.
    """
    figs = []
    here = OUT.parent
    if (here / "WASHIGraph.png").exists():
        figs.append("\n".join([
            "\\begin{figure*}[h]",
            "\\centering",
            "\\includegraphics[width=0.92\\textwidth]{WASHIGraph.png}",
            "\\caption{WashiMMKG browsed as an Obsidian vault: one note per entity, one",
            "link per triple. Node area grows with degree, so the hubs the sampler refuses",
            "as intermediate nodes are the large discs --- \\textit{washi}, \\textit{kozo},",
            "\\textit{mitsumata}, \\textit{Echizen hosho} --- and the long tail of",
            "degree-one entities, which the cleaning pass deliberately keeps, is the",
            "surrounding field of small ones. The view is the whole graph at one zoom",
            "level; labels are legible only where the layout allows.}",
            "\\label{fig:s_vault}",
            "\\end{figure*}", ""]))
    if (here / "Page.png").exists():
        figs.append("\n".join([
            "\\begin{figure}[h]",
            "\\centering",
            "\\includegraphics[width=0.86\\columnwidth]{Page.png}",
            "\\caption{The note for \\textit{mitsumata}, which is the unit of observation the",
            "navigator is given. Outgoing triples are listed with their relation and",
            "incoming ones are grouped under \\textsf{Mentioned by}, so a page states both",
            "what an entity asserts and who points at it; the walk cites from the first",
            "block and follows links from either. Any images attached to the entity appear on the page",
            "and are withheld or shown according to the protocol in the main text.}",
            "\\label{fig:s_page}",
            "\\end{figure}", ""]))
    if not figs:
        return ""
    return "\n".join([
        "\\section{The knowledge graph as a browsable vault}\\label{sec:s4}",
        "",
        "WashiMMKG is exported as a set of Markdown notes, one per entity, which can be",
        "read and navigated directly. The same export is the retrieval interface: the",
        "walk moves between these notes rather than over an abstract edge list, which is",
        "why a page is the unit of observation in the method.",
        ""] + figs)


def _prompt(src: str, name: str) -> str | None:
    m = re.search(r"^" + name + r' = """\\?\n(.*?)"""', src, re.S | re.M)
    return m.group(1).rstrip() if m else None


def sec_models() -> list[str]:
    """Which model does what, in which version and with which decoding settings."""
    rows = [
        ("Graph construction: triple extraction, entity canonicalisation, descriptions, "
         "image alignment and captions",
         "Claude Opus 5 (\\texttt{claude-opus-5})",
         "Proprietary. Default settings: adaptive thinking on, effort \\texttt{high}; the "
         "model accepts no sampling parameters (temperature, top-$p$, top-$k$). Output limit "
         "8,000 tokens per call. Run once; the resulting graph is fixed and released with its "
         "source records."),
        ("Duplicate filtering; entity-name search in retrieval",
         "Sentence-BERT \\nolinkurl{all-MiniLM-L6-v2}", "Deterministic embeddings; thresholds in Methods."),
        ("Image similarity (image roots, ReAct image search, FMT-RAG and GraphRAG ranking)",
         "CLIP ViT-L/14 (\\nolinkurl{openai/clip-vit-large-patch14})", "Deterministic embeddings."),
        ("Question verbalisation; closed-book probe",
         "Gemma-4-31B (\\nolinkurl{google/gemma-4-31B-it})",
         "vLLM 0.25.1, temperature 0, reasoning mode off."),
        ("Navigator, verifier and answerer (one backbone per run); ReAct agent",
         "Qwen3.5-9B, Qwen3.5-27B, Qwen3.8-27B, Gemma-4-12B, Gemma-4-31B",
         "vLLM 0.25.1, bf16 weights, temperature 0, reasoning mode off, context 32,768 tokens; "
         "output limits: decomposition 200, navigation 250, verification 150, answer 200 tokens."),
        ("Same roles, proprietary backbone", "GPT-5.4 (\\texttt{gpt-5.4})",
         "Provider API, temperature 0; other parameters at their defaults (top-$p$ 1, "
         "frequency and presence penalties 0, reasoning effort \\texttt{none}); same prompts "
         "and output limits."),
        ("Answer grading (all backbones and settings)", "Gemma-4-31B",
         "vLLM 0.25.1, temperature 0, output limit 60 tokens; prompt in Section~\\ref{sec:s5}."),
        ("Alternative wording for the wording-sensitivity check", "Qwen3.8-27B",
         "vLLM 0.25.1, temperature 0."),
        ("Independent re-grading for the judge-agreement check", "Claude Fable 5",
         "Proprietary; three isolated instances, each with its own rubric."),
    ]
    out = ["\\begin{table}[h]", "\\centering\\revfloat\\footnotesize",
           "\\caption{Models, their roles and their settings. No model that builds the graph "
           "takes part in verbalising, answering or grading.}", "\\label{tab:s_models}",
           "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}>{\\raggedright\\arraybackslash}p{0.30\\columnwidth}>{\\raggedright\\arraybackslash}p{0.24\\columnwidth}>{\\raggedright\\arraybackslash}p{0.37\\columnwidth}@{}}",
           "\\toprule", "\\textbf{Role} & \\textbf{Model} & \\textbf{Version and settings} \\\\", "\\midrule"]
    for r in rows:
        out.append(" & ".join(r) + " \\\\[2pt]")
    out += ["\\bottomrule", "\\end{tabular*}", "\\end{table}", ""]
    return out


def sec_prompts() -> str:
    walk = (BASE / "wikirag" / "prompts.py").read_text()
    base = (BASE / "wikirag" / "baselines.py").read_text()
    evalsrc = (BASE / "wikirag" / "evaluate.py").read_text()
    build = (BASE / "washi_kg" / "prompts.py").read_text()
    bench = (BASE / "bench" / "prompts.py").read_text()
    families = [
        ("Graph construction", True, build, [
            ("EXTRACTOR_SYSTEM", "Extractor: triple extraction"),
            ("EXTRACTOR_USER", "Extractor: input"),
            ("DETECTOR_SYSTEM", "Detector: entity canonicalisation"),
            ("DETECTOR_USER", "Detector: input"),
            ("COMPRESS_SYSTEM", "Creator: entity description"),
            ("VISION_ALIGN_SYSTEM", "Creator: image alignment"),
            ("VISION_ALIGN_USER", "Creator: image alignment, input")]),
        ("Question verbalisation", True, bench, [
            ("SYSTEM", "Instructions common to all templates"),
            ("CHAIN", "Chain"), ("INTERSECTION", "Intersection"), ("COMPARATIVE", "Comparative"),
            ("TEMPORAL", "Temporal"), ("AGGREGATION_ABSENCE", "Aggregation: set difference"),
            ("AGGREGATION_EXTREMUM", "Aggregation: extremum"),
            ("MULTIMODAL_IDENTIFY", "Multimodal: identify"),
            ("MULTIMODAL_ATTRIBUTE", "Multimodal: attribute"), ("MM_CHAIN", "Multimodal chain")]),
        ("WikiWalk", False, walk, [
            ("DECOMPOSE_SYSTEM", "Sub-query decomposition and mention extraction"),
            ("NAVIGATE_SYSTEM", "Navigation: citing and following"),
            ("VERIFY_SYSTEM", "Chain verification"),
            ("ANSWER_SYSTEM", "Answering (used by every retrieval method and by Know.)")]),
        ("Baselines", False, walk, [
            ("REACT_SYSTEM", "ReAct"),
            ("REACT_IMAGE_ACTION", "ReAct: the image-search action")]),
        ("Baselines added in revision", True, walk, [
            ("MAR_PERCEIVE_SYSTEM", "Multi-agent retriever: perceiver"),
            ("MAR_TOPIC_SYSTEM", "Multi-agent retriever: topic selection"),
            ("MAR_EXPAND_SYSTEM", "Multi-agent retriever: expansion"),
            ("MAR_VALIDATE_SYSTEM", "Multi-agent retriever: validation")]),
        ("Closed-book answering", True, base, [("DIRECT_SYSTEM", "Direct")]),
        ("Answer grading", True, evalsrc, [("JUDGE_SYSTEM", "Judge")]),
    ]
    lines = ["\\section{Models and prompts}\\label{sec:s5}", "",
             "{\\revtext Table~\\ref{tab:s_models} lists every model used in the study with its",
             "role, version and settings. The prompts of all stages follow: graph construction,",
             "question verbalisation, retrieval and answering, the baselines, and grading.}", ""]
    lines += sec_models()
    lines += ["Each prompt below is reproduced verbatim from the implementation. Placeholders",
              "in braces are filled at run time; the structured blocks are shown as the model",
              "receives them, and the surrounding instructions as running text.", ""]
    for fam, is_new, src, wanted in families:
        lines += [f"\\subsection{{{'{' + chr(92) + 'revtext ' + fam + '}' if is_new else fam}}}", ""]
        if fam == "Answer grading":
            lines += ["{\\revtext The judge receives the question, the reference answer, the reference",
                      "answer's key components and the candidate answer, in that order, and returns a",
                      "single binary verdict. The same prompt and model grade every backbone, method",
                      "and ablation.}", ""]
        if fam == "Question verbalisation":
            lines += ["{\\revtext Each template has its own instruction, appended to the common",
                      "instructions; the structured item and its fixed answer fill the placeholders.}", ""]
        for name, title in wanted:
            body = _prompt(src, name)
            if not body:
                continue
            lines += [f"\\subsubsection*{{{title}}}"] + render_prompt(body) + [""]
    return "\n".join(lines)



# ------------------------------------------------------------------ S6 graph audit
def sec_audit() -> str:
    """How the graph's quality is checked by people: the sample and the annotation page.

    Only the design is described here. The page is generated by tools/graph_audit.py; its
    results enter the paper once people have labelled the sample, never before.
    """
    here = OUT.parent
    shots = [("supp_audit_triple.png", "fig:s_audit_triple",
              "The triple view of the audit page. Each sampled triple is shown with its "
              "source document, the original web page where the source is a web note, the "
              "descriptions of both entities and the lines of the note that mention them; "
              "the annotator judges the triple against the source and may add a note. "
              "Entries whose source is a scanned publication link to a copy of that "
              "document."),
             ("supp_audit_image.png", "fig:s_audit_image",
              "The image view of the audit page. The annotator judges whether the picture "
              "shows the entity it is attached to and whether its caption is accurate. The "
              "kinkarakami photograph is from Wikimedia Commons (Mr.kantonmen, "
              "CC BY-SA 3.0).")]
    table = []
    res_path = R / "graph_audit.json"
    if res_path.exists():
        import math
        res = json.loads(res_path.read_text())["answers"]
        def wilson(k, n, z=1.96):
            p = k / n; d = 1 + z * z / n
            c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
            return 100 * p, 100 * max(0.0, c - h), 100 * min(1.0, c + h)
        spec = [("Triples", "triples", "label", ["correct", "partially correct", "incorrect", "cannot verify"]),
                ("Alias sets", "aliases", "label", ["all aliases correct", "contains a wrong alias"]),
                ("Near-identical name pairs", "pairs", "label", ["same thing (should be merged)", "different things"]),
                ("Images", "images", "label", ["shows the entity", "related, not the entity", "unrelated"]),
                ("Image captions", "images", "caption", ["accurate", "partly accurate", "inaccurate"])]
        table = ["\\begin{table}[h]", "\\centering",
                 "\\caption{Results of the human audit. Proportions with Wilson 95\\% confidence intervals.}",
                 "\\label{tab:s_audit}",
                 "\\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}llrr@{}}", "\\toprule",
                 "\\textbf{Sample} & \\textbf{Judgement} & \\textbf{n} & \\textbf{\\% [95\\% CI]} \\\\", "\\midrule"]
        for k_, (name_, task, field, labels) in enumerate(spec):
            vals = [v.get(field) for v in res.get(task, {}).values() if v.get(field) in labels]
            for j, lab in enumerate(labels):
                k = vals.count(lab); pct, lo, hi = wilson(k, len(vals))
                table.append(f"{name_ if j == 0 else ''} & {lab} & {k}/{len(vals)} & "
                             f"{pct:.0f} [{lo:.0f}, {hi:.0f}] \\\\")
            if k_ < len(spec) - 1:
                table.append("\\midrule")
        table += ["\\bottomrule", "\\end{tabular*}", "\\end{table}", ""]
    figs = []
    for name, label, cap in shots:
        if (here / name).exists():
            figs.append("\n".join([
                "\\begin{figure}[h]", "\\centering",
                f"\\includegraphics[width=0.98\\textwidth]{{{name}}}",
                f"\\caption{{{cap}}}", f"\\label{{{label}}}", "\\end{figure}", ""]))
    if not figs:
        return ""
    return "\n".join([
        "\\section{Human audit of the knowledge graph}\\label{sec:s6}",
        "",
        "Because WashiMMKG was built with the assistance of language models, its quality",
        "is checked by a person against the sources rather than by another model. Four",
        "samples are drawn with a fixed random seed: 100 triples, each judged against the",
        "document it was extracted from (correct, partially correct, incorrect or cannot",
        "be verified); 50 entities that carry aliases, judged on whether every alias names",
        "the same thing; 50 pairs of distinct entities with near-identical names, drawn",
        "from the 80 pairs whose normalised names are at least 85\\% similar and judged on",
        "whether they should have been merged; and 50 images, judged on whether each shows",
        "the entity it is attached to and whether its caption is accurate.",
        "",
        "Annotation is carried out in a self-contained web page that needs no network",
        "access (Figs.~\\ref{fig:s_audit_triple} and~\\ref{fig:s_audit_image}). Labels are",
        "stored in the browser as the annotator works and exported as a file at the end,",
        "from which the proportion of each label is computed with a Wilson 95\\%",
        "confidence interval. The interface is in Chinese, the annotator's working language.",
        ""] + ([
        "The audit was first carried out by one annotator with domain expertise (R.Z.).",
        *(["{\\revtext Two further annotators later labelled the same samples; the three sets of labels,",
           "the majority label and their agreement are in Section~\\ref{sec:s15}.}"]
          if (BASE.parent.parent / "outputs" / "revision_r1" / "analysis" / "human_eval_three.json").exists() else
          ["{\\revtext A second annotator later labelled the same samples; both sets of labels and their",
           "agreement are in Section~\\ref{sec:s15}.}"]),
        "Table~\\ref{tab:s_audit} gives the {\\revtext first annotator's} results. Of the",
        "four triples judged incorrect, three assign a relation to the wrong participant ---",
        "for example, stating that a paper mill is made from the paper it produces --- and",
        "one asserts a fact the source does not support. The three unverifiable triples",
        "cite a source that could not be read or located. Among entity pairs with",
        "near-identical names, one in five should have been merged; this proportion refers",
        "to the 80 most similar pairs, not to the graph as a whole.",
        ""] + table if table else []) + figs)


def main() -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "make_supplement_revision", pathlib.Path(__file__).with_name("make_supplement_revision.py"))
    rev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rev)
    revision_sections = rev.sections
    parts = [
        "%% Generated by tools/make_supplement.py -- do not edit by hand.",
        "%% Every number is read from the result files that fill the main tables.",
        "\\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}",
        # sn-jnl sets up two-sided pages: a 6 mm binding offset on the inner side and a
        # 2:3 inner:outer margin split, so the text block jumps sideways on every other
        # page. The PDF is read on screen; centre it and keep it in one place.
        "\\geometry{bindingoffset=0mm, hmarginratio=1:1}",
        "\\usepackage{amsmath}",
        "\\usepackage{graphicx}",
        "\\usepackage{framed}",
        "\\usepackage{multirow}",
        "\\usepackage{booktabs}",
        "\\usepackage{xcolor}",
        "\\usepackage{array}",
        # Revision marks: text added in the first revision is coloured. \revmarkfalse
        # gives the clean copy.
        "\\newif\\ifrevmark \\revmarktrue",
        "\\definecolor{revcolor}{RGB}{196,0,0}",
        "\\newcommand{\\revtext}{\\ifrevmark\\color{revcolor}\\fi}",
        "\\newcommand{\\revfloat}{\\ifrevmark\\color{revcolor}\\fi}",
        # \jyear is not defined in this release of sn-jnl.cls, and \maketitle needs an
        # author; the supplement carries neither, so the title is set by hand.
        "\\begin{document}",
        "",
        "\\begin{center}",
        "{\\LARGE\\bfseries Supplementary Information}\\\\[2pt]",
        "{\\large Enhancing Washi Reasoning in MLLMs via Multimodal Knowledge Graphs",
        "and Agentic Retrieval-Augmented Generation}",
        "\\end{center}",
        "\\vspace{1em}",
        "\\renewcommand{\\thesection}{S\\arabic{section}}",
        "\\renewcommand{\\thetable}{S\\arabic{table}}",
        "\\renewcommand{\\thefigure}{S\\arabic{figure}}",
        "\\setcounter{table}{0}",
        "",
        sec_dev(), sec_ablations(), sec_bytype(), sec_vault(), sec_prompts(), sec_audit(),
        # sections added in the first revision, all of it marked as new
        "\\begingroup\\revtext", revision_sections(), "\\endgroup",
        "\\end{document}",
    ]
    OUT.write_text("\n".join(p for p in parts if p) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
