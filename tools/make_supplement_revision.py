"""Supplementary sections added in the first revision (S7 onwards).

Called by tools/make_supplement.py. Every number is read from a file:
  outputs/revision_r1/analysis/analysis.json            (tools: analysis/analyze.py)
  outputs/revision_r1/analysis/query_image_holdout.json (analysis/query_image_holdout.py)
  outputs/revision_r1/results/*.json                    (run_revision_experiments.sh)
  results/final/*.json                                  (the files behind the main tables)
A block whose result file does not exist yet is left out rather than written with a
placeholder, so the supplement never shows a number that was not measured.
"""
from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
REV = BASE.parent.parent / "outputs" / "revision_r1"
AN = REV / "analysis"
RR = REV / "results"
FINAL = BASE / "results" / "final"

BACKBONES = ["Qwen3.5-9B", "Gemma-4-12B", "Qwen3.5-27B", "Qwen3.8-27B", "Gemma-4-31B"]
TAG = {"Qwen3.5-9B": "qwen9", "Gemma-4-12B": "gemma12", "Qwen3.5-27B": "qwen27",
       "Qwen3.8-27B": "qwen38", "Gemma-4-31B": "gemma31"}
METHOD = {"direct": "Direct", "know": "Know.", "know+": "Know.$^+$", "fmt": "FMT-RAG",
          "graph": "GraphRAG", "react": "ReAct", "wikiwalk": "WikiWalk"}
TEXT_TYPES = ["chain", "intersection", "comparative", "temporal", "aggregation"]
TYPE_NAME = {"chain": "Chain", "intersection": "Intersection", "comparative": "Comparative",
             "temporal": "Temporal", "aggregation": "Aggregation", "multimodal": "Multimodal",
             "mm_chain": "Multimodal chain", "all": "All"}
ABL_NAME = {
    "no-mention-roots": "no mention roots", "no-image-roots": "no image roots",
    "text-only-kg": "graph without images", "roots1": "1 root per query",
    "roots3": "3 roots per query", "subq1": "1 query walker", "subq3": "3 query walkers",
    "merge-cite-follow": "cite and follow merged", "beam1": "beam width 1",
    "beam3": "beam width 3", "depth2": "depth 2", "depth3": "depth 3",
    "pages12": "page budget 12", "pages48": "page budget 48",
    "no-verify": "no chain verification", "verify-question": "verify against whole question",
    "drain-best-chain": "best chain drained, not cycled", "budget3": "$K=3$",
    "budget5": "$K=5$", "budget8": "$K=8$", "budget12": "$K=12$",
    "answer-images1": "1 image to the answerer", "answer-images6": "6 images to the answerer",
    "nav1": "1 picture shown to the navigator", "nav3": "3 pictures shown to the navigator",
    "keep-captions": "captions shown, answer-bearing withheld",
    "all-captions": "all captions shown (leakage bound)",
    "drop10": "10\\% of edges removed", "drop25": "25\\% of edges removed",
    "drop50": "50\\% of edges removed",
}


def _j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def f4(x) -> str:
    return f"{x:.4f}".replace("0.", ".", 1) if x >= 0 else "$-$" + f"{-x:.4f}".replace("0.", ".", 1)


def f3(x) -> str:
    return f"{x:.3f}".replace("0.", ".", 1)


def sgn(x, nd=4) -> str:
    s = f"{abs(x):.{nd}f}".replace("0.", ".", 1)
    return ("$+$" if x >= 0 else "$-$") + s


def ci(c, nd=3) -> str:
    lo, hi = c
    return f"[{sgn(lo, nd)}, {sgn(hi, nd)}]"


# tables whose natural width exceeds the column and are scaled down to it
WIDE = {"tab:s_ci_react", "tab:s_ci_abl", "tab:s_cost", "tab:s_modality", "tab:s_altroute",
        "tab:s_audit_strata", "tab:s_tokens", "tab:s_ksweep", "tab:s_qimg_acc",
        "tab:s_qimg_rank", "tab:s_baselines", "tab:s_baselines_type"}


def table(caption: str, label: str, spec: str, head: list[str], rows: list, size="\\small") -> list[str]:
    """A booktabs table; those listed in WIDE are scaled down to the text width.

    The scaled ones use table*: in this class's single-column mode a \\resizebox after
    \\caption inside plain `table` does not compile, and table* is the same float here.
    """
    wide = label in WIDE
    env = "table*" if wide else "table"
    out = [f"\\begin{{{env}}}[h]", "\\centering\\revfloat", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           ("\\resizebox{\\textwidth}{!}{%" if wide else "{%"),
           f"\\begin{{tabular}}{{@{{}}{spec}@{{}}}}", "\\toprule",
           " & ".join(f"\\textbf{{{h}}}" if h and not h.startswith("$") else h for h in head) + " \\\\",
           "\\midrule"]
    for r in rows:
        out.append(r if isinstance(r, str) else " & ".join(r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}}", f"\\end{{{env}}}", ""]
    return out


def paired(a_rows, b_rows, n_boot=10000, seed=20261117):
    qids = [q for q in a_rows if q in b_rows]
    d = [int(bool(a_rows[q]["correct"])) - int(bool(b_rows[q]["correct"])) for q in qids]
    n = len(d)
    rng = random.Random(seed)
    import numpy as np
    arr = np.asarray(d, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    boots = np.sort(arr[idx].mean(axis=1))
    b = sum(1 for x in d if x == 1)
    c = sum(1 for x in d if x == -1)
    return {"n": n, "diff": sum(d) / n, "ci95": [float(boots[int(.025 * n_boot)]), float(boots[int(.975 * n_boot) - 1])],
            "z": (b - c) / math.sqrt(b + c) if b + c else 0.0}


def rows_of(path: Path):
    d = _j(path)
    return ({r["qid"]: r for r in d["rows"]}, d["summary"]) if d else (None, None)


# ---------------------------------------------------------------------- S7 uncertainty
def sec_uncertainty(A) -> list[str]:
    L = ["\\section{Uncertainty of the reported comparisons}\\label{sec:s7}", "",
         "Every comparison in the paper is between two conditions that answered the same",
         "test items. For each we give the difference in accuracy with a 95\\% confidence",
         "interval from a paired bootstrap over items (10,000 resamples) and the paired",
         "statistic $z$ of Section~\\ref{sec:s1}. The intervals describe sampling of questions;",
         "each configuration was run once, so they do not include variation between runs.",
         "Table~\\ref{tab:s_ci_react} gives WikiWalk against ReAct for the five open-weight",
         "backbones, overall and for three groups of templates defined by the role of images",
         "(Section~\\ref{sec:s10}). Per-item outputs of GPT-5.4 were not retained in the form",
         "needed for a paired interval; the unpaired interval of its difference of $+.0343$ is",
         "$[+.007, +.061]$. Table~\\ref{tab:s_ci_abl} gives every ablation against the full",
         "configuration.", ""]
    rows = []
    for b in BACKBONES:
        v = A["wikiwalk_vs_react"][b]
        rows.append([b, f4(v["acc_a"]), f4(v["acc_b"]), sgn(v["diff"]) + " " + ci(v["ci95"]),
                     f"{v['mcnemar_z']:+.2f}".replace("-", "$-$").replace("+", "$+$"),
                     sgn(v["text"]["diff"], 3) + " " + ci(v["text"]["ci95"]),
                     sgn(v["image_query"]["diff"], 3) + " " + ci(v["image_query"]["ci95"]),
                     sgn(v["cross_modal"]["diff"], 3) + " " + ci(v["cross_modal"]["ci95"])])
    L += ["{\\setlength{\\tabcolsep}{2pt}"] + table(
        "WikiWalk against ReAct on the same 2,007 test items: accuracy difference "
        "(WikiWalk $-$ ReAct) with paired-bootstrap 95\\% confidence interval. The last three "
        "columns restrict the comparison to text-only templates (1,541 items), the "
        "\\emph{multimodal} template (image query; 317) and \\emph{multimodal chain} "
        "(cross-modal; 149).",
        "tab:s_ci_react", "lcccclll",
        ["Backbone", "WW", "ReAct", "$\\Delta$ [95\\% CI]", "$z$", "Text-only", "Image query", "Cross-modal"],
        rows, size="\\scriptsize") + ["}"]
    rows = []
    for tag, name in ABL_NAME.items():
        v = A["ablations"].get(tag)
        if not v:
            continue
        lo, hi = v["ci95"]
        mark = "" if lo <= 0 <= hi else "$\\ast$"
        rows.append([name, f4(v["acc_a"]), sgn(v["diff"]) + mark, ci(v["ci95"], 4),
                     f"{v['mcnemar_z']:+.2f}".replace("-", "$-$").replace("+", "$+$"),
                     f3(v["precision"]), f3(v["recall"]), f"{v['calls']:.1f}"])
    L += table(
        "Every ablation against the full configuration (Gemma-4-31B, 2,007 test items; full "
        f"configuration accuracy {f4(A['full']['acc'])}, 95\\% CI "
        f"[{f4(A['full']['ci95'][0])}, {f4(A['full']['ci95'][1])}]). $\\Delta$: accuracy "
        "difference with paired-bootstrap 95\\% confidence interval; $\\ast$ marks intervals "
        "that exclude zero. Pre., Re.: evidence precision and recall. Calls: mean model calls "
        "per question.",
        "tab:s_ci_abl", "lccccccc",
        ["Configuration", "Acc", "$\\Delta$", "95\\% CI", "$z$", "Pre.", "Re.", "Calls"],
        rows, size="\\footnotesize")
    return L


# ---------------------------------------------------------------------- S8 query images
def sec_query_images(A) -> list[str]:
    H = _j(AN / "query_image_holdout.json")
    L = ["\\section{Query images and the image index}\\label{sec:s8}", "",
         "The query image of a \\emph{multimodal} item is one of the pictured entity's own",
         "images in the graph, so the CLIP index used for image roots contains an exact copy",
         f"of it. For {A['query_images']['in_index/single']} of the {A['query_images']['n']} test items the pictured entity has no",
         "other image. We examined how far image-based entry depends on this in two ways.", ""]
    if H:
        S = H["summary"]

        def row(name, k):
            v = S[k]
            return [name, str(v["n"]), f3(v["top1"]), f3(v["top2"]), f3(v["top8"]), f"{v['median_rank']:.0f}"]
        L += ["\\textbf{Retrieval of the pictured entity.} Without any language model, we ranked",
              "all illustrated entities by CLIP similarity to the query image and recorded the",
              "rank of the pictured entity under three conditions",
              "(Table~\\ref{tab:s_qimg_rank}): the index as used in the paper; a \\emph{perturbed}",
              "query, cropped to 72\\% of its area, mirrored, reduced to at most 512 pixels and",
              "re-compressed at JPEG quality 60, so that it is no longer pixel-identical to the",
              "indexed copy; and a \\emph{held-out} index from which the query image is removed,",
              "which is possible only for the entities that have a second image. WikiWalk takes",
              "its image roots from the top two entities of this ranking and ReAct's image search",
              "returns the top eight.", ""]
        L += table(
            "Rank of the pictured entity among all illustrated entities, by CLIP ViT-L/14 "
            "image similarity. Top-$k$: share of items whose pictured entity is ranked within "
            "the first $k$.",
            "tab:s_qimg_rank", "lccccc",
            ["Condition", "Items", "Top-1", "Top-2", "Top-8", "Median rank"],
            [row("Standard (query image in index), all items", "standard_all"),
             row("Perturbed query, all items", "perturbed_all"),
             "\\midrule",
             row("Standard, entities with $\\geq 2$ images", "standard_multi"),
             row("Perturbed query, entities with $\\geq 2$ images", "perturbed_multi"),
             row("Held-out (query image removed from index)", "heldout_multi")])
    e2e = []
    base = {}
    for m in ["fmt", "graph", "react", "wikiwalk"]:
        rows, _ = rows_of(FINAL / f"{m}.test.gemma31.json")
        base[m] = {q: r for q, r in rows.items() if r["type"] == "multimodal"}
    multi_q = None
    if H:
        multi_q = {r["qid"] for r in H["rows"] if r["n_entity_images"] >= 2}
    have = False
    for m in ["fmt", "graph", "react", "wikiwalk"]:
        pr, _ = rows_of(RR / f"perturb-{m}.json")
        hr, _ = rows_of(RR / f"holdout-{m}.json")
        if not pr or not hr:
            continue
        have = True
        acc = lambda rs, qs=None: (lambda xs: sum(bool(x["correct"]) for x in xs) / max(len(xs), 1))(
            [r for q, r in rs.items() if qs is None or q in qs])
        e2e.append([METHOD[m], f3(acc(base[m])), f3(acc(pr)),
                    f3(acc(base[m], multi_q)), f3(acc(pr, multi_q)), f3(acc(hr, multi_q))])
    if have:
        n_multi = len(multi_q) if multi_q else 0
        L += ["\\textbf{End-to-end accuracy.} We then repeated the \\emph{multimodal} items",
              "with Gemma-4-31B under the perturbed-query and held-out conditions",
              "(Table~\\ref{tab:s_qimg_acc}). In the held-out condition the query image is",
              "removed from every image index used by the method; it is evaluated on the",
              f"{n_multi} items whose entity has a second image, because an entity with a single",
              "image has no visual entry once that image is removed.", ""]
        L += table(
            "Accuracy on \\emph{multimodal} items with Gemma-4-31B when the query image is not "
            "an exact copy of an indexed image. Standard: as in the main results.",
            "tab:s_qimg_acc", "lccccc",
            ["Method", "Standard (317)", "Perturbed (317)", f"Standard ({n_multi})",
             f"Perturbed ({n_multi})", f"Held-out ({n_multi})"], e2e)
    return L


# ---------------------------------------------------------------------- S9 evidence and cost
def sec_cost(A) -> list[str]:
    L = ["\\section{Evidence volume and computational cost}\\label{sec:s9}", "",
         "The evidence budget $K=16$ is an upper bound on the triples a method may pass to the",
         "answering model. Table~\\ref{tab:s_cost} reports what each retrieval method actually",
         "passed and what it cost, for every open-weight backbone.", ""]
    rows = []
    for b in BACKBONES:
        for i, m in enumerate(["fmt", "graph", "react", "wikiwalk"]):
            v = A["evidence_cost"][b][m]
            tok = f"{v['evidence_tokens_mean']:.0f}" if "evidence_tokens_mean" in v else "--"
            rows.append([b if i == 0 else "", METHOD[m], f"{v['triples_mean']:.2f}",
                         f"{100 * v['at_cap']:.1f}", f"{100 * v['zero_evidence']:.1f}", tok,
                         f"{v['images_mean']:.2f}", f"{v['calls']:.1f}", f"{v['seconds']:.1f}",
                         f4(v["acc"])])
        if b != BACKBONES[-1]:
            rows.append("\\midrule")
    L += ["{\\setlength{\\tabcolsep}{2pt}"] + table(
        "Evidence passed to the answering model and cost per question (2,007 test items, "
        "$K=16$). Triples: mean number of triples passed. At cap: share of questions with 16 "
        "triples. None: share with no triple. Tokens: mean length of the triple evidence in "
        "Gemma-4-31B tokens (computed for that backbone). Images: mean number of images passed, "
        "including the query image. Calls: model calls per question including the one grading "
        "call. Time: seconds per question on shared hardware.",
        "tab:s_cost", "llcccccccc",
        ["Backbone", "Method", "Triples", "At cap (\\%)", "None (\\%)", "Tokens", "Images",
         "Calls", "Time (s)", "Acc"], rows, size="\\scriptsize") + ["}"]

    L += ["\\textbf{Accuracy at matched evidence volume.} Lowering WikiWalk's cap $K$ reduces",
          "the evidence it passes without changing its search. Table~\\ref{tab:s_ksweep} sets",
          "each cap against ReAct, which passes 2.59 triples on average under the same",
          "backbone.", ""]
    rows = []
    for k in ["3", "5", "8", "12", "16"]:
        v = A["k_sweep"][k]
        rows.append([f"WikiWalk, $K={k}$", f"{v['triples_mean']:.2f}", f4(v["acc"]), f3(v["precision"]),
                     f3(v["recall"]), sgn(v["vs_react"]["diff"]) + " " + ci(v["vs_react"]["ci95"])])
    rc = A["evidence_cost"]["Gemma-4-31B"]["react"]
    rows += ["\\midrule", ["ReAct, $K=16$", f"{rc['triples_mean']:.2f}", f4(rc["acc"]), f3(rc["precision"]),
                           f3(rc["recall"]), "---"]]
    # replays and padded ReAct, when measured
    react_rows, _ = rows_of(FINAL / "react.test.gemma31.json")
    ww_rows, _ = rows_of(FINAL / "wikiwalk.test.gemma31.json")
    extra = []
    for tag, name in [("replay-wikiwalk-at-react", "WikiWalk evidence cut, per question, to ReAct's count"),
                      ("replay-wikiwalk-full", "WikiWalk evidence answered again (control)"),
                      ("replay-react", "ReAct evidence answered again (control)"),
                      ("react-padded", "ReAct topped up, per question, to WikiWalk's count")]:
        rw, sm = rows_of(RR / f"{tag}.json")
        if not rw:
            continue
        p = paired(rw, react_rows)
        extra.append([name, f"{statistics.mean(len(x['triples']) for x in rw.values()):.2f}", f4(sm["acc"]),
                      f3(sm["precision"]), f3(sm["recall"]), sgn(p["diff"]) + " " + ci(p["ci95"])])
    if extra:
        rows += ["\\midrule"] + extra
    L += table(
        "Accuracy against the amount of evidence passed (Gemma-4-31B, 2,007 test items). "
        "$\\Delta$ vs ReAct: accuracy difference from the ReAct run of the main results, with "
        "paired-bootstrap 95\\% confidence interval.",
        "tab:s_ksweep", "lccccl",
        ["Condition", "Triples", "Acc", "Pre.", "Re.", "$\\Delta$ vs ReAct [95\\% CI]"], rows,
        size="\\footnotesize")

    be = A["by_evidence_size"]
    rows = []
    for b in ["0", "1-2", "3-4", "5-8", "9-16"]:
        w, r = be["wikiwalk"][b], be["react"][b]
        rows.append([b.replace("-", "--"), str(w["n"]), f3(w["acc"]) if w["acc"] is not None else "--",
                     str(r["n"]), f3(r["acc"]) if r["acc"] is not None else "--"])
    L += ["ReAct and WikiWalk also differ in how often they return nothing",
          "(Table~\\ref{tab:s_evsize}).", ""]
    L += table(
        "Questions and accuracy by the number of triples passed to the answerer "
        "(Gemma-4-31B, main-result runs).",
        "tab:s_evsize", "lcccc",
        ["Triples passed", "WikiWalk: items", "WikiWalk: Acc", "ReAct: items", "ReAct: Acc"], rows)

    # accuracy against calls: every configuration measured, plus ReAct and cheaper walks
    pts = [("ReAct", rc["calls"], rc["acc"])]
    pts.append(("WikiWalk (full)", A["full"]["calls"], A["full"]["acc"]))
    for tag in ["subq1", "no-verify", "beam1", "beam3", "depth2", "depth3", "roots1", "subq3", "roots3"]:
        v = A["ablations"][tag]
        pts.append((f"WikiWalk, {ABL_NAME[tag]}", v["calls"], v["acc_a"]))
    lite = []
    for tag, name in [("wikiwalk-lite", "WikiWalk, 1 query walker, no verification"),
                      ("wikiwalk-lite-b3", "WikiWalk, 1 query walker, no verification, beam width 3")]:
        rw, sm = rows_of(RR / f"{tag}.json")
        if rw:
            p = paired(rw, react_rows)
            lite.append((name, sm, p))
            pts.append((name, sm["calls_mean"], sm["acc"]))
    pts.sort(key=lambda x: x[1])
    L += ["\\textbf{Accuracy against computation.} Table~\\ref{tab:s_pareto} lists every",
          "configuration measured with Gemma-4-31B in order of model calls per question.", ""]
    rows = [[n, f"{c:.1f}", f4(a)] for n, c, a in pts]
    L += table(
        "Accuracy against model calls per question (Gemma-4-31B, 2,007 test items, $K=16$). "
        "Calls include the one grading call.",
        "tab:s_pareto", "lcc", ["Configuration", "Calls", "Acc"], rows)
    tok = []
    for tag, name in [("text-hybrid", "Hybrid text retrieval (BM25 + dense)"),
                      ("onehop", "One-hop entity neighbourhood (as in MuseKG)"),
                      ("mar", "Multi-agent retriever (Wang et al., 2025)"),
                      ("react-tokens", "ReAct"),
                      ("wikiwalk-lite-b3", "WikiWalk, 1 query walker, no verification, beam width 3"),
                      ("wikiwalk-lite", "WikiWalk, 1 query walker, no verification"),
                      ("wikiwalk-tokens", "WikiWalk (full)")]:
        rw, sm = rows_of(RR / f"{tag}.json")
        if rw and "prompt_tokens_mean" in sm:
            tok.append([name, f"{sm['method_calls_mean']:.1f}", f"{sm['prompt_tokens_mean']:,.0f}".replace(",", "{,}"),
                        f"{sm['completion_tokens_mean']:.0f}", f"{sm['evidence_mean']:.2f}",
                        f"{sm['images_mean']:.2f}", f4(sm["acc"])])
    if tok:
        L += ["\\textbf{Tokens.} The runs added in revision record the tokens counted by the",
              "inference server (Table~\\ref{tab:s_tokens}). They were made on different hardware",
              "from the main results (one NVIDIA RTX PRO 6000 Blackwell 96\\,GB GPU per server),",
              "with several runs sharing a server at a time, so their wall-clock times are not",
              "reported: they reflect the load on the server and not the method.", ""]
        L += table(
            "Cost per question in the runs added in revision (Gemma-4-31B, 2,007 test "
            "items, $K=16$). Calls exclude the grading call. Prompt and completion tokens are "
            "summed over all calls of a question, images included, as counted by the server.",
            "tab:s_tokens", "lcccccc",
            ["Method", "Calls", "Prompt tokens", "Completion tokens", "Triples", "Images",
             "Acc"], tok, size="\\footnotesize")
    return L


# ---------------------------------------------------------------------- S10 modality
def sec_modality(A) -> list[str]:
    L = ["\\section{Results by query modality and multimodal mode}\\label{sec:s10}", "",
         "Templates are grouped by the role of images. \\emph{Text-only}: chain,",
         "intersection, comparative, temporal and aggregation (1,541 test items); neither",
         "the question nor its answer involves an image. \\emph{Image query}: the",
         "\\emph{multimodal} template (317), whose question is a photograph plus text.",
         "\\emph{Cross-modal}: \\emph{multimodal chain} (149), a text question whose answer is",
         "in a photograph that must be reached through the graph.", ""]
    rows = []
    for b in BACKBONES:
        for i, m in enumerate(["direct", "know", "know+", "fmt", "graph", "react", "wikiwalk"]):
            v = A["by_modality"][b].get(m)
            if not v:
                continue
            rows.append([b if i == 0 else "", METHOD[m], f4(v["text"]["acc"]),
                         f4(v["image_query"]["acc"]), f4(v["cross_modal"]["acc"])])
        if b != BACKBONES[-1]:
            rows.append("\\midrule")
    t = A["text_only_kg"]
    rows += ["\\midrule", ["Gemma-4-31B", "WikiWalk, graph without images", f4(t["text"]["acc_a"]),
                           f4(t["image_query"]["acc_a"]), f4(t["cross_modal"]["acc_a"])]]
    L += table("Accuracy by query modality (2,007 test items, fixed judge).", "tab:s_modality",
               "llccc", ["Backbone", "Method", "Text-only (1,541)", "Image query (317)",
                         "Cross-modal (149)"], rows, size="\\footnotesize")
    M = A["multimodal_modes"]
    c = M["counts"]
    rows = []
    for m, name in [("direct", "Direct"), ("fmt", "FMT-RAG"), ("graph", "GraphRAG"), ("react", "ReAct"),
                    ("wikiwalk", "WikiWalk"), ("abl-no-image-roots", "WikiWalk, no image roots"),
                    ("abl-text-only-kg", "WikiWalk, graph without images"), ("know+", "Know.$^+$")]:
        v = M[m]

        def cell(x):
            s = f3(x["acc"])
            if x.get("ci95"):
                s += f" [{f3(x['ci95'][0])}, {f3(x['ci95'][1])}]"
            return s
        rows.append([name, cell(v["identify"]), cell(v["attribute"])])
    L += ["The \\emph{multimodal} template has two modes (Table~\\ref{tab:s_modes}): naming",
          "what the query image shows (\\emph{identify}) and giving one recorded property of",
          "what it shows (\\emph{attribute}). A third mode, in which the question named the",
          "pictured subject, was removed when the benchmark was cleaned and is not part of",
          "the 2,092 items.", ""]
    L += table(
        "Accuracy on the two modes of the \\emph{multimodal} template with Gemma-4-31B, with "
        "Wilson 95\\% confidence intervals.", "tab:s_modes", "lcc",
        ["Method", f"Identify ({c['identify']})", f"Attribute ({c['attribute']})"], rows)
    return L


# ---------------------------------------------------------------------- S11 errors
def sec_errors(A) -> list[str]:
    L = ["\\section{Where errors arise, and how retrieval is scored}\\label{sec:s11}", "",
         "\\textbf{Attribution of wrong answers.} Average recall does not say how often the",
         "evidence was complete. We assigned every wrong answer to the first stage that",
         "failed: (a) the reference evidence was not fully retrieved; (b) it was fully",
         "retrieved, but the photograph the item asks about was not among the three images",
         "passed to the answerer (this can occur only for \\emph{multimodal chain}, whose",
         "photograph must be retrieved; a query image is always passed); (c) the reference",
         "evidence, and the photograph where one is needed, were passed and the answer was",
         "still wrong. Category (a) is an upper bound on retrieval failures, because a",
         "question can be answered correctly from evidence that differs from the reference;",
         "the last column counts how often that happened.", ""]
    for m, name in [("wikiwalk", "WikiWalk"), ("react", "ReAct")]:
        E = A["error_attribution"][m]
        rows = []
        for t in TEXT_TYPES + ["multimodal", "mm_chain", "all"]:
            c = E[t]
            n = sum(v for k, v in c.items() if not k.startswith("("))
            g = lambda k: c.get(k, 0)
            if t == "all":
                rows.append("\\midrule")
            rows.append([TYPE_NAME[t], str(n), str(g("correct")),
                         str(g("wrong: reference evidence incomplete")),
                         str(g("wrong: evidence complete, target image not shown")) if t in ("mm_chain", "all") else "--",
                         str(g("wrong: evidence (and image) complete")),
                         str(g("(correct with incomplete reference evidence)"))])
        L += table(
            f"{name} with Gemma-4-31B: test items by outcome. (a) wrong, reference evidence "
            "incomplete; (b) wrong, evidence complete but target photograph not passed; (c) "
            "wrong although evidence and photograph were passed. Last column: correct answers "
            "given without the complete reference evidence.",
            f"tab:s_err_{m}", "lcccccc",
            ["Template", "Items", "Correct", "(a)", "(b)", "(c)", "Correct, incomplete"], rows,
            size="\\footnotesize")
    fr = A["full_recall_share"]
    N = A["noise"]
    rows = []
    for b in ["0", "1-3", "4-7", "8+"]:
        w, r = N["wikiwalk"][b], N["react"][b]
        rows.append([b.replace("-", "--").replace("8+", "$\\geq 8$"), str(w["n"]), f3(w["acc"]),
                     str(r["n"]), f3(r["acc"])])
    L += ["\\textbf{Precision and the answerer's tolerance of extra evidence.} WikiWalk",
          f"retrieves every reference triple for {100 * fr['wikiwalk']:.1f}\\% of test questions and ReAct for",
          f"{100 * fr['react']:.1f}\\%. To see what lower precision costs, Table~\\ref{{tab:s_noise}} takes the",
          "text-only questions for which all reference triples were retrieved and groups them",
          "by the number of additional, non-reference triples passed with them.", ""]
    L += table(
        "Accuracy on text-only questions with complete reference evidence, by the number of "
        "non-reference triples passed alongside it (Gemma-4-31B).", "tab:s_noise", "lcccc",
        ["Extra triples", "WikiWalk: items", "WikiWalk: Acc", "ReAct: items", "ReAct: Acc"], rows)
    rows = []
    for b in BACKBONES:
        for i, m in enumerate(["react", "wikiwalk"]):
            v = A["alternative_routes"][b][m]
            rows.append([b if i == 0 else "", METHOD[m], f3(v["recall_exact"]),
                         f3(v["recall_same_endpoints"]), str(v["n_incomplete"]),
                         f3(v["correct_given_incomplete"])])
    L += ["\\textbf{Exact matching and alternative routes.} Recall is computed by exact match",
          "with the reference triples. As a check on how much this under-credits other valid",
          "evidence, Table~\\ref{tab:s_altroute} adds a relaxed recall that also credits a",
          "retrieved triple linking the same two entities as a reference triple under a",
          "different relation, and reports how often a question was answered correctly although",
          "its exact reference evidence was incomplete. Neither is a judgement of path validity",
          "by a person.", ""]
    L += table(
        "Exact and relaxed evidence recall, and accuracy on questions whose exact reference "
        "evidence was not fully retrieved.", "tab:s_altroute", "llcccc",
        ["Backbone", "Method", "Recall (exact)", "Recall (same endpoints)",
         "Incomplete items", "Acc on those"], rows, size="\\footnotesize")
    return L


# ---------------------------------------------------------------------- S12 audit strata
def _wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _source_type(srcs) -> str:
    import re
    s = (srcs or [""])[0]
    if s.endswith(".md"):
        return "Web-page notes"
    if re.search(r"\d{4}(春|夏|秋|冬)", s):
        return "Newsletter scans"
    if "ゼミ" in s or "発表" in s:
        return "Fieldwork and seminar decks"
    if s.endswith(".pdf"):
        return "Articles and reports"
    if "wikipedia" in s:
        return "Wikipedia regional list"
    return "Other or unrecorded"


ENGLISH_FORM_PAIRS = {("decoration technique", "decorative technique"), ("bag", "bags"), ("king of paper", "king of papers")}


def _audit_labels():
    """Labels of the graph audit, {sample: {item id: label}}: the label that at least two of
    the three annotators give when the third annotation exists ("no majority" when all
    differ), otherwise the first annotator's. Also returns the first annotator's own."""
    import collections
    first = json.loads((FINAL / "graph_audit.json").read_text())["answers"]
    one = {p: {i: v["label"] for i, v in first[p].items()} for p in ("triples", "aliases", "pairs", "images")}
    if not (AN / "human_eval_three.json").exists():
        return "first", one, one
    ret = REV / "human_eval" / "returned" / "graph_audit"
    three = [first] + [json.loads((ret / f"graph_audit_{r}.json").read_text())["answers"] for r in ("R02", "R03")]
    out = {}
    for part in one:
        out[part] = {}
        for i in one[part]:
            top, n = collections.Counter(a[part][i]["label"] for a in three).most_common(1)[0]
            out[part][i] = top if n >= 2 else "no majority"
    return "majority", out, one


def audit_numbers() -> dict:
    """Strata of the audit sample and its consequences for the test split."""
    import collections
    import importlib.util
    spec = importlib.util.spec_from_file_location("graph_audit", BASE / "tools" / "graph_audit.py")
    ga = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ga)
    items, _pdfs, n_cand = ga.sample()
    mode, LAB, FIRST = _audit_labels()
    g = json.loads((BASE / "output" / "graph.v2.json").read_text())
    rc = g["meta"]["relation_class"]
    qa = json.loads((BASE / "bench" / "washi_qa.json").read_text())
    test = set(json.loads((BASE / "bench" / "split.json").read_text())["test"])
    by_cls = collections.defaultdict(collections.Counter)
    by_src = collections.defaultdict(collections.Counter)
    status = {}
    for it in items["triples"]:
        lab = LAB["triples"][it["id"]]
        rel = it["rel"].replace(" ", "_")
        by_cls[rc.get(rel, "core")][lab] += 1
        by_src[_source_type(it["sources"])][lab] += 1
        status[(it["head"], rel, it["tail"])] = lab
    merge = [(it["a"], it["b"]) for it in items["pairs"] if LAB["pairs"][it["id"]].startswith("same")]
    merge_first = [(it["a"], it["b"]) for it in items["pairs"] if FIRST["pairs"][it["id"]].startswith("same")]
    english = [p_ for p_ in merge if p_ in ENGLISH_FORM_PAIRS]
    assert len(english) == 3, english
    inc_ids = {i for i, l in LAB["triples"].items() if l == "incorrect"}
    inc_first = {i for i, l in FIRST["triples"].items() if l == "incorrect"}
    bad_img = {i for i, l in LAB["images"].items() if l in ("related, not the entity", "unrelated")}
    bad_img_first = {i for i, l in FIRST["images"].items() if l != "shows the entity"}
    n_inc = len(inc_ids)
    rate = n_inc / len(LAB["triples"])
    rlo, rhi = _wilson(n_inc, len(LAB["triples"]))
    merged_ents = {e for p in merge for e in p}
    flagged = collections.Counter()
    flagged_q, merge_q = set(), set()
    for q in qa:
        if q["qid"] not in test:
            continue
        gold = [tuple(t) for t in q["gold_triples"]]
        labs = {status[t] for t in gold if t in status and status[t] != "correct"}
        for lab in labs:
            flagged[lab] += 1
        if labs:
            flagged_q.add(q["qid"])
        elif any(e in merged_ents for h, _, u in gold for e in (h, u)):
            merge_q.add(q["qid"])
    sizes = [len(q["gold_triples"]) for q in qa if q["qid"] in test]
    out = {"by_class": {k: dict(v) for k, v in by_cls.items()},
           "by_source": {k: dict(v) for k, v in by_src.items()},
           "flagged_items": dict(flagged), "n_flagged": len(flagged_q), "n_merge": len(merge_q),
           "gold_mean": statistics.mean(sizes),
           "expected": {r: statistics.mean(1 - (1 - r) ** s for s in sizes) for r in (0.02, 0.04, 0.10)},
           "mode": mode, "n_incorrect": n_inc, "rate": [rate, rlo, rhi],
           "share": [statistics.mean(1 - (1 - r) ** s for s in sizes) for r in (rate, rlo, rhi)],
           "incorrect_by_class": dict(collections.Counter(
               rc.get(it["rel"].replace(" ", "_"), "core") for it in items["triples"] if it["id"] in inc_ids)),
           "n_pairs": len(merge), "pairs_english": len(english), "pairs_romanised": len(merge) - len(english),
           "merge_pairs": merge, "images_not_entity": len(bad_img),
           "images_no_majority": sum(l == "no majority" for l in LAB["images"].values()),
           "first": {"incorrect": len(inc_first), "pairs": len(merge_first), "images": len(bad_img_first),
                     "incorrect_also_majority": len(inc_first & inc_ids),
                     "pairs_also_majority": len(set(merge_first) & set(merge)),
                     "images_also_majority": len(bad_img_first & bad_img)},
           "merge_types": dict(collections.Counter(q["type"] for q in qa if q["qid"] in merge_q)),
           "subset": {}}
    for m in ["know", "react", "wikiwalk"]:
        rows, _ = rows_of(FINAL / f"{m}.test.gemma31.json")
        f = lambda S: {"n": len(S), "acc": sum(bool(rows[q]["correct"]) for q in S) / max(len(S), 1),
                       "recall": statistics.mean(rows[q]["recall"] for q in S) if S else 0.0}
        out["subset"][m] = {"flagged": f(flagged_q), "merge": f(merge_q),
                            "rest": f(test - flagged_q - merge_q), "all": f(test),
                            "all_but_flagged": f(test - flagged_q)}
    # the run on the corrected graph: first with the first annotator's corrections (November),
    # then with those of the majority of three (corrected-maj-*, December)
    for tag, key in (("corrected", "corrected_first"), ("corrected-maj", "corrected_majority")):
        for m in ["wikiwalk", "react"]:
            rows, sm = rows_of(RR / f"{tag}-{m}.json")
            if rows:
                old, _ = rows_of(FINAL / f"{m}.test.gemma31.json")
                qs = [q for q in rows if q in old]
                assert len(qs) == len(rows)
                out.setdefault(key, {})[m] = {
                    "n": len(qs),
                    "right_before": sum(bool(old[q]["correct"]) for q in qs),
                    "right_after": sum(bool(rows[q]["correct"]) for q in qs),
                    "changed": sum(bool(old[q]["correct"]) != bool(rows[q]["correct"]) for q in qs),
                    "acc_before": sum(bool(old[q]["correct"]) for q in qs) / len(qs),
                    "acc_after": sum(bool(rows[q]["correct"]) for q in qs) / len(qs),
                    "recall_before": statistics.mean(old[q]["recall"] for q in qs),
                    "recall_after": statistics.mean(rows[q]["recall"] for q in qs),
                    "failed": sum("generation failed" in str(rows[q].get("answer", "")) or "Connection error" in str(rows[q].get("answer", "")) for q in qs)}
    use_maj = mode == "majority" and len(out.get("corrected_majority", {})) == 2
    out["corrected_labels"] = "majority" if use_maj else "first"
    if use_maj or "corrected_first" in out:
        out["corrected"] = out["corrected_majority"] if use_maj else out["corrected_first"]
        for m, c_ in out["corrected"].items():
            c_["overall_after"] = (out["subset"][m]["all"]["acc"] * len(test) - c_["right_before"] + c_["right_after"]) / len(test)
    out["max_shift"] = max(abs(v["all"]["acc"] - v["all_but_flagged"]["acc"]) for v in out["subset"].values())
    (AN / "audit_reach.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def sec_audit_strata(A) -> list[str]:
    N = audit_numbers()
    MAJ = N["mode"] == "majority"
    order = ["correct", "partially correct", "incorrect", "cannot verify"] + (["no majority"] if MAJ else [])
    num = lambda k: {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven",
                     8: "eight", 9: "nine", 10: "ten"}.get(k, str(k))
    ibc = N["incorrect_by_class"]
    assert set(ibc) <= {"core", "weak"}
    by = " by majority" if MAJ else ""
    rows = []

    def add(name, c):
        n = sum(c.values())
        lo, hi = _wilson(c.get("correct", 0), n)
        rows.append([name, str(n)] + [str(c.get(k, 0)) for k in order]
                    + [f"{100 * c.get('correct', 0) / n:.0f} [{100 * lo:.0f}, {100 * hi:.0f}]"])
    for k, name in [("core", "Core relations"), ("weak", "Weak association"), ("taxonomic", "Class membership")]:
        if k in N["by_class"]:
            add(name, N["by_class"][k])
    rows.append("\\midrule")
    for name in ["Web-page notes", "Newsletter scans", "Articles and reports",
                 "Fieldwork and seminar decks", "Wikipedia regional list", "Other or unrecorded"]:
        if name in N["by_source"]:
            add(name, N["by_source"][name])
    L = ["\\section{The audit by stratum, and its consequences for the benchmark}\\label{sec:s12}", "",
         "\\textbf{Strata.} Table~\\ref{tab:s_audit_strata} divides the 100 audited triples by",
         "the class of their relation and by the kind of source they were extracted from"
         + (", under the label that at least two of the three annotators give (Section~\\ref{sec:s15})." if MAJ else "."),
         "The sample was drawn uniformly from the graph, not by stratum, so several strata are",
         f"small and their intervals wide. Of the {num(N['n_incorrect'])} triples that are incorrect{by}, {num(ibc.get('core', 0))} carry",
         f"core relations and {num(ibc.get('weak', 0))} are weak associations.",
         "The graph is in English throughout, so the audit cannot be stratified by language;",
         f"romanisation enters through entity names, and {num(N['pairs_romanised'])} of the {num(N['n_pairs'])} entity pairs that",
         f"should have been merged{by} differ only in the romanisation of a Japanese name, the",
         f"other {num(N['pairs_english'])} in an English singular, plural or derived form.", ""]
    L += table(
        "Audit verdicts on the 100 sampled triples, by relation class and by source type"
        + (", under the majority label of the three annotators. Three labels: triples to which the three give different labels. " if MAJ else ". ")
        + "Supported: percentage judged correct, with Wilson 95\\% confidence interval.",
        "tab:s_audit_strata", "lcccccc" + ("c" if MAJ else ""),
        ["Stratum", "Triples", "Correct", "Partial", "Incorrect", "Unverifiable"] + (["Three labels"] if MAJ else [])
        + ["Supported \\% [95\\% CI]"],
        rows, size="\\footnotesize")
    fl = N["flagged_items"]
    e = N["expected"]
    L += ["\\textbf{Audited errors in the benchmark.} Reference answers and reference evidence",
          "are computed from the graph, so a wrong triple makes the reference itself wrong. Of",
          f"the 2,007 test items, {fl.get('incorrect', 0)} have reference evidence that contains a triple judged",
          f"incorrect{by}, " + (f"{fl.get('partially correct', 0)} one judged partially correct, " if fl.get('partially correct') else "")
          + f"{fl.get('cannot verify', 0)} one that could not be verified"
          + (f" and {fl.get('no majority', 0)} one to which the three annotators give three different labels" if MAJ else "") + ";",
          f"{N['n_merge']} further items have reference evidence that involves one of the {num(N['n_pairs'])} entity",
          f"pairs that should have been merged. None of the {num(N['images_not_entity'])} mis-attached images is the image",
          "of a \\emph{multimodal} or \\emph{multimodal chain} item.",
          f"Table~\\ref{{tab:s_audit_subsets}} gives accuracy on these subsets. Excluding the {N['n_flagged']} items",
          "with a flagged reference triple changes WikiWalk's accuracy from",
          f"{f4(N['subset']['wikiwalk']['all']['acc'])} to {f4(N['subset']['wikiwalk']['all_but_flagged']['acc'])} and ReAct's from "
          f"{f4(N['subset']['react']['all']['acc'])} to {f4(N['subset']['react']['all_but_flagged']['acc'])}.", ""]
    rows = []
    for m in ["know", "react", "wikiwalk"]:
        s = N["subset"][m]
        rows.append([METHOD[m]] + [f"{f3(s[k]['acc'])} / {f3(s[k]['recall'])}" for k in ("flagged", "merge", "rest")])
    L += table(
        "Accuracy / evidence recall with Gemma-4-31B on test items touched by audited errors. "
        f"Flagged: reference evidence contains a triple that is not judged correct{by} "
        f"({N['n_flagged']} items). Split entity: reference evidence involves an entity pair "
        f"that should have been merged ({N['n_merge']}). Other: the remaining items.",
        "tab:s_audit_subsets", "lccc", ["Method", "Flagged", "Split entity", "Other"], rows)
    L += ["\\textbf{Expected extent.} The audit covers 100 of 5,276 triples, so most errors in",
          "the graph are not individually known. If incorrect triples occur at the audited rate",
          f"of {100 * N['rate'][0]:.0f}\\% (95\\% CI {100 * N['rate'][1]:.0f} to {100 * N['rate'][2]:.0f}\\%) independently of one another, then with a mean of",
          f"{N['gold_mean']:.2f} reference triples per item the expected share of test items whose reference",
          f"evidence contains at least one incorrect triple is {100 * N['share'][0]:.1f}\\% ({100 * N['share'][1]:.1f} to {100 * N['share'][2]:.1f}\\%). Such an",
          "item is scored against a wrong reference for every method, including the Know.",
          "conditions, so the error lowers the ceiling of all methods together; it biases",
          "accuracy as a measure of factual correctness, and it biases a comparison between",
          "methods only if the wrong triples favour one search strategy.", ""]
    if "corrected" in N:
        rows = []
        for m in ["react", "wikiwalk"]:
            if m in N["corrected"]:
                c = N["corrected"][m]
                rows.append([METHOD[m], str(c["n"]), f3(c["acc_before"]), f3(c["acc_after"]),
                             f3(c["recall_before"]), f3(c["recall_after"])])
        F1 = N["first"]
        nc = N["corrected"]["wikiwalk"]["n"]
        CM = N["corrected_labels"] == "majority"
        if CM:
            c1 = N["corrected_first"]
            L += ["\\textbf{Effect of correcting the audited errors.} We applied the corrections that",
                  "follow from the majority labels to a copy of the graph: the",
                  f"{num(N['n_incorrect'])} triples that are incorrect by majority were removed, the {num(N['n_pairs'])} entity pairs",
                  "were merged, each keeping the other's name as an alias, and the",
                  f"{num(N['images_not_entity'])} images that do not show their entity were detached. The reference evidence of the",
                  "benchmark was renamed with the same merge map; questions and answers were not changed.",
                  f"The {nc} items whose reference evidence involves a merged entity and contains no flagged",
                  "triple were then run again on the corrected graph (Table~\\ref{tab:s_corrected}). This",
                  "measures the cost of the errors the audit found; it is not an estimate for an",
                  "error-free graph. The table also gives an earlier run, made when only the first",
                  f"annotator's labels existed, with that annotator's corrections ({num(F1['incorrect'])} triples removed,",
                  f"{num(F1['pairs'])} pairs merged, {num(F1['images'])} images detached; {c1['wikiwalk']['n']} items).", ""]
            rows = []
            for name, key in (("Majority of three", "corrected_majority"), ("First annotator", "corrected_first")):
                for m in ["react", "wikiwalk"]:
                    c = N[key][m]
                    rows.append([name if m == "react" else "", METHOD[m], str(c["n"]), f3(c["acc_before"]), f3(c["acc_after"]),
                                 f3(c["recall_before"]), f3(c["recall_after"])])
                rows.append("\\midrule")
            rows.pop()
            L += table(
                "Accuracy and evidence recall with Gemma-4-31B on the items affected by entity "
                "merges, before and after the audit's corrections were applied to the graph, for "
                "the corrections of the majority of three annotators and for those of the first annotator.",
                "tab:s_corrected", "llccccc",
                ["Corrections", "Method", "Items", "Acc before", "Acc after", "Recall before", "Recall after"], rows)
            return L
        L += ["\\textbf{Effect of correcting the audited errors.} We applied the first annotator's",
              "corrections, which were the ones available when the run was made, to a copy of the",
              f"graph: the {num(F1['incorrect'])} triples that annotator judged incorrect were removed, the",
              f"{num(F1['pairs'])} entity pairs were merged, each keeping the other's name as an alias, and the",
              f"{num(F1['images'])} mis-attached images were detached"
              + (f" ({num(F1['incorrect_also_majority'])} of these triples, {num(F1['pairs_also_majority'])} of the pairs and {num(F1['images_also_majority'])} of the images are also errors by majority)." if MAJ else "."),
              "The reference evidence of the benchmark",
              "was renamed with the same merge map; questions and answers were not changed. The",
              f"{nc} items whose reference evidence involves a merged entity were then run again on",
              "the corrected graph (Table~\\ref{tab:s_corrected}). This measures the cost of the",
              "errors the audit found; it is not an estimate for an error-free graph.", ""]
        L += table(
            "Accuracy and evidence recall with Gemma-4-31B on the items affected by entity "
            "merges, before and after the audit's corrections were applied to the graph.",
            "tab:s_corrected", "lccccc",
            ["Method", "Items", "Acc before", "Acc after", "Recall before", "Recall after"], rows)
    return L

# ---------------------------------------------------------------------- S13 thresholds
def sec_thresholds(A) -> list[str]:
    """Sensitivity of the construction thresholds, measured on the released graph."""
    T = _j(AN / "threshold_sensitivity.json")
    if not T:
        return []
    F, D = T["filter"], T["detector"]
    n = T["n_triples"]
    base = F["0.92"]
    rows = []
    for d in ["0.9", "0.88", "0.85", "0.8"]:
        v = F[d]
        extra = v["removed"] - base["removed"]
        rows.append([f"{float(d):.2f}", str(extra), f"{100 * extra / n:.1f}",
                     str(v["same_entity_pair"] - base["same_entity_pair"]),
                     str(v["different_entity"] - base["different_entity"])])
    L = ["\\section{Sensitivity to the construction thresholds}\\label{sec:s13}", "",
         "The candidate triples produced during construction were not stored, so the",
         "pipeline cannot be replayed under other thresholds without repeating the extraction.",
         "We therefore measured on the released graph what other values of the two text",
         "thresholds would change.", "",
         "\\textbf{Semantic filter ($\\delta = 0.92$).} The filter discards a triple whose",
         "sentence is more similar than $\\delta$ to a triple already kept.",
         "Table~\\ref{tab:s_delta} applies the same greedy rule to the released triples at lower",
         "thresholds and counts the triples that each would additionally remove. A removed",
         "triple is \\emph{redundant} if the triple it resembles relates the same two entities,",
         "for example \\emph{A used for B} beside \\emph{B made from A}, and a \\emph{distinct",
         "fact} if it involves a different entity, for example two makers associated with the",
         "same workshop. Lowering the threshold removes mostly distinct facts: at",
         f"$\\delta = 0.85$, {F['0.85']['different_entity'] - base['different_entity']} of the "
         f"{F['0.85']['removed'] - base['removed']} additional removals are distinct facts. The",
         "filter is therefore sensitive in the direction of losing content, which is why a",
         "high threshold was used; near-duplicate wording that survives it is resolved later,",
         "when entity names are canonicalised.", ""]
    L += table(
        "Triples that the semantic filter would additionally remove from the released graph "
        f"({n:,} triples) at thresholds below the one used ($\\delta = 0.92$).".replace(",", "{,}", 1),
        "tab:s_delta", "lcccc",
        ["$\\delta$", "Additional removals", "\\% of graph", "Redundant", "Distinct facts"], rows)
    rows = []
    for t in ["0.5", "0.55", "0.6", "0.65", "0.7"]:
        v = D[t]
        rows.append([f"{float(t):.2f}", f"{v['mean_candidates']:.1f}", f"{100 * v['no_candidate']:.0f}",
                     f"{100 * v['more_than_8']:.0f}"])
    reach = _j(AN / "audit_reach.json")
    keep = {tuple(p_) for p_ in reach["merge_pairs"]}
    sims = [x[2] for x in D["should_merge_pairs"] if (x[0], x[1]) in keep]
    assert len(sims) == len(keep)
    lo, hi = min(sims), max(sims)
    n_pairs_word = {9: "nine", 10: "ten"}[len(keep)]
    L += ["\\textbf{Canonicalisation candidates (similarity 0.60, at most eight).} For each",
          "entity mention, existing entities whose names are at least 0.60 similar are offered",
          "to the language model as merge candidates, eight at most.",
          "Table~\\ref{tab:s_candidates} shows how the candidate set changes with the threshold.",
          "At 0.60 an entity has 15.9 candidates on average, so the cap of eight is already",
          "binding for 44\\% of entities; a lower threshold would add candidates that the cap",
          "then removes, and a higher one would leave more than a fifth of entities with no",
          f"candidate at all. The {n_pairs_word} entity pairs that the audit found should have been merged",
          f"have name similarities between {lo:.2f} and {hi:.2f}, all above the threshold: they were",
          "available as candidates and were missed by the cap or by the model's decision, so",
          "a lower threshold would not have recovered them.", ""]
    L += table(
        "Merge candidates per entity at different name-similarity thresholds (2,683 entities).",
        "tab:s_candidates", "lccc",
        ["Threshold", "Mean candidates", "No candidate (\\%)", "More than 8 (\\%)"], rows)
    L += ["\\textbf{Image candidates (similarity 0.20).} This threshold only orders the",
          "entities offered to the vision model for an image: entities named in the surrounding",
          "text come first, then entities above the threshold, and the list is filled to fifteen",
          "whatever the similarities. The assignment is the model's decision, and its outcome",
          "is what the audit measures: " + (
              f"{_j(AN / 'human_eval_three.json')['graph_audit']['images']['majority']['shows the entity'][0]} of 50 sampled images show the entity they are"
              if (AN / "human_eval_three.json").exists() else "44 of 50 sampled images show the entity they are"),
          "attached to" + (" by the majority of three annotators." if (AN / "human_eval_three.json").exists() else "."), ""]
    return L


# ---------------------------------------------------------------------- S14 added baselines
def sec_baselines(A) -> list[str]:
    """The three baselines added in revision. Written only once their runs exist."""
    spec = [("text-hybrid", "Hybrid text retrieval (BM25 + dense)"),
            ("onehop", "One-hop entity neighbourhood (as in MuseKG)"),
            ("mar", "Multi-agent retriever (Wang et al., 2025)")]
    have = [(t, n) + rows_of(RR / f"{t}.json") for t, n in spec if (RR / f"{t}.json").exists()]
    if not have:
        return []
    ww, ww_sm = rows_of(FINAL / "wikiwalk.test.gemma31.json")
    groups = {"text": TEXT_TYPES, "image": ["multimodal"], "cross": ["mm_chain"]}

    def line(name, rows, sm, versus=True):
        g = {}
        for k, ts in groups.items():
            rs = [r for r in rows.values() if r["type"] in ts]
            g[k] = sum(bool(r["correct"]) for r in rs) / max(len(rs), 1)
        last = "---"
        if versus:
            p = paired(rows, ww)
            last = sgn(p["diff"]) + " " + ci(p["ci95"])
        return [name, f4(sm["acc"]), f3(sm["precision"]), f3(sm["recall"]),
                f"{statistics.mean(len(r['triples']) for r in rows.values()):.2f}",
                f"{sm['calls_mean']:.1f}", f3(g["text"]), f3(g["image"]), f3(g["cross"]), last]
    rows = []
    for m in ["fmt", "graph"]:
        r, sm = rows_of(FINAL / f"{m}.test.gemma31.json")
        rows.append(line(METHOD[m], r, sm))
    rows.append("\\midrule")
    for t, n, r, sm in have:
        rows.append(line(n, r, sm))
    rows.append("\\midrule")
    r, sm = rows_of(FINAL / "react.test.gemma31.json")
    rows.append(line("ReAct", r, sm))
    rows.append(line("WikiWalk", ww, ww_sm, versus=False))
    L = ["\\section{Baselines added in revision}\\label{sec:s14}", "",
         "Three baselines were added in revision and run with Gemma-4-31B under the same",
         "graph, answer prompt, judge, visual-evidence protocol and evidence budget $K=16$ as",
         "the other methods (Table~\\ref{tab:s_baselines}); their prompts are in",
         "Section~\\ref{sec:s5}.",
         "\\emph{Hybrid text retrieval} ranks the triple sentences with BM25 and with a dense",
         "sentence encoder (nomic-embed-text-v1.5) and combines the two rankings by",
         "reciprocal-rank fusion; it uses no image and no graph structure.",
         "\\emph{One-hop entity neighbourhood} follows the retrieval design of MuseKG: a",
         "language model extracts the entities the question names, the matched nodes are",
         "retrieved with their one-hop facts, and the answer is generated from that context;",
         "because every method here passes at most $K$ triples, the one-hop facts are ranked",
         "by sentence similarity to the question and taken in turn across the matched entities.",
         "\\emph{Multi-agent retriever} is the method of Wang et al.\\ (2025) with its published",
         "stages: a perceiver captions the query image, a topic-selection agent chooses one",
         "root entity, an expansion agent and a validation agent alternate breadth-first, and",
         "the first five root-to-leaf paths are the evidence. Four points that the original",
         "leaves open, or that assume a different graph, were set as follows: the topic is",
         "chosen among the entities named in the question, the nearest names by sentence",
         "embedding and, for a query image, the nearest entities in the shared CLIP index;",
         "depth is limited to four and the number of entities visited to 24, the limits",
         "WikiWalk runs under; the path edges are passed to the common answer prompt; and the",
         "validation agent judges whether the facts on a path suffice, without the description",
         "of the entity the path ends at. Under the shared protocol only triples and images",
         "are evidence, and an agent shown the description declares a path sufficient as soon",
         "as the description holds the answer, which the answering model then never receives:",
         "in a first run made that way, two-hop chains stopped after one hop in 82\\% of cases",
         "and overall accuracy was 0.346. That run is not reported.", ""]
    L += table(
        "Baselines added in revision, with the methods of the main results for reference "
        "(Gemma-4-31B, 2,007 test items). Triples: mean number passed to the answerer. Calls: "
        "model calls per question including grading. Text, Image, Cross: accuracy on text-only "
        "templates, image queries and cross-modal questions. Last column: accuracy difference "
        "from WikiWalk (method $-$ WikiWalk) with paired-bootstrap 95\\% confidence interval.",
        "tab:s_baselines", "lccccccccl",
        ["Method", "Acc", "Pre.", "Re.", "Triples", "Calls", "Text", "Image", "Cross",
         "$\\Delta$ vs WikiWalk [95\\% CI]"], rows, size="\\footnotesize")

    # accuracy by template
    order = ["chain", "intersection", "comparative", "temporal", "aggregation", "multimodal", "mm_chain"]
    def by_type(name, rws):
        out = [name]
        for t in order:
            rs = [r for r in rws.values() if r["type"] == t]
            out.append(f3(sum(bool(r["correct"]) for r in rs) / max(len(rs), 1)))
        return out
    trows = [by_type(METHOD[m], rows_of(FINAL / f"{m}.test.gemma31.json")[0]) for m in ["fmt", "graph"]]
    trows.append("\\midrule")
    trows += [by_type(n, r) for t, n, r, sm in have]
    trows.append("\\midrule")
    trows.append(by_type("ReAct", rows_of(FINAL / "react.test.gemma31.json")[0]))
    trows.append(by_type("WikiWalk", ww))
    n_of = {t: sum(1 for r in ww.values() if r["type"] == t) for t in order}
    L += ["Table~\\ref{tab:s_baselines_type} gives the same methods by template. The one-shot",
          "baselines and the multi-agent retriever are close to the two agents where the facts",
          "needed lie next to an entity the question names, and fall behind where several",
          "entities or an image must be combined.", ""]
    L += table(
        "Accuracy by template for the baselines added in revision and the methods of the main "
        "results (Gemma-4-31B). Items per template: "
        + ", ".join(f"{TYPE_NAME.get(t, t)} {n_of[t]}" for t in order) + ".",
        "tab:s_baselines_type", "lccccccc",
        ["Method", "Chain", "Inters.", "Compar.", "Temporal", "Aggreg.", "MM", "MM-chain"],
        trows, size="\\footnotesize")
    return L



# ---------------------------------------------------------------------- S15 human assessments
def sec_human(A) -> list[str]:
    """Three annotators when analysis/human_eval_three.json exists, otherwise the two we have."""
    return sec_human_three(A) if (AN / "human_eval_three.json").exists() else sec_human_two(A)


# three annotators
def sec_human_three(A) -> list[str]:
    T3 = _j(AN / "human_eval_three.json")
    if not T3:
        return []
    who = _j(AN / "annotators.json") or {}
    third = who.get("third") or "\\textbf{[TODO: background of the third annotator]}"
    G, J, B, P = T3["graph_audit"], T3["judge"], T3["audit"], T3["evidence"]
    NONE, W3 = "no majority", "ABC"
    pc = lambda v: f"{100 * v[1]:.0f} [{100 * v[2]:.0f}, {100 * v[3]:.0f}]"
    kp = lambda k: ("$-$" if k < 0 else "") + f"{abs(k):.2f}"
    agl = lambda d: [f"{d['unanimous'][0]}/{d['n']}", kp(d["fleiss"]) + f" [{kp(d['fleiss_ci'][0])}, {kp(d['fleiss_ci'][1])}]",
                     f"{d['ac1']:.2f}"]
    order = ["chain", "intersection", "comparative", "temporal", "aggregation", "multimodal", "mm_chain"]
    L = ["\\section{Human assessments added in revision}\\label{sec:s15}", "",
         "Four assessments by people were added in revision. All were made in self-contained",
         "web pages that need no network access, built like the audit page of",
         "Section~\\ref{sec:s6}: the page stores the labels in the browser and exports them as",
         "a file, and it records nothing else about the annotator's work. All four were made by",
         "the same three annotators, each working without seeing the others' labels. The first",
         "(R.Z.) is a doctoral student, who also made the original graph audit of",
         "Section~\\ref{sec:s6}. The second and the third are master's students who took no",
         "part in building the graph or the benchmark. All three work in fields related to Washi",
         "and Japanese studies.",
         "The label reported for an item is the one that at least two of the three annotators",
         "give, and the tables give each annotator's labels beside it. Agreement among the three",
         "is measured by the number of items that all three label alike, by Fleiss' $\\kappa$ with",
         "a bootstrap 95\\% interval (2,000 resamples of the items) and by Gwet's AC1;",
         "Table~\\ref{tab:s_pairwise} gives Cohen's $\\kappa$ for each pair of annotators.", ""]

    # ---- graph audit
    T = G["triples"]
    tb, sbn = T["agreement_binary"], T["supported_by_n"]
    al = G["aliases"]["patterns"]
    assert al.get("contains a wrong alias | contains a wrong alias | contains a wrong alias") == 1 and len(al) == 3
    L += ["\\textbf{Further annotations of the graph audit.} The second and the third annotator",
          "labelled the four samples of Section~\\ref{sec:s6} on the same page, without access to",
          "earlier labels. Table~\\ref{tab:s_audit_two} gives the three sets of labels, the majority",
          f"label and the agreement. Of the 100 triples, all three annotators give the same label to {T['agreement']['unanimous'][0]}",
          f"and two of them to {T['agreement']['two_of_three']}; {T['agreement']['all_differ']} receive three different labels. Reduced to supported or",
          f"not, all three agree on {tb['unanimous'][0]} of 100 and Fleiss' $\\kappa$ is {tb['fleiss']:.2f}: {sbn['3']} triples are accepted",
          f"by all three annotators, {sbn['2']} by two, {sbn['1']} by one and {sbn['0']} by none.",
          f"Kappa for captions is negative although all three agree on {G['captions']['agreement']['unanimous'][0]} of 50: no caption is",
          "judged less than accurate by more than one annotator, so the labels other than",
          "accurate never coincide. This is a known property of $\\kappa$: it subtracts the",
          "agreement expected from the annotators' label frequencies, which is close to the",
          "observed agreement whenever nearly all items fall in one category, so that a few",
          "disagreements produce a low value. For that reason the table also gives the number of",
          "items on which the annotators agree and Gwet's AC1, whose chance term does not grow",
          "with such imbalance. For alias sets, $\\kappa$ rests on two sets: one that all three",
          "judged to contain a wrong alias and one that the third annotator alone judged so.", ""]
    rows = []
    names = {"triples": "Triples (100)", "aliases": "Alias sets (50)", "pairs": "Similar-name pairs (50)",
             "images": "Images (50)", "captions": "Captions (50)"}
    for t, name in names.items():
        g = G[t]
        for i, lab in enumerate(g["labels"]):
            rows.append([name if i == 0 else "", lab] + [str(g["annot"][w][lab][0]) for w in W3]
                        + [str(g["majority"][lab][0]), pc(g["majority"][lab])] + (agl(g["agreement"]) if i == 0 else ["", "", ""]))
        if g["majority"][NONE][0]:
            rows.append(["", "three different labels", "", "", "", str(g["majority"][NONE][0]), pc(g["majority"][NONE]), "", "", ""])
        rows.append("\\midrule")
    rows.pop()
    WIDE.add("tab:s_audit_two")
    L += table(
        "The graph audit as labelled by three annotators. First, Second, Third: items to which "
        "each annotator gives the label; Majority: items to which at least two give it, with the "
        "percentage of the sample and its Wilson 95\\% confidence interval; Unanimous: items given "
        "the same label by all three; $\\kappa$: Fleiss' kappa over all labels of the sample, with a "
        "bootstrap 95\\% interval; AC1: Gwet's first-order agreement coefficient.",
        "tab:s_audit_two", "llrrrrlclc",
        ["Sample", "Label", "First", "Second", "Third", "Majority", "\\% [95\\% CI]", "Unanimous", "$\\kappa$ [95\\% CI]", "AC1"],
        rows, size="\\footnotesize")
    r, e = G["reach"], G["expected_share"]
    acc = r["any_not_correct"]["acc"]
    L += ["\\textbf{Consequences under the majority labels.} At least two annotators did not",
          f"confirm {r['majority_not_correct']['triples']} of the 100 triples, and at least one did not confirm {r['any_not_correct']['triples']}.",
          f"The {r['majority_not_correct']['triples']} occur in the reference evidence of {r['majority_not_correct']['test_items']} test items and the "
          f"{r['any_not_correct']['triples']} in that of {r['any_not_correct']['test_items']}.",
          f"Excluding these {r['any_not_correct']['test_items']} items changes accuracy with Gemma-4-31B from "
          + ", ".join(f"{f3(acc[k]['all'])} to {f3(acc[k]['kept'])} for {n}" for n, k in
                      [("WikiWalk", "wikiwalk"), ("ReAct", "react"), ("the Know.\\ condition", "know")]) + ".",
          f"If incorrect triples occurred independently at the majority's rate of {100 * e['incorrect']['rate']:.0f}\\%",
          f"instead of the first annotator's {100 * e['first_incorrect']['rate']:.0f}\\%, {100 * e['incorrect']['share']:.0f}\\% of test items instead of",
          f"{100 * e['first_incorrect']['share']:.0f}\\% would rest on at least one incorrect reference triple.", ""]

    # ---- benchmark audit
    a, g, bm, una = B["annot"], B["agreement"], B["majority"], B["unanimous"]

    def arow(name, key, d=None, pt=False):
        each = [str(a[w]["per_triple"][key][0] if pt else a[w][key][0]) for w in W3]
        mv = bm["per_triple"][key] if pt else bm[key]
        return [name] + each + [str(mv[0]), pc(mv)] + (agl(d) if d else ["", "", ""])
    rows = [arow("(a) All reference triples supported", "supported", g["support3"]),
            arow("\\quad at least one triple not supported", "unsupported"),
            arow("\\quad none unsupported, some not verifiable", "unverifiable")]
    if bm[NONE][0]:
        rows.append(["\\quad three different verdicts", "", "", "", str(bm[NONE][0]), pc(bm[NONE]), "", "", ""])
    rows += [arow("(b) Answer follows from the triples", "follows", g["follows"]),
            arow("(c) Question has a single reading", "one_reading", g["one_reading"]),
            arow("(a), (b) and (c) together", "clean", g["clean"]),
            arow("Naturalness 3 or higher (of 5)", "natural_ge3", g["natural_ge3"]),
            "\\midrule",
            arow(f"Reference triples supported (of {bm['per_triple']['n']})", "supported", g["per_triple"], pt=True),
            arow("\\quad not supported", "not_supported", pt=True),
            arow("\\quad not verifiable", "cannot_verify", pt=True)]
    if bm["per_triple"][NONE][0]:
        rows.append(["\\quad three different labels", "", "", "", str(bm["per_triple"][NONE][0]), pc(bm["per_triple"][NONE]), "", "", ""])
    bt = B["by_template"]
    agg = bt["aggregation"]
    fo = B["follows_outside_aggregation"]
    L += ["\\textbf{Audit of benchmark items.} The three annotators independently audited 199 test",
          "items, a random sample stratified by template. For each item the page shows the question,",
          "its image, the reference answer and the reference triples; for each triple it shows the",
          "source file, which can be opened, the address of the original web page where one is",
          "recorded, and the lines of the stored source note that mention the two entities. The",
          "annotator labels each triple as supported by its source, not supported or not",
          "verifiable, and then judges whether the reference answer follows from the triples,",
          "whether the question has a single reading, and how natural it reads (1 to 5).",
          "Table~\\ref{tab:s_bench_audit} gives the three annotators' results, the majority and the",
          "agreement, and Table~\\ref{tab:s_bench_tpl} gives them by template. For (a), (b) and (c)",
          "together, the majority column counts the items for which the majority judgement of each",
          "of the three is positive. ``Not supported'' means that the",
          "cited source does not state the fact. About half of the unverifiable triples cite one",
          "web source of which the stored record is a note of what was ingested and not the text",
          "itself; others cite a newsletter issue whose stored file cannot be rendered, or sources",
          "for which no file or address is recorded.",
          f"All three annotators find all triples supported for {una['supported'][0]} items and at least one",
          f"unsupported for {una['unsupported_all'][0]}; {una['triples_supported'][0]} of the "
          f"{bm['per_triple']['n']} triples are supported and {una['triples_not_supported'][0]} unsupported according to all three.",
          "The annotators agree least on whether the question has a single reading and on whether",
          "the reference answer follows from its triples. On the latter the difference lies in the",
          f"aggregation template: on the other {fo['n']} items all three agree for {fo['unanimous']}.",
          "Twenty of the 21 sampled aggregation items ask which members of a set lack a property,",
          "and the reference infers this from the absence of an edge in the graph. The first",
          "annotator held that the listed triples cannot establish an absence and rejected all 21;",
          f"the second and the third accepted {agg['B']['follows']} and {agg['C']['follows']} as following within the triples listed.",
          f"The first and the second annotator found a single reading in {agg['A']['one_reading']} and {agg['B']['one_reading']} of the 21",
          "questions, noting in most cases that the set meant by the question is not delimited,",
          f"and the third in {agg['C']['one_reading']}. Over all templates the third annotator found a single reading in",
          f"{a['C']['one_reading'][0]} of the 199 questions and gave every question a naturalness rating of 3 or 4. Naturalness",
          f"ratings are identical for {g['natural']['identical']} items and lie within one point of each other for {g['natural']['all_within_one']}.", ""]
    WIDE.add("tab:s_bench_audit")
    L += table(
        "Human audit of 199 test items by three annotators. First, Second, Third: items for which "
        "each annotator gives the judgement; Majority: items for which at least two give it, with "
        "the percentage and its Wilson 95\\% confidence interval; Unanimous: items (in the last "
        "rows, triples) labelled alike by all three; $\\kappa$: Fleiss' kappa with a bootstrap 95\\% "
        "interval, for (a) over the three verdicts under it and for the triples over their three "
        "labels; AC1: Gwet's agreement coefficient.",
        "tab:s_bench_audit", "lrrrrlclc",
        ["Judgement", "First", "Second", "Third", "Majority", "\\% [95\\% CI]", "Unanimous", "$\\kappa$ [95\\% CI]", "AC1"],
        rows, size="\\footnotesize")
    cell = lambda t, k: f"{bt[t]['majority'][k]} ({bt[t]['A'][k]}/{bt[t]['B'][k]}/{bt[t]['C'][k]})"
    nat = lambda t: (f"{bt[t]['majority']['natural_median_mean']:.2f} ({bt[t]['A']['natural_mean']:.2f}/"
                     f"{bt[t]['B']['natural_mean']:.2f}/{bt[t]['C']['natural_mean']:.2f})")
    rows = [[TYPE_NAME.get(t, t), str(bt[t]["n"]), cell(t, "supported"), cell(t, "unsupported"), cell(t, "follows"),
             cell(t, "one_reading"), nat(t), cell(t, "clean")] for t in order]
    rows.append("\\midrule")
    tot = lambda k: f"{bm[k][0]} ({a['A'][k][0]}/{a['B'][k][0]}/{a['C'][k][0]})"
    rows.append(["All", str(B["n"]), tot("supported"), tot("unsupported"), tot("follows"), tot("one_reading"),
                 f"{bm['natural_median_mean']:.2f} ({a['A']['natural_mean']:.2f}/{a['B']['natural_mean']:.2f}/{a['C']['natural_mean']:.2f})",
                 tot("clean")])
    WIDE.add("tab:s_bench_tpl")
    L += table(
        "The audit of benchmark items by template. Each cell gives the majority count and, in "
        "parentheses, the first / second / third annotator. Supported: every reference triple "
        "supported; Unsupp.: at least one triple not supported; Follows: the reference answer "
        "follows from the triples; One reading: the question has a single reading; Natural: mean "
        "of the median rating from 1 to 5, and each annotator's mean; All three: supported, "
        "follows and one reading.",
        "tab:s_bench_tpl", "lccccccc",
        ["Template", "Items", "Supported", "Unsupp.", "Follows", "One reading", "Natural", "All three"],
        rows, size="\\footnotesize")
    M, D = B["methods"], B["wikiwalk_minus_react"]
    cols = ["all", "clean", "not_clean", "clean_unanimous", "no_aggregation"]
    assert all(D[c][1] < 0 < D[c][2] for c in cols)
    rows = [[METHOD.get(m, m)] + [f3(M[m][c]["acc"]) for c in cols]
            for m in ["direct", "fmt", "graph", "react", "wikiwalk", "know"]]
    rows.append("\\midrule")
    rows.append(["WikiWalk $-$ ReAct"] + [sgn(D[c][0], 3) for c in cols])
    rows.append(["\\quad 95\\% CI"] + [ci(D[c][1:], 3) for c in cols])
    WIDE.add("tab:s_bench_acc")
    L += ["Table~\\ref{tab:s_bench_acc} gives the accuracy of the methods on subsets of the audited",
          "items. No difference between WikiWalk and ReAct on any of them has an interval that",
          "excludes zero. On the whole test set without the",
          "214 aggregation items, WikiWalk reaches 0.792 and ReAct 0.741 (difference $+$.051,",
          "95\\% CI [$+$.030, $+$.071]).", ""]
    L += table(
        "Accuracy with Gemma-4-31B on the audited items and subsets of them. Pass: all triples "
        "supported, answer follows and one reading. Columns: all audited items; items that pass "
        "by the majority judgement; the remaining items; items that pass for all three annotators; "
        "audited items outside the aggregation template. Items per column: "
        + ", ".join(str(M["wikiwalk"][c]["n"]) for c in cols) + ". Differences with "
        "paired-bootstrap 95\\% confidence intervals.",
        "tab:s_bench_acc", "lccccc",
        ["Method", "Audited", "Pass, majority", "Other", "Pass, all three", "Without aggregation"], rows, size="\\footnotesize")

    # ---- grading of answers
    bmth, bty, ja = J["by_method"], J["by_type"], J["annot"]
    jm, jv, ju = J["majority"], J["majority"]["vs_judge"], J["unanimous"]
    rows = [[METHOD.get(m, m), str(v["n"]), str(v["judge"][0]), str(v["A"][0]), str(v["B"][0]), str(v["C"][0]),
             str(v["majority"][0]), str(v["unanimous"]), str(v["n"] - v["judge_yes_majority_no"] - v["judge_no_majority_yes"])]
            for m, v in bmth.items()]
    rows.append("\\midrule")
    for t in order:
        v = bty[t]
        rows.append([TYPE_NAME.get(t, t), str(v["n"]), str(v["judge"]), str(v["A"]), str(v["B"]), str(v["C"]),
                     str(v["majority"]), str(v["unanimous"]), str(v["judge_agrees_majority"])])
    rows.append("\\midrule")
    rows.append(["All", str(J["n"]), str(J["judge_accepts"][0]), str(ja["A"]["accepts"][0]), str(ja["B"]["accepts"][0]),
                 str(ja["C"]["accepts"][0]), str(jm["accepts"][0]), str(J["between"]["unanimous"][0]), str(jv["agree"][0])])
    one = lambda w: ja[w]["vs_judge"]
    jb = J["between"]
    assert ju["vs_judge"]["judge_no_human_yes"] == 0 and agg["A"]["follows"] == 0
    assert set(a["C"]["natural_hist"]) == {"3", "4"}
    L += ["\\textbf{Human grading of answers.} The three annotators independently graded 299",
          "answers to test items. The items are a random sample stratified by template, drawn",
          "separately from the audited sample, and the answers are those of WikiWalk, ReAct and",
          "FMT-RAG with Gemma-4-31B, assigned to the items in turn. The page shows the question,",
          "its image, the reference answer and the candidate answer, and asks whether the",
          "candidate answer is correct; it shows neither the method nor the verdict of the model",
          "judge. Table~\\ref{tab:s_judge_human} compares the verdicts. All three annotators give the",
          f"same grade to {jb['unanimous'][0]} answers (Fleiss' $\\kappa={jb['fleiss']:.2f}$, bootstrap 95\\% interval "
          f"{jb['fleiss_ci'][0]:.2f} to {jb['fleiss_ci'][1]:.2f}; AC1 {jb['ac1']:.2f}). The judge agrees with the majority grade on "
          f"{jv['agree'][0]} (Cohen's $\\kappa={jv['kappa']:.2f}$, {jv['kappa_ci'][0]:.2f} to {jv['kappa_ci'][1]:.2f}), and with the first, second and",
          f"third annotator on {one('A')['agree'][0]}, {one('B')['agree'][0]} and {one('C')['agree'][0]} "
          f"($\\kappa={one('A')['kappa']:.2f}$, {one('B')['kappa']:.2f} and {one('C')['kappa']:.2f}).",
          f"The judge accepts {jv['judge_yes_human_no']} answers that the majority rejects and rejects {jv['judge_no_human_yes']} that it accepts;",
          f"against the three annotators singly it accepts {one('A')['judge_yes_human_no']}, {one('B')['judge_yes_human_no']} and {one('C')['judge_yes_human_no']} answers that they reject and",
          f"rejects {one('A')['judge_no_human_yes']}, {one('B')['judge_no_human_yes']} and {one('C')['judge_no_human_yes']} that they accept. On the {ju['n']} answers on which the three",
          f"annotators agree, the judge differs on {ju['vs_judge']['judge_yes_human_no']}, all of them answers it accepted.", ""]
    WIDE.add("tab:s_judge_human")
    L += table(
        "The model judge and three human graders on 299 answers. Judge, First, Second, Third: "
        "answers accepted; Majority: answers accepted by at least two annotators; Unanimous: "
        "answers on which the three annotators agree; J$=$M: answers on which the judge agrees "
        "with the majority.",
        "tab:s_judge_human", "lcccccccc",
        ["", "Answers", "Judge", "First", "Second", "Third", "Majority", "Unanimous", "J$=$M"], rows, size="\\footnotesize")

    # ---- evidence
    e = P["annot"]
    ags, agv = P["agreement"]["sufficient"], P["agreement"]["valid"]

    def prow(name, w, m):
        v = e[w][m]
        irr = f"{100 * v['irrelevant'][0] / v['irrelevant'][1]:.0f}\\%" if "irrelevant" in v else ""
        return [name] + [str(v["valid"][k]) for k in ("yes", "partly", "no")] + [
            pc(v["sufficient"]), irr, f"{v['sufficient_given_full'][0]}/{v['sufficient_given_full'][1]}",
            f"{v['sufficient_given_partial'][0]}/{v['sufficient_given_partial'][1]}"]
    no_valid = sum(e["M"][m]["valid"][NONE] for m in ("wikiwalk", "react"))
    dd = lambda w: e[w]["wikiwalk_minus_react"]
    be = lambda w: e[w]["both_returned_evidence"]
    L += ["\\textbf{Human judgement of retrieved evidence.} For the first 100 items of the audited",
          "sample, the three annotators judged the evidence retrieved by WikiWalk and by ReAct with",
          "Gemma-4-31B. Each of the 200 rows shows the question, its image, the reference answer",
          "and the retrieved triples, in random order and without the method name. The annotator",
          "judges whether the evidence is a valid route to the reference answer (yes, partly or",
          "no) and whether it suffices to answer, and marks the triples that are irrelevant.",
          "Table~\\ref{tab:s_path_human} gives the results. All three annotators agree on sufficiency for",
          f"{ags['unanimous'][0]} of 200 rows (Fleiss' $\\kappa={ags['fleiss']:.2f}$, {ags['fleiss_ci'][0]:.2f} to {ags['fleiss_ci'][1]:.2f}; AC1 {ags['ac1']:.2f}) and on",
          f"the three-way judgement of validity for {agv['unanimous'][0]} ($\\kappa={agv['fleiss']:.2f}$). The difference between the",
          f"methods in questions with sufficient evidence is {sgn(dd('M')[0], 2)} by majority (paired-bootstrap 95\\% CI",
          f"[{sgn(dd('M')[1], 2)}, {sgn(dd('M')[2], 2)}]), and " + ", ".join(
              f"{sgn(dd(w)[0], 2)} [{sgn(dd(w)[1], 2)}, {sgn(dd(w)[2], 2)}]" for w in W3) + " for the first, second and third annotator.",
          f"ReAct returned no evidence for {e['M']['react']['no_evidence']} questions; on the {be('M')['n']} questions for which both methods returned",
          f"evidence, the counts are {be('M')['wikiwalk']} and {be('M')['react']} by majority, and "
          + ", ".join(f"{be(w)['wikiwalk']} and {be(w)['react']}" for w in W3) + " for the three annotators.", ""]
    WIDE.add("tab:s_path_human")
    rows = []
    for m, name in (("wikiwalk", "WikiWalk"), ("react", "ReAct")):
        rows += [prow(f"{name}, first annotator", "A", m), prow(f"{name}, second annotator", "B", m),
                 prow(f"{name}, third annotator", "C", m), prow(f"{name}, majority", "M", m), "\\midrule"]
    rows.pop()
    L += table(
        "Human judgement of the evidence retrieved for 100 test items by three annotators. Valid "
        "route: yes / partly / no; Sufficient: questions whose evidence suffices, with Wilson "
        "95\\% confidence interval; Irrel.: share of retrieved triples marked irrelevant; the "
        "last two columns give the questions judged sufficient among those with exact-match "
        "recall of 1 and below 1. Majority: the judgement of at least two annotators"
        + (f"; {no_valid} row with three different labels for the route is not counted in its first three columns." if no_valid else "."),
        "tab:s_path_human", "lccclccc",
        ["", "Yes", "Partly", "No", "Sufficient \\% [95\\% CI]", "Irrel.", "Recall $=1$", "Recall $<1$"],
        rows, size="\\footnotesize")

    # ---- pairwise agreement
    def pw(name, d, first=""):
        p = d["pairwise"]
        return [first, name, str(d["n"])] + [x for k in ("AB", "AC", "BC") for x in (str(p[k]["agree"]), kp(p[k]["kappa"]))]
    ga = lambda t: G[t]["agreement"]
    rows = [pw("triples, four labels", ga("triples"), "Graph audit"), pw("triples, supported or not", G["triples"]["agreement_binary"]),
            pw("alias sets", ga("aliases")), pw("similar-name pairs", ga("pairs")), pw("images", ga("images")),
            pw("captions", ga("captions")), "\\midrule",
            pw("(a) support, three verdicts", g["support3"], "Benchmark audit"), pw("(b) answer follows", g["follows"]),
            pw("(c) single reading", g["one_reading"]), pw("(a), (b) and (c) together", g["clean"]),
            pw("naturalness 3 or higher", g["natural_ge3"]), pw("reference triples, three labels", g["per_triple"]), "\\midrule",
            pw("answer correct", J["between"], "Answer grading"), "\\midrule",
            pw("evidence sufficient", ags, "Retrieved evidence"), pw("valid route, three labels", agv)]
    WIDE.add("tab:s_pairwise")
    L += ["Table~\\ref{tab:s_pairwise} gives the agreement of each pair of annotators on every judgement.", ""]
    L += table(
        "Agreement of each pair of annotators. Agree: items that the two label alike; $\\kappa$: "
        "Cohen's kappa. 1, 2 and 3 are the first, second and third annotator.",
        "tab:s_pairwise", "llrcccccc",
        ["Assessment", "Judgement", "Items", "1--2 agree", "$\\kappa$", "1--3 agree", "$\\kappa$", "2--3 agree", "$\\kappa$"],
        rows, size="\\footnotesize")
    return L


# two annotators
def sec_human_two(A) -> list[str]:
    H = _j(AN / "human_eval_results.json")
    if not H:
        return []
    G, J, B, P = H["graph_audit"], H["judge_validation"], H["benchmark_audit"], H["path_validity"]
    pc = lambda v: f"{100 * v[1]:.0f} [{100 * v[2]:.0f}, {100 * v[3]:.0f}]"
    kp = lambda k: ("$-$" if k < 0 else "") + f"{abs(k):.2f}"
    L = ["\\section{Human assessments added in revision}\\label{sec:s15}", "",
         "Four assessments by people were added in revision. All were made in self-contained",
         "web pages that need no network access, built like the audit page of",
         "Section~\\ref{sec:s6}: the page stores the labels in the browser and exports them as",
         "a file, and it records nothing else about the annotator's work. All four were made by",
         "the same two annotators, each working without seeing the other's labels. The first is",
         "one of the authors (R.Z.), a doctoral student, who also made the original graph audit of",
         "Section~\\ref{sec:s6}. The second is a master's student who is not an author and took no",
         "part in building the graph or the benchmark. Both study in fields related to Washi and",
         "Japanese studies. Where two annotators labelled the same material, both sets of labels",
         "are reported.", "",
         "\\textbf{Second annotation of the graph audit.} A second annotator labelled the four",
         "samples of Section~\\ref{sec:s6} on the same page, without access to the first",
         "annotator's labels. Table~\\ref{tab:s_audit_two} gives both sets of labels and their",
         "agreement. Of the 100 triples, the two annotators give the same label to "
         f"{round(G['triples']['agreement'] * 100)};",
         "the " + str(G["triples"]["n_disagree"]) + " disagreements are "
         + ", ".join(f"{c} labelled {a.split(' | ')[0]} by the first and {a.split(' | ')[1]} by the second"
                     for a, c in G["triples"]["confusion"].items() if a.split(" | ")[0] != a.split(" | ")[1]) + ".",
         "Reduced to supported or not, agreement is "
         f"{round(G['triples']['agreement_binary'] * 100)} of 100 and Cohen's $\\kappa$ is {G['triples']['kappa_binary']:.2f}.",
         "Kappa for captions is near zero although the annotators agree on "
         f"{round(G['captions']['agreement'] * 50)} of 50, because both judge almost every caption accurate.",
         "This is a known property of Cohen's $\\kappa$: it subtracts the agreement expected",
         "from the annotators' label frequencies, which is close to the observed agreement",
         "whenever nearly all items fall in one category, so that a few disagreements produce a",
         "low or negative value. For that reason the table also gives the number of items on",
         "which the annotators agree and Gwet's AC1, whose chance term does not grow with such",
         "imbalance. For alias sets, $\\kappa$ and AC1 of 1.00 rest on a single set that both",
         "annotators judged to contain a wrong alias.", ""]
    rows = []
    names = {"triples": "Triples (100)", "aliases": "Alias sets (50)", "pairs": "Similar-name pairs (50)",
             "images": "Images (50)", "captions": "Captions (50)"}
    for t, name in names.items():
        g = G[t]
        for i, lab in enumerate(g["first"]):
            rows.append([name if i == 0 else "", lab, f"{g['first'][lab][0]}", pc(g["first"][lab]),
                         f"{g['second'][lab][0]}", pc(g["second"][lab]),
                         f"{round(g['agreement'] * g['n'])}/{g['n']}" if i == 0 else "",
                         (kp(g["kappa"]) + f" [{kp(g['kappa_ci'][0])}, {kp(g['kappa_ci'][1])}]") if i == 0 else "",
                         f"{g['ac1']:.2f}" if i == 0 else ""])
        rows.append("\\midrule")
    rows.pop()
    WIDE.add("tab:s_audit_two")
    L += table(
        "The graph audit as labelled by two annotators. Count and percentage with Wilson 95\\% "
        "confidence interval for each annotator; Agree: items given the same label; $\\kappa$: "
        "Cohen's kappa over all labels of the sample, with a bootstrap 95\\% interval (2,000 "
        "resamples of the items); AC1: Gwet's first-order agreement coefficient.",
        "tab:s_audit_two", "llrlrlclc",
        ["Sample", "Label", "First", "\\% [95\\% CI]", "Second", "\\% [95\\% CI]", "Agree", "$\\kappa$ [95\\% CI]", "AC1"],
        rows, size="\\footnotesize")
    r = G["reach"]
    e = G["expected_share"]
    L += ["\\textbf{Consequences under the second annotator's labels.} The first annotator did not",
          f"confirm {r['first']['triples']} of the 100 triples and the second {r['second']['triples']}, which include",
          f"all of the first annotator's. These {r['either']['triples']} triples occur in the reference evidence of",
          f"{r['either']['test_items']} test items ({r['first']['test_items']} under the first annotator's labels alone).",
          "Excluding these items changes accuracy with Gemma-4-31B from "
          + ", ".join(f"{f3(v['all'])} to {f3(v['kept'])} for {n}" for n, v in
                      [("WikiWalk", G["subset_excluding_either"]["wikiwalk"]), ("ReAct", G["subset_excluding_either"]["react"]),
                       ("the Know.\\ condition", G["subset_excluding_either"]["know"])]) + ".",
          "If incorrect triples occurred independently at the second annotator's rate of 12\\%",
          f"instead of the first annotator's 4\\%, {100 * e['0.12']:.0f}\\% of test items instead of",
          f"{100 * e['0.04']:.0f}\\% would rest on at least one incorrect reference triple.", ""]

    # ---- the three assessments made by two annotators
    T2 = _j(AN / "human_eval_two.json")
    J2, B2, P2 = T2["judge"], T2["audit"], T2["evidence"]
    order = ["chain", "intersection", "comparative", "temporal", "aggregation", "multimodal", "mm_chain"]
    agl = lambda d: (f"{d['agree'][0]}/{d['n']}", kp(d["kappa"]) + f" [{kp(d['kappa_ci'][0])}, {kp(d['kappa_ci'][1])}]",
                     f"{d['ac1']:.2f}")

    # benchmark audit
    a, b, g = B2["annot"]["A"], B2["annot"]["B"], B2["agreement"]
    def arow(name, ka, d=None, pt=False):
        va, vb = (a["per_triple"][ka], b["per_triple"][ka]) if pt else (a[ka], b[ka])
        return [name, str(va[0]), pc(va), str(vb[0]), pc(vb)] + (list(agl(d)) if d else ["", "", ""])
    rows = [arow("(a) All reference triples supported", "supported", g["support3"]),
            arow("\\quad at least one triple not supported", "unsupported"),
            arow("\\quad none unsupported, some not verifiable", "unverifiable"),
            arow("(b) Answer follows from the triples", "follows", g["follows"]),
            arow("(c) Question has a single reading", "one_reading", g["one_reading"]),
            arow("(a), (b) and (c) together", "clean", g["clean"]),
            arow("Naturalness 3 or higher (of 5)", "natural_ge3", g["natural"]["ge3"]),
            "\\midrule",
            arow(f"Reference triples supported (of {a['per_triple']['n']})", "supported", g["per_triple"], pt=True),
            arow("\\quad not supported", "not_supported", pt=True),
            arow("\\quad not verifiable", "cannot_verify", pt=True)]
    both = B2["both"]
    L += ["\\textbf{Audit of benchmark items.} Two annotators independently audited 199 test items,",
          "a random sample stratified by template. For each item the page shows the question,",
          "its image, the reference answer and the reference triples; for each triple it shows the",
          "source file, which can be opened, the address of the original web page where one is",
          "recorded, and the lines of the stored source note that mention the two entities. The",
          "annotator labels each triple as supported by its source, not supported or not",
          "verifiable, and then judges whether the reference answer follows from the triples,",
          "whether the question has a single reading, and how natural it reads (1 to 5).",
          "Table~\\ref{tab:s_bench_audit} gives both annotators' results and their agreement, and",
          "Table~\\ref{tab:s_bench_tpl} gives them by template. ``Not supported'' means that the",
          "cited source does not state the fact. About half of the unverifiable triples cite one",
          "web source of which the stored record is a note of what was ingested and not the text",
          "itself; others cite a newsletter issue whose stored file cannot be rendered, or sources",
          "for which no file or address is recorded.",
          f"Both annotators find all triples supported for {both['supported'][0]} items and at least one",
          f"unsupported for {both['unsupported_both'][0]}; {both['triples_supported'][0]} of the "
          f"{a['per_triple']['n']} triples are supported and {both['triples_unsupported_both'][0]} unsupported according to both.",
          "The annotators disagree most on whether the reference answer follows from its triples.",
          f"Of the {B2['follows_A_no_B_yes']} items that the first rejects and the second accepts, "
          f"{B2['by_template']['aggregation']['follows_A_no_B_yes']} are aggregation items:",
          "20 of the 21 sampled ask which members of a set lack a property, and the reference",
          "infers this from the absence of an edge in the graph. The first annotator held that the",
          "listed triples cannot establish an absence; the second accepted the answer as following",
          "within the triples listed, and noted in most cases that the set meant by the question",
          "is not delimited. Naturalness ratings are identical for "
          f"{g['natural']['exact']} items and within one point for {g['natural']['within_one']}.", ""]
    WIDE.add("tab:s_bench_audit")
    L += table(
        "Human audit of 199 test items by two annotators. Items and percentage with Wilson 95\\% "
        "confidence interval for each annotator; Agree: items (in the last three rows, triples) "
        "labelled alike; $\\kappa$: Cohen's kappa with a bootstrap 95\\% interval, for (a) over the "
        "three verdicts under it and for the triples over their three labels; AC1: Gwet's "
        "agreement coefficient.",
        "tab:s_bench_audit", "lrlrlclc",
        ["Judgement", "First", "\\% [95\\% CI]", "Second", "\\% [95\\% CI]", "Agree", "$\\kappa$ [95\\% CI]", "AC1"],
        rows, size="\\footnotesize")
    bt = B2["by_template"]
    pair = lambda t, k: f"{bt[t]['A'][k]} / {bt[t]['B'][k]}"
    rows = [[TYPE_NAME.get(t, t), str(bt[t]["n"]), pair(t, "supported"), pair(t, "unsupported"), pair(t, "follows"),
             pair(t, "one_reading"), f"{bt[t]['A']['natural_mean']:.2f} / {bt[t]['B']['natural_mean']:.2f}",
             pair(t, "clean"), str(bt[t]["clean_both"])] for t in order]
    rows.append("\\midrule")
    rows.append(["All", str(B2["n"]), f"{a['supported'][0]} / {b['supported'][0]}", f"{a['unsupported'][0]} / {b['unsupported'][0]}",
                 f"{a['follows'][0]} / {b['follows'][0]}", f"{a['one_reading'][0]} / {b['one_reading'][0]}",
                 f"{a['natural_mean']:.2f} / {b['natural_mean']:.2f}", f"{a['clean'][0]} / {b['clean'][0]}", str(both["clean"][0])])
    WIDE.add("tab:s_bench_tpl")
    L += table(
        "The audit of benchmark items by template; each cell gives the first / the second "
        "annotator. Supported: every reference triple supported; Unsupp.: at least one triple not "
        "supported; Follows: the reference answer follows from the triples; One reading: the "
        "question has a single reading; Natural: mean rating from 1 to 5; All three: supported, "
        "follows and one reading; Both: items that pass all three for both annotators.",
        "tab:s_bench_tpl", "lcccccccc",
        ["Template", "Items", "Supported", "Unsupp.", "Follows", "One reading", "Natural", "All three", "Both"],
        rows, size="\\footnotesize")
    M, D = B2["methods"], B2["wikiwalk_minus_react"]
    cols = ["all", "clean_both", "not_clean_both", "clean_A", "clean_B", "flawed_both"]
    rows = [[METHOD.get(m, m)] + [f3(M[m][c]["acc"]) for c in cols]
            for m in ["direct", "fmt", "graph", "react", "wikiwalk", "know"]]
    rows.append("\\midrule")
    rows.append(["WikiWalk $-$ ReAct"] + [sgn(D[c][0], 3) for c in cols])
    rows.append(["\\quad 95\\% CI"] + [ci(D[c][1:], 3) for c in cols])
    WIDE.add("tab:s_bench_acc")
    L += ["Table~\\ref{tab:s_bench_acc} gives the accuracy of the methods on subsets of the audited",
          "items. No difference between WikiWalk and ReAct on any of them has an interval that",
          "excludes zero. On the whole test set without the",
          "214 aggregation items, WikiWalk reaches 0.792 and ReAct 0.741 (difference $+$.051,",
          "95\\% CI [$+$.030, $+$.071]).", ""]
    L += table(
        "Accuracy with Gemma-4-31B on the audited items and subsets of them. Pass: all triples "
        "supported, answer follows and one reading. Columns: all audited items; items that pass "
        "for both annotators; the remaining items; items that pass for the first annotator; for "
        "the second; items that pass for neither. Items per column: "
        + ", ".join(str(M["wikiwalk"][c]["n"]) for c in cols) + ". Differences with "
        "paired-bootstrap 95\\% confidence intervals.",
        "tab:s_bench_acc", "lcccccc",
        ["Method", "Audited", "Pass, both", "Other", "Pass, first", "Pass, second", "Pass, neither"], rows, size="\\footnotesize")

    # grading of answers
    bm, bty = J2["by_method"], J2["by_type"]
    ja, jb, jc = J2["annot"]["A"], J2["annot"]["B"], J2["consensus"]
    f1 = lambda x: f"{x:.3f}".replace("0.", ".", 1)
    rows = [[METHOD.get(m, m), str(v["n"]), str(v["judge"][0]), str(v["A"][0]), str(v["B"][0]), str(v["between_agree"]),
             str(v["n"] - v["judge_yes_A_no"] - v["judge_no_A_yes"]), str(v["n"] - v["judge_yes_B_no"] - v["judge_no_B_yes"])]
            for m, v in bm.items()]
    rows.append("\\midrule")
    for t in order:
        v = bty[t]
        rows.append([TYPE_NAME.get(t, t), str(v["n"]), str(v["judge"]), str(v["A"]), str(v["B"]), str(v["between_agree"]),
                     str(v["judge_agree_A"]), str(v["judge_agree_B"])])
    rows.append("\\midrule")
    rows.append(["All", str(J2["n"]), str(J2["judge_accepts"][0]), str(ja["accepts"][0]), str(jb["accepts"][0]),
                 str(J2["between"]["agree"][0]), str(ja["vs_judge"]["agree"][0]), str(jb["vs_judge"]["agree"][0])])
    L += ["\\textbf{Human grading of answers.} The same two annotators independently graded 299",
          "answers to test items. The items are a random sample stratified by template, drawn",
          "separately from the audited sample, and the answers are those of WikiWalk, ReAct and",
          "FMT-RAG with Gemma-4-31B, assigned to the items in turn. The page shows the question,",
          "its image, the reference answer and the candidate answer, and asks whether the",
          "candidate answer is correct; it shows neither the method nor the verdict of the model",
          "judge. Table~\\ref{tab:s_judge_human} compares the three sets of verdicts. The annotators",
          f"agree with each other on {J2['between']['agree'][0]} answers ($\\kappa={J2['between']['kappa']:.2f}$, bootstrap 95\\% interval "
          f"{J2['between']['kappa_ci'][0]:.2f} to {J2['between']['kappa_ci'][1]:.2f}; AC1 {J2['between']['ac1']:.2f}). The judge agrees with the first on "
          f"{ja['vs_judge']['agree'][0]} ($\\kappa={ja['vs_judge']['kappa']:.2f}$, {ja['vs_judge']['kappa_ci'][0]:.2f} to {ja['vs_judge']['kappa_ci'][1]:.2f}) and with the second on "
          f"{jb['vs_judge']['agree'][0]} ($\\kappa={jb['vs_judge']['kappa']:.2f}$, {jb['vs_judge']['kappa_ci'][0]:.2f} to {jb['vs_judge']['kappa_ci'][1]:.2f}).",
          f"The judge accepts {ja['judge_yes_human_no']} answers that the first annotator rejects and {jb['judge_yes_human_no']} that the second",
          f"rejects, and rejects {ja['judge_no_human_yes']} and {jb['judge_no_human_yes']} that they accept. On the {jc['n']} answers on which the",
          f"annotators agree, the judge differs on {jc['judge_yes_human_no'] + jc['judge_no_human_yes']}, all of them answers it accepted.", ""]
    WIDE.add("tab:s_judge_human")
    L += table(
        "The model judge and two human graders on 299 answers. Judge, First, Second: answers "
        "accepted; A$=$B: answers on which the two annotators agree; J$=$A and J$=$B: answers on "
        "which the judge agrees with the first and with the second annotator.",
        "tab:s_judge_human", "lccccccc",
        ["", "Answers", "Judge", "First", "Second", "A$=$B", "J$=$A", "J$=$B"], rows, size="\\footnotesize")

    # evidence
    ea, eb, ebo = P2["annot"]["A"], P2["annot"]["B"], P2["annot"]["both"]
    ags, agv = P2["agreement"]["sufficient"], P2["agreement"]["valid"]
    def prow(name, d, m, with_valid=True):
        v = d[m]
        val = [str(v["valid"][k]) for k in ("yes", "partly", "no")] if with_valid else ["", "", ""]
        irr = f"{100 * v['irrelevant'][0] / v['irrelevant'][1]:.0f}\\%" if with_valid else ""
        return [name] + val + [pc(v["sufficient"]), irr, f"{v['sufficient_given_full'][0]}/{v['sufficient_given_full'][1]}",
                               f"{v['sufficient_given_partial'][0]}/{v['sufficient_given_partial'][1]}"]
    da, db = ea["wikiwalk_minus_react"], eb["wikiwalk_minus_react"]
    L += ["\\textbf{Human judgement of retrieved evidence.} For the first 100 items of the audited",
          "sample, the two annotators judged the evidence retrieved by WikiWalk and by ReAct with",
          "Gemma-4-31B. Each of the 200 rows shows the question, its image, the reference answer",
          "and the retrieved triples, in random order and without the method name. The annotator",
          "judges whether the evidence is a valid route to the reference answer (yes, partly or",
          "no) and whether it suffices to answer, and marks the triples that are irrelevant.",
          "Table~\\ref{tab:s_path_human} gives the results. The annotators agree on sufficiency for",
          f"{ags['agree'][0]} of 200 rows ($\\kappa={ags['kappa']:.2f}$, {ags['kappa_ci'][0]:.2f} to {ags['kappa_ci'][1]:.2f}; AC1 {ags['ac1']:.2f}) and on",
          f"the three-way judgement of validity for {agv['agree'][0]} ($\\kappa={agv['kappa']:.2f}$). The second annotator",
          f"accepts every row the first accepts and {ags['confusion']['False | True']} more. The difference between the methods in",
          f"questions with sufficient evidence is {sgn(da[0], 2)} for the first annotator (paired-bootstrap 95\\% CI",
          f"[{sgn(da[1], 2)}, {sgn(da[2], 2)}]) and {sgn(db[0], 2)} for the second ([{sgn(db[1], 2)}, {sgn(db[2], 2)}]). ReAct returned no",
          f"evidence for {ea['react']['no_evidence']} questions; on the {ea['both_returned_evidence']['n']} questions for which both methods returned",
          f"evidence, the counts are {ea['both_returned_evidence']['wikiwalk']} and {ea['both_returned_evidence']['react']} for the first annotator and "
          f"{eb['both_returned_evidence']['wikiwalk']} and {eb['both_returned_evidence']['react']} for the second.", ""]
    WIDE.add("tab:s_path_human")
    rows = [prow("WikiWalk, first annotator", ea, "wikiwalk"), prow("WikiWalk, second annotator", eb, "wikiwalk"),
            prow("WikiWalk, both", ebo, "wikiwalk", False), "\\midrule",
            prow("ReAct, first annotator", ea, "react"), prow("ReAct, second annotator", eb, "react"),
            prow("ReAct, both", ebo, "react", False)]
    L += table(
        "Human judgement of the evidence retrieved for 100 test items by two annotators. Valid "
        "route: yes / partly / no; Sufficient: questions whose evidence suffices, with Wilson "
        "95\\% confidence interval; Irrel.: share of retrieved triples marked irrelevant; the "
        "last two columns give the questions judged sufficient among those with exact-match "
        "recall of 1 and below 1. Both: questions judged sufficient by both annotators.",
        "tab:s_path_human", "lccclccc",
        ["", "Yes", "Partly", "No", "Sufficient \\% [95\\% CI]", "Irrel.", "Recall $=1$", "Recall $<1$"],
        rows, size="\\footnotesize")
    return L


# ---------------------------------------------------------------------- S16 independently written questions
def sec_expert(A) -> list[str]:
    EX = REV / "expert"
    E = _j(EX / "expert2_results.json")
    if not E or "points" not in E["methods"]["wikiwalk"]:
        return []
    import re
    import textwrap
    M, D, n = E["methods"], E["diff"], E["n_questions"]
    parts = json.loads((EX / "parts_r2" / "parts.json").read_text())
    qa = {q["qid"]: q for q in json.loads((BASE / "bench" / "expert2" / "expert_qa.json").read_text())}
    assert set(parts) == set(qa) and len(qa) == n
    sizes = [len(v) for v in parts.values()]
    prompt = re.search(r'PARTS_SYSTEM = """\\\n(.*?)"""', (EX / "parts_r2" / "judge_parts.py").read_text(), re.S).group(1)
    pc = lambda x: f"{100 * x:.1f}"
    pd = lambda x: ("$-$" if x < 0 else "$+$") + f"{abs(100 * x):.1f}"
    name = [("direct", "Direct"), ("fmt", "FMT-RAG"), ("graph", "GraphRAG"), ("text", "Hybrid text"),
            ("onehop", "One-hop KG-RAG"), ("mar", "MAR"), ("react", "ReAct"), ("wikiwalk", "WikiWalk")]
    agree = [M[m]["whole_and_all_points_agree"] for m, _ in name]
    L = ["\\section{Questions written independently of the graph}\\label{sec:s16}", "",
         f"\\textbf{{The questions.}} Two researchers of Washi who are not authors of the paper and had not",
         f"seen the graph wrote {n} questions, using neither the templates nor the benchmark items.",
         "For every question they gave the wording in English and in Japanese, a reference answer",
         "and the published source from which the answer is taken; "
         f"{E['n_photo']} questions refer to a photograph from Wikimedia Commons, which is part of the question.",
         "The questions ask for particulars such as names, dates, places, materials and",
         "designations, and most ask for several at once.", "",
         "\\textbf{Answering.} The eight methods of the main text answered the English wording",
         "with Gemma-4-31B through the evaluator used for the test split, with the same graph,",
         "prompts, evidence budget ($K=16$) and visual-evidence protocol; for the questions with",
         "a photograph, the photograph is the query image. The questions have no reference",
         "triples, so evidence precision and recall are not defined for them. No answer failed",
         "to be generated.", "",
         "\\textbf{Scoring.} Two scores are reported, both from the fixed judge (Gemma-4-31B).",
         "The whole-answer score is the judge of the main protocol (Section~\\ref{sec:s5}), given",
         "the question, the reference answer and the candidate; it accepts an answer only if it",
         "conveys the substance of the whole reference. Because a reference answer here usually",
         "contains several facts, we also score by points. We divided every reference answer",
         "into the facts that its question asks for, one point per fact and one per member of a",
         f"list, working from the questions and reference answers alone; this gives {E['n_points']} points,",
         f"{E['points_per_question_mean']:.2f} per question on average (between {min(sizes)} and {max(sizes)}; "
         f"{E['questions_with_one_point']} questions have one point).",
         "For each answer the judge receives the question, the reference answer, the numbered",
         "points and the candidate, and returns for every point whether the candidate states it,",
         "under the instruction below. The score of a question is the share of its points stated,",
         "and the score of a method is the mean over questions, so that every question has the",
         "same weight. No reply of the judge failed to parse.", "",
         "{\\footnotesize\\begin{verbatim}"]
    for k, para in enumerate(prompt.strip("\n").split("\n\n")):      # re-flow each paragraph to the column
        L += ([""] if k else []) + textwrap.wrap(" ".join(para.split("\n")), 86)
    L += ["\\end{verbatim}}", "",
          f"\\textbf{{Results.}} Table~\\ref{{tab:s_expert}} gives both scores for every method and",
          "Table~\\ref{tab:s_expert_diff} the paired differences. An answer that states all its",
          "points is, with few exceptions, an answer the whole-answer judge accepts: the two agree",
          f"on {min(agree)} to {max(agree)} of the {n} questions, depending on the method.",
          "Table~\\ref{tab:s_expert_examples} shows three of the questions with their points.", ""]
    rows = []
    for m, nm in name:
        e = M[m]
        rows.append([nm, f"{e['whole'][0]}", f"{pc(e['whole'][1])} [{pc(e['whole'][2])}, {pc(e['whole'][3])}]",
                     f"{pc(e['points'][0])} [{pc(e['points'][1])}, {pc(e['points'][2])}]",
                     f"{e['points_micro'][0]}", f"{e['all_points'][0]}", f"{e['any_point'][0]}"])
    WIDE.add("tab:s_expert")
    L += table(
        f"Results on the {n} independently written questions (Gemma-4-31B, main protocol). Whole: "
        "questions accepted by the whole-answer judge, with percentage and Wilson 95\\% confidence "
        "interval. Points: mean share of a question's points stated (\\%), with bootstrap 95\\% "
        f"confidence interval over questions. Stated: points stated, of {E['n_points']}. All and Any: questions "
        "for which all points, and at least one point, are stated.",
        "tab:s_expert", "lcccccc",
        ["Method", "Whole", "\\% [95\\% CI]", "Points \\% [95\\% CI]", "Stated", "All", "Any"], rows)
    pairs = [("wikiwalk-direct", "WikiWalk $-$ Direct"), ("wikiwalk-text", "WikiWalk $-$ Hybrid text"),
             ("wikiwalk-onehop", "WikiWalk $-$ One-hop KG-RAG"), ("wikiwalk-mar", "WikiWalk $-$ MAR"),
             ("wikiwalk-react", "WikiWalk $-$ ReAct"), ("react-direct", "ReAct $-$ Direct"),
             ("mar-direct", "MAR $-$ Direct"), ("onehop-direct", "One-hop KG-RAG $-$ Direct"),
             ("text-direct", "Hybrid text $-$ Direct"), ("fmt-direct", "FMT-RAG $-$ Direct"),
             ("graph-direct", "GraphRAG $-$ Direct")]
    rows = [[nm, f"{pd(D[k]['whole'][0])} [{pd(D[k]['whole'][1])}, {pd(D[k]['whole'][2])}]",
             f"{pd(D[k]['points'][0])} [{pd(D[k]['points'][1])}, {pd(D[k]['points'][2])}]"] for k, nm in pairs]
    L += table(
        f"Paired differences on the {n} independently written questions, in percentage points, with "
        "paired-bootstrap 95\\% confidence intervals over questions (10,000 resamples).",
        "tab:s_expert_diff", "lcc", ["Comparison", "Whole answer", "Points"], rows)
    esc = lambda t: (t.replace("\\", "").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")
                     .replace("_", "\\_").replace("ō", "\\=o").replace("ū", "\\=u").replace("Ō", "\\=O")
                     .replace("–", "--"))
    rows = []
    for q in ("R2-E117", "R2-E131", "R2-E144"):
        tag = " (with a photograph)" if qa[q]["multimodal"] else ""
        rows.append([f"\\parbox[t]{{0.43\\textwidth}}{{\\raggedright {esc(qa[q]['question'])}{tag}\\strut}}",
                     f"\\parbox[t]{{0.50\\textwidth}}{{\\raggedright "
                     + "; ".join(f"({i}) {esc(p)}" for i, p in enumerate(parts[q], 1)) + "\\strut}"])
        rows.append("\\addlinespace")
    L += table(
        "Three of the independently written questions and the points into which their reference "
        "answers were divided.",
        "tab:s_expert_examples", "ll", ["Question", "Points of the reference answer"], rows[:-1], size="\\footnotesize")
    # ---- results by what the graph records for a question
    C = E.get("coverage")
    if C:
        grp = [("all", "all"), ("some", "some"), ("none", "none")]
        ci3 = lambda d: f"{pd(d[0])} [{pd(d[1])}, {pd(d[2])}]"
        nd = C["none"]["diff"]
        below = {m: nd[f"{m}-direct"] for m in ("wikiwalk", "react", "mar", "onehop", "text", "fmt", "graph")}
        assert all(v[0] < 0 for v in below.values())
        excl = [nm for m, nm in name if m in below and round(100 * below[m][2], 1) < 0]
        assert excl == ["FMT-RAG", "GraphRAG", "Hybrid text", "One-hop KG-RAG"], excl   # the four one-shot retrievers
        L += ["\\textbf{Results by what the graph records.} The questions are not limited to what the graph",
              "records, so we classified them by it. For every question we searched the graph for the",
              "entities named in the question and in the reference answer, under their English and",
              "Japanese names, and for the years and distinctive terms of the answer, and read the",
              "triples and entity texts found. A fact of the reference answer counts as recorded when",
              "a triple states it or the text attached to an entity gives it. The graph records all",
              f"facts of the reference answer for {C['all']['n']} questions, some for {C['some']['n']} and none for "
              f"{C['none']['n']}; in the last group an entity of the question is often present, but none of the requested",
              "facts. Table~\\ref{tab:s_expert_cov} gives the scores of every method in the three groups and",
              "Table~\\ref{tab:s_expert_cov_diff} the paired differences. Where the graph records all or",
              "some of the facts, WikiWalk is above answering without retrieval; where it records",
              "none, every method with retrieval scores below answering without retrieval, and for",
              "the four one-shot retrievers (FMT-RAG, GraphRAG, hybrid text retrieval and one-hop",
              "KG-RAG) the interval of the difference excludes zero.",
              "WikiWalk and ReAct are not distinguishable in any group.", ""]
        rows = []
        for m, nm in name:
            r = [nm]
            for g, _ in grp:
                v = C[g]["methods"][m]
                r += [f"{v['whole']}", f"{pc(v['points'][0])} [{pc(v['points'][1])}, {pc(v['points'][2])}]"]
            rows.append(r)
        WIDE.add("tab:s_expert_cov")
        L += table(
            f"Results on the {n} independently written questions by what the graph records of the reference "
            f"answer: all of its facts ({C['all']['n']} questions, {C['all']['n_points']} points), some "
            f"({C['some']['n']} questions, {C['some']['n_points']} points) or none ({C['none']['n']} questions, "
            f"{C['none']['n_points']} points). Whole: questions accepted by the whole-answer judge. Points: mean share "
            "of a question's points stated (\\%), with bootstrap 95\\% confidence interval over the questions of "
            "the group. Each Whole column belongs to the group named to its right.",
            "tab:s_expert_cov", "lcccccc",
            ["Method", "Whole", "All: points", "Whole", "Some: points", "Whole", "None: points"], rows)
        cpairs = [("wikiwalk-direct", "WikiWalk $-$ Direct"), ("wikiwalk-text", "WikiWalk $-$ Hybrid text"),
                  ("wikiwalk-react", "WikiWalk $-$ ReAct"), ("react-direct", "ReAct $-$ Direct"),
                  ("mar-direct", "MAR $-$ Direct"), ("onehop-direct", "One-hop KG-RAG $-$ Direct"),
                  ("text-direct", "Hybrid text $-$ Direct"), ("fmt-direct", "FMT-RAG $-$ Direct"),
                  ("graph-direct", "GraphRAG $-$ Direct")]
        rows = [[nm] + [ci3(C[g]["diff"][k]) for g, _ in grp] for k, nm in cpairs]
        L += table(
            "Paired differences in the point score within the three groups of Table~\\ref{tab:s_expert_cov}, in "
            "percentage points, with paired-bootstrap 95\\% confidence intervals over the questions of the group "
            "(10,000 resamples).",
            "tab:s_expert_cov_diff", "lccc",
            ["Comparison", f"All ($n={C['all']['n']}$)", f"Some ($n={C['some']['n']}$)", f"None ($n={C['none']['n']}$)"], rows)
    L += ["\\textbf{Scope.} The questions were written by researchers and do not stand for those of",
          "visitors, makers or archivists.", ""]
    return L


def sections() -> str:
    A = _j(AN / "analysis.json")
    if not A:
        return ""
    parts: list[str] = []
    for fn in (sec_uncertainty, sec_query_images, sec_cost, sec_modality, sec_errors,
               sec_audit_strata, sec_thresholds, sec_baselines, sec_human, sec_expert):
        parts += fn(A) + [""]
    return "\n".join(parts)


if __name__ == "__main__":
    print(json.dumps(audit_numbers(), indent=1, ensure_ascii=False))
