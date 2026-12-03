"""
app.py
Streamlit web application for the Marwari POS Tagger.

Run
---
    streamlit run app.py
"""

import json
import os
from pathlib import Path
from typing import List, Tuple

import streamlit as st

os.environ["STREAMLIT_SERVER_HEADLESS"]            = "true"
os.environ["STREAMLIT_SERVER_ENABLE_CORS"]         = "false"
os.environ["STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION"] = "false"

st.set_page_config(
    page_title="Marwari POS Tagger",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Tag metadata  (BIS tagset — same as Dhundhari)
# ─────────────────────────────────────────────────────────────────────────────

TAG_INFO = {
    "NN":   ("Noun",                        "#4C9BE8"),
    "NNP":  ("Proper Noun",                 "#2E6DB4"),
    "PRP":  ("Personal Pronoun",            "#E87D4C"),
    "PRF":  ("Reflexive Pronoun",           "#D4693A"),
    "PRQ":  ("Question Pronoun",            "#C05526"),
    "VM":   ("Main Verb",                   "#5CB85C"),
    "VAUX": ("Auxiliary Verb",              "#3D8B3D"),
    "JJ":   ("Adjective",                   "#9B59B6"),
    "RB":   ("Adverb",                      "#7D3C98"),
    "RDF":  ("Default Adverb",              "#6C3483"),
    "PSP":  ("Postposition",                "#E8C34C"),
    "NST":  ("Noun — Spatial/Temporal",     "#C9A227"),
    "QTC":  ("Cardinal Number",             "#1ABC9C"),
    "QTF":  ("Quantifier",                  "#16A085"),
    "QTO":  ("Ordinal Number",              "#0E8070"),
    "CCD":  ("Coordinating Conjunction",    "#E74C3C"),
    "CCS":  ("Subordinating Conjunction",   "#C0392B"),
    "P":    ("Particle",                    "#E8834C"),
    "RPD":  ("Default Particle",            "#D4703A"),
    "DMD":  ("Deictic Demonstrative",       "#27AE60"),
    "DMI":  ("Indefinite Demonstrative",    "#1E8449"),
    "DMR":  ("Relative Demonstrative",      "#196F3D"),
    "DMQ":  ("Question Demonstrative",      "#145A32"),
    "NEG":  ("Negation",                    "#E84C4C"),
    "PUNC": ("Punctuation",                 "#95A5A6"),
    "SYM":  ("Symbol",                      "#7F8C8D"),
    "INTF": ("Intensifier",                 "#F39C12"),
    "ECH":  ("Echo Word",                   "#D68910"),
    "PP":   ("Postpositional Phrase",       "#A93226"),
    "PRC":  ("Correlative Conjunction",     "#884EA0"),
    "PRI":  ("Interjectional Noun Phrase",  "#76448A"),
}

SAMPLE_SENTENCES = [
    "म्हारो देश राजस्थान छै ।",
    "मारवाड़ में घणो पाणी नीं पड़ै ।",
    "राजस्थान री भाषा मारवाड़ी छै ।",
    "घर में सगळा ठीक छा ।",
    "थे क्यां जावो छो ।",
]


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading MuRIL + CRF model for Marwari …")
def load_tagger():
    try:
        from infer import MarwariTagger
        from config import PHASE2_CKPT
        if not Path(PHASE2_CKPT).exists():
            return None, f"Checkpoint not found: {PHASE2_CKPT}"
        return MarwariTagger(PHASE2_CKPT), None
    except Exception as e:
        return None, str(e)


# ─────────────────────────────────────────────────────────────────────────────
# Rendering helpers
# ─────────────────────────────────────────────────────────────────────────────

def render_tagged_html(tagged: List[Tuple[str, str]]) -> str:
    parts = []
    for word, tag in tagged:
        _, color = TAG_INFO.get(tag, ("Unknown", "#888888"))
        label, _ = TAG_INFO.get(tag, (tag, "#888888"))
        span = (
            f'<span title="{tag}: {label}" style="'
            f'display:inline-block;margin:3px 4px;padding:4px 8px;'
            f'background:{color}22;border:1.5px solid {color};'
            f'border-radius:6px;font-size:16px;cursor:default;">'
            f'<span style="font-weight:600;color:#1a1a1a">{word}</span>'
            f'<sub style="font-size:10px;color:{color};margin-left:3px;font-weight:600">{tag}</sub>'
            f'</span>'
        )
        parts.append(span)
    return '<div style="line-height:2.8;padding:8px 0">' + " ".join(parts) + "</div>"


def render_table(tagged):
    import pandas as pd
    rows = [{"Word": w, "POS Tag": t,
             "Description": TAG_INFO.get(t, ("Unknown",))[0]} for w, t in tagged]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def tag_distribution_chart(tagged):
    from collections import Counter
    import pandas as pd
    counts = Counter(t for _, t in tagged)
    df     = pd.DataFrame([{"Tag": t, "Count": c} for t, c in
                            sorted(counts.items(), key=lambda x: -x[1])])
    st.bar_chart(df.set_index("Tag")["Count"])


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar():
    st.sidebar.title("🏷️ Marwari POS Tagger")
    st.sidebar.caption("MuRIL + CRF | BIS Tagset | 31 tags")
    st.sidebar.divider()
    page = st.sidebar.radio(
        "Go to",
        ["🔤 Tag a Sentence", "📂 Tag a File", "📊 Model Evaluation", "📖 Tag Legend"],
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    st.sidebar.subheader("Model")
    from config import PHASE2_CKPT, MODEL_NAME
    if Path(PHASE2_CKPT).exists():
        st.sidebar.success("✅ Checkpoint loaded")
    else:
        st.sidebar.error("❌ No checkpoint\nRun `python train.py` first.")
    st.sidebar.caption(f"Base model: `{MODEL_NAME}`")
    return page


# ─────────────────────────────────────────────────────────────────────────────
# Pages
# ─────────────────────────────────────────────────────────────────────────────

def page_tag_sentence(tagger):
    st.title("🔤 Tag a Marwari Sentence")
    st.caption("Type or paste a Marwari sentence. Hover over any word to see the full tag name.")

    col1, col2 = st.columns([3, 1])
    with col2:
        sample = st.selectbox("Load a sample:", ["— choose —"] + SAMPLE_SENTENCES)
    with col1:
        sentence = st.text_area(
            "Enter Marwari sentence",
            value="" if sample == "— choose —" else sample,
            height=80,
            placeholder="e.g.  म्हारो देश राजस्थान छै ।",
            label_visibility="collapsed",
        )

    view_mode = st.radio("Display mode", ["Coloured tokens", "Table"],
                         horizontal=True, label_visibility="collapsed")

    if st.button("Tag ▶", type="primary"):
        if not sentence.strip():
            st.warning("Please enter a sentence.")
            return
        if tagger is None:
            st.error("Model not loaded. Run `python train.py` first.")
            return
        with st.spinner("Tagging …"):
            tagged = tagger.tag(sentence.strip())
        st.divider()
        if view_mode == "Coloured tokens":
            st.markdown(render_tagged_html(tagged), unsafe_allow_html=True)
        else:
            render_table(tagged)
        st.divider()
        st.subheader("Tag distribution")
        tag_distribution_chart(tagged)
        raw = " ".join(f"{w}|{t}" for w, t in tagged)
        st.download_button("⬇ Download tagged output", data=raw,
                           file_name="marwari_tagged.txt", mime="text/plain")


def page_tag_file(tagger):
    st.title("📂 Tag a File")
    st.caption("Upload a plain-text file (one Marwari sentence per line). Download the tagged output.")
    uploaded = st.file_uploader("Choose a .txt file", type=["txt"])
    if uploaded is not None:
        content = uploaded.read().decode("utf-8")
        lines   = [l.strip() for l in content.splitlines() if l.strip()]
        st.info(f"File contains **{len(lines)}** sentences.")
        if st.button("Tag all sentences ▶", type="primary"):
            if tagger is None:
                st.error("Model not loaded.")
                return
            progress  = st.progress(0, text="Tagging …")
            out_lines = []
            for i, line in enumerate(lines):
                tagged = tagger.tag(line)
                out_lines.append(" ".join(f"{w}|{t}" for w, t in tagged))
                progress.progress((i + 1) / len(lines), text=f"Tagging … {i+1}/{len(lines)}")
            progress.empty()
            output = "\n".join(out_lines)
            st.success(f"✅ Tagged {len(out_lines)} sentences.")
            st.text_area("Preview (first 10 lines)", "\n".join(out_lines[:10]), height=200)
            st.download_button("⬇ Download tagged file", data=output,
                               file_name="marwari_tagged_output.txt", mime="text/plain")


def page_evaluation():
    st.title("📊 Model Evaluation")
    from config import OUTPUT_DIR, CV_FOLDS
    cv_path   = Path(OUTPUT_DIR) / "marwari_cv_results.json"
    eval_path = Path(OUTPUT_DIR) / "marwari_eval_report.json"

    if cv_path.exists():
        st.subheader(f"{CV_FOLDS}-Fold Cross-Validation Results")
        data = json.loads(cv_path.read_text(encoding="utf-8"))
        col1, col2, col3 = st.columns(3)
        col1.metric("Weighted F1", f"{data['weighted_f1']['mean']:.4f}",
                    f"± {data['weighted_f1']['std']:.4f}")
        col2.metric("Macro F1",    f"{data['macro_f1']['mean']:.4f}",
                    f"± {data['macro_f1']['std']:.4f}")
        col3.metric("Accuracy",    f"{data['accuracy']['mean']:.4f}",
                    f"± {data['accuracy']['std']:.4f}")
        st.divider()
        import pandas as pd
        fold_df = pd.DataFrame(data["folds"])
        st.subheader("Per-fold scores")
        st.dataframe(fold_df, use_container_width=True, hide_index=True)
        st.bar_chart(fold_df.set_index("fold")[["weighted_f1", "macro_f1", "accuracy"]])

    elif eval_path.exists():
        st.subheader("Evaluation Report (hold-out set)")
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        col1, col2, col3 = st.columns(3)
        col1.metric("Weighted F1", f"{data['weighted_f1']:.4f}")
        col2.metric("Macro F1",    f"{data['macro_f1']:.4f}")
        col3.metric("Accuracy",    f"{data['accuracy']:.4f}")
        if "per_tag" in data:
            st.divider()
            import pandas as pd
            rows = [{"Tag": t, **v} for t, v in data["per_tag"].items()]
            df   = pd.DataFrame(rows).sort_values("support", ascending=False)
            st.subheader("Per-tag metrics")
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.bar_chart(df.set_index("Tag")["f1"])
    else:
        st.info(
            "No evaluation results yet.\n\n"
            "Run:\n```\npython evaluate.py\npython evaluate.py --cv\n```"
        )


def page_tag_legend():
    st.title("📖 Tag Legend")
    st.caption("BIS POS tagset — identical for Hindi, Marwari, and Dhundhari.")
    import pandas as pd
    rows = [{"Tag": tag, "Description": desc} for tag, (desc, _) in TAG_INFO.items()]
    try:
        from config import GOLD_FILE
        from data_utils import parse_tagged_file
        from collections import Counter
        sents  = parse_tagged_file(GOLD_FILE)
        counts = Counter(t for sent in sents for _, t in sent)
        for row in rows:
            row["Count in gold"] = counts.get(row["Tag"], 0)
        df = pd.DataFrame(rows).sort_values("Count in gold", ascending=False)
    except Exception:
        df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.divider()
    st.subheader("Colour key")
    cols = st.columns(4)
    for i, (tag, (desc, color)) in enumerate(TAG_INFO.items()):
        with cols[i % 4]:
            st.markdown(
                f'<span style="display:inline-block;padding:3px 10px;'
                f'background:{color}22;border:1.5px solid {color};'
                f'border-radius:5px;font-size:13px;font-weight:600;color:#111">'
                f'{tag}</span> {desc}',
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────────────────────────
# APP ENTRY
# ─────────────────────────────────────────────────────────────────────────────

def main():
    page           = render_sidebar()
    tagger, err    = load_tagger()

    if page == "🔤 Tag a Sentence":
        page_tag_sentence(tagger)
    elif page == "📂 Tag a File":
        page_tag_file(tagger)
    elif page == "📊 Model Evaluation":
        page_evaluation()
    elif page == "📖 Tag Legend":
        page_tag_legend()


if __name__ == "__main__":
    main()
