# marwari-part-of-speech-tagger
Marwari POS tagger built on MuRIL + CRF. Transfers Hindi annotations to Marwari via positional tag projection, then fine-tunes on gold data. BIS tag set (31 tags). Includes training, evaluation, batch tagging, and a Streamlit demo.

Marwari POS Tagger is a part-of-speech tagging system for the Marwari language, built on Google's MuRIL (Multilingual Representations for Indian Languages) encoder and a linear-chain CRF decoder. Because Marwari shares script, grammar, and roughly 75% vocabulary with Hindi, the system bootstraps from large Hindi annotated corpora and transfers tags to Marwari via positional alignment — then fine-tunes on a smaller set of hand-annotated Marwari sentences. The result is a full-stack NLP pipeline: data preparation, two-phase training, hold-out and cross-validation evaluation, batch corpus tagging, and an interactive Streamlit web app.

