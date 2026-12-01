import streamlit as st
import fitz  # PyMuPDF
from transformers import pipeline
from io import BytesIO
from datetime import datetime


# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="ClauseGuard",
    page_icon="🛡️",
    layout="wide"
)


# -------------------- CUSTOM UI --------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F4FAF4;
        color: #18352B;
    }

    h1, h2, h3, h4, p, label, span, div {
        color: #18352B;
    }

    section[data-testid="stSidebar"] {
        background-color: #E1F0E4;
    }

    div[data-testid="stFileUploader"] {
        background-color: #E8F5E9;
        border: 1px solid #A5D6A7;
        border-radius: 10px;
        padding: 12px;
    }

    div[data-testid="stTextArea"] textarea {
        background-color: #FFFFFF;
        color: #18352B;
        border: 1px solid #A5D6A7;
        border-radius: 8px;
    }

    div[data-testid="stTextInput"] input {
        background-color: #FFFFFF;
        color: #18352B;
        border: 1px solid #A5D6A7;
    }

    .stButton > button {
        background-color: #2E7D32;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.55rem 1rem;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #1B5E20;
        color: white;
    }

    div[data-testid="stDownloadButton"] > button {
        background-color: #DCEFE0;
        color: #18352B;
        border: 1px solid #81B88A;
        border-radius: 8px;
        font-weight: 600;
    }

    div[data-testid="stAlert"] {
        background-color: #E8F5E9;
        color: #18352B;
    }

    .risk-card {
        background-color: #E8F5E9;
        border-left: 5px solid #2E7D32;
        padding: 16px;
        border-radius: 8px;
        margin-bottom: 12px;
    }

    .safe-card {
        background-color: #E8F5E9;
        border-left: 5px solid #81C784;
        padding: 16px;
        border-radius: 8px;
        margin-bottom: 12px;
    }

    .small-note {
        color: #42634F;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# -------------------- MODEL --------------------
@st.cache_resource
def load_classifier():
    return pipeline(
        "zero-shot-classification",
        model="valhalla/distilbart-mnli-12-1"
    )


# -------------------- RISK CATEGORIES --------------------
RISK_CATEGORIES = [
    "Automatic renewal",
    "Lock-in period",
    "Early termination penalty",
    "Unlimited liability",
    "One-sided termination"
]


RISK_EXPLANATIONS = {
    "Automatic renewal": {
        "why": (
            "The agreement may renew automatically unless notice is given "
            "within a specified period."
        ),
        "action": (
            "Check the renewal date, notice period, and how notice must be sent. "
            "Ask for a reminder or a clear renewal confirmation process."
        ),
        "suggestion": (
            "The agreement will not renew automatically. Any renewal must be "
            "confirmed in writing by both parties before the current term ends."
        )
    },
    "Lock-in period": {
        "why": (
            "The clause may require you to remain in the agreement for a fixed "
            "period even if your circumstances change."
        ),
        "action": (
            "Check the duration and whether either party can exit early in "
            "reasonable circumstances."
        ),
        "suggestion": (
            "Either party may terminate the agreement by giving written notice "
            "of the agreed notice period. Any lock-in period and exceptions "
            "should be clearly stated."
        )
    },
    "Early termination penalty": {
        "why": (
            "The clause may require a payment or penalty if the agreement ends "
            "before its scheduled end date."
        ),
        "action": (
            "Check the amount, how it is calculated, and whether it applies "
            "when the other party breaches the agreement."
        ),
        "suggestion": (
            "Any early termination charge must be reasonable, clearly specified, "
            "and limited to amounts expressly agreed in writing. No charge will "
            "apply where termination is permitted due to the other party's breach."
        )
    },
    "Unlimited liability": {
        "why": (
            "The clause may make a party responsible for losses without a clear "
            "financial limit."
        ),
        "action": (
            "Ask for the scope of liability, exclusions, and any financial cap "
            "to be clearly stated."
        ),
        "suggestion": (
            "Each party's liability will be limited to the extent permitted by "
            "applicable law and subject to a mutually agreed financial cap. "
            "Any exceptions to the cap must be expressly stated in this agreement."
        )
    },
    "One-sided termination": {
        "why": (
            "The clause may allow one party to end the agreement more easily "
            "than the other."
        ),
        "action": (
            "Check whether both parties have clear and reasonably balanced "
            "termination rights and notice periods."
        ),
        "suggestion": (
            "Either party may terminate the agreement by giving the same agreed "
            "written notice period. Any immediate termination rights and their "
            "conditions must be clearly stated for both parties."
        )
    }
}


# -------------------- TEXT EXTRACTION --------------------
def extract_text(uploaded_file):
    if uploaded_file is None:
        return ""

    file_name = uploaded_file.name.lower()

    if file_name.endswith(".pdf"):
        pdf_bytes = uploaded_file.read()
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
        text = "\n".join(page.get_text() for page in document)
        document.close()
        return text

    if file_name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    return ""


# -------------------- CLAUSE SPLITTING --------------------
def split_into_clauses(contract_text):
    if not contract_text:
        return []

    lines = [
        line.strip()
        for line in contract_text.replace("\r", "\n").split("\n")
        if line.strip()
    ]

    clauses = []
    current_clause = []

    for line in lines:
        # Treat numbered headings or section headings as new clauses.
        starts_new_clause = (
            line[:1].isdigit()
            or line.lower().startswith("clause ")
            or line.lower().startswith("section ")
            or line.lower().startswith("article ")
        )

        if starts_new_clause and current_clause:
            clauses.append(" ".join(current_clause))
            current_clause = [line]
        else:
            current_clause.append(line)

    if current_clause:
        clauses.append(" ".join(current_clause))

    # Avoid treating a whole short document as many tiny clauses.
    return [clause for clause in clauses if len(clause.split()) >= 4]


# -------------------- CLASSIFICATION --------------------
def analyze_contract(contract_text, classifier, threshold):
    clauses = split_into_clauses(contract_text)

    if not clauses and contract_text.strip():
        clauses = [contract_text.strip()]

    results = []

    for clause in clauses:
        prediction = classifier(
            clause,
            candidate_labels=RISK_CATEGORIES,
            multi_label=True
        )

        labels = prediction["labels"]
        scores = prediction["scores"]

        best_label = labels[0]
        best_score = scores[0]

        flagged = best_score >= threshold

        results.append({
            "clause": clause,
            "category": best_label,
            "score": best_score,
            "flagged": flagged
        })

    return results


# -------------------- CONTRACT COMPARISON --------------------
def compare_contracts(results_v1, results_v2):
    v1_flagged = {
        result["category"]
        for result in results_v1
        if result["flagged"]
    }

    v2_flagged = {
        result["category"]
        for result in results_v2
        if result["flagged"]
    }

    resolved = sorted(v1_flagged - v2_flagged)
    newly_flagged = sorted(v2_flagged - v1_flagged)
    still_flagged = sorted(v1_flagged & v2_flagged)

    return resolved, newly_flagged, still_flagged


# -------------------- REVISED DRAFT GENERATION --------------------
def generate_revised_draft(results, contract_title="Revised Contract Draft"):
    lines = [
        contract_title,
        "=" * len(contract_title),
        "",
        "DRAFT FOR REVIEW — NOT A LEGAL OPINION",
        "The original clause text is included below for comparison.",
        "Suggested wording is a starting point and should be reviewed",
        "and adapted by the parties or a qualified legal professional.",
        "",
        f"Generated on: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
        "",
        "-" * 70,
        ""
    ]

    for index, result in enumerate(results, start=1):
        clause = result["clause"]
        category = result["category"]
        flagged = result["flagged"]

        lines.append(f"CLAUSE {index}")
        lines.append(f"Review category: {category}")
        lines.append("")
        lines.append("Original wording:")
        lines.append(clause)
        lines.append("")

        if flagged:
            suggestion = RISK_EXPLANATIONS.get(
                category, {}
            ).get(
                "suggestion",
                "Please review and clarify this clause."
            )

            lines.append("Suggested wording for review:")
            lines.append(suggestion)
        else:
            lines.append("No risk category was flagged above the selected threshold.")

        lines.append("")
        lines.append("-" * 70)
        lines.append("")

    return "\n".join(lines)


# -------------------- DISPLAY RESULTS --------------------
def display_results(results, section_title="Analysis Results"):
    st.subheader(section_title)

    if not results:
        st.info("No contract clauses were found to analyze.")
        return

    flagged_count = sum(1 for item in results if item["flagged"])

    col1, col2 = st.columns(2)
    col1.metric("Clauses reviewed", len(results))
    col2.metric("Clauses flagged for review", flagged_count)

    for index, result in enumerate(results, start=1):
        clause = result["clause"]
        category = result["category"]
        score = result["score"]
        flagged = result["flagged"]

        if flagged:
            st.markdown(
                f"""
                <div class="risk-card">
                    <strong>Clause {index} — Review recommended</strong><br>
                    <strong>Category:</strong> {category}<br>
                    <strong>Confidence:</strong> {score:.0%}
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("**What does the contract say?**")
            st.write(clause)

            details = RISK_EXPLANATIONS.get(category, {})
            st.markdown("**Why should I check this?**")
            st.write(details.get("why", "This clause may need closer review."))

            st.markdown("**What should I do?**")
            st.write(details.get("action", "Review this clause before signing."))
        else:
            st.markdown(
                f"""
                <div class="safe-card">
                    <strong>Clause {index} — No selected risk category flagged</strong><br>
                    <strong>Highest category:</strong> {category}<br>
                    <strong>Confidence:</strong> {score:.0%}
                </div>
                """,
                unsafe_allow_html=True
            )

            with st.expander(f"View clause {index}"):
                st.write(clause)

    with st.expander("All reviewed clauses"):
        for index, result in enumerate(results, start=1):
            st.markdown(f"**Clause {index}**")
            st.write(result["clause"])
            st.caption(
                f"Category: {result['category']} | "
                f"Confidence: {result['score']:.0%} | "
                f"Flagged: {'Yes' if result['flagged'] else 'No'}"
            )


# -------------------- SIDEBAR --------------------
st.sidebar.title("ClauseGuard")
st.sidebar.caption("Contract Risk Flagger")

language = st.sidebar.selectbox(
    "Language",
    ["English", "Kannada"]
)

threshold = st.sidebar.slider(
    "Risk sensitivity",
    min_value=0.10,
    max_value=0.95,
    value=0.50,
    step=0.05,
    help="Lower values flag more clauses for review."
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Risk categories**
    - Automatic renewal
    - Lock-in period
    - Early termination penalty
    - Unlimited liability
    - One-sided termination
    """
)

st.sidebar.caption(
    "ClauseGuard flags possible risks for review. It does not provide legal advice."
)


# -------------------- MAIN PAGE --------------------
st.title("🛡️ ClauseGuard")
st.write(
    "Upload or paste a contract to identify clauses that may need closer review."
)

tab1, tab2 = st.tabs([
    "Analyze Contract",
    "Compare Two Versions"
])


# -------------------- TAB 1: ANALYZE --------------------
with tab1:
    st.subheader("Analyze a Contract")

    input_method = st.radio(
        "Choose how to provide the contract",
        ["Upload a file", "Paste contract text"],
        horizontal=True,
        key="single_input_method"
    )

    contract_text = ""

    if input_method == "Upload a file":
        uploaded_file = st.file_uploader(
            "Upload a contract (PDF or TXT)",
            type=["pdf", "txt"],
            key="single_contract_upload"
        )

        if uploaded_file:
            contract_text = extract_text(uploaded_file)

            if contract_text.strip():
                st.success("Contract text extracted successfully.")
                with st.expander("Preview extracted text"):
                    st.text(contract_text[:5000])
            else:
                st.warning(
                    "No text could be extracted. If this is a scanned PDF, "
                    "it may need OCR before analysis."
                )

    else:
        contract_text = st.text_area(
            "Paste contract text here",
            height=250,
            placeholder="Paste the contract or clauses here...",
            key="single_contract_text"
        )

    if st.button("Analyze Contract", key="analyze_single"):
        if not contract_text.strip():
            st.warning("Please upload a file or paste contract text first.")
        else:
            with st.spinner("Analyzing contract clauses..."):
                classifier = load_classifier()
                results = analyze_contract(
                    contract_text,
                    classifier,
                    threshold
                )

            st.session_state["single_results"] = results
            st.session_state["single_contract_text"] = contract_text

    if st.session_state.get("single_results"):
        results = st.session_state["single_results"]

        display_results(results)

        st.divider()
        st.subheader("Generate Revised Draft")
        st.write(
            "Create a downloadable draft that includes the original clauses "
            "and suggested wording for clauses flagged for review."
        )

        if st.button(
            "Generate Revised Draft",
            key="generate_revised_draft"
        ):
            revised_draft = generate_revised_draft(
                results,
                contract_title="ClauseGuard — Revised Draft"
            )

            st.download_button(
                label="Download revised draft (.txt)",
                data=revised_draft,
                file_name="clauseguard_revised_draft.txt",
                mime="text/plain",
                key="download_revised_draft"
            )

        st.caption(
            "Suggested wording is a draft for review, not a legally corrected "
            "or final contract. Check all changes before using it."
        )


# -------------------- TAB 2: COMPARE --------------------
with tab2:
    st.subheader("Compare Two Contract Versions")
    st.write(
        "Upload or paste both versions to see which risk categories are "
        "flagged in each version."
    )

    version1_col, version2_col = st.columns(2)

    with version1_col:
        st.markdown("### Version 1")

        v1_method = st.radio(
            "Version 1 input",
            ["Upload", "Paste"],
            horizontal=True,
            key="v1_method"
        )

        version1_text = ""

        if v1_method == "Upload":
            v1_file = st.file_uploader(
                "Upload Version 1 (PDF or TXT)",
                type=["pdf", "txt"],
                key="v1_upload"
            )

            if v1_file:
                version1_text = extract_text(v1_file)
        else:
            version1_text = st.text_area(
                "Paste Version 1",
                height=250,
                key="v1_text"
            )

    with version2_col:
        st.markdown("### Version 2")

        v2_method = st.radio(
            "Version 2 input",
            ["Upload", "Paste"],
            horizontal=True,
            key="v2_method"
        )

        version2_text = ""

        if v2_method == "Upload":
            v2_file = st.file_uploader(
                "Upload Version 2 (PDF or TXT)",
                type=["pdf", "txt"],
                key="v2_upload"
            )

            if v2_file:
                version2_text = extract_text(v2_file)
        else:
            version2_text = st.text_area(
                "Paste Version 2",
                height=250,
                key="v2_text"
            )

    if st.button("Compare Versions", key="compare_versions"):
        if not version1_text.strip() or not version2_text.strip():
            st.warning("Please provide both contract versions.")
        else:
            with st.spinner("Analyzing and comparing both versions..."):
                classifier = load_classifier()

                results_v1 = analyze_contract(
                    version1_text,
                    classifier,
                    threshold
                )

                results_v2 = analyze_contract(
                    version2_text,
                    classifier,
                    threshold
                )

            st.session_state["version1_results"] = results_v1
            st.session_state["version2_results"] = results_v2

    if (
        st.session_state.get("version1_results")
        and st.session_state.get("version2_results")
    ):
        results_v1 = st.session_state["version1_results"]
        results_v2 = st.session_state["version2_results"]

        resolved, newly_flagged, still_flagged = compare_contracts(
            results_v1,
            results_v2
        )

        st.divider()
        st.subheader("Comparison Summary")

        summary_col1, summary_col2, summary_col3 = st.columns(3)

        summary_col1.metric("Risk categories resolved", len(resolved))
        summary_col2.metric("Newly flagged categories", len(newly_flagged))
        summary_col3.metric("Still flagged categories", len(still_flagged))

        if resolved:
            st.markdown("**Categories no longer flagged in Version 2**")
            for category in resolved:
                st.success(category)

        if newly_flagged:
            st.markdown("**Categories newly flagged in Version 2**")
            for category in newly_flagged:
                st.warning(category)

        if still_flagged:
            st.markdown("**Categories flagged in both versions**")
            for category in still_flagged:
                st.info(category)

        if not resolved and not newly_flagged and not still_flagged:
            st.info("No risk categories were flagged in either version.")

        with st.expander("View Version 1 analysis"):
            display_results(results_v1, "Version 1 Results")

        with st.expander("View Version 2 analysis"):
            display_results(results_v2, "Version 2 Results")

        st.divider()
        st.subheader("Generate Revised Draft for Version 2")
        st.write(
            "Generate a draft using Version 2, including its original clauses "
            "and suggested wording for flagged clauses."
        )

        if st.button(
            "Generate Revised Draft for Version 2",
            key="generate_v2_revised_draft"
        ):
            revised_draft_v2 = generate_revised_draft(
                results_v2,
                contract_title="ClauseGuard — Version 2 Revised Draft"
            )

            st.download_button(
                label="Download Version 2 revised draft (.txt)",
                data=revised_draft_v2,
                file_name="clauseguard_version2_revised_draft.txt",
                mime="text/plain",
                key="download_v2_revised_draft"
            )

        st.caption(
            "The comparison identifies categories flagged by the model. "
            "It does not determine whether a clause is legally valid or safe."
        )
