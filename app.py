import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

# Load the text cleaner, trained model, TF-IDF vectorizer, and label encoder
from final_pipeline import clean_text, predict_disease, tfidf, model, encoder


# =====================================================================
#                           PAGE SETUP
# =====================================================================

st.set_page_config(
    page_title="Clinical Trial Classifier",
    page_icon="🧬",
    layout="wide",
)

# Comparison groups that are not real treatments, so we skip them in charts
IGNORE_WORDS = [
    "not specified", "placebo", "control", "control group",
    "treatment as usual", "usual care", "standard of care",
    "standard care", "no intervention",
]


# =====================================================================
#                             STYLING
# =====================================================================

st.markdown("""
<style>
/* Give the whole app comfortable breathing room */
div.block-container {
    padding-top: 2.5rem;
    padding-bottom: 2.5rem;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
}

/* Website-style hero banner */
.hero {
    background: linear-gradient(120deg, #1d4ed8 0%, #0891b2 55%, #10b981 100%);
    border-radius: 18px;
    padding: 36px 40px;
    margin-bottom: 24px;
    color: white;
}
.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.2);
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.8px;
    margin-bottom: 12px;
}
.hero-title {
    font-size: 2.2rem;
    font-weight: 800;
    line-height: 1.2;
    margin-bottom: 10px;
}
.hero-text {
    font-size: 1.05rem;
    line-height: 1.6;
    max-width: 960px;
    color: rgba(255, 255, 255, 0.94);
}

/* Info and stat cards */
.card {
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.06);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 8px;
}
.stat-value {
    font-size: 1.7rem;
    font-weight: 700;
    line-height: 1.2;
}
.stat-label {
    font-size: 0.85rem;
    opacity: 0.75;
    margin-top: 4px;
}

/* About box on Home page */
.about-box {
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.04);
    border-radius: 14px;
    padding: 22px 26px;
    line-height: 1.65;
    font-size: 0.97rem;
}

/* Step cards */
.step {
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.06);
    border-radius: 14px;
    padding: 18px 18px;
    min-height: 150px;
}
.step-icon {
    font-size: 1.5rem;
    margin-bottom: 6px;
}
.step-title {
    font-weight: 700;
    font-size: 1rem;
    margin-bottom: 6px;
}
.step-text {
    font-size: 0.88rem;
    line-height: 1.5;
    opacity: 0.8;
}

/* Section headings and spacing */
.section-title {
    font-size: 1.25rem;
    font-weight: 700;
    margin: 26px 0 8px 0;
}
.section-subtitle {
    font-size: 0.95rem;
    opacity: 0.8;
    margin-bottom: 14px;
    line-height: 1.55;
}
.spacer {
    height: 18px;
}

/* Navigation buttons */
a[data-testid="stPageLink-NavLink"] {
    background: #1d4ed8;
    border-radius: 10px;
    padding: 10px 20px;
    justify-content: center;
}
a[data-testid="stPageLink-NavLink"] p {
    color: white;
    font-weight: 600;
}
a[data-testid="stPageLink-NavLink"]:hover {
    background: #1e40af;
}

/* Disease pills */
.pill {
    display: inline-block;
    color: white;
    border-radius: 999px;
    padding: 6px 14px;
    font-size: 0.84rem;
    font-weight: 500;
    margin: 0 8px 8px 0;
}
</style>
""", unsafe_allow_html=True)


# =====================================================================
#                             LOAD DATA
# =====================================================================

@st.cache_data  # Keeps the dataset in memory so the app stays fast
def load_data():
    data = pd.read_csv("clinical_trials_preprocessed.csv")
    data["Word_Count"] = data["Clean_Summary"].str.split().str.len()
    return data


@st.cache_data
def load_results():
    return pd.read_csv("models/model_results.csv")


df = load_data()
results = load_results()


# =====================================================================
#                         SIMPLE HELPER FUNCTIONS
# =====================================================================

def add_space():
    """Add a little vertical space between sections."""
    st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)


def make_stat_card(label, value, color="#2563eb"):
    """Return HTML for a simple metric card."""
    return (
        f'<div class="card" style="border-left: 5px solid {color};">'
        f'<div class="stat-value">{value}</div>'
        f'<div class="stat-label">{label}</div>'
        f'</div>'
    )


@st.cache_data
def get_top_items(category, column, n=10):
    """Find the most common conditions or treatments for one disease."""
    subset = df[df["Disease_Category"] == category]
    all_items = []

    for cell in subset[column]:
        parts = str(cell).split(" | ")
        for part in parts:
            word = part.strip().lower()
            if word != "" and word not in IGNORE_WORDS:
                all_items.append(word)

    return pd.Series(all_items).value_counts().head(n)


@st.cache_data
def get_top_words(category, n=10):
    """Find the most common words in summaries for one disease."""
    subset = df[df["Disease_Category"] == category]
    all_words = []

    for summary in subset["Clean_Summary"]:
        for word in str(summary).split():
            all_words.append(word)

    return pd.Series(all_words).value_counts().head(n)


def draw_bar_chart(series, title, color="steelblue", highlight=None, figsize=(6, 3.8)):
    """Draw a clean horizontal bar chart (largest bar on top)."""
    fig = plt.figure(figsize=figsize)

    bar_colors = []
    for name in series.index:
        if name == highlight:
            bar_colors.append("tomato")
        else:
            bar_colors.append(color)

    labels = [str(name) for name in series.index]
    plt.barh(labels, series.values, color=bar_colors)
    plt.gca().invert_yaxis()
    plt.title(title, fontsize=11, fontweight="bold", pad=10)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


def get_disease_scores(vector):
    """Get the model's score for every disease category."""
    if hasattr(model, "decision_function"):
        raw_scores = model.decision_function(vector)[0]
    else:
        raw_scores = model.predict_proba(vector)[0]

    scores = pd.Series(raw_scores, index=encoder.classes_)
    return scores.sort_values(ascending=False)


def get_matching_words(vector, disease, n=8):
    """Find which words in the input pushed the model toward the predicted disease."""
    if not hasattr(model, "coef_"):
        return pd.Series(dtype=float)

    disease_index = list(encoder.classes_).index(disease)
    word_weights = model.coef_[disease_index]
    text_values = vector.toarray()[0]

    contribution = pd.Series(text_values * word_weights, index=tfidf.get_feature_names_out())
    positive_words = contribution[contribution > 0]
    return positive_words.sort_values(ascending=False).head(n)


# =====================================================================
#                           PAGE 1: HOME
# =====================================================================

def home():
    best = results.iloc[0]

    # ---------------- Hero Banner ----------------
    st.markdown("""
    <div class="hero">
        <div class="hero-badge">NLP &amp; MACHINE LEARNING PROJECT</div>
        <div class="hero-title">Clinical Trial Disease Classifier</div>
        <div class="hero-text">
            Thousands of medical studies are published every year, and sorting them by hand takes time.
            This web app reads the brief summary of a clinical trial, predicts which disease it focuses on,
            and surfaces the conditions and treatments most often linked to it.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ---------------- Key Metrics ----------------
    cols = st.columns(4, gap="medium")
    cols[0].markdown(make_stat_card("Clinical trials analysed", f"{len(df):,}", "#2563eb"), unsafe_allow_html=True)
    cols[1].markdown(make_stat_card("Disease categories", df["Disease_Category"].nunique(), "#0891b2"), unsafe_allow_html=True)
    cols[2].markdown(make_stat_card("Best model", best["Model"], "#10b981"), unsafe_allow_html=True)
    cols[3].markdown(make_stat_card("Accuracy on unseen trials", f"{best['Accuracy']:.1%}", "#f59e0b"), unsafe_allow_html=True)

    # ---------------- About This Project (Website Copy) ----------------
    st.markdown('<div class="section-title">About this platform</div>', unsafe_allow_html=True)
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown("""
        <div class="about-box">
            <strong>Why classify clinical trials?</strong><br>
            Clinical trial registries contain tens of thousands of study descriptions written in technical
            medical language. Researchers, students, and analysts often need a quick way to group trials
            by disease area without reading every record manually.<br><br>
            <strong>What this app does:</strong><br>
            Using data from <em>ClinicalTrials.gov</em>, we cleaned over 60,000 trial summaries, converted
            the text into numerical features using TF-IDF, and trained multiple machine learning classifiers.
            You can explore trends across the dataset in the <strong>Dashboard</strong> or test the model
            yourself on the <strong>Prediction</strong> page.
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown("""
        <div class="about-box">
            <strong>What you can do here</strong><br><br>
            • <strong>Browse Overview Stats:</strong> Compare trial counts and summary lengths across 8 diseases.<br><br>
            • <strong>Inspect Disease Patterns:</strong> See top keywords, conditions, and studied treatments.<br><br>
            • <strong>Evaluate Models:</strong> Compare 9 trained classifiers and inspect the confusion matrix.<br><br>
            • <strong>Run Live Predictions:</strong> Paste any summary and see why the model chose its answer.
        </div>
        """, unsafe_allow_html=True)

    # ---------------- How It Works ----------------
    st.markdown('<div class="section-title">How it works</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Every trial summary goes through four simple steps from raw text to prediction.</div>',
        unsafe_allow_html=True,
    )

    steps = [
        ("🧹", "1. Clean the text", "Convert to lowercase, keep letters only, remove common stop words, and simplify words to their base form."),
        ("🔢", "2. Turn words into numbers", "TF-IDF scores each word and two-word phrase based on how helpful it is for telling diseases apart."),
        ("🤖", "3. Predict the disease", "The trained Linear SVM model reads the numbers and picks the most likely disease category."),
        ("💊", "4. Show the insights", "Displays the top conditions and treatments studied in past trials for that disease."),
    ]

    step_cols = st.columns(4, gap="medium")
    for i in range(4):
        icon, title, text = steps[i]
        step_cols[i].markdown(
            f'<div class="step">'
            f'<div class="step-icon">{icon}</div>'
            f'<div class="step-title">{title}</div>'
            f'<div class="step-text">{text}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ---------------- Supported Diseases ----------------
    st.markdown('<div class="section-title">Diseases the model can recognise</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">The classifier is trained on 8 major disease categories. Each badge shows how many trials belong to that group in the dataset.</div>',
        unsafe_allow_html=True,
    )

    colors = ["#2563eb", "#0891b2", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#ec4899", "#64748b"]
    disease_counts = df["Disease_Category"].value_counts()

    pills_html = ""
    index = 0
    for disease, count in disease_counts.items():
        color = colors[index % len(colors)]
        pills_html += f'<span class="pill" style="background: {color};">{disease} · {count:,}</span>'
        index += 1

    st.markdown(pills_html, unsafe_allow_html=True)

    # ---------------- Call to Action ----------------
    st.markdown('<div class="section-title">Get started</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Ready to dive in? Explore the dataset charts or paste a trial summary to test the classifier.</div>',
        unsafe_allow_html=True,
    )

    btn_left, btn_right, _ = st.columns([1, 1, 2], gap="medium")
    btn_left.page_link(dashboard_page, label="Explore the Dashboard", icon="📊")
    btn_right.page_link(prediction_page, label="Try a Prediction", icon="🔍")

    add_space()
    st.caption("Built with Python, Scikit-learn, NLTK, and Streamlit · For educational and learning purposes only.")


# =====================================================================
#                        PAGE 2: DASHBOARD
# =====================================================================

def dashboard():
    st.title("📊 Dashboard")
    st.write("Explore the clinical trials dataset, inspect patterns by disease, and compare model accuracy.")
    add_space()

    tab1, tab2, tab3 = st.tabs(["Overview", "Disease Explorer", "Model Performance"])

    # ---------------- Tab 1: Overview ----------------
    with tab1:
        add_space()
        counts = df["Disease_Category"].value_counts()

        cols = st.columns(4, gap="medium")
        cols[0].markdown(make_stat_card("Clinical trials", f"{len(df):,}", "#2563eb"), unsafe_allow_html=True)
        cols[1].markdown(make_stat_card("Disease categories", len(counts), "#0891b2"), unsafe_allow_html=True)
        cols[2].markdown(make_stat_card("Avg. words per summary", f"{df['Word_Count'].mean():.0f}", "#10b981"), unsafe_allow_html=True)
        cols[3].markdown(make_stat_card(f"Largest ({counts.iloc[0]:,} trials)", counts.index[0], "#f59e0b"), unsafe_allow_html=True)

        add_space()
        st.subheader("Dataset Distribution")
        st.caption("Compare how many trials exist for each disease and how long their cleaned summaries are.")

        left, right = st.columns(2, gap="large")
        with left:
            with st.container(border=True):
                draw_bar_chart(counts, "Number of trials per disease", figsize=(6, 4))
        with right:
            with st.container(border=True):
                avg_len = df.groupby("Disease_Category")["Word_Count"].mean().sort_values(ascending=False)
                draw_bar_chart(avg_len, "Average summary length (words)", color="seagreen", figsize=(6, 4))

    # ---------------- Tab 2: Disease Explorer ----------------
    with tab2:
        add_space()
        st.subheader("Explore a Specific Disease")
        st.caption("Pick a disease category below to see its most frequent keywords, related conditions, and treatments.")

        select_col, info_col = st.columns([2, 3], gap="large")
        with select_col:
            category = st.selectbox("Choose a disease category", sorted(df["Disease_Category"].unique()))
        with info_col:
            total_in_cat = (df["Disease_Category"] == category).sum()
            st.markdown(
                make_stat_card(f"Trials in {category}", f"{total_in_cat:,}", "#0891b2"),
                unsafe_allow_html=True,
            )

        add_space()
        col1, col2 = st.columns(2, gap="large")
        with col1:
            with st.container(border=True):
                draw_bar_chart(get_top_words(category), "Most common words", color="indianred", figsize=(6, 4))
        with col2:
            with st.container(border=True):
                draw_bar_chart(get_top_items(category, "Conditions"), "Most common conditions", color="mediumpurple", figsize=(6, 4))

        add_space()
        with st.container(border=True):
            draw_bar_chart(get_top_items(category, "Steps_Taken"), "Most common treatments studied", color="darkorange", figsize=(10, 4))

    # ---------------- Tab 3: Model Performance ----------------
    with tab3:
        add_space()
        best = results.iloc[0]

        cols = st.columns(5, gap="medium")
        cols[0].markdown(make_stat_card("Best model", best["Model"], "#2563eb"), unsafe_allow_html=True)
        cols[1].markdown(make_stat_card("Accuracy", f"{best['Accuracy']:.1%}", "#0891b2"), unsafe_allow_html=True)
        cols[2].markdown(make_stat_card("Precision", f"{best['Precision']:.1%}", "#10b981"), unsafe_allow_html=True)
        cols[3].markdown(make_stat_card("Recall", f"{best['Recall']:.1%}", "#f59e0b"), unsafe_allow_html=True)
        cols[4].markdown(make_stat_card("F1-Score", f"{best['F1-Score']:.1%}", "#8b5cf6"), unsafe_allow_html=True)

        add_space()
        st.subheader("Model Comparison & Error Breakdown")
        st.caption("All 9 models were tested on 20% unseen trial summaries. The confusion matrix shows where the best model got predictions right or wrong.")

        left, right = st.columns([1.2, 1], gap="large")
        with left:
            with st.container(border=True):
                sorted_results = results.sort_values("F1-Score", ascending=True)
                fig = plt.figure(figsize=(7, 4.4))
                plt.barh(sorted_results["Model"], sorted_results["F1-Score"], color="#2563eb")
                plt.xlim(0.80, 1.0)
                plt.xlabel("F1-Score (higher is better)")
                plt.title("Model Comparison (unseen trials)", fontsize=11, fontweight="bold", pad=10)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with right:
            with st.container(border=True):
                cm = pd.read_csv("models/confusion_matrix.csv", index_col=0)
                fig = plt.figure(figsize=(6, 4.4))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, annot_kws={"size": 8})
                plt.xlabel("Predicted", fontsize=9)
                plt.ylabel("Actual", fontsize=9)
                plt.title("Confusion Matrix (best model)", fontsize=11, fontweight="bold", pad=10)
                plt.xticks(rotation=40, ha="right", fontsize=8)
                plt.yticks(fontsize=8)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        add_space()
        with st.expander("Show the full results table"):
            st.dataframe(results.round(4), hide_index=True, use_container_width=True)


# =====================================================================
#                       PAGE 3: PREDICTION
# =====================================================================

def prediction():
    st.title("🔍 Predict Disease Category")
    st.write(
        "Paste the **Brief Summary** of a clinical trial below. The model will predict its disease category "
        "and show the conditions and treatments usually linked to it."
    )
    add_space()

    text = st.text_area(
        "Brief Summary",
        height=180,
        placeholder="Example: This trial tests whether a new eye drop lowers intraocular pressure and protects the optic nerve.",
    )

    if st.button("Predict", type="primary"):
        if text.strip() == "":
            st.warning("Please enter some text first.")
            return

        cleaned = clean_text(text)
        vector = tfidf.transform([cleaned])

        # Check if the model recognises at least one word in the text
        if vector.sum() == 0:
            st.warning("None of the words in this text are known to the model. Please enter a longer medical summary.")
            return

        # ---------------- 1. Prediction Result ----------------
        disease = predict_disease(text)
        scores = get_disease_scores(vector)
        count = (df["Disease_Category"] == disease).sum()

        st.success(f"Predicted category: **{disease}**")
        st.caption(f"{count:,} trials in the dataset belong to {disease}.")
        add_space()

        # ---------------- 2. Why This Prediction ----------------
        st.subheader("Why this prediction?")
        left, right = st.columns(2, gap="large")

        with left:
            with st.container(border=True):
                draw_bar_chart(scores, "Model score for each disease (higher = more likely)", highlight=disease)

        with right:
            with st.container(border=True):
                key_words = get_matching_words(vector, disease)
                if len(key_words) > 0:
                    draw_bar_chart(key_words, f"Words pushing toward {disease}", color="indianred")
                else:
                    st.info("No single word stood out strongly in this text.")

        add_space()

        # ---------------- 3. Related Conditions & Treatments ----------------
        st.subheader(f"What is usually linked to {disease}?")
        st.write(f"Based on the {count:,} past trials in the dataset for **{disease}**.")

        col1, col2 = st.columns(2, gap="large")
        with col1:
            with st.container(border=True):
                draw_bar_chart(get_top_items(disease, "Conditions"), "Most common conditions", color="mediumpurple")
        with col2:
            with st.container(border=True):
                draw_bar_chart(get_top_items(disease, "Steps_Taken"), "Most common treatments studied", color="darkorange")

        add_space()
        st.caption("This information comes from past clinical trials in the dataset. It is for learning only and is not medical advice.")

        with st.expander("See the cleaned text the model used"):
            st.write(cleaned)


# =====================================================================
#                           NAVIGATION
# =====================================================================

home_page = st.Page(home, title="Home", default=True)
dashboard_page = st.Page(dashboard, title="Dashboard")
prediction_page = st.Page(prediction, title="Prediction")

navigation = st.navigation([home_page, dashboard_page, prediction_page], position="top")
navigation.run()