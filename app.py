"""AssignmentGuard — Teacher Dashboard for Assignment Similarity Detection."""

import html
from pathlib import Path
import pandas as pd
import streamlit as st

from backend.file_loader import load_from_folder, load_from_uploaded_files
from backend.preprocessor import SubmissionRecord
from engine.highlighter import highlight_matching_passages
from engine.similarity import compute_similarity_pairs

DEFAULT_SAMPLE_DIR = str(Path(__file__).parent / "sample_data")

st.set_page_config(
    page_title="AssignmentGuard — Similarity Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# shadcn/ui-inspired Zinc design system (light + dark + forced-colors)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        color-scheme: light dark;
        --sh-bg: #ffffff;
        --sh-fg: #09090b;
        --sh-card: #ffffff;
        --sh-card-fg: #09090b;
        --sh-muted: #f4f4f5;
        --sh-muted-fg: #71717a;
        --sh-border: #e4e4e7;
        --sh-border-strong: #d4d4d8;
        --sh-primary: #18181b;
        --sh-primary-fg: #fafafa;
        --sh-ring: #18181b;
        --sh-radius: 0.5rem;
        --sh-shadow: 0 1px 2px 0 rgba(9, 9, 11, 0.05);
        --sh-match-bg: #fef08a;
        --sh-match-fg: #09090b;
        --sh-match-border: #ca8a04;
        --sh-scroll-thumb: #a1a1aa;
        --sh-scroll-track: #f4f4f5;
        --sh-high-bg: #fef2f2;
        --sh-high-fg: #991b1b;
        --sh-high-border: #fecaca;
        --sh-mod-bg: #fffbeb;
        --sh-mod-fg: #92400e;
        --sh-mod-border: #fde68a;
        --sh-low-bg: #f0fdf4;
        --sh-low-fg: #166534;
        --sh-low-border: #bbf7d0;
    }

    @media (prefers-color-scheme: dark) {
        :root {
            --sh-bg: #09090b;
            --sh-fg: #fafafa;
            --sh-card: #09090b;
            --sh-card-fg: #fafafa;
            --sh-muted: #18181b;
            --sh-muted-fg: #a1a1aa;
            --sh-border: #27272a;
            --sh-border-strong: #3f3f46;
            --sh-primary: #fafafa;
            --sh-primary-fg: #09090b;
            --sh-ring: #d4d4d8;
            --sh-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.4);
            --sh-match-bg: #422006;
            --sh-match-fg: #fef9c3;
            --sh-match-border: #eab308;
            --sh-scroll-thumb: #52525b;
            --sh-scroll-track: #18181b;
            --sh-high-bg: #450a0a;
            --sh-high-fg: #fecaca;
            --sh-high-border: #7f1d1d;
            --sh-mod-bg: #451a03;
            --sh-mod-fg: #fde68a;
            --sh-mod-border: #78350f;
            --sh-low-bg: #052e16;
            --sh-low-fg: #bbf7d0;
            --sh-low-border: #14532d;
        }
    }

    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background-color: var(--sh-bg);
        color: var(--sh-fg);
    }

    [data-testid="stSidebar"] {
        background-color: var(--sh-muted);
        border-right: 1px solid var(--sh-border);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }

    .ag-sr-only {
        position: absolute;
        width: 1px;
        height: 1px;
        padding: 0;
        margin: -1px;
        overflow: hidden;
        clip: rect(0, 0, 0, 0);
        white-space: nowrap;
        border: 0;
    }

    /* Top Header Bar */
    .sh-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
        padding-bottom: 1.25rem;
        margin-bottom: 1.5rem;
        border-bottom: 1px solid var(--sh-border);
    }

    .sh-title {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        line-height: 1.2;
        color: var(--sh-fg);
    }

    .sh-subtitle {
        margin: 0.35rem 0 0 0;
        font-size: 0.9rem;
        color: var(--sh-muted-fg);
        max-width: 46rem;
        line-height: 1.5;
    }

    .sh-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.25rem 0.7rem;
        border-radius: 9999px;
        border: 1px solid var(--sh-border);
        background-color: var(--sh-muted);
        color: var(--sh-fg);
        font-size: 0.75rem;
        font-weight: 500;
        white-space: nowrap;
    }

    /* shadcn Metric Cards */
    [data-testid="stMetric"] {
        background-color: var(--sh-card);
        border: 1px solid var(--sh-border);
        border-radius: var(--sh-radius);
        padding: 1rem 1.15rem;
        box-shadow: var(--sh-shadow);
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--sh-muted-fg);
    }

    [data-testid="stMetricValue"] {
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: var(--sh-fg);
    }

    /* Segmented Tabs (shadcn TabsList) */
    [data-baseweb="tab-list"] {
        background-color: var(--sh-muted);
        padding: 0.25rem;
        border-radius: var(--sh-radius);
        border: 1px solid var(--sh-border);
        gap: 0.25rem;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }

    [data-baseweb="tab"] {
        border-radius: calc(var(--sh-radius) - 2px);
        padding: 0.4rem 0.9rem;
        font-size: 0.85rem;
        font-weight: 500;
        color: var(--sh-muted-fg);
        border: none !important;
    }

    [data-baseweb="tab"][aria-selected="true"] {
        background-color: var(--sh-card) !important;
        color: var(--sh-fg) !important;
        box-shadow: var(--sh-shadow);
    }

    [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Buttons & Downloads */
    .stDownloadButton > button,
    .stButton > button {
        background-color: var(--sh-primary);
        color: var(--sh-primary-fg);
        border: 1px solid var(--sh-primary);
        border-radius: calc(var(--sh-radius) - 2px);
        font-size: 0.85rem;
        font-weight: 500;
        padding: 0.45rem 1rem;
        transition: opacity 0.15s ease;
    }

    .stDownloadButton > button:hover,
    .stButton > button:hover {
        opacity: 0.88;
        color: var(--sh-primary-fg);
        border-color: var(--sh-primary);
    }

    /* Comparison Status Bar */
    .sh-status-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        padding: 0.75rem 1rem;
        border-radius: var(--sh-radius);
        background-color: var(--sh-muted);
        border: 1px solid var(--sh-border);
        margin-bottom: 0.75rem;
        font-size: 0.85rem;
        font-variant-numeric: tabular-nums;
    }

    .sh-status-stats {
        display: flex;
        flex-wrap: wrap;
        gap: 1.25rem;
        color: var(--sh-muted-fg);
    }

    .sh-status-stats strong {
        color: var(--sh-fg);
        font-weight: 600;
    }

    /* Badges */
    .sh-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.2rem 0.65rem;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.78rem;
    }

    .sh-badge-high {
        background-color: var(--sh-high-bg);
        color: var(--sh-high-fg);
        border: 1px solid var(--sh-high-border);
    }

    .sh-badge-mod {
        background-color: var(--sh-mod-bg);
        color: var(--sh-mod-fg);
        border: 1px solid var(--sh-mod-border);
    }

    .sh-badge-low {
        background-color: var(--sh-low-bg);
        color: var(--sh-low-fg);
        border: 1px solid var(--sh-low-border);
    }

    /* Document Comparison Cards */
    .sh-doc-card-wrap {
        border: 1px solid var(--sh-border);
        border-radius: var(--sh-radius);
        background-color: var(--sh-card);
        box-shadow: var(--sh-shadow);
        overflow: hidden;
    }

    .sh-doc-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        padding: 0.75rem 1rem;
        background-color: var(--sh-muted);
        border-bottom: 1px solid var(--sh-border);
    }

    .sh-doc-title {
        margin: 0;
        font-size: 0.92rem;
        font-weight: 600;
        color: var(--sh-fg);
    }

    .sh-doc-meta {
        font-family: 'JetBrains Mono', ui-monospace, monospace;
        font-size: 0.75rem;
        color: var(--sh-muted-fg);
    }

    .ag-doc-card {
        padding: 1.1rem 1.2rem;
        background-color: var(--sh-card);
        color: var(--sh-card-fg);
        max-height: 28rem;
        overflow-y: auto;
        line-height: 1.7;
        font-size: 0.9rem;
        scrollbar-width: thin;
        scrollbar-color: var(--sh-scroll-thumb) var(--sh-scroll-track);
    }

    .ag-doc-card:focus-visible {
        outline: 2px solid var(--sh-ring);
        outline-offset: -2px;
    }

    @supports not (scrollbar-color: auto) {
        .ag-doc-card {
            scrollbar-width: auto;
        }
        .ag-doc-card::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        .ag-doc-card::-webkit-scrollbar-thumb {
            background: var(--sh-scroll-thumb);
            border-radius: 9999px;
        }
        .ag-doc-card::-webkit-scrollbar-track {
            background: var(--sh-scroll-track);
        }
    }

    .ag-match {
        background-color: var(--sh-match-bg);
        color: var(--sh-match-fg);
        padding: 0.08rem 0.22rem;
        border-radius: 0.25rem;
        font-weight: 500;
        border-bottom: 2px solid var(--sh-match-border);
    }

    .sh-legend {
        font-size: 0.8rem;
        color: var(--sh-muted-fg);
        margin: 0 0 0.85rem 0;
    }

    @media (forced-colors: active) {
        .sh-header,
        .sh-status-bar,
        .sh-doc-card-wrap,
        [data-testid="stMetric"] {
            border: 1px solid CanvasText;
            background-color: Canvas;
            color: CanvasText;
        }
        .ag-match {
            background-color: Highlight;
            color: HighlightText;
            border-bottom: 2px solid HighlightText;
        }
        .sh-badge {
            border: 1px solid CanvasText;
            background-color: Canvas;
            color: CanvasText;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _status_label(status: str) -> str:
    mapping = {
        "eligible": "Eligible",
        "skipped_empty": "Skipped (Empty / No Text)",
        "skipped_short": "Skipped (Too Short)",
        "skipped_unreadable": "Skipped (Unreadable)",
        "skipped_unsupported": "Skipped (Unsupported Type)",
    }
    return mapping.get(status, status)


def _records_to_df(records: list[SubmissionRecord]) -> pd.DataFrame:
    rows = [
        {
            "Filename": r.filename,
            "Student": r.student_name,
            "Format": r.file_type,
            "Words": r.word_count,
            "Status": _status_label(r.status),
            "Notes": r.skip_reason or "Ready for comparison",
        }
        for r in records
    ]
    return pd.DataFrame(rows)


def main() -> None:
    st.markdown(
        """
        <header class="sh-header">
            <div>
                <h1 class="sh-title">AssignmentGuard</h1>
                <p class="sh-subtitle">
                    Compare student submissions, rank similar pairs, and inspect matching
                    passages side by side. Similarity scores assist human review and do
                    not automatically prove plagiarism.
                </p>
            </div>
            <span class="sh-pill">● Local Analysis • TF-IDF + SequenceMatcher</span>
        </header>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Settings")
        input_mode = st.radio(
            "Submission Source",
            options=["Folder Path", "Upload Files"],
            index=0,
        )

        min_words = st.slider(
            "Minimum Word Threshold",
            min_value=10,
            max_value=100,
            value=30,
            step=5,
            help="Files with fewer words are skipped to prevent false-positive alarms.",
        )
        high_threshold = st.slider(
            "High Overlap Threshold (%)",
            min_value=50,
            max_value=95,
            value=70,
            step=5,
            help="Pairs at or above this percentage are flagged as High Overlap.",
        )
        min_match_words = st.slider(
            "Min Matched Passage (words)",
            min_value=3,
            max_value=15,
            value=5,
            step=1,
            help="Minimum consecutive shared words required to highlight a passage.",
        )

    records: list[SubmissionRecord] = []
    load_error: str | None = None

    if input_mode == "Folder Path":
        folder_path = st.text_input(
            "Submissions Folder Path",
            value=DEFAULT_SAMPLE_DIR,
            help="Enter a local folder containing .txt, .pdf, or .docx submissions.",
        )
        if folder_path.strip():
            try:
                records = load_from_folder(folder_path.strip(), min_words=min_words)
            except FileNotFoundError as exc:
                load_error = str(exc)
    else:
        uploaded = st.file_uploader(
            "Upload Student Submissions (.txt, .pdf, .docx)",
            type=["txt", "pdf", "docx"],
            accept_multiple_files=True,
        )
        if uploaded:
            records = load_from_uploaded_files(uploaded, min_words=min_words)

    if load_error:
        st.error(load_error)
        return

    if not records:
        st.info("Select a valid folder or upload at least two submissions to begin.")
        return

    eligible = [r for r in records if r.is_eligible]
    skipped = [r for r in records if not r.is_eligible]
    ranked_df = compute_similarity_pairs(records, high_threshold=float(high_threshold))
    high_overlap_count = (
        int((ranked_df["Overlap Level"] == "High Overlap").sum())
        if not ranked_df.empty
        else 0
    )

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Files", len(records))
    col2.metric("Eligible", len(eligible))
    col3.metric("Skipped", len(skipped))
    col4.metric("Pairs Compared", len(ranked_df))
    col5.metric("High Overlap", high_overlap_count)

    tab_overview, tab_results, tab_compare, tab_files = st.tabs(
        [
            "Overview",
            "Similarity Rankings",
            "Side-by-Side Diff",
            "Submission Status",
        ]
    )

    with tab_overview:
        if len(eligible) < 2:
            st.warning(
                f"Only {len(eligible)} eligible submission(s) found. At least 2 "
                "eligible submissions meeting the minimum word threshold are required "
                "to compute pairwise comparisons."
            )
        else:
            st.success(
                f"Analyzed {len(ranked_df)} pairs across {len(eligible)} eligible "
                f"submissions — {high_overlap_count} pair(s) exceeded {high_threshold}% similarity."
            )
            st.markdown("#### Top Flagged Pairs")
            st.dataframe(
                ranked_df.head(5),
                width="stretch",
                hide_index=True,
            )

        if skipped:
            st.markdown("#### Skipped Files (Edge-Case Protection)")
            st.dataframe(_records_to_df(skipped), width="stretch", hide_index=True)

    with tab_results:
        if ranked_df.empty:
            st.info("No comparable pairs available.")
        else:
            fcol1, fcol2 = st.columns([2, 1])
            with fcol1:
                search_query = st.text_input(
                    "Search student or filename",
                    placeholder="Filter by name or file...",
                ).strip().lower()
            with fcol2:
                level_filter = st.selectbox(
                    "Overlap Level",
                    options=["All", "High Overlap", "Moderate Overlap", "Low Overlap"],
                )

            filtered_df = ranked_df.copy()
            if search_query:
                mask = (
                    filtered_df["Student A"].str.lower().str.contains(search_query, regex=False)
                    | filtered_df["Student B"].str.lower().str.contains(search_query, regex=False)
                    | filtered_df["File A"].str.lower().str.contains(search_query, regex=False)
                    | filtered_df["File B"].str.lower().str.contains(search_query, regex=False)
                )
                filtered_df = filtered_df[mask]
            if level_filter != "All":
                filtered_df = filtered_df[filtered_df["Overlap Level"] == level_filter]

            if filtered_df.empty:
                st.info("No pairs match your current search or overlap filter.")
            else:
                st.dataframe(filtered_df, width="stretch", hide_index=True)

                csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Export CSV Report",
                    data=csv_bytes,
                    file_name="assignment_similarity_report.csv",
                    mime="text/csv",
                )

    with tab_compare:
        if ranked_df.empty:
            st.info("Need at least 2 eligible submissions to inspect matching passages.")
        else:
            pair_labels = [
                f"{row['Pair']}  •  {row['Similarity (%)']}% ({row['Overlap Level']})"
                for _, row in ranked_df.iterrows()
            ]
            selected_idx = st.selectbox(
                "Select Submission Pair",
                options=range(len(pair_labels)),
                format_func=lambda idx: pair_labels[idx],
            )
            selected_row = ranked_df.iloc[selected_idx]
            by_filename = {r.filename: r for r in eligible}
            rec_a = by_filename[selected_row["File A"]]
            rec_b = by_filename[selected_row["File B"]]

            hl = highlight_matching_passages(
                rec_a.normalized_text,
                rec_b.normalized_text,
                min_match_words=min_match_words,
            )

            score_val = float(selected_row["Similarity (%)"])
            overlap_label = html.escape(str(selected_row["Overlap Level"]))
            if score_val >= high_threshold:
                badge_cls, badge_icon = "sh-badge-high", "▲"
            elif score_val >= 40.0:
                badge_cls, badge_icon = "sh-badge-mod", "◆"
            else:
                badge_cls, badge_icon = "sh-badge-low", "●"

            st.markdown(
                f'<div class="sh-status-bar" role="status" aria-live="polite">'
                f'<span class="sh-badge {badge_cls}">'
                f'<span aria-hidden="true">{badge_icon}</span> '
                f"{score_val}% Similarity — {overlap_label}</span>"
                f'<div class="sh-status-stats">'
                f"<span>Matched words: <strong>{hl.matched_word_count}</strong></span>"
                f"<span>Shared passages: <strong>{len(hl.matched_passages)}</strong></span>"
                f"</div></div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                '<p class="sh-legend">'
                'Legend: <mark class="ag-match">Highlighted text</mark> '
                "marks shared passages. Focus a card with Tab and scroll with Arrow keys."
                "</p>",
                unsafe_allow_html=True,
            )

            name_a = html.escape(rec_a.student_name)
            file_a = html.escape(rec_a.filename)
            name_b = html.escape(rec_b.student_name)
            file_b = html.escape(rec_b.filename)

            left_col, right_col = st.columns(2)
            with left_col:
                st.markdown(
                    f'<div class="sh-doc-card-wrap">'
                    f'<div class="sh-doc-header">'
                    f'<h4 class="sh-doc-title" id="ag-heading-a">{name_a}</h4>'
                    f'<span class="sh-doc-meta">{file_a} · {rec_a.word_count}w</span>'
                    f"</div>"
                    f'<div class="ag-doc-card" role="region" tabindex="0" '
                    f'aria-labelledby="ag-heading-a">{hl.html_a}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with right_col:
                st.markdown(
                    f'<div class="sh-doc-card-wrap">'
                    f'<div class="sh-doc-header">'
                    f'<h4 class="sh-doc-title" id="ag-heading-b">{name_b}</h4>'
                    f'<span class="sh-doc-meta">{file_b} · {rec_b.word_count}w</span>'
                    f"</div>"
                    f'<div class="ag-doc-card" role="region" tabindex="0" '
                    f'aria-labelledby="ag-heading-b">{hl.html_b}</div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

            with st.expander(f"Extracted Matching Passages ({len(hl.matched_passages)})"):
                if not hl.matched_passages:
                    st.write(
                        "No consecutive matching passages met the minimum passage "
                        "length threshold. Similarity may come from shared vocabulary."
                    )
                else:
                    for idx, passage in enumerate(hl.matched_passages, start=1):
                        st.markdown(f"**{idx}.** \"{passage}\"")

    with tab_files:
        st.dataframe(_records_to_df(records), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
