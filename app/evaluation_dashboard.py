
import streamlit as st
import pandas as pd

from app.evaluation_runner import run_evaluation


def render_dashboard():

    st.title("📊 RAG Evaluation Dashboard")

    st.caption(
        "Evaluate document retrieval performance using "
        "manually labelled benchmark questions."
    )

    st.divider()

    # Evaluation settings
    st.sidebar.header("Evaluation Settings")

    top_k = st.sidebar.slider(
        "Top K retrieved chunks",
        min_value=1,
        max_value=10,
        value=5,
        key="evaluation_top_k"
    )

    if st.sidebar.button(
        "Run Evaluation",
        type="primary",
        use_container_width=True
    ):

        try:
            with st.spinner("Evaluating retrieval performance..."):

                results = run_evaluation(k=top_k)

            st.session_state["evaluation_results"] = results
            st.session_state["evaluation_k"] = top_k

            st.sidebar.success("Evaluation completed!")

        except Exception as error:
            st.error(f"Evaluation failed: {error}")

    # Display evaluation results
    results = st.session_state.get("evaluation_results")

    if not results:
        st.info(
            "Click 'Run Evaluation' in the sidebar "
            "to generate your retrieval performance report."
        )
        return

    metrics = results["average_metrics"]
    eval_k = st.session_state.get("evaluation_k", 5)

    st.subheader("Overall Performance")

    # Metric cards
    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric(
        f"Hit@{eval_k}",
        f"{metrics[f'Hit@{eval_k}']:.2%}"
    )

    col2.metric(
        f"Precision@{eval_k}",
        f"{metrics[f'Precision@{eval_k}']:.2%}"
    )

    col3.metric(
        f"Recall@{eval_k}",
        f"{metrics[f'Recall@{eval_k}']:.2%}"
    )

    col4.metric(
        "MRR",
        f"{metrics['MRR']:.2%}"
    )

    col5.metric(
        "Search Latency",
        f"{metrics['Latency (ms)']:.2f} ms"
    )

    st.divider()

    # Question-wise results
    st.subheader("Question-wise Performance")

    rows = []

    for item in results["question_results"]:

        row = {"Question": item["question"]}
        row.update(item["metrics"])
        rows.append(row)

    dataframe = pd.DataFrame(rows)

    st.dataframe(
        dataframe,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Retrieval comparison
    st.subheader("Retrieved vs Relevant Chunks")

    for index, item in enumerate(
        results["question_results"],
        start=1
    ):

        with st.expander(
            f"Question {index}: {item['question']}"
        ):

            retrieved_ids = set(item["retrieved_ids"])
            relevant_ids = set(item["relevant_ids"])

            correct = retrieved_ids & relevant_ids
            missed = relevant_ids - retrieved_ids
            irrelevant = retrieved_ids - relevant_ids

            col1, col2, col3 = st.columns(3)

            col1.metric("Relevant Retrieved", len(correct))
            col2.metric("Relevant Missed", len(missed))
            col3.metric("Irrelevant Retrieved", len(irrelevant))

            st.markdown("**Correctly retrieved chunks**")
            st.write(sorted(correct) if correct else "None")

            st.markdown("**Missed relevant chunks**")
            st.write(sorted(missed) if missed else "None")

            st.markdown("**Other retrieved chunks**")
            st.write(sorted(irrelevant) if irrelevant else "None")

    st.divider()

    st.caption(
        "Benchmark scope: manually labelled questions from "
        "the currently indexed resume PDF. Metrics evaluate "
        "vector retrieval only, not answer generation, hybrid "
        "search, or reranking. Results are preliminary."
    )

    # CSV export
    csv_data = dataframe.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Evaluation Results (CSV)",
        data=csv_data,
        file_name="rag_evaluation_results.csv",
        mime="text/csv"
    )
