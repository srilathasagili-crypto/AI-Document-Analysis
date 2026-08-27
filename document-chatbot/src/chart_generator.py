"""
chart_generator.py
-------------------
Generates Plotly charts from a pandas DataFrame based on a natural
language request. Uses simple, transparent heuristics (no hidden
LLM-generated code execution) to pick chart type and columns, which
keeps this feature fast, predictable, and safe.
"""

import re
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

CHART_KEYWORDS = {
    "bar": ["bar chart", "bar graph", "bar plot", " bar "],
    "line": ["line chart", "line graph", "trend", "over time", "line plot"],
    "scatter": ["scatter", "correlation", "relationship between"],
    "pie": ["pie chart", "pie graph", "proportion", "share of", "distribution of"],
    "histogram": ["histogram", "distribution"],
    "box": ["box plot", "boxplot", "outliers"],
}


def wants_chart(text: str) -> bool:
    """Detect whether the user's message is asking for a chart/visualization."""
    text = text.lower()
    triggers = [
        "chart", "graph", "plot", "visuali", "visualise", "visualize",
        "trend", "histogram", "pie", "bar chart", "scatter",
    ]
    return any(t in text for t in triggers)


def _detect_chart_type(text: str) -> str:
    text = f" {text.lower()} "
    for chart_type, keywords in CHART_KEYWORDS.items():
        for kw in keywords:
            if kw in text:
                return chart_type
    return "bar"  # sensible default


def _find_matching_columns(text: str, df: pd.DataFrame):
    text_lower = text.lower()
    matched = [c for c in df.columns if str(c).lower() in text_lower]
    return matched


def generate_chart(question: str, df: pd.DataFrame) -> Optional[go.Figure]:
    """
    Build a Plotly figure from a natural-language request and a DataFrame.
    Returns None if no sensible chart could be produced.
    """
    if df is None or df.empty:
        return None

    chart_type = _detect_chart_type(question)
    matched_cols = _find_matching_columns(question, df)

    numeric_cols = list(df.select_dtypes(include="number").columns)
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    x_col = matched_cols[0] if matched_cols else (categorical_cols[0] if categorical_cols else df.columns[0])
    y_candidates = [c for c in matched_cols if c in numeric_cols]
    y_col = y_candidates[0] if y_candidates else (numeric_cols[0] if numeric_cols else None)

    title = re.sub(r"[?.!]+$", "", question.strip()).capitalize()

    try:
        if chart_type == "pie" and y_col:
            grouped = df.groupby(x_col)[y_col].sum().reset_index()
            fig = px.pie(grouped, names=x_col, values=y_col, title=title)

        elif chart_type == "line" and y_col:
            fig = px.line(df, x=x_col, y=y_col, title=title)

        elif chart_type == "scatter" and y_col and len(numeric_cols) >= 2:
            y2 = numeric_cols[1] if numeric_cols[0] == y_col else numeric_cols[0]
            fig = px.scatter(df, x=y_col, y=y2, title=title)

        elif chart_type == "histogram":
            col = y_col or x_col
            fig = px.histogram(df, x=col, title=title)

        elif chart_type == "box" and y_col:
            fig = px.box(df, y=y_col, x=x_col if x_col in categorical_cols else None, title=title)

        elif y_col:
            # Default: bar chart, aggregated by the categorical column if needed.
            if x_col in categorical_cols and df[x_col].duplicated().any():
                grouped = df.groupby(x_col)[y_col].sum().reset_index()
                fig = px.bar(grouped, x=x_col, y=y_col, title=title)
            else:
                fig = px.bar(df, x=x_col, y=y_col, title=title)
        else:
            # No numeric column available -> show value counts of the categorical column.
            counts = df[x_col].value_counts().reset_index()
            counts.columns = [x_col, "count"]
            fig = px.bar(counts, x=x_col, y="count", title=title or f"Counts of {x_col}")

        fig.update_layout(
            template="plotly_white",
            margin=dict(l=30, r=30, t=60, b=30),
        )
        return fig

    except Exception:
        return None
