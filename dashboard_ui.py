"""Consistent presentation helpers for the recognition dashboard."""
from __future__ import annotations

import base64
from html import escape
import io
import re

import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go

from features import describe

ACCENT = "#0F766E"


def public_message(value) -> str:
    """Keep tool names and local workspace paths out of user-facing status messages."""
    text = str(value)
    text = re.sub(r"[A-Za-z]:[\\/][^\n\r\"']+", "local project folder", text)
    return re.sub(r"(?i)codex|openai|ai[ -]generat\w*", "project", text)


def image_html(image, caption: str, paired: bool = False) -> str:
    """Render a bounded, rounded preview without changing inference pixels."""
    preview = image.copy() if isinstance(image, Image.Image) else Image.fromarray(image)
    preview.thumbnail((880, 700), Image.Resampling.LANCZOS)
    stream = io.BytesIO(); preview.save(stream, format="PNG")
    data = base64.b64encode(stream.getvalue()).decode("ascii")
    return f'<figure class="preview-frame{" paired" if paired else ""}"><img src="data:image/png;base64,{data}" alt="{escape(caption)}"><figcaption>{escape(caption)}</figcaption></figure>'


def result_card(label: str, value: str, note: str = "") -> str:
    """Use equal card padding and escape image-derived strings."""
    return f'<div class="result-card"><div class="card-label">{escape(label)}</div><div class="card-value">{escape(value)}</div><div class="card-note">{note}</div></div>'


def chart_style(fig, height=310):
    """Use the same font, plot spacing and neutral grid for all interactive charts."""
    fig.update_layout(height=height, font=dict(family="Arial, sans-serif", size=12, color="#405565"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fff",
                      margin=dict(l=8, r=20, t=12, b=40),
                      legend=dict(orientation="h", yanchor="top", y=-.18, x=0, title=None))
    fig.update_xaxes(gridcolor="#edf1f5", zerolinecolor="#dfe6ed", automargin=True)
    fig.update_yaxes(gridcolor="#edf1f5", zerolinecolor="#dfe6ed", automargin=True)
    return fig


def probabilities_plot(row):
    """Display the top three classes, with labels inside the chart's width."""
    frame = pd.DataFrame({"Class": [row[f"top_{i}_class"] for i in range(3, 0, -1)],
                          "Probability": [row[f"top_{i}_probability"] for i in range(3, 0, -1)]})
    fig = px.bar(frame, x="Probability", y="Class", orientation="h", text="Probability")
    fig.update_traces(marker_color=ACCENT, texttemplate="%{x:.1%}", textposition="outside", cliponaxis=False)
    chart_style(fig, 245)
    fig.update_layout(showlegend=False, margin=dict(l=4, r=40, t=8, b=30),
                      xaxis=dict(range=[0, 1.17], tickformat=".0%", title=None), yaxis_title=None)
    return fig


def comparison_table_html(comparison: pd.DataFrame, test_count: int) -> str:
    """Sort by validation F1; highlight score maxima and timing minima with explicit units."""
    frame = comparison.sort_values(["validation_f1_macro", "test_predict_seconds"], ascending=[False, True]).copy()
    frame["prediction_ms"] = frame.test_predict_seconds * 1000 / max(1, test_count)
    names = {"model": "Model", "train_f1_macro": "Train F1 (%)", "cv_f1_macro": "CV F1 (%)",
             "validation_f1_macro": "Validation F1 (%)", "test_f1_macro": "Test F1 (%)",
             "test_accuracy": "Test accuracy (%)", "final_fit_seconds": "Fit (s)", "prediction_ms": "Predict (ms/image)"}
    frame = frame[list(names)].rename(columns=names)
    metrics = [name for name in frame if "(%)" in name]
    frame[metrics] *= 100
    timing = ["Fit (s)", "Predict (ms/image)"]
    def highlight(data):
        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        for column in metrics + timing:
            best = data[column].min() if column in timing else data[column].max()
            styles.loc[np.isclose(data[column], best), column] = "background-color:#e0f2ee;color:#0f665e;font-weight:700"
        return styles
    styled = frame.style.hide(axis="index").format({name: "{:.2f}" for name in metrics + timing}, escape="html")
    styled = styled.apply(highlight, axis=None).set_table_attributes('class="comparison-table"').set_uuid("model_comparison")
    return '<div class="table-wrap">' + styled.to_html() + '</div>'


def comparison_plot(comparison):
    """Compare scores using one accent and neutral shades."""
    ordered = comparison.sort_values("validation_f1_macro", ascending=False).copy()
    ordered = ordered.rename(columns={"train_f1_macro": "Train", "validation_f1_macro": "Validation", "test_f1_macro": "Official Test"})
    frame = ordered.melt(id_vars="model", value_vars=["Train", "Validation", "Official Test"], var_name="Split", value_name="Macro F1")
    fig = px.bar(frame, x="model", y="Macro F1", color="Split", barmode="group",
                 color_discrete_map={"Train": "#aebbc5", "Validation": ACCENT, "Official Test": "#83bcb5"})
    chart_style(fig, 330)
    fig.update_layout(yaxis_range=[0, 1.05], xaxis_title=None, legend=dict(y=-.22), margin=dict(l=8, r=8, t=10, b=70))
    return fig


def curve_plot(frame: pd.DataFrame, x: str, title: str, xlabel: str, log: bool = False):
    """Present saved CV means and standard deviations without rerunning any fit."""
    fig = go.Figure()
    for prefix, color, band in [("train", "#94a3b8", "rgba(148,163,184,.13)"),
                                ("validation", ACCENT, "rgba(15,118,110,.13)")]:
        mean, std = frame[f"{prefix}_mean"], frame[f"{prefix}_std"]
        fig.add_trace(go.Scatter(x=frame[x], y=mean + std, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=frame[x], y=mean - std, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=band, showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=frame[x], y=mean, mode="lines+markers", name=prefix.title(), line=dict(color=color), marker=dict(size=6)))
    chart_style(fig, 310)
    fig.update_layout(title=dict(text=title, font=dict(size=13)), margin=dict(l=8, r=8, t=42, b=70),
                      xaxis_title=xlabel, yaxis_title="Macro F1", yaxis_range=[0, 1.04], legend=dict(y=-.24))
    if log:
        fig.update_xaxes(type="log")
    return fig


def current_cluster_point(clusterer, processed_image) -> tuple[float, float]:
    """Project the actual model input with the frozen K-means Pipeline's PCA only."""
    vector = describe(processed_image)[0][None, :]
    point = clusterer[:-1].transform(vector)[0]
    return float(point[0]), float(point[1])


def clustering_plot(projection: pd.DataFrame, point=None, cluster: int | None = None):
    """Highlight the current image over the official Test projection in the same PCA space."""
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=projection.PC1, y=projection.PC2, mode="markers", name="Official Test",
                              marker=dict(color="#a9b6c1", size=5, opacity=.35),
                              hovertemplate="PC1 %{x:.2f}<br>PC2 %{y:.2f}<extra>Official Test</extra>"))
    if cluster is not None:
        selected = projection[projection.cluster.astype(int) == int(cluster)]
        fig.add_trace(go.Scattergl(x=selected.PC1, y=selected.PC2, mode="markers", name=f"Cluster {cluster}",
                                  marker=dict(color=ACCENT, size=6, opacity=.65)))
    if point is not None:
        fig.add_trace(go.Scatter(x=[point[0]], y=[point[1]], mode="markers+text", name="Current image",
                                text=["<b>Current image</b>"], textposition="top center", textfont=dict(size=13, color="#172b3a"), cliponaxis=False,
                                marker=dict(color="#fff", size=20, symbol="diamond", line=dict(color=ACCENT, width=3)),
                                hovertemplate="Current image<br>PC1 %{x:.2f}<br>PC2 %{y:.2f}<extra></extra>"))
    chart_style(fig, 460)
    fig.update_layout(xaxis_title="Principal component 1", yaxis_title="Principal component 2", margin=dict(l=8, r=20, t=28, b=80))
    return fig
