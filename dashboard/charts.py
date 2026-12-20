"""Plotly figures used by the dashboard."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Polarity, not identity: two opposite hues around a neutral gray.
COLORS = {"positive": "#257de0", "neutral": "#b8b8b8", "negative": "#ec4647"}
INK, MUTED, GRID = "#0f172a", "#64748b", "#e8ecf2"
FONT = "Segoe UI, system-ui, sans-serif"


def _style(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=0, r=10, t=34, b=0), bargap=0.4,
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(color=INK, size=13, family=FONT),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, traceorder="normal"),
        hoverlabel=dict(bgcolor="white", font_color=INK), barcornerradius=4,
    )
    axis = dict(gridcolor=GRID, zeroline=False, tickfont_color=MUTED, automargin=True,
                title=dict(font=dict(color=MUTED, size=12), standoff=12))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def _date_format(unit):
    return "%b %Y" if unit == "month" else "%d %b %Y"


def volume_chart(trend, unit):
    fig = go.Figure()
    for name, color in COLORS.items():
        fig.add_bar(x=trend["period"], y=trend[name], name=name.capitalize(),
                    marker=dict(color=color, line=dict(color="white", width=1)),
                    hovertemplate="%{y}")
    _style(fig, 320).update_layout(barmode="stack", hovermode="x unified")
    fig.update_yaxes(title_text="Reviews", rangemode="tozero")
    fig.update_xaxes(showgrid=False, hoverformat=_date_format(unit))
    return fig


def net_chart(trend, unit):
    # A period without reviews has no sentiment, so leave a gap there.
    net = trend["net_sentiment"].where(trend["total"] > 0)
    fig = go.Figure(go.Scatter(
        x=trend["period"], y=net, mode="lines+markers", customdata=trend["total"],
        line=dict(color=COLORS["positive"], width=2), marker=dict(size=8),
        hovertemplate="%{x}<br>Net sentiment %{y:+.0f}<br>%{customdata} reviews<extra></extra>"))
    _style(fig, 320).update_layout(hovermode="x", showlegend=False)
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    fig.update_yaxes(title_text="Positive % minus negative %", range=[-105, 105])
    fig.update_xaxes(showgrid=False, showspikes=True, spikethickness=1, spikecolor=MUTED,
                     spikedash="solid", hoverformat=_date_format(unit))
    return fig


def share_chart(groups, key):
    labels = [f"{name}  ({total})" for name, total in zip(groups[key], groups["total"])]
    fig = go.Figure()
    for name, color in COLORS.items():
        fig.add_bar(
            y=labels, x=groups[f"{name}_pct"], name=name.capitalize(), orientation="h",
            marker=dict(color=color, line=dict(color="white", width=2)),
            customdata=groups[name],
            hovertemplate=f"%{{y}}<br>{name.capitalize()}: %{{x:.0f}}% "
                          "(%{customdata} reviews)<extra></extra>")
    _style(fig, 90 + 38 * len(groups)).update_layout(barmode="stack", margin_r=20)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont_color=INK)
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    return fig


def keyword_chart(items, sentiment):
    items = pd.DataFrame(items)
    fig = go.Figure(go.Bar(
        y=items["keyword"], x=items["count"], orientation="h", marker_color=COLORS[sentiment],
        text=items["count"], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x} reviews<extra></extra>"))
    _style(fig, 40 + 30 * len(items)).update_layout(showlegend=False, margin_t=5, margin_r=40)
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont_color=INK, ticksuffix="  ")
    fig.update_xaxes(visible=False)
    return fig


def show(fig, key, alt):
    st.plotly_chart(fig, key=key, config={"displayModeBar": False}, theme=None, alt=alt)
