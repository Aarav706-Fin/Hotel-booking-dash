from pathlib import Path
import calendar
import json

import joblib
import pandas as pd
import streamlit as st

root = Path(__file__).resolve().parent
st.set_page_config(page_title="Hotel reservation desk", page_icon="🏨", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(root / "best_model.joblib")


config = json.loads((root / "app_config.json").read_text())
st.markdown("""
<style>
.stMainBlockContainer {max-width: 1220px; padding-top: 3.7rem}
.desk-header {background:linear-gradient(110deg,#103d40,#215a58); color:#fff;
    border-radius:16px; padding:1.45rem 2rem 1.55rem; margin-bottom:.3rem}
.desk-header h1 {font-family:Georgia,serif; font-size:clamp(1.9rem,4vw,2.75rem);
    font-weight:normal; letter-spacing:-.025em; color:white; margin:0; padding:0}
.desk-header p {color:#daebe7; margin:.35rem 0 0; font-size:.98rem}
[data-testid="stMetric"] {border:1px solid rgba(107,140,134,.35); border-top:3px solid #398a82;
    border-radius:12px; padding:.85rem 1.1rem}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums}
[role="tab"][aria-selected="true"] {color:#27867d}
[data-baseweb="tab-highlight"] {background:#27867d}
@media(max-width:650px){.desk-header{padding:1.15rem}.stMainBlockContainer{padding-top:3.2rem}}
</style>
<header class="desk-header"><h1>Hotel reservation desk</h1>
<p>Review cancellation trends and estimate risk for an individual booking.</p></header>
""", unsafe_allow_html=True)

dashboard, prediction = st.tabs(["Booking dashboard", "Cancellation estimate"])
with dashboard:
    records = pd.read_csv(root / "dashboard.csv")
    title, picker = st.columns([2, 1], vertical_alignment="center")
    title.subheader("Booking overview")
    selected = picker.selectbox("Property", ["All properties", *sorted(records.hotel.unique())])
    data = records if selected == "All properties" else records[records.hotel == selected]
    total, canceled = data[["bookings", "canceled"]].sum()
    a, b, c = st.columns(3)
    a.metric("Historical bookings", f"{total:,}")
    b.metric("Cancellations", f"{canceled:,}")
    c.metric("Cancellation rate", f"{canceled / total:.1%}")

    trend, comparison = st.columns([1.65, 1])
    with trend.container(border=True):
        st.subheader("Cancellations by month")
        st.caption("Arrival month across all years")
        monthly = data.groupby("arrival_date_month")["canceled"].sum().reindex(list(calendar.month_name)[1:])
        chart = pd.DataFrame({"Month": list(calendar.month_abbr)[1:], "Canceled": monthly.to_numpy()})
        st.vega_lite_chart(chart, {
            "height": 220,
            "mark": {"type": "bar", "color": "#348780", "cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4},
            "encoding": {
                "x": {"field": "Month", "type": "ordinal", "sort": chart.Month.tolist(),
                      "axis": {"title": None, "labelAngle": 0, "labelOverlap": True}},
                "y": {"field": "Canceled", "type": "quantitative", "axis": {"title": None, "tickCount": 5}},
                "tooltip": [{"field": "Month"}, {"field": "Canceled", "type": "quantitative", "format": ",d"}]
            }
        }, width="stretch")
        st.caption(f"Highest count in {monthly.idxmax()} · {monthly.max():,} cancellations")
    with comparison.container(border=True):
        st.subheader("Rate by property")
        st.caption("Share of bookings that canceled")
        for hotel, group in data.groupby("hotel"):
            count = group.canceled.sum()
            bookings = group.bookings.sum()
            rate = count / bookings
            st.markdown(f"**{hotel}** · {rate:.1%}")
            st.progress(float(rate))
            st.caption(f"{count:,} cancellations from {bookings:,} bookings")
    st.caption("Source: cleaned historical bookings, with exact duplicate rows removed.")

labels = {
    "hotel": "Hotel", "arrival_date_month": "Arrival month", "lead_time": "Lead time (days)",
    "stays_in_week_nights": "Weekday nights", "stays_in_weekend_nights": "Weekend nights",
    "adults": "Adults", "children": "Children", "meal": "Meal plan", "reserved_room_type": "Reserved room type",
    "market_segment": "Market segment", "customer_type": "Customer type", "deposit_type": "Deposit type",
    "adr": "Average daily room rate", "previous_cancellations": "Previous cancellations",
    "is_repeated_guest": "Returning guest"
}
groups = {
    "Stay details": ["hotel", "arrival_date_month", "lead_time", "stays_in_week_nights", "stays_in_weekend_nights", "reserved_room_type"],
    "Guests and meal plan": ["adults", "children", "meal"],
    "Booking terms and history": ["adr", "deposit_type", "market_segment", "customer_type", "previous_cancellations", "is_repeated_guest"]
}
with prediction:
    st.subheader("Estimate a booking")
    with st.form("booking"):
        inputs = {}
        for heading, fields in groups.items():
            st.markdown(f"**{heading}**")
            for start in range(0, len(fields), 3):
                for col, key in zip(st.columns(3), fields[start:start + 3]):
                    if key in config["choices"]:
                        inputs[key] = col.selectbox(labels[key], config["choices"][key])
                    elif key == "is_repeated_guest":
                        inputs[key] = col.selectbox(labels[key], [0, 1], format_func=lambda value: "Yes" if value else "No",
                                                    index=int(config["numbers"][key][1]))
                    else:
                        low, default, high = config["numbers"][key]
                        cast = float if key == "adr" else int
                        inputs[key] = col.number_input(labels[key], min_value=cast(low), max_value=cast(high), value=cast(default))
        submitted = st.form_submit_button("Estimate cancellation", type="primary")
    if submitted:
        row = pd.DataFrame([inputs])[config["features"]]
        model = load_model()
        probability = model.predict_proba(row)[0, 1]
        with st.container(border=True):
            st.subheader("Booking estimate")
            chance, outcome = st.columns(2)
            chance.metric("Estimated cancellation probability", f"{probability:.1%}")
            outcome.metric("Predicted outcome", "Cancellation" if model.predict(row)[0] else "Booking kept")
            st.caption("Use elevated estimates to prioritize reconfirmation. Keep the room committed until the booking status changes.")
    with st.expander("Model and test performance"):
        st.write(config["winner"])
        st.caption("Selected by validation F1. Scores below use held-out historical bookings.")
        for col, (key, label) in zip(st.columns(4), [("F1","F1 score"),("precision","Precision"),("recall","Recall"),("ROC_AUC","ROC AUC")]):
            col.metric(label, f"{config['test'][key]:.3f}")
    st.caption("For revenue planning, compare expected retained room-nights with realized stays.")
