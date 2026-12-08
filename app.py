from pathlib import Path
import calendar
import json
import joblib
import pandas as pd
import streamlit as st

root = Path(__file__).resolve().parent
st.set_page_config(page_title='Hotel reservations', layout='wide')

@st.cache_resource
def load_model():
    return joblib.load(root / 'best_model.joblib')

config = json.loads((root / 'app_config.json').read_text())
model = load_model()
st.title('Hotel reservation desk')
dashboard, prediction = st.tabs(['Booking dashboard', 'Cancellation estimate'])
with dashboard:
    data = pd.read_csv(root / 'dashboard.csv')
    selected = st.selectbox('Property', ['All properties', *sorted(data.hotel.unique())])
    if selected != 'All properties':
        data = data[data.hotel == selected]
    total, cancelled = data[['bookings','canceled']].sum()
    a,b,c = st.columns(3)
    a.metric('Historical bookings', f'{total:,}')
    b.metric('Cancellations', f'{cancelled:,}')
    c.metric('Cancellation rate', f'{cancelled/total:.1%}')
    st.subheader('Cancellations by arrival month')
    monthly = data.groupby('arrival_date_month')[['bookings','canceled']].sum().reindex(list(calendar.month_name)[1:])
    st.bar_chart(monthly.canceled.rename('Canceled bookings'))
    st.subheader('Cancellation rate by hotel')
    hotels = data.groupby('hotel')[['bookings','canceled']].sum()
    st.bar_chart((100*hotels.canceled/hotels.bookings).rename('Cancellation rate (%)'))
    st.caption('Historical figures use deduplicated, cleaned bookings. Months combine all years.')
with prediction:
    st.caption('Selected on validation F1 · '+config['winner'])
    metric_cols = st.columns(4)
    for col,key in zip(metric_cols,['F1','precision','recall','ROC_AUC']):
        col.metric('Test '+key, f"{config['test'][key]:.3f}")
    with st.form('booking'):
        inputs = {}
        left,right = st.columns(2)
        for i,key in enumerate(config['features']):
            with (left if i%2==0 else right):
                label=key.replace('_',' ').capitalize().replace('Adr','Average daily rate')
                if key in config['choices']:
                    inputs[key]=st.selectbox(label,config['choices'][key])
                else:
                    low,default,high=config['numbers'][key]
                    cast=float if key=='adr' else int
                    inputs[key]=st.number_input(label,min_value=cast(low),max_value=cast(high),value=cast(default))
        submit = st.form_submit_button('Estimate cancellation')
    if submit:
        row=pd.DataFrame([inputs])[config['features']]
        prob=model.predict_proba(row)[0,1]
        st.metric('Estimated cancellation probability',f'{prob:.1%}')
        st.write('Predicted outcome only: '+('Cancellation' if model.predict(row)[0] else 'Booking kept'))
        st.info('For elevated risk, reconfirm arrival and offer date changes. Keep the room committed until the booking status changes.')
    st.caption('For revenue planning, sum expected retained room-nights across bookings and compare the forecast with realized stays. Check performance on recent arrivals before changing inventory policy.')
