
import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt

teams = [
    'Sunrisers Hyderabad',
    'Mumbai Indians',
    'Royal Challengers Bangalore',
    'Kolkata Knight Riders',
    'Kings XI Punjab',
    'Chennai Super Kings',
    'Rajasthan Royals',
    'Delhi Capitals'
]

cities = [
    'Mumbai',
    'Delhi',
    'Chennai',
    'Kolkata',
    'Bangalore',
    'Hyderabad',
    'Jaipur',
    'Mohali'
]

pipe = pickle.load(open('model/pipe.pkl', 'rb'))

st.title("🏏 IPL Match Win Predictor")

batting_team = st.selectbox('Select Batting Team', sorted(teams))
bowling_team = st.selectbox('Select Bowling Team', sorted(teams))

city = st.selectbox('Select City', sorted(cities))

target = st.number_input('Target Score')

score = st.number_input('Current Score')

overs = st.number_input('Overs Completed')

wickets = st.number_input('Wickets Fallen')

if st.button('Predict Probability'):

    runs_left = target - score
    balls_left = 120 - (overs * 6)
    wickets_left = 10 - wickets

    crr = score / overs if overs > 0 else 0
    rrr = (runs_left * 6) / balls_left if balls_left > 0 else 0

    input_df = pd.DataFrame({
        'batting_team': [batting_team],
        'bowling_team': [bowling_team],
        'city': [city],
        'runs_left': [runs_left],
        'balls_left': [balls_left],
        'wickets_left': [wickets_left],
        'total_runs_x': [target],
        'crr': [crr],
        'rrr': [rrr]
    })

    result = pipe.predict_proba(input_df)

    loss = result[0][0]
    win = result[0][1]

    win_percentage = round(win * 100, 2)
    loss_percentage = round(loss * 100, 2)

    st.header("Winning Probability")

    st.subheader(batting_team)
    st.progress(int(win_percentage))
    st.write(f"{batting_team}: {win_percentage}%")

    st.subheader(bowling_team)
    st.progress(int(loss_percentage))
    st.write(f"{bowling_team}: {loss_percentage}%")

    fig, ax = plt.subplots()

    teams = [batting_team, bowling_team]
    probabilities = [win_percentage, loss_percentage]

    ax.pie(
        probabilities,
        labels=teams,
        autopct='%1.1f%%',
        startangle=90
    )

    ax.axis('equal')

    st.subheader("Win Probability Pie Chart")
    st.pyplot(fig)