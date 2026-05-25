
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load datasets
matches = pd.read_csv('data/matches.csv')
deliveries = pd.read_csv('data/deliveries.csv')

# Teams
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

# Total score in first innings
total_score_df = deliveries.groupby(['match_id','inning']).sum()['total_runs'].reset_index()
total_score_df = total_score_df[total_score_df['inning'] == 1]

# Merge
matches_df = matches.merge(
    total_score_df[['match_id','total_runs']],
    left_on='id',
    right_on='match_id'
)

# Filter teams
matches_df = matches_df[matches_df['team1'].isin(teams)]
matches_df = matches_df[matches_df['team2'].isin(teams)]

# Remove D/L matches if available
if 'dl_applied' in matches_df.columns:
    matches_df = matches_df[matches_df['dl_applied'] == 0]

# Merge deliveries
delivery_df = matches_df.merge(deliveries, on='match_id')

# Only second innings
delivery_df = delivery_df[delivery_df['inning'] == 2]

# Current score
delivery_df['current_score'] = delivery_df.groupby('match_id')['total_runs_y'].cumsum()

# Runs left
delivery_df['runs_left'] = delivery_df['total_runs_x'] - delivery_df['current_score']

# Balls left
delivery_df['balls_left'] = 120 - (delivery_df['over'] * 6 + delivery_df['ball'])

# Wickets left
delivery_df['player_dismissed'] = delivery_df['player_dismissed'].fillna("0")

wickets = delivery_df['player_dismissed'].apply(lambda x: x != "0")
wickets = wickets.astype(int)

total_wickets = wickets.groupby(delivery_df['match_id']).cumsum().values

delivery_df['wickets_left'] = 10 - total_wickets

# Run rates
delivery_df['crr'] = (delivery_df['current_score'] * 6) / (120 - delivery_df['balls_left'])
delivery_df['rrr'] = (delivery_df['runs_left'] * 6) / delivery_df['balls_left']

# Result column
def result(row):
    return 1 if row['batting_team'] == row['winner'] else 0

delivery_df['result'] = delivery_df.apply(result, axis=1)

# Final dataframe
final_df = delivery_df[[
    'batting_team',
    'bowling_team',
    'city',
    'runs_left',
    'balls_left',
    'wickets_left',
    'total_runs_x',
    'crr',
    'rrr',
    'result'
]]

final_df = final_df.dropna()

# Features and target
X = final_df.drop('result', axis=1)
y = final_df['result']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1
)

# Transformer
trf = ColumnTransformer([
    ('trf', OneHotEncoder(handle_unknown='ignore'), 
     ['batting_team', 'bowling_team', 'city'])
], remainder='passthrough')

# Pipeline
pipe = Pipeline([
    ('step1', trf),
    ('step2', LogisticRegression(max_iter=5000))
])

# Train
final_df.replace([np.inf, -np.inf], np.nan, inplace=True)

final_df.dropna(inplace=True)

X = final_df.drop(columns=['result'])
y = final_df['result']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=1
)

pipe.fit(X_train,y_train)
pipe.fit(X_train, y_train)

# Accuracy
y_pred = pipe.predict(X_test)

print("Model Accuracy:", accuracy_score(y_test, y_pred))

# Save model
pickle.dump(pipe, open('model/pipe.pkl', 'wb'))

print("Model saved successfully!")
