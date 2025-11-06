import streamlit as st
import pandas as pd
import pickle
import tensorflow as tf

# Load model and preprocessors
model = tf.keras.models.load_model('Bankmodel.keras')

with open('ohe_job.pkl', 'rb') as f:
    ohe_job = pickle.load(f)
with open('scaler_bank.pkl', 'rb') as f:
    scaler_bank = pickle.load(f)

# Streamlit UI
st.title('Bank Deposit Prediction App')
st.markdown("Predict whether a customer will subscribe to a term deposit.")

job = st.selectbox('Job', ohe_job.categories_[0])
age = st.slider('Age', 18, 70)
balance = st.number_input('Balance')
housing = st.selectbox('Housing', ['Yes', 'No'])
loan = st.selectbox('Loan', ['Yes', 'No'])
duration = st.number_input('Duration')
campaign = st.number_input('Campaign')
pdays = st.slider('Pdays', -1, 999)
previous = st.slider('Previous', 0, 30)

# --- Create DataFrame ---
new_data = pd.DataFrame({
    'age': [age],
    'job': [job],
    'balance': [balance],
    'housing': [housing],
    'loan': [loan],
    'duration': [duration],
    'campaign': [campaign],
    'pdays': [pdays],
    'previous': [previous]
})

# --- Encode categorical features ---
# Encode 'job'
encoded_job = ohe_job.transform([[job]]).toarray()
encoded_job_df = pd.DataFrame(encoded_job, columns=ohe_job.get_feature_names_out(['job']))

# Replace job with encoded version
new_data = pd.concat([new_data.drop(columns=['job']).reset_index(drop=True), encoded_job_df], axis=1)

# Convert Yes/No to numeric (important!)
new_data['housing'] = new_data['housing'].map({'Yes': 1, 'No': 0})
new_data['loan'] = new_data['loan'].map({'Yes': 1, 'No': 0})

# --- Align columns with training ---
expected_cols = scaler_bank.feature_names_in_
new_data = new_data.reindex(columns=expected_cols, fill_value=0)

# --- Scale numeric data ---
new_data_scaled = scaler_bank.transform(new_data)

# --- Predict ---
prediction_probability = model.predict(new_data_scaled)[0][0]

# --- Display result ---
st.write(f"**Deposit Probability:** {prediction_probability:.2f}")
if prediction_probability > 0.5:
    st.success("✅ The customer is likely to make a deposit.")
else:
    st.error("❌ The customer is not likely to make a deposit.")

