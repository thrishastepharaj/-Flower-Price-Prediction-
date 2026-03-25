import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# =========================
# 📂 LOAD DATASET
# =========================
df = pd.read_csv("Flower shipment.csv")

# Clean dataset
df = df[['Plant family', 'Color', 'Placement', 'Cost']]

df['Cost'] = df['Cost'].astype(str)
df['Cost'] = df['Cost'].str.replace('$', '', regex=False)
df['Cost'] = df['Cost'].str.strip()
df['Cost'] = df['Cost'].astype(float)

df = df.dropna()

# =========================
# 🤖 LOAD MODEL
# =========================
model = pickle.load(open("model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# =========================
# 🌸 APP TITLE
# =========================
st.title("🌸 Flower Price Prediction App")

# =========================
# 📊 DATASET SECTION
# =========================
st.header("📄 Dataset")

if st.checkbox("Show Dataset"):
    st.dataframe(df)

if st.checkbox("Show Summary"):
    st.write(df.describe())

if st.checkbox("Show Columns"):
    st.write(df.columns)

# =========================
# 🔮 INPUT SECTION
# =========================
st.header("Enter Flower Details")

family = st.selectbox("Plant Family", df['Plant family'].unique())
color = st.selectbox("Color", df['Color'].unique())
placement = st.selectbox("Placement", df['Placement'].unique())

# =========================
# 💰 PREDICTION
# =========================
if st.button("Predict Price"):

    input_df = pd.DataFrame([[family, color, placement]],
                            columns=['Plant family', 'Color', 'Placement'])

    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=columns, fill_value=0)

    prediction = model.predict(input_df)

    st.subheader("💰 Prediction Result")
    st.success(f"Predicted Price: ₹ {round(prediction[0], 2)}")

# =========================
# 📊 PRICE DISTRIBUTION (FIXED)
# =========================
st.subheader("📊 Price Distribution")

fig, ax = plt.subplots()
ax.hist(df['Cost'], bins=15, color='skyblue', edgecolor='black')

ax.set_title("Flower Price Distribution")
ax.set_xlabel("Price (₹)")
ax.set_ylabel("Number of Flowers")

st.pyplot(fig)