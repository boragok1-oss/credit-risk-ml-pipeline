# -*- coding: utf-8 -*-
"""
Created on Thu Apr  2 22:14:40 2026

@author: borag
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# ── Page config ──────────────────────────────────────────────
st.set_page_config(page_title="Credit Risk Predictor", page_icon="🏦", layout="wide")
st.title("🏦 Credit Risk Prediction System")
st.markdown("Enter customer information to predict **default risk** and **recommended credit limit**.")

# ── Load & prepare data ───────────────────────────────────────
@st.cache_data
def load_and_train():
    df = pd.read_csv('../data/default_of_credit_card_clients.csv', header=1)
    df = df.drop_duplicates()
    df = df.drop('ID', axis=1)

    df['EDUCATION'] = df['EDUCATION'].replace({0: 4, 5: 4, 6: 4})
    df['MARRIAGE']  = df['MARRIAGE'].replace({0: 3})
    df['EDUCATION'] = OrdinalEncoder(categories=[[1,2,3,4]]).fit_transform(df[['EDUCATION']])
    df['SEX']       = df['SEX'].astype('category')
    df['MARRIAGE']  = df['MARRIAGE'].astype('category')

    df['AVG_PAY_DELAY'] = df[['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']].mean(axis=1)
    df['TOTAL_PAY_AMT'] = df[['PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']].sum(axis=1)
    df['UTIL_RATIO']    = df['BILL_AMT1'] / (df['LIMIT_BAL'] + 1)

    # Classification
    X = df.drop('default payment next month', axis=1)
    y = df['default payment next month']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

    rf = RandomForestClassifier(random_state=42, n_estimators=100,
                                 max_depth=10, min_samples_leaf=10, max_features='sqrt')
    rf.fit(X_train_smote, y_train_smote)

    # Regression
    X_reg = df.drop(['default payment next month', 'LIMIT_BAL'], axis=1)
    y_reg = df['LIMIT_BAL']
    X_reg_train, _, y_reg_train, _ = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
    scaler_reg = StandardScaler()
    X_reg_train_scaled = scaler_reg.fit_transform(X_reg_train)
    lr_reg = LinearRegression()
    lr_reg.fit(X_reg_train_scaled, y_reg_train)

    return rf, scaler, lr_reg, scaler_reg, X.columns, X_reg.columns

rf, scaler, lr_reg, scaler_reg, clf_cols, reg_cols = load_and_train()

# ── Sidebar inputs ────────────────────────────────────────────
st.sidebar.header("📋 Customer Information")

limit_bal  = st.sidebar.number_input("Credit Limit (NT$)", 10000, 1000000, 100000, step=10000)
sex        = st.sidebar.selectbox("Sex", [1, 2], format_func=lambda x: "Male" if x==1 else "Female")
education  = st.sidebar.selectbox("Education", [0,1,2,3], format_func=lambda x: ["Graduate","University","High School","Other"][x])
marriage   = st.sidebar.selectbox("Marital Status", [1,2,3], format_func=lambda x: ["Married","Single","Other"][x-1])
age        = st.sidebar.slider("Age", 20, 80, 30)

st.sidebar.markdown("#### Payment Status (last 6 months)")
st.sidebar.caption("-2=No debt, -1=Paid, 0=Min paid, 1-8=Months delayed")
pay_0 = st.sidebar.slider("September", -2, 8, 0)
pay_2 = st.sidebar.slider("August",    -2, 8, 0)
pay_3 = st.sidebar.slider("July",      -2, 8, 0)
pay_4 = st.sidebar.slider("June",      -2, 8, 0)
pay_5 = st.sidebar.slider("May",       -2, 8, 0)
pay_6 = st.sidebar.slider("April",     -2, 8, 0)

st.sidebar.markdown("#### Bill Amounts (NT$)")
bill1 = st.sidebar.number_input("September Bill", 0, 500000, 10000, step=1000)
bill2 = st.sidebar.number_input("August Bill",    0, 500000, 10000, step=1000)
bill3 = st.sidebar.number_input("July Bill",      0, 500000, 10000, step=1000)
bill4 = st.sidebar.number_input("June Bill",      0, 500000, 10000, step=1000)
bill5 = st.sidebar.number_input("May Bill",       0, 500000, 10000, step=1000)
bill6 = st.sidebar.number_input("April Bill",     0, 500000, 10000, step=1000)

st.sidebar.markdown("#### Payment Amounts (NT$)")
pamt1 = st.sidebar.number_input("September Payment", 0, 500000, 5000, step=1000)
pamt2 = st.sidebar.number_input("August Payment",    0, 500000, 5000, step=1000)
pamt3 = st.sidebar.number_input("July Payment",      0, 500000, 5000, step=1000)
pamt4 = st.sidebar.number_input("June Payment",      0, 500000, 5000, step=1000)
pamt5 = st.sidebar.number_input("May Payment",       0, 500000, 5000, step=1000)
pamt6 = st.sidebar.number_input("April Payment",     0, 500000, 5000, step=1000)

# ── Predict button ────────────────────────────────────────────
if st.sidebar.button("🔍 Predict", use_container_width=True):

    avg_pay_delay = np.mean([pay_0, pay_2, pay_3, pay_4, pay_5, pay_6])
    total_pay_amt = sum([pamt1, pamt2, pamt3, pamt4, pamt5, pamt6])
    util_ratio    = bill1 / (limit_bal + 1)

    clf_input = pd.DataFrame([[limit_bal, sex, education, marriage, age,
                                pay_0, pay_2, pay_3, pay_4, pay_5, pay_6,
                                bill1, bill2, bill3, bill4, bill5, bill6,
                                pamt1, pamt2, pamt3, pamt4, pamt5, pamt6,
                                avg_pay_delay, total_pay_amt, util_ratio]],
                              columns=clf_cols)

    clf_scaled   = scaler.transform(clf_input)
    default_prob = rf.predict_proba(clf_scaled)[0][1]
    default_pred = rf.predict(clf_scaled)[0]

    reg_input = pd.DataFrame([[sex, education, marriage, age,
                                pay_0, pay_2, pay_3, pay_4, pay_5, pay_6,
                                bill1, bill2, bill3, bill4, bill5, bill6,
                                pamt1, pamt2, pamt3, pamt4, pamt5, pamt6,
                                avg_pay_delay, total_pay_amt, util_ratio]],
                              columns=reg_cols)

    reg_scaled    = scaler_reg.transform(reg_input)
    predicted_limit = lr_reg.predict(reg_scaled)[0]

    # Risk segment
    if default_prob < 0.15:
        segment, color = "🟢 Low Risk", "green"
    elif default_prob < 0.30:
        segment, color = "🟡 Medium Risk", "orange"
    else:
        segment, color = "🔴 High Risk", "red"

    # ── Results ───────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Default Probability", f"%{default_prob*100:.1f}")
        st.metric("Prediction", "⚠️ Will Default" if default_pred==1 else "✅ Will Not Default")

    with col2:
        st.metric("Recommended Credit Limit", f"NT$ {max(0, predicted_limit):,.0f}")

    with col3:
        st.markdown(f"### Risk Segment")
        st.markdown(f"<h2 style='color:{color}'>{segment}</h2>", unsafe_allow_html=True)

    # Default probability bar
    st.markdown("---")
    st.markdown("#### Default Risk Level")
    st.progress(float(default_prob))