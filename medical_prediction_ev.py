import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import warnings

warnings.filterwarnings("ignore")


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MediCost prediction in Nigeria",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ══════════════════════════════════════════════════════════════════════════════
#  ARTIFACT LOADERS
# ══════════════════════════════════════════════════════════════════════════════


@st.cache_resource
def load_model_artifacts():
    try:
        model = joblib.load("rf_model_prediction.pkl")
        scaler = joblib.load("hospital_scaler_features.pkl")
        label_encoders = joblib.load("hospital_label_encoders.pkl")
        feature_cols = joblib.load("hospital_feature_columns.pkl")
        return model, scaler, label_encoders, feature_cols
    except FileNotFoundError as e:
        st.error(f"Model file not found: {e}")
        st.stop()
    except Exception as e:
        st.error(f"An error occurred: {e}")
        st.stop()


@st.cache_data
def load_dataset():
    try:
        df = pd.read_csv("clean_nigeria_medical_insurance.csv")
        return df
    except FileNotFoundError as e:
        st.error(f"Dataset not found: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        st.stop()


# ══════════════════════════════════════════════════════════════════════════════
#  FILTERED OPTIONS
# ══════════════════════════════════════════════════════════════════════════════


def get_filtered_options(df, state=None, gender=None, smoker=None):
    filtered = df.copy()
    if state:
        filtered = filtered[filtered["state"] == state]
    if gender:
        filtered = filtered[filtered["gender"] == gender]
    if smoker:
        filtered = filtered[filtered["smoker"] == smoker]

    return {
        "states": sorted(df["state"].unique().tolist()),
        "genders": sorted(df["gender"].unique().tolist()),
        "smokers": sorted(df["smoker"].unique().tolist()),
        "age_min": int(filtered["age"].min()),
        "age_max": int(filtered["age"].max()),
        "bmi_min": float(filtered["bmi"].min()),
        "bmi_max": float(filtered["bmi"].max()),
        "children_max": int(filtered["children"].max()),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  PREDICTION
# ══════════════════════════════════════════════════════════════════════════════


def predict_price(patient_data, model, scaler, label_encoders, feature_cols):
    try:
        gender_enc = label_encoders["gender"].transform([patient_data["gender"]])[0]
        smoker_enc = label_encoders["smoker"].transform([patient_data["smoker"]])[0]

        # Handle states not in training data — fall back to median encoding
        known_states = list(label_encoders["state"].classes_)
        input_state = patient_data["state"].strip().title()
        if input_state in known_states:
            state_enc = label_encoders["state"].transform([input_state])[0]
        else:
            state_enc = int(np.median(range(len(known_states))))

        input_df = pd.DataFrame(
            [
                [
                    patient_data["age"],
                    patient_data["bmi"],
                    patient_data["children"],
                    gender_enc,
                    smoker_enc,
                    state_enc,
                ]
            ],
            columns=feature_cols,
        )

        input_scaled = scaler.transform(input_df)
        predicted_price = model.predict(input_scaled)[0]

        margin = 0.15
        return {
            "predicted_price": predicted_price,
            "min_predicted_price": predicted_price * (1 - margin),
            "max_predicted_price": predicted_price * (1 + margin),
        }

    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════


def fmt(v):
    return f"₦{v:,.2f}"


def fmt_short(v):
    if v >= 1_000_000:
        return f"₦{v / 1_000_000:.2f}M"
    elif v >= 1_000:
        return f"₦{v / 1_000:.1f}K"
    return f"₦{v:,.0f}"


def risk_level(price):
    if price < 6_000_000:
        return "🟢 Low Risk"
    elif price < 15_000_000:
        return "🟡 Medium Risk"
    else:
        return "🔴 High Risk"


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR  —  Navigation
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.title("🏥 Insurance Medical cost")
    st.caption("Nigeria · Healthcare Intelligence")
    st.divider()

    page = st.radio(
        "Navigate",
        [
            "🏠  Home",
            "📊  EDA Dashboard",
            "🔮  Prediction",
            "📈  Model Performance",
        ],
    )


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Home":

    df = load_dataset()

    st.title("Nigerian Medical Cost Intelligence")
    st.write(
        "Prediction Model for hospital bill estimation using real patient records "
        "across all states Nigeria."
    )
    st.divider()

    # ── KPI metrics ───────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("States Covered", 36)
    c3.metric("Average Bill", fmt_short(df["hospital_bill"].mean()))
    c4.metric("Median Bill", fmt_short(df["hospital_bill"].median()))
    c5.metric("Smoker Rate", f"{(df['smoker'] == 'Yes').mean():.0%}")

    st.divider()

    col_dist = px.histogram(
        df,
        x="hospital_bill",
        nbins=40,
        title="Bill Distribution",
        labels={"hospital_bill": "Hospital Bill (₦)"},
    )
    st.plotly_chart(col_dist, use_container_width=True)

    st.divider()
    st.subheader("Key Cost Drivers")

    d1, d2, d3, d4 = st.columns(4)
    d1.info(
        "**🎂 Age**\n\nStrongest predictor (r = 0.47). Older patients face higher bills."
    )
    d2.info("**📍 State**\n\nAbuja and Lagos carry the highest average hospital costs.")
    d3.info(
        "**⚖️ BMI**\n\nHigher BMI links to chronic conditions increasing long-term costs."
    )
    d4.info(
        "**👶 Children**\n\nEach additional dependent adds a consistent cost premium."
    )


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — EDA DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊  EDA Dashboard":

    df = load_dataset()

    st.title("Exploratory Data Analysis")
    st.write(f"Deep dive into {len(df):,} real Nigerian patient records.")
    st.divider()

    # ── KPI metrics ───────────────────────────────────────────────────────────
    (
        k1,
        k2,
        k3,
        k4,
    ) = st.columns(4)
    k1.metric("Records", f"{len(df):,}")
    k2.metric("Mean Bill", fmt_short(df["hospital_bill"].mean()))
    k3.metric("Median Bill", fmt_short(df["hospital_bill"].median()))
    k4.metric("Max Bill", fmt_short(df["hospital_bill"].max()))
    st.divider()

    tab1, tab2, tab3 = st.tabs(
        [
            "Distributions",
            "Correlations",
            "Smoking & Gender",
        ]
    )

    # ── Tab 1: Distributions ──────────────────────────────────────────────────
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(
                df,
                x="age",
                nbins=25,
                title="Age Distribution",
                labels={"age": "Age (years)"},
            )
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.histogram(
                df, x="bmi", nbins=30, title="BMI Distribution", labels={"bmi": "BMI"}
            )
            st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            gc = df["gender"].value_counts().reset_index()
            fig = px.pie(
                gc, names="gender", values="count", title="Gender Split", hole=0.4
            )
            fig.update_traces(textinfo="percent+label")
            st.plotly_chart(fig, use_container_width=True)
        with c4:
            cc = df["children"].value_counts().sort_index().reset_index()
            fig = px.bar(
                cc,
                x="children",
                y="count",
                title="Children / Dependents",
                labels={"children": "No. Children", "count": "Patients"},
            )
            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.subheader("Average Bill by Age Group")
        df_tmp = df.copy()
        df_tmp["age_group"] = pd.cut(
            df_tmp["age"],
            bins=[17, 25, 35, 45, 55, 65],
            labels=["18-25", "26-35", "36-45", "46-55", "56-64"],
        )
        ag = (
            df_tmp.groupby("age_group", observed=True)["hospital_bill"]
            .mean()
            .reset_index()
        )
        fig = px.bar(
            ag,
            x="age_group",
            y="hospital_bill",
            title="Average Hospital Bill by Age Group",
            labels={"hospital_bill": "Avg Bill (₦)", "age_group": "Age Group"},
            text=[fmt(v) for v in ag["hospital_bill"]],
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 2: Correlations ───────────────────────────────────────────────────
    with tab2:
        _, _, le_eda, _ = load_model_artifacts()
        df_enc = df.copy()
        df_enc["gender_n"] = (df_enc["gender"] == "Male").astype(int)
        df_enc["smoker_n"] = (df_enc["smoker"] == "Yes").astype(int)
        df_enc["state_n"] = le_eda["state"].transform(df_enc["state"])

        corr = df_enc[
            [
                "age",
                "bmi",
                "children",
                "gender_n",
                "smoker_n",
                "state_n",
                "hospital_bill",
            ]
        ].corr()
        corr.index = ["Age", "BMI", "Children", "Gender", "Smoker", "State", "Bill"]
        corr.columns = ["Age", "BMI", "Children", "Gender", "Smoker", "State", "Bill"]

        fig = px.imshow(
            corr,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu_r",
            title="Pearson Correlation Matrix",
            zmin=-1,
            zmax=1,
        )
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(
                df,
                x="age",
                y="hospital_bill",
                color="smoker",
                title="Age vs Hospital Bill",
                labels={"age": "Age", "hospital_bill": "Bill (₦)"},
            )
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.scatter(
                df,
                x="bmi",
                y="hospital_bill",
                color="gender",
                opacity=0.6,
                title="BMI vs Hospital Bill",
                labels={"bmi": "BMI", "hospital_bill": "Bill (₦)"},
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Tab 3: Smoking & Gender ───────────────────────────────────────────────
    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(
                df,
                x="smoker",
                y="hospital_bill",
                color="smoker",
                title="Bill Distribution: Smoker vs Non-Smoker",
                labels={"smoker": "Smoker", "hospital_bill": "Bill (₦)"},
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.box(
                df,
                x="gender",
                y="hospital_bill",
                color="gender",
                title="Bill Distribution by Gender",
                labels={"gender": "Gender", "hospital_bill": "Bill (₦)"},
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        sg = (
            df.groupby(["gender", "smoker"])["hospital_bill"]
            .mean()
            .reset_index()
            .rename(columns={"hospital_bill": "avg_bill"})
        )
        fig = px.bar(
            sg,
            x="gender",
            y="avg_bill",
            color="smoker",
            barmode="group",
            title="Average Bill — Gender x Smoking",
            labels={"avg_bill": "Avg Bill (₦)", "gender": "Gender"},
            text=[fmt(v) for v in sg["avg_bill"]],
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮  Prediction":

    model, scaler, label_encoders, feature_cols = load_model_artifacts()
    df = load_dataset()

    st.title("Free Hospital Bill Evaluation")
    st.write("Just fill all the fields and get an immediate result.")

    if "show_result" not in st.session_state:
        st.session_state.show_result = False

    options = get_filtered_options(df)

    # Age
    age = st.number_input(
        "Age *",
        min_value=18,
        max_value=64,
        value=38,
    )

    # Gender
    gender = st.selectbox(
        "Gender *",
        options=[""] + options["genders"],
        format_func=lambda x: "Select Gender" if x == "" else x,
        disabled=not age,
    )

    # BMI
    bmi = st.number_input(
        "BMI (Body Mass Index) *",
        min_value=21.9,
        max_value=37.4,
        value=29.8,
        step=0.1,
        format="%.1f",
        disabled=not (age and gender),
    )

    # Number of Children
    children = st.number_input(
        "Number of Children / Dependents *",
        min_value=0,
        max_value=5,
        value=0,
        disabled=not (age and gender),
    )

    # Smoker Status
    smoker = st.selectbox(
        "Smoking Status *",
        options=[""] + options["smokers"],
        format_func=lambda x: "Select Smoking Status" if x == "" else x,
        disabled=not (age and gender),
    )

    # State — free text, any Nigerian state accepted
    state = st.text_input(
        "State *",
        placeholder="e.g. Lagos, Ogun, Imo, Delta ...",
        disabled=not (age and gender and smoker),
    )
    if state:
        known_states = ["Abuja", "Enugu", "Kaduna", "Kano", "Lagos", "Oyo", "Rivers"]
        if state.strip().title() not in known_states:
            st.caption(
                "Note: this state is outside the training data — prediction uses the average state effect."
            )

    st.markdown("---")

    if st.button("GET RESULT"):
        if not all([age, gender, smoker, state.strip()]):
            st.warning("⚠️ Please fill in all the fields.")
        else:
            patient_data = {
                "state": state,
                "gender": gender,
                "smoker": smoker,
                "age": int(age),
                "bmi": float(bmi),
                "children": int(children),
            }
            with st.spinner("Calculating estimated hospital bill..."):
                result = predict_price(
                    patient_data, model, scaler, label_encoders, feature_cols
                )
            if result:
                st.session_state.show_result = True
                st.session_state.result = result
                st.session_state.patient_data = patient_data

    # ── Result display ────────────────────────────────────────────────────────
    if st.session_state.show_result and "result" in st.session_state:
        result = st.session_state.result
        patient_data = st.session_state.patient_data
        price = result["predicted_price"]

        # Derive risk level
        if price < 6_000_000:
            risk_lv = "Low"
            risk_emoji = "🟢"
        elif price < 15_000_000:
            risk_lv = "Medium"
            risk_emoji = "🟡"
        else:
            risk_lv = "High"
            risk_emoji = "🔴"

        # ── Predicted Medical Cost ────────────────────────────────────────────
        st.markdown("---")
        st.success(f"***Estimated Bill, ₦{float(result["predicted_price"]):,.2f}***")
        # st.subheader("Predicted Medical Cost (₦)")

          
        f"Price Range: {fmt_short(result['min_predicted_price'])} - {fmt_short(result['max_predicted_price'])}"
        # ── Risk Level ────────────────────────────────────────────────────────
        st.write(f"***Risk Level: {risk_emoji} {risk_lv}***")

        # ── Interpretation ────────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("💡 Interpretation")

        if risk_lv == "High":
            st.error(
                """
**High Risk Patient**
- Predicted bill is in the top 25% of all records
- Immediate financial planning is recommended
- Consider health insurance review or upgrade
- Monitor key risk factors closely (age, BMI, smoking)
"""
            )
        elif risk_lv == "Medium":
            st.warning(
                """
**Medium Risk Patient**
- Predicted bill is around the dataset average
- Review lifestyle factors that may be driving costs
- Engage with preventive healthcare measures
- Regular health check-ups are advised
"""
            )
        else:
            st.success(
                """
**Low Risk Patient**
- Predicted bill is below the dataset median
- Current health profile is favourable
- Maintain healthy lifestyle habits
- Opportunity for preventive care investment
"""
            )

        # ── Patient Summary ───────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("👤 Patient Summary")

        sum_col1, sum_col2 = st.columns(2)
        with sum_col1:
            st.write(f"***Age:*** {patient_data['age']} years")
            st.write(f"***Gender:*** {patient_data['gender']}")
            st.write(f"***BMI:*** {patient_data['bmi']:.1f}")
        with sum_col2:
            st.write(f"***Children :*** {patient_data['children']}")
            st.write(f"***Smoking Status:*** {patient_data['smoker']}")
            st.write(f"***State:*** {patient_data['state']}")

        # ── Feature Importance ────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("📊 Feature Importance")
        st.write("How much each factor contributed to this prediction:")

        fi_df = pd.DataFrame(
            {
                "Feature": ["Age", "BMI", "Children", "Gender", "Smoker", "State"],
                "Importance": model.feature_importances_,
            }
        ).sort_values("Importance", ascending=True)

        col_chart, col_table = st.columns([2, 1])
        with col_chart:
            fig = px.bar(
                fi_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Feature Importance (Random Forest)",
                labels={"Importance": "Importance Score", "Feature": ""},
                text=[f"{v:.3f}" for v in fi_df["Importance"]],
            )
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)
        with col_table:
            st.write("**Scores**")
            disp = fi_df.sort_values("Importance", ascending=False).copy()
            disp["Importance"] = disp["Importance"].apply(lambda x: f"{x:.4f}")
            st.dataframe(disp, use_container_width=True, hide_index=True)

        # ── Which Factors Influence Cost Most ─────────────────────────────────
        st.markdown("---")
        st.subheader("🔍 What Influences Medical Cost Most?")

        factor_explanations = {
            "Age": "Older patients have more chronic conditions, leading to more frequent and costlier visits.",
            "BMI": "Higher BMI is linked to diabetes, hypertension and heart disease — all driving up costs.",
            "Children": "More dependents mean more household medical events and higher annual expenditure.",
            "Smoker": "Smokers face higher risk of respiratory, cardiovascular and cancer-related illnesses.",
            "Gender": "Biological differences in health risks and care-seeking behaviour create cost variation.",
            "State": "Location determines access to care, cost of services, and specialist availability.",
        }
        patient_context = {
            "Age": f"This patient: {patient_data['age']} years old",
            "BMI": f"This patient: BMI {patient_data['bmi']:.1f}",
            "Children": f"This patient: {patient_data['children']} dependent(s)",
            "Smoker": f"This patient: {patient_data['smoker']}",
            "Gender": f"This patient: {patient_data['gender']}",
            "State": f"This patient: {patient_data['state']}",
        }

       
       

        # ── Fairness & Bias Implications ──────────────────────────────────────
        st.markdown("---")
        st.subheader("⚖️ Fairness & Bias Implications")
        st.write(
            "Predictive models can reflect existing inequalities. "
            "Here is an honest assessment of potential bias in this model:"
        )

        df_tmp = load_dataset()
        b1, b2 = st.columns(2)

        with b1:
            st.write("**Gender Bias**")
            gender_avg = df_tmp.groupby("gender")["hospital_bill"].mean()
            gender_diff = (
                abs(gender_avg.max() - gender_avg.min()) / gender_avg.mean() * 100
            )
            st.metric("Gender bill gap", f"{gender_diff:.1f}%")
            if gender_diff < 5:
                st.success("Low gender disparity in predicted bills.")
            elif gender_diff < 15:
                st.warning(
                    "Moderate gender disparity. Model may reflect societal health access gaps."
                )
            else:
                st.error(
                    "High gender disparity. Review whether gender should be a feature."
                )
            st.caption(
                "Males and females may receive different predictions for identical health profiles. "
                "This reflects real cost differences in the dataset, not a deliberate design choice."
            )
            st.write("**Smoking Status Bias**")
            smoker_avg = df_tmp.groupby("smoker")["hospital_bill"].mean()
            smoker_diff = (
                abs(smoker_avg.max() - smoker_avg.min()) / smoker_avg.mean() * 100
            )
            st.metric("Smoker vs non-smoker bill gap", f"{smoker_diff:.1f}%")
            st.caption(
                "Smokers may face higher predicted bills regardless of current health status. "
                "This is statistically valid but may not reflect individual risk accurately."
            )

        with b2:
            st.write("**Geographic (State) Bias**")
            state_avg = df_tmp.groupby("state")["hospital_bill"].mean()
            state_range = state_avg.max() - state_avg.min()
            st.metric("State bill range", fmt_short(state_range))
            st.caption(
                "Patients from states with historically high costs receive higher predictions. "
                "This may disadvantage patients who have relocated or live in underserved states."
            )
           

        with st.expander("Limitations & Responsible Use"):
            st.markdown(
                """
**Known limitations:**
- Trained on 827 records from only 7 states — other states use an average state effect
- Low R² (0.19–0.27) means the model explains only part of cost variation
- Features like diagnosis codes, hospital tier and insurance type are not included

**Responsible use:**
- Use predictions as a planning estimate, not a definitive cost
- Do not use this model to deny insurance or make clinical decisions
- Results should be reviewed alongside a healthcare professional
"""
            )

        # ── High-Cost Risk Pattern Analysis ───────────────────────────────────
        st.markdown("---")
        st.subheader("🚨 High-Cost Risk Patterns")
        st.write(
            "Based on the dataset, these are the profiles most associated with high hospital bills:"
        )

        high_cost = df_tmp[
            df_tmp["hospital_bill"] >= df_tmp["hospital_bill"].quantile(0.75)
        ]

        r1, r2, r3 = st.columns(3)
        with r1:
            st.write("**Age Pattern**")
            high_age_avg = high_cost["age"].mean()
            all_age_avg = df_tmp["age"].mean()
            st.metric(
                "Avg age — high-cost group",
                f"{high_age_avg:.1f} yrs",
                delta=f"{high_age_avg - all_age_avg:+.1f} vs overall",
            )
            if patient_data["age"] >= 50:
                st.warning(
                    f"Age {patient_data['age']} is in the elevated-risk range (50+)."
                )
            else:
                st.success(
                    f"Age {patient_data['age']} is below the elevated-risk threshold."
                )

        with r2:
            st.write("**Smoking Pattern**")
            smoker_pct_high = (high_cost["smoker"] == "Yes").mean() * 100
            smoker_pct_all = (df_tmp["smoker"] == "Yes").mean() * 100
            st.metric(
                "Smokers in high-cost group",
                f"{smoker_pct_high:.0f}%",
                delta=f"{smoker_pct_high - smoker_pct_all:+.1f}% vs overall",
            )
            if patient_data["smoker"] == "Yes":
                st.warning("Smokers are overrepresented in high-cost cases.")
            else:
                st.success("Non-smoker — lower association with high-cost patterns.")

        with r3:
            st.write("**BMI Pattern**")
            high_bmi_avg = high_cost["bmi"].mean()
            all_bmi_avg = df_tmp["bmi"].mean()
            st.metric(
                "Avg BMI — high-cost group",
                f"{high_bmi_avg:.1f}",
                delta=f"{high_bmi_avg - all_bmi_avg:+.1f} vs overall",
            )
            if patient_data["bmi"] >= 30:
                st.warning(
                    f"BMI {patient_data['bmi']:.1f} (obese range) is associated with higher costs."
                )
            else:
                st.success(
                    f"BMI {patient_data['bmi']:.1f} is below the obese threshold."
                )

        # ── Recommendation ────────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("📋 Recommendation")

        if price >= 15_000_000:
            st.markdown(
                """
1. **Immediate Financial Planning** — Review and upgrade health insurance coverage now
2. **Lifestyle Intervention** — Address high-risk factors: smoking, BMI, stress
3. **Specialist Consultation** — Schedule a comprehensive health assessment
4. **Emergency Fund** — Ensure adequate savings for out-of-pocket costs
5. **Regular Monitoring** — Track health indicators quarterly
"""
            )
        elif price >= 6_000_000:
            st.markdown(
                """
1. **Preventive Care** — Invest in routine check-ups to catch issues early
2. **Lifestyle Review** — Evaluate diet, exercise and smoking habits
3. **Insurance Check** — Confirm your current plan covers this estimate
4. **Regular Follow-ups** — Schedule bi-annual health reviews
"""
            )
        else:
            st.markdown(
                """
1. **Maintain Healthy Habits** — Continue current lifestyle and preventive care
2. **Insurance Adequacy** — Confirm your plan still covers future needs
3. **Annual Check-up** — Keep up with routine screenings
4. **Wellness Investment** — Consider preventive programmes to stay in low-risk range
"""
            )

        # Bill distribution
        st.markdown("---")
        pct = (df_tmp["hospital_bill"] < price).mean() * 100
        fig = px.histogram(
            df_tmp,
            x="hospital_bill",
            nbins=40,
            title=f"Bill Distribution — your estimate is in the {pct:.0f}th percentile",
            labels={"hospital_bill": "Hospital Bill (₦)"},
        )
        fig.add_vline(
            x=price,
            line_width=2,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Your estimate: {fmt(price)}",
            annotation_position="top right",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.caption("Medical Cost Prediction System — Nigeria")

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈  Model Performance":

    model, scaler, label_encoders, feature_cols = load_model_artifacts()
    df = load_dataset()

    st.title("Model Performance")
    st.write("Diagnostics and evaluation of the trained Random Forest model.")
    st.divider()

    # Generate predictions on full dataset
    df2 = df.copy()
    df2["gender_encoded"] = label_encoders["gender"].transform(df2["gender"])
    df2["smoker_encoded"] = label_encoders["smoker"].transform(df2["smoker"])
    df2["state_encoded"] = label_encoders["state"].transform(df2["state"])

    X_all = df2[feature_cols]
    X_scaled = scaler.transform(X_all)
    y_actual = df2["hospital_bill"].values
    y_pred = model.predict(X_scaled)
    residuals = y_actual - y_pred

    ss_res = np.sum((y_actual - y_pred) ** 2)
    ss_tot = np.sum((y_actual - y_actual.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    mae = np.mean(np.abs(y_actual - y_pred))
    rmse = np.sqrt(np.mean((y_actual - y_pred) ** 2))

    # ── KPI metrics ───────────────────────────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Model", "Random Forest")
    m2.metric("R² Score", f"{r2:.4f}")
    m3.metric("MAE", fmt_short(mae))
    m4.metric("RMSE", fmt_short(rmse))
    m5.metric("Total Records", f"{len(df):,}")

    st.divider()
    st.subheader("Prediction Diagnostics")

    d1, d2 = st.columns(2)
    with d1:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=y_actual,
                y=y_pred,
                mode="markers",
                marker=dict(opacity=0.5, size=5),
                name="Predictions",
            )
        )
        mn, mx = y_actual.min(), y_actual.max()
        fig.add_trace(
            go.Scatter(
                x=[mn, mx],
                y=[mn, mx],
                mode="lines",
                line=dict(dash="dash", width=1.5),
                name="Ideal fit",
            )
        )
        fig.update_layout(
            title="Actual vs Predicted",
            xaxis_title="Actual (₦)",
            yaxis_title="Predicted (₦)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with d2:
        fig = px.histogram(
            x=residuals,
            nbins=40,
            title="Residuals Distribution",
            labels={"x": "Residual (₦)"},
        )
        fig.add_vline(x=0, line_width=1.5, line_dash="dash")
        st.plotly_chart(fig, use_container_width=True)

    d3, d4 = st.columns(2)
    with d3:
        fig = px.scatter(
            x=y_pred,
            y=residuals,
            title="Residuals vs Predicted",
            labels={"x": "Predicted (₦)", "y": "Residuals (₦)"},
        )
        fig.add_hline(y=0, line_width=1.5, line_dash="dash")
        st.plotly_chart(fig, use_container_width=True)

    with d4:
        fi_df = pd.DataFrame(
            {
                "Feature": ["Age", "BMI", "Children", "Gender", "Smoker", "State"],
                "Importance": model.feature_importances_,
            }
        ).sort_values("Importance")
        fig = px.bar(
            fi_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Feature Importances",
            text=[f"{v:.3f}" for v in fi_df["Importance"]],
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
